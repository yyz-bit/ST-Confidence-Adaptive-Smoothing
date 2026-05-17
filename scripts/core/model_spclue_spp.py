import sys
from pathlib import Path
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


THIRD_PARTY_ROOT = Path(__file__).resolve().parent / "third_party" / "spCLUE-main"
if str(THIRD_PARTY_ROOT) not in sys.path:
    sys.path.append(str(THIRD_PARTY_ROOT))

from spCLUE.loss import ClusterLoss, ContrastiveLoss, MSELoss  # noqa: E402
from spCLUE.network import CCGCN  # noqa: E402


class SpCLUEBackbone(nn.Module):
    """
    Official spCLUE dual-view backbone with thesis-specific outputs.
    """

    def __init__(
        self,
        dim_input: int = 200,
        dim_hidden: int = 64,
        dim_embed: int = 24,
        n_clusters: int = 7,
        dropout: float = 0.5,
        graph_corr: float = 0.4,
    ) -> None:
        super().__init__()
        self.n_clusters = n_clusters
        self.backbone = CCGCN(
            dims_list=[dim_input, dim_hidden, dim_embed],
            n_clusters=n_clusters,
            graph_corr=graph_corr,
            dropout=dropout,
        )

    def forward(
        self,
        x: torch.Tensor,
        adj_spatial: torch.Tensor,
        adj_expr: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        h1_norm, h2_norm, z1_norm, z2_norm, z_fused, c_i, c_j, x_rec = self.backbone(
            x, adj_spatial, adj_expr
        )
        q_fused = self.backbone.projectClsHead(z_fused)
        return {
            "h_spatial": h1_norm,
            "h_expr": h2_norm,
            "z_spatial": z1_norm,
            "z_expr": z2_norm,
            "embedding": z_fused,
            "c_spatial": c_i,
            "c_expr": c_j,
            "q_fused": q_fused,
            "x_recon": x_rec,
        }


def spatial_smoothness_loss(
    embedding: torch.Tensor,
    adj_spatial: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    adj_spatial = adj_spatial.coalesce()
    row, col = adj_spatial.indices()
    weights = adj_spatial.values()
    diff = embedding[row] - embedding[col]
    edge_loss = diff.pow(2).sum(dim=1)
    return (weights * edge_loss).sum() / (weights.sum() + eps)


def prototype_contrastive_loss(
    embedding: torch.Tensor,
    q: torch.Tensor,
    tau: float = 0.5,
    confidence_threshold: float = 0.0,
    min_confident_samples: int = 32,
    eps: float = 1e-8,
) -> torch.Tensor:
    embedding_norm = F.normalize(embedding, dim=1)
    q_detached = q.detach()
    confidence, pseudo_labels = q_detached.max(dim=1)

    confident_mask = confidence >= confidence_threshold
    if confident_mask.sum().item() < min_confident_samples:
        confident_mask = torch.ones_like(confident_mask, dtype=torch.bool)

    q_conf = q_detached[confident_mask]
    embedding_conf = embedding.detach()[confident_mask]
    prototypes = q_conf.t() @ embedding_conf
    prototypes = prototypes / (q_conf.sum(dim=0, keepdim=True).t() + eps)
    prototypes = F.normalize(prototypes, dim=1)

    logits = embedding_norm[confident_mask] @ prototypes.t()
    logits = logits / tau
    targets = pseudo_labels[confident_mask]
    return F.cross_entropy(logits, targets)


def prototype_contrastive_loss_with_labels(
    embedding: torch.Tensor,
    pseudo_labels: torch.Tensor,
    tau: float = 0.5,
    confident_mask: torch.Tensor = None,
    min_samples_per_cluster: int = 2,
    eps: float = 1e-8,
) -> torch.Tensor:
    device = embedding.device
    if pseudo_labels is None:
        return torch.tensor(0.0, device=device)

    if confident_mask is None:
        confident_mask = torch.ones_like(pseudo_labels, dtype=torch.bool, device=device)

    embedding_norm = F.normalize(embedding, dim=1)
    label_values = pseudo_labels.detach()

    valid_clusters = []
    prototypes = []
    max_label = int(label_values.max().item()) if label_values.numel() > 0 else -1

    for cluster_id in range(max_label + 1):
        cluster_mask = confident_mask & (label_values == cluster_id)
        if cluster_mask.sum().item() >= min_samples_per_cluster:
            valid_clusters.append(cluster_id)
            proto = embedding.detach()[cluster_mask].mean(dim=0)
            prototypes.append(proto)

    if len(valid_clusters) < 2:
        return torch.tensor(0.0, device=device)

    prototypes = torch.stack(prototypes, dim=0)
    prototypes = F.normalize(prototypes, dim=1)

    cluster_to_index = {cluster_id: idx for idx, cluster_id in enumerate(valid_clusters)}
    use_mask = torch.zeros_like(confident_mask, dtype=torch.bool)
    remapped_targets = torch.full_like(pseudo_labels, fill_value=-1)
    for cluster_id, idx in cluster_to_index.items():
        cluster_mask = label_values == cluster_id
        use_mask |= cluster_mask
        remapped_targets[cluster_mask] = idx

    if use_mask.sum().item() == 0:
        return torch.tensor(0.0, device=device)

    logits = embedding_norm[use_mask] @ prototypes.t()
    logits = logits / tau
    targets = remapped_targets[use_mask]
    return F.cross_entropy(logits, targets)


class SpCLUESPPLoss(nn.Module):
    """
    Official spCLUE losses plus spatial smoothness and prototype contrastive losses.
    """

    def __init__(
        self,
        n_clusters: int,
        device: torch.device,
        kappa: float = 0.1,
        beta: float = 1.0,
        gamma: float = 1.0,
        lambda_smooth: float = 0.1,
        lambda_proto: float = 0.1,
        tau: float = 0.5,
        proto_confidence: float = 0.25,
    ) -> None:
        super().__init__()
        self.instance_loss = ContrastiveLoss(temperature=0.2)
        self.cluster_loss = ClusterLoss(n_clusters, device=device, temperature=0.2)
        self.recon_loss = MSELoss()
        self.kappa = kappa
        self.beta = beta
        self.gamma = gamma
        self.lambda_smooth = lambda_smooth
        self.lambda_proto = lambda_proto
        self.tau = tau
        self.proto_confidence = proto_confidence

    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        x: torch.Tensor,
        adj_spatial: torch.Tensor,
        proto_enabled: bool = True,
        proto_labels: torch.Tensor = None,
        proto_confident_mask: torch.Tensor = None,
    ) -> Dict[str, torch.Tensor]:
        loss_instance = self.instance_loss(outputs["h_spatial"], outputs["h_expr"])
        loss_cluster = self.cluster_loss(outputs["c_spatial"], outputs["c_expr"])
        loss_recon = self.recon_loss(outputs["x_recon"], x)
        loss_smooth = spatial_smoothness_loss(outputs["embedding"], adj_spatial)

        loss_proto = torch.tensor(0.0, device=x.device)
        if proto_enabled and self.lambda_proto > 0:
            if proto_labels is not None:
                loss_proto = prototype_contrastive_loss_with_labels(
                    outputs["embedding"],
                    proto_labels,
                    tau=self.tau,
                    confident_mask=proto_confident_mask,
                )
            else:
                loss_proto = prototype_contrastive_loss(
                    outputs["embedding"],
                    outputs["q_fused"],
                    tau=self.tau,
                    confidence_threshold=self.proto_confidence,
                )

        total = (
            self.kappa * loss_instance
            + self.beta * loss_cluster
            + self.gamma * loss_recon
            + self.lambda_smooth * loss_smooth
            + self.lambda_proto * loss_proto
        )

        return {
            "total": total,
            "instance": loss_instance,
            "cluster": loss_cluster,
            "recon": loss_recon,
            "smooth": loss_smooth,
            "proto": loss_proto,
        }
