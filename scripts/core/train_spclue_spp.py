import argparse
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import scanpy as sc
import torch
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.preprocessing import LabelEncoder

from model_spclue_spp import SpCLUEBackbone, SpCLUESPPLoss


THIRD_PARTY_ROOT = Path(__file__).resolve().parent / "third_party" / "spCLUE-main"
if str(THIRD_PARTY_ROOT) not in sys.path:
    sys.path.append(str(THIRD_PARTY_ROOT))

from spCLUE.preprocess import prepare_graph  # noqa: E402
from spCLUE.preprocess import preprocess as official_preprocess  # noqa: E402
from spCLUE.utils import (  # noqa: E402
    adjust_learning_rate,
    refine_label,
    sparse_mx_to_torch_sparse_tensor,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_preprocessed_sample(
    sample_id: str,
    data_dir: str,
    pca_dim: int,
    label_key: str,
) -> Tuple[sc.AnnData, np.ndarray, Optional[np.ndarray]]:
    sample_dir = Path(data_dir) / "expression_preprocessed" / sample_id
    adata_path = sample_dir / "adata.h5ad"
    if not adata_path.exists():
        raise FileNotFoundError(f"Preprocessed sample not found: {adata_path}")

    adata = sc.read_h5ad(str(adata_path))
    adata.var_names_make_unique()

    labels = None
    if label_key in adata.obs:
        valid_mask = ~adata.obs[label_key].isna().to_numpy()
        adata = adata[valid_mask].copy()
        label_encoder = LabelEncoder()
        labels = label_encoder.fit_transform(adata.obs[label_key].to_numpy())

    if "X_pca" not in adata.obsm:
        raise KeyError("Expected `X_pca` in adata.obsm")

    x = np.asarray(adata.obsm["X_pca"], dtype=np.float32)
    if pca_dim < x.shape[1]:
        x = x[:, :pca_dim]

    return adata, x, labels


def load_raw_official_sample(
    sample_id: str,
    data_dir: str,
    pca_dim: int,
    label_key: str,
) -> Tuple[sc.AnnData, np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    adata_path = Path(data_dir) / f"{sample_id}.h5ad"
    if not adata_path.exists():
        raise FileNotFoundError(f"Raw sample not found: {adata_path}")

    adata = sc.read_h5ad(str(adata_path))
    adata.var_names_make_unique()
    adata = official_preprocess(adata)

    label_mask = None
    labels = None
    if label_key in adata.obs:
        label_mask = ~adata.obs[label_key].isna().to_numpy()
        labels = np.full(adata.n_obs, fill_value=-1, dtype=np.int64)
        if label_mask.any():
            label_encoder = LabelEncoder()
            labels[label_mask] = label_encoder.fit_transform(
                adata.obs.loc[label_mask, label_key].to_numpy()
            )

    x = np.asarray(adata.X, dtype=np.float32)
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    if pca_dim < x.shape[1]:
        x = x[:, :pca_dim]

    from sklearn.decomposition import PCA

    pca = PCA(n_components=min(pca_dim, x.shape[0] - 1, x.shape[1]), random_state=0)
    x_pca = pca.fit_transform(x).astype(np.float32)
    return adata, x_pca, labels, label_mask


def prepare_official_graphs(
    adata: sc.AnnData,
    n_neighbors: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    graph_spatial = prepare_graph(adata, key="spatial", n_neighbors=n_neighbors)
    graph_expr = prepare_graph(adata, key="expr", n_neighbors=n_neighbors)
    return (
        sparse_mx_to_torch_sparse_tensor(graph_spatial).coalesce(),
        sparse_mx_to_torch_sparse_tensor(graph_expr).coalesce(),
    )


def evaluate_embeddings(
    embedding: np.ndarray,
    q_fused: np.ndarray,
    labels: Optional[np.ndarray],
    label_mask: Optional[np.ndarray],
    n_clusters: int,
    seed: int,
    adata: Optional[sc.AnnData],
    refine_radius: int,
    mclust_model: Optional[str],
) -> Dict[str, Optional[float]]:
    kmeans = KMeans(n_clusters=n_clusters, random_state=seed, n_init=20)
    pred_kmeans = kmeans.fit_predict(embedding)
    pred_head = q_fused.argmax(axis=1)
    pred_mclust = None
    pred_refined = None

    if adata is not None:
        try:
            pred_mclust = run_mclust(embedding, n_clusters, seed, model_name=mclust_model)
        except Exception as exc:
            print(f"[Eval] mclust failed, fallback to kmeans: {exc}")
            pred_mclust = pred_kmeans.copy()

        try:
            adata_ref = adata.copy()
            adata_ref.obs["pred_mclust"] = pred_mclust.astype(str)
            pred_refined = refine_label(
                adata_ref,
                radius=refine_radius,
                key="pred_mclust",
            )
        except Exception as exc:
            print(f"[Eval] refine_label failed, fallback to mclust: {exc}")
            pred_refined = pred_mclust

    metrics: Dict[str, Optional[float]] = {
        "ari_kmeans": None,
        "nmi_kmeans": None,
        "ari_mclust": None,
        "nmi_mclust": None,
        "ari_refined": None,
        "nmi_refined": None,
        "ari_head": None,
        "nmi_head": None,
    }
    if labels is not None:
        eval_mask = label_mask if label_mask is not None else np.ones(len(labels), dtype=bool)
        labels_eval = labels[eval_mask]
        pred_kmeans_eval = pred_kmeans[eval_mask]
        pred_head_eval = pred_head[eval_mask]
        metrics["ari_kmeans"] = float(adjusted_rand_score(labels_eval, pred_kmeans_eval))
        metrics["nmi_kmeans"] = float(normalized_mutual_info_score(labels_eval, pred_kmeans_eval))
        if pred_mclust is not None:
            pred_mclust_eval = pred_mclust[eval_mask]
            metrics["ari_mclust"] = float(adjusted_rand_score(labels_eval, pred_mclust_eval))
            metrics["nmi_mclust"] = float(normalized_mutual_info_score(labels_eval, pred_mclust_eval))
        if pred_refined is not None:
            pred_refined_eval = pred_refined[eval_mask]
            metrics["ari_refined"] = float(adjusted_rand_score(labels_eval, pred_refined_eval))
            metrics["nmi_refined"] = float(normalized_mutual_info_score(labels_eval, pred_refined_eval))
        metrics["ari_head"] = float(adjusted_rand_score(labels_eval, pred_head_eval))
        metrics["nmi_head"] = float(normalized_mutual_info_score(labels_eval, pred_head_eval))
    return metrics


def resolve_rscript() -> str:
    candidates = []

    r_home = os.environ.get("R_HOME")
    if r_home:
        candidates.extend(
            [
                str(Path(r_home) / "bin" / "Rscript.exe"),
                str(Path(r_home) / "bin" / "Rscript"),
            ]
        )

    candidates.extend(
        [
            r"C:\Program Files\R\R-4.2.0\bin\Rscript.exe",
            r"C:\Program Files\R\R-4.2.0\bin\R.exe",
            "Rscript",
            "R.exe",
        ]
    )

    for candidate in candidates:
        resolved = shutil.which(candidate) if not Path(candidate).exists() else candidate
        if resolved:
            return resolved

    raise FileNotFoundError("No Rscript/R executable found for mclust evaluation.")


def run_mclust(
    embedding: np.ndarray,
    n_clusters: int,
    seed: int,
    model_name: Optional[str] = "EEE",
) -> np.ndarray:
    r_executable = resolve_rscript()
    tmpdir = Path(tempfile.mkdtemp(prefix="mclust_eval_"))
    csv_path = tmpdir / "embed.csv"
    labels_path = tmpdir / "labels.txt"
    script_path = tmpdir / "run_mclust.R"

    np.savetxt(csv_path, embedding, delimiter=",", fmt="%.8f")

    model_name = None if model_name in (None, "AUTO", "auto") else model_name
    if model_name is None:
        model_expr = f"model <- Mclust(X, G={n_clusters}, verbose=FALSE)"
    else:
        model_expr = f'model <- Mclust(X, G={n_clusters}, modelNames="{model_name}", verbose=FALSE)'

    r_script = f"""
    set.seed({seed})
    X <- as.matrix(read.csv("{csv_path.as_posix()}", header=FALSE))
    suppressMessages(library(mclust))
    {model_expr}
    labels <- model$classification - 1
    write.table(labels, file="{labels_path.as_posix()}", row.names=FALSE, col.names=FALSE)
    """
    script_path.write_text(r_script, encoding="utf-8")

    try:
        if Path(r_executable).name.lower() == "r.exe":
            cmd = [r_executable, "CMD", "BATCH", "--vanilla", str(script_path)]
        else:
            cmd = [r_executable, str(script_path)]
        subprocess.run(
            cmd,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=180,
        )
        labels = np.loadtxt(labels_path, dtype=int)
        if labels.ndim == 0:
            labels = np.array([int(labels)])
        return labels.astype(np.int64)
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def update_kmeans_proto_targets(
    model: SpCLUEBackbone,
    x: torch.Tensor,
    adj_spatial: torch.Tensor,
    adj_expr: torch.Tensor,
    n_clusters: int,
    seed: int,
    margin_threshold: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    model.eval()
    with torch.no_grad():
        outputs = model(x, adj_spatial, adj_expr)
        embedding = outputs["embedding"].detach().cpu().numpy()

    kmeans = KMeans(n_clusters=n_clusters, random_state=seed, n_init=20)
    pseudo_labels = kmeans.fit_predict(embedding)
    distances = kmeans.transform(embedding)

    if distances.shape[1] >= 2:
        sorted_dist = np.sort(distances, axis=1)
        nearest = sorted_dist[:, 0]
        second = sorted_dist[:, 1]
        margin = (second - nearest) / (second + 1e-8)
        confident_mask = margin >= margin_threshold
    else:
        confident_mask = np.ones(embedding.shape[0], dtype=bool)

    if confident_mask.sum() < 32:
        confident_mask = np.ones_like(confident_mask, dtype=bool)

    return (
        torch.tensor(pseudo_labels, dtype=torch.long, device=x.device),
        torch.tensor(confident_mask, dtype=torch.bool, device=x.device),
    )


def resolve_checkpoint_score(
    selection_metric: str,
    losses: Dict[str, torch.Tensor],
    metrics: Dict[str, Optional[float]],
    epoch: int,
    epochs: int,
) -> float:
    if selection_metric == "loss":
        return -float(losses["total"].item())
    if selection_metric == "final":
        return float(epoch) if epoch == epochs else float("-inf")

    metric_value = metrics.get(selection_metric)
    if metric_value is None:
        return -float(losses["total"].item())
    return float(metric_value)


def train(
    model: SpCLUEBackbone,
    loss_fn: SpCLUESPPLoss,
    x: torch.Tensor,
    adj_spatial: torch.Tensor,
    adj_expr: torch.Tensor,
    epochs: int,
    lr: float,
    proto_start_epoch: int,
    proto_mode: str,
    proto_update_interval: int,
    proto_margin: float,
    adata: Optional[sc.AnnData],
    refine_radius: int,
    labels: Optional[np.ndarray],
    label_mask: Optional[np.ndarray],
    n_clusters: int,
    seed: int,
    log_interval: int,
    selection_metric: str,
    mclust_model: Optional[str],
) -> Tuple[Dict[str, Optional[float]], np.ndarray, np.ndarray]:
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    best_metrics: Dict[str, Optional[float]] = {
        "ari_kmeans": None,
        "nmi_kmeans": None,
        "ari_mclust": None,
        "nmi_mclust": None,
        "ari_refined": None,
        "nmi_refined": None,
        "ari_head": None,
        "nmi_head": None,
    }
    best_embedding = None
    best_q = None
    best_score = float("-inf")
    proto_labels = None
    proto_confident_mask = None

    for epoch in range(1, epochs + 1):
        model.train()
        adjust_learning_rate(optimizer, epoch - 1, lr)

        proto_enabled = epoch >= proto_start_epoch
        if proto_enabled and loss_fn.lambda_proto > 0 and proto_mode == "kmeans":
            should_update = (
                proto_labels is None
                or (epoch - proto_start_epoch) % max(proto_update_interval, 1) == 0
            )
            if should_update:
                proto_labels, proto_confident_mask = update_kmeans_proto_targets(
                    model=model,
                    x=x,
                    adj_spatial=adj_spatial,
                    adj_expr=adj_expr,
                    n_clusters=n_clusters,
                    seed=seed,
                    margin_threshold=proto_margin,
                )
                model.train()

        outputs = model(x, adj_spatial, adj_expr)
        losses = loss_fn(
            outputs=outputs,
            x=x,
            adj_spatial=adj_spatial,
            proto_enabled=proto_enabled,
            proto_labels=proto_labels if proto_mode == "kmeans" else None,
            proto_confident_mask=proto_confident_mask if proto_mode == "kmeans" else None,
        )

        optimizer.zero_grad()
        losses["total"].backward()
        optimizer.step()

        if epoch == 1 or epoch % log_interval == 0 or epoch == epochs:
            model.eval()
            with torch.no_grad():
                eval_outputs = model(x, adj_spatial, adj_expr)
                embedding = eval_outputs["embedding"].detach().cpu().numpy()
                q_fused = eval_outputs["q_fused"].detach().cpu().numpy()
            metrics = evaluate_embeddings(
                embedding,
                q_fused,
                labels,
                label_mask,
                n_clusters,
                seed,
                adata,
                refine_radius,
                mclust_model,
            )

            score = resolve_checkpoint_score(
                selection_metric=selection_metric,
                losses=losses,
                metrics=metrics,
                epoch=epoch,
                epochs=epochs,
            )

            if score > best_score:
                best_score = score
                best_metrics = metrics
                best_embedding = embedding.copy()
                best_q = q_fused.copy()

            print(
                f"[Train] epoch={epoch:03d} "
                f"loss={losses['total'].item():.4f} "
                f"inst={losses['instance'].item():.4f} "
                f"clu={losses['cluster'].item():.4f} "
                f"rec={losses['recon'].item():.4f} "
                f"smooth={losses['smooth'].item():.4f} "
                f"proto={losses['proto'].item():.4f} "
                f"ari_kmeans={metrics['ari_kmeans']} "
                f"ari_mclust={metrics['ari_mclust']} "
                f"ari_refined={metrics['ari_refined']} "
                f"ari_head={metrics['ari_head']}"
            )

    if best_embedding is None or best_q is None:
        model.eval()
        with torch.no_grad():
            outputs = model(x, adj_spatial, adj_expr)
            best_embedding = outputs["embedding"].detach().cpu().numpy()
            best_q = outputs["q_fused"].detach().cpu().numpy()
        best_metrics = evaluate_embeddings(
            best_embedding,
            best_q,
            labels,
            label_mask,
            n_clusters,
            seed,
            adata,
            refine_radius,
            mclust_model,
        )

    return best_metrics, best_embedding, best_q


def save_results(
    output_dir: Path,
    metrics: Dict[str, Optional[float]],
    embedding: np.ndarray,
    q_fused: np.ndarray,
    args: argparse.Namespace,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    np.save(output_dir / "embedding.npy", embedding)
    np.save(output_dir / "q_fused.npy", q_fused)
    with open(output_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    with open(output_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train official spCLUE backbone with SPP losses")
    parser.add_argument("--sample-id", default="151507")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output-dir", default="results_spclue_spp")
    parser.add_argument("--label-key", default="sce.layer_guess")
    parser.add_argument("--n-clusters", type=int, default=None)
    parser.add_argument("--pca-dim", type=int, default=200)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--embed-dim", type=int, default=24)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--graph-corr", type=float, default=0.4)
    parser.add_argument("--n-neighbors", type=int, default=12)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--kappa", type=float, default=0.1)
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument("--gamma", type=float, default=1.0)
    parser.add_argument("--lambda-smooth", type=float, default=0.1)
    parser.add_argument("--lambda-proto", type=float, default=0.1)
    parser.add_argument("--tau", type=float, default=0.5)
    parser.add_argument("--proto-confidence", type=float, default=0.25)
    parser.add_argument("--proto-mode", choices=["soft_q", "kmeans"], default="kmeans")
    parser.add_argument("--proto-update-interval", type=int, default=10)
    parser.add_argument("--proto-margin", type=float, default=0.05)
    parser.add_argument("--proto-start-epoch", type=int, default=20)
    parser.add_argument("--eval-refine-radius", type=int, default=30)
    parser.add_argument("--mclust-model", default="EEE")
    parser.add_argument(
        "--selection-metric",
        choices=["loss", "final", "ari_kmeans", "ari_mclust", "ari_refined", "ari_head"],
        default="loss",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--log-interval", type=int, default=20)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    adata, x_np, labels = load_preprocessed_sample(
        sample_id=args.sample_id,
        data_dir=args.data_dir,
        pca_dim=args.pca_dim,
        label_key=args.label_key,
    )
    if args.n_clusters is None:
        if labels is None:
            raise ValueError("`--n-clusters` is required when labels are unavailable.")
        n_clusters = int(len(np.unique(labels)))
    else:
        n_clusters = args.n_clusters

    print(f"Sample: {args.sample_id}")
    print(f"Spots: {adata.n_obs}, Input dim: {x_np.shape[1]}, Clusters: {n_clusters}")

    adj_spatial, adj_expr = prepare_official_graphs(adata, n_neighbors=args.n_neighbors)

    device = torch.device(args.device)
    x = torch.tensor(x_np, dtype=torch.float32, device=device)
    adj_spatial = adj_spatial.to(device)
    adj_expr = adj_expr.to(device)

    model = SpCLUEBackbone(
        dim_input=x.shape[1],
        dim_hidden=args.hidden_dim,
        dim_embed=args.embed_dim,
        n_clusters=n_clusters,
        dropout=args.dropout,
        graph_corr=args.graph_corr,
    ).to(device)

    loss_fn = SpCLUESPPLoss(
        n_clusters=n_clusters,
        device=device,
        kappa=args.kappa,
        beta=args.beta,
        gamma=args.gamma,
        lambda_smooth=args.lambda_smooth,
        lambda_proto=args.lambda_proto,
        tau=args.tau,
        proto_confidence=args.proto_confidence,
    ).to(device)

    metrics, embedding, q_fused = train(
        model=model,
        loss_fn=loss_fn,
        x=x,
        adj_spatial=adj_spatial,
        adj_expr=adj_expr,
        epochs=args.epochs,
        lr=args.lr,
        proto_start_epoch=args.proto_start_epoch,
        proto_mode=args.proto_mode,
        proto_update_interval=args.proto_update_interval,
        proto_margin=args.proto_margin,
        adata=adata,
        refine_radius=args.eval_refine_radius,
        labels=labels,
        label_mask=None,
        n_clusters=n_clusters,
        seed=args.seed,
        log_interval=args.log_interval,
        selection_metric=args.selection_metric,
        mclust_model=args.mclust_model,
    )

    result_dir = Path(args.output_dir) / args.sample_id
    save_results(result_dir, metrics, embedding, q_fused, args)
    print(f"Saved results to: {result_dir}")
    print(f"Metrics: {metrics}")


if __name__ == "__main__":
    main()
