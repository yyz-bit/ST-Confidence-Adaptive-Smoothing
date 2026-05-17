import argparse
import csv
import json
import sys
import time
from pathlib import Path
from statistics import mean
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import LabelEncoder

from train_spclue_spp import run_mclust, set_seed


THIRD_PARTY_SPCLUE = Path(__file__).resolve().parent / "third_party" / "spCLUE-main"
if str(THIRD_PARTY_SPCLUE) not in sys.path:
    sys.path.insert(0, str(THIRD_PARTY_SPCLUE))

THIRD_PARTY_STAGATE = Path(__file__).resolve().parent / "third_party" / "STAGATE_pyG"
if str(THIRD_PARTY_STAGATE) not in sys.path:
    sys.path.insert(0, str(THIRD_PARTY_STAGATE))

from spCLUE.preprocess import preprocess as official_preprocess  # noqa: E402
from spCLUE.utils import refine_label  # noqa: E402
try:
    from STAGATE_pyG import Cal_Spatial_Net  # noqa: E402
except ModuleNotFoundError:
    def Cal_Spatial_Net(
        adata: sc.AnnData,
        rad_cutoff: Optional[float] = None,
        k_cutoff: Optional[int] = None,
        model: str = "Radius",
        verbose: bool = True,
    ) -> None:
        """Minimal Spatial_Net builder used when STAGATE_pyG deps are unavailable."""
        if "spatial" not in adata.obsm:
            raise KeyError("Expected adata.obsm['spatial'] to build Spatial_Net.")

        coords = np.asarray(adata.obsm["spatial"], dtype=np.float32)
        cell_names = np.asarray(adata.obs_names)
        rows: List[int] = []
        cols: List[int] = []
        dists_out: List[float] = []

        if model == "Radius":
            if rad_cutoff is None:
                raise ValueError("rad_cutoff is required for Radius graph.")
            nbrs = NearestNeighbors(radius=float(rad_cutoff)).fit(coords)
            distances, indices = nbrs.radius_neighbors(coords, return_distance=True)
            for i, (dist_i, ind_i) in enumerate(zip(distances, indices)):
                for dist, j in zip(dist_i, ind_i):
                    if i == int(j):
                        continue
                    rows.append(i)
                    cols.append(int(j))
                    dists_out.append(float(dist))
        elif model == "KNN":
            if k_cutoff is None:
                raise ValueError("k_cutoff is required for KNN graph.")
            n_neighbors = min(int(k_cutoff) + 1, coords.shape[0])
            nbrs = NearestNeighbors(n_neighbors=n_neighbors).fit(coords)
            distances, indices = nbrs.kneighbors(coords, return_distance=True)
            for i, (dist_i, ind_i) in enumerate(zip(distances, indices)):
                for dist, j in zip(dist_i, ind_i):
                    if i == int(j):
                        continue
                    rows.append(i)
                    cols.append(int(j))
                    dists_out.append(float(dist))
        else:
            raise ValueError(f"Unsupported graph model: {model}")

        adata.uns["Spatial_Net"] = pd.DataFrame(
            {
                "Cell1": cell_names[np.asarray(rows, dtype=np.int64)],
                "Cell2": cell_names[np.asarray(cols, dtype=np.int64)],
                "Distance": dists_out,
            }
        )
        if verbose:
            print(f"The graph contains {len(rows)} edges, {adata.n_obs} cells.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Post-process STAGATE embeddings with boundary-aware adaptive smoothing."
    )
    parser.add_argument("--samples", nargs="+", default=["151507", "151508", "151509"])
    parser.add_argument("--data-dir", default="data/raw")
    parser.add_argument("--backbone-dir", default="results_stagate_fair_dlpfc_151507_151509")
    parser.add_argument("--output-dir", default="results_stagate_postproc_adaptive_smooth_fair_dlpfc")
    parser.add_argument("--label-key", default="sce.layer_guess")
    parser.add_argument("--graph-model", choices=["Radius", "KNN"], default="Radius")
    parser.add_argument("--rad-cutoff", type=float, default=150.0)
    parser.add_argument("--k-cutoff", type=int, default=12)
    parser.add_argument("--alpha-min", type=float, default=0.02)
    parser.add_argument("--alpha-max", type=float, default=0.20)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--same-label-scale", type=float, default=1.0)
    parser.add_argument("--cross-label-scale", type=float, default=0.15)
    parser.add_argument("--sim-power", type=float, default=2.0)
    parser.add_argument("--sim-floor", type=float, default=0.05)
    parser.add_argument("--confidence-mode", choices=["neighbor", "margin", "hybrid"], default="neighbor")
    parser.add_argument(
        "--confidence-transform",
        choices=["identity", "mv_gate"],
        default="identity",
        help=(
            "identity keeps the original confidence. mv_gate uses a spCLUE-inspired "
            "multi-view gate priority p=(1-margin_confidence)*view_consistency and "
            "passes 1-p to the existing adaptive smoother."
        ),
    )
    parser.add_argument("--neighbor-weight", type=float, default=0.5)
    parser.add_argument("--margin-weight", type=float, default=0.5)
    parser.add_argument("--strength-candidates", nargs="+", type=float, default=[1.0])
    parser.add_argument("--cluster-seeds", nargs="+", type=int, default=[0])
    parser.add_argument(
        "--selection-metric",
        choices=["fixed", "silhouette", "spatial", "hybrid", "stability", "hybrid_stability"],
        default="fixed",
    )
    parser.add_argument("--selection-spatial-weight", type=float, default=0.2)
    parser.add_argument("--selection-stability-weight", type=float, default=0.5)
    parser.add_argument(
        "--uncertain-frac",
        type=float,
        default=1.0,
        help="Only smooth the lowest-confidence fraction of spots. 1.0 means all spots.",
    )
    parser.add_argument(
        "--uncertain-frac-auto-threshold",
        type=float,
        default=-1.0,
        help="Enable sample-adaptive uncertain-frac selection when >= 0.",
    )
    parser.add_argument(
        "--uncertain-frac-low",
        type=float,
        default=0.30,
        help="uncertain-frac used when mean confidence is below the auto threshold.",
    )
    parser.add_argument(
        "--uncertain-frac-high",
        type=float,
        default=1.0,
        help="uncertain-frac used when mean confidence is at or above the auto threshold.",
    )
    parser.add_argument("--use-self-loop", action="store_true")
    parser.add_argument("--eval-refine-radius", type=int, default=30)
    parser.add_argument("--mclust-model", default="EEE")
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def load_raw_official_sample(
    sample_id: str,
    data_dir: str,
    label_key: str,
) -> Tuple[sc.AnnData, Optional[np.ndarray], Optional[np.ndarray]]:
    adata_path = Path(data_dir) / f"{sample_id}.h5ad"
    if not adata_path.exists():
        raise FileNotFoundError(f"Raw sample not found: {adata_path}")

    adata = sc.read_h5ad(str(adata_path))
    adata.var_names_make_unique()
    adata = official_preprocess(adata)

    labels = None
    label_mask = None
    if label_key in adata.obs:
        label_mask = ~adata.obs[label_key].isna().to_numpy()
        labels = np.full(adata.n_obs, fill_value=-1, dtype=np.int64)
        if label_mask.any():
            encoder = LabelEncoder()
            labels[label_mask] = encoder.fit_transform(adata.obs.loc[label_mask, label_key].to_numpy())

    return adata, labels, label_mask


def build_graph_edges(adata: sc.AnnData) -> Tuple[np.ndarray, np.ndarray]:
    graph_df = adata.uns["Spatial_Net"].copy()
    cells = np.asarray(adata.obs_names)
    cell_to_idx = dict(zip(cells, range(len(cells))))
    row = graph_df["Cell1"].map(cell_to_idx).to_numpy(dtype=np.int64)
    col = graph_df["Cell2"].map(cell_to_idx).to_numpy(dtype=np.int64)
    return row, col


def build_confidence(
    n_nodes: int,
    row: np.ndarray,
    col: np.ndarray,
    init_labels: np.ndarray,
) -> np.ndarray:
    same = (init_labels[row] == init_labels[col]).astype(np.float32)

    all_row = np.concatenate([row, col])
    all_same = np.concatenate([same, same])

    total = np.bincount(all_row, minlength=n_nodes).astype(np.float32)
    same_total = np.bincount(all_row, weights=all_same, minlength=n_nodes).astype(np.float32)
    confidence = same_total / np.maximum(total, 1.0)
    return confidence.astype(np.float32)


def build_margin_confidence(
    embedding: np.ndarray,
    init_labels: np.ndarray,
    n_clusters: int,
) -> np.ndarray:
    z = np.asarray(embedding, dtype=np.float32)
    unique_labels = np.arange(n_clusters, dtype=np.int64)

    centroids = []
    for label in unique_labels:
        mask = init_labels == label
        if mask.any():
            centroids.append(z[mask].mean(axis=0))
        else:
            centroids.append(z.mean(axis=0))
    centroids = np.asarray(centroids, dtype=np.float32)

    diff = z[:, None, :] - centroids[None, :, :]
    distances = np.sum(diff * diff, axis=2)

    assigned_distance = distances[np.arange(z.shape[0]), init_labels]
    large_value = np.finfo(np.float32).max
    other_distances = distances.copy()
    other_distances[np.arange(z.shape[0]), init_labels] = large_value
    second_distance = other_distances.min(axis=1)

    margin = (second_distance - assigned_distance) / np.maximum(second_distance, 1e-8)
    margin = np.clip(margin, 0.0, 1.0)
    return margin.astype(np.float32)


def build_view_consistency(
    n_nodes: int,
    row: np.ndarray,
    col: np.ndarray,
    embedding: np.ndarray,
) -> np.ndarray:
    """Average latent-space similarity between each spot and its spatial neighbors."""
    z = np.asarray(embedding, dtype=np.float32)
    z = z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-8)

    cosine = np.sum(z[row] * z[col], axis=1)
    similarity = np.clip((cosine + 1.0) * 0.5, 0.0, 1.0).astype(np.float32)

    all_src = np.concatenate([row, col])
    all_sim = np.concatenate([similarity, similarity])
    total = np.bincount(all_src, minlength=n_nodes).astype(np.float32)
    sim_total = np.bincount(all_src, weights=all_sim, minlength=n_nodes).astype(np.float32)
    consistency = sim_total / np.maximum(total, 1.0)
    return np.clip(consistency, 0.0, 1.0).astype(np.float32)


def combine_confidence(
    neighbor_confidence: np.ndarray,
    margin_confidence: np.ndarray,
    mode: str,
    neighbor_weight: float,
    margin_weight: float,
) -> np.ndarray:
    if mode == "neighbor":
        return neighbor_confidence.astype(np.float32)
    if mode == "margin":
        return margin_confidence.astype(np.float32)

    total_weight = max(neighbor_weight + margin_weight, 1e-8)
    neighbor_ratio = neighbor_weight / total_weight
    margin_ratio = margin_weight / total_weight
    combined = neighbor_ratio * neighbor_confidence + margin_ratio * margin_confidence
    return np.clip(combined, 0.0, 1.0).astype(np.float32)


def build_weighted_norm_adj(
    n_nodes: int,
    row: np.ndarray,
    col: np.ndarray,
    embedding: np.ndarray,
    init_labels: np.ndarray,
    same_label_scale: float,
    cross_label_scale: float,
    sim_power: float,
    sim_floor: float,
    use_self_loop: bool,
) -> sp.csr_matrix:
    z = np.asarray(embedding, dtype=np.float32)
    z = z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-8)

    cosine = np.sum(z[row] * z[col], axis=1)
    cosine = np.clip((cosine + 1.0) * 0.5, 0.0, 1.0)
    sim_weight = np.maximum(cosine, sim_floor) ** sim_power

    label_scale = np.where(
        init_labels[row] == init_labels[col],
        same_label_scale,
        cross_label_scale,
    ).astype(np.float32)
    values = (sim_weight * label_scale).astype(np.float32)

    row_all = np.concatenate([row, col])
    col_all = np.concatenate([col, row])
    val_all = np.concatenate([values, values])
    adj = sp.coo_matrix((val_all, (row_all, col_all)), shape=(n_nodes, n_nodes))
    if use_self_loop:
        adj = adj + sp.eye(n_nodes, dtype=np.float32)

    degree = np.asarray(adj.sum(axis=1)).flatten()
    degree_inv_sqrt = np.power(degree + 1e-12, -0.5)
    degree_inv_sqrt[np.isinf(degree_inv_sqrt)] = 0.0
    d_mat = sp.diags(degree_inv_sqrt)
    return (d_mat @ adj @ d_mat).tocsr()


def adaptive_smooth(
    embedding: np.ndarray,
    adj_norm: sp.csr_matrix,
    confidence: np.ndarray,
    alpha_min: float,
    alpha_max: float,
    steps: int,
    strength: float,
    uncertain_frac: float,
) -> Tuple[np.ndarray, np.ndarray]:
    h = np.asarray(embedding, dtype=np.float32).copy()
    confidence = np.asarray(confidence, dtype=np.float32)
    alpha = alpha_min + (alpha_max - alpha_min) * (1.0 - confidence)
    alpha = np.clip(alpha * float(strength), 0.0, 1.0)
    if uncertain_frac < 1.0:
        frac = min(max(float(uncertain_frac), 0.0), 1.0)
        threshold = float(np.quantile(confidence, frac))
        active_mask = confidence <= threshold
        alpha = alpha * active_mask.astype(np.float32)
    alpha = alpha[:, None].astype(np.float32)

    for _ in range(steps):
        neighbor_msg = adj_norm.dot(h).astype(np.float32)
        h = h + alpha * (neighbor_msg - h)
    return h.astype(np.float32), alpha[:, 0]


def run_mclust_partitions(
    embedding: np.ndarray,
    n_clusters: int,
    cluster_seeds: List[int],
    mclust_model: str,
) -> List[np.ndarray]:
    partitions: List[np.ndarray] = []
    for seed in cluster_seeds:
        partitions.append(run_mclust(embedding, n_clusters, seed, model_name=mclust_model))
    return partitions


def summarize_partition_consensus(partitions: List[np.ndarray]) -> Tuple[np.ndarray, float, float]:
    if not partitions:
        raise ValueError("Expected at least one partition for consensus.")
    if len(partitions) == 1:
        return partitions[0], 1.0, 1.0

    n_parts = len(partitions)
    agreement = np.eye(n_parts, dtype=np.float32)
    for i in range(n_parts):
        for j in range(i + 1, n_parts):
            ari = float(adjusted_rand_score(partitions[i], partitions[j]))
            agreement[i, j] = ari
            agreement[j, i] = ari

    mean_agreement = (agreement.sum(axis=1) - 1.0) / max(n_parts - 1, 1)
    best_idx = int(np.argmax(mean_agreement))
    return partitions[best_idx], float(mean_agreement.mean()), float(mean_agreement[best_idx])


def evaluate_from_prediction(
    pred_mclust: np.ndarray,
    labels: np.ndarray,
    label_mask: np.ndarray,
    adata: sc.AnnData,
    refine_radius: int,
    consensus_stability: float,
    consensus_support: float,
) -> Dict[str, Optional[float]]:
    adata_eval = adata.copy()
    adata_eval.obs["mclust"] = pred_mclust.astype(str)
    pred_refined = refine_label(adata_eval, radius=refine_radius, key="mclust")

    labels_eval = labels[label_mask]
    pred_mclust_eval = pred_mclust[label_mask]
    pred_refined_eval = np.asarray(pred_refined)[label_mask]

    return {
        "ari_mclust": float(adjusted_rand_score(labels_eval, pred_mclust_eval)),
        "nmi_mclust": float(normalized_mutual_info_score(labels_eval, pred_mclust_eval)),
        "ari_refined": float(adjusted_rand_score(labels_eval, pred_refined_eval)),
        "nmi_refined": float(normalized_mutual_info_score(labels_eval, pred_refined_eval)),
        "cluster_stability": consensus_stability,
        "cluster_support": consensus_support,
    }


def spatial_coherence_score(
    row: np.ndarray,
    col: np.ndarray,
    pred_labels: np.ndarray,
) -> float:
    same = (pred_labels[row] == pred_labels[col]).astype(np.float32)
    return float(same.mean()) if same.size else 0.0


def unsupervised_selection_score(
    embedding: np.ndarray,
    pred_labels: np.ndarray,
    row: np.ndarray,
    col: np.ndarray,
    cluster_stability: float,
    metric: str,
    spatial_weight: float,
    stability_weight: float,
) -> Tuple[float, Dict[str, float]]:
    if metric == "fixed":
        return 0.0, {
            "silhouette": 0.0,
            "spatial_coherence": 0.0,
            "cluster_stability": cluster_stability,
            "selection_score": 0.0,
        }

    silhouette = 0.0
    unique_clusters = np.unique(pred_labels)
    if 1 < unique_clusters.shape[0] < embedding.shape[0]:
        silhouette = float(silhouette_score(embedding, pred_labels, metric="euclidean"))

    spatial_coherence = spatial_coherence_score(row=row, col=col, pred_labels=pred_labels)

    if metric == "silhouette":
        score = silhouette
    elif metric == "spatial":
        score = spatial_coherence
    elif metric == "stability":
        score = cluster_stability
    elif metric == "hybrid_stability":
        score = silhouette + spatial_weight * spatial_coherence + stability_weight * cluster_stability
    else:
        score = silhouette + spatial_weight * spatial_coherence

    return score, {
        "silhouette": silhouette,
        "spatial_coherence": spatial_coherence,
        "cluster_stability": cluster_stability,
        "selection_score": float(score),
    }


def save_sample_output(
    sample_output_dir: Path,
    baseline_embedding: np.ndarray,
    adaptive_embedding: np.ndarray,
    node_confidence: np.ndarray,
    node_alpha: np.ndarray,
    metrics: Dict[str, object],
    candidate_rows: List[Dict[str, float]],
    args: argparse.Namespace,
    sample_id: str,
    n_clusters: int,
) -> None:
    sample_output_dir.mkdir(parents=True, exist_ok=True)
    np.save(sample_output_dir / "baseline_embedding.npy", baseline_embedding)
    np.save(sample_output_dir / "adaptive_embedding.npy", adaptive_embedding)
    np.save(sample_output_dir / "node_confidence.npy", node_confidence)
    np.save(sample_output_dir / "node_alpha.npy", node_alpha)

    with open(sample_output_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    with open(sample_output_dir / "selection_candidates.json", "w", encoding="utf-8") as f:
        json.dump(candidate_rows, f, indent=2)

    with open(sample_output_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "sample_id": sample_id,
                "n_clusters": n_clusters,
                "preprocess": "spCLUE.preprocess",
                "backbone": "STAGATE cached embedding",
                "postprocess": "boundary-aware adaptive smoothing",
                **vars(args),
            },
            f,
            indent=2,
        )


def run_one_sample(sample_id: str, args: argparse.Namespace) -> Dict[str, Optional[float]]:
    set_seed(args.seed)
    adata, labels, label_mask = load_raw_official_sample(
        sample_id=sample_id,
        data_dir=args.data_dir,
        label_key=args.label_key,
    )
    if labels is None or label_mask is None or int(label_mask.sum()) == 0:
        raise ValueError(f"Labels not found for sample {sample_id}; cannot compute ARI/NMI.")

    n_clusters = int(len(np.unique(labels[label_mask])))
    print("=" * 80)
    print(
        f"STAGATE adaptive postproc fair run sample {sample_id}: "
        f"spots={adata.n_obs}, labeled={int(label_mask.sum())}, clusters={n_clusters}"
    )
    print("=" * 80)

    if args.graph_model == "Radius":
        Cal_Spatial_Net(adata, rad_cutoff=args.rad_cutoff, model=args.graph_model)
    else:
        Cal_Spatial_Net(adata, k_cutoff=args.k_cutoff, model=args.graph_model)

    backbone_path = Path(args.backbone_dir) / sample_id / "embedding.npy"
    if not backbone_path.exists():
        raise FileNotFoundError(f"Backbone embedding not found: {backbone_path}")

    t0 = time.time()
    baseline_embedding = np.asarray(np.load(backbone_path), dtype=np.float32)
    baseline_partitions = run_mclust_partitions(
        embedding=baseline_embedding,
        n_clusters=n_clusters,
        cluster_seeds=args.cluster_seeds,
        mclust_model=args.mclust_model,
    )
    baseline_pred, baseline_stability, baseline_support = summarize_partition_consensus(baseline_partitions)
    baseline_metrics = evaluate_from_prediction(
        pred_mclust=baseline_pred,
        labels=labels,
        label_mask=label_mask,
        adata=adata,
        refine_radius=args.eval_refine_radius,
        consensus_stability=baseline_stability,
        consensus_support=baseline_support,
    )

    init_pred = baseline_pred
    row, col = build_graph_edges(adata)
    neighbor_confidence = build_confidence(adata.n_obs, row, col, init_pred)
    margin_confidence = build_margin_confidence(
        embedding=baseline_embedding,
        init_labels=init_pred,
        n_clusters=n_clusters,
    )
    confidence = combine_confidence(
        neighbor_confidence=neighbor_confidence,
        margin_confidence=margin_confidence,
        mode=args.confidence_mode,
        neighbor_weight=args.neighbor_weight,
        margin_weight=args.margin_weight,
    )
    view_consistency = build_view_consistency(
        n_nodes=adata.n_obs,
        row=row,
        col=col,
        embedding=baseline_embedding,
    )
    smooth_priority = 1.0 - confidence
    auto_reference_confidence = confidence
    if args.confidence_transform == "mv_gate":
        smooth_priority = (1.0 - margin_confidence) * view_consistency
        confidence = np.clip(1.0 - smooth_priority, 0.0, 1.0).astype(np.float32)
        auto_reference_confidence = margin_confidence

    effective_uncertain_frac = float(args.uncertain_frac)
    if args.uncertain_frac_auto_threshold >= 0.0:
        if float(auto_reference_confidence.mean()) < float(args.uncertain_frac_auto_threshold):
            effective_uncertain_frac = float(args.uncertain_frac_low)
        else:
            effective_uncertain_frac = float(args.uncertain_frac_high)
    adj_norm = build_weighted_norm_adj(
        n_nodes=adata.n_obs,
        row=row,
        col=col,
        embedding=baseline_embedding,
        init_labels=init_pred,
        same_label_scale=args.same_label_scale,
        cross_label_scale=args.cross_label_scale,
        sim_power=args.sim_power,
        sim_floor=args.sim_floor,
        use_self_loop=args.use_self_loop,
    )
    candidate_rows: List[Dict[str, float]] = []
    best_embedding = baseline_embedding.copy()
    best_alpha = np.zeros(adata.n_obs, dtype=np.float32)
    best_strength = 1.0
    best_selection_score = float("-inf")

    for strength in args.strength_candidates:
        candidate_embedding, candidate_alpha = adaptive_smooth(
            embedding=baseline_embedding,
            adj_norm=adj_norm,
            confidence=confidence,
            alpha_min=args.alpha_min,
            alpha_max=args.alpha_max,
            steps=args.steps,
            strength=strength,
            uncertain_frac=effective_uncertain_frac,
        )

        if args.selection_metric == "fixed":
            candidate_stability = 0.0
            candidate_support = 0.0
            selection_info = {
                "silhouette": 0.0,
                "spatial_coherence": 0.0,
                "cluster_stability": 0.0,
                "selection_score": float(strength),
            }
            selection_score = float(strength)
        else:
            candidate_partitions = run_mclust_partitions(
                embedding=candidate_embedding,
                n_clusters=n_clusters,
                cluster_seeds=args.cluster_seeds,
                mclust_model=args.mclust_model,
            )
            candidate_pred, candidate_stability, candidate_support = summarize_partition_consensus(candidate_partitions)
            selection_score, selection_info = unsupervised_selection_score(
                embedding=candidate_embedding,
                pred_labels=candidate_pred,
                row=row,
                col=col,
                cluster_stability=candidate_stability,
                metric=args.selection_metric,
                spatial_weight=args.selection_spatial_weight,
                stability_weight=args.selection_stability_weight,
            )

        candidate_row = {
            "strength": float(strength),
            "uncertain_frac": effective_uncertain_frac,
            "alpha_mean": float(candidate_alpha.mean()),
            "cluster_support": float(candidate_support) if args.selection_metric != "fixed" else 0.0,
            **selection_info,
        }
        candidate_rows.append(candidate_row)

        if selection_score > best_selection_score:
            best_selection_score = selection_score
            best_embedding = candidate_embedding
            best_alpha = candidate_alpha
            best_strength = float(strength)

    best_partitions = run_mclust_partitions(
        embedding=best_embedding,
        n_clusters=n_clusters,
        cluster_seeds=args.cluster_seeds,
        mclust_model=args.mclust_model,
    )
    best_pred, best_stability, best_support = summarize_partition_consensus(best_partitions)
    adaptive_metrics = evaluate_from_prediction(
        pred_mclust=best_pred,
        labels=labels,
        label_mask=label_mask,
        adata=adata,
        refine_radius=args.eval_refine_radius,
        consensus_stability=best_stability,
        consensus_support=best_support,
    )
    elapsed = time.time() - t0

    metrics_payload = {
        "baseline": baseline_metrics,
        "adaptive": adaptive_metrics,
        "confidence_mode": args.confidence_mode,
        "confidence_transform": args.confidence_transform,
        "selected_strength": best_strength,
        "selection_metric": args.selection_metric,
        "selection_score": float(best_selection_score),
        "effective_uncertain_frac": effective_uncertain_frac,
        "confidence_mean": float(confidence.mean()),
        "confidence_std": float(confidence.std()),
        "auto_reference_confidence_mean": float(auto_reference_confidence.mean()),
        "neighbor_confidence_mean": float(neighbor_confidence.mean()),
        "margin_confidence_mean": float(margin_confidence.mean()),
        "view_consistency_mean": float(view_consistency.mean()),
        "smooth_priority_mean": float(smooth_priority.mean()),
        "alpha_mean": float(best_alpha.mean()),
        "alpha_std": float(best_alpha.std()),
        "delta_vs_baseline_ari_refined": float(adaptive_metrics["ari_refined"] - baseline_metrics["ari_refined"]),
    }

    sample_output_dir = Path(args.output_dir) / sample_id
    save_sample_output(
        sample_output_dir=sample_output_dir,
        baseline_embedding=baseline_embedding,
        adaptive_embedding=best_embedding,
        node_confidence=confidence,
        node_alpha=best_alpha,
        metrics=metrics_payload,
        candidate_rows=candidate_rows,
        args=args,
        sample_id=sample_id,
        n_clusters=n_clusters,
    )

    return {
        "sample_id": sample_id,
        "n_spots": float(adata.n_obs),
        "n_labeled": float(label_mask.sum()),
        "n_clusters": float(n_clusters),
        "baseline_ari_refined": baseline_metrics["ari_refined"],
        "adaptive_ari_refined": adaptive_metrics["ari_refined"],
        "delta_vs_baseline": metrics_payload["delta_vs_baseline_ari_refined"],
        "confidence_mean": metrics_payload["confidence_mean"],
        "effective_uncertain_frac": metrics_payload["effective_uncertain_frac"],
        "alpha_mean": metrics_payload["alpha_mean"],
        "time_sec": float(elapsed),
    }


def write_summary(output_dir: Path, rows: List[Dict[str, Optional[float]]]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    metric_keys = [
        "baseline_ari_refined",
        "adaptive_ari_refined",
        "delta_vs_baseline",
        "confidence_mean",
        "effective_uncertain_frac",
        "alpha_mean",
        "time_sec",
    ]
    averages = {}
    for key in metric_keys:
        values = [row[key] for row in rows if row.get(key) is not None]
        averages[key] = mean(values) if values else None

    with open(output_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump({"rows": rows, "mean": averages}, f, indent=2)

    with open(output_dir / "summary.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["sample_id", "n_spots", "n_labeled", "n_clusters", *metric_keys],
        )
        writer.writeheader()
        writer.writerows(rows)
        writer.writerow({"sample_id": "mean", "n_spots": "", "n_labeled": "", "n_clusters": "", **averages})


def main() -> None:
    args = parse_args()
    rows = []
    for sample_id in args.samples:
        row = run_one_sample(sample_id, args)
        rows.append(row)
        print(
            f"sample={sample_id} "
            f"baseline_ari={row['baseline_ari_refined']:.4f} "
            f"adaptive_ari={row['adaptive_ari_refined']:.4f} "
            f"delta={row['delta_vs_baseline']:.4f} "
            f"conf={row['confidence_mean']:.4f} "
            f"ufrac={row['effective_uncertain_frac']:.2f} "
            f"alpha={row['alpha_mean']:.4f} "
            f"time={row['time_sec']:.1f}s"
        )
    write_summary(Path(args.output_dir), rows)


if __name__ == "__main__":
    main()
