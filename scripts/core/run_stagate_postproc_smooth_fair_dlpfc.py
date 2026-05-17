import argparse
import csv
import json
import sys
import time
from pathlib import Path
from statistics import mean
from typing import Dict, List, Optional, Tuple

import numpy as np
import scanpy as sc
import scipy.sparse as sp
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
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
from STAGATE_pyG import Cal_Spatial_Net  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Post-process STAGATE embeddings with Laplacian smoothing under the same fair evaluation protocol."
    )
    parser.add_argument("--samples", nargs="+", default=["151507", "151508", "151509"])
    parser.add_argument("--data-dir", default="data/raw")
    parser.add_argument("--backbone-dir", default="results_stagate_fair_dlpfc_151507_151509")
    parser.add_argument("--output-dir", default="results_stagate_postproc_smooth_fair_dlpfc")
    parser.add_argument("--label-key", default="sce.layer_guess")
    parser.add_argument("--graph-model", choices=["Radius", "KNN"], default="Radius")
    parser.add_argument("--rad-cutoff", type=float, default=150.0)
    parser.add_argument("--k-cutoff", type=int, default=12)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--steps", type=int, default=5)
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


def build_norm_adj(
    adata: sc.AnnData,
    use_self_loop: bool,
) -> sp.csr_matrix:
    graph_df = adata.uns["Spatial_Net"].copy()
    cells = np.asarray(adata.obs_names)
    cell_to_idx = dict(zip(cells, range(len(cells))))
    row = graph_df["Cell1"].map(cell_to_idx).to_numpy(dtype=np.int64)
    col = graph_df["Cell2"].map(cell_to_idx).to_numpy(dtype=np.int64)
    values = np.ones(len(row), dtype=np.float32)

    adj = sp.coo_matrix((values, (row, col)), shape=(adata.n_obs, adata.n_obs))
    adj = adj.maximum(adj.T)
    if use_self_loop:
        adj = adj + sp.eye(adj.shape[0], dtype=np.float32)

    degree = np.asarray(adj.sum(axis=1)).flatten()
    degree_inv_sqrt = np.power(degree + 1e-12, -0.5)
    degree_inv_sqrt[np.isinf(degree_inv_sqrt)] = 0.0
    d_mat = sp.diags(degree_inv_sqrt)
    adj_norm = (d_mat @ adj @ d_mat).tocsr()
    return adj_norm


def laplacian_smooth(
    embedding: np.ndarray,
    adj_norm: sp.csr_matrix,
    alpha: float,
    steps: int,
) -> np.ndarray:
    h = np.asarray(embedding, dtype=np.float32).copy()
    z0 = h.copy()
    for _ in range(steps):
        h = (1.0 - alpha) * h + alpha * adj_norm.dot(h)
    return h.astype(np.float32), z0


def evaluate(
    embedding: np.ndarray,
    labels: np.ndarray,
    label_mask: np.ndarray,
    n_clusters: int,
    seed: int,
    adata: sc.AnnData,
    refine_radius: int,
    mclust_model: str,
) -> Dict[str, Optional[float]]:
    pred_mclust = run_mclust(embedding, n_clusters, seed, model_name=mclust_model)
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
    }


def save_sample_output(
    sample_output_dir: Path,
    baseline_embedding: np.ndarray,
    smoothed_embedding: np.ndarray,
    metrics: Dict[str, object],
    args: argparse.Namespace,
    sample_id: str,
    n_clusters: int,
) -> None:
    sample_output_dir.mkdir(parents=True, exist_ok=True)
    np.save(sample_output_dir / "baseline_embedding.npy", baseline_embedding)
    np.save(sample_output_dir / "smoothed_embedding.npy", smoothed_embedding)

    with open(sample_output_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    with open(sample_output_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "sample_id": sample_id,
                "n_clusters": n_clusters,
                "preprocess": "spCLUE.preprocess",
                "backbone": "STAGATE cached embedding",
                "postprocess": "laplacian smoothing",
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
        f"STAGATE postproc smooth fair run sample {sample_id}: "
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
    adj_norm = build_norm_adj(adata, use_self_loop=args.use_self_loop)
    smoothed_embedding, _ = laplacian_smooth(
        embedding=baseline_embedding,
        adj_norm=adj_norm,
        alpha=args.alpha,
        steps=args.steps,
    )

    baseline_metrics = evaluate(
        embedding=baseline_embedding,
        labels=labels,
        label_mask=label_mask,
        n_clusters=n_clusters,
        seed=args.seed,
        adata=adata,
        refine_radius=args.eval_refine_radius,
        mclust_model=args.mclust_model,
    )
    smoothed_metrics = evaluate(
        embedding=smoothed_embedding,
        labels=labels,
        label_mask=label_mask,
        n_clusters=n_clusters,
        seed=args.seed,
        adata=adata,
        refine_radius=args.eval_refine_radius,
        mclust_model=args.mclust_model,
    )
    elapsed = time.time() - t0

    metrics_payload = {
        "baseline": baseline_metrics,
        "smoothed": smoothed_metrics,
        "delta_vs_baseline_ari_refined": float(smoothed_metrics["ari_refined"] - baseline_metrics["ari_refined"]),
    }

    sample_output_dir = Path(args.output_dir) / sample_id
    save_sample_output(
        sample_output_dir=sample_output_dir,
        baseline_embedding=baseline_embedding,
        smoothed_embedding=smoothed_embedding,
        metrics=metrics_payload,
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
        "smoothed_ari_refined": smoothed_metrics["ari_refined"],
        "delta_vs_baseline": metrics_payload["delta_vs_baseline_ari_refined"],
        "time_sec": float(elapsed),
    }


def write_summary(output_dir: Path, rows: List[Dict[str, Optional[float]]]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    metric_keys = [
        "baseline_ari_refined",
        "smoothed_ari_refined",
        "delta_vs_baseline",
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
            f"smoothed_ari={row['smoothed_ari_refined']:.4f} "
            f"delta={row['delta_vs_baseline']:.4f} "
            f"time={row['time_sec']:.1f}s"
        )
    write_summary(Path(args.output_dir), rows)


if __name__ == "__main__":
    main()
