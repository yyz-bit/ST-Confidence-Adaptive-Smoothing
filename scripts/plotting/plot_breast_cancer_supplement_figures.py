from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import scanpy as sc
import seaborn as sns
from matplotlib.colors import ListedColormap
from sklearn.metrics import adjusted_rand_score
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parent
THIRD_PARTY_SPCLUE = ROOT / "third_party" / "spCLUE-main"
if str(THIRD_PARTY_SPCLUE) not in sys.path:
    sys.path.insert(0, str(THIRD_PARTY_SPCLUE))

from spCLUE.utils import refine_label  # noqa: E402
from train_spclue_spp import run_mclust  # noqa: E402


CLUSTER_COLORS = {
    0: "#355070",
    1: "#6D597A",
    2: "#B56576",
    3: "#E56B6F",
    4: "#EAAC8B",
    5: "#7FB069",
}
CLUSTER_DISPLAY = {k: f"K{k + 1}" for k in CLUSTER_COLORS}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot Human Breast Cancer supplemental figures.")
    parser.add_argument(
        "--data-path",
        default="data/Human Breast Cancer/breast_cancer_processed_with_clusters.h5ad",
    )
    parser.add_argument(
        "--image-path",
        default="data/Human Breast Cancer/spatial/tissue_hires_image.png",
    )
    parser.add_argument(
        "--result-dir",
        default="results_stagate_postproc_adaptive_breast_k6_knn12_20260424/breast_cancer_processed_with_clusters",
    )
    parser.add_argument("--label-key", default="cluster_k6")
    parser.add_argument("--cluster-seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--mclust-model", default="EEE")
    parser.add_argument("--refine-radius", type=int, default=30)
    parser.add_argument("--outdir", default="figures_publication_breast_cancer")
    return parser.parse_args()


def configure_theme() -> None:
    sns.set_theme(
        style="white",
        context="paper",
        rc={
            "figure.dpi": 120,
            "savefig.dpi": 300,
            "axes.linewidth": 1.0,
            "font.family": "sans-serif",
            "font.sans-serif": [
                "Microsoft YaHei",
                "SimHei",
                "Noto Sans CJK SC",
                "Source Han Sans SC",
                "Arial Unicode MS",
                "DejaVu Sans",
            ],
            "font.size": 10,
            "axes.labelsize": 11,
            "axes.titlesize": 12,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "axes.unicode_minus": False,
        },
    )


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def save_figure(fig: plt.Figure, outdir: Path, stem: str) -> None:
    for suffix in (".png", ".pdf", ".svg"):
        fig.savefig(outdir / f"{stem}{suffix}", bbox_inches="tight")
    plt.close(fig)


def cluster_palette() -> Tuple[ListedColormap, Dict[int, int]]:
    colors = [CLUSTER_COLORS[idx] for idx in sorted(CLUSTER_COLORS)]
    mapping = {idx: pos for pos, idx in enumerate(sorted(CLUSTER_COLORS))}
    return ListedColormap(colors), mapping


def run_mclust_partitions(
    embedding: np.ndarray,
    n_clusters: int,
    cluster_seeds: List[int],
    mclust_model: str,
) -> List[np.ndarray]:
    return [run_mclust(embedding, n_clusters, seed, model_name=mclust_model) for seed in cluster_seeds]


def summarize_partition_consensus(partitions: List[np.ndarray]) -> np.ndarray:
    if len(partitions) == 1:
        return np.asarray(partitions[0], dtype=np.int64)

    n_parts = len(partitions)
    agreement = np.eye(n_parts, dtype=np.float32)
    for i in range(n_parts):
        for j in range(i + 1, n_parts):
            ari = float(adjusted_rand_score(partitions[i], partitions[j]))
            agreement[i, j] = ari
            agreement[j, i] = ari

    mean_agreement = (agreement.sum(axis=1) - 1.0) / max(n_parts - 1, 1)
    best_idx = int(np.argmax(mean_agreement))
    return np.asarray(partitions[best_idx], dtype=np.int64)


def refined_prediction(
    adata: sc.AnnData,
    embedding: np.ndarray,
    n_clusters: int,
    cluster_seeds: List[int],
    mclust_model: str,
    refine_radius: int,
) -> np.ndarray:
    partitions = run_mclust_partitions(
        embedding=embedding,
        n_clusters=n_clusters,
        cluster_seeds=cluster_seeds,
        mclust_model=mclust_model,
    )
    pred_mclust = summarize_partition_consensus(partitions)
    adata_eval = adata.copy()
    adata_eval.obs["mclust"] = pred_mclust.astype(str)
    pred_refined = np.asarray(refine_label(adata_eval, radius=refine_radius, key="mclust")).astype(np.int64)
    return pred_refined


def align_to_reference(pred_labels: np.ndarray, ref_labels: np.ndarray) -> Tuple[np.ndarray, Dict[int, int]]:
    pred_unique = np.unique(pred_labels)
    ref_unique = np.unique(ref_labels)
    contingency = np.zeros((len(pred_unique), len(ref_unique)), dtype=np.int64)
    for i, pred in enumerate(pred_unique):
        pred_mask = pred_labels == pred
        for j, ref in enumerate(ref_unique):
            contingency[i, j] = int(np.sum(pred_mask & (ref_labels == ref)))

    row_ind, col_ind = linear_sum_assignment(contingency.max() - contingency)
    mapping: Dict[int, int] = {}
    for i, j in zip(row_ind, col_ind):
        mapping[int(pred_unique[i])] = int(ref_unique[j])

    aligned = np.asarray([mapping.get(int(label), int(ref_unique[0])) for label in pred_labels], dtype=np.int64)
    return aligned, mapping


def plot_he_image(ax: plt.Axes, image: np.ndarray, title: str) -> None:
    ax.imshow(image)
    ax.set_title(title, pad=10)
    ax.set_xticks([])
    ax.set_yticks([])
    sns.despine(ax=ax, left=True, bottom=True)


def plot_spatial_labels(
    ax: plt.Axes,
    coords: np.ndarray,
    labels: np.ndarray,
    title: str,
    point_size: float = 14.0,
) -> None:
    cmap, mapping = cluster_palette()
    values = np.asarray([mapping[int(label)] for label in labels], dtype=np.int64)
    ax.scatter(
        coords[:, 0],
        coords[:, 1],
        c=values,
        cmap=cmap,
        s=point_size,
        linewidths=0,
        rasterized=True,
    )
    ax.set_title(title, pad=10)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal")
    ax.invert_yaxis()
    sns.despine(ax=ax, left=True, bottom=True)


def plot_alpha_map(
    ax: plt.Axes,
    coords: np.ndarray,
    values: np.ndarray,
    title: str,
    point_size: float = 16.0,
) -> plt.Collection:
    scatter = ax.scatter(
        coords[:, 0],
        coords[:, 1],
        c=values,
        cmap="YlOrRd",
        s=point_size,
        linewidths=0,
        rasterized=True,
    )
    ax.set_title(title, pad=10)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal")
    ax.invert_yaxis()
    sns.despine(ax=ax, left=True, bottom=True)
    return scatter


def add_cluster_legend(fig: plt.Figure, anchor=(0.5, 0.01)) -> None:
    handles = [
        plt.Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            label=CLUSTER_DISPLAY[idx],
            markerfacecolor=CLUSTER_COLORS[idx],
            markersize=7,
        )
        for idx in sorted(CLUSTER_COLORS)
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=anchor,
        ncol=6,
        frameon=False,
        handletextpad=0.4,
        columnspacing=1.0,
    )


def load_payload(args: argparse.Namespace) -> Dict[str, object]:
    data_path = ROOT / args.data_path
    result_dir = ROOT / args.result_dir
    image_path = ROOT / args.image_path

    adata = sc.read_h5ad(data_path)
    coords = np.asarray(adata.obsm["spatial"], dtype=np.float32)
    ref_labels = adata.obs[args.label_key].astype(int).to_numpy()
    n_clusters = int(len(np.unique(ref_labels)))

    baseline_embedding = np.load(result_dir / "baseline_embedding.npy")
    adaptive_embedding = np.load(result_dir / "adaptive_embedding.npy")
    node_alpha = np.load(result_dir / "node_alpha.npy")
    node_confidence = np.load(result_dir / "node_confidence.npy")
    metrics = json.loads((result_dir / "metrics.json").read_text(encoding="utf-8"))
    image = plt.imread(image_path)

    baseline_pred = refined_prediction(
        adata=adata,
        embedding=baseline_embedding,
        n_clusters=n_clusters,
        cluster_seeds=args.cluster_seeds,
        mclust_model=args.mclust_model,
        refine_radius=args.refine_radius,
    )
    adaptive_pred = refined_prediction(
        adata=adata,
        embedding=adaptive_embedding,
        n_clusters=n_clusters,
        cluster_seeds=args.cluster_seeds,
        mclust_model=args.mclust_model,
        refine_radius=args.refine_radius,
    )

    baseline_aligned, baseline_mapping = align_to_reference(baseline_pred, ref_labels)
    adaptive_aligned, adaptive_mapping = align_to_reference(adaptive_pred, ref_labels)

    return {
        "adata": adata,
        "coords": coords,
        "image": image,
        "ref_labels": ref_labels,
        "baseline_labels": baseline_aligned,
        "adaptive_labels": adaptive_aligned,
        "baseline_mapping": baseline_mapping,
        "adaptive_mapping": adaptive_mapping,
        "node_alpha": node_alpha,
        "node_confidence": node_confidence,
        "metrics": metrics,
    }


def make_domain_compare_figure(payload: Dict[str, object], outdir: Path) -> None:
    fig, axes = plt.subplots(1, 4, figsize=(16.8, 4.4))
    plot_he_image(axes[0], payload["image"], "(a) H&E 图像")
    plot_spatial_labels(axes[1], payload["coords"], payload["ref_labels"], "(b) 参考分区结果（k=6）")
    plot_spatial_labels(
        axes[2],
        payload["coords"],
        payload["baseline_labels"],
        f"(c) STAGATE 基线预测\nrefined ARI={payload['metrics']['baseline']['ari_refined']:.4f}",
    )
    plot_spatial_labels(
        axes[3],
        payload["coords"],
        payload["adaptive_labels"],
        f"(d) 自适应后平滑预测\nrefined ARI={payload['metrics']['adaptive']['ari_refined']:.4f}",
    )
    fig.subplots_adjust(wspace=0.06, bottom=0.14, top=0.92)
    add_cluster_legend(fig, anchor=(0.52, 0.02))
    save_figure(fig, outdir, "human_breast_cancer_domain_compare")


def make_alpha_heatmap_figure(payload: Dict[str, object], outdir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.6))
    plot_he_image(axes[0], payload["image"], "(a) H&E 图像")
    scatter = plot_alpha_map(
        axes[1],
        payload["coords"],
        payload["node_alpha"],
        f"(b) 节点平滑强度热图\n均值={float(np.mean(payload['node_alpha'])):.3f}",
    )
    cbar = fig.colorbar(scatter, ax=axes[1], fraction=0.046, pad=0.03)
    cbar.ax.set_ylabel("平滑系数", rotation=270, labelpad=14)
    fig.subplots_adjust(wspace=0.08, bottom=0.08, top=0.92)
    save_figure(fig, outdir, "human_breast_cancer_node_alpha")


def write_notes(payload: Dict[str, object], outdir: Path) -> None:
    summary = {
        "baseline_ari_refined": float(payload["metrics"]["baseline"]["ari_refined"]),
        "adaptive_ari_refined": float(payload["metrics"]["adaptive"]["ari_refined"]),
        "delta_vs_baseline": float(payload["metrics"]["delta_vs_baseline_ari_refined"]),
        "confidence_mean": float(np.mean(payload["node_confidence"])),
        "alpha_mean": float(np.mean(payload["node_alpha"])),
        "alpha_std": float(np.std(payload["node_alpha"])),
        "baseline_mapping": payload["baseline_mapping"],
        "adaptive_mapping": payload["adaptive_mapping"],
    }
    with open(outdir / "human_breast_cancer_figure_notes.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)


def main() -> None:
    args = parse_args()
    configure_theme()
    outdir = ROOT / args.outdir
    ensure_dir(outdir)
    payload = load_payload(args)
    make_domain_compare_figure(payload, outdir)
    make_alpha_heatmap_figure(payload, outdir)
    write_notes(payload, outdir)
    print(outdir)


if __name__ == "__main__":
    main()
