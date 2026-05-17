from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
import seaborn as sns
from matplotlib.colors import ListedColormap
from scipy.optimize import linear_sum_assignment

from run_stagate_postproc_adaptive_smooth_fair_dlpfc import (
    evaluate_from_prediction,
    load_raw_official_sample,
    refine_label,
    run_mclust_partitions,
    summarize_partition_consensus,
)


LAYER_ORDER = ["Layer1", "Layer2", "Layer3", "Layer4", "Layer5", "Layer6", "WM"]
LAYER_COLORS = {
    "Layer1": "#264653",
    "Layer2": "#2A9D8F",
    "Layer3": "#8AB17D",
    "Layer4": "#E9C46A",
    "Layer5": "#F4A261",
    "Layer6": "#E76F51",
    "WM": "#6D597A",
    "Unknown": "#C9CED6",
}
ERROR_COLORS = {
    "correct": "#D9DEE7",
    "wrong": "#C93C37",
    "unlabeled": "#F4F5F7",
}
LAYER_DISPLAY = {
    "Layer1": "L1",
    "Layer2": "L2",
    "Layer3": "L3",
    "Layer4": "L4",
    "Layer5": "L5",
    "Layer6": "L6",
    "WM": "WM",
    "Unknown": "未知",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot adaptive post-smoothing paper figures.")
    parser.add_argument(
        "--compare-csv",
        default="official_record/adaptive_postsmooth_all12_compare_consensus_20260420.csv",
    )
    parser.add_argument(
        "--result-dir",
        default="results_stagate_postproc_adaptive_margin_auto038_consensus012_all12_20260420",
    )
    parser.add_argument("--data-dir", default="data/raw")
    parser.add_argument("--label-key", default="sce.layer_guess")
    parser.add_argument("--cluster-seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--mclust-model", default="EEE")
    parser.add_argument("--refine-radius", type=int, default=30)
    parser.add_argument("--success-sample", default="151674")
    parser.add_argument("--failure-sample", default="151671")
    parser.add_argument("--outdir", default="figures_publication_adaptive_postsmooth")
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


def layer_palette() -> Tuple[ListedColormap, Dict[str, int]]:
    colors = [LAYER_COLORS[name] for name in LAYER_ORDER] + [LAYER_COLORS["Unknown"]]
    mapping = {name: idx for idx, name in enumerate(LAYER_ORDER)}
    mapping["Unknown"] = len(LAYER_ORDER)
    return ListedColormap(colors), mapping


def plot_spatial_categories(
    ax: plt.Axes,
    coords: np.ndarray,
    categories: List[str],
    title: str,
    point_size: float = 13.0,
) -> None:
    cmap, mapping = layer_palette()
    values = np.array([mapping.get(cat, mapping["Unknown"]) for cat in categories], dtype=np.int64)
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


def plot_error_map(
    ax: plt.Axes,
    coords: np.ndarray,
    is_labeled: np.ndarray,
    is_wrong: np.ndarray,
    title: str,
    point_size: float = 13.0,
) -> None:
    colors = np.full(coords.shape[0], ERROR_COLORS["unlabeled"], dtype=object)
    colors[is_labeled] = ERROR_COLORS["correct"]
    colors[is_wrong] = ERROR_COLORS["wrong"]
    ax.scatter(
        coords[:, 0],
        coords[:, 1],
        c=colors.tolist(),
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


def plot_continuous_map(
    ax: plt.Axes,
    coords: np.ndarray,
    values: np.ndarray,
    title: str,
    cmap: str = "viridis",
    point_size: float = 13.0,
) -> None:
    scatter = ax.scatter(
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
    return scatter


def align_predicted_labels_to_truth(
    pred_labels: np.ndarray,
    true_names: np.ndarray,
    label_mask: np.ndarray,
) -> Tuple[List[str], Dict[int, str]]:
    pred_labels = np.asarray(pred_labels)
    pred_unique = np.unique(pred_labels)
    true_present = [name for name in LAYER_ORDER if np.any(true_names[label_mask] == name)]

    contingency = np.zeros((len(pred_unique), len(true_present)), dtype=np.int64)
    for i, pred in enumerate(pred_unique):
        pred_mask = pred_labels == pred
        for j, truth in enumerate(true_present):
            contingency[i, j] = int(np.sum(pred_mask & label_mask & (true_names == truth)))

    row_ind, col_ind = linear_sum_assignment(contingency.max() - contingency)
    pred_to_truth: Dict[int, str] = {}
    for i, j in zip(row_ind, col_ind):
        pred_to_truth[int(pred_unique[i])] = true_present[j]

    aligned = [pred_to_truth.get(int(label), "Unknown") for label in pred_labels]
    return aligned, pred_to_truth


def refined_prediction(
    adata: sc.AnnData,
    embedding: np.ndarray,
    n_clusters: int,
    cluster_seeds: List[int],
    mclust_model: str,
    refine_radius: int,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    partitions = run_mclust_partitions(
        embedding=embedding,
        n_clusters=n_clusters,
        cluster_seeds=cluster_seeds,
        mclust_model=mclust_model,
    )
    pred_mclust, stability, support = summarize_partition_consensus(partitions)
    adata_eval = adata.copy()
    adata_eval.obs["mclust"] = pred_mclust.astype(str)
    pred_refined = np.asarray(refine_label(adata_eval, radius=refine_radius, key="mclust")).astype(int)
    return pred_mclust, pred_refined, {
        "cluster_stability": float(stability),
        "cluster_support": float(support),
    }


def load_case_data(
    sample_id: str,
    args: argparse.Namespace,
) -> Dict[str, object]:
    adata, labels, label_mask = load_raw_official_sample(
        sample_id=sample_id,
        data_dir=args.data_dir,
        label_key=args.label_key,
    )
    coords = np.asarray(adata.obsm["spatial"], dtype=np.float32)
    true_series = adata.obs[args.label_key].astype(object)
    true_names = np.where(label_mask, true_series.to_numpy().astype(str), "Unknown")
    n_clusters = int(len(np.unique(labels[label_mask])))

    result_sample_dir = Path(args.result_dir) / sample_id
    baseline_embedding = np.load(result_sample_dir / "baseline_embedding.npy")
    adaptive_embedding = np.load(result_sample_dir / "adaptive_embedding.npy")
    node_alpha = np.load(result_sample_dir / "node_alpha.npy")
    node_confidence = np.load(result_sample_dir / "node_confidence.npy")

    baseline_mclust, baseline_pred, baseline_consensus = refined_prediction(
        adata=adata,
        embedding=baseline_embedding,
        n_clusters=n_clusters,
        cluster_seeds=args.cluster_seeds,
        mclust_model=args.mclust_model,
        refine_radius=args.refine_radius,
    )
    adaptive_mclust, adaptive_pred, adaptive_consensus = refined_prediction(
        adata=adata,
        embedding=adaptive_embedding,
        n_clusters=n_clusters,
        cluster_seeds=args.cluster_seeds,
        mclust_model=args.mclust_model,
        refine_radius=args.refine_radius,
    )

    baseline_metrics = evaluate_from_prediction(
        pred_mclust=baseline_mclust,
        labels=labels,
        label_mask=label_mask,
        adata=adata,
        refine_radius=args.refine_radius,
        consensus_stability=baseline_consensus["cluster_stability"],
        consensus_support=baseline_consensus["cluster_support"],
    )
    adaptive_metrics = evaluate_from_prediction(
        pred_mclust=adaptive_mclust,
        labels=labels,
        label_mask=label_mask,
        adata=adata,
        refine_radius=args.refine_radius,
        consensus_stability=adaptive_consensus["cluster_stability"],
        consensus_support=adaptive_consensus["cluster_support"],
    )

    baseline_names, _ = align_predicted_labels_to_truth(
        pred_labels=baseline_pred,
        true_names=true_names,
        label_mask=label_mask,
    )
    adaptive_names, _ = align_predicted_labels_to_truth(
        pred_labels=adaptive_pred,
        true_names=true_names,
        label_mask=label_mask,
    )

    baseline_wrong = label_mask & (np.array(baseline_names, dtype=object) != true_names)
    adaptive_wrong = label_mask & (np.array(adaptive_names, dtype=object) != true_names)

    return {
        "sample_id": sample_id,
        "coords": coords,
        "true_names": true_names.tolist(),
        "label_mask": label_mask,
        "baseline_names": baseline_names,
        "adaptive_names": adaptive_names,
        "baseline_wrong": baseline_wrong,
        "adaptive_wrong": adaptive_wrong,
        "baseline_metrics": baseline_metrics,
        "adaptive_metrics": adaptive_metrics,
        "node_alpha": node_alpha,
        "node_confidence": node_confidence,
    }


def add_layer_legend(fig: plt.Figure, anchor=(0.5, 0.02)) -> None:
    handles = [
        plt.Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            label=LAYER_DISPLAY[layer],
            markerfacecolor=LAYER_COLORS[layer],
            markersize=7,
        )
        for layer in LAYER_ORDER
    ]
    handles.append(
        plt.Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            label=LAYER_DISPLAY["Unknown"],
            markerfacecolor=LAYER_COLORS["Unknown"],
            markersize=7,
        )
    )
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=anchor,
        ncol=8,
        frameon=False,
        handletextpad=0.4,
        columnspacing=1.0,
    )


def make_case_figure(case: Dict[str, object], outdir: Path, stem: str, suptitle: str) -> None:
    coords = case["coords"]
    label_mask = case["label_mask"]
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 8.4))
    axes = axes.flatten()

    plot_spatial_categories(axes[0], coords, case["true_names"], "(a) 真实标注")
    plot_spatial_categories(
        axes[1],
        coords,
        case["baseline_names"],
        f"(b) STAGATE-PostSmooth\nrefined ARI={case['baseline_metrics']['ari_refined']:.4f}",
    )
    plot_spatial_categories(
        axes[2],
        coords,
        case["adaptive_names"],
        f"(c) 自适应后平滑\nrefined ARI={case['adaptive_metrics']['ari_refined']:.4f}",
    )
    plot_error_map(
        axes[3],
        coords,
        label_mask,
        case["baseline_wrong"],
        f"(d) 基线误分分布\n错误spot={int(case['baseline_wrong'].sum())}",
    )
    plot_error_map(
        axes[4],
        coords,
        label_mask,
        case["adaptive_wrong"],
        f"(e) 自适应误分分布\n错误spot={int(case['adaptive_wrong'].sum())}",
    )
    scatter = plot_continuous_map(
        axes[5],
        coords,
        case["node_alpha"],
        f"(f) 节点平滑强度\n均值={np.mean(case['node_alpha']):.3f}",
        cmap="YlOrRd",
    )
    cbar = fig.colorbar(scatter, ax=axes[5], fraction=0.046, pad=0.03)
    cbar.ax.set_ylabel("平滑系数", rotation=270, labelpad=14)

    if suptitle:
        fig.suptitle(suptitle, y=0.98, fontsize=13, fontweight="bold")
        fig.subplots_adjust(wspace=0.08, hspace=0.16, bottom=0.12, top=0.90)
    else:
        fig.subplots_adjust(wspace=0.08, hspace=0.16, bottom=0.12, top=0.95)
    add_layer_legend(fig, anchor=(0.47, 0.01))
    save_figure(fig, outdir, stem)


def make_delta_bar(compare_df: pd.DataFrame, outdir: Path, success_sample: str, failure_sample: str) -> None:
    detail = compare_df.loc[compare_df["sample_id"] != "mean"].copy()
    detail["delta_ari_refined"] = detail["delta_ari_refined"].astype(float)
    detail["sample_id"] = detail["sample_id"].astype(str)

    colors = np.where(detail["delta_ari_refined"] >= 0, "#4C78A8", "#D64F4F")
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    x = np.arange(len(detail))
    bars = ax.bar(
        x,
        detail["delta_ari_refined"],
        color=colors,
        edgecolor="#222222",
        linewidth=0.7,
        width=0.68,
    )
    ax.axhline(0, color="#444444", linewidth=1.0)

    mean_delta = float(compare_df.loc[compare_df["sample_id"] == "mean", "delta_ari_refined"].iloc[0])
    ax.axhline(mean_delta, color="#F58518", linewidth=1.4, linestyle="--", label=f"平均增益 = {mean_delta:+.4f}")

    value_padding = max(0.006, float(np.max(np.abs(detail["delta_ari_refined"]))) * 0.04)
    for idx, (_, row) in enumerate(detail.iterrows()):
        value = float(row["delta_ari_refined"])
        offset = value_padding if value >= 0 else -value_padding
        va = "bottom" if value >= 0 else "top"
        ax.text(idx, value + offset, f"{value:+.4f}", va=va, ha="center", fontsize=8.2)

    for target, label in [
        (success_sample, "最高增益"),
        (failure_sample, "主要失败"),
    ]:
        matched = detail.index[detail["sample_id"] == target]
        if len(matched):
            idx = int(matched[0])
            value = float(detail.loc[idx, "delta_ari_refined"])
            ax.scatter([idx], [value], s=42, color="#111111", zorder=5)
            if value >= 0:
                annotation_y = value + 2.8 * value_padding
                ax.text(
                    idx,
                    annotation_y,
                    f"{target}\n{label}",
                    ha="center",
                    va="bottom",
                    fontsize=8.5,
                    color="#111111",
                )
            else:
                ax.text(
                    idx,
                    value * 0.55,
                    f"{target}\n{label}",
                    ha="center",
                    va="center",
                    fontsize=8.2,
                    color="white",
                    bbox=dict(boxstyle="round,pad=0.22", facecolor="#B23B3B", edgecolor="none", alpha=0.92),
                )

    ax.set_xticks(x)
    ax.set_xticklabels(detail["sample_id"], rotation=25)
    ax.set_xlabel("DLPFC样本编号")
    ax.set_ylabel("refined ARI增益")
    ax.grid(axis="y", color="#D9D9D9", linewidth=0.8)
    ax.grid(axis="x", visible=False)
    sns.despine(ax=ax)
    ax.legend(frameon=False, loc="upper left")
    ax.margins(y=0.08)
    fig.tight_layout()
    save_figure(fig, outdir, "adaptive_fig1_dlpfc_delta_ari_bar")


def write_case_notes(
    outdir: Path,
    success_case: Dict[str, object],
    failure_case: Dict[str, object],
    compare_df: pd.DataFrame,
) -> None:
    mean_row = compare_df.loc[compare_df["sample_id"] == "mean"].iloc[0].to_dict()
    payload = {
        "mean_summary": mean_row,
        "success_case": {
            "sample_id": success_case["sample_id"],
            "baseline_metrics": success_case["baseline_metrics"],
            "adaptive_metrics": success_case["adaptive_metrics"],
            "baseline_wrong": int(success_case["baseline_wrong"].sum()),
            "adaptive_wrong": int(success_case["adaptive_wrong"].sum()),
            "alpha_mean": float(np.mean(success_case["node_alpha"])),
            "confidence_mean": float(np.mean(success_case["node_confidence"])),
        },
        "failure_case": {
            "sample_id": failure_case["sample_id"],
            "baseline_metrics": failure_case["baseline_metrics"],
            "adaptive_metrics": failure_case["adaptive_metrics"],
            "baseline_wrong": int(failure_case["baseline_wrong"].sum()),
            "adaptive_wrong": int(failure_case["adaptive_wrong"].sum()),
            "alpha_mean": float(np.mean(failure_case["node_alpha"])),
            "confidence_mean": float(np.mean(failure_case["node_confidence"])),
        },
    }
    with open(outdir / "adaptive_case_figure_notes.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def main() -> None:
    args = parse_args()
    configure_theme()

    outdir = Path(args.outdir)
    ensure_dir(outdir)

    compare_df = pd.read_csv(args.compare_csv)
    make_delta_bar(
        compare_df=compare_df,
        outdir=outdir,
        success_sample=args.success_sample,
        failure_sample=args.failure_sample,
    )

    success_case = load_case_data(args.success_sample, args)
    failure_case = load_case_data(args.failure_sample, args)

    success_delta = (
        success_case["adaptive_metrics"]["ari_refined"] - success_case["baseline_metrics"]["ari_refined"]
    )
    failure_delta = (
        failure_case["adaptive_metrics"]["ari_refined"] - failure_case["baseline_metrics"]["ari_refined"]
    )

    make_case_figure(
        case=success_case,
        outdir=outdir,
        stem=f"adaptive_fig2_success_case_{args.success_sample}",
        suptitle="",
    )
    make_case_figure(
        case=failure_case,
        outdir=outdir,
        stem=f"adaptive_fig3_failure_case_{args.failure_sample}",
        suptitle="",
    )
    write_case_notes(
        outdir=outdir,
        success_case=success_case,
        failure_case=failure_case,
        compare_df=compare_df,
    )


if __name__ == "__main__":
    main()
