from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


ABLATION_ORDER = [
    "STAGATE_backbone",
    "STAGATE_backbone_plus_refine",
    "STAGATE_backbone_plus_smooth",
    "STAGATE_backbone_plus_proto",
    "STAGATE_backbone_plus_smooth_proto",
]

ABLATION_LABELS = {
    "STAGATE_backbone": "STAGATE",
    "STAGATE_backbone_plus_refine": "STAGATE+R",
    "STAGATE_backbone_plus_smooth": "STAGATE+S",
    "STAGATE_backbone_plus_proto": "STAGATE+P",
    "STAGATE_backbone_plus_smooth_proto": "STAGATE+SP",
}

METHOD_ORDER = [
    "STAGATE_R",
    "STAGATE_pyG",
    "GraphST_plus_SPP",
    "official_spCLUE",
    "GraphST",
    "MVGCN_SPP",
]

METHOD_LABELS = {
    "STAGATE_R": "本文方法\n(STAGATE+R)",
    "STAGATE_pyG": "STAGATE",
    "GraphST_plus_SPP": "GraphST+SP",
    "official_spCLUE": "spCLUE",
    "GraphST": "GraphST",
    "MVGCN_SPP": "MVGCN-SP",
}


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
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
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


def add_value_labels(ax: plt.Axes, values: np.ndarray, fmt: str = "{:.3f}", dy: float = 0.006) -> None:
    for patch, value in zip(ax.patches, values):
        ax.text(
            patch.get_x() + patch.get_width() / 2,
            value + dy,
            fmt.format(value),
            ha="center",
            va="bottom",
            fontsize=9,
        )


def metric_label(metric: str) -> str:
    mapping = {
        "ari_refined": "ARI（细化后）",
        "nmi_refined": "NMI（细化后）",
        "ari_mclust": "ARI（聚类结果）",
        "nmi_mclust": "NMI（聚类结果）",
    }
    return mapping.get(metric, metric.upper())


def build_ablation_summary(detail: pd.DataFrame, metric: str) -> pd.DataFrame:
    summary = (
        detail.groupby("method")[metric]
        .agg(["mean", "std", "count"])
        .reindex(ABLATION_ORDER)
        .reset_index()
    )
    summary["label"] = summary["method"].map(ABLATION_LABELS)
    return summary


def build_gain_summary(detail: pd.DataFrame, metric: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    base = (
        detail.loc[detail["method"] == "STAGATE_backbone", ["sample_id", metric]]
        .rename(columns={metric: "base_value"})
        .copy()
    )
    enhanced = detail.loc[detail["method"] != "STAGATE_backbone", ["method", "sample_id", metric]].copy()
    merged = enhanced.merge(base, on="sample_id", how="left")
    merged["delta"] = merged[metric] - merged["base_value"]
    summary = (
        merged.groupby("method")["delta"]
        .agg(["mean", "std", "count"])
        .reindex(ABLATION_ORDER[1:])
        .reset_index()
    )
    summary["label"] = summary["method"].map(ABLATION_LABELS)
    return summary, merged


def build_before_after_matrix(detail: pd.DataFrame, metric: str) -> pd.DataFrame:
    matrix = (
        detail.assign(label=detail["method"].map(ABLATION_LABELS))
        .pivot(index="sample_id", columns="label", values=metric)
        .loc[:, [ABLATION_LABELS[key] for key in ABLATION_ORDER]]
    )
    matrix.index = [str(idx) for idx in matrix.index]
    return matrix


def build_delta_matrix(detail: pd.DataFrame, metric: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    gain_summary, merged = build_gain_summary(detail, metric)
    matrix = (
        merged.assign(label=merged["method"].map(ABLATION_LABELS))
        .pivot(index="sample_id", columns="label", values="delta")
        .loc[:, [ABLATION_LABELS[key] for key in ABLATION_ORDER[1:]]]
    )
    matrix.index = [str(idx) for idx in matrix.index]
    return gain_summary, matrix


def build_final_method_detail(
    ablation_detail: pd.DataFrame,
    method_detail: pd.DataFrame,
    metric: str,
) -> pd.DataFrame:
    ours = ablation_detail.loc[
        ablation_detail["method"] == "STAGATE_backbone_plus_refine",
        ["sample_id", metric],
    ].copy()
    ours["method"] = "STAGATE_R"
    selected = method_detail.loc[
        method_detail["method"].isin(METHOD_ORDER[1:]),
        ["method", "sample_id", metric],
    ].copy()
    combined = pd.concat([ours[["method", "sample_id", metric]], selected], ignore_index=True)
    return combined


def build_final_method_summary(
    ablation_detail: pd.DataFrame,
    method_detail: pd.DataFrame,
    metric: str,
) -> pd.DataFrame:
    combined = build_final_method_detail(ablation_detail, method_detail, metric)
    summary = (
        combined.groupby("method")[metric]
        .agg(["mean", "std", "count"])
        .reindex(METHOD_ORDER)
        .reset_index()
    )
    summary["label"] = summary["method"].map(METHOD_LABELS)
    return summary


def plot_ablation_bar(summary: pd.DataFrame, outdir: Path, metric_name: str) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.5))
    palette = ["#4C78A8", "#F58518", "#54A24B", "#E45756", "#72B7B2"]
    x = np.arange(len(summary))
    ax.bar(
        x,
        summary["mean"].to_numpy(),
        yerr=summary["std"].fillna(0).to_numpy(),
        color=palette,
        edgecolor="#222222",
        linewidth=0.8,
        width=0.68,
        capsize=5,
        error_kw={"elinewidth": 1.1, "capthick": 1.1, "ecolor": "#222222"},
    )
    ax.set_xticks(x)
    ax.set_xticklabels(summary["label"])
    ax.set_ylabel(metric_name)
    ax.set_xlabel("")
    ax.set_title(f"STAGATE主干下各增强模块的消融结果（{metric_name}，均值±标准差）")
    ax.set_ylim(0.30, 0.66)
    ax.grid(axis="y", color="#D9D9D9", linewidth=0.8)
    ax.grid(axis="x", visible=False)
    sns.despine(ax=ax)
    add_value_labels(ax, summary["mean"].to_numpy(), dy=0.008)
    save_figure(fig, outdir, "pub_fig1_ablation_bar_error")


def plot_gain_bar(summary: pd.DataFrame, outdir: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    x = np.arange(len(summary))
    values = summary["mean"].to_numpy()
    errors = summary["std"].fillna(0).to_numpy()
    ax.bar(
        x,
        values,
        yerr=errors,
        color="#F58518",
        edgecolor="#222222",
        linewidth=0.8,
        width=0.62,
        capsize=5,
        error_kw={"elinewidth": 1.1, "capthick": 1.1, "ecolor": "#222222"},
    )
    ax.axhline(0, color="#666666", linewidth=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(summary["label"])
    ax.set_ylabel("相对Backbone的ARI提升")
    ax.set_title("各可插拔模块带来的平均增益（均值±标准差）")
    ax.set_ylim(0.00, max(values + errors) + 0.03)
    ax.grid(axis="y", color="#D9D9D9", linewidth=0.8)
    ax.grid(axis="x", visible=False)
    sns.despine(ax=ax)
    for patch, value in zip(ax.patches, values):
        ax.text(
            patch.get_x() + patch.get_width() / 2,
            value + 0.004,
            f"+{value:.4f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    save_figure(fig, outdir, "pub_fig2_gain_bar_error")


def plot_absolute_heatmap(matrix: pd.DataFrame, outdir: Path, metric_name: str) -> None:
    fig, ax = plt.subplots(figsize=(7.4, 3.8))
    sns.heatmap(
        matrix,
        annot=True,
        fmt=".3f",
        cmap=sns.color_palette("YlGnBu", as_cmap=True),
        linewidths=0.8,
        linecolor="white",
        cbar_kws={"label": metric_name, "shrink": 0.88},
        ax=ax,
    )
    ax.set_title(f"各样本在细化前后的结果对比（{metric_name}）")
    ax.set_xlabel("")
    ax.set_ylabel("样本编号")
    ax.tick_params(axis="x", rotation=0)
    ax.tick_params(axis="y", rotation=0)
    save_figure(fig, outdir, "pub_fig3_absolute_heatmap")


def plot_delta_heatmap(matrix: pd.DataFrame, outdir: Path) -> None:
    vmax = float(np.abs(matrix.to_numpy()).max())
    fig, ax = plt.subplots(figsize=(6.2, 3.5))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="+.3f",
        cmap=sns.diverging_palette(20, 220, as_cmap=True),
        center=0.0,
        vmin=-vmax,
        vmax=vmax,
        linewidths=0.8,
        linecolor="white",
        cbar_kws={"label": "ARI提升值", "shrink": 0.88},
        ax=ax,
    )
    ax.set_title("各样本相对Backbone的提升幅度")
    ax.set_xlabel("")
    ax.set_ylabel("样本编号")
    ax.tick_params(axis="x", rotation=0)
    ax.tick_params(axis="y", rotation=0)
    save_figure(fig, outdir, "pub_fig4_delta_heatmap")


def plot_final_method_bar(summary: pd.DataFrame, outdir: Path, metric_name: str) -> None:
    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    x = np.arange(len(summary))
    colors = ["#F58518"] + ["#4C78A8"] * (len(summary) - 1)
    ax.bar(
        x,
        summary["mean"].to_numpy(),
        yerr=summary["std"].fillna(0).to_numpy(),
        color=colors,
        edgecolor="#222222",
        linewidth=0.8,
        width=0.68,
        capsize=5,
        error_kw={"elinewidth": 1.1, "capthick": 1.1, "ecolor": "#222222"},
    )
    ax.set_xticks(x)
    ax.set_xticklabels(summary["label"])
    ax.set_ylabel(metric_name)
    ax.set_xlabel("")
    ax.set_title(f"最终方法总体对比（{metric_name}，均值±标准差）")
    ax.set_ylim(0.24, 0.66)
    ax.grid(axis="y", color="#D9D9D9", linewidth=0.8)
    ax.grid(axis="x", visible=False)
    sns.despine(ax=ax)
    add_value_labels(ax, summary["mean"].to_numpy(), dy=0.008)
    save_figure(fig, outdir, "pub_fig5_final_compare_bar_error")


def export_csv(df: pd.DataFrame, outdir: Path, filename: str) -> None:
    df.to_csv(outdir / filename, index=False, encoding="utf-8-sig")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="生成适合论文正文使用的高质量图表。")
    parser.add_argument(
        "--ablation-detail",
        type=Path,
        default=Path("results_stagate_backbone_ablation_final60/detail.csv"),
    )
    parser.add_argument(
        "--method-detail",
        type=Path,
        default=Path("results_method_compare_fair_with_graphst_spp/detail.csv"),
    )
    parser.add_argument(
        "--metric",
        type=str,
        default="ari_refined",
        choices=["ari_refined", "nmi_refined", "ari_mclust", "nmi_mclust"],
    )
    parser.add_argument(
        "--outdir",
        type=Path,
        default=Path("figures_publication"),
    )
    return parser


def main() -> None:
    configure_theme()
    args = build_parser().parse_args()

    ensure_dir(args.outdir)
    csv_outdir = args.outdir / "plot_tables"
    ensure_dir(csv_outdir)

    ablation_detail = pd.read_csv(args.ablation_detail)
    method_detail = pd.read_csv(args.method_detail)
    metric_name = metric_label(args.metric)

    ablation_summary = build_ablation_summary(ablation_detail, args.metric)
    gain_summary, delta_matrix = build_delta_matrix(ablation_detail, args.metric)
    absolute_matrix = build_before_after_matrix(ablation_detail, args.metric)
    final_method_summary = build_final_method_summary(ablation_detail, method_detail, args.metric)

    plot_ablation_bar(ablation_summary, args.outdir, metric_name)
    plot_gain_bar(gain_summary, args.outdir)
    plot_absolute_heatmap(absolute_matrix, args.outdir, metric_name)
    plot_delta_heatmap(delta_matrix, args.outdir)
    plot_final_method_bar(final_method_summary, args.outdir, metric_name)

    export_csv(ablation_summary, csv_outdir, "ablation_summary.csv")
    export_csv(gain_summary, csv_outdir, "gain_summary.csv")
    export_csv(absolute_matrix.reset_index(), csv_outdir, "absolute_heatmap_matrix.csv")
    export_csv(delta_matrix.reset_index(), csv_outdir, "delta_heatmap_matrix.csv")
    export_csv(final_method_summary, csv_outdir, "final_method_summary.csv")

    print(f"Saved publication-quality figures to: {args.outdir.resolve()}")


if __name__ == "__main__":
    main()
