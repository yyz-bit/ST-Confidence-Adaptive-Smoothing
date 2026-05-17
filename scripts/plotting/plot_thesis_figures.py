from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ABLATION_LABELS = {
    "STAGATE_backbone": "STAGATE",
    "STAGATE_backbone_plus_refine": "STAGATE+R",
    "STAGATE_backbone_plus_smooth": "STAGATE+S",
    "STAGATE_backbone_plus_proto": "STAGATE+P",
    "STAGATE_backbone_plus_smooth_proto": "STAGATE+SP",
}

METHOD_COMPARE_LABELS = {
    "STAGATE_pyG": "STAGATE",
    "GraphST_plus_SPP": "GraphST+SP",
    "official_spCLUE": "spCLUE",
    "GraphST": "GraphST",
    "MVGCN_SPP": "MVGCN-SP",
}


def configure_matplotlib() -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams["font.sans-serif"] = [
        "Microsoft YaHei",
        "SimHei",
        "Noto Sans CJK SC",
        "Arial Unicode MS",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 120


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def annotate_bars(ax: plt.Axes, bars, fmt: str = "{:.3f}", offset: float = 0.005) -> None:
    ymax = ax.get_ylim()[1]
    bump = max(offset, ymax * 0.01)
    for bar in bars:
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height + bump,
            fmt.format(height),
            ha="center",
            va="bottom",
            fontsize=10,
        )


def save_figure(fig: plt.Figure, outdir: Path, stem: str) -> None:
    png_path = outdir / f"{stem}.png"
    pdf_path = outdir / f"{stem}.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)


def export_plot_data(df: pd.DataFrame, outdir: Path, name: str) -> None:
    ensure_dir(outdir)
    df.to_csv(outdir / name, index=False, encoding="utf-8-sig")


def plot_ablation_mean(ablation_mean: pd.DataFrame, outdir: Path) -> pd.DataFrame:
    order = [
        "STAGATE_backbone",
        "STAGATE_backbone_plus_refine",
        "STAGATE_backbone_plus_smooth",
        "STAGATE_backbone_plus_proto",
        "STAGATE_backbone_plus_smooth_proto",
    ]
    df = ablation_mean.copy()
    df["method"] = pd.Categorical(df["method"], categories=order, ordered=True)
    df = df.sort_values("method").reset_index(drop=True)
    df["label"] = df["method"].map(ABLATION_LABELS)

    fig, ax = plt.subplots(figsize=(9, 5))
    colors = ["#4C78A8", "#F58518", "#54A24B", "#E45756", "#72B7B2"]
    bars = ax.bar(df["label"], df["ari_refined"], color=colors, edgecolor="black", linewidth=0.6)
    ax.set_title("STAGATE 主干下不同增强模块的平均 ARI")
    ax.set_ylabel("ARI（Refined）")
    ax.set_ylim(0, max(df["ari_refined"]) + 0.08)
    annotate_bars(ax, bars)
    save_figure(fig, outdir, "fig1_stagate_ablation_ari")
    return df


def plot_ablation_gain(ablation_mean: pd.DataFrame, outdir: Path) -> pd.DataFrame:
    df = ablation_mean.copy()
    base_ari = float(df.loc[df["method"] == "STAGATE_backbone", "ari_refined"].iloc[0])
    df = df[df["method"] != "STAGATE_backbone"].copy()
    df["label"] = df["method"].map(ABLATION_LABELS)
    df["abs_gain"] = df["ari_refined"] - base_ari
    df["relative_gain_percent"] = df["abs_gain"] / base_ari * 100.0
    df = df.sort_values("abs_gain", ascending=True).reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(8, 4.8))
    bars = ax.barh(df["label"], df["abs_gain"], color="#F58518", edgecolor="black", linewidth=0.6)
    ax.set_title("增强模块相对 STAGATE Backbone 的 ARI 提升")
    ax.set_xlabel("ARI 绝对提升值")
    ax.set_xlim(0, max(df["abs_gain"]) + 0.015)
    for bar, rel_gain in zip(bars, df["relative_gain_percent"]):
        width = bar.get_width()
        ax.text(
            width + 0.0015,
            bar.get_y() + bar.get_height() / 2,
            f"+{width:.4f} ({rel_gain:.2f}%)",
            va="center",
            fontsize=10,
        )
    save_figure(fig, outdir, "fig2_stagate_module_gain")
    return df


def plot_method_compare(method_mean: pd.DataFrame, outdir: Path) -> pd.DataFrame:
    df = method_mean.copy()
    df["label"] = df["method"].map(METHOD_COMPARE_LABELS).fillna(df["method"])
    df = df.sort_values("ari_refined", ascending=False).reset_index(drop=True)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    compare_metrics = [("ari_refined", "ARI（Refined）"), ("nmi_refined", "NMI（Refined）")]
    colors = ["#4C78A8", "#F58518", "#54A24B", "#E45756", "#72B7B2"]

    for ax, (metric, ylabel) in zip(axes, compare_metrics):
        bars = ax.bar(df["label"], df[metric], color=colors[: len(df)], edgecolor="black", linewidth=0.6)
        ax.set_title(f"同口径方法 {ylabel} 对比")
        ax.set_ylabel(ylabel)
        ax.tick_params(axis="x", rotation=20)
        ax.set_ylim(0, max(df[metric]) + 0.08)
        annotate_bars(ax, bars)

    fig.tight_layout()
    save_figure(fig, outdir, "fig3_method_compare")
    return df


def plot_ablation_per_sample(ablation_detail: pd.DataFrame, outdir: Path) -> pd.DataFrame:
    order = [
        "STAGATE_backbone",
        "STAGATE_backbone_plus_refine",
        "STAGATE_backbone_plus_smooth",
        "STAGATE_backbone_plus_proto",
        "STAGATE_backbone_plus_smooth_proto",
    ]
    df = ablation_detail.copy()
    df["method"] = pd.Categorical(df["method"], categories=order, ordered=True)
    df = df.sort_values(["sample_id", "method"]).reset_index(drop=True)
    df["label"] = df["method"].map(ABLATION_LABELS)

    pivot = df.pivot(index="sample_id", columns="label", values="ari_refined")
    sample_ids = pivot.index.astype(str).tolist()
    labels = pivot.columns.tolist()
    x = np.arange(len(sample_ids))
    width = 0.16

    fig, ax = plt.subplots(figsize=(10, 5))
    colors = ["#4C78A8", "#F58518", "#54A24B", "#E45756", "#72B7B2"]
    for idx, label in enumerate(labels):
        values = pivot[label].values
        bars = ax.bar(
            x + (idx - 2) * width,
            values,
            width=width,
            label=label,
            color=colors[idx],
            edgecolor="black",
            linewidth=0.5,
        )
        for bar in bars:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.004,
                f"{bar.get_height():.3f}",
                ha="center",
                va="bottom",
                fontsize=8,
                rotation=90,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(sample_ids)
    ax.set_xlabel("DLPFC 样本编号")
    ax.set_ylabel("ARI（Refined）")
    ax.set_title("不同增强模块在各样本上的 ARI 表现")
    ax.set_ylim(0, float(df["ari_refined"].max()) + 0.12)
    ax.legend(ncol=3, frameon=True)
    fig.tight_layout()
    save_figure(fig, outdir, "fig4_stagate_per_sample")
    return df


def plot_method_heatmap(method_detail: pd.DataFrame, outdir: Path) -> pd.DataFrame:
    df = method_detail.copy()
    df["label"] = df["method"].map(METHOD_COMPARE_LABELS).fillna(df["method"])
    pivot = df.pivot(index="label", columns="sample_id", values="ari_refined")
    pivot = pivot.loc[pivot.mean(axis=1).sort_values(ascending=False).index]

    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    image = ax.imshow(pivot.values, cmap="YlGnBu", aspect="auto")
    ax.set_title("不同方法在各样本上的 ARI 热力图")
    ax.set_xticks(np.arange(len(pivot.columns)))
    ax.set_xticklabels([str(col) for col in pivot.columns])
    ax.set_yticks(np.arange(len(pivot.index)))
    ax.set_yticklabels(pivot.index.tolist())
    ax.set_xlabel("DLPFC 样本编号")
    ax.set_ylabel("方法")

    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            value = pivot.iloc[i, j]
            ax.text(j, i, f"{value:.3f}", ha="center", va="center", fontsize=9, color="black")

    cbar = fig.colorbar(image, ax=ax)
    cbar.set_label("ARI（Refined）")
    fig.tight_layout()
    save_figure(fig, outdir, "fig5_method_heatmap")
    return pivot.reset_index().rename(columns={"label": "method"})


def plot_final_method_compare(
    ablation_mean: pd.DataFrame,
    method_mean: pd.DataFrame,
    outdir: Path,
) -> pd.DataFrame:
    final_rows = []

    refine_row = ablation_mean.loc[
        ablation_mean["method"] == "STAGATE_backbone_plus_refine",
        ["ari_refined", "nmi_refined"],
    ].iloc[0]
    final_rows.append(
        {
            "method": "STAGATE_R",
            "label": "本文方法(STAGATE+R)",
            "ari_refined": float(refine_row["ari_refined"]),
            "nmi_refined": float(refine_row["nmi_refined"]),
        }
    )

    for _, row in method_mean.iterrows():
        final_rows.append(
            {
                "method": row["method"],
                "label": METHOD_COMPARE_LABELS.get(row["method"], row["method"]),
                "ari_refined": float(row["ari_refined"]),
                "nmi_refined": float(row["nmi_refined"]),
            }
        )

    df = pd.DataFrame(final_rows)
    df = df.sort_values("ari_refined", ascending=False).reset_index(drop=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    metrics = [("ari_refined", "ARI（Refined）"), ("nmi_refined", "NMI（Refined）")]
    colors = []
    for label in df["label"]:
        if label == "本文方法(STAGATE+R)":
            colors.append("#F58518")
        else:
            colors.append("#4C78A8")

    for ax, (metric, ylabel) in zip(axes, metrics):
        bars = ax.bar(df["label"], df[metric], color=colors, edgecolor="black", linewidth=0.6)
        ax.set_title(f"最终方法 {ylabel} 总对比")
        ax.set_ylabel(ylabel)
        ax.tick_params(axis="x", rotation=22)
        ax.set_ylim(0, max(df[metric]) + 0.08)
        annotate_bars(ax, bars)

    fig.tight_layout()
    save_figure(fig, outdir, "fig6_final_method_compare")
    return df


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="根据论文实验结果 CSV 自动生成图表。")
    parser.add_argument(
        "--ablation-mean",
        type=Path,
        default=Path("results_stagate_backbone_ablation_final60/mean.csv"),
        help="STAGATE 主干消融均值结果表。",
    )
    parser.add_argument(
        "--ablation-detail",
        type=Path,
        default=Path("results_stagate_backbone_ablation_final60/detail.csv"),
        help="STAGATE 主干消融样本级结果表。",
    )
    parser.add_argument(
        "--method-mean",
        type=Path,
        default=Path("results_method_compare_fair_with_graphst_spp/mean.csv"),
        help="方法总对比均值结果表。",
    )
    parser.add_argument(
        "--method-detail",
        type=Path,
        default=Path("results_method_compare_fair_with_graphst_spp/detail.csv"),
        help="方法总对比样本级结果表。",
    )
    parser.add_argument(
        "--outdir",
        type=Path,
        default=Path("figures_thesis"),
        help="图片输出目录。",
    )
    return parser


def main() -> None:
    configure_matplotlib()
    parser = build_argparser()
    args = parser.parse_args()

    outdir = args.outdir
    data_outdir = outdir / "plot_data"
    ensure_dir(outdir)
    ensure_dir(data_outdir)

    ablation_mean = pd.read_csv(args.ablation_mean)
    ablation_detail = pd.read_csv(args.ablation_detail)
    method_mean = pd.read_csv(args.method_mean)
    method_detail = pd.read_csv(args.method_detail)

    ablation_mean_export = plot_ablation_mean(ablation_mean, outdir)
    gain_export = plot_ablation_gain(ablation_mean, outdir)
    method_mean_export = plot_method_compare(method_mean, outdir)
    ablation_detail_export = plot_ablation_per_sample(ablation_detail, outdir)
    heatmap_export = plot_method_heatmap(method_detail, outdir)
    final_method_export = plot_final_method_compare(ablation_mean, method_mean, outdir)

    export_plot_data(ablation_mean_export, data_outdir, "ablation_mean_plot_data.csv")
    export_plot_data(gain_export, data_outdir, "ablation_gain_plot_data.csv")
    export_plot_data(method_mean_export, data_outdir, "method_compare_plot_data.csv")
    export_plot_data(ablation_detail_export, data_outdir, "ablation_per_sample_plot_data.csv")
    export_plot_data(heatmap_export, data_outdir, "method_heatmap_plot_data.csv")
    export_plot_data(final_method_export, data_outdir, "final_method_compare_plot_data.csv")

    print(f"Figures saved to: {outdir.resolve()}")


if __name__ == "__main__":
    main()
