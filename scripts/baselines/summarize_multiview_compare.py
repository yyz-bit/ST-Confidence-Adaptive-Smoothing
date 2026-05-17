import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Summarize multi-view ablation and method comparison tables."
    )
    parser.add_argument("--extract-dirs", nargs="+", required=True)
    parser.add_argument("--fuse-dirs", nargs="+", required=True)
    parser.add_argument(
        "--stagate-postsmooth-summary",
        default="official_record/stagate_postproc_smooth_seed012_mean_std_20260419.csv",
    )
    parser.add_argument("--graphst-summary", default="results_graphst_fair_dlpfc_151507_151509/summary.csv")
    parser.add_argument("--spclue-summary", default="results_spclue_official_dlpfc_151507_151509/summary.csv")
    parser.add_argument("--output-dir", default="official_record")
    return parser.parse_args()


def read_csv(path: Path) -> List[Dict[str, str]]:
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def read_json(path: Path) -> Dict[str, object]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def mean_std(values: List[float]) -> Dict[str, float]:
    if not values:
        return {"mean": float("nan"), "std": float("nan")}
    mean_val = sum(values) / len(values)
    if len(values) == 1:
        return {"mean": mean_val, "std": 0.0}
    var = sum((x - mean_val) ** 2 for x in values) / (len(values) - 1)
    return {"mean": mean_val, "std": var ** 0.5}


def aggregate_extract(extract_dirs: List[Path], sample_ids: List[str]) -> Dict[str, Dict[str, Dict[str, float]]]:
    stats_by_view = {view: {} for view in ["local", "global", "expr"]}
    for view in stats_by_view:
        overall_values = []
        for sample_id in sample_ids:
            values = []
            for extract_dir in extract_dirs:
                metrics_path = extract_dir / sample_id / f"metrics_{view}.json"
                if not metrics_path.exists():
                    continue
                metrics = read_json(metrics_path)
                value = float(metrics["ari_refined"])
                values.append(value)
                overall_values.append(value)
            stats_by_view[view][sample_id] = mean_std(values)
        stats_by_view[view]["mean"] = mean_std(overall_values)
    return stats_by_view


def aggregate_fuse(fuse_dirs: List[Path], sample_ids: List[str]) -> Dict[str, Dict[str, Dict[str, float]]]:
    keys = ["fused_ari_refined", "final_ari_refined"]
    stats_by_key = {key: {} for key in keys}
    for key in keys:
        overall_values = []
        for sample_id in sample_ids:
            values = []
            for fuse_dir in fuse_dirs:
                summary_path = fuse_dir / "summary.csv"
                if not summary_path.exists():
                    continue
                rows = read_csv(summary_path)
                row = next((r for r in rows if r["sample_id"] == sample_id), None)
                if row is None:
                    continue
                value = float(row[key])
                values.append(value)
                overall_values.append(value)
            stats_by_key[key][sample_id] = mean_std(values)
        stats_by_key[key]["mean"] = mean_std(overall_values)
    return stats_by_key


def write_ablation_table(
    out_path: Path,
    stagate_rows: List[Dict[str, str]],
    extract_stats: Dict[str, Dict[str, Dict[str, float]]],
    fuse_stats: Dict[str, Dict[str, Dict[str, float]]],
    sample_ids: List[str],
) -> None:
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["method", "sample_id", "ari_refined_mean", "ari_refined_std", "report_type"])
        for sample_id in sample_ids + ["mean"]:
            stagate_key = "overall" if sample_id == "mean" else sample_id
            official_row = next(
                r for r in stagate_rows if r["method"] == "STAGATE" and r["sample_id"] == stagate_key
            )
            writer.writerow(
                [
                    "STAGATE-official",
                    sample_id,
                    official_row["mean_ari_refined"],
                    official_row["std_ari_refined"],
                    "mean+-std",
                ]
            )
            for method, source_key in [
                ("STAGATE-local", "local"),
                ("STAGATE-global", "global"),
                ("STAGATE-expr", "expr"),
            ]:
                stats = extract_stats[source_key][sample_id]
                writer.writerow([method, sample_id, f"{stats['mean']:.6f}", f"{stats['std']:.6f}", "mean+-std"])

            fused_stats = fuse_stats["fused_ari_refined"][sample_id]
            final_stats = fuse_stats["final_ari_refined"][sample_id]
            writer.writerow(["MV-Fused", sample_id, f"{fused_stats['mean']:.6f}", f"{fused_stats['std']:.6f}", "mean+-std"])
            writer.writerow(
                ["MV-Fused+Smooth", sample_id, f"{final_stats['mean']:.6f}", f"{final_stats['std']:.6f}", "mean+-std"]
            )


def write_compare_table(
    out_path: Path,
    stagate_rows: List[Dict[str, str]],
    fuse_stats: Dict[str, Dict[str, Dict[str, float]]],
    graphst_rows: List[Dict[str, str]],
    spclue_rows: List[Dict[str, str]],
    sample_ids: List[str],
) -> None:
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["method", "sample_id", "ari_refined_mean", "ari_refined_std", "report_type"])
        for sample_id in sample_ids + ["mean"]:
            stagate_key = "overall" if sample_id == "mean" else sample_id
            official_row = next(
                r for r in stagate_rows if r["method"] == "STAGATE" and r["sample_id"] == stagate_key
            )
            postsmooth_row = next(
                r for r in stagate_rows if r["method"] == "STAGATE-PostSmooth" and r["sample_id"] == stagate_key
            )
            mv_stats = fuse_stats["final_ari_refined"][sample_id]

            graphst_row = next(r for r in graphst_rows if r["sample_id"] == sample_id)
            spclue_row = next(r for r in spclue_rows if r["sample_id"] == sample_id)

            writer.writerow(["STAGATE", sample_id, official_row["mean_ari_refined"], official_row["std_ari_refined"], "mean+-std"])
            writer.writerow(
                [
                    "STAGATE-PostSmooth",
                    sample_id,
                    postsmooth_row["mean_ari_refined"],
                    postsmooth_row["std_ari_refined"],
                    "mean+-std",
                ]
            )
            writer.writerow(
                ["MV-Fused+Smooth", sample_id, f"{mv_stats['mean']:.6f}", f"{mv_stats['std']:.6f}", "mean+-std"]
            )
            writer.writerow(["GraphST", sample_id, graphst_row["ari_refined"], "", "single run"])
            writer.writerow(["spCLUE", sample_id, spclue_row["ari_refined"], "", "single run"])


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    sample_ids = ["151507", "151508", "151509"]
    extract_dirs = [Path(p) for p in args.extract_dirs]
    fuse_dirs = [Path(p) for p in args.fuse_dirs]

    stagate_rows = read_csv(Path(args.stagate_postsmooth_summary))
    graphst_rows = read_csv(Path(args.graphst_summary))
    spclue_rows = read_csv(Path(args.spclue_summary))
    extract_stats = aggregate_extract(extract_dirs, sample_ids)
    fuse_stats = aggregate_fuse(fuse_dirs, sample_ids)

    write_ablation_table(
        output_dir / "multiview_ablation_table.csv",
        stagate_rows=stagate_rows,
        extract_stats=extract_stats,
        fuse_stats=fuse_stats,
        sample_ids=sample_ids,
    )
    write_compare_table(
        output_dir / "multiview_method_compare_table.csv",
        stagate_rows=stagate_rows,
        fuse_stats=fuse_stats,
        graphst_rows=graphst_rows,
        spclue_rows=spclue_rows,
        sample_ids=sample_ids,
    )


if __name__ == "__main__":
    main()
