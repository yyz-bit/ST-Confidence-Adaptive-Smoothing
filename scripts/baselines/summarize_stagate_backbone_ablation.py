import argparse
import csv
from pathlib import Path
from statistics import mean
from typing import Dict, List


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Summarize STAGATE backbone ablation results from one or more summary.csv files."
    )
    parser.add_argument(
        "--method",
        action="append",
        required=True,
        help="Method definition in the form name=summary1.csv,summary2.csv,...",
    )
    parser.add_argument("--output-dir", required=True)
    return parser.parse_args()


def read_rows(summary_paths: List[Path]) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    for path in summary_paths:
        with path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row["sample_id"] == "mean":
                    continue
                rows.append(row)
    rows.sort(key=lambda item: item["sample_id"])
    return rows


def compute_means(rows: List[Dict[str, str]], metric_keys: List[str]) -> Dict[str, float]:
    return {
        key: mean(float(row[key]) for row in rows if row.get(key) not in ("", None))
        for key in metric_keys
    }


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    method_rows: Dict[str, List[Dict[str, str]]] = {}
    metric_keys = ["ari_mclust", "nmi_mclust", "ari_refined", "nmi_refined"]

    for item in args.method:
        name, raw_paths = item.split("=", 1)
        summary_paths = [Path(path.strip()) for path in raw_paths.split(",") if path.strip()]
        method_rows[name] = read_rows(summary_paths)

    sample_ids = sorted({row["sample_id"] for rows in method_rows.values() for row in rows})

    detail_path = output_dir / "detail.csv"
    with detail_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["method", "sample_id", *metric_keys],
        )
        writer.writeheader()
        for method, rows in method_rows.items():
            rows_by_sample = {row["sample_id"]: row for row in rows}
            for sample_id in sample_ids:
                row = rows_by_sample.get(sample_id)
                if row is None:
                    continue
                writer.writerow(
                    {
                        "method": method,
                        "sample_id": sample_id,
                        **{key: row[key] for key in metric_keys},
                    }
                )

    mean_path = output_dir / "mean.csv"
    with mean_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["method", *metric_keys, "delta_ari_refined_vs_backbone"],
        )
        writer.writeheader()

        backbone_mean = None
        for method, rows in method_rows.items():
            means = compute_means(rows, metric_keys)
            if method == "STAGATE_backbone":
                backbone_mean = means["ari_refined"]
            writer.writerow(
                {
                    "method": method,
                    **means,
                    "delta_ari_refined_vs_backbone": "",
                }
            )

    if backbone_mean is not None:
        with mean_path.open("r", encoding="utf-8", newline="") as f:
            reader = list(csv.DictReader(f))
        with mean_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=["method", *metric_keys, "delta_ari_refined_vs_backbone"],
            )
            writer.writeheader()
            for row in reader:
                delta = float(row["ari_refined"]) - backbone_mean
                row["delta_ari_refined_vs_backbone"] = f"{delta:.6f}"
                writer.writerow(row)


if __name__ == "__main__":
    main()
