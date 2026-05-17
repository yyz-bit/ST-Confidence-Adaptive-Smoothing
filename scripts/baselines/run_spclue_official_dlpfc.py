import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from statistics import mean
from typing import Dict, List, Optional

import scanpy as sc
import torch
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score


THIRD_PARTY_ROOT = Path(__file__).resolve().parent / "third_party" / "spCLUE-main"
if str(THIRD_PARTY_ROOT) not in sys.path:
    sys.path.insert(0, str(THIRD_PARTY_ROOT))

import spCLUE  # noqa: E402


OFFICIAL_DLPFC_CLUSTERS = {
    "151507": 7,
    "151508": 7,
    "151509": 7,
    "151510": 7,
    "151669": 5,
    "151670": 5,
    "151671": 5,
    "151672": 5,
    "151673": 7,
    "151674": 7,
    "151675": 7,
    "151676": 7,
}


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
            r"C:\env\spclue_he\Lib\R\bin\Rscript.exe",
            "Rscript",
            "R.exe",
        ]
    )

    for candidate in candidates:
        resolved = shutil.which(candidate) if not Path(candidate).exists() else candidate
        if resolved:
            return resolved

    raise FileNotFoundError("No Rscript/R executable found for mclust evaluation.")


def run_mclust_subprocess(embedding, n_clusters: int, seed: int, model_name: str = "EEE"):
    import numpy as np

    r_executable = resolve_rscript()
    tmpdir = Path(tempfile.mkdtemp(prefix="official_spclue_mclust_"))
    csv_path = tmpdir / "embed.csv"
    labels_path = tmpdir / "labels.txt"
    script_path = tmpdir / "run_mclust.R"

    np.savetxt(csv_path, embedding, delimiter=",", fmt="%.8f")
    r_script = f"""
    set.seed({seed})
    X <- as.matrix(read.csv("{csv_path.as_posix()}", header=FALSE))
    suppressMessages(library(mclust))
    model <- Mclust(X, G={n_clusters}, modelNames="{model_name}", verbose=FALSE)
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
        return labels.astype(int)
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the official spCLUE DLPFC pipeline on raw h5ad files."
    )
    parser.add_argument(
        "--samples",
        nargs="+",
        default=["151507", "151508", "151509"],
        help="DLPFC sample IDs.",
    )
    parser.add_argument("--data-dir", default="data/raw")
    parser.add_argument("--output-dir", default="results_spclue_official_dlpfc")
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def official_cluster_count(sample_id: str) -> int:
    if sample_id not in OFFICIAL_DLPFC_CLUSTERS:
        raise KeyError(f"Unknown DLPFC sample: {sample_id}")
    return OFFICIAL_DLPFC_CLUSTERS[sample_id]


def evaluate(
    adata: sc.AnnData,
    label_key: str,
) -> Dict[str, float]:
    valid = adata.obs[label_key].notna().to_numpy()
    true_labels = adata.obs.loc[valid, label_key].to_numpy()
    pred_mclust = adata.obs.loc[valid, "mclust"].to_numpy()
    pred_refined = adata.obs.loc[valid, "mclust_refined"].to_numpy()

    return {
        "ari_mclust": float(adjusted_rand_score(true_labels, pred_mclust)),
        "nmi_mclust": float(normalized_mutual_info_score(true_labels, pred_mclust)),
        "ari_refined": float(adjusted_rand_score(true_labels, pred_refined)),
        "nmi_refined": float(normalized_mutual_info_score(true_labels, pred_refined)),
    }


def run_one_sample(sample_id: str, args: argparse.Namespace) -> Dict[str, Optional[float]]:
    sample_path = Path(args.data_dir) / f"{sample_id}.h5ad"
    if not sample_path.exists():
        raise FileNotFoundError(f"Raw sample not found: {sample_path}")

    n_clusters = official_cluster_count(sample_id)
    t0 = time.time()

    spCLUE.fix_seed(args.seed)
    adata = sc.read_h5ad(sample_path)
    adata.var_names_make_unique()

    # Follow the official DLPFC notebook exactly:
    # preprocess() -> PCA(200) -> prepare_graph(spatial/expr) -> spCLUE -> mclust + refine
    adata = spCLUE.preprocess(adata)
    adata.obsm["X_pca"] = PCA(n_components=200, random_state=args.seed).fit_transform(adata.X)
    graph_dict = {
        "spatial": spCLUE.prepare_graph(adata, "spatial"),
        "expr": spCLUE.prepare_graph(adata, "expr"),
    }

    model = spCLUE.spCLUE(
        adata.obsm["X_pca"],
        graph_dict,
        n_clusters=n_clusters,
        epochs=args.epochs,
        random_seed=args.seed,
        device=torch.device(args.device),
    )
    _, embedding = model.train()
    adata.obsm["spCLUE"] = embedding
    mclust_labels = run_mclust_subprocess(embedding, n_clusters=n_clusters, seed=args.seed)
    adata.obs["mclust"] = mclust_labels.astype(str)
    refined_labels = spCLUE.refine_label(adata, radius=30, key="mclust")
    adata.obs["mclust_refined"] = refined_labels.astype(str)

    metrics = evaluate(adata, label_key="sce.layer_guess")
    elapsed = time.time() - t0

    sample_output_dir = Path(args.output_dir) / sample_id
    sample_output_dir.mkdir(parents=True, exist_ok=True)
    adata.write_h5ad(sample_output_dir / "adata_result.h5ad")
    with open(sample_output_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    with open(sample_output_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "sample_id": sample_id,
                "n_clusters": n_clusters,
                "epochs": args.epochs,
                "seed": args.seed,
                "device": args.device,
                "pipeline": "official_notebook_dlpfc",
            },
            f,
            indent=2,
        )

    return {
        "sample_id": sample_id,
        "n_spots": float(adata.n_obs),
        "n_clusters": float(n_clusters),
        **metrics,
        "time_sec": float(elapsed),
    }


def write_summary(output_dir: Path, rows: List[Dict[str, Optional[float]]]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    metric_keys = ["ari_mclust", "nmi_mclust", "ari_refined", "nmi_refined", "time_sec"]
    averages = {}
    for key in metric_keys:
        vals = [row[key] for row in rows if row.get(key) is not None]
        averages[key] = mean(vals) if vals else None

    with open(output_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump({"rows": rows, "mean": averages}, f, indent=2)

    with open(output_dir / "summary.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["sample_id", "n_spots", "n_clusters", *metric_keys],
        )
        writer.writeheader()
        writer.writerows(rows)
        writer.writerow({"sample_id": "mean", "n_spots": "", "n_clusters": "", **averages})


def main() -> None:
    args = parse_args()
    rows = []
    for sample_id in args.samples:
        print("=" * 80)
        print(f"Official spCLUE DLPFC run: {sample_id}")
        print("=" * 80)
        row = run_one_sample(sample_id, args)
        rows.append(row)
        print(
            f"sample={sample_id} "
            f"ARI(mclust)={row['ari_mclust']:.4f} "
            f"ARI(refined)={row['ari_refined']:.4f} "
            f"time={row['time_sec']:.1f}s"
        )

    write_summary(Path(args.output_dir), rows)


if __name__ == "__main__":
    main()
