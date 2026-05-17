import argparse
import csv
import json
import sys
import time
from pathlib import Path
from statistics import mean
from typing import Dict, List, Optional

import numpy as np
import scanpy as sc
import torch
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.preprocessing import LabelEncoder

from train_spclue_spp import run_mclust, set_seed


THIRD_PARTY_SPCLUE = Path(__file__).resolve().parent / "third_party" / "spCLUE-main"
if str(THIRD_PARTY_SPCLUE) not in sys.path:
    sys.path.insert(0, str(THIRD_PARTY_SPCLUE))

THIRD_PARTY_GRAPHST = Path(__file__).resolve().parent / "third_party" / "GraphST"
if str(THIRD_PARTY_GRAPHST) not in sys.path:
    sys.path.insert(0, str(THIRD_PARTY_GRAPHST))

from spCLUE.preprocess import preprocess as official_preprocess  # noqa: E402
from spCLUE.utils import refine_label  # noqa: E402
from GraphST.GraphST import GraphST  # noqa: E402
from GraphST.preprocess import construct_interaction, permutation  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run GraphST on raw DLPFC data with the spCLUE preprocess and shared evaluation."
    )
    parser.add_argument("--samples", nargs="+", default=["151507", "151508", "151509"])
    parser.add_argument("--data-dir", default="data/raw")
    parser.add_argument("--output-dir", default="results_graphst_fair_dlpfc")
    parser.add_argument("--label-key", default="sce.layer_guess")
    parser.add_argument("--pca-dim", type=int, default=200)
    parser.add_argument("--graph-neighbors", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=600)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--embed-dim", type=int, default=64)
    parser.add_argument("--cluster-pca-dim", type=int, default=20)
    parser.add_argument("--alpha", type=float, default=10.0)
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument("--eval-refine-radius", type=int, default=30)
    parser.add_argument(
        "--mclust-model",
        default="EEE",
        help="Cluster on PCA-reduced latent embeddings. EEE is stable after PCA(20).",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def load_raw_official_sample(
    sample_id: str,
    data_dir: str,
    label_key: str,
    pca_dim: int,
):
    adata_path = Path(data_dir) / f"{sample_id}.h5ad"
    if not adata_path.exists():
        raise FileNotFoundError(f"Raw sample not found: {adata_path}")

    adata = sc.read_h5ad(str(adata_path))
    adata.var_names_make_unique()
    adata = official_preprocess(adata)

    x = np.asarray(adata.X, dtype=np.float32)
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    pca = PCA(n_components=min(pca_dim, x.shape[0] - 1, x.shape[1]), random_state=0)
    feat = pca.fit_transform(x).astype(np.float32)

    label_mask = None
    labels = None
    if label_key in adata.obs:
        label_mask = ~adata.obs[label_key].isna().to_numpy()
        labels = np.full(adata.n_obs, fill_value=-1, dtype=np.int64)
        if label_mask.any():
            encoder = LabelEncoder()
            labels[label_mask] = encoder.fit_transform(adata.obs.loc[label_mask, label_key].to_numpy())

    return adata, feat, labels, label_mask


def extract_latent_embedding(trainer: GraphST) -> np.ndarray:
    with torch.no_grad():
        trainer.model.eval()
        hidden_feat, _, _, _ = trainer.model(trainer.features, trainer.features_a, trainer.adj)
    return hidden_feat.detach().cpu().numpy().astype(np.float32)


def evaluate(
    embedding: np.ndarray,
    labels: np.ndarray,
    label_mask: np.ndarray,
    n_clusters: int,
    seed: int,
    adata: sc.AnnData,
    refine_radius: int,
    mclust_model: str,
    cluster_pca_dim: int,
) -> Dict[str, Optional[float]]:
    cluster_embedding = PCA(
        n_components=min(cluster_pca_dim, embedding.shape[0] - 1, embedding.shape[1]),
        random_state=seed,
    ).fit_transform(embedding)
    pred_mclust = run_mclust(cluster_embedding, n_clusters, seed, model_name=mclust_model)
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
    metrics: Dict[str, Optional[float]],
    latent_embedding: np.ndarray,
    reconstructed_embedding: np.ndarray,
    args: argparse.Namespace,
    sample_id: str,
    n_clusters: int,
) -> None:
    sample_output_dir.mkdir(parents=True, exist_ok=True)
    np.save(sample_output_dir / "embedding_latent.npy", latent_embedding)
    np.save(sample_output_dir / "embedding_recon.npy", reconstructed_embedding)

    with open(sample_output_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    with open(sample_output_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "sample_id": sample_id,
                "n_clusters": n_clusters,
                "pca_dim": args.pca_dim,
                "graph_neighbors": args.graph_neighbors,
                "epochs": args.epochs,
                "lr": args.lr,
                "weight_decay": args.weight_decay,
                "embed_dim": args.embed_dim,
                "cluster_pca_dim": args.cluster_pca_dim,
                "alpha": args.alpha,
                "beta": args.beta,
                "eval_refine_radius": args.eval_refine_radius,
                "mclust_model": args.mclust_model,
                "seed": args.seed,
                "device": args.device,
                "preprocess": "spCLUE.preprocess + PCA(200)",
                "method": "GraphST",
                "cluster_input": "PCA(cluster_pca_dim) of latent_hidden_embedding",
            },
            f,
            indent=2,
        )


def run_one_sample(sample_id: str, args: argparse.Namespace) -> Dict[str, Optional[float]]:
    set_seed(args.seed)
    adata, feat, labels, label_mask = load_raw_official_sample(
        sample_id=sample_id,
        data_dir=args.data_dir,
        label_key=args.label_key,
        pca_dim=args.pca_dim,
    )
    if labels is None or label_mask is None or int(label_mask.sum()) == 0:
        raise ValueError(f"Labels not found for sample {sample_id}; cannot compute ARI/NMI.")

    n_clusters = int(len(np.unique(labels[label_mask])))
    t0 = time.time()
    print("=" * 80)
    print(
        f"GraphST fair run sample {sample_id}: "
        f"spots={adata.n_obs}, labeled={int(label_mask.sum())}, clusters={n_clusters}"
    )
    print("=" * 80)

    # Skip GraphST's own HVG preprocess and feed a shared PCA(200) feature matrix.
    adata.var["highly_variable"] = True
    adata.obsm["feat"] = feat
    adata.obsm["feat_a"] = permutation(feat)
    construct_interaction(adata, n_neighbors=args.graph_neighbors)

    trainer = GraphST(
        adata=adata,
        device=torch.device(args.device),
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        epochs=args.epochs,
        dim_input=args.pca_dim,
        dim_output=args.embed_dim,
        random_seed=args.seed,
        alpha=args.alpha,
        beta=args.beta,
        datatype="10X",
    )
    trainer.train()

    latent_embedding = extract_latent_embedding(trainer)
    reconstructed_embedding = np.asarray(trainer.adata.obsm["emb"], dtype=np.float32)
    metrics = evaluate(
        embedding=latent_embedding,
        labels=labels,
        label_mask=label_mask,
        n_clusters=n_clusters,
        seed=args.seed,
        adata=trainer.adata,
        refine_radius=args.eval_refine_radius,
        mclust_model=args.mclust_model,
        cluster_pca_dim=args.cluster_pca_dim,
    )
    elapsed = time.time() - t0

    sample_output_dir = Path(args.output_dir) / sample_id
    save_sample_output(
        sample_output_dir,
        metrics,
        latent_embedding,
        reconstructed_embedding,
        args,
        sample_id,
        n_clusters,
    )

    if torch.device(args.device).type == "cuda":
        torch.cuda.empty_cache()

    return {
        "sample_id": sample_id,
        "n_spots": float(trainer.adata.n_obs),
        "n_labeled": float(label_mask.sum()),
        "n_clusters": float(n_clusters),
        **metrics,
        "time_sec": float(elapsed),
    }


def write_summary(output_dir: Path, rows: List[Dict[str, Optional[float]]]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    metric_keys = [
        "ari_mclust",
        "nmi_mclust",
        "ari_refined",
        "nmi_refined",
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
            f"ARI(mclust)={row['ari_mclust']:.4f} "
            f"ARI(refined)={row['ari_refined']:.4f} "
            f"time={row['time_sec']:.1f}s"
        )
    write_summary(Path(args.output_dir), rows)


if __name__ == "__main__":
    main()
