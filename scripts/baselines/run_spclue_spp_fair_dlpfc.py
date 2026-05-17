import argparse
import csv
import json
from pathlib import Path
from statistics import mean
from typing import Dict, List, Optional

import torch

from model_spclue_spp import SpCLUEBackbone, SpCLUESPPLoss
from train_spclue_spp import (
    load_raw_official_sample,
    prepare_official_graphs,
    save_results,
    set_seed,
    train,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run thesis SpCLUE+SPP model on raw DLPFC data with the official preprocess/graph pipeline."
    )
    parser.add_argument("--samples", nargs="+", default=["151507", "151508", "151509"])
    parser.add_argument("--data-dir", default="data/raw")
    parser.add_argument("--output-dir", default="results_spclue_spp_fair_dlpfc")
    parser.add_argument("--label-key", default="sce.layer_guess")
    parser.add_argument("--pca-dim", type=int, default=200)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--embed-dim", type=int, default=24)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--graph-corr", type=float, default=0.4)
    parser.add_argument("--n-neighbors", type=int, default=12)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--kappa", type=float, default=0.1)
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument("--gamma", type=float, default=1.0)
    parser.add_argument("--lambda-smooth", type=float, default=0.1)
    parser.add_argument("--lambda-proto", type=float, default=0.03)
    parser.add_argument("--tau", type=float, default=0.5)
    parser.add_argument("--proto-confidence", type=float, default=0.25)
    parser.add_argument("--proto-mode", choices=["soft_q", "kmeans"], default="kmeans")
    parser.add_argument("--proto-update-interval", type=int, default=10)
    parser.add_argument("--proto-margin", type=float, default=0.05)
    parser.add_argument("--proto-start-epoch", type=int, default=30)
    parser.add_argument("--eval-refine-radius", type=int, default=30)
    parser.add_argument("--mclust-model", default="EEE")
    parser.add_argument(
        "--selection-metric",
        choices=["loss", "final", "ari_kmeans", "ari_mclust", "ari_refined", "ari_head"],
        default="loss",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--log-interval", type=int, default=20)
    return parser.parse_args()


def run_one_sample(sample_id: str, args: argparse.Namespace) -> Dict[str, Optional[float]]:
    set_seed(args.seed)
    adata, x_np, labels, label_mask = load_raw_official_sample(
        sample_id=sample_id,
        data_dir=args.data_dir,
        pca_dim=args.pca_dim,
        label_key=args.label_key,
    )
    if labels is None or label_mask is None or label_mask.sum() == 0:
        raise ValueError(f"Labels not found for sample {sample_id}; cannot compute ARI/NMI.")

    n_clusters = int(len(set(labels[label_mask].tolist())))
    print("=" * 80)
    print(f"Fair raw run sample {sample_id}: spots={adata.n_obs}, labeled={int(label_mask.sum())}, clusters={n_clusters}")
    print("=" * 80)

    adj_spatial, adj_expr = prepare_official_graphs(adata, n_neighbors=args.n_neighbors)

    device = torch.device(args.device)
    x = torch.tensor(x_np, dtype=torch.float32, device=device)
    adj_spatial = adj_spatial.to(device)
    adj_expr = adj_expr.to(device)

    model = SpCLUEBackbone(
        dim_input=x.shape[1],
        dim_hidden=args.hidden_dim,
        dim_embed=args.embed_dim,
        n_clusters=n_clusters,
        dropout=args.dropout,
        graph_corr=args.graph_corr,
    ).to(device)

    loss_fn = SpCLUESPPLoss(
        n_clusters=n_clusters,
        device=device,
        kappa=args.kappa,
        beta=args.beta,
        gamma=args.gamma,
        lambda_smooth=args.lambda_smooth,
        lambda_proto=args.lambda_proto,
        tau=args.tau,
        proto_confidence=args.proto_confidence,
    ).to(device)

    metrics, embedding, q_fused = train(
        model=model,
        loss_fn=loss_fn,
        x=x,
        adj_spatial=adj_spatial,
        adj_expr=adj_expr,
        epochs=args.epochs,
        lr=args.lr,
        proto_start_epoch=args.proto_start_epoch,
        proto_mode=args.proto_mode,
        proto_update_interval=args.proto_update_interval,
        proto_margin=args.proto_margin,
        adata=adata,
        refine_radius=args.eval_refine_radius,
        labels=labels,
        label_mask=label_mask,
        n_clusters=n_clusters,
        seed=args.seed,
        log_interval=args.log_interval,
        selection_metric=args.selection_metric,
        mclust_model=args.mclust_model,
    )

    sample_output_dir = Path(args.output_dir) / sample_id
    save_results(sample_output_dir, metrics, embedding, q_fused, args)

    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "sample_id": sample_id,
        "n_spots": float(adata.n_obs),
        "n_labeled": float(label_mask.sum()),
        "n_clusters": float(n_clusters),
        **metrics,
    }


def write_summary(output_dir: Path, rows: List[Dict[str, Optional[float]]]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    metric_keys = [
        "ari_kmeans",
        "nmi_kmeans",
        "ari_mclust",
        "nmi_mclust",
        "ari_refined",
        "nmi_refined",
        "ari_head",
        "nmi_head",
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
            f"ARI(kmeans)={row['ari_kmeans']:.4f} "
            f"ARI(mclust)={row['ari_mclust']:.4f} "
            f"ARI(refined)={row['ari_refined']:.4f}"
        )
    write_summary(Path(args.output_dir), rows)


if __name__ == "__main__":
    main()
