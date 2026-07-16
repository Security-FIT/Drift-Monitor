"""
Mahalanobis threshold setting and ROC curve analysis.

Computes per-sample Mahalanobis distance from the bonafide reference for
each dataset (bonafide + spoof), then:

  1. Plots ROC curves (bonafide vs spoof) for all three datasets on one figure.
  2. Bootstraps an operational threshold from the training bonafide distribution
     (empirical 95th and 99th percentile of self-Mahalanobis).
  3. Reports TPR (spoof detection rate) and FPR (bonafide false alarm rate)
     at each threshold, per dataset.

Usage:
    python threshold_analysis.py \
        --profiles  path/2019eval.npz path/2021DF.npz path/ASVspoof5.npz \
        --labels    2019eval 2021DF ASVspoof5 \
        --ref_dir   /path/to/drift_profiles/ \
        --output_dir /path/to/output/ \
        --n_bootstrap 1000
"""

import argparse
import json
import os
import sys
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

sys.path.insert(0, os.path.dirname(__file__))


DRIFT_PROFILES_DIR = "/storage/brno2/home/xproke14/PP1/detectors/Drift_monitoring/drift_profiles/"
DRIFT_ANALYSIS_DIR = "/storage/brno2/home/xproke14/PP1/detectors/Drift_monitoring/drift_analysis/"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Mahalanobis threshold setting and ROC curve analysis."
    )
    parser.add_argument("--profiles", nargs="+", required=True)
    parser.add_argument("--labels", nargs="+", required=True)
    parser.add_argument("--ref_dir", type=str, default=DRIFT_PROFILES_DIR)
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument(
        "--n_bootstrap",
        type=int,
        default=1000,
        help="Number of bootstrap rounds for threshold CI (default: 1000).",
    )
    return parser.parse_args()


def mahalanobis_per_sample(embs: np.ndarray, mean: np.ndarray, precision: np.ndarray) -> np.ndarray:
    """Per-sample Mahalanobis distances from reference (mean, precision)."""
    delta = embs - mean
    return np.sqrt(np.sum(np.dot(delta, precision) * delta, axis=1))


def bootstrap_threshold_ci(
    embs: np.ndarray,
    mean: np.ndarray,
    precision: np.ndarray,
    percentile: float,
    n_bootstrap: int,
    rng: np.random.Generator,
) -> tuple[float, float, float]:
    """
    Bootstrap CI for the <percentile>-th percentile of Mahalanobis distances
    of embs from (mean, precision).

    Returns (point_estimate, ci_low, ci_high) as 95% CI.
    """
    full_dists = mahalanobis_per_sample(embs, mean, precision)
    point_est = float(np.percentile(full_dists, percentile))

    boot_vals = []
    n = len(embs)
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        boot_dists = full_dists[idx]
        boot_vals.append(np.percentile(boot_dists, percentile))

    ci_low = float(np.percentile(boot_vals, 2.5))
    ci_high = float(np.percentile(boot_vals, 97.5))
    return point_est, ci_low, ci_high


def compute_tpr_fpr_at_threshold(
    labels: np.ndarray, scores: np.ndarray, threshold: float
) -> tuple[float, float]:
    """
    Given labels (0=bonafide, 1=spoof) and Mahalanobis scores,
    compute TPR (spoof correctly flagged) and FPR (bonafide incorrectly flagged)
    at a fixed threshold. Above threshold → predicted spoof.

    Returns (TPR, FPR).
    """
    pred_spoof = scores >= threshold
    spoof_mask = labels == 1
    bona_mask = labels == 0

    tpr = float(pred_spoof[spoof_mask].mean()) if spoof_mask.any() else float("nan")
    fpr = float(pred_spoof[bona_mask].mean()) if bona_mask.any() else float("nan")
    return tpr, fpr


def main() -> None:
    args = parse_args()

    if len(args.profiles) != len(args.labels):
        print("ERROR: --profiles and --labels must have the same number of entries.")
        sys.exit(1)

    if args.output_dir is None:
        timestamp = datetime.now().strftime("%d-%m_%H-%M-%S")
        args.output_dir = os.path.join(DRIFT_ANALYSIS_DIR, f"threshold_analysis_{timestamp}")
    os.makedirs(args.output_dir, exist_ok=True)
    print(f"\nOutput directory: {args.output_dir}")

    # Load bonafide reference
    ref_path = os.path.join(args.ref_dir, "reference_bonafide.npz")
    if not os.path.exists(ref_path):
        print(f"ERROR: Bonafide reference not found at {ref_path}")
        sys.exit(1)

    ref_data = np.load(ref_path, allow_pickle=True)
    ref_embs: np.ndarray = ref_data["embs"]
    mean: np.ndarray = ref_data["mean"]
    precision: np.ndarray = ref_data["precision"]
    print(f"Loaded bonafide reference: {ref_embs.shape[0]} samples, dim={ref_embs.shape[1]}")

    rng = np.random.default_rng(seed=42)

    # Step 1: empirical Mahalanobis distribution of training bonafide (self-distances)
    print("\nComputing training bonafide self-Mahalanobis distribution...")
    train_self_dists = mahalanobis_per_sample(ref_embs, mean, precision)

    print(f"  Mean:   {train_self_dists.mean():.4f}")
    print(f"  Std:    {train_self_dists.std():.4f}")
    print(f"  95th p: {np.percentile(train_self_dists, 95):.4f}")
    print(f"  99th p: {np.percentile(train_self_dists, 99):.4f}")

    # Bootstrap thresholds
    print(f"\nBootstrapping thresholds (n={args.n_bootstrap})...")
    thresh95, t95_lo, t95_hi = bootstrap_threshold_ci(ref_embs, mean, precision, 95, args.n_bootstrap, rng)
    thresh99, t99_lo, t99_hi = bootstrap_threshold_ci(ref_embs, mean, precision, 99, args.n_bootstrap, rng)
    print(f"  95th percentile threshold: {thresh95:.4f}  95% CI [{t95_lo:.4f}, {t95_hi:.4f}]")
    print(f"  99th percentile threshold: {thresh99:.4f}  95% CI [{t99_lo:.4f}, {t99_hi:.4f}]")

    # Plot: training bonafide Mahalanobis distribution with threshold lines
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(train_self_dists, bins=100, density=True, color="#4C72B0", alpha=0.7,
            label=f"Training bonafide (n={len(ref_embs):,})")
    ax.axvline(thresh95, color="orange", linewidth=2, linestyle="--",
               label=f"95th pct = {thresh95:.2f}")
    ax.axvline(thresh99, color="red", linewidth=2, linestyle="--",
               label=f"99th pct = {thresh99:.2f}")
    ax.set_xlabel("Mahalanobis distance")
    ax.set_ylabel("Density")
    ax.set_title("Training Bonafide Mahalanobis Distribution (ASVspoof2019 LA train)")
    ax.legend()
    plt.tight_layout()
    dist_plot_path = os.path.join(args.output_dir, "training_bonafide_mahal_distribution.png")
    plt.savefig(dist_plot_path, dpi=200)
    plt.close()
    print(f"  Distribution plot saved: {dist_plot_path}")

    # Step 2: ROC curves per dataset + threshold evaluation
    results: dict = {
        "thresholds": {
            "percentile_95": {"value": thresh95, "ci_lo": t95_lo, "ci_hi": t95_hi},
            "percentile_99": {"value": thresh99, "ci_lo": t99_lo, "ci_hi": t99_hi},
        },
        "datasets": {},
    }

    dataset_colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]
    fig_roc, ax_roc = plt.subplots(figsize=(8, 7))
    ax_roc.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random")

    # Also a per-dataset Mahalanobis distribution overlay
    fig_dist, ax_dist = plt.subplots(figsize=(10, 6))
    ax_dist.hist(train_self_dists, bins=100, density=True, color="gray", alpha=0.4,
                 label=f"Train bonafide (n={len(ref_embs):,})")

    for i, (profile_path, label) in enumerate(zip(args.profiles, args.labels)):
        print(f"\n{'='*60}")
        print(f"Dataset: {label}")

        if not os.path.exists(profile_path):
            print(f"  [WARNING] Profile not found — skipping.")
            continue

        data = np.load(profile_path, allow_pickle=True)
        embs: np.ndarray = data["embs"]
        if "labels" not in data:
            print(f"  [WARNING] No labels in profile — skipping.")
            continue
        labels_arr: np.ndarray = data["labels"].astype(int)

        if len(set(labels_arr.tolist())) < 2:
            print(f"  [WARNING] Only one class in {label} — skipping ROC/threshold.")
            continue

        print(f"  Samples: {len(labels_arr):,}  (bonafide: {(labels_arr==0).sum():,}, spoof: {(labels_arr==1).sum():,})")
        print(f"  Computing Mahalanobis per sample...")
        mahal_scores = mahalanobis_per_sample(embs, mean, precision)

        # AUROC
        auroc = float(roc_auc_score(labels_arr, mahal_scores))
        print(f"  AUROC: {auroc:.4f}")

        # ROC curve
        fpr, tpr, roc_thresholds = roc_curve(labels_arr, mahal_scores)
        color = dataset_colors[i % len(dataset_colors)]
        ax_roc.plot(fpr, tpr, color=color, linewidth=2, label=f"{label}  (AUROC={auroc:.4f})")

        # Threshold evaluation
        tpr_95, fpr_95 = compute_tpr_fpr_at_threshold(labels_arr, mahal_scores, thresh95)
        tpr_99, fpr_99 = compute_tpr_fpr_at_threshold(labels_arr, mahal_scores, thresh99)
        print(f"  At 95th pct threshold ({thresh95:.2f}): TPR={tpr_95:.4f}, FPR={fpr_95:.4f}")
        print(f"  At 99th pct threshold ({thresh99:.2f}): TPR={tpr_99:.4f}, FPR={fpr_99:.4f}")

        # Distribution overlay (bonafide + spoof separately)
        bona_dists = mahal_scores[labels_arr == 0]
        spoof_dists = mahal_scores[labels_arr == 1]
        ax_dist.hist(bona_dists, bins=100, density=True, alpha=0.4, color=color,
                     label=f"{label} bonafide", linestyle="solid")
        ax_dist.hist(spoof_dists, bins=100, density=True, alpha=0.2, color=color,
                     label=f"{label} spoof", linestyle="dashed", histtype="step", linewidth=2)

        results["datasets"][label] = {
            "n_samples": int(len(labels_arr)),
            "n_bonafide": int((labels_arr == 0).sum()),
            "n_spoof": int((labels_arr == 1).sum()),
            "auroc": auroc,
            "threshold_95": {
                "threshold": thresh95,
                "tpr": tpr_95,
                "fpr": fpr_95,
            },
            "threshold_99": {
                "threshold": thresh99,
                "tpr": tpr_99,
                "fpr": fpr_99,
            },
        }

    # Finalize ROC plot
    ax_roc.set_xlabel("False Positive Rate (bonafide flagged as spoof)")
    ax_roc.set_ylabel("True Positive Rate (spoof correctly flagged)")
    ax_roc.set_title("ROC Curves — Mahalanobis Distance as Spoof Detector")
    ax_roc.legend(loc="lower right")
    ax_roc.set_xlim([0, 1])
    ax_roc.set_ylim([0, 1.01])
    plt.tight_layout()
    roc_path = os.path.join(args.output_dir, "roc_curves.png")
    fig_roc.savefig(roc_path, dpi=200)
    plt.close(fig_roc)
    print(f"\nROC plot saved: {roc_path}")

    # Finalize distribution overlay plot
    ax_dist.axvline(thresh95, color="orange", linewidth=2, linestyle="--",
                    label=f"95th pct threshold = {thresh95:.2f}")
    ax_dist.axvline(thresh99, color="red", linewidth=2, linestyle="--",
                    label=f"99th pct threshold = {thresh99:.2f}")
    ax_dist.set_xlabel("Mahalanobis distance")
    ax_dist.set_ylabel("Density")
    ax_dist.set_title("Mahalanobis Distributions per Dataset with Operational Thresholds")
    ax_dist.legend(fontsize=8)
    plt.tight_layout()
    dist_overlay_path = os.path.join(args.output_dir, "mahal_distribution_overlay.png")
    fig_dist.savefig(dist_overlay_path, dpi=200)
    plt.close(fig_dist)
    print(f"Distribution overlay saved: {dist_overlay_path}")

    # Save results JSON
    results_path = os.path.join(args.output_dir, "threshold_results.json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results saved: {results_path}")

    # Print summary table
    print(f"\n{'Dataset':<15} {'AUROC':>8} {'TPR@95%':>10} {'FPR@95%':>10} {'TPR@99%':>10} {'FPR@99%':>10}")
    for label, d in results["datasets"].items():
        print(
            f"{label:<15} {d['auroc']:>8.4f}"
            f" {d['threshold_95']['tpr']:>10.4f}"
            f" {d['threshold_95']['fpr']:>10.4f}"
            f" {d['threshold_99']['tpr']:>10.4f}"
            f" {d['threshold_99']['fpr']:>10.4f}"
        )

    print("\nDone.")


if __name__ == "__main__":
    main()
