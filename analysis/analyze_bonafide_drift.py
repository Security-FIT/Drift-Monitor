"""
Bonafide drift analysis across datasets.

Loads eval profiles for each dataset, filters bonafide samples (label == 0),
and computes Wasserstein + Mahalanobis distances vs the bonafide reference
(built from ASVspoof2019 LA training set).

Goal: verify that the bonafide cluster itself does not shift significantly
between datasets. If bonafide drifts as much as spoof, our Wasserstein
correlations with EER may be confounded.

Usage:
    python analyze_bonafide_drift.py \
        --profiles  path/to/eval_profile_2019eval.npz \
                    path/to/eval_profile_2021DF.npz \
                    path/to/eval_profile_5.npz \
        --labels    2019eval 2021DF ASVspoof5 \
        --ref_dir   /path/to/drift_profiles/ \
        --output_dir /path/to/output/
"""

import argparse
import json
import os
import sys
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import wasserstein_distance

# Allow running from dp/ directory
sys.path.insert(0, os.path.dirname(__file__))

# This script lives in analysis/; add the repo root to sys.path so root-level
# modules (cov_utils, drift_config, trainers) resolve regardless of CWD.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from trainers.DriftMonitor import DriftMonitor


DRIFT_PROFILES_DIR = "/storage/brno2/home/xproke14/PP1/detectors/Drift_monitoring/drift_profiles/"
DRIFT_ANALYSIS_DIR = "/storage/brno2/home/xproke14/PP1/detectors/Drift_monitoring/drift_analysis/"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Bonafide drift analysis across datasets."
    )
    parser.add_argument(
        "--profiles",
        nargs="+",
        required=True,
        help="Paths to eval_profile.npz files (one per dataset, in order matching --labels).",
    )
    parser.add_argument(
        "--labels",
        nargs="+",
        required=True,
        help="Display labels for each profile (e.g. '2019eval' '2021DF' 'ASVspoof5').",
    )
    parser.add_argument(
        "--ref_dir",
        type=str,
        default=DRIFT_PROFILES_DIR,
        help="Directory containing reference_bonafide.npz (and others).",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Output directory. Defaults to drift_analysis/bonafide_drift_<timestamp>/.",
    )
    return parser.parse_args()


def compute_wasserstein(ref_embs: np.ndarray, eval_embs: np.ndarray) -> float:
    """Average per-dimension Wasserstein-1 distance (marginal approximation)."""
    n_dims = ref_embs.shape[1]
    return float(
        np.mean([wasserstein_distance(ref_embs[:, i], eval_embs[:, i]) for i in range(n_dims)])
    )


def compute_mahalanobis_mean(eval_embs: np.ndarray, mean: np.ndarray, precision: np.ndarray) -> float:
    """Mean Mahalanobis distance of eval_embs from a reference (mean, precision)."""
    delta = eval_embs - mean
    dists = np.sqrt(np.sum(np.dot(delta, precision) * delta, axis=1))
    return float(np.mean(dists))


def load_bonafide_embs(profile_path: str) -> np.ndarray:
    """Load eval profile and return only bonafide embeddings (label == 0)."""
    data = np.load(profile_path, allow_pickle=True)
    embs: np.ndarray = data["embs"]

    if "labels" not in data:
        print(f"[WARNING] No 'labels' in {profile_path} — returning all embeddings as bonafide.")
        return embs

    labels: np.ndarray = data["labels"]
    bonafide_mask = labels == 0
    n_bonafide = int(bonafide_mask.sum())
    n_total = len(labels)
    print(f"  Loaded {n_bonafide} / {n_total} bonafide samples from {os.path.basename(profile_path)}")
    return embs[bonafide_mask]


def plot_bar(values: dict[str, float], title: str, ylabel: str, output_path: str) -> None:
    """Save a bar chart comparing values per dataset."""
    fig, ax = plt.subplots(figsize=(7, 5))
    colors = ["#4C72B0", "#DD8452", "#55A868"]
    bars = ax.bar(list(values.keys()), list(values.values()), color=colors[: len(values)])
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_xlabel("Dataset")
    for bar, val in zip(bars, values.values()):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 0.01 * max(values.values()),
            f"{val:.1f}",
            ha="center",
            va="bottom",
            fontsize=10,
        )
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()
    print(f"  Plot saved: {output_path}")


def main() -> None:
    args = parse_args()

    if len(args.profiles) != len(args.labels):
        print("ERROR: --profiles and --labels must have the same number of entries.")
        sys.exit(1)

    # Set up output directory
    if args.output_dir is None:
        timestamp = datetime.now().strftime("%d-%m_%H-%M-%S")
        args.output_dir = os.path.join(DRIFT_ANALYSIS_DIR, f"bonafide_drift_{timestamp}")
    os.makedirs(args.output_dir, exist_ok=True)
    print(f"\nOutput directory: {args.output_dir}")

    # Load bonafide reference profile
    ref_path = os.path.join(args.ref_dir, "reference_bonafide.npz")
    if not os.path.exists(ref_path):
        print(f"ERROR: Bonafide reference not found at {ref_path}")
        sys.exit(1)

    ref_data = np.load(ref_path, allow_pickle=True)
    ref_embs: np.ndarray = ref_data["embs"]
    ref_mean: np.ndarray = ref_data["mean"]
    ref_precision: np.ndarray = ref_data["precision"]
    print(f"\nLoaded bonafide reference: {ref_embs.shape[0]} samples, dim={ref_embs.shape[1]}")

    # Also compute Mahalanobis of training bonafide from itself (baseline / self-check)
    train_self_mahal = compute_mahalanobis_mean(ref_embs, ref_mean, ref_precision)
    print(f"  Training bonafide self-Mahalanobis (baseline): {train_self_mahal:.4f}")

    # Process each eval profile
    results: dict = {
        "training_bonafide_self_mahalanobis": train_self_mahal,
        "datasets": {},
    }

    wasserstein_values: dict[str, float] = {}
    mahalanobis_values: dict[str, float] = {}

    for profile_path, label in zip(args.profiles, args.labels):
        print(f"\n{'='*60}")
        print(f"Dataset: {label}")
        print(f"Profile: {profile_path}")

        if not os.path.exists(profile_path):
            print(f"  [WARNING] Profile not found — skipping.")
            continue

        bonafide_embs = load_bonafide_embs(profile_path)

        if len(bonafide_embs) == 0:
            print(f"  [WARNING] No bonafide samples found in profile — skipping.")
            continue

        print(f"  Computing Wasserstein distance...")
        w_dist = compute_wasserstein(ref_embs, bonafide_embs)
        print(f"  Computing Mahalanobis distance...")
        m_dist = compute_mahalanobis_mean(bonafide_embs, ref_mean, ref_precision)

        print(f"  Wasserstein (bonafide ref vs {label} bonafide): {w_dist:.2f}")
        print(f"  Mahalanobis (bonafide ref vs {label} bonafide): {m_dist:.4f}")

        wasserstein_values[label] = w_dist
        mahalanobis_values[label] = m_dist

        results["datasets"][label] = {
            "n_bonafide": len(bonafide_embs),
            "wasserstein_vs_train_bonafide": w_dist,
            "mahalanobis_vs_train_bonafide": m_dist,
        }

    # Compare: spoof drift (from summary.json) vs bonafide drift for context
    print(f"\n{'='*60}")
    print("Summary: bonafide drift vs training bonafide reference")
    print(f"{'='*60}")
    print(f"{'Dataset':<15} {'Wasserstein':>14} {'Mahalanobis':>14}")
    print(f"{'(train self)':.<15} {'—':>14} {train_self_mahal:>14.4f}")
    for label in args.labels:
        if label in results["datasets"]:
            d = results["datasets"][label]
            print(f"{label:<15} {d['wasserstein_vs_train_bonafide']:>14.2f} {d['mahalanobis_vs_train_bonafide']:>14.4f}")

    # Save results JSON
    results_path = os.path.join(args.output_dir, "bonafide_drift_results.json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved: {results_path}")

    # Bar plots
    if wasserstein_values:
        plot_bar(
            wasserstein_values,
            "Bonafide Wasserstein Drift vs Training Bonafide Reference",
            "Avg. Wasserstein-1 distance",
            os.path.join(args.output_dir, "bonafide_drift_wasserstein.png"),
        )
        plot_bar(
            mahalanobis_values,
            "Bonafide Mahalanobis Drift vs Training Bonafide Reference",
            "Mean Mahalanobis distance",
            os.path.join(args.output_dir, "bonafide_drift_mahalanobis.png"),
        )

    # Side-by-side comparison plot: bonafide drift vs spoof drift
    # (Spoof Wasserstein values from the main summary — hardcoded from known results for reference)
    known_spoof_wass = {
        "2019eval": 2735.6,
        "2021DF": 3112.3,
        "ASVspoof5": 3678.9,
    }
    # Only plot if labels match known keys
    if all(lbl in known_spoof_wass for lbl in args.labels):
        fig, ax = plt.subplots(figsize=(9, 6))
        x = np.arange(len(args.labels))
        width = 0.35
        bonafide_bars = [wasserstein_values.get(lbl, 0) for lbl in args.labels]
        spoof_bars = [known_spoof_wass[lbl] for lbl in args.labels]
        ax.bar(x - width / 2, bonafide_bars, width, label="Bonafide drift", color="#4C72B0")
        ax.bar(x + width / 2, spoof_bars, width, label="Spoof drift (vs bonafide ref)", color="#DD8452")
        ax.set_xticks(x)
        ax.set_xticklabels(args.labels)
        ax.set_ylabel("Avg. Wasserstein-1 distance")
        ax.set_title("Bonafide vs Spoof Wasserstein Drift Across Datasets")
        ax.legend()
        plt.tight_layout()
        compare_path = os.path.join(args.output_dir, "bonafide_vs_spoof_drift.png")
        plt.savefig(compare_path, dpi=200)
        plt.close()
        print(f"  Comparison plot saved: {compare_path}")

    print("\nDone.")


if __name__ == "__main__":
    main()
