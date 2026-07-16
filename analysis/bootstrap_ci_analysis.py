"""
Bootstrap confidence interval analysis for key drift metrics.

Computes 95% bootstrap CIs for:
  - AUROC (bonafide-vs-spoof, Mahalanobis score)
  - Mahalanobis mean (spoof samples vs bonafide reference)
  - Wasserstein distance (spoof samples vs bonafide reference)
    Note: Wasserstein CI uses a random subsample per round to keep runtime feasible.

All intervals use the percentile bootstrap method (B=1000 rounds).

Usage:
    python bootstrap_ci_analysis.py \
        --profiles  path/2019eval.npz path/2021DF.npz path/ASVspoof5.npz \
        --labels    2019eval 2021DF ASVspoof5 \
        --ref_dir   /path/to/drift_profiles/ \
        --output_dir /path/to/output/ \
        --n_bootstrap 1000 \
        --wass_subsample 5000
"""

import argparse
import json
import os
import sys
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import wasserstein_distance
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(__file__))

# This script lives in analysis/; add the repo root to sys.path so root-level
# modules (cov_utils, drift_config, trainers) resolve regardless of CWD.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cov_utils import RefModel


DRIFT_PROFILES_DIR = "/storage/brno2/home/xproke14/PP1/detectors/Drift_monitoring/drift_profiles/"
DRIFT_ANALYSIS_DIR = "/storage/brno2/home/xproke14/PP1/detectors/Drift_monitoring/drift_analysis/"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Bootstrap CI analysis for AUROC, Mahalanobis, and Wasserstein."
    )
    parser.add_argument("--profiles", nargs="+", required=True)
    parser.add_argument("--labels",   nargs="+", required=True)
    parser.add_argument("--ref_dir",    type=str, default=DRIFT_PROFILES_DIR)
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument(
        "--n_bootstrap",
        type=int,
        default=1000,
        help="Number of bootstrap rounds (default: 1000).",
    )
    parser.add_argument(
        "--wass_subsample",
        type=int,
        default=5000,
        help="Subsample size per round for Wasserstein bootstrap (default: 5000). "
             "Set to 0 to use full dataset (very slow for large datasets).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility.",
    )
    parser.add_argument(
        "--cov_reg", type=str, default="none",
        help="Covariance regularization for the Mahalanobis precision: "
             "none (saved LedoitWolf) | ledoitwolf | ridge:<c> | shrink:<a> | pca:<k>.",
    )
    parser.add_argument(
        "--standardize", action="store_true",
        help="Per-dimension z-score the embeddings (from the reference) first.",
    )
    return parser.parse_args()


def mahalanobis_per_sample(embs: np.ndarray, mean: np.ndarray, precision: np.ndarray) -> np.ndarray:
    """Per-sample Mahalanobis distance from (mean, precision)."""
    delta = embs - mean
    # Clip the quadratic form at 0: mathematically >= 0, but floating-point error
    # can make it slightly negative for in-domain samples near the mean -> sqrt NaN.
    m2 = np.sum(np.dot(delta, precision) * delta, axis=1)
    return np.sqrt(np.maximum(m2, 0.0))


def wasserstein_avg(ref_embs: np.ndarray, eval_embs: np.ndarray) -> float:
    """Average per-dimension Wasserstein-1 (marginal approximation)."""
    n_dims = ref_embs.shape[1]
    return float(
        np.mean([wasserstein_distance(ref_embs[:, i], eval_embs[:, i]) for i in range(n_dims)])
    )


def bootstrap_metric(
    compute_fn,
    n_bootstrap: int,
    rng: np.random.Generator,
    **fn_kwargs,
) -> tuple[float, float, float]:
    """
    Generic percentile bootstrap.

    compute_fn receives **fn_kwargs and returns a scalar.
    Returns (point_estimate, ci_lo, ci_hi).
    """
    point = compute_fn(**fn_kwargs)
    boots = []
    for _ in range(n_bootstrap):
        boots.append(compute_fn(**fn_kwargs, _rng=rng))
    ci_lo = float(np.percentile(boots, 2.5))
    ci_hi = float(np.percentile(boots, 97.5))
    return float(point), ci_lo, ci_hi


def _auroc_fn(labels: np.ndarray, scores: np.ndarray, _rng=None) -> float:
    """AUROC with optional bootstrap resampling."""
    if _rng is not None:
        idx = _rng.integers(0, len(labels), size=len(labels))
        labels, scores = labels[idx], scores[idx]
    if len(set(labels.tolist())) < 2:
        return float("nan")
    return float(roc_auc_score(labels, scores))


def _mahal_mean_fn(spoof_embs: np.ndarray, ref_model: RefModel, _rng=None) -> float:
    """Mean Mahalanobis distance with optional bootstrap resampling."""
    if _rng is not None:
        idx = _rng.integers(0, len(spoof_embs), size=len(spoof_embs))
        spoof_embs = spoof_embs[idx]
    return float(np.mean(ref_model.dist(spoof_embs)))


def _wasserstein_fn(
    ref_embs: np.ndarray,
    eval_embs: np.ndarray,
    subsample: int,
    _rng=None,
) -> float:
    """
    Wasserstein with optional bootstrap resampling.
    If subsample > 0, takes a random subsample of eval_embs per round to keep runtime feasible.
    """
    if _rng is not None:
        n = len(eval_embs)
        if subsample > 0:
            size = min(subsample, n)
            idx = _rng.integers(0, n, size=size)
            eval_embs = eval_embs[idx]
        else:
            idx = _rng.integers(0, n, size=n)
            eval_embs = eval_embs[idx]
    return wasserstein_avg(ref_embs, eval_embs)


def analyze_dataset(
    profile_path: str,
    label: str,
    ref_embs: np.ndarray,
    ref_model: RefModel,
    n_bootstrap: int,
    wass_subsample: int,
    rng: np.random.Generator,
) -> dict:
    """Compute bootstrap CIs for one dataset. Returns a results dict."""
    print(f"\n{'='*60}")
    print(f"Dataset: {label}")
    print(f"Profile: {profile_path}")

    if not os.path.exists(profile_path):
        print("  [WARNING] Profile not found — skipping.")
        return {}

    data = np.load(profile_path, allow_pickle=True)
    embs: np.ndarray = data["embs"]

    if "labels" not in data:
        print("  [WARNING] No labels — skipping.")
        return {}

    labels: np.ndarray = data["labels"].astype(int)
    spoof_mask = labels == 1
    spoof_embs = embs[spoof_mask]
    n_spoof = int(spoof_mask.sum())
    n_total = len(labels)

    print(f"  Samples: {n_total:,}  (spoof: {n_spoof:,}, bonafide: {n_total - n_spoof:,})")

    result: dict = {"n_samples": n_total, "n_spoof": n_spoof}

    # --- AUROC (requires both classes) ---
    if len(set(labels.tolist())) == 2:
        print(f"  Computing Mahalanobis per sample (all {n_total:,})...")
        all_mahal = ref_model.dist(embs)

        print(f"  Bootstrapping AUROC (n={n_bootstrap})...")
        auroc_boots = [
            _auroc_fn(labels, all_mahal, _rng=rng) for _ in range(n_bootstrap)
        ]
        auroc_point = float(roc_auc_score(labels, all_mahal))
        auroc_lo = float(np.percentile(auroc_boots, 2.5))
        auroc_hi = float(np.percentile(auroc_boots, 97.5))

        print(f"  AUROC: {auroc_point:.4f}  95% CI [{auroc_lo:.4f}, {auroc_hi:.4f}]")
        result["auroc"] = {"point": auroc_point, "ci_lo": auroc_lo, "ci_hi": auroc_hi}

        # --- Mahalanobis mean (spoof only) ---
        print(f"  Bootstrapping Mahalanobis mean for spoof (n={n_bootstrap})...")
        spoof_mahal = all_mahal[spoof_mask]
        mahal_point = float(np.mean(spoof_mahal))
        mahal_boots = [
            _mahal_mean_fn(spoof_embs, ref_model, _rng=rng) for _ in range(n_bootstrap)
        ]
        mahal_lo = float(np.percentile(mahal_boots, 2.5))
        mahal_hi = float(np.percentile(mahal_boots, 97.5))

        print(f"  Mahalanobis mean: {mahal_point:.4f}  95% CI [{mahal_lo:.4f}, {mahal_hi:.4f}]")
        result["mahalanobis_mean_spoof"] = {"point": mahal_point, "ci_lo": mahal_lo, "ci_hi": mahal_hi}

    else:
        print("  [WARNING] Only one class in labels — skipping AUROC and Mahalanobis CI.")

    # --- Wasserstein (spoof vs bonafide reference) ---
    print(f"  Bootstrapping Wasserstein (n={n_bootstrap}, subsample={wass_subsample or 'full'})...")
    wass_point = wasserstein_avg(ref_embs, spoof_embs)
    wass_boots = [
        _wasserstein_fn(ref_embs, spoof_embs, wass_subsample, _rng=rng) for _ in range(n_bootstrap)
    ]
    wass_lo = float(np.percentile(wass_boots, 2.5))
    wass_hi = float(np.percentile(wass_boots, 97.5))

    print(f"  Wasserstein: {wass_point:.2f}  95% CI [{wass_lo:.2f}, {wass_hi:.2f}]")
    wass_note = (
        f"Subsampled ({wass_subsample} samples/round)" if wass_subsample > 0 else "Full dataset"
    )
    result["wasserstein_spoof"] = {
        "point": wass_point,
        "ci_lo": wass_lo,
        "ci_hi": wass_hi,
        "note": wass_note,
    }

    return result


def plot_ci_comparison(
    all_results: dict[str, dict],
    metric_key: str,
    metric_name: str,
    output_path: str,
) -> None:
    """Bar chart with 95% CI error bars comparing metric across datasets."""
    labels = [k for k in all_results if metric_key in all_results[k]]
    if not labels:
        return

    points = [all_results[k][metric_key]["point"] for k in labels]
    ci_lo  = [all_results[k][metric_key]["ci_lo"] for k in labels]
    ci_hi  = [all_results[k][metric_key]["ci_hi"] for k in labels]

    err_lo = [p - lo for p, lo in zip(points, ci_lo)]
    err_hi = [hi - p  for p, hi in zip(points, ci_hi)]

    fig, ax = plt.subplots(figsize=(8, 5))
    colors = ["#4C72B0", "#DD8452", "#55A868"]
    x = np.arange(len(labels))
    bars = ax.bar(x, points, color=colors[: len(labels)], alpha=0.85)
    ax.errorbar(
        x, points,
        yerr=[err_lo, err_hi],
        fmt="none",
        capsize=6,
        color="black",
        linewidth=1.5,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_ylabel(metric_name)
    ax.set_title(f"{metric_name} with 95% Bootstrap CI")
    for bar, val in zip(bars, points):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + max(err_hi) * 0.05,
            f"{val:.4f}",
            ha="center", va="bottom", fontsize=9,
        )
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()
    print(f"  CI plot saved: {output_path}")


def main() -> None:
    args = parse_args()

    if len(args.profiles) != len(args.labels):
        print("ERROR: --profiles and --labels must have the same number of entries.")
        sys.exit(1)

    if args.output_dir is None:
        timestamp = datetime.now().strftime("%d-%m_%H-%M-%S")
        args.output_dir = os.path.join(DRIFT_ANALYSIS_DIR, f"bootstrap_ci_{timestamp}")
    os.makedirs(args.output_dir, exist_ok=True)
    print(f"\nOutput directory: {args.output_dir}")
    print(f"Bootstrap rounds: {args.n_bootstrap}")
    print(f"Wasserstein subsample: {args.wass_subsample if args.wass_subsample > 0 else 'full'}")

    rng = np.random.default_rng(seed=args.seed)

    # Load bonafide reference
    ref_path = os.path.join(args.ref_dir, "reference_bonafide.npz")
    if not os.path.exists(ref_path):
        print(f"ERROR: Bonafide reference not found at {ref_path}")
        sys.exit(1)
    ref_data = np.load(ref_path, allow_pickle=True)
    ref_embs: np.ndarray = ref_data["embs"]
    print(f"Loaded bonafide reference: {ref_embs.shape[0]} samples, dim={ref_embs.shape[1]}")
    print(f"Distance metric: cov_reg={args.cov_reg}, standardize={args.standardize}")
    # cov_reg=none without standardization reproduces the baseline (saved precision).
    ref_model = RefModel(ref_data, args.cov_reg, args.standardize)

    all_results: dict[str, dict] = {}

    for profile_path, label in zip(args.profiles, args.labels):
        all_results[label] = analyze_dataset(
            profile_path=profile_path,
            label=label,
            ref_embs=ref_embs,
            ref_model=ref_model,
            n_bootstrap=args.n_bootstrap,
            wass_subsample=args.wass_subsample,
            rng=rng,
        )

    # Save results JSON
    results_path = os.path.join(args.output_dir, "bootstrap_ci_results.json")
    with open(results_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults saved: {results_path}")

    # CI plots
    plot_ci_comparison(
        all_results, "auroc",
        "AUROC (bonafide vs spoof, Mahalanobis)",
        os.path.join(args.output_dir, "ci_auroc.png"),
    )
    plot_ci_comparison(
        all_results, "mahalanobis_mean_spoof",
        "Mahalanobis mean (spoof vs bonafide ref)",
        os.path.join(args.output_dir, "ci_mahalanobis.png"),
    )
    plot_ci_comparison(
        all_results, "wasserstein_spoof",
        "Wasserstein distance (spoof vs bonafide ref)",
        os.path.join(args.output_dir, "ci_wasserstein.png"),
    )

    # Print summary table
    print(f"\n{'='*80}")
    print("Bootstrap CI Summary (95%)")
    print(f"{'='*80}")
    print(f"{'Dataset':<15} {'Metric':<35} {'Point':>10} {'CI lo':>10} {'CI hi':>10}")
    print("-" * 80)

    metrics_display = [
        ("auroc",                "AUROC"),
        ("mahalanobis_mean_spoof", "Mahalanobis mean (spoof)"),
        ("wasserstein_spoof",    "Wasserstein (spoof)"),
    ]

    for label in args.labels:
        if label not in all_results:
            continue
        d = all_results[label]
        for key, name in metrics_display:
            if key not in d:
                continue
            m = d[key]
            print(
                f"{label:<15} {name:<35} {m['point']:>10.4f} {m['ci_lo']:>10.4f} {m['ci_hi']:>10.4f}"
            )
        print()

    print("Done.")


if __name__ == "__main__":
    main()
