"""
Per-cluster threshold classification — two-stage drift detection.

For each new sample, compute its Mahalanobis distance from BOTH the bonafide
and spoof reference clusters (d_b, d_s). Thresholds for each cluster are
derived empirically from the self-distance distribution of that cluster's
training samples (default: 95th percentile).

Each eval sample is classified into one of five categories:

  borderline            : d_b <= thresh_b AND d_s <= thresh_s
                          (near both clusters — ambiguous, rare)
  known_bonafide        : d_b <= thresh_b AND d_s >  thresh_s
                          (looks like genuine speech, not like known attacks)
  known_attack          : d_b >  thresh_b AND d_s <= thresh_s
                          (looks like training attacks A01-A06)
  novelty_bonafide_like : d_b >  thresh_b AND d_s >  thresh_s AND d_b < d_s
                          (novel, but closer to bonafide → likely new genuine domain)
  novelty_spoof_like    : d_b >  thresh_b AND d_s >  thresh_s AND d_b > d_s
                          (novel, but closer to spoof → likely new attack system)

Outputs per dataset:
  - Counts per category split by ground-truth label
  - Scatter plot in (d_b, d_s) space with threshold lines
  - Histogram of (d_b - d_s) for novelty cell (shows bimodality)

Usage:
    python per_cluster_classification.py \
        --profiles  path/2019.npz path/2021.npz path/5.npz \
        --labels    2019eval 2021DF ASVspoof5 \
        --bonafide_ref /path/to/reference_bonafide.npz \
        --spoof_ref    /path/to/reference_spoof.npz \
        --output_dir   /path/to/output/ \
        --percentile   95
"""

import argparse
import json
import os
import sys
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import gaussian_kde

sys.path.insert(0, os.path.dirname(__file__))

# This script lives in analysis/; add the repo root to sys.path so root-level
# modules (cov_utils, drift_config, trainers) resolve regardless of CWD.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cov_utils import RefModel, fit_threshold


DRIFT_PROFILES_DIR = "/storage/brno2/home/xproke14/PP1/detectors/Drift_monitoring/drift_profiles"
DRIFT_ANALYSIS_DIR = "/storage/brno2/home/xproke14/PP1/detectors/Drift_monitoring/drift_analysis"

CATEGORIES = [
    "borderline",
    "known_bonafide",
    "known_attack",
    "novelty_bonafide_like",
    "novelty_spoof_like",
]

CATEGORY_COLORS = {
    "borderline":            "#BBBBBB",
    "known_bonafide":        "#4C72B0",
    "known_attack":          "#DD8452",
    "novelty_bonafide_like": "#55A868",
    "novelty_spoof_like":    "#C44E52",
}

# Plot axes are capped at this percentile of the (d_b, d_s) distances so that a
# few extreme Mahalanobis outliers (common with ill-conditioned reference
# covariances, e.g. AASIST) do not collapse the view. Overridable via CLI.
AXIS_PERCENTILE = 99.0


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Per-cluster threshold classification.")
    p.add_argument("--profiles", nargs="+", required=True,
                   help="Paths to eval profile .npz files.")
    p.add_argument("--labels", nargs="+", required=True,
                   help="Display labels matching --profiles.")
    p.add_argument("--bonafide_ref", type=str,
                   default=os.path.join(DRIFT_PROFILES_DIR, "reference_bonafide.npz"),
                   help="Path to reference_bonafide.npz.")
    p.add_argument("--spoof_ref", type=str,
                   default=os.path.join(DRIFT_PROFILES_DIR, "reference_spoof.npz"),
                   help="Path to reference_spoof.npz.")
    p.add_argument("--output_dir", type=str, default=None)
    p.add_argument("--percentile", type=float, default=95.0,
                   help="Percentile of self-distance distribution used as threshold (default 95).")
    p.add_argument("--axis_percentile", type=float, default=99.0,
                   help="Cap plot axes at this percentile of distances so outliers "
                        "don't collapse the view (default 99). Lower it (e.g. 95) for "
                        "very heavy-tailed detectors like AASIST.")
    p.add_argument("--cov_reg", type=str, default="none",
                   help="Covariance regularization for the Mahalanobis precision: "
                        "none (saved LedoitWolf) | ledoitwolf | ridge:<c> | shrink:<a> | pca:<k>.")
    p.add_argument("--standardize", action="store_true",
                   help="Per-dimension z-score the embeddings (from the reference) "
                        "before computing covariance/distance.")
    p.add_argument("--threshold_method", type=str, default="percentile",
                   choices=["percentile", "gaussian", "gamma", "lognorm", "skewnorm"],
                   help="How to derive thresh_b/thresh_s from the reference self-distance "
                        "distribution at the --percentile tail (default: empirical percentile).")
    p.add_argument("--export_csv", action="store_true",
                   help="Also dump per-sample (d_b, d_s, label) to dist_<label>.csv for "
                        "offline plotting (e.g. the schematic overlay figure).")
    p.add_argument("--export_max", type=int, default=40000,
                   help="Max samples PER CLASS written to the export CSV (uniform "
                        "subsample with a fixed seed) so the file stays small enough to "
                        "copy off the cluster. 0 = write all samples.")
    return p.parse_args()


def mahalanobis_per_sample(embs: np.ndarray, mean: np.ndarray, precision: np.ndarray) -> np.ndarray:
    """Per-sample Mahalanobis distance from (mean, precision)."""
    delta = embs - mean
    # Clip the quadratic form at 0: mathematically >= 0, but floating-point error
    # can make it slightly negative for in-domain samples near the mean -> sqrt NaN.
    m2 = np.sum(np.dot(delta, precision) * delta, axis=1)
    return np.sqrt(np.maximum(m2, 0.0))


def categorize(d_b: np.ndarray, d_s: np.ndarray, thresh_b: float, thresh_s: float) -> np.ndarray:
    """
    Vectorised 5-category classifier. Returns an array of category strings.
    """
    out = np.empty(len(d_b), dtype=object)
    over_b = d_b > thresh_b
    over_s = d_s > thresh_s

    # Both thresholds crossed → novelty (split by which cluster is closer)
    novelty = over_b & over_s
    bonafide_like_mask = novelty & (d_b < d_s)
    spoof_like_mask    = novelty & (d_b >= d_s)

    out[bonafide_like_mask] = "novelty_bonafide_like"
    out[spoof_like_mask]    = "novelty_spoof_like"
    out[over_b & ~over_s] = "known_attack"
    out[~over_b & over_s] = "known_bonafide"
    out[~over_b & ~over_s] = "borderline"
    return out


def category_counts(
    categories: np.ndarray, ground_truth: np.ndarray
) -> dict[str, dict[str, int]]:
    """
    Returns counts per category, split by ground truth.
    Schema: {"bonafide": {cat: count, ...}, "spoof": {cat: count, ...}, "total": {...}}.
    """
    counts: dict[str, dict[str, int]] = {
        "bonafide": {c: 0 for c in CATEGORIES},
        "spoof":    {c: 0 for c in CATEGORIES},
        "total":    {c: 0 for c in CATEGORIES},
    }
    for cat in CATEGORIES:
        mask = categories == cat
        counts["total"][cat]    = int(mask.sum())
        counts["bonafide"][cat] = int((mask & (ground_truth == 0)).sum())
        counts["spoof"][cat]    = int((mask & (ground_truth == 1)).sum())
    return counts


def _axis_upper(d_b: np.ndarray, d_s: np.ndarray, thresh_b: float, thresh_s: float) -> float:
    """
    Robust upper axis bound for the (d_b, d_s) plots: the AXIS_PERCENTILE of all
    distances, but never below the thresholds (so the category lines stay in
    frame). Using a percentile instead of max() prevents a few extreme
    Mahalanobis outliers — common when the reference covariance is
    ill-conditioned (e.g. AASIST embeddings) — from collapsing the visible
    region into a sliver near the origin.
    """
    p = float(np.percentile(np.concatenate([d_b, d_s]), AXIS_PERCENTILE))
    return max(p, thresh_b, thresh_s) * 1.1


def _frac_beyond(d_b: np.ndarray, d_s: np.ndarray, upper: float) -> float:
    """Fraction of points outside the capped frame — shown as an honest note."""
    return float(((d_b > upper) | (d_s > upper)).mean())


def plot_scatter_density(
    d_b: np.ndarray, d_s: np.ndarray, labels: np.ndarray,
    thresh_b: float, thresh_s: float,
    dataset_label: str, output_path: str,
) -> None:
    """
    Two-panel hexbin density plot — bonafide on left, spoof on right.
    Handles 10^5+ samples without occlusion (the original scatter version
    hides dense regions).
    """
    fig, (ax_b, ax_s) = plt.subplots(1, 2, figsize=(14, 6), sharex=True, sharey=True)

    bonafide_mask = labels == 0
    spoof_mask    = labels == 1

    # Shared axis limits so both panels are directly comparable. Capped at a
    # percentile so outliers do not collapse the view (see _axis_upper).
    upper = _axis_upper(d_b, d_s, thresh_b, thresh_s)
    xlim = (0, upper)
    ylim = (0, upper)

    for ax, mask, cmap, name in [
        (ax_b, bonafide_mask, "Blues", "Bonafide"),
        (ax_s, spoof_mask,    "Reds",  "Spoof"),
    ]:
        n = int(mask.sum())
        if n == 0:
            ax.set_title(f"{name} (n=0)")
            continue

        hb = ax.hexbin(
            d_b[mask], d_s[mask],
            gridsize=50,
            cmap=cmap,
            mincnt=1,
            extent=(0, upper, 0, upper),
            bins="log",  # log scale handles density variation across 10^5 samples
        )
        cb = plt.colorbar(hb, ax=ax)
        cb.set_label("log10(count + 1)", fontsize=12)
        cb.ax.tick_params(labelsize=10)

        # Threshold lines
        ax.axvline(thresh_b, color="black", linestyle="--", linewidth=1.2, alpha=0.8)
        ax.axhline(thresh_s, color="black", linestyle="--", linewidth=1.2, alpha=0.8)

        # Diagonal that splits the novelty cell
        lo = max(thresh_b, thresh_s)
        ax.plot([lo, upper], [lo, upper], color="black", linestyle=":",
                linewidth=1, alpha=0.5)

        # Region labels
        ax.annotate("known_bonafide", xy=(thresh_b * 0.5, (thresh_s + upper) / 2),
                    fontsize=11, alpha=0.6, ha="center")
        ax.annotate("known_attack", xy=((thresh_b + upper) / 2, thresh_s * 0.5),
                    fontsize=11, alpha=0.6, ha="center")
        ax.annotate("borderline", xy=(thresh_b * 0.5, thresh_s * 0.5),
                    fontsize=11, alpha=0.6, ha="center")
        ax.annotate("novelty\nbonafide-like", xy=(lo * 1.15, upper * 0.92),
                    fontsize=10, alpha=0.6, ha="center")
        ax.annotate("novelty\nspoof-like", xy=(upper * 0.92, lo * 1.15),
                    fontsize=10, alpha=0.6, ha="center")

        ax.set_xlabel("$d_b$ (Mahalanobis from bonafide reference)", fontsize=14)
        ax.set_ylabel("$d_s$ (Mahalanobis from spoof reference)", fontsize=14)
        ax.set_title(f"{name}  (n={n:,})", fontsize=14)
        ax.tick_params(labelsize=12)
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.set_aspect("equal", adjustable="box")

    frac = _frac_beyond(d_b, d_s, upper)
    if frac > 0:
        fig.text(0.5, 0.005,
                 f"axes capped at {AXIS_PERCENTILE:.0f}th pct — {frac*100:.2f}% of points beyond frame",
                 ha="center", fontsize=9, alpha=0.6)

    fig.suptitle(f"Per-cluster classification space - {dataset_label}", fontsize=16)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close()


def _add_kde_contours(
    ax, x: np.ndarray, y: np.ndarray, color: str,
    grid_lim: tuple[float, float], max_points: int = 5000,
) -> None:
    """
    Overlay a KDE density contour for one class so its extent stays visible
    even where clusters overlap. Draws a single iso-density level enclosing
    roughly 95% of the class mass. Subsamples for speed (KDE shape is stable
    well below 10^5 points). Skips classes with too few points.
    """
    if len(x) < 20:
        return  # too few points for a meaningful density estimate

    # Subsample for speed — KDE shape barely changes below a few thousand points
    if len(x) > max_points:
        idx = np.random.default_rng(0).choice(len(x), max_points, replace=False)
        x, y = x[idx], y[idx]

    xy = np.vstack([x, y])
    try:
        kde = gaussian_kde(xy)
    except np.linalg.LinAlgError:
        return  # singular covariance (degenerate cluster) — skip contours

    # Evaluation grid over the shared axis range
    lo, hi = grid_lim
    gx, gy = np.mgrid[lo:hi:120j, lo:hi:120j]
    dens = kde(np.vstack([gx.ravel(), gy.ravel()])).reshape(gx.shape)

    # Single iso-density level enclosing ~95% of the mass (5th pct of sample density)
    sample_dens = kde(xy)
    level = float(np.percentile(sample_dens, 5))
    if not np.isfinite(level) or level <= 0:
        return  # degenerate density — nothing meaningful to draw

    ax.contour(gx, gy, dens, levels=[level], colors=color, linewidths=2.5, alpha=1.0)


def plot_scatter(
    d_b: np.ndarray, d_s: np.ndarray, labels: np.ndarray,
    thresh_b: float, thresh_s: float,
    dataset_label: str, output_path: str,
) -> None:
    """Scatter in (d_b, d_s) space, coloured by ground truth, with threshold lines."""
    fig, ax = plt.subplots(figsize=(10, 7))

    bonafide_mask = labels == 0
    spoof_mask    = labels == 1

    # Low alpha + small size — datasets have 10^4-10^5 samples. Points give
    # context; the KDE contours below carry the cluster extent.
    ax.scatter(d_b[spoof_mask],    d_s[spoof_mask],    s=4, alpha=0.08,
               color="#C44E52", label=f"Spoof (n={int(spoof_mask.sum())})")
    ax.scatter(d_b[bonafide_mask], d_s[bonafide_mask], s=4, alpha=0.12,
               color="#4C72B0", label=f"Bonafide (n={int(bonafide_mask.sum())})")

    # Density contours per class — make the cluster extent readable under overlap.
    # hi is capped at a percentile so outliers don't collapse the view (see _axis_upper).
    hi = _axis_upper(d_b, d_s, thresh_b, thresh_s)
    grid_lim = (0.0, hi)
    # Darker shade than the points so the contour reads along its whole length
    _add_kde_contours(ax, d_b[spoof_mask],    d_s[spoof_mask],    "#7A2E32", grid_lim)
    _add_kde_contours(ax, d_b[bonafide_mask], d_s[bonafide_mask], "#2C4A6E", grid_lim)
    # Legend proxies for the contours (contour() does not register handles)
    ax.plot([], [], color="#7A2E32", linewidth=2.5, label="Spoof density (95%)")
    ax.plot([], [], color="#2C4A6E", linewidth=2.5, label="Bonafide density (95%)")

    # Threshold lines
    ax.axvline(thresh_b, color="black", linestyle="--", linewidth=1, alpha=0.6,
               label=f"thresh_b = {thresh_b:.2f}")
    ax.axhline(thresh_s, color="gray",  linestyle="--", linewidth=1, alpha=0.6,
               label=f"thresh_s = {thresh_s:.2f}")

    # Diagonal — separates novelty sub-categories
    lo = max(thresh_b, thresh_s)
    ax.plot([lo, hi], [lo, hi], color="black", linestyle=":", linewidth=1, alpha=0.4,
            label="d_b = d_s (novelty split)")

    ax.set_xlabel("$d_b$ (Mahalanobis from bonafide reference)", fontsize=14)
    ax.set_ylabel("$d_s$ (Mahalanobis from spoof reference)", fontsize=14)
    ax.set_title(f"Per-cluster classification space - {dataset_label}", fontsize=16)
    ax.tick_params(labelsize=12)
    # Legend placed outside the axes (right) so it never covers the clusters
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0),
              fontsize=12, markerscale=2.5, framealpha=0.9)

    # Cap the axes at the percentile bound so outliers don't collapse the view
    ax.set_xlim(0, hi)
    ax.set_ylim(0, hi)

    # Annotate the 5 regions (positioned relative to the capped frame `hi`)
    ax.annotate("known_bonafide",  xy=(thresh_b * 0.5,  (thresh_s + hi) / 2),
                fontsize=11, alpha=0.7, ha="center")
    ax.annotate("known_attack",    xy=((thresh_b + hi) / 2,  thresh_s * 0.5),
                fontsize=11, alpha=0.7, ha="center")
    ax.annotate("borderline",      xy=(thresh_b * 0.5,  thresh_s * 0.5),
                fontsize=11, alpha=0.7, ha="center")
    ax.annotate("novelty\nbonafide-like", xy=(lo * 1.2, hi * 0.9),
                fontsize=11, alpha=0.7, ha="center")
    ax.annotate("novelty\nspoof-like",    xy=(hi * 0.9, lo * 1.2),
                fontsize=11, alpha=0.7, ha="center")

    frac = _frac_beyond(d_b, d_s, hi)
    if frac > 0:
        ax.text(0.5, -0.12,
                f"axes capped at {AXIS_PERCENTILE:.0f}th pct — {frac*100:.2f}% of points beyond frame",
                transform=ax.transAxes, ha="center", fontsize=9, alpha=0.6)

    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close()


def plot_category_counts(
    all_counts: dict[str, dict[str, dict[str, int]]],
    output_path: str,
) -> None:
    """Grouped bar chart: per dataset, per category, split by ground truth."""
    datasets = list(all_counts.keys())
    n_categories = len(CATEGORIES)
    x = np.arange(n_categories)
    width = 0.8 / len(datasets)

    fig, ax = plt.subplots(figsize=(12, 6))

    dataset_colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]

    for i, ds in enumerate(datasets):
        # Stacked: bonafide bottom, spoof top
        bona_counts  = [all_counts[ds]["bonafide"][c] for c in CATEGORIES]
        spoof_counts = [all_counts[ds]["spoof"][c]    for c in CATEGORIES]

        x_offset = x + i * width - 0.4 + width / 2

        ax.bar(x_offset, bona_counts, width, label=f"{ds} bonafide",
               color=dataset_colors[i % len(dataset_colors)], alpha=0.5,
               edgecolor=dataset_colors[i % len(dataset_colors)], linewidth=1)
        ax.bar(x_offset, spoof_counts, width, bottom=bona_counts,
               label=f"{ds} spoof",
               color=dataset_colors[i % len(dataset_colors)], alpha=0.9,
               edgecolor=dataset_colors[i % len(dataset_colors)], linewidth=1,
               hatch="///")

    ax.set_xticks(x)
    ax.set_xticklabels(CATEGORIES, rotation=20, ha="right", fontsize=12)
    ax.tick_params(axis="y", labelsize=12)
    ax.set_ylabel("Sample count", fontsize=14)
    ax.set_title("Per-cluster classification - sample counts per category and dataset",
                 fontsize=16)
    # Legend outside the axes (right) so it never covers the tallest bars
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=12, ncol=1)
    ax.set_yscale("log")  # very different scales across categories
    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close()


def plot_novelty_histogram(
    diff_per_dataset: dict[str, np.ndarray],
    output_path: str,
) -> None:
    """Histogram of d_b - d_s within the novelty cell, per dataset."""
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]
    for i, (ds, diff) in enumerate(diff_per_dataset.items()):
        if len(diff) == 0:
            continue
        ax.hist(diff, bins=60, alpha=0.5, label=f"{ds} (n={len(diff)})",
                color=colors[i % len(colors)], density=True)
    ax.axvline(0, color="black", linestyle="--", linewidth=1, alpha=0.7,
               label="d_b = d_s")
    ax.set_xlabel("$d_b - d_s$  (negative → bonafide-like, positive → spoof-like)")
    ax.set_ylabel("Density")
    ax.set_title("Novelty cell characterisation — distribution of $d_b - d_s$")
    ax.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def export_distances_csv(
    d_b: np.ndarray, d_s: np.ndarray, labels: np.ndarray,
    dataset_label: str, output_dir: str, max_per_class: int,
) -> None:
    """
    Dump per-sample (d_b, d_s, label) to dist_<label>.csv for offline plotting.

    Each class is subsampled to at most `max_per_class` points (fixed seed) so
    the file stays small enough to copy off the cluster; max_per_class=0 keeps
    every sample. label is 0=bonafide, 1=spoof (matches the loaded profile).
    """
    rng = np.random.default_rng(0)
    keep = np.arange(len(labels))
    if max_per_class and max_per_class > 0:
        parts = []
        for cls_val in (0, 1):
            idx = np.where(labels == cls_val)[0]
            if len(idx) > max_per_class:
                idx = rng.choice(idx, max_per_class, replace=False)
            parts.append(idx)
        keep = np.sort(np.concatenate(parts))

    out = np.column_stack([d_b[keep], d_s[keep], labels[keep].astype(int)])
    path = os.path.join(output_dir, f"dist_{dataset_label}.csv")
    np.savetxt(path, out, delimiter=",", header="d_b,d_s,label",
               comments="", fmt=["%.6f", "%.6f", "%d"])
    print(f"  Exported per-sample distances: {path} ({len(keep):,} rows)")


def main() -> None:
    args = parse_args()

    global AXIS_PERCENTILE
    AXIS_PERCENTILE = args.axis_percentile

    if len(args.profiles) != len(args.labels):
        print("ERROR: --profiles and --labels must have the same number of entries.")
        sys.exit(1)

    if args.output_dir is None:
        timestamp = datetime.now().strftime("%d-%m_%H-%M-%S")
        bona_tag = os.path.basename(os.path.dirname(args.bonafide_ref)) or "default"
        args.output_dir = os.path.join(DRIFT_ANALYSIS_DIR, f"per_cluster_{bona_tag}_{timestamp}")
    os.makedirs(args.output_dir, exist_ok=True)
    print(f"\nOutput directory: {args.output_dir}")
    print(f"Bonafide reference: {args.bonafide_ref}")
    print(f"Spoof reference:    {args.spoof_ref}")
    print(f"Percentile:         {args.percentile}\n")

    # Load both references
    for path in [args.bonafide_ref, args.spoof_ref]:
        if not os.path.exists(path):
            print(f"ERROR: reference not found: {path}")
            sys.exit(1)

    bona = np.load(args.bonafide_ref, allow_pickle=True)
    spoof = np.load(args.spoof_ref, allow_pickle=True)

    # Distance models (optional regularization / standardization). cov_reg=none
    # without standardization reproduces the baseline (saved LedoitWolf precision).
    print(f"\nDistance metric: cov_reg={args.cov_reg}, standardize={args.standardize}")
    mb = RefModel(bona, args.cov_reg, args.standardize)
    ms = RefModel(spoof, args.cov_reg, args.standardize)

    print(f"Bonafide ref: {bona['embs'].shape[0]:>8} samples, dim={bona['embs'].shape[1]}")
    print(f"Spoof    ref: {spoof['embs'].shape[0]:>8} samples, dim={spoof['embs'].shape[1]}")

    # Compute self-distance distributions and thresholds (per-cluster)
    print("\nComputing self-distance distributions...")
    self_dists_b = mb.self_distances()
    self_dists_s = ms.self_distances()

    print(f"Threshold method: {args.threshold_method} at {args.percentile:.0f}th-pct tail")
    thresh_b = fit_threshold(self_dists_b, args.threshold_method, args.percentile)
    thresh_s = fit_threshold(self_dists_s, args.threshold_method, args.percentile)

    print(f"  Bonafide self-dist (n={len(self_dists_b)}): mean={self_dists_b.mean():.3f}, "
          f"{args.percentile:.0f}th pct = {thresh_b:.3f}")
    print(f"  Spoof    self-dist (n={len(self_dists_s)}): mean={self_dists_s.mean():.3f}, "
          f"{args.percentile:.0f}th pct = {thresh_s:.3f}")

    # Write the two thresholds to a small sidecar so an offline plotter can draw
    # the region boundaries without re-deriving them (used by the overlay figure).
    if args.export_csv:
        with open(os.path.join(args.output_dir, "dist_thresholds.json"), "w") as f:
            json.dump({
                "thresh_bonafide": thresh_b,
                "thresh_spoof": thresh_s,
                "percentile": args.percentile,
                "threshold_method": args.threshold_method,
                "cov_reg": args.cov_reg,
                "standardize": args.standardize,
            }, f, indent=2)

    # Plot threshold distributions
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(self_dists_b, bins=80, alpha=0.6, color="#4C72B0",
            label=f"Bonafide ref (n={len(self_dists_b)})", density=True)
    ax.hist(self_dists_s, bins=80, alpha=0.6, color="#C44E52",
            label=f"Spoof ref (n={len(self_dists_s)})", density=True)
    ax.axvline(thresh_b, color="#4C72B0", linestyle="--",
               label=f"thresh_b = {thresh_b:.3f}")
    ax.axvline(thresh_s, color="#C44E52", linestyle="--",
               label=f"thresh_s = {thresh_s:.3f}")
    ax.set_xlabel("Mahalanobis self-distance")
    ax.set_ylabel("Density")
    ax.set_title(f"Per-cluster self-distance distributions ({args.percentile:.0f}th pct thresholds)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(args.output_dir, "self_distance_distributions.png"), dpi=200)
    plt.close()

    # Process each eval dataset
    all_counts: dict = {}
    all_diffs_in_novelty: dict[str, np.ndarray] = {}
    summary: dict = {
        "thresholds": {
            "percentile": args.percentile,
            "thresh_bonafide": thresh_b,
            "thresh_spoof":    thresh_s,
            "bonafide_self_dist_mean":   float(self_dists_b.mean()),
            "bonafide_self_dist_median": float(np.median(self_dists_b)),
            "spoof_self_dist_mean":      float(self_dists_s.mean()),
            "spoof_self_dist_median":    float(np.median(self_dists_s)),
        },
        "bonafide_ref": args.bonafide_ref,
        "spoof_ref":    args.spoof_ref,
        "datasets": {},
    }

    for profile_path, label in zip(args.profiles, args.labels):
        print(f"\n{'='*60}")
        print(f"Dataset: {label}")

        if not os.path.exists(profile_path):
            print(f"  [WARNING] profile not found, skipping: {profile_path}")
            continue

        data = np.load(profile_path, allow_pickle=True)
        embs: np.ndarray = data["embs"]
        if "labels" not in data:
            print("  [WARNING] no labels — skipping.")
            continue
        labels_arr: np.ndarray = data["labels"].astype(int)

        n = len(labels_arr)
        n_bona  = int((labels_arr == 0).sum())
        n_spoof = int((labels_arr == 1).sum())
        print(f"  Samples: {n:,} (bonafide: {n_bona:,}, spoof: {n_spoof:,})")

        print("  Computing d_b and d_s per sample...")
        d_b = mb.dist(embs)
        d_s = ms.dist(embs)

        categories = categorize(d_b, d_s, thresh_b, thresh_s)
        counts = category_counts(categories, labels_arr)

        # Optional: dump per-sample distances for the offline overlay figure
        if args.export_csv:
            export_distances_csv(d_b, d_s, labels_arr, label, args.output_dir, args.export_max)

        # Print per-category breakdown
        print(f"\n  {'Category':<24} {'bonafide':>10} {'spoof':>10} {'total':>10}")
        for cat in CATEGORIES:
            print(f"  {cat:<24} {counts['bonafide'][cat]:>10,} "
                  f"{counts['spoof'][cat]:>10,} {counts['total'][cat]:>10,}")

        # Novelty cell: collect (d_b - d_s) for the histogram
        novelty_mask = (d_b > thresh_b) & (d_s > thresh_s)
        diffs_novelty = (d_b - d_s)[novelty_mask]
        all_diffs_in_novelty[label] = diffs_novelty

        # Per-class distance stats
        dist_stats = {}
        for cls_name, cls_val in [("bonafide", 0), ("spoof", 1)]:
            mask = labels_arr == cls_val
            if mask.any():
                dist_stats[cls_name] = {
                    "d_b_mean":   float(d_b[mask].mean()),
                    "d_b_median": float(np.median(d_b[mask])),
                    "d_s_mean":   float(d_s[mask].mean()),
                    "d_s_median": float(np.median(d_s[mask])),
                    "d_b_minus_d_s_mean": float((d_b[mask] - d_s[mask]).mean()),
                }

        all_counts[label] = counts
        summary["datasets"][label] = {
            "n_samples":  n,
            "n_bonafide": n_bona,
            "n_spoof":    n_spoof,
            "category_counts": counts,
            "novelty_diff_stats": {
                "n_in_novelty_cell": int(novelty_mask.sum()),
                "d_b_minus_d_s_mean":   float(diffs_novelty.mean())   if len(diffs_novelty) > 0 else None,
                "d_b_minus_d_s_median": float(np.median(diffs_novelty)) if len(diffs_novelty) > 0 else None,
                "frac_bonafide_like_in_novelty": (
                    float((diffs_novelty < 0).sum() / len(diffs_novelty))
                    if len(diffs_novelty) > 0 else None
                ),
                "frac_spoof_like_in_novelty": (
                    float((diffs_novelty >= 0).sum() / len(diffs_novelty))
                    if len(diffs_novelty) > 0 else None
                ),
            },
            "distance_stats": dist_stats,
        }

        # Per-dataset scatter (original — useful when class counts are comparable)
        scatter_path = os.path.join(args.output_dir, f"scatter_{label}.png")
        plot_scatter(d_b, d_s, labels_arr, thresh_b, thresh_s, label, scatter_path)
        print(f"  Scatter saved: {scatter_path}")

        # Per-dataset density plot (preferred — no occlusion at 10^5+ samples)
        density_path = os.path.join(args.output_dir, f"density_{label}.png")
        plot_scatter_density(d_b, d_s, labels_arr, thresh_b, thresh_s, label, density_path)
        print(f"  Density plot saved: {density_path}")

    # Aggregate plots
    if all_counts:
        plot_category_counts(all_counts, os.path.join(args.output_dir, "category_counts.png"))
        plot_novelty_histogram(all_diffs_in_novelty, os.path.join(args.output_dir, "novelty_d_b_minus_d_s.png"))

    # Save JSON
    json_path = os.path.join(args.output_dir, "per_cluster_classification_results.json")
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nResults saved: {json_path}")

    # Print summary table
    print(f"\n{'='*100}")
    print("Summary — fraction of samples per category, by ground-truth label")
    print("="*100)
    for label, counts in all_counts.items():
        print(f"\n{label}:")
        for cls in ["bonafide", "spoof"]:
            total = sum(counts[cls].values())
            if total == 0:
                continue
            print(f"  {cls:<10}", end=" ")
            for cat in CATEGORIES:
                frac = counts[cls][cat] / total
                print(f"{cat[:18]}={frac*100:>5.1f}%", end="  ")
            print()

    print("\nDone.")


if __name__ == "__main__":
    main()
