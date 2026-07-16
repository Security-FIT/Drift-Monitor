"""
Per-attack EER computation and Wasserstein-vs-EER correlation analysis.

For each dataset with available metadata:
  - Loads the eval profile (embeddings, logits, labels, file_names)
  - Maps each sample to its attack ID via the protocol file
  - For each attack group: pools spoof samples from that attack + all bonafide
    samples and computes EER (same formula as the main eval pipeline)
  - Computes Wasserstein distance per attack group vs the bonafide reference
  - Outputs a scatter plot: Wasserstein vs EER per attack
  - Computes Spearman and Pearson correlations between Wasserstein and EER

Usage:
    python per_attack_eer_analysis.py \
        --profile_2019eval  path/to/eval_profile_2019eval.npz \
        --profile_2021DF    path/to/eval_profile_2021DF.npz \
        --profile_ASVspoof5 path/to/eval_profile_ASVspoof5.npz \
        --ref_dir           /path/to/drift_profiles/ \
        --output_dir        /path/to/output/
"""

import argparse
import json
import os
import sys
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance, spearmanr, pearsonr
from sklearn.metrics import det_curve

sys.path.insert(0, os.path.dirname(__file__))

# This script lives in analysis/; add the repo root to sys.path so root-level
# modules (cov_utils, drift_config, trainers) resolve regardless of CWD.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from drift_config import (
    METADATA_PATHS,
    METADATA_COLUMNS,
    ATTACK_TYPE_COLUMN,
    METADATA_SEP,
    KNOWN_ATTACK_IDS,
)


DRIFT_PROFILES_DIR = "/storage/brno2/home/xproke14/PP1/detectors/Drift_monitoring/drift_profiles/"
DRIFT_ANALYSIS_DIR = "/storage/brno2/home/xproke14/PP1/detectors/Drift_monitoring/drift_analysis/"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Per-attack EER computation and Wasserstein-vs-EER correlation."
    )
    parser.add_argument("--profile_2019eval",  type=str, default=None)
    parser.add_argument("--profile_2021DF",    type=str, default=None)
    parser.add_argument("--profile_ASVspoof5", type=str, default=None)
    parser.add_argument("--ref_dir",    type=str, default=DRIFT_PROFILES_DIR)
    parser.add_argument("--output_dir", type=str, default=None)
    return parser.parse_args()


def softmax(logits: np.ndarray) -> np.ndarray:
    """Numerically stable softmax over last axis."""
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp_x = np.exp(shifted)
    return exp_x / exp_x.sum(axis=1, keepdims=True)


def compute_eer(labels: np.ndarray, scores: np.ndarray) -> float:
    """
    Compute Equal Error Rate. labels: 0=bonafide, 1=spoof. scores: bonafide score
    (higher = more bonafide), matching the convention from FFTrainer.val_epoch
    where scores = probs[:, 0].

    Uses det_curve with pos_label=0 (same as trainers/utils.py).
    Returns EER as a fraction (not percent).
    """
    if len(set(labels.tolist())) < 2:
        return float("nan")
    try:
        fpr, fnr, _ = det_curve(labels, scores, pos_label=0)
        idx = np.nanargmin(np.abs(fnr - fpr))
        eer = (fpr[idx] + fnr[idx]) / 2.0
        return float(eer)
    except Exception as e:
        print(f"    [EER error: {e}]")
        return float("nan")


def compute_wasserstein(ref_embs: np.ndarray, eval_embs: np.ndarray) -> float:
    """Average per-dimension Wasserstein-1 distance (marginal approximation)."""
    n_dims = ref_embs.shape[1]
    return float(
        np.mean([wasserstein_distance(ref_embs[:, i], eval_embs[:, i]) for i in range(n_dims)])
    )


def load_attack_map(metadata_key: str) -> dict[str, str]:
    """Load protocol file and return {AUDIO_FILE_NAME: attack_id} mapping."""
    meta_path = METADATA_PATHS[metadata_key]
    columns = METADATA_COLUMNS[metadata_key]
    attack_col = ATTACK_TYPE_COLUMN[metadata_key]
    sep = METADATA_SEP.get(metadata_key, " ")

    meta_df = pd.read_csv(meta_path, sep=sep, header=None, names=columns, engine="python")
    return dict(zip(meta_df["AUDIO_FILE_NAME"], meta_df[attack_col]))


def analyze_dataset(
    profile_path: str,
    metadata_key: str,
    ref_embs: np.ndarray,
    output_dir: str,
) -> pd.DataFrame | None:
    """
    Run per-attack EER + Wasserstein analysis for one dataset.
    Returns a DataFrame with columns: attack_id, known, n_spoof, wasserstein, eer.
    """
    print(f"\n{'='*60}")
    print(f"Dataset: {metadata_key}")
    print(f"Profile: {profile_path}")

    if not os.path.exists(profile_path):
        print("  [WARNING] Profile not found — skipping.")
        return None

    data = np.load(profile_path, allow_pickle=True)
    embs: np.ndarray = data["embs"]
    file_names: np.ndarray = data["file_names"]

    if "labels" not in data:
        print("  [WARNING] No labels in profile — skipping.")
        return None
    if "logits" not in data:
        print("  [WARNING] No logits in profile — skipping (EER requires logits).")
        return None

    labels: np.ndarray = data["labels"].astype(int)
    logits: np.ndarray = data["logits"]

    print(f"  Samples: {len(labels):,}  (bonafide: {(labels==0).sum():,}, spoof: {(labels==1).sum():,})")

    # Bonafide scores (prob of class 0) — used for EER
    probs = softmax(logits)
    bona_scores_all: np.ndarray = probs[:, 0]

    # Attack IDs per sample
    id_to_attack = load_attack_map(metadata_key)
    attack_tags = np.array([
        id_to_attack.get(fn.split(".")[0], "unknown") for fn in file_names
    ])

    # Bonafide mask — shared across all per-attack EER computations
    bona_mask = labels == 0
    bona_embs = embs[bona_mask]
    bona_scores = bona_scores_all[bona_mask]
    bona_labels = labels[bona_mask]

    print(f"  Loading metadata from: {METADATA_PATHS[metadata_key]}")

    rows = []
    unique_attacks = sorted(set(attack_tags[labels == 1]))  # only spoof attacks
    print(f"  Computing per-attack EER + Wasserstein for {len(unique_attacks)} attacks...")

    for attack_id in unique_attacks:
        spoof_mask = (labels == 1) & (attack_tags == attack_id)
        spoof_embs = embs[spoof_mask]
        spoof_scores = bona_scores_all[spoof_mask]
        n_spoof = int(spoof_mask.sum())

        if n_spoof < 5:
            print(f"  [SKIP] {attack_id}: only {n_spoof} spoof samples — too few for EER.")
            continue

        # Pool: this attack's spoof + all bonafide
        pool_scores = np.concatenate([bona_scores, spoof_scores])
        pool_labels = np.concatenate([bona_labels, np.ones(n_spoof, dtype=int)])

        eer = compute_eer(pool_labels, pool_scores)
        wass = compute_wasserstein(ref_embs, spoof_embs)

        is_known = attack_id in KNOWN_ATTACK_IDS

        rows.append({
            "attack_id":   attack_id,
            "known":       is_known,
            "n_spoof":     n_spoof,
            "n_bonafide":  int(bona_mask.sum()),
            "wasserstein": wass,
            "eer":         eer,
            "eer_pct":     eer * 100 if not np.isnan(eer) else float("nan"),
        })

        print(f"    {attack_id:<20}  n_spoof={n_spoof:>6}  Wass={wass:>8.1f}  EER={eer*100:>6.2f}%")

    if not rows:
        print("  No valid attacks found.")
        return None

    df = pd.DataFrame(rows).sort_values("wasserstein", ascending=False)

    # Save CSV
    csv_path = os.path.join(output_dir, f"per_attack_eer_{metadata_key}.csv")
    df.to_csv(csv_path, index=False)
    print(f"  CSV saved: {csv_path}")

    # Spearman + Pearson correlation (drop NaN EER rows)
    valid = df.dropna(subset=["eer"])
    if len(valid) >= 3:
        rho, p_spearman = spearmanr(valid["wasserstein"], valid["eer"])
        r, p_pearson   = pearsonr(valid["wasserstein"], valid["eer"])
        print(f"\n  Spearman ρ = {rho:.4f}  (p={p_spearman:.4f})")
        print(f"  Pearson  r = {r:.4f}  (p={p_pearson:.4f})")
    else:
        rho, p_spearman, r, p_pearson = float("nan"), float("nan"), float("nan"), float("nan")
        print("  Not enough valid attacks for correlation.")

    # Scatter plot: Wasserstein vs EER
    valid_df = df.dropna(subset=["eer", "wasserstein"])
    fig, ax = plt.subplots(figsize=(9, 7))

    known_df = valid_df[valid_df["known"]]
    unknown_df = valid_df[~valid_df["known"]]

    ax.scatter(
        unknown_df["wasserstein"], unknown_df["eer_pct"],
        color="#DD8452", s=60, zorder=5, label="Unknown attack"
    )
    ax.scatter(
        known_df["wasserstein"], known_df["eer_pct"],
        color="#4C72B0", marker="D", s=70, zorder=6, label="Known attack (train)"
    )

    for _, row in valid_df.iterrows():
        ax.annotate(
            row["attack_id"],
            (row["wasserstein"], row["eer_pct"]),
            fontsize=7,
            xytext=(4, 4),
            textcoords="offset points",
        )

    # Trend line
    if len(valid_df) >= 3:
        m, b = np.polyfit(valid_df["wasserstein"], valid_df["eer_pct"], 1)
        x_range = np.linspace(valid_df["wasserstein"].min(), valid_df["wasserstein"].max(), 100)
        ax.plot(x_range, m * x_range + b, "k--", linewidth=1, alpha=0.5, label="Linear fit")

    ax.set_xlabel("Wasserstein distance (vs bonafide reference)", fontsize=12)
    ax.set_ylabel("EER (%)", fontsize=12)
    ax.set_title(
        f"Wasserstein vs Per-Attack EER — {metadata_key}\n"
        f"Spearman ρ = {rho:.3f} (p={p_spearman:.4f}), Pearson r = {r:.3f}",
        fontsize=11,
    )
    ax.legend()
    plt.tight_layout()
    scatter_path = os.path.join(output_dir, f"scatter_wasserstein_vs_eer_{metadata_key}.png")
    fig.savefig(scatter_path, dpi=200)
    plt.close(fig)
    print(f"  Scatter plot saved: {scatter_path}")

    # Return extended df with correlation info as attribute for JSON summary
    df._correlation = {
        "spearman_rho": rho,
        "spearman_p": p_spearman,
        "pearson_r": r,
        "pearson_p": p_pearson,
        "n_attacks": len(valid),
    }

    return df


def main() -> None:
    args = parse_args()

    if args.output_dir is None:
        timestamp = datetime.now().strftime("%d-%m_%H-%M-%S")
        args.output_dir = os.path.join(DRIFT_ANALYSIS_DIR, f"per_attack_eer_{timestamp}")
    os.makedirs(args.output_dir, exist_ok=True)
    print(f"\nOutput directory: {args.output_dir}")

    # Load bonafide reference embeddings (for Wasserstein)
    ref_path = os.path.join(args.ref_dir, "reference_bonafide.npz")
    if not os.path.exists(ref_path):
        print(f"ERROR: Bonafide reference not found at {ref_path}")
        sys.exit(1)
    ref_data = np.load(ref_path, allow_pickle=True)
    ref_embs: np.ndarray = ref_data["embs"]
    print(f"Loaded bonafide reference: {ref_embs.shape[0]} samples, dim={ref_embs.shape[1]}")

    # Dataset configs: (profile_path, metadata_key)
    datasets = []
    if args.profile_2019eval:
        datasets.append((args.profile_2019eval, "ASVspoof2019LA_eval"))
    if args.profile_2021DF:
        datasets.append((args.profile_2021DF, "ASVspoof2021DF"))
    if args.profile_ASVspoof5:
        datasets.append((args.profile_ASVspoof5, "ASVspoof5"))

    if not datasets:
        print("ERROR: No profiles provided. Use --profile_2019eval / --profile_2021DF / --profile_ASVspoof5.")
        sys.exit(1)

    summary: dict = {}

    for profile_path, metadata_key in datasets:
        df = analyze_dataset(profile_path, metadata_key, ref_embs, args.output_dir)
        if df is not None and hasattr(df, "_correlation"):
            summary[metadata_key] = {
                "correlation": df._correlation,
                "n_attacks_total": len(df),
                "eer_mean": float(df["eer"].mean()),
                "eer_min":  float(df["eer"].min()),
                "eer_max":  float(df["eer"].max()),
            }

    # Combined scatter: all datasets on one plot (colour per dataset)
    if len(datasets) > 1:
        fig_all, ax_all = plt.subplots(figsize=(11, 8))
        colors = ["#4C72B0", "#DD8452", "#55A868"]
        for (_, meta_key), color in zip(datasets, colors):
            csv_path = os.path.join(args.output_dir, f"per_attack_eer_{meta_key}.csv")
            if not os.path.exists(csv_path):
                continue
            df = pd.read_csv(csv_path).dropna(subset=["eer", "wasserstein"])
            ax_all.scatter(df["wasserstein"], df["eer_pct"], label=meta_key, color=color,
                           s=50, alpha=0.8, zorder=5)

        ax_all.set_xlabel("Wasserstein distance (vs bonafide reference)", fontsize=14)
        ax_all.set_ylabel("EER (%)", fontsize=14)
        ax_all.set_title("Wasserstein vs Per-Attack EER - All Datasets", fontsize=16)
        ax_all.tick_params(labelsize=12)
        ax_all.legend(fontsize=13, framealpha=0.9)
        plt.tight_layout()
        all_scatter_path = os.path.join(args.output_dir, "scatter_all_datasets.png")
        fig_all.savefig(all_scatter_path, dpi=200)
        plt.close(fig_all)
        print(f"\nCombined scatter plot saved: {all_scatter_path}")

    # Save summary JSON
    summary_path = os.path.join(args.output_dir, "per_attack_eer_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Summary saved: {summary_path}")

    print("\nDone.")


if __name__ == "__main__":
    main()
