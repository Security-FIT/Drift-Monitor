"""
Multivariate Wasserstein comparison: marginal approximation vs Sliced Wasserstein Distance.

The current pipeline uses the marginal (per-dimension) approximation:
    W_marginal = mean over d of W_1(ref[:, i], eval[:, i])
This ignores correlations between embedding dimensions.

Sliced Wasserstein Distance (SWD) projects both distributions onto random unit
vectors and averages the resulting 1D Wasserstein distances:
    SWD = E_u[ W_1(proj(ref, u), proj(eval, u)) ]
It captures cross-dimension correlations and converges to the true Wasserstein
distance as the number of projections grows.

This script computes both metrics for all three datasets and answers:
  1. Do they produce the same dataset ranking (2019 < 2021DF < ASVspoof5)?
  2. Does SWD change the per-attack ranking within a dataset?
  3. Which metric correlates more strongly with EER?

Usage:
    python multivariate_wasserstein.py \
        --profiles  path/2019eval.npz path/2021DF.npz path/ASVspoof5.npz \
        --labels    2019eval 2021DF ASVspoof5 \
        --metadata_keys  ASVspoof2019LA_eval ASVspoof2021DF ASVspoof5 \
        --ref_dir   /path/to/drift_profiles/ \
        --output_dir /path/to/output/ \
        --n_projections 1000 \
        --seed 42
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

sys.path.insert(0, os.path.dirname(__file__))

# This script lives in analysis/; add the repo root to sys.path so root-level
# modules (cov_utils, drift_config, trainers) resolve regardless of CWD.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from drift_config import METADATA_PATHS, METADATA_COLUMNS, ATTACK_TYPE_COLUMN, METADATA_SEP


DRIFT_PROFILES_DIR = "/storage/brno2/home/xproke14/PP1/detectors/Drift_monitoring/drift_profiles/"
DRIFT_ANALYSIS_DIR = "/storage/brno2/home/xproke14/PP1/detectors/Drift_monitoring/drift_analysis/"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare marginal vs Sliced Wasserstein Distance across datasets."
    )
    parser.add_argument("--profiles",      nargs="+", required=True)
    parser.add_argument("--labels",        nargs="+", required=True)
    parser.add_argument(
        "--metadata_keys", nargs="+", default=[],
        help="Optional: drift_config keys for per-attack SWD analysis. "
             "One per profile. Omit or use empty string '' to skip per-attack for that dataset.",
    )
    parser.add_argument("--ref_dir",     type=str, default=DRIFT_PROFILES_DIR)
    parser.add_argument("--output_dir",  type=str, default=None)
    parser.add_argument(
        "--n_projections", type=int, default=1000,
        help="Number of random projection directions for SWD (default: 1000).",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def marginal_wasserstein(ref_embs: np.ndarray, eval_embs: np.ndarray) -> float:
    """
    Average per-dimension Wasserstein-1 distance (current pipeline approach).
    Treats each embedding dimension as independent — ignores correlations.
    """
    n_dims = ref_embs.shape[1]
    return float(
        np.mean([wasserstein_distance(ref_embs[:, i], eval_embs[:, i]) for i in range(n_dims)])
    )


def sliced_wasserstein(
    ref_embs: np.ndarray,
    eval_embs: np.ndarray,
    n_projections: int,
    rng: np.random.Generator,
) -> float:
    """
    Sliced Wasserstein Distance (SWD).

    Projects both distributions onto n_projections random unit vectors in R^d
    and returns the average 1D Wasserstein-1 distance.

    Properties:
    - Metrically equivalent to the true Wasserstein distance (same topology)
    - Captures cross-dimension correlations missed by marginal approximation
    - Computationally feasible for large high-dimensional datasets
    - Converges in distribution to W_2 as n_projections → ∞

    Complexity: O(n_proj × n × log n) where n = max(|ref|, |eval|)
    """
    d = ref_embs.shape[1]

    # Sample unit vectors uniformly from the d-sphere (Gaussian normalisation)
    raw = rng.standard_normal((n_projections, d))
    directions = raw / np.linalg.norm(raw, axis=1, keepdims=True)  # (n_proj, d)

    # Compute SWD one projection at a time to keep memory bounded
    # (full matrix multiply would need ~4 GB for 500k samples × 1000 projections)
    distances = np.empty(n_projections)
    for i, direction in enumerate(directions):
        ref_1d  = ref_embs  @ direction   # (n_ref,)
        eval_1d = eval_embs @ direction   # (n_eval,)
        distances[i] = wasserstein_distance(ref_1d, eval_1d)
        if (i + 1) % 100 == 0:
            print(f"    Projection {i + 1}/{n_projections} done ...", flush=True)

    return float(np.mean(distances))


def load_attack_map(metadata_key: str) -> dict[str, str]:
    """Return {AUDIO_FILE_NAME: attack_id} from protocol file."""
    meta_path = METADATA_PATHS[metadata_key]
    columns   = METADATA_COLUMNS[metadata_key]
    attack_col = ATTACK_TYPE_COLUMN[metadata_key]
    sep = METADATA_SEP.get(metadata_key, " ")
    meta_df = pd.read_csv(meta_path, sep=sep, header=None, names=columns, engine="python")
    return dict(zip(meta_df["AUDIO_FILE_NAME"], meta_df[attack_col]))


def per_attack_swd(
    ref_embs: np.ndarray,
    eval_embs: np.ndarray,
    eval_labels: np.ndarray,
    file_names: np.ndarray,
    metadata_key: str,
    n_projections: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """
    Compute marginal Wasserstein and SWD per attack group.
    Returns DataFrame with columns: attack_id, n_spoof, marginal, swd.
    """
    id_to_attack = load_attack_map(metadata_key)
    attack_tags = np.array([
        id_to_attack.get(fn.split(".")[0], "unknown") for fn in file_names
    ])

    spoof_mask = eval_labels == 1
    unique_attacks = sorted(set(attack_tags[spoof_mask]))
    rows = []

    print(f"  Per-attack SWD for {len(unique_attacks)} attacks...")
    for attack_id in unique_attacks:
        mask = spoof_mask & (attack_tags == attack_id)
        group_embs = eval_embs[mask]
        n = int(mask.sum())
        if n < 5:
            continue

        # Use a fixed child RNG per attack for reproducibility
        child_rng = np.random.default_rng(rng.integers(0, 2**32))

        w_marginal = marginal_wasserstein(ref_embs, group_embs)
        w_swd      = sliced_wasserstein(ref_embs, group_embs, n_projections, child_rng)
        rows.append({
            "attack_id": attack_id,
            "n_spoof":   n,
            "marginal":  w_marginal,
            "swd":       w_swd,
        })
        print(f"    {attack_id:<20} n={n:>6}  marginal={w_marginal:>8.1f}  swd={w_swd:>8.4f}")

    return pd.DataFrame(rows).sort_values("marginal", ascending=False)


def plot_comparison_bars(
    labels: list[str],
    marginal_vals: list[float],
    swd_vals: list[float],
    output_path: str,
) -> None:
    """Side-by-side bar chart: marginal vs SWD per dataset."""
    x = np.arange(len(labels))
    width = 0.35
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.bar(x - width / 2, marginal_vals, width, label="Marginal (per-dim avg)", color="#4C72B0", alpha=0.85)
    ax.bar(x + width / 2, swd_vals,      width, label="Sliced Wasserstein",     color="#DD8452", alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_ylabel("Wasserstein distance")
    ax.set_title("Marginal vs Sliced Wasserstein Distance per Dataset\n(vs bonafide reference)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()
    print(f"  Comparison bar chart saved: {output_path}")


def plot_scatter_marginal_vs_swd(
    df: pd.DataFrame,
    dataset_label: str,
    output_path: str,
) -> None:
    """Scatter plot: marginal Wasserstein vs SWD per attack — shows ranking agreement."""
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.scatter(df["marginal"], df["swd"], s=55, color="#4C72B0", zorder=5, alpha=0.8)
    for _, row in df.iterrows():
        ax.annotate(
            row["attack_id"],
            (row["marginal"], row["swd"]),
            fontsize=7,
            xytext=(4, 4),
            textcoords="offset points",
        )

    # Diagonal reference line (perfect rank agreement would be linear)
    if len(df) >= 2:
        m, b = np.polyfit(df["marginal"], df["swd"], 1)
        x_range = np.linspace(df["marginal"].min(), df["marginal"].max(), 100)
        ax.plot(x_range, m * x_range + b, "k--", linewidth=1, alpha=0.5, label="Linear fit")

    rho, _ = spearmanr(df["marginal"], df["swd"])
    ax.set_xlabel("Marginal Wasserstein (per-dim average)")
    ax.set_ylabel("Sliced Wasserstein Distance")
    ax.set_title(
        f"Marginal vs Sliced Wasserstein per Attack — {dataset_label}\n"
        f"Spearman ρ = {rho:.4f}  (ranking agreement)"
    )
    ax.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()
    print(f"  Scatter saved: {output_path}")


def main() -> None:
    args = parse_args()

    if len(args.profiles) != len(args.labels):
        print("ERROR: --profiles and --labels must have the same number of entries.")
        sys.exit(1)

    # Pad metadata_keys with empty strings if not provided for all profiles
    meta_keys = list(args.metadata_keys) + [""] * len(args.profiles)
    meta_keys = meta_keys[: len(args.profiles)]

    if args.output_dir is None:
        timestamp = datetime.now().strftime("%d-%m_%H-%M-%S")
        args.output_dir = os.path.join(DRIFT_ANALYSIS_DIR, f"multivariate_wasserstein_{timestamp}")
    os.makedirs(args.output_dir, exist_ok=True)
    print(f"\nOutput directory: {args.output_dir}")
    print(f"Projections: {args.n_projections}  |  Seed: {args.seed}")

    rng = np.random.default_rng(seed=args.seed)

    # Load bonafide reference
    ref_path = os.path.join(args.ref_dir, "reference_bonafide.npz")
    if not os.path.exists(ref_path):
        print(f"ERROR: Bonafide reference not found at {ref_path}")
        sys.exit(1)
    ref_data = np.load(ref_path, allow_pickle=True)
    ref_embs: np.ndarray = ref_data["embs"]
    print(f"Loaded bonafide reference: {ref_embs.shape[0]} samples, dim={ref_embs.shape[1]}\n")

    dataset_results: dict = {}
    marginal_vals: list[float] = []
    swd_vals: list[float] = []
    valid_labels: list[str] = []

    for profile_path, label, meta_key in zip(args.profiles, args.labels, meta_keys):
        print(f"\n{'='*60}")
        print(f"Dataset: {label}")

        if not os.path.exists(profile_path):
            print("  [WARNING] Profile not found — skipping.")
            continue

        data = np.load(profile_path, allow_pickle=True)
        embs: np.ndarray = data["embs"]
        labels_arr: np.ndarray = data["labels"].astype(int) if "labels" in data else None

        # Use spoof embeddings only (same as the main pipeline)
        if labels_arr is not None:
            spoof_embs = embs[labels_arr == 1]
            n_spoof = int((labels_arr == 1).sum())
        else:
            print("  [WARNING] No labels — treating all embeddings as spoof.")
            spoof_embs = embs
            n_spoof = len(embs)

        print(f"  Spoof samples: {n_spoof:,}  |  Embedding dim: {spoof_embs.shape[1]}")

        # Dataset-level metrics
        print("  Computing marginal Wasserstein...")
        w_marginal = marginal_wasserstein(ref_embs, spoof_embs)
        print(f"  Marginal Wasserstein: {w_marginal:.4f}")

        print(f"  Computing Sliced Wasserstein ({args.n_projections} projections)...")
        child_rng = np.random.default_rng(rng.integers(0, 2**32))
        w_swd = sliced_wasserstein(ref_embs, spoof_embs, args.n_projections, child_rng)
        print(f"  Sliced Wasserstein:   {w_swd:.4f}")

        ratio = w_swd / w_marginal if w_marginal > 0 else float("nan")
        print(f"  SWD / Marginal ratio: {ratio:.4f}")

        dataset_results[label] = {
            "n_spoof":    n_spoof,
            "marginal":   w_marginal,
            "swd":        w_swd,
            "ratio_swd_to_marginal": ratio,
        }
        marginal_vals.append(w_marginal)
        swd_vals.append(w_swd)
        valid_labels.append(label)

        # Per-attack SWD (optional, requires metadata_key and labels)
        if meta_key and labels_arr is not None and "file_names" in data:
            print(f"\n  Per-attack SWD (metadata_key={meta_key})...")
            file_names: np.ndarray = data["file_names"]
            child_rng2 = np.random.default_rng(rng.integers(0, 2**32))
            try:
                attack_df = per_attack_swd(
                    ref_embs, embs, labels_arr, file_names, meta_key,
                    args.n_projections, child_rng2,
                )
                csv_path = os.path.join(args.output_dir, f"per_attack_swd_{label}.csv")
                attack_df.to_csv(csv_path, index=False)
                print(f"  Per-attack CSV saved: {csv_path}")

                # Ranking agreement: Spearman between marginal and SWD rankings
                if len(attack_df) >= 3:
                    rho_rank, p_rank = spearmanr(attack_df["marginal"], attack_df["swd"])
                    print(f"  Marginal vs SWD rank agreement (Spearman ρ): {rho_rank:.4f}  p={p_rank:.4f}")
                    dataset_results[label]["per_attack_spearman_marginal_vs_swd"] = rho_rank
                    dataset_results[label]["per_attack_spearman_p"] = p_rank

                    plot_scatter_marginal_vs_swd(
                        attack_df, label,
                        os.path.join(args.output_dir, f"scatter_marginal_vs_swd_{label}.png"),
                    )
            except Exception as e:
                print(f"  [WARNING] Per-attack SWD failed: {e}")

    # Dataset-level comparison plot
    if len(valid_labels) > 0:
        plot_comparison_bars(
            valid_labels, marginal_vals, swd_vals,
            os.path.join(args.output_dir, "comparison_marginal_vs_swd.png"),
        )

    # Check ranking consistency across datasets
    if len(valid_labels) >= 2:
        rho_datasets, p_datasets = spearmanr(marginal_vals, swd_vals)
        print(f"\nDataset-level ranking agreement (Spearman ρ): {rho_datasets:.4f}  p={p_datasets:.4f}")
    else:
        rho_datasets, p_datasets = float("nan"), float("nan")

    # Save results JSON
    output: dict = {
        "n_projections": args.n_projections,
        "seed": args.seed,
        "dataset_ranking_spearman_rho": rho_datasets,
        "dataset_ranking_spearman_p": p_datasets,
        "datasets": dataset_results,
    }
    results_path = os.path.join(args.output_dir, "multivariate_wasserstein_results.json")
    with open(results_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nResults saved: {results_path}")

    # Summary table
    print(f"\n{'='*65}")
    print(f"{'Dataset':<15} {'Marginal':>12} {'SWD':>12} {'SWD/Marginal':>14}")
    print("-" * 55)
    for lbl in valid_labels:
        d = dataset_results[lbl]
        print(
            f"{lbl:<15} {d['marginal']:>12.2f} {d['swd']:>12.4f} {d['ratio_swd_to_marginal']:>14.4f}"
        )

    print("\nDone.")


if __name__ == "__main__":
    main()
