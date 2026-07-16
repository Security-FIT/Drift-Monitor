"""
Combine bonafide embeddings from multiple source datasets into a single
domain-robust bonafide reference profile.

Input:
  - drift_profiles/reference_bonafide.npz          (ASVspoof2019 LA train bonafide)
  - drift_profiles/bonafide_embs_asvspoof5_train.npz  (ASVspoof5 train bonafide)

Output:
  - drift_profiles_robust/reference_bonafide.npz   (combined, with LedoitWolf precision)

The output has the same schema as the original reference profile so that all
existing analysis scripts (threshold_analysis.py, per_attack_eer_analysis.py,
analyze_bonafide_drift.py) work unchanged when pointed at the new directory
via --ref_dir.

Usage:
    python combine_references.py \
        --ref_2019  /path/to/drift_profiles/reference_bonafide.npz \
        --ref_asvspoof5  /path/to/drift_profiles/bonafide_embs_asvspoof5_train.npz \
        --output_dir /path/to/drift_profiles_robust/
"""

import argparse
import os
import sys

import numpy as np
from sklearn.covariance import LedoitWolf


DRIFT_PROFILES_DIR = "/storage/brno2/home/xproke14/PP1/detectors/Drift_monitoring/drift_profiles"
DRIFT_PROFILES_ROBUST_DIR = "/storage/brno2/home/xproke14/PP1/detectors/Drift_monitoring/drift_profiles_robust"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Combine bonafide embeddings into a domain-robust reference."
    )
    p.add_argument(
        "--ref_2019",
        type=str,
        default=os.path.join(DRIFT_PROFILES_DIR, "reference_bonafide.npz"),
        help="Path to the existing ASVspoof2019 LA train bonafide reference.",
    )
    p.add_argument(
        "--ref_asvspoof5",
        type=str,
        default=os.path.join(DRIFT_PROFILES_DIR, "bonafide_embs_asvspoof5_train.npz"),
        help="Path to the ASVspoof5 train bonafide embeddings.",
    )
    p.add_argument(
        "--output_dir",
        type=str,
        default=DRIFT_PROFILES_ROBUST_DIR,
        help="Output directory. The combined reference will be saved as reference_bonafide.npz inside.",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()

    for path, name in [(args.ref_2019, "2019"), (args.ref_asvspoof5, "ASVspoof5")]:
        if not os.path.exists(path):
            print(f"ERROR: {name} bonafide source not found: {path}")
            sys.exit(1)

    # Load 2019 LA train bonafide
    data_2019 = np.load(args.ref_2019, allow_pickle=True)
    embs_2019: np.ndarray = data_2019["embs"]
    files_2019: np.ndarray = data_2019["file_names"]
    n_2019 = len(embs_2019)
    print(f"Loaded 2019 LA train bonafide:    {n_2019:>8} samples, dim={embs_2019.shape[1]}")

    # Load ASVspoof5 train bonafide
    data_5 = np.load(args.ref_asvspoof5, allow_pickle=True)
    embs_5: np.ndarray = data_5["embs"]
    files_5: np.ndarray = data_5["file_names"]
    n_5 = len(embs_5)
    print(f"Loaded ASVspoof5 train bonafide:  {n_5:>8} samples, dim={embs_5.shape[1]}")

    # Sanity checks
    if embs_2019.shape[1] != embs_5.shape[1]:
        print(f"ERROR: embedding dimensions differ: {embs_2019.shape[1]} vs {embs_5.shape[1]}")
        sys.exit(1)

    # Combine — file names are tagged with source prefix to keep them unique and traceable
    files_2019_tagged = np.array([f"2019LA_train/{f}" for f in files_2019])
    files_5_tagged    = np.array([f"ASVspoof5_train/{f}" for f in files_5])

    combined_embs  = np.vstack([embs_2019, embs_5])
    combined_files = np.concatenate([files_2019_tagged, files_5_tagged])
    n_total = len(combined_embs)
    print(f"\nCombined:                        {n_total:>8} samples")
    print(f"  Source mix: {n_2019/n_total*100:.1f}% 2019, {n_5/n_total*100:.1f}% ASVspoof5")

    # Recompute statistics on the combined set
    print("\nComputing combined mean + LedoitWolf precision...")
    mean = np.mean(combined_embs, axis=0)
    precision = LedoitWolf().fit(combined_embs).precision_
    print(f"  Mean shape:      {mean.shape}")
    print(f"  Precision shape: {precision.shape}")

    # Save with the same schema as the original reference_bonafide.npz
    os.makedirs(args.output_dir, exist_ok=True)
    output_path = os.path.join(args.output_dir, "reference_bonafide.npz")
    np.savez(
        output_path,
        embs=combined_embs,
        file_names=combined_files,
        mean=mean,
        precision=precision,
        mode="bonafide_robust",
    )
    print(f"\nSaved domain-robust bonafide reference: {output_path}")
    print(f"  Total samples: {n_total}")
    print(f"  Sources:       2019 LA train + ASVspoof5 train")

    print("\nDone. To use, point analysis scripts at:")
    print(f"  --ref_dir {args.output_dir}")


if __name__ == "__main__":
    main()
