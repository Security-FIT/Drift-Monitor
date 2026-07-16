"""
Offline drift analysis script.

Loads saved evaluation profiles (.npz) and runs drift analysis against
all available reference profiles (bonafide / spoof / all).

Usage:
    python analyze_drift.py <eval_profile.npz> [options]

Examples:
    # Basic analysis (aggregate metrics + visualisations)
    python analyze_drift.py drift_analysis/12-05_10-30-00/eval_profile_ASVspoof5.npz

    # With per-attack AUROC (requires drift_config paths and KNOWN_ATTACK_IDS to be set)
    python analyze_drift.py eval_profile.npz --metadata_key ASVspoof5
"""

import argparse
import os
import sys

import numpy as np

# This script lives in analysis/; add the repo root to sys.path so root-level
# modules (cov_utils, drift_config, trainers) resolve regardless of CWD.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from trainers.DriftMonitor import DriftMonitor


PROFILES_DIR = "/storage/brno2/home/xproke14/PP1/detectors/Drift_monitoring/drift_profiles/"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Offline drift analysis on saved evaluation profiles.")
    parser.add_argument(
        "eval_path", type=str,
        help="Path to the evaluation .npz profile (saved by DriftMonitor.save_eval_profile).",
    )
    parser.add_argument(
        "--ref_dir", type=str, default=PROFILES_DIR,
        help="Directory containing reference_bonafide.npz, reference_spoof.npz, reference_all.npz.",
    )
    parser.add_argument(
        "--ref_mode", type=str, default=None,
        choices=["bonafide", "spoof", "all"],
        help="Run analysis against a single reference mode only. Default: run all available modes.",
    )
    parser.add_argument(
        "--metadata_key", type=str, default="",
        help="Dataset key for per-attack analysis (e.g. 'ASVspoof2021LA', 'ASVspoof5'). "
             "Must match a key in drift_config.METADATA_PATHS. Leave empty to skip.",
    )
    parser.add_argument(
        "--subtitle", type=str, default=None,
        help="Label for plot titles/file names. Defaults to the eval file basename.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if not os.path.exists(args.eval_path):
        print(f"Error: evaluation profile not found at {args.eval_path}")
        sys.exit(1)

    # Load evaluation profile
    data = np.load(args.eval_path, allow_pickle=True)
    eval_embs: np.ndarray = data["embs"]
    eval_file_names: np.ndarray = data["file_names"]

    # Logits and labels are optional — present in profiles saved after the relevant fixes
    eval_logits: np.ndarray | None = data["logits"] if "logits" in data else None
    eval_labels: np.ndarray | None = data["labels"] if "labels" in data else None

    subtitle = args.subtitle or os.path.basename(args.eval_path).replace(".npz", "")

    # Determine which reference modes to run
    modes = ["bonafide", "spoof", "all"] if args.ref_mode is None else [args.ref_mode]

    for mode in modes:
        ref_path = os.path.join(args.ref_dir, f"reference_{mode}.npz")
        if not os.path.exists(ref_path):
            print(f"[WARNING] Reference profile '{mode}' not found at {ref_path} — skipping.")
            continue

        print(f"\n{'='*60}")
        print(f"Reference mode: {mode}")
        print(f"{'='*60}")
        monitor = DriftMonitor(ref_path)

        # Aggregate metrics
        w_drift = monitor.get_wasserstein_drift(eval_embs)
        m_drift = monitor.get_mahalanobis_drift(eval_embs)
        print(f"Wasserstein Distance:  {w_drift:.6f}")
        print(f"Mahalanobis Distance:  {m_drift:.4f}")

        if eval_logits is not None:
            energy_val = monitor.get_energy_score(eval_logits)
            print(f"Negative Energy Score: {energy_val:.4f}")
        else:
            print("[INFO] No logits in eval profile — energy score skipped.")

        # Save text report
        report_path = os.path.join(monitor.session_dir, f"metrics_{mode}.txt")
        with open(report_path, "w") as f:
            f.write(f"Drift Analysis Report\n{'='*40}\n")
            f.write(f"Eval profile:  {args.eval_path}\n")
            f.write(f"Reference:     {ref_path}\n")
            f.write(f"Subtitle:      {subtitle}\n\n")
            f.write(f"Wasserstein Distance:  {w_drift:.8f}\n")
            f.write(f"Mahalanobis Distance:  {m_drift:.8f}\n")
            if eval_logits is not None:
                f.write(f"Energy Score:          {energy_val:.8f}\n")
        print(f"Metrics saved: {report_path}")

        # Bonafide-vs-spoof AUROC (requires labels saved in eval profile)
        if eval_labels is not None and len(set(eval_labels.tolist())) == 2:
            from sklearn.metrics import roc_auc_score
            all_mahal  = monitor.get_mahalanobis_per_sample(eval_embs)
            auroc_mahal = float(roc_auc_score(eval_labels, all_mahal))
            print(f"AUROC bonafide vs spoof (Mahalanobis): {auroc_mahal:.4f}")
            if eval_logits is not None:
                all_energy = monitor.get_energy_per_sample(eval_logits)
                auroc_energy = float(roc_auc_score(eval_labels, all_energy))
                print(f"AUROC bonafide vs spoof (Energy):      {auroc_energy:.4f}")
        elif eval_labels is None:
            print("[INFO] No labels in eval profile — bonafide-vs-spoof AUROC skipped.")

        # Visualisations
        print("Generating visualisations...")
        monitor.visualize_drift_tsne(eval_embs, subtitle=f"{subtitle}_{mode}")
        monitor.visualize_drift_umap(eval_embs, subtitle=f"{subtitle}_{mode}")
        monitor.visualize_drift_contours(eval_embs, subtitle=f"{subtitle}_{mode}", method="umap")

        # Per-attack analysis
        if args.metadata_key and eval_logits is not None:
            from drift_config import KNOWN_ATTACK_IDS
            monitor.analyze_per_attack(
                eval_embs=eval_embs,
                eval_logits=eval_logits,
                file_names=eval_file_names,
                metadata_key=args.metadata_key,
                known_attack_ids=KNOWN_ATTACK_IDS,
            )
        elif args.metadata_key and eval_logits is None:
            print("[WARNING] --metadata_key provided but eval profile has no logits — energy AUROC will be skipped.")
            from drift_config import KNOWN_ATTACK_IDS
            dummy_logits = np.zeros((len(eval_embs), 2))
            monitor.analyze_per_attack(
                eval_embs=eval_embs,
                eval_logits=dummy_logits,
                file_names=eval_file_names,
                metadata_key=args.metadata_key,
                known_attack_ids=KNOWN_ATTACK_IDS,
            )

        print(f"Results saved to: {monitor.session_dir}")

    print("\nAnalysis complete.")


if __name__ == "__main__":
    main()
