"""
Detector baseline error rates — WITHOUT the drift monitor.

Answers the question: how many deepfakes does the detector itself let through
as genuine speech, using only its own decision threshold (no monitor)? This is
the baseline the paper compares against: "without the monitor, X% of spoof
samples pass silently as bonafide; with the monitor, those samples instead
raise an alert."

For each eval profile (saved logits + ground-truth labels) we apply the
detector's own decision rule and report, per dataset:

  spoof_as_bonafide   : spoof samples (label==1) the detector calls bonafide
                        -> deepfakes passing as real (false negatives)
  bonafide_as_spoof   : bonafide samples (label==0) the detector calls spoof
                        -> genuine speech rejected (false positives)
  accuracy            : overall detector accuracy at this threshold

Decision rule (2-class softmax over logits, column 0 = bonafide, 1 = spoof):
a sample is called BONAFIDE iff softmax(logits)[bonafide] >= threshold. At the
default threshold 0.5 this is exactly the detector's argmax decision.

Usage:
    python detector_baseline_fnr.py \
        --profiles  path/2019.npz path/5.npz path/itw.npz \
        --labels    2019eval ASVspoof5 InTheWild \
        --output_dir /path/to/output/ \
        --bonafide_threshold 0.5
"""

import argparse
import csv
import json
import os
from datetime import datetime

import numpy as np


# Column convention in the saved logits/probabilities: 0 = bonafide, 1 = spoof.
BONAFIDE_COL = 0
SPOOF_COL = 1


def softmax_2col(logits: np.ndarray) -> np.ndarray:
    # Numerically stable row-wise softmax for a (N, 2) logit array.
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def detector_decision(logits: np.ndarray, bonafide_threshold: float) -> np.ndarray:
    """
    Apply the detector's own decision rule and return predicted labels
    (0 = bonafide, 1 = spoof). A sample is bonafide iff its bonafide
    probability reaches the threshold; at 0.5 this equals argmax.
    """
    if logits.ndim != 2 or logits.shape[1] != 2:
        raise ValueError(
            f"expected (N, 2) logits, got shape {logits.shape}; cannot apply 0.5 decision"
        )
    probs = softmax_2col(logits)
    pred_bonafide = probs[:, BONAFIDE_COL] >= bonafide_threshold
    return np.where(pred_bonafide, BONAFIDE_COL, SPOOF_COL).astype(int)


def baseline_stats(labels: np.ndarray, preds: np.ndarray) -> dict:
    """Per-dataset baseline error rates for the detector alone (no monitor)."""
    n = int(len(labels))
    bonafide_mask = labels == BONAFIDE_COL
    spoof_mask = labels == SPOOF_COL
    n_bonafide = int(bonafide_mask.sum())
    n_spoof = int(spoof_mask.sum())

    # Deepfakes that pass as real: spoof predicted bonafide (false negatives).
    spoof_as_bonafide = int((spoof_mask & (preds == BONAFIDE_COL)).sum())
    # Genuine speech rejected: bonafide predicted spoof (false positives).
    bonafide_as_spoof = int((bonafide_mask & (preds == SPOOF_COL)).sum())

    correct = int((labels == preds).sum())

    return {
        "n_samples": n,
        "n_bonafide": n_bonafide,
        "n_spoof": n_spoof,
        "spoof_as_bonafide_count": spoof_as_bonafide,
        "spoof_as_bonafide_rate": (spoof_as_bonafide / n_spoof) if n_spoof else 0.0,
        "bonafide_as_spoof_count": bonafide_as_spoof,
        "bonafide_as_spoof_rate": (bonafide_as_spoof / n_bonafide) if n_bonafide else 0.0,
        "accuracy": (correct / n) if n else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profiles", nargs="+", required=True,
                        help="Eval-profile .npz paths (must contain 'logits' and 'labels').")
    parser.add_argument("--labels", nargs="+", required=True,
                        help="Short display labels matching --profiles.")
    parser.add_argument("--output_dir", required=True,
                        help="Directory for the baseline JSON + CSV.")
    parser.add_argument("--bonafide_threshold", type=float, default=0.5,
                        help="Bonafide-probability cutoff (default 0.5 = detector argmax).")
    args = parser.parse_args()

    if len(args.profiles) != len(args.labels):
        raise SystemExit("ERROR: --profiles and --labels must have the same length.")

    os.makedirs(args.output_dir, exist_ok=True)
    ts = datetime.now().strftime("%d-%m_%H-%M-%S")

    results: dict = {
        "bonafide_threshold": args.bonafide_threshold,
        "note": "Detector-only error rates, no drift monitor. "
                "spoof_as_bonafide_rate = deepfakes passing as real.",
        "datasets": {},
    }

    print(f"Detector baseline (no monitor), bonafide_threshold={args.bonafide_threshold}\n")
    header = f"{'dataset':<14} {'n_spoof':>8} {'spoof->bona':>12} {'rate':>8} {'accuracy':>9}"
    print(header)
    print("-" * len(header))

    for profile_path, label in zip(args.profiles, args.labels):
        data = np.load(profile_path, allow_pickle=True)
        if "logits" not in data or "labels" not in data:
            print(f"  [WARNING] {label}: profile missing logits/labels — skipping.")
            continue

        logits = np.asarray(data["logits"], dtype=float)
        labels_arr = np.asarray(data["labels"]).astype(int)
        preds = detector_decision(logits, args.bonafide_threshold)
        stats = baseline_stats(labels_arr, preds)
        results["datasets"][label] = stats

        print(f"{label:<14} {stats['n_spoof']:>8} "
              f"{stats['spoof_as_bonafide_count']:>12} "
              f"{stats['spoof_as_bonafide_rate']:>8.4%} "
              f"{stats['accuracy']:>9.4%}")

    json_path = os.path.join(args.output_dir, f"detector_baseline_{ts}.json")
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2)

    csv_path = os.path.join(args.output_dir, f"detector_baseline_{ts}.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "dataset", "n_samples", "n_bonafide", "n_spoof",
            "spoof_as_bonafide_count", "spoof_as_bonafide_rate",
            "bonafide_as_spoof_count", "bonafide_as_spoof_rate", "accuracy",
        ])
        for label, s in results["datasets"].items():
            writer.writerow([
                label, s["n_samples"], s["n_bonafide"], s["n_spoof"],
                s["spoof_as_bonafide_count"], s["spoof_as_bonafide_rate"],
                s["bonafide_as_spoof_count"], s["bonafide_as_spoof_rate"], s["accuracy"],
            ])

    print(f"\nSaved: {json_path}")
    print(f"Saved: {csv_path}")


if __name__ == "__main__":
    main()
