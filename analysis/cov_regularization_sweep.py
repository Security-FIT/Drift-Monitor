#!/usr/bin/env python3
"""
Variant B — covariance regularization sweep for the Mahalanobis drift score.

Tests whether regularizing the reference covariance makes the per-sample
Mahalanobis drift robust for ill-conditioned detectors (AASIST) WITHOUT hurting
the well-conditioned ones (MHFA). Pure offline analysis of the saved
reference_*.npz (embeddings) + eval_profile_*.npz (embeddings, logits, labels).
NO model inference, NO re-running generate_reference / eval.

For each detector x regularization config x eval dataset it recomputes, fully
from saved embeddings:
  - d_b, d_s : per-sample Mahalanobis to the bonafide / spoof reference under
    the regularized precision
  - thresholds: 95th pct of the reference self-distances under the same
    regularization (so the decision rule is calibrated to that metric)
  - drift AUROC: roc_auc_score(label, d_b)  (distance from genuine separates
    real vs fake — higher = more spoof-like)
  - trust / alert / critical-error rates from the 5-category per-cluster rule
  - distance tails (p50/p99/max) to show whether the blow-up is tamed

Regularization (lambda chosen from the REFERENCE only — never tuned on eval):
  - ledoitwolf            : current baseline
  - ridge:c               : cov_sample + c * (trace/d) * I,  c in {0.01,0.1,1.0}
  - shrink:a              : ShrunkCovariance(shrinkage=a),    a in {0.5,0.9}
  - pca:k                 : Mahalanobis in the top-k PCA subspace, k in {128,256}

Usage (Metacentrum, via md_cov_sweep.sh):
    python cov_regularization_sweep.py \
        --profiles_base /storage/.../drift_profiles \
        --analysis_base /storage/.../drift_analysis \
        --detectors FF_MHFA_2019 FF_MHFA_5 FF_AASIST_2019 FF_AASIST_5 \
        --output_dir   /storage/.../drift_analysis/cov_sweep
"""

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(__file__))
# This script lives in analysis/; add the repo root to sys.path so root-level
# modules (cov_utils, drift_config, trainers) resolve regardless of CWD.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cov_utils import RefModel, fit_threshold

DEFAULT_PROFILES = "/storage/brno2/home/xproke14/PP1/detectors/Drift_monitoring/drift_profiles"
DEFAULT_ANALYSIS = "/storage/brno2/home/xproke14/PP1/detectors/Drift_monitoring/drift_analysis"
DEFAULT_DETECTORS = ["FF_MHFA_2019", "FF_MHFA_5", "FF_AASIST_2019", "FF_AASIST_5"]
LABELS = ["2019eval", "ASVspoof5", "InTheWild"]
INDOMAIN = {"FF_MHFA_2019": "2019eval", "FF_AASIST_2019": "2019eval",
            "FF_MHFA_5": "ASVspoof5", "FF_AASIST_5": "ASVspoof5"}
PERCENTILE = 95.0  # self-distance tail used for the per-cluster thresholds
# Threshold derivation methods compared per config (the supervisor's idea):
# empirical percentile vs parametric fits to the self-distance distribution.
THRESH_METHODS = ["percentile", "gamma", "skewnorm"]

# Sweep configs: (name, cov_reg spec, standardize). All computed via cov_utils
# so the metric matches the per_cluster / bootstrap pipeline exactly.
CONFIGS = [
    ("ledoitwolf",     "ledoitwolf", False),
    ("ridge_0.01",     "ridge:0.01", False),
    ("ridge_0.1",      "ridge:0.1",  False),
    ("ridge_1.0",      "ridge:1.0",  False),
    ("shrink_0.5",     "shrink:0.5", False),
    ("shrink_0.9",     "shrink:0.9", False),
    ("pca_128",        "pca:128",    False),
    ("pca_256",        "pca:256",    False),
    ("std",            "ledoitwolf", True),   # per-dim standardize + LedoitWolf
    ("std_ridge_0.1",  "ridge:0.1",  True),
    ("std_shrink_0.9", "shrink:0.9", True),
]


def evaluate(det, profiles_base, analysis_base):
    """Run all configs x datasets for one detector; returns a list of metric rows."""
    bona_npz = np.load(os.path.join(profiles_base, det, "reference_bonafide.npz"),
                       allow_pickle=True)
    spoof_npz = np.load(os.path.join(profiles_base, det, "reference_spoof.npz"),
                        allow_pickle=True)

    # Pre-load eval profiles for this detector (path files written by md_eval.sh)
    evals = {}
    for lab in LABELS:
        pf = os.path.join(analysis_base, det, f"profile_{lab}.path")
        prof = open(pf).read().strip()
        d = np.load(prof, allow_pickle=True)
        evals[lab] = (d["embs"].astype(np.float64), np.asarray(d["labels"]))

    rows = []
    for cfg_name, spec, standardize in CONFIGS:
        mb = RefModel(bona_npz, spec, standardize)
        ms = RefModel(spoof_npz, spec, standardize)
        self_b = mb.self_distances()
        self_s = ms.self_distances()
        # Eval distances depend on the config only, not the threshold method.
        eval_d = {lab: (mb.dist(embs), ms.dist(embs), labels)
                  for lab, (embs, labels) in evals.items()}

        for tmethod in THRESH_METHODS:
            thr_b = fit_threshold(self_b, tmethod, PERCENTILE)
            thr_s = fit_threshold(self_s, tmethod, PERCENTILE)
            for lab in LABELS:
                d_b, d_s, labels = eval_d[lab]
                near_b = d_b <= thr_b
                near_s = d_s <= thr_s
                trusted = (near_b & ~near_s) | (~near_b & near_s)  # known_bonafide | known_attack

                auroc = (float(roc_auc_score(labels, d_b))  # threshold-independent
                         if len(set(labels.tolist())) == 2 else float("nan"))

                n = len(labels)
                spoof_as_bona = float(((labels == 1) & near_b & ~near_s).sum()) / n  # dangerous
                bona_as_att = float(((labels == 0) & ~near_b & near_s).sum()) / n    # safe-ish

                rows.append({
                    "detector": det, "config": cfg_name, "thresh_method": tmethod,
                    "dataset": lab, "in_domain": INDOMAIN[det] == lab,
                    "drift_auroc": auroc,
                    "alert_rate": float((~trusted).mean()),
                    "trust_rate": float(trusted.mean()),
                    "critical_spoof_as_bona": spoof_as_bona,
                    "critical_bona_as_att": bona_as_att,
                    "d_b_p50": float(np.percentile(d_b, 50)),
                    "d_b_p99": float(np.percentile(d_b, 99)),
                    "d_b_max": float(d_b.max()),
                    "thr_b": thr_b, "thr_s": thr_s,
                })
        print(f"  [{det}] {cfg_name:11} done")
    return rows


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Covariance regularization sweep for Mahalanobis drift.")
    p.add_argument("--profiles_base", type=str, default=DEFAULT_PROFILES)
    p.add_argument("--analysis_base", type=str, default=DEFAULT_ANALYSIS)
    p.add_argument("--detectors", nargs="+", default=DEFAULT_DETECTORS)
    p.add_argument("--output_dir", type=str, required=True)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    all_rows = []
    for det in args.detectors:
        print(f"Detector {det} ...")
        all_rows += evaluate(det, args.profiles_base, args.analysis_base)

    df = pd.DataFrame(all_rows)
    csv_path = os.path.join(args.output_dir, "cov_regularization_sweep.csv")
    df.to_csv(csv_path, index=False)

    # Focused view: OOD drift AUROC per detector x config (the key question).
    # AUROC is threshold-independent, so restrict to one threshold method.
    print("\n" + "=" * 80)
    print("OOD drift AUROC by config (mean over the detector's out-of-domain sets)")
    print("=" * 80)
    ood = df[~df["in_domain"]]
    piv = ood[ood["thresh_method"] == "percentile"].pivot_table(
        index="config", columns="detector", values="drift_auroc", aggfunc="mean")
    print(piv.to_string(float_format=lambda v: f"{v:.3f}"))

    print("\n" + "=" * 80)
    print("OOD ALERT rate by config x threshold method (mean over OOD sets)")
    print("=" * 80)
    piv2 = ood.pivot_table(index=["config", "thresh_method"], columns="detector",
                           values="alert_rate", aggfunc="mean")
    print(piv2.to_string(float_format=lambda v: f"{v*100:.1f}%"))

    print(f"\nFull table saved: {csv_path}")


if __name__ == "__main__":
    main()
