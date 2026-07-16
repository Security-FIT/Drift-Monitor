#!/usr/bin/env python3
"""
Variant A — covariance conditioning diagnostic.

Quantifies how ill-conditioned each detector's reference embedding covariance is.
This is the suspected root cause of the Mahalanobis blow-up seen for AASIST
(extreme per-sample distances, drift-AUROC collapse on OOD, alert saturation).

Pure offline analysis of the saved reference_*.npz — no model inference.

Per detector x reference (bonafide, spoof) it reports:
  - n_samples, dim
  - effective rank (participation ratio  (sum l)^2 / sum l^2) of the sample
    covariance: low value => embeddings live in few directions => ill-conditioned
  - condition number lambda_max / lambda_min of the sample covariance
  - LedoitWolf shrinkage intensity actually selected (higher => LW itself
    detected more ill-conditioning)
  - condition number of the *deployed* LedoitWolf PRECISION matrix — this is what
    actually drives the Mahalanobis distance; a large value explains the blow-up

Usage (Metacentrum, via md_cov_diag.sh):
    python analyze_covariance_conditioning.py \
        --profiles_base /storage/.../drift_profiles \
        --detectors FF_MHFA_2019 FF_MHFA_5 FF_AASIST_2019 FF_AASIST_5 \
        --output_dir   /storage/.../drift_analysis/cov_diag
"""

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf

DEFAULT_PROFILES = "/storage/brno2/home/xproke14/PP1/detectors/Drift_monitoring/drift_profiles"
DEFAULT_DETECTORS = ["FF_MHFA_2019", "FF_MHFA_5", "FF_AASIST_2019", "FF_AASIST_5"]


def conditioning_metrics(embs: np.ndarray) -> dict:
    """Eigenvalue-based conditioning metrics of the embedding covariance."""
    embs = embs.astype(np.float64)
    n, d = embs.shape

    # Raw sample covariance spectrum
    cov = np.cov(embs, rowvar=False)
    ev = np.linalg.eigvalsh(cov)
    ev = np.clip(ev, 0.0, None)          # numerical floor
    ev_pos = ev[ev > 1e-12]
    lmin, lmax = float(ev_pos.min()), float(ev.max())
    cond_cov = lmax / lmin if lmin > 0 else float("inf")
    # participation ratio — a robust "effective dimensionality" in [1, d]
    eff_rank = float((ev.sum() ** 2) / np.square(ev).sum())

    # Deployed LedoitWolf precision — what the Mahalanobis distance actually uses
    lw = LedoitWolf().fit(embs)
    prec_ev = np.linalg.eigvalsh(lw.precision_)
    prec_ev = prec_ev[prec_ev > 1e-12]
    cond_prec = float(prec_ev.max() / prec_ev.min())

    return {
        "n_samples": int(n),
        "dim": int(d),
        "eff_rank": eff_rank,
        "cond_cov": cond_cov,
        "lambda_min": lmin,
        "lambda_max": lmax,
        "ledoitwolf_shrinkage": float(lw.shrinkage_),
        "cond_precision": cond_prec,
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Reference covariance conditioning diagnostic.")
    p.add_argument("--profiles_base", type=str, default=DEFAULT_PROFILES,
                   help="Base dir containing <detector>/reference_{bonafide,spoof}.npz")
    p.add_argument("--detectors", nargs="+", default=DEFAULT_DETECTORS)
    p.add_argument("--output_dir", type=str, required=True)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    rows = []
    for det in args.detectors:
        for ref in ["bonafide", "spoof"]:
            path = os.path.join(args.profiles_base, det, f"reference_{ref}.npz")
            if not os.path.exists(path):
                print(f"[WARNING] missing {path} — skipping")
                continue
            embs = np.load(path, allow_pickle=True)["embs"]
            m = conditioning_metrics(embs)
            m.update({"detector": det, "reference": ref})
            rows.append(m)
            print(f"{det:16} {ref:9} eff_rank={m['eff_rank']:7.1f}/{m['dim']}  "
                  f"cond(cov)={m['cond_cov']:.3e}  LW_shrink={m['ledoitwolf_shrinkage']:.4f}  "
                  f"cond(precision)={m['cond_precision']:.3e}")

    df = pd.DataFrame(rows)[[
        "detector", "reference", "n_samples", "dim", "eff_rank",
        "cond_cov", "lambda_min", "lambda_max", "ledoitwolf_shrinkage", "cond_precision",
    ]]
    csv_path = os.path.join(args.output_dir, "covariance_conditioning.csv")
    df.to_csv(csv_path, index=False)
    with open(os.path.join(args.output_dir, "covariance_conditioning.json"), "w") as f:
        json.dump(rows, f, indent=2)

    print("\n" + "=" * 70)
    print("SUMMARY — lower eff_rank / higher cond(precision) = harder to monitor")
    print("=" * 70)
    print(df.to_string(index=False))
    print(f"\nSaved: {csv_path}")


if __name__ == "__main__":
    main()
