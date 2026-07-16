"""
Side-by-side comparison of metrics between the original (2019-only) reference
and the domain-robust (2019 + ASVspoof5 train) reference.

Reads bootstrap_ci_results.json from both reference settings and produces:
  - Side-by-side CSV table (one row per metric × dataset)
  - Markdown summary table (for the thesis / progress doc)
  - JSON with both columns + difference

Usage:
    python compare_reference_results.py \
        --original_ci  /path/to/bootstrap_ci_11-05_*/bootstrap_ci_results.json \
        --robust_ci    /path/to/bootstrap_ci_robust_*/bootstrap_ci_results.json \
        --output_dir   /path/to/output/
"""

import argparse
import json
import os
import sys
from datetime import datetime


METRICS = [
    ("auroc",                  "AUROC (bonafide vs spoof)"),
    ("mahalanobis_mean_spoof", "Mahalanobis mean (spoof)"),
    ("wasserstein_spoof",      "Wasserstein (spoof)"),
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--original_ci", required=True, help="bootstrap_ci_results.json from 2019-only reference")
    p.add_argument("--robust_ci",   required=True, help="bootstrap_ci_results.json from robust reference")
    p.add_argument("--output_dir",  default=None)
    return p.parse_args()


def fmt(value: float, digits: int = 4) -> str:
    """Pretty-print a float at a fixed precision."""
    return f"{value:.{digits}f}"


def fmt_ci(d: dict, digits: int = 4) -> str:
    """Format 'point [lo, hi]' from a CI dict."""
    return f"{d['point']:.{digits}f} [{d['ci_lo']:.{digits}f}, {d['ci_hi']:.{digits}f}]"


def overlaps(ci_a: dict, ci_b: dict) -> bool:
    """Return True if two 95% CIs overlap (i.e. difference not statistically significant)."""
    return not (ci_a["ci_hi"] < ci_b["ci_lo"] or ci_b["ci_hi"] < ci_a["ci_lo"])


def main() -> None:
    args = parse_args()
    if args.output_dir is None:
        args.output_dir = os.path.dirname(args.robust_ci)
    os.makedirs(args.output_dir, exist_ok=True)

    with open(args.original_ci) as f:
        orig = json.load(f)
    with open(args.robust_ci) as f:
        robust = json.load(f)

    datasets = [k for k in orig if k in robust]
    print(f"Comparing datasets: {datasets}")

    # Build side-by-side rows
    rows = []
    for dataset in datasets:
        for key, name in METRICS:
            if key not in orig[dataset] or key not in robust[dataset]:
                continue
            o = orig[dataset][key]
            r = robust[dataset][key]
            delta = r["point"] - o["point"]
            sig = "no overlap (significant)" if not overlaps(o, r) else "overlap"

            digits = 4 if "auroc" in key.lower() else 2
            rows.append({
                "dataset":   dataset,
                "metric":    name,
                "original":  fmt_ci(o, digits),
                "robust":    fmt_ci(r, digits),
                "delta":     f"{delta:+.{digits}f}",
                "ci_status": sig,
            })

    # CSV
    csv_path = os.path.join(args.output_dir, "reference_comparison.csv")
    with open(csv_path, "w", encoding="utf-8") as f:
        f.write("dataset,metric,original (2019-only),robust (2019+ASVspoof5),delta,CI_status\n")
        for r in rows:
            f.write(f"{r['dataset']},{r['metric']},{r['original']},{r['robust']},{r['delta']},{r['ci_status']}\n")
    print(f"CSV saved: {csv_path}")

    # Markdown
    md_path = os.path.join(args.output_dir, "reference_comparison.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# Reference comparison — original (2019-only) vs domain-robust\n\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        for dataset in datasets:
            f.write(f"## {dataset}\n\n")
            f.write("| Metric | Original (2019-only) | Robust (2019+ASVspoof5) | Δ | CI status |\n")
            f.write("|--------|----------------------|--------------------------|---|-----------|\n")
            for r in [x for x in rows if x["dataset"] == dataset]:
                f.write(f"| {r['metric']} | {r['original']} | {r['robust']} | {r['delta']} | {r['ci_status']} |\n")
            f.write("\n")
    print(f"Markdown saved: {md_path}")

    # JSON
    out_json = {
        "datasets": {
            dataset: {
                key: {
                    "original": orig[dataset][key],
                    "robust":   robust[dataset][key],
                    "delta":    robust[dataset][key]["point"] - orig[dataset][key]["point"],
                    "ci_overlap": overlaps(orig[dataset][key], robust[dataset][key]),
                }
                for key, _ in METRICS if key in orig[dataset] and key in robust[dataset]
            }
            for dataset in datasets
        }
    }
    json_path = os.path.join(args.output_dir, "reference_comparison.json")
    with open(json_path, "w") as f:
        json.dump(out_json, f, indent=2)
    print(f"JSON saved: {json_path}")

    # Print to stdout
    print("\n" + "=" * 100)
    print("Reference comparison summary")
    print("=" * 100)
    print(f"{'Dataset':<12} {'Metric':<30} {'Original':<28} {'Robust':<28} {'Δ':>9}")
    print("-" * 100)
    for r in rows:
        print(f"{r['dataset']:<12} {r['metric']:<30} {r['original']:<28} {r['robust']:<28} {r['delta']:>9}  ({r['ci_status']})")


if __name__ == "__main__":
    main()
