"""
Drift detector deployment simulator.

Re-frames the output of per_cluster_classification.py from a *production*
perspective: what would happen if the per-cluster framework were deployed
on a stream of unlabelled inputs?

Two zones:
  TRUSTED (known_bonafide, known_attack)
    -> auto-decision; downstream just uses the flag
  ALERT   (borderline, novelty_bonafide_like, novelty_spoof_like)
    -> needs human review or fallback policy

For each dataset and setup, computes:
  - flag distribution (counts + percentages)
  - trust rate / alert rate / critical-error rate
  - within-flag accuracy (when detector says X, how often is it right?)
  - decision matrix (ground truth × flag)

By default reads existing per_cluster_classification_results.json files.
No model inference required.

Usage (main scenario only):
    python drift_detector_simulator.py \
        --results path/to/per_cluster_classification_results.json \
        --setup_labels main \
        --output_dir path/to/output/
"""

import argparse
import json
import os
import sys
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

sys.path.insert(0, os.path.dirname(__file__))


DRIFT_ANALYSIS_DIR = "/storage/brno2/home/xproke14/PP1/detectors/Drift_monitoring/drift_analysis"

CATEGORIES = [
    "borderline",
    "known_bonafide",
    "known_attack",
    "novelty_bonafide_like",
    "novelty_spoof_like",
]

TRUSTED_FLAGS = ["known_bonafide", "known_attack"]
ALERT_FLAGS = ["borderline", "novelty_bonafide_like", "novelty_spoof_like"]

# Critical errors = trusted flag whose ground truth is the opposite class.
# These are the dangerous cases — detector confidently says one thing, reality is the other.
CRITICAL_ERRORS = [
    ("bonafide", "known_attack"),    # genuine speech wrongly trusted as attack
    ("spoof",    "known_bonafide"),  # spoof wrongly trusted as genuine
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Drift detector deployment simulator.")
    p.add_argument("--results", nargs="+", required=True,
                   help="One or more per_cluster_classification_results.json files.")
    p.add_argument("--setup_labels", nargs="+", required=True,
                   help="Labels matching --results (used in output tables).")
    p.add_argument("--output_dir", type=str, default=None,
                   help="Parent directory; a timestamped simulator_<time> subdir "
                        "is created inside it for this run.")
    return p.parse_args()


def load_results(json_path: str) -> dict:
    with open(json_path) as f:
        return json.load(f)


def compute_flag_accuracy(counts: dict, flag: str) -> dict:
    """
    For a given flag, compute the within-flag composition.
    Returns: {"n_total": ..., "frac_bonafide": ..., "frac_spoof": ...}
    """
    n_bona  = counts["bonafide"][flag]
    n_spoof = counts["spoof"][flag]
    n_total = n_bona + n_spoof
    return {
        "n_total":      n_total,
        "n_bonafide":   n_bona,
        "n_spoof":      n_spoof,
        "frac_bonafide": (n_bona / n_total) if n_total > 0 else None,
        "frac_spoof":    (n_spoof / n_total) if n_total > 0 else None,
    }


def compute_simulation_stats(dataset_data: dict) -> dict:
    """
    For a single dataset's category_counts, compute deployment statistics.
    """
    counts = dataset_data["category_counts"]
    n_total = dataset_data["n_samples"]
    n_bona  = dataset_data["n_bonafide"]
    n_spoof = dataset_data["n_spoof"]

    # Aggregate by zone
    n_trusted = sum(counts["total"][f] for f in TRUSTED_FLAGS)
    n_alert   = sum(counts["total"][f] for f in ALERT_FLAGS)

    # Trust accuracy: among trusted decisions, how many are correct?
    n_trusted_correct = (
        counts["bonafide"]["known_bonafide"]
        + counts["spoof"]["known_attack"]
    )
    n_trusted_wrong = (
        counts["bonafide"]["known_attack"]   # bonafide trusted as attack — FALSE TRUST
        + counts["spoof"]["known_bonafide"]  # spoof trusted as bonafide — FALSE TRUST
    )

    # Within-flag accuracy
    flag_accuracy = {flag: compute_flag_accuracy(counts, flag) for flag in CATEGORIES}

    # Per-class breakdown of zones
    zone_breakdown = {
        "bonafide": {
            "trusted_correct": counts["bonafide"]["known_bonafide"],
            "trusted_wrong":   counts["bonafide"]["known_attack"],
            "alert":           sum(counts["bonafide"][f] for f in ALERT_FLAGS),
        },
        "spoof": {
            "trusted_correct": counts["spoof"]["known_attack"],
            "trusted_wrong":   counts["spoof"]["known_bonafide"],
            "alert":           sum(counts["spoof"][f] for f in ALERT_FLAGS),
        },
    }

    # Critical error rate (false trust): how often does the detector confidently fail?
    critical_error_rate = n_trusted_wrong / n_total if n_total > 0 else None
    trust_rate          = n_trusted / n_total if n_total > 0 else None
    alert_rate          = n_alert   / n_total if n_total > 0 else None
    trust_accuracy      = (
        n_trusted_correct / n_trusted if n_trusted > 0 else None
    )  # of trusted decisions, % correct

    return {
        "n_samples":           n_total,
        "n_bonafide":          n_bona,
        "n_spoof":             n_spoof,
        "trust_rate":          trust_rate,
        "alert_rate":          alert_rate,
        "trust_accuracy":      trust_accuracy,
        "critical_error_rate": critical_error_rate,
        "n_trusted":           n_trusted,
        "n_alert":             n_alert,
        "n_trusted_correct":   n_trusted_correct,
        "n_trusted_wrong":     n_trusted_wrong,
        "zone_breakdown":      zone_breakdown,
        "flag_accuracy":       flag_accuracy,
        "flag_counts":         counts,
    }


def _seg_label(ax, xpos: float, y0: float, h: float, text: str, color: str) -> None:
    """Centre a label inside a stacked-bar segment, skipping segments too thin to hold it."""
    if h < 5:  # percentage points — too short for a readable label
        return
    ax.annotate(text, xy=(xpos, y0 + h / 2), ha="center", va="center",
                fontsize=11, color=color)


def plot_deployment_overview(setup_label: str, setup_data: dict, output_path: str) -> None:
    """
    Single-scenario deployment view, two panels.

    Left  - 100% stacked composition per dataset: trusted-correct, critical
            error (false trust), alert. Shows the trust vs alert ratio and
            where the error sits; each bar is annotated with trusted/alert
            share and trust accuracy.
    Right - critical (false trust) error rate split by direction (spoof
            trusted as bonafide, bonafide trusted as attack), as % of all
            stream samples, with value labels in their own scale.
    """
    datasets = list(setup_data["datasets"].keys())
    x = np.arange(len(datasets))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

    # ---- Panel 1: 100% stacked composition ----
    trusted_correct, critical, alert, trust_rate, trust_acc = [], [], [], [], []
    for ds in datasets:
        d = setup_data["datasets"][ds]
        total = d["n_samples"]
        trusted_correct.append(d["n_trusted_correct"] / total * 100)
        critical.append(d["n_trusted_wrong"] / total * 100)
        alert.append(d["alert_rate"] * 100)
        trust_rate.append(d["trust_rate"] * 100)
        trust_acc.append((d["trust_accuracy"] or 0) * 100)

    trusted_correct = np.array(trusted_correct)
    critical        = np.array(critical)
    alert           = np.array(alert)

    ax1.bar(x, trusted_correct, color="#55A868", label="Trusted - correct")
    ax1.bar(x, critical, bottom=trusted_correct, color="#C44E52",
            label="Trusted - wrong (critical)")
    ax1.bar(x, alert, bottom=trusted_correct + critical, color="#DD8452",
            alpha=0.55, hatch="///", edgecolor="#DD8452", label="Alert (review)")

    # Annotate the trusted-correct block, the critical sub-block and the alert block
    for i in range(len(datasets)):
        _seg_label(ax1, x[i], 0.0, trusted_correct[i],
                   f"trusted {trust_rate[i]:.1f}%\nacc {trust_acc[i]:.2f}%", "white")
        _seg_label(ax1, x[i], trusted_correct[i], critical[i],
                   f"critical {critical[i]:.1f}%", "white")
        _seg_label(ax1, x[i], trust_rate[i], alert[i],
                   f"alert {alert[i]:.1f}%", "black")

    ax1.set_xticks(x)
    ax1.set_xticklabels(datasets, fontsize=12)
    ax1.tick_params(axis="y", labelsize=12)
    ax1.set_ylabel("Share of stream samples (%)", fontsize=14)
    ax1.set_ylim(0, 100)
    ax1.set_title("Deployment composition per dataset", fontsize=14)
    ax1.legend(fontsize=12, loc="lower center", bbox_to_anchor=(0.5, -0.30), ncol=3)

    # ---- Panel 2: critical error split by direction ----
    spoof_as_bona, bona_as_attack = [], []
    for ds in datasets:
        d = setup_data["datasets"][ds]
        total = d["n_samples"]
        spoof_as_bona.append(d["zone_breakdown"]["spoof"]["trusted_wrong"] / total * 100)
        bona_as_attack.append(d["zone_breakdown"]["bonafide"]["trusted_wrong"] / total * 100)
    spoof_as_bona  = np.array(spoof_as_bona)
    bona_as_attack = np.array(bona_as_attack)

    w = 0.38
    bars_a = ax2.bar(x - w / 2, spoof_as_bona, w, color="#8B0000",
                     label="Spoof trusted as bonafide")
    bars_b = ax2.bar(x + w / 2, bona_as_attack, w, color="#DD8452",
                     label="Bonafide trusted as attack")

    for bars in (bars_a, bars_b):
        for rect in bars:
            h = rect.get_height()
            ax2.annotate(f"{h:.3f}%", xy=(rect.get_x() + rect.get_width() / 2, h),
                         xytext=(0, 3), textcoords="offset points",
                         ha="center", va="bottom", fontsize=10)

    ax2.set_xticks(x)
    ax2.set_xticklabels(datasets, fontsize=12)
    ax2.tick_params(axis="y", labelsize=12)
    ax2.set_ylabel("Critical error rate (% of all samples)", fontsize=14)
    ax2.set_title("Critical (false trust) errors by direction", fontsize=14)
    ax2.legend(fontsize=12, loc="upper right")
    top = max(spoof_as_bona.max(), bona_as_attack.max(), 1e-6)
    ax2.set_ylim(0, top * 1.30)  # headroom for value labels

    fig.suptitle(f"Drift detector deployment", fontsize=16)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close()


def plot_per_class_breakdown(setup_label: str, setup_data: dict, output_path: str) -> None:
    """
    Per-class outcome composition. For each dataset, two 100% stacked bars
    (bonafide solid, spoof hatched), each split into trusted-correct /
    trusted-wrong (critical) / alert as a fraction OF THAT CLASS.

    Complements plot_deployment_overview: the per-stream view there dilutes a
    minority class's errors (e.g. ASVspoof5 bonafide is wrong 54% per class but
    only 11% per stream, because bonafide is just ~20% of that stream).
    """
    datasets = list(setup_data["datasets"].keys())
    x = np.arange(len(datasets))
    w = 0.38

    fig, ax = plt.subplots(figsize=(12, 6))
    colors = {"correct": "#55A868", "wrong": "#C44E52", "alert": "#DD8452"}

    for offset, cls in [(-w / 2, "bonafide"), (w / 2, "spoof")]:
        correct, wrong, alert = [], [], []
        for ds in datasets:
            zb = setup_data["datasets"][ds]["zone_breakdown"][cls]
            tot = zb["trusted_correct"] + zb["trusted_wrong"] + zb["alert"]
            if tot == 0:
                correct.append(0.0); wrong.append(0.0); alert.append(0.0)
                continue
            correct.append(zb["trusted_correct"] / tot * 100)
            wrong.append(zb["trusted_wrong"] / tot * 100)
            alert.append(zb["alert"] / tot * 100)
        correct, wrong, alert = np.array(correct), np.array(wrong), np.array(alert)

        # White edges separate the two adjacent bars and the stacked segments
        # (bonafide vs spoof is identified by the x-axis labels below each bar)
        ax.bar(x + offset, correct, w, color=colors["correct"],
               edgecolor="white", linewidth=1.0)
        ax.bar(x + offset, wrong, w, bottom=correct, color=colors["wrong"],
               edgecolor="white", linewidth=1.0)
        ax.bar(x + offset, alert, w, bottom=correct + wrong, color=colors["alert"],
               edgecolor="white", linewidth=1.0)

        # Percentage label centred in every segment tall enough to hold it (>10%)
        for seg, base in [(correct, np.zeros(len(datasets))),
                          (wrong, correct),
                          (alert, correct + wrong)]:
            for i in range(len(datasets)):
                if seg[i] > 10:
                    ax.annotate(f"{seg[i]:.0f}%", xy=(x[i] + offset, base[i] + seg[i] / 2),
                                ha="center", va="center", fontsize=10, color="white")

    # Ticks label each bar by class; the dataset name sits below each pair
    positions = np.concatenate([x - w / 2, x + w / 2])
    bar_labels = ["bonafide"] * len(x) + ["spoof"] * len(x)
    order = np.argsort(positions)
    ax.set_xticks(positions[order])
    ax.set_xticklabels([bar_labels[j] for j in order], fontsize=10)
    ax.tick_params(axis="y", labelsize=12)
    trans = ax.get_xaxis_transform()
    for i, ds in enumerate(datasets):
        ax.text(x[i], -0.10, ds, transform=trans, ha="center", va="top", fontsize=13)
    ax.set_ylabel("Share of class samples (%)", fontsize=14)
    ax.set_ylim(0, 100)
    ax.set_title(f"Per-class outcome composition", fontsize=16)
    legend_handles = [
        Patch(facecolor=colors["correct"], label="Trusted - correct"),
        Patch(facecolor=colors["wrong"],   label="Trusted - wrong (critical)"),
        Patch(facecolor=colors["alert"],   label="Alert (review)"),
    ]
    ax.legend(handles=legend_handles, fontsize=12, loc="upper left",
              bbox_to_anchor=(1.02, 1.0))
    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close()


def render_markdown_table(setups: dict[str, dict], output_path: str) -> None:
    """Save a markdown summary table — drop-in for thesis / progress doc."""
    datasets = list(next(iter(setups.values()))["datasets"].keys())

    lines = []
    lines.append("# Drift detector deployment simulation\n")
    lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

    lines.append("\n## Zone summary per setup × dataset\n")
    lines.append("| Setup | Dataset | Trust rate | Alert rate | Trust accuracy | Critical error rate |")
    lines.append("|---|---|---:|---:|---:|---:|")
    for setup_label, setup_data in setups.items():
        for ds in datasets:
            d = setup_data["datasets"][ds]
            lines.append(
                f"| {setup_label} | {ds} "
                f"| {d['trust_rate']*100:.1f} % "
                f"| {d['alert_rate']*100:.1f} % "
                f"| {d['trust_accuracy']*100:.2f} % "
                f"| {d['critical_error_rate']*100:.3f} % |"
            )

    lines.append("\n## Within-flag accuracy (when detector says X, how often is it right?)\n")
    for setup_label, setup_data in setups.items():
        lines.append(f"\n### {setup_label}\n")
        lines.append("| Dataset | known_bonafide | known_attack | borderline | novelty_b_like | novelty_s_like |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for ds in datasets:
            d = setup_data["datasets"][ds]["flag_accuracy"]
            row = [f"| {ds}"]
            for flag in CATEGORIES:
                fa = d[flag]
                if fa["n_total"] == 0:
                    row.append(" — (n=0) ")
                else:
                    # For known_attack: spoof is correct; for known_bonafide: bonafide is correct.
                    # For borderline / novelty: just show composition (no "correct" notion).
                    if flag == "known_bonafide":
                        acc = fa["frac_bonafide"]
                        row.append(f" {acc*100:.1f} % bonafide ")
                    elif flag == "known_attack":
                        acc = fa["frac_spoof"]
                        row.append(f" {acc*100:.1f} % spoof ")
                    else:
                        row.append(
                            f" b={fa['frac_bonafide']*100:.0f} %/s={fa['frac_spoof']*100:.0f} % "
                        )
            row.append("|")
            lines.append("|".join(row))

    lines.append("\n## Per-class deployment breakdown\n")
    for setup_label, setup_data in setups.items():
        lines.append(f"\n### {setup_label}\n")
        lines.append("| Dataset | Class | Trusted correct | Trusted wrong | Alert |")
        lines.append("|---|---|---:|---:|---:|")
        for ds in datasets:
            d = setup_data["datasets"][ds]
            for cls in ["bonafide", "spoof"]:
                zb = d["zone_breakdown"][cls]
                total_cls = zb["trusted_correct"] + zb["trusted_wrong"] + zb["alert"]
                if total_cls == 0:
                    continue
                lines.append(
                    f"| {ds} | {cls} "
                    f"| {zb['trusted_correct']:,} ({zb['trusted_correct']/total_cls*100:.1f} %) "
                    f"| {zb['trusted_wrong']:,} ({zb['trusted_wrong']/total_cls*100:.1f} %) "
                    f"| {zb['alert']:,} ({zb['alert']/total_cls*100:.1f} %) |"
                )

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def render_csv(setups: dict[str, dict], output_path: str) -> None:
    """Long-format CSV: one row per (setup, dataset, flag, class)."""
    rows = []
    for setup_label, setup_data in setups.items():
        for ds, d in setup_data["datasets"].items():
            for flag in CATEGORIES:
                for cls in ["bonafide", "spoof"]:
                    rows.append({
                        "setup":    setup_label,
                        "dataset":  ds,
                        "flag":     flag,
                        "class":    cls,
                        "count":    d["flag_counts"][cls][flag],
                    })
    pd.DataFrame(rows).to_csv(output_path, index=False)


def main() -> None:
    args = parse_args()

    if len(args.results) != len(args.setup_labels):
        print("ERROR: --results and --setup_labels must have the same length.")
        sys.exit(1)

    # output_dir is the PARENT; the actual run dir is timestamped at launch
    timestamp = datetime.now().strftime("%d-%m_%H-%M-%S")
    output_parent = args.output_dir if args.output_dir is not None else DRIFT_ANALYSIS_DIR
    args.output_dir = os.path.join(output_parent, f"simulator_{timestamp}")
    os.makedirs(args.output_dir, exist_ok=True)
    print(f"\nOutput directory: {args.output_dir}\n")

    # Load and process each setup
    setups: dict = {}
    for json_path, setup_label in zip(args.results, args.setup_labels):
        if not os.path.exists(json_path):
            print(f"ERROR: results not found: {json_path}")
            sys.exit(1)

        raw = load_results(json_path)
        per_dataset = {}
        for ds, ds_data in raw["datasets"].items():
            per_dataset[ds] = compute_simulation_stats(ds_data)

        setups[setup_label] = {
            "source_json": json_path,
            "thresholds": raw.get("thresholds", {}),
            "datasets": per_dataset,
        }

    # Save full JSON
    json_out = os.path.join(args.output_dir, "simulator_summary.json")
    with open(json_out, "w") as f:
        json.dump(setups, f, indent=2)
    print(f"JSON saved: {json_out}")

    # Markdown
    md_out = os.path.join(args.output_dir, "simulator_summary.md")
    render_markdown_table(setups, md_out)
    print(f"Markdown saved: {md_out}")

    # CSV
    csv_out = os.path.join(args.output_dir, "simulator_long.csv")
    render_csv(setups, csv_out)
    print(f"CSV saved: {csv_out}")

    # Plots — per scenario: the per-stream overview (original) plus the
    # per-class breakdown (shows minority-class errors the per-stream view hides)
    for setup_label, setup_data in setups.items():
        fname = f"deployment_overview_{setup_label}.png"
        plot_deployment_overview(
            setup_label, setup_data, os.path.join(args.output_dir, fname)
        )
        print(f"Deployment overview saved: {fname}")

        fname_pc = f"per_class_breakdown_{setup_label}.png"
        plot_per_class_breakdown(
            setup_label, setup_data, os.path.join(args.output_dir, fname_pc)
        )
        print(f"Per-class breakdown saved: {fname_pc}")

    # Console summary
    print(f"\n{'='*100}")
    print("DEPLOYMENT SIMULATION SUMMARY")
    print("="*100)
    for setup_label, setup_data in setups.items():
        print(f"\n{setup_label}:")
        print(f"  {'Dataset':<12} {'Trust':>8} {'Alert':>8} {'TrustAcc':>10} {'Critical':>10}")
        for ds, d in setup_data["datasets"].items():
            print(
                f"  {ds:<12}"
                f" {d['trust_rate']*100:>7.1f}%"
                f" {d['alert_rate']*100:>7.1f}%"
                f" {d['trust_accuracy']*100:>9.2f}%"
                f" {d['critical_error_rate']*100:>9.3f}%"
            )

    print("\nDone.")


if __name__ == "__main__":
    main()
