r"""
Overlay real (d_b, d_s) data onto the monitor-region schematic.

Reproduces the aesthetic of the idealised schematic (five pastel zones split by
the two per-cluster thresholds) but on the REAL distance scale, then overlays
the actual per-sample Mahalanobis distances of one detector on one dataset.

Intended figure: FF_MHFA trained on ASVspoof2019, evaluated on ASVspoof5 — the
bona-fide cloud drifts right across tau_b (out of the known-bona-fide zone),
which is the story the drift monitor is meant to catch.

Input comes from per_cluster_classification.py --export_csv:
    dist_<label>.csv      columns: d_b, d_s, label   (0=bonafide, 1=spoof)
    dist_thresholds.json  {"thresh_bonafide": ..., "thresh_spoof": ...}

Usage:
    python plot_monitor_overlay.py \
        --csv        dist_ASVspoof5.csv \
        --thresholds dist_thresholds.json \
        --csv_indomain dist_2019eval.csv \        # optional: ghost + drift arrow
        --out        monitor_overlay_MHFA2019_AS5.pdf
"""

import argparse
import json

import matplotlib
matplotlib.use("Agg")  # headless — safe for batch runs on the cluster
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from scipy.stats import gaussian_kde

# Palette matching the monitor-region schematic used in the paper.
COLORS = {
    "known_bona_fide": "#8BCB88",       # muted green
    "known_spoof": "#D77A7A",           # muted red
    "novel_bona_fide_like": "#D8E8B5",  # pale green-yellow
    "novel_spoof_like": "#F0B6A8",      # pale red-orange
    "borderline": "#F2C94C",            # amber warning
}

# Data-point colours (cool = bonafide, warm = spoof)
BONA_PT = "#3B6FB0"
SPOOF_PT = "#B23B3B"
GHOST = "#148F77"       # in-domain bonafide ghost contour (dashed)
GHOST_SPOOF = "#7A2626"  # in-domain spoof ghost contour (dashed)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Overlay real (d_b, d_s) on the monitor schematic.")
    p.add_argument("--csv", required=True, help="dist_<label>.csv (the main dataset, e.g. AS5).")
    p.add_argument("--thresholds", default=None, help="dist_thresholds.json.")
    p.add_argument("--thresh_b", type=float, default=None, help="Override tau_b directly.")
    p.add_argument("--thresh_s", type=float, default=None, help="Override tau_s directly.")
    p.add_argument("--csv_indomain", default=None,
                   help="Optional dist_<label>.csv of the IN-DOMAIN set (e.g. 2019eval); "
                        "its bonafide cloud is drawn as a dashed ghost + a drift arrow.")
    p.add_argument("--axis_percentile", type=float, default=99.9,
                   help="Cap each axis at this percentile of its distances (default 99.9) "
                        "so almost all points stay in frame.")
    p.add_argument("--region_alpha", type=float, default=0.35,
                   help="Opacity of the pastel region shading (softened so points read).")
    p.add_argument("--no_contours", action="store_true",
                   help="Do not draw KDE density contours (scatter + zones only).")
    p.add_argument("--ghost_spoof", action="store_true",
                   help="Also draw the in-domain SPOOF cloud as a dashed ghost contour "
                        "(from --csv_indomain, label==1).")
    p.add_argument("--out", default="monitor_overlay.pdf")
    return p.parse_args()


def load_csv(path: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load dist_<label>.csv -> (d_b, d_s, label)."""
    data = np.loadtxt(path, delimiter=",", skiprows=1)
    return data[:, 0], data[:, 1], data[:, 2].astype(int)


def resolve_thresholds(args: argparse.Namespace) -> tuple[float, float]:
    """Thresholds from the sidecar json, or from explicit CLI overrides."""
    if args.thresh_b is not None and args.thresh_s is not None:
        return args.thresh_b, args.thresh_s
    if args.thresholds is None:
        raise SystemExit("Provide --thresholds JSON or both --thresh_b/--thresh_s.")
    with open(args.thresholds) as f:
        t = json.load(f)
    return float(t["thresh_bonafide"]), float(t["thresh_spoof"])


def draw_regions(ax, tau_b: float, tau_s: float, xmax: float, ymax: float, alpha: float) -> None:
    """Draw the five monitor zones at the real thresholds and axis scale."""
    # Borderline — close to both references
    ax.add_patch(plt.Rectangle((0, 0), tau_b, tau_s,
                               facecolor=COLORS["borderline"], edgecolor="none", alpha=alpha))
    # Known bona fide — close to bonafide ref, far from spoof ref
    ax.add_patch(plt.Rectangle((0, tau_s), tau_b, ymax - tau_s,
                               facecolor=COLORS["known_bona_fide"], edgecolor="none", alpha=alpha))
    # Known spoof — far from bonafide ref, close to spoof ref
    ax.add_patch(plt.Rectangle((tau_b, 0), xmax - tau_b, tau_s,
                               facecolor=COLORS["known_spoof"], edgecolor="none", alpha=alpha))

    # Novel — far from both, blended along the d_b = d_s diagonal
    c_bf = np.array(to_rgb(COLORS["novel_bona_fide_like"]))
    c_sp = np.array(to_rgb(COLORS["novel_spoof_like"]))
    n = 300
    xs = np.linspace(tau_b, xmax, n)
    ys = np.linspace(tau_s, ymax, n)
    X, Y = np.meshgrid(xs, ys)
    # Weight by which reference is closer, in absolute distance units
    t = np.clip(0.5 * (1 + (Y - X) / max(xmax, ymax)), 0, 1)  # 1 -> bonafide-like
    img = (1 - t)[..., None] * c_sp + t[..., None] * c_bf
    ax.imshow(img, extent=[tau_b, xmax, tau_s, ymax], origin="lower",
              aspect="auto", zorder=0, alpha=alpha)


def kde_contour(ax, x: np.ndarray, y: np.ndarray, color: str, grid_lim,
                linestyle: str = "solid", max_points: int = 5000) -> None:
    """Single 95%-mass iso-density contour for a cloud (subsampled for speed)."""
    if len(x) < 20:
        return
    if len(x) > max_points:
        idx = np.random.default_rng(0).choice(len(x), max_points, replace=False)
        x, y = x[idx], y[idx]
    try:
        kde = gaussian_kde(np.vstack([x, y]))
    except np.linalg.LinAlgError:
        return
    (x0, x1), (y0, y1) = grid_lim
    gx, gy = np.mgrid[x0:x1:120j, y0:y1:120j]
    dens = kde(np.vstack([gx.ravel(), gy.ravel()])).reshape(gx.shape)
    level = float(np.percentile(kde(np.vstack([x, y])), 5))
    if not np.isfinite(level) or level <= 0:
        return
    ax.contour(gx, gy, dens, levels=[level], colors=color, linewidths=2.2,
               linestyles=linestyle, zorder=5)


def main() -> None:
    args = parse_args()
    tau_b, tau_s = resolve_thresholds(args)

    d_b, d_s, labels = load_csv(args.csv)
    bona = labels == 0
    spoof = labels == 1

    # Independent per-axis caps — d_b and d_s live on very different scales.
    # Extra headroom so the clouds are not clipped at the top / right edges.
    xmax = max(float(np.percentile(d_b, args.axis_percentile)), tau_b) * 1.08
    ymax = max(float(np.percentile(d_s, args.axis_percentile)), tau_s) * 1.10

    fig, ax = plt.subplots(figsize=(7.2, 5.4))
    draw_regions(ax, tau_b, tau_s, xmax, ymax, args.region_alpha)

    # Threshold lines
    ax.axvline(tau_b, color="black", linestyle="--", linewidth=1.4)
    ax.axhline(tau_s, color="black", linestyle="--", linewidth=1.4)

    # Real data — spoof first (denser), bonafide on top so its drift stays visible
    ax.scatter(d_b[spoof], d_s[spoof], s=4, alpha=0.06, color=SPOOF_PT,
               edgecolors="none", zorder=3)
    ax.scatter(d_b[bona], d_s[bona], s=4, alpha=0.10, color=BONA_PT,
               edgecolors="none", zorder=4)

    grid_lim = ((0.0, xmax), (0.0, ymax))
    if not args.no_contours:
        kde_contour(ax, d_b[spoof], d_s[spoof], GHOST_SPOOF, grid_lim)
        kde_contour(ax, d_b[bona], d_s[bona], "#1F4E86", grid_lim)

    # Optional: in-domain ghost contours (where the in-domain clouds sit before
    # drift). These are the reference overlay and are kept even with
    # --no_contours (which only drops the main cloud contours). Drop --csv_indomain
    # for a fully clean scatter.
    has_indomain = bool(args.csv_indomain)
    draw_ghost_bona = has_indomain
    draw_ghost_spoof = has_indomain and args.ghost_spoof
    if draw_ghost_bona or draw_ghost_spoof:
        idb, ids, ilab = load_csv(args.csv_indomain)
        if draw_ghost_bona:
            kde_contour(ax, idb[ilab == 0], ids[ilab == 0], GHOST, grid_lim, linestyle="dashed")
        if draw_ghost_spoof:
            kde_contour(ax, idb[ilab == 1], ids[ilab == 1], GHOST_SPOOF, grid_lim, linestyle="dashed")

    # Region labels — black text like the original schematic, no background box
    # (only the tau markers keep theirs). "known" labels sit in the uncluttered
    # corner of their zone; the novel zone is named once ("Novel") with its two
    # sides labelled "bona-fide-like" and "spoof-like".
    lbl = dict(ha="center", va="center", color="black")
    ax.text(tau_b * 0.5, tau_s + (ymax - tau_s) * 0.22, "known\nbona fide", fontsize=11, **lbl)
    ax.text(tau_b * 0.5, tau_s * 0.5, "borderline", fontsize=9, **lbl)
    ax.text(tau_b + (xmax - tau_b) * 0.14, tau_s * 0.42, "known spoof", fontsize=11, **lbl)
    ax.text(tau_b + (xmax - tau_b) * 0.55, tau_s + (ymax - tau_s) * 0.6, "Novel",
            fontsize=13, fontweight="bold", **lbl)
    ax.text(tau_b + (xmax - tau_b) * 0.18, ymax * 0.93, "bona-fide-like", fontsize=11, **lbl)
    ax.text(tau_b + (xmax - tau_b) * 0.72, tau_s + (ymax - tau_s) * 0.18, "spoof-like",
            fontsize=11, **lbl)

    # Threshold markers — just the symbols (this is an illustrative figure, the
    # absolute distance values are not meaningful).
    box = dict(facecolor="white", edgecolor="none", alpha=0.8, pad=1.5)
    ax.text(tau_b + 0.012 * xmax, 0.015 * ymax, r"$\tau_b$",
            ha="left", va="bottom", fontsize=12, bbox=box)
    ax.text(0.012 * xmax, tau_s + 0.012 * ymax, r"$\tau_s$",
            ha="left", va="bottom", fontsize=12, bbox=box)

    ax.set_xlabel(r"$d_b$ (Mahalanobis distance from bona-fide reference)", fontsize=12)
    ax.set_ylabel(r"$d_s$ (Mahalanobis distance from spoof reference)", fontsize=12)
    ax.set_xlim(0, xmax)
    ax.set_ylim(0, ymax)
    # Illustrative figure: drop the numbered ticks and the frame entirely.
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)

    # Legend below the plot (horizontal). Fully opaque swatches so the two
    # classes are distinguishable (the in-plot points are deliberately faint).
    handles = [
        Line2D([0], [0], marker="o", linestyle="none", markerfacecolor=BONA_PT,
               markeredgecolor="none", markersize=9, label="bona fide"),
        Line2D([0], [0], marker="o", linestyle="none", markerfacecolor=SPOOF_PT,
               markeredgecolor="none", markersize=9, label="spoof"),
    ]
    if draw_ghost_bona:
        handles.append(Line2D([0], [0], color=GHOST, linestyle="--", linewidth=2.2,
                              label="in-domain bona fide"))
    if draw_ghost_spoof:
        handles.append(Line2D([0], [0], color=GHOST_SPOOF, linestyle="--", linewidth=2.2,
                              label="in-domain spoof"))
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.08),
              ncol=len(handles), fontsize=11, frameon=False)

    plt.tight_layout()
    plt.savefig(args.out, bbox_inches="tight")
    png = args.out.rsplit(".", 1)[0] + ".png"
    plt.savefig(png, dpi=300, bbox_inches="tight")
    print(f"Saved: {args.out} and {png}")


if __name__ == "__main__":
    main()
