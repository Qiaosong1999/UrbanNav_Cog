# -*- coding: utf-8 -*-
from pathlib import Path
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
import matplotlib.font_manager as fm

# ===================== Global font: Arial =====================
plt.rcParams["font.family"] = "Arial"
plt.rcParams["font.sans-serif"] = ["Arial"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.weight"] = "bold"
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42

available_fonts = [f.name for f in fm.fontManager.ttflist]

if "Arial" not in available_fonts:
    print("Warning: Arial is unavailable; using the default font.")
    plt.rcParams["font.family"] = "sans-serif"

# ===================== Input and output paths =====================
# Resolve paths from the script location, independent of the working directory.
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[2]
IN_CSV = (PROJECT_ROOT / "data" / "behavior_validation" / "questionnaire_scoring"
          / "wayfinding_questionnaire_scored.csv")
OUT_DIR = PROJECT_ROOT / "figure" / "behavior_validation" / "questionnaire_scoring"

# ===================== Separate plots for the four metrics =====================
# yticks: manually specified y-axis ticks for each plot
# ylim: manually specified y-axis limits for each plot

PLOT_CONFIG = {
    "NO_sum": {
        "label": "NO",
        "ylim": (10, 77),
        "yticks": [10, 20, 30, 40, 50, 60, 70],
        "color": "#DD8452",
        "filename": "wq_NO.png",
        "cutoff": 32
    },

    "DE_sum": {
        "label": "DE",
        "ylim": (3, 21),
        "yticks": [3, 6, 9, 12, 15, 18, 21],
        "color": "#55A868",
        "filename": "wq_DE.png",
        "cutoff": 6
    },

    "SA_sum": {
        "label": "SA",
        "ylim": (8, 56),
        "yticks": [8, 16, 24, 32, 40, 48, 56],
        "color": "#4C72B0",
        "filename": "wq_SA.png",
        "cutoff": 44
    },

    "Composite_score": {
        "label": "Total",
        "ylim": (0, 1),
        "yticks": [0, 0.2, 0.4, 0.6, 0.8, 1.0],
        "color": "#C44E52",
        "filename": "wq_Composite.png",
        "cutoff": None
    }
}

# ===================== Axes =====================
Y_LABEL = "Questionnaire Score"

FIG_SIZE = (4, 6)
DPI = 300

XTICK_FONT_SIZE = 22
YTICK_FONT_SIZE = 22
YLABEL_FONT_SIZE = 22

AXIS_LINEWIDTH = 1.2
TICK_WIDTH = 1.2
XTICK_LENGTH = 7
YTICK_LENGTH = 7

# ===================== Geometry and distribution parameters =====================
OFFSET = 0.14
VIOLIN_WIDTH = 0.30
BOX_WIDTH = 0.26

POINT_SIZE = 16
POINT_ALPHA = 0.55
VIOLIN_ALPHA = 0.26

MAX_W = 0.14
MIN_W = 0.02

WHIS = (5, 95)
Y_JITTER = 0.02

# ===================== Cutoff reference line style =====================
CUTOFF_LINE_COLOR = "#8C8C8C"
CUTOFF_LINE_STYLE = "--"
CUTOFF_LINE_WIDTH = 1.5
# ======================================================


def _make_half_violin(bodies, centers, side="right"):
    for body, c in zip(bodies, centers):
        verts = body.get_paths()[0].vertices

        if side == "right":
            verts[:, 0] = np.maximum(verts[:, 0], c)
        else:
            verts[:, 0] = np.minimum(verts[:, 0], c)


def _kde_density_at_points(samples, points):
    x = np.asarray(samples, dtype=float)
    x = x[np.isfinite(x)]

    n = len(x)

    if n < 2:
        return np.ones_like(points)

    std = np.std(x, ddof=1)
    q75, q25 = np.percentile(x, [75, 25])
    iqr = q75 - q25

    sigma = (
        min(std, iqr / 1.34)
        if std > 0 and iqr > 0
        else max(std, 1.0)
    )

    h = 0.9 * sigma * n ** (-1 / 5)
    h = h if h > 1e-6 else 1.0

    diffs = (points[:, None] - x[None, :]) / h

    dens = (
        np.exp(-0.5 * diffs ** 2).sum(axis=1)
        / (n * h * np.sqrt(2 * np.pi))
    )

    return dens


def _darker(hex_color, factor=0.8):
    h = hex_color.lstrip("#")

    r, g, b = [
        int(h[i:i+2], 16) / 255
        for i in (0, 2, 4)
    ]

    return (
        r * factor,
        g * factor,
        b * factor
    )


def plot_one_metric(
    y,
    label,
    color,
    ylim,
    yticks,
    out_png,
    cutoff=None
):
    fig, ax = plt.subplots(figsize=FIG_SIZE)

    y = np.asarray(y, dtype=float)
    y = y[np.isfinite(y)]

    if len(y) < 2:
        raise ValueError(
            f"{label}: Insufficient valid data for a violin plot."
        )

    position = 1.0

    # ===================== Right half violin =====================
    v = ax.violinplot(
        [y],
        positions=[position + OFFSET],
        widths=VIOLIN_WIDTH,
        showextrema=False
    )

    _make_half_violin(
        v["bodies"],
        [position + OFFSET],
        "right"
    )

    for body in v["bodies"]:
        body.set_facecolor(color)
        body.set_alpha(VIOLIN_ALPHA)
        body.set_edgecolor("none")

    # ===================== Left box plot =====================
    bp = ax.boxplot(
        [y],
        positions=[position - OFFSET],
        widths=BOX_WIDTH,
        patch_artist=True,
        showfliers=False,
        whis=WHIS,
        notch=False
    )

    box = bp["boxes"][0]
    box.set(
        facecolor=color,
        edgecolor=color,
        linewidth=2.0,
        alpha=0.7
    )

    for w in bp["whiskers"]:
        w.set(
            color=color,
            linewidth=2.0
        )

    for c in bp["caps"]:
        c.set(
            color=color,
            linewidth=2.0
        )

    bp["medians"][0].set(
        color="white",
        linewidth=2.4
    )

    # ===================== Scatter points =====================
    rng = np.random.default_rng(0)

    dens = _kde_density_at_points(y, y)

    if dens.max() > 0:
        dens /= dens.max()

    x0 = position + OFFSET

    x = (
        x0
        + rng.random(len(y))
        * (MIN_W + dens * MAX_W)
    )

    # Use smaller vertical jitter for the composite score.
    jitter = (
        Y_JITTER * 0.1
        if label == "Total"
        else Y_JITTER
    )

    y_plot = y + rng.normal(
        0,
        jitter,
        len(y)
    )

    ax.scatter(
        x,
        y_plot,
        s=POINT_SIZE,
        alpha=POINT_ALPHA,
        c=[_darker(color)],
        edgecolors="none",
        zorder=3
    )

    # ===================== White median marker =====================
    ax.scatter(
        position - OFFSET,
        np.median(y),
        s=42,
        c="white",
        edgecolors="none",
        zorder=5
    )

    # ===================== Cutoff reference lines =====================
    # NO = 32
    # DE = 6
    # SA = 44
    # No reference line for the composite score.

    if cutoff is not None:
        ax.axhline(
            y=cutoff,
            color=CUTOFF_LINE_COLOR,
            linestyle=CUTOFF_LINE_STYLE,
            linewidth=CUTOFF_LINE_WIDTH,
            zorder=1
        )

    # ===================== Axes =====================
    ax.set_xticks([position])

    ax.set_xticklabels(
        [label],
        fontsize=XTICK_FONT_SIZE,
        fontweight="bold"
    )

    ax.set_ylabel(
        Y_LABEL,
        fontsize=YLABEL_FONT_SIZE,
        fontweight="bold"
    )

    # ===================== Y-axis limits and manual ticks =====================
    ax.set_ylim(*ylim)
    ax.set_yticks(yticks)

    if label == "Total":
        ax.yaxis.set_major_formatter(
            FormatStrFormatter("%.1f")
        )
    else:
        ax.yaxis.set_major_formatter(
            FormatStrFormatter("%.0f")
        )

    # ===================== Centre the x-axis =====================
    ax.set_xlim(0.45, 1.55)

    # ===================== Fonts =====================
    for tick in ax.get_xticklabels():
        tick.set_fontweight("bold")
        tick.set_fontsize(XTICK_FONT_SIZE)

    for tick in ax.get_yticklabels():
        tick.set_fontweight("normal")
        tick.set_fontsize(YTICK_FONT_SIZE)

    # ===================== Disable background grid =====================
    ax.grid(False)

    # ===================== Retain all four axis spines =====================
    for s in ["left", "bottom", "top", "right"]:
        ax.spines[s].set_visible(True)
        ax.spines[s].set_linewidth(AXIS_LINEWIDTH)

    # ===================== Ticks =====================
    ax.tick_params(
        axis="x",
        width=TICK_WIDTH,
        length=XTICK_LENGTH,
        pad=8
    )

    ax.tick_params(
        axis="y",
        width=TICK_WIDTH,
        length=YTICK_LENGTH,
        pad=8
    )

    # ===================== Save =====================
    plt.tight_layout()

    plt.savefig(
        out_png,
        dpi=DPI,
        bbox_inches="tight",
        facecolor="white",
        edgecolor="none"
    )

    plt.close(fig)

    print(f"[OK] Saved: {out_png}")


# ===================== Main program =====================
def main():

    print("Starting wayfinding questionnaire visualisation...")
    print(f"Input file: {IN_CSV}")
    print(f"Output directory: {OUT_DIR}")

    os.makedirs(OUT_DIR, exist_ok=True)

    df = pd.read_csv(IN_CSV)

    # ===================== Check columns =====================
    missing = [
        col
        for col in PLOT_CONFIG
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns: {missing}\n"
            f"Available columns: {df.columns.tolist()}"
        )

    print("\nDescriptive statistics:")

    # ===================== Generate four separate plots =====================
    for col, config in PLOT_CONFIG.items():

        y = pd.to_numeric(
            df[col],
            errors="coerce"
        ).dropna().to_numpy()

        print(
            f"{col}: "
            f"n={len(y)}, "
            f"mean={np.mean(y):.3f}, "
            f"median={np.median(y):.3f}, "
            f"std={np.std(y, ddof=1):.3f}"
        )

        out_png = os.path.join(
            OUT_DIR,
            config["filename"]
        )

        plot_one_metric(
            y=y,
            label=config["label"],
            color=config["color"],
            ylim=config["ylim"],
            yticks=config["yticks"],
            out_png=out_png,
            cutoff=config["cutoff"]
        )

    print("\n[DONE] All four plots have been generated.")


if __name__ == "__main__":
    main()
