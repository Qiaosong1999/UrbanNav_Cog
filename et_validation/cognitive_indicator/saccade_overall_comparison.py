
# -*- coding: utf-8 -*-
"""
Paired overall statistical test (Friedman) + clean boxplot (no stars)
for Task1~Task6 saccade-related metrics.

Input:
  METRIC_ROOT/<task>/saccade_metrics_subject_task_level.csv

Output:
  OUT_DIR/
    - <metric>_friedman_overall.txt
    - <metric>_boxplot_subject_level.png

Updates:
- Add BOX_GAP to control spacing between boxes
- Add XTICK_ROTATION to control clockwise x-label rotation
- Add PAD_SIZE to control vertical distance from x-axis
- Add XTICK_X_OFFSET to control horizontal label offset
- Align the left starting point of each x-label with its tick
- Set global font to Arial
"""

import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.transforms import ScaledTranslation
from scipy import stats


# ===================== Set the global font to Arial =====================
plt.rcParams['font.family'] = 'Arial'
plt.rcParams['font.sans-serif'] = ['Arial']
plt.rcParams['axes.unicode_minus'] = False

# Check Arial availability and fall back to the system font
import matplotlib.font_manager as fm

available_fonts = [f.name for f in fm.fontManager.ttflist]

if 'Arial' not in available_fonts:
    print("Warning: Arial is unavailable; using the default font")
    plt.rcParams['font.family'] = 'sans-serif'
# ==============================================================


# ===================== Paths and configuration =====================

PROJECT_ROOT = Path(__file__).resolve().parents[3]
METRIC_ROOT = PROJECT_ROOT / "data" / "et_validation" / "metrics_extraction" / "saccade_metrics"
RESULT_DIR = PROJECT_ROOT / "data" / "et_validation" / "cognitive_indicator" / "saccade_indicator" / "overall"
FIGURE_DIR = PROJECT_ROOT / "figure" / "et_validation" / "cognitive_indicator" / "saccade_indicator"

TASKS = ["task1", "task2", "task3", "task4", "task5", "task6"]

# Subject-task-level summary filename
SUBTASK_FILENAME = "saccade_metrics_subject_task_level.csv"

# Metric columns and y-axis labels
METRICS = {
    "MSD_ms": "Saccade Duration (ms)",
    "MSA":    "Saccade Amplitude (°)",
    "MSS":    "Saccade Speed (°/s)",
}

# ===== Figure output =====
DPI = 300
FIG_SIZE = (8, 6)
WHIS = (5, 95)

# ===== Box spacing =====
BOX_GAP = 0.8

# ===== Clockwise x-axis label rotation =====
XTICK_ROTATION = 20

# ===== Vertical distance between x-axis labels and axis =====
PAD_SIZE = 3

# ===== Horizontal x-axis label offset =====
# Negative values move labels left
# Positive values move labels right
# Unit: points
XTICK_X_OFFSET = -20

# Boxplot colours
PALETTE = {
    "task1": "#4C72B0",
    "task2": "#DD8452",
    "task3": "#55A868",
    "task4": "#C44E52",
    "task5": "#8172B2",
    "task6": "#937860",
}

# Font and axis styles
XTICK_FONT_SIZE  = 28
YTICK_FONT_SIZE  = 28
YLABEL_FONT_SIZE = 28

AXIS_LINEWIDTH = 1.2
TICK_WIDTH     = 1.2
XTICK_LENGTH   = 8
YTICK_LENGTH   = 6

# Task display labels
TASK_DISPLAY = {
    "task1": "Task1",
    "task2": "Task2",
    "task3": "Task3",
    "task4": "Task4",
    "task5": "Task5",
    "task6": "Task6",
}

XTICK_LABELS = [TASK_DISPLAY[t] for t in TASKS]

# =======================================================


def load_all_tasks():
    """Load and concat subject-task-level CSVs for all tasks."""

    dfs = []

    for t in TASKS:

        p = os.path.join(
            METRIC_ROOT,
            t,
            SUBTASK_FILENAME
        )

        if not os.path.exists(p):
            raise FileNotFoundError(f"Missing file: {p}")

        df = pd.read_csv(p)

        if "task" not in df.columns:
            df["task"] = t

        df["task"] = df["task"].astype(str).str.lower()
        df["subject_id"] = df["subject_id"].astype(str)

        dfs.append(df)

    all_df = pd.concat(dfs, ignore_index=True)
    all_df = all_df[all_df["task"].isin(TASKS)].copy()

    return all_df


def make_wide_table(df_long: pd.DataFrame, metric: str) -> pd.DataFrame:
    """
    Build subject x task wide table for a metric.
    Rows with any missing task value will be dropped for Friedman.
    """

    df = df_long[["subject_id", "task", metric]].copy()

    df[metric] = pd.to_numeric(
        df[metric],
        errors="coerce"
    )

    df = df.dropna(subset=[metric])

    df_wide = df.pivot(
        index="subject_id",
        columns="task",
        values=metric
    )

    df_wide = df_wide.reindex(columns=TASKS)

    return df_wide


def friedman_overall(df_wide: pd.DataFrame):
    """Run Friedman test on complete cases."""

    df_pair = df_wide.dropna(axis=0, how="any")
    n = df_pair.shape[0]

    if n < 3:
        return np.nan, np.nan, n

    arrays = [
        df_pair[t].values
        for t in TASKS
    ]

    chi2, p = stats.friedmanchisquare(*arrays)

    return float(chi2), float(p), n


def plot_clean_box(ylabel: str, df_wide: pd.DataFrame, out_png: str):
    """
    Clean boxplot using subject-level values per task.
    No significance brackets/stars.
    """

    data_list = []
    ns = []

    for t in TASKS:

        v = df_wide[t].dropna().values.astype(float)
        v = v[np.isfinite(v)]

        data_list.append(v)
        ns.append(len(v))

    fig, ax = plt.subplots(figsize=FIG_SIZE)

    # ===== Boxplot positions and spacing =====
    pos = np.arange(len(TASKS)) * BOX_GAP + 1

    bp = ax.boxplot(
        data_list,
        positions=pos,
        widths=0.55,
        patch_artist=True,
        showfliers=False,
        whis=WHIS,
        notch=False
    )

    # ===== Boxplot style =====
    for i, t in enumerate(TASKS):

        color = PALETTE.get(t, "#4C72B0")

        bp["boxes"][i].set(
            facecolor=color,
            edgecolor=color,
            linewidth=2.0,
            alpha=0.7
        )

        for w in bp["whiskers"][2*i:2*i+2]:
            w.set(color=color, linewidth=2.0)

        for c in bp["caps"][2*i:2*i+2]:
            c.set(color=color, linewidth=2.0)

        bp["medians"][i].set(
            color="white",
            linewidth=2.4
        )

    # ===== X-axis tick positions =====
    ax.set_xticks(pos)

    # ===== X-axis labels: align left edge with tick =====
    ax.set_xticklabels(
        XTICK_LABELS,
        fontsize=XTICK_FONT_SIZE,
        fontname="Arial",
        fontweight="bold",
        rotation=-XTICK_ROTATION,
        rotation_mode="anchor",
        ha="left",
        va="top"
    )

    # ===== Y-axis label =====
    ax.set_ylabel(
        ylabel,
        fontsize=YLABEL_FONT_SIZE,
        fontname="Arial",
        fontweight="bold"
    )

    # ===== X-axis tick settings =====
    ax.tick_params(
        axis="x",
        width=TICK_WIDTH,
        length=XTICK_LENGTH,
        labelsize=XTICK_FONT_SIZE,
        pad=PAD_SIZE
    )

    # ===== Y-axis tick settings =====
    ax.tick_params(
        axis="y",
        width=TICK_WIDTH,
        length=YTICK_LENGTH,
        labelsize=YTICK_FONT_SIZE,
        pad=6
    )

    # ===== X-axis label font, rotation and horizontal offset =====
    for label in ax.get_xticklabels():

        label.set_fontname("Arial")
        label.set_fontweight("bold")
        label.set_fontsize(XTICK_FONT_SIZE)

        label.set_rotation(-XTICK_ROTATION)
        label.set_rotation_mode("anchor")

        # Align the left edge with the tick
        label.set_ha("left")
        label.set_va("top")

        # Horizontal offset in points
        offset_transform = ScaledTranslation(
            XTICK_X_OFFSET / 72.0,
            0,
            fig.dpi_scale_trans
        )

        label.set_transform(
            label.get_transform() + offset_transform
        )

    # ===== Y-axis tick labels =====
    for label in ax.get_yticklabels():

        label.set_fontname("Arial")
        label.set_fontweight("normal")
        label.set_fontsize(YTICK_FONT_SIZE)

    # ===== Grid =====
    ax.grid(
        True,
        axis="y",
        alpha=0.18
    )

    ax.set_axisbelow(True)

    # ===== Axis spines =====
    for s in ["left", "bottom"]:
        ax.spines[s].set_linewidth(AXIS_LINEWIDTH)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # ===== Automatic layout =====
    plt.tight_layout()

    # ===== Save figure =====
    fig.savefig(
        out_png,
        dpi=DPI,
        bbox_inches="tight",
        facecolor="white"
    )

    plt.close(fig)

    return ns


def format_p(p):

    if not np.isfinite(p):
        return "NA"

    if p < 1e-16:
        return "< 1e-16"

    if p < 0.001:
        return "< 0.001"

    return f"= {p:.4f}"


def main():

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    print("========== Friedman (paired) + clean boxplot (Saccade) ==========")

    print(f"[INFO] METRIC_ROOT     : {METRIC_ROOT}")
    print(f"[INFO] RESULT_DIR      : {RESULT_DIR}")
    print(f"[INFO] FIGURE_DIR      : {FIGURE_DIR}")
    print(f"[INFO] TASKS           : {TASKS}")
    print(f"[INFO] BOX_GAP         : {BOX_GAP}")
    print(f"[INFO] XTICK_ROTATION  : {XTICK_ROTATION}° clockwise")
    print(f"[INFO] PAD_SIZE        : {PAD_SIZE}")
    print(f"[INFO] XTICK_X_OFFSET  : {XTICK_X_OFFSET} points")
    print(f"[INFO] Font family       : {plt.rcParams['font.family']}")

    df_all = load_all_tasks()

    print(
        f"[INFO] Loaded rows: {len(df_all)} | "
        f"subjects={df_all['subject_id'].nunique()}"
    )

    for metric, ylabel in METRICS.items():

        print(f"\n========== Metric: {metric} ==========")

        df_wide = make_wide_table(df_all, metric)

        # ===== Friedman overall test =====
        chi2, p, n = friedman_overall(df_wide)

        p_str = format_p(p)

        print(
            f"[FRIEDMAN] chi2={chi2:.4f}, "
            f"p{p_str}, n_complete={n}"
        )

        # ===== Plot =====
        out_png = FIGURE_DIR / f"{metric}_boxplot_subject_level.png"

        ns = plot_clean_box(
            ylabel,
            df_wide,
            out_png
        )

        print(f"[OK] Saved plot: {out_png}")

        # ===== Save statistics =====
        out_txt = RESULT_DIR / f"{metric}_friedman_overall.txt"

        with open(out_txt, "w", encoding="utf-8") as f:

            f.write(f"Metric: {metric}\n")
            f.write("Design: within-subject (paired)\n")
            f.write("Overall test: Friedman\n")

            f.write(f"chi2(df=5) = {chi2:.6f}\n")
            f.write(f"p {p_str}\n")

            f.write(f"n_complete_subjects = {n}\n")

            f.write(
                f"n_per_task_for_plot = "
                f"{dict(zip(XTICK_LABELS, ns))}\n"
            )

            f.write(f"BOX_GAP = {BOX_GAP}\n")
            f.write(
                f"XTICK_ROTATION = "
                f"{XTICK_ROTATION} degrees clockwise\n"
            )
            f.write(f"PAD_SIZE = {PAD_SIZE}\n")
            f.write(f"XTICK_X_OFFSET = {XTICK_X_OFFSET} points\n")

            f.write(
                f"Font: Arial "
                f"{'✓' if 'Arial' in available_fonts else '✗'}\n"
            )

        print(f"[OK] Saved stats: {out_txt}")

    print("\n========== DONE ==========")

    print(
        f"Font status: Arial "
        f"{'available' if 'Arial' in available_fonts else 'unavailable; using default font'}"
    )


if __name__ == "__main__":
    main()
