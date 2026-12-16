# -*- coding: utf-8 -*-
"""Plot eye-tracking and EEG data quality distributions.

Input:
    UrbanNav_Cog/questionnaire/participant_detail.csv

Outputs:
    figure/behavior_validation/data_quality/
        et_tracking_ratio_distribution.png
        et_validation_deviation_distribution.png
        eeg_epoch_retention_distribution.png
        eeg_ic_rejection_ratio_distribution.png

Descriptive statistics are printed to the console. No intermediate data
files are generated. All documented paths are relative to the repository root.
"""
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from matplotlib.ticker import (
    MultipleLocator,
    MaxNLocator,
    FixedLocator,
    NullFormatter,
    AutoMinorLocator
)

# ==================================================
# 1. Paths and configuration
# ==================================================
# Resolve paths from the script location, independent of the working directory.
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[2]

CSV_PATH = PROJECT_ROOT / "UrbanNav_Cog" / "questionnaire" / "participant_detail.csv"
OUT_DIR = PROJECT_ROOT / "figure" / "behavior_validation" / "data_quality"

OUT_DIR.mkdir(parents=True, exist_ok=True)

OUT_ET_RATIO = OUT_DIR / "et_tracking_ratio_distribution.png"
OUT_EEG = OUT_DIR / "eeg_epoch_retention_distribution.png"
OUT_EEG_IC = OUT_DIR / "eeg_ic_rejection_ratio_distribution.png"
OUT_ET_VALID = OUT_DIR / "et_validation_deviation_distribution.png"


# ==================================================
# 2. Plotting parameters
# ==================================================

# -------------------------
# Figure dimensions
# -------------------------
FIG_WIDTH = 6.5
FIG_HEIGHT = 5.5
DPI = 300

FIG_BACKGROUND = "white"
AX_BACKGROUND = "white"

# -------------------------
# Font configuration
# -------------------------
FONT_FAMILY = "Arial"

# X- and Y-axis labels
XLABEL_FONTSIZE = 28
YLABEL_FONTSIZE = 28

XLABEL_FONTWEIGHT = "bold"
YLABEL_FONTWEIGHT = "bold"

XLABEL_PAD = 5
YLABEL_PAD = 5

# -------------------------
# Tick labels
# -------------------------
XTICK_FONTSIZE = 28
YTICK_FONTSIZE = 28

XTICK_FONTWEIGHT = "normal"
YTICK_FONTWEIGHT = "normal"

XTICK_ROTATION = 0
YTICK_ROTATION = 0

XTICK_PAD = 6
YTICK_PAD = 6

# -------------------------
# X-axis tick label interval
# -------------------------
# 1: Label every bin boundary.
# 2: Label every second bin boundary.
# 3: Label every third bin boundary.

XTICK_LABEL_INTERVAL = 2

# -------------------------
# Y-axis tick count
# -------------------------

# Approximate number of major ticks.
YTICK_TARGET_COUNT = 5

# Number of subdivisions between adjacent major ticks.
# 2: One minor tick.
# 3: Two minor ticks.
# 4: Three minor ticks.

YTICK_MINOR_SUBDIVISIONS = 2

# -------------------------
# Tick marks
# -------------------------
TICK_DIRECTION = "out"   # "out", "in", "inout"

# X-axis major ticks
XTICK_LENGTH = 5
XTICK_WIDTH = 1.2

# X-axis minor ticks
XTICK_MINOR_LENGTH = 4
XTICK_MINOR_WIDTH = 1.2

# Y-axis major ticks
YTICK_LENGTH = 5
YTICK_WIDTH = 1.2

# Y-axis minor ticks
YTICK_MINOR_LENGTH = 4
YTICK_MINOR_WIDTH = 1.2

TICK_COLOR = "black"

# Show ticks on the top and right spines.
TOP_TICKS = False
RIGHT_TICKS = False

# -------------------------
# Axis spines
# -------------------------
SPINE_COLOR = "black"

SPINE_LEFT_WIDTH = 1.2
SPINE_RIGHT_WIDTH = 1.2
SPINE_TOP_WIDTH = 1.2
SPINE_BOTTOM_WIDTH = 1.2

# -------------------------
# Grid lines
# -------------------------
SHOW_GRID = False

GRID_ALPHA = 0.15
GRID_LINEWIDTH = 0.8
GRID_LINESTYLE = "-"

# -------------------------
# Step distribution lines
# -------------------------
ET_RATIO_LINEWIDTH = 2.5
EEG_LINEWIDTH = 2.5

ET_MEAN_LINEWIDTH = 2.5
ET_MAX_LINEWIDTH = 2.5

ET_RATIO_LINESTYLE = "-"
EEG_LINESTYLE = "-"

ET_MEAN_LINESTYLE = "-"
ET_MAX_LINESTYLE = "--"

# -------------------------
# Fill opacity
# -------------------------
ET_RATIO_ALPHA = 0.20
EEG_ALPHA = 0.20

ET_MEAN_ALPHA = 0.23
ET_MAX_ALPHA = 0.15

# -------------------------
# Legend
# -------------------------
LEGEND_FONTSIZE = 22
LEGEND_FONTWEIGHT = "normal"

LEGEND_LOCATION = "upper right"
LEGEND_FRAME = False

LEGEND_HANDLELENGTH = 2.5
LEGEND_HANDLETEXTPAD = 0.8

LEGEND_LABELSPACING = 0.5
LEGEND_BORDERPAD = 0.3
LEGEND_BORDERAXESPAD = 0.3

LEGEND_NCOL = 1

# -------------------------
# Figure export
# -------------------------
SAVE_PAD_INCHES = 0.08
SAVE_TRANSPARENT = False

# Display figures interactively.
SHOW_FIGURE = False

# -------------------------
# Y-axis limits
# None enables automatic limits.
# -------------------------
ET_RATIO_YLIM = (0, 100)
EEG_YLIM = (0, 100)
EEG_IC_YLIM = (0, 100)
ET_VALID_YLIM = (0, 100)

Y_HEADROOM = 1.15

# -------------------------
# Y-axis major tick interval
# None enables automatic tick spacing.
# -------------------------
ET_RATIO_YTICK_STEP = 20
EEG_YTICK_STEP = 20
EEG_IC_YTICK_STEP = 20
ET_VALID_YTICK_STEP = 20

# -------------------------
# Default Y-axis label
# -------------------------
Y_AXIS_LABEL = "Percentage of sessions (%)"


# ==================================================
# 3. Colour palette
# ==================================================

# Eye-tracking: blue shades.
COLOR_ET_RATIO = "#3E7CB1"

COLOR_ET_MEAN = "#649CC5"
COLOR_ET_MAX = "#234F78"

# EEG: orange.
COLOR_EEG = "#E58B3A"


# ==================================================
# 4. Bin boundaries
# ==================================================

# ET and EEG ratios: 10 percentage points per bin.
RATIO_BINS = np.arange(0, 101, 10)

# Calibration validation: 0.1 degrees per bin.
DEV_BINS = np.arange(10) / 10


# ==================================================
# 5. Global plotting configuration
# ==================================================
plt.rcParams.update({
    "font.family": FONT_FAMILY,
    "figure.facecolor": FIG_BACKGROUND,
    "axes.facecolor": AX_BACKGROUND,
    "axes.unicode_minus": False,
    "savefig.dpi": DPI
})


# ==================================================
# 6. Load participant metadata
# ==================================================
df = pd.read_csv(CSV_PATH)

et_ratio_cols = [
    "ET_tracking_ratio_session1",
    "ET_tracking_ratio_session2",
    "ET_tracking_ratio_session3"
]

et_valid_cols = [
    "ET_calibration_validation_error_session1",
    "ET_calibration_validation_error_session2",
    "ET_calibration_validation_error_session3"
]

eeg_col = "EEG_epoch_retain_rate"
eeg_ic_col = "EEG_rejection_ratio"
eeg_removed_ic_col = "EEG_removedICs"


# ==================================================
# 7. Clean percentage values
# ==================================================
def clean_percentage(series):

    s = series.astype(str).str.strip()

    s = s.str.replace("%", "", regex=False)

    s = pd.to_numeric(s, errors="coerce").dropna()

    # Exclude out-of-range values without modifying the source data.
    s = s[s.between(0, 100)]

    return s


# ==================================================
# 8. Parse mean (maximum) values
# ==================================================
def parse_mean_max_cell(value):

    if pd.isna(value):
        return np.nan, np.nan

    pattern = (
        r"^\s*(\d*\.?\d+)"
        r"\s*\(\s*(\d*\.?\d+)\s*\)\s*$"
    )

    match = re.match(pattern, str(value))

    if match:
        return float(match.group(1)), float(match.group(2))

    return np.nan, np.nan


# ==================================================
# 9. Extract ET tracking ratios
# Session-level
# ==================================================

# Combine all sessions into a single series.
# Each valid session contributes one observation.
et_ratio_values = pd.concat(
    [df[col] for col in et_ratio_cols],
    ignore_index=True
)

et_ratio_values = clean_percentage(et_ratio_values)


# ==================================================
# 10. Extract EEG epoch retention rates
# Session-level
# ==================================================

# Each participant contributes one EEG retention-rate record.
# The existing analysis treats each row as one EEG session.
eeg_values = clean_percentage(df[eeg_col])

# Participant-level IC rejection ratios; repeated recordings have already
# been averaged in participant_detail.csv. Values are percentages (0-100).
eeg_ic_values = clean_percentage(df[eeg_ic_col])
eeg_removed_ic_values = pd.to_numeric(df[eeg_removed_ic_col], errors="coerce").dropna()


# ==================================================
# 11. Extract calibration validation errors
# ==================================================
mean_df = pd.DataFrame(index=df.index)
max_df = pd.DataFrame(index=df.index)

for i, col in enumerate(et_valid_cols, start=1):

    parsed = df[col].apply(parse_mean_max_cell)

    mean_df[f"Session{i}"] = parsed.apply(
        lambda x: x[0]
    )

    max_df[f"Session{i}"] = parsed.apply(
        lambda x: x[1]
    )


# ==================================================
# 12. Extract session-level calibration errors
# Session-level
# ==================================================

# Each valid session contributes one mean deviation.
# Do not average across sessions within participants.
et_mean_values = (
    mean_df.stack()
    .dropna()
    .reset_index(drop=True)
)

# Each valid session contributes one maximum deviation.
# Do not select a single maximum across participant sessions.
et_max_values = (
    max_df.stack()
    .dropna()
    .reset_index(drop=True)
)

# Check that mean and maximum deviations cover the same sessions.
if not mean_df.notna().equals(max_df.notna()):
    raise ValueError(
        "Mean and maximum deviations cover different sessions. Check the source data."
    )


# ==================================================
# 13. Calculate binned percentages
# ==================================================
def get_binned_percent(values, bins):

    values = np.asarray(values, dtype=float)

    values = values[np.isfinite(values)]

    if len(values) == 0:
        raise ValueError("No valid data available for plotting.")

    # Avoid bin-edge classification errors caused by floating-point precision.
    values = np.round(values, 10)
    bins = np.round(bins, 10)

    # The final bin includes its right endpoint.
    counts, _ = np.histogram(values, bins=bins)

    if counts.sum() != len(values):
        raise ValueError("Some observations fall outside the configured bin range.")

    # Use the number of valid observations for the current metric as the denominator.
    percent = counts / len(values) * 100

    return counts, percent


# ==================================================
# 14. Configure axis styling
# ==================================================
def set_axis_style(
    ax,
    bins,
    xlabel,
    ylabel,
    ylim=None,
    ytick_step=None
):

    # -------------------------
    # X-axis limits
    # -------------------------
    bins = np.asarray(bins)

    ax.set_xlim(bins[0], bins[-1])

    # -------------------------
    # X-axis major and minor ticks
    # Retain all bin boundaries.
    # -------------------------
    major_mask = (
        np.arange(len(bins)) % XTICK_LABEL_INTERVAL == 0
    )

    major_ticks = bins[major_mask]
    minor_ticks = bins[~major_mask]

    # X-axis major ticks: display numerical labels.
    ax.xaxis.set_major_locator(
        FixedLocator(major_ticks)
    )

    # X-axis minor ticks: display tick marks only.
    ax.xaxis.set_minor_locator(
        FixedLocator(minor_ticks)
    )

    ax.xaxis.set_minor_formatter(
        NullFormatter()
    )

    # -------------------------
    # Y-axis limits
    # -------------------------
    if ylim is not None:

        ax.set_ylim(*ylim)

    else:

        ax.set_ylim(bottom=0)

    # -------------------------
    # Y-axis major ticks
    # -------------------------
    if ytick_step is not None:

        # Set a fixed tick interval.
        ax.yaxis.set_major_locator(
            MultipleLocator(ytick_step)
        )

    else:

        # Automatically target approximately five major ticks.
        ax.yaxis.set_major_locator(
            MaxNLocator(
                nbins=YTICK_TARGET_COUNT - 1,
                integer=True,
                steps=[1, 2, 2.5, 5, 10],
                min_n_ticks=4
            )
        )

    # -------------------------
    # Y-axis minor ticks
    # Insert minor ticks between adjacent major ticks.
    # -------------------------
    ax.yaxis.set_minor_locator(
        AutoMinorLocator(
            YTICK_MINOR_SUBDIVISIONS
        )
    )

    ax.yaxis.set_minor_formatter(
        NullFormatter()
    )

    # -------------------------
    # X- and Y-axis labels
    # -------------------------
    ax.set_xlabel(
        xlabel,
        fontsize=XLABEL_FONTSIZE,
        fontweight=XLABEL_FONTWEIGHT,
        labelpad=XLABEL_PAD
    )

    ax.set_ylabel(
        ylabel,
        fontsize=YLABEL_FONTSIZE,
        fontweight=YLABEL_FONTWEIGHT,
        labelpad=YLABEL_PAD
    )

    # -------------------------
    # X-axis major ticks
    # -------------------------
    ax.tick_params(
        axis="x",
        which="major",
        labelsize=XTICK_FONTSIZE,
        direction=TICK_DIRECTION,
        length=XTICK_LENGTH,
        width=XTICK_WIDTH,
        pad=XTICK_PAD,
        color=TICK_COLOR,
        labelcolor=TICK_COLOR,
        labelrotation=XTICK_ROTATION,
        bottom=True,
        top=TOP_TICKS,
        labelbottom=True,
        labeltop=False
    )

    # -------------------------
    # X-axis minor ticks
    # -------------------------
    ax.tick_params(
        axis="x",
        which="minor",
        direction=TICK_DIRECTION,
        length=XTICK_MINOR_LENGTH,
        width=XTICK_MINOR_WIDTH,
        color=TICK_COLOR,
        bottom=True,
        top=TOP_TICKS,
        labelbottom=False,
        labeltop=False
    )

    # -------------------------
    # Y-axis major ticks
    # -------------------------
    ax.tick_params(
        axis="y",
        which="major",
        labelsize=YTICK_FONTSIZE,
        direction=TICK_DIRECTION,
        length=YTICK_LENGTH,
        width=YTICK_WIDTH,
        pad=YTICK_PAD,
        color=TICK_COLOR,
        labelcolor=TICK_COLOR,
        labelrotation=YTICK_ROTATION,
        left=True,
        right=RIGHT_TICKS,
        labelleft=True,
        labelright=False
    )

    # -------------------------
    # Y-axis minor ticks
    # -------------------------
    ax.tick_params(
        axis="y",
        which="minor",
        direction=TICK_DIRECTION,
        length=YTICK_MINOR_LENGTH,
        width=YTICK_MINOR_WIDTH,
        color=TICK_COLOR,
        left=True,
        right=RIGHT_TICKS,
        labelleft=False,
        labelright=False
    )

    # -------------------------
    # Tick label font weights
    # -------------------------
    for label in ax.get_xticklabels():

        label.set_fontweight(
            XTICK_FONTWEIGHT
        )

    for label in ax.get_yticklabels():

        label.set_fontweight(
            YTICK_FONTWEIGHT
        )

    # -------------------------
    # Display all four axis spines.
    # -------------------------
    spine_widths = {
        "left": SPINE_LEFT_WIDTH,
        "right": SPINE_RIGHT_WIDTH,
        "top": SPINE_TOP_WIDTH,
        "bottom": SPINE_BOTTOM_WIDTH
    }

    for side, width in spine_widths.items():

        ax.spines[side].set_visible(True)

        ax.spines[side].set_linewidth(width)

        ax.spines[side].set_color(SPINE_COLOR)

    # -------------------------
    # Grid lines
    # -------------------------
    ax.grid(
        False,
        which="both",
        axis="both"
    )

    if SHOW_GRID:

        ax.grid(
            True,
            axis="y",
            which="major",
            alpha=GRID_ALPHA,
            linewidth=GRID_LINEWIDTH,
            linestyle=GRID_LINESTYLE
        )

    ax.set_axisbelow(True)


# ==================================================
# 15. Save figures
# ==================================================
def save_figure(fig, save_path):

    fig.tight_layout()

    fig.savefig(
        save_path,
        dpi=DPI,
        bbox_inches="tight",
        pad_inches=SAVE_PAD_INCHES,
        transparent=SAVE_TRANSPARENT,
        facecolor=FIG_BACKGROUND
    )

    if SHOW_FIGURE:
        plt.show()

    plt.close(fig)


# ==================================================
# 16. Plot a single step distribution
# ==================================================
def plot_single_distribution(
    values,
    bins,
    color,
    linewidth,
    linestyle,
    fill_alpha,
    xlabel,
    ylabel,
    save_path,
    ylim=None,
    ytick_step=None
):

    counts, percent = get_binned_percent(
        values, bins
    )

    fig, ax = plt.subplots(
        figsize=(FIG_WIDTH, FIG_HEIGHT),
        dpi=DPI
    )

    # -------------------------
    # Translucent fill
    # -------------------------
    ax.stairs(
        percent,
        bins,
        fill=True,
        color=color,
        alpha=fill_alpha,
        linewidth=0
    )

    # -------------------------
    # Step outline
    # -------------------------
    ax.stairs(
        percent,
        bins,
        color=color,
        linewidth=linewidth,
        linestyle=linestyle
    )

    # -------------------------
    # Automatically determine Y-axis limits.
    # -------------------------
    if ylim is None:

        ylim = (
            0,
            min(105, percent.max() * Y_HEADROOM)
        )

    # Prevent manually configured limits from clipping the data.
    if ylim[1] < percent.max():
        raise ValueError(
            f"Y-axis upper limit is too low: {save_path.name}"
        )

    # -------------------------
    # Configure axes
    # -------------------------
    set_axis_style(
        ax=ax,
        bins=bins,
        xlabel=xlabel,
        ylabel=ylabel,
        ylim=ylim,
        ytick_step=ytick_step
    )

    save_figure(fig, save_path)


# ==================================================
# 17. Plot two step distributions
# Mean + Maximum
# Session-level
# ==================================================
def plot_validation_distribution():

    _, mean_percent = get_binned_percent(
        et_mean_values,
        DEV_BINS
    )

    _, max_percent = get_binned_percent(
        et_max_values,
        DEV_BINS
    )

    fig, ax = plt.subplots(
        figsize=(FIG_WIDTH, FIG_HEIGHT),
        dpi=DPI
    )

    # -------------------------
    # Maximum deviation fill
    # -------------------------
    ax.stairs(
        max_percent,
        DEV_BINS,
        fill=True,
        color=COLOR_ET_MAX,
        alpha=ET_MAX_ALPHA,
        linewidth=0
    )

    # -------------------------
    # Mean deviation fill
    # -------------------------
    ax.stairs(
        mean_percent,
        DEV_BINS,
        fill=True,
        color=COLOR_ET_MEAN,
        alpha=ET_MEAN_ALPHA,
        linewidth=0
    )

    # -------------------------
    # Mean deviation outline
    # -------------------------
    ax.stairs(
        mean_percent,
        DEV_BINS,
        color=COLOR_ET_MEAN,
        linewidth=ET_MEAN_LINEWIDTH,
        linestyle=ET_MEAN_LINESTYLE,
        label="Mean deviation"
    )

    # -------------------------
    # Maximum deviation outline
    # -------------------------
    ax.stairs(
        max_percent,
        DEV_BINS,
        color=COLOR_ET_MAX,
        linewidth=ET_MAX_LINEWIDTH,
        linestyle=ET_MAX_LINESTYLE,
        label="Maximum deviation"
    )

    # -------------------------
    # Y-axis limits
    # -------------------------
    ylim = ET_VALID_YLIM

    ymax = max(
        mean_percent.max(),
        max_percent.max()
    )

    if ylim is None:

        ylim = (
            0,
            min(105, ymax * Y_HEADROOM)
        )

    # Prevent manually configured limits from clipping the data.
    if ylim[1] < ymax:
        raise ValueError(
            "ET_VALID_YLIM is too low. Increase the upper limit or set it to None."
        )

    # -------------------------
    # Axis styling
    # -------------------------
    set_axis_style(
        ax=ax,
        bins=DEV_BINS,
        xlabel="ET calibration deviation (°)",
        ylabel=Y_AXIS_LABEL,
        ylim=ylim,
        ytick_step=ET_VALID_YTICK_STEP
    )

    # -------------------------
    # Legend styling
    # -------------------------
    ax.legend(
        loc=LEGEND_LOCATION,
        frameon=LEGEND_FRAME,
        prop={
            "family": FONT_FAMILY,
            "size": LEGEND_FONTSIZE,
            "weight": LEGEND_FONTWEIGHT
        },
        handlelength=LEGEND_HANDLELENGTH,
        handletextpad=LEGEND_HANDLETEXTPAD,
        labelspacing=LEGEND_LABELSPACING,
        borderpad=LEGEND_BORDERPAD,
        borderaxespad=LEGEND_BORDERAXESPAD,
        ncol=LEGEND_NCOL
    )

    save_figure(fig, OUT_ET_VALID)


# ==================================================
# 18. Figure 1: ET tracking ratio
# Session-level
# ==================================================
plot_single_distribution(
    values=et_ratio_values,
    bins=RATIO_BINS,
    color=COLOR_ET_RATIO,
    linewidth=ET_RATIO_LINEWIDTH,
    linestyle=ET_RATIO_LINESTYLE,
    fill_alpha=ET_RATIO_ALPHA,
    xlabel="ET tracking ratio (%)",
    ylabel=Y_AXIS_LABEL,
    save_path=OUT_ET_RATIO,
    ylim=ET_RATIO_YLIM,
    ytick_step=ET_RATIO_YTICK_STEP
)


# ==================================================
# 19. Figure 2: EEG epoch retention rate
# Session-level
# Each participant contributes one EEG retention-rate record.
# ==================================================
plot_single_distribution(
    values=eeg_values,
    bins=RATIO_BINS,
    color=COLOR_EEG,
    linewidth=EEG_LINEWIDTH,
    linestyle=EEG_LINESTYLE,
    fill_alpha=EEG_ALPHA,
    xlabel="EEG epoch retention rate (%)",
    ylabel=Y_AXIS_LABEL,
    save_path=OUT_EEG,
    ylim=EEG_YLIM,
    ytick_step=EEG_YTICK_STEP
)


# ==================================================
# 20. Figure 3: Calibration validation
# Session-level
# ==================================================
plot_validation_distribution()


# ==================================================
# 21. Figure 4: EEG IC rejection ratio (Participant-level)
# ==================================================
plot_single_distribution(
    values=eeg_ic_values,
    bins=RATIO_BINS,
    color=COLOR_EEG,
    linewidth=EEG_LINEWIDTH,
    linestyle=EEG_LINESTYLE,
    fill_alpha=EEG_ALPHA,
    xlabel="EEG IC rejection ratio (%)",
    ylabel="Percentage of participants (%)",
    save_path=OUT_EEG_IC,
    ylim=EEG_IC_YLIM,
    ytick_step=EEG_IC_YTICK_STEP
)


# ==================================================
# 22. Report descriptive statistics
# ==================================================

# -------------------------
# ET tracking ratio
# -------------------------
print("=" * 60)
print("Eye-tracking quality (Session-level)")
print("=" * 60)

print(f"Valid sessions: {len(et_ratio_values)}")

print(
    f"Mean tracking ratio: "
    f"{et_ratio_values.mean():.2f}%"
)

print(
    f"SD of tracking ratio: "
    f"{et_ratio_values.std():.2f}%"
)

print(
    f"Median tracking ratio: "
    f"{et_ratio_values.median():.2f}%"
)

print(
    f"Minimum tracking ratio: "
    f"{et_ratio_values.min():.2f}%"
)

print(
    f"Maximum tracking ratio: "
    f"{et_ratio_values.max():.2f}%"
)

for threshold in [60, 70, 80, 90]:

    count_below = (et_ratio_values < threshold).sum()

    count_above = (et_ratio_values > threshold).sum()

    print(
        f"Tracking ratio < {threshold}%: "
        f"{count_below}/{len(et_ratio_values)} "
        f"({count_below / len(et_ratio_values) * 100:.2f}%)"
    )

    print(
        f"Tracking ratio > {threshold}%: "
        f"{count_above}/{len(et_ratio_values)} "
        f"({count_above / len(et_ratio_values) * 100:.2f}%)"
    )


# -------------------------
# ET calibration validation
# -------------------------
print("\n" + "=" * 60)
print("Calibration validation (Session-level)")
print("=" * 60)

print(f"Valid sessions: {len(et_mean_values)}")

# Participant counts describe data coverage only.
print(
    f"Participants with valid sessions: "
    f"{mean_df.notna().any(axis=1).sum()}"
)

# Mean deviation
print("\nMean deviation:")

print(
    f"Mean: "
    f"{et_mean_values.mean():.4f}°"
)

print(
    f"SD: "
    f"{et_mean_values.std():.4f}°"
)

print(
    f"Median: "
    f"{et_mean_values.median():.4f}°"
)

print(
    f"Minimum: "
    f"{et_mean_values.min():.4f}°"
)

print(
    f"Maximum: "
    f"{et_mean_values.max():.4f}°"
)

# Maximum deviation
print("\nMaximum deviation:")

print(
    f"Mean: "
    f"{et_max_values.mean():.4f}°"
)

print(
    f"SD: "
    f"{et_max_values.std():.4f}°"
)

print(
    f"Median: "
    f"{et_max_values.median():.4f}°"
)

print(
    f"Minimum: "
    f"{et_max_values.min():.4f}°"
)

print(
    f"Maximum: "
    f"{et_max_values.max():.4f}°"
)

# Participants without calibration validation data.
print("\nParticipants without validation data:")

print(
    df.loc[
        mean_df.isna().all(axis=1),
        "Id"
    ].tolist()
)


# -------------------------
# EEG epoch retention rate
# -------------------------
print("\n" + "=" * 60)
print("EEG quality (Session-level)")
print("=" * 60)

print(f"Valid sessions: {len(eeg_values)}")

print(
    f"Mean EEG retention rate: "
    f"{eeg_values.mean():.2f}%"
)

print(
    f"SD of EEG retention rate: "
    f"{eeg_values.std():.2f}%"
)

print(
    f"Median EEG retention rate: "
    f"{eeg_values.median():.2f}%"
)

print(
    f"Minimum EEG retention rate: "
    f"{eeg_values.min():.2f}%"
)

print(
    f"Maximum EEG retention rate: "
    f"{eeg_values.max():.2f}%"
)


# -------------------------
# EEG IC rejection (Participant-level)
# -------------------------
print("\n" + "=" * 60)
print("EEG IC rejection (Participant-level)")
print("=" * 60)
print(f"Valid participants (ratio): {len(eeg_ic_values)}")
print(f"Mean IC rejection ratio: {eeg_ic_values.mean():.2f}%")
print(f"SD of IC rejection ratio: {eeg_ic_values.std():.2f}%")
print(f"Median IC rejection ratio: {eeg_ic_values.median():.2f}%")
print(f"Minimum IC rejection ratio: {eeg_ic_values.min():.2f}%")
print(f"Maximum IC rejection ratio: {eeg_ic_values.max():.2f}%")
print(f"Valid participants (count): {len(eeg_removed_ic_values)}")
print(f"Mean removed IC count: {eeg_removed_ic_values.mean():.2f}")
print(f"SD of removed IC count: {eeg_removed_ic_values.std():.2f}")
print(f"Participants without valid IC rejection ratio: "
      f"{df.loc[~df.index.isin(eeg_ic_values.index), 'Id'].tolist()}")

# -------------------------
# Summarise valid session and participant counts.
# -------------------------
print("\n" + "=" * 60)
print("Summary of valid sessions")
print("=" * 60)

print(
    f"ET tracking ratio: "
    f"{len(et_ratio_values)}"
)

print(
    f"ET mean validation deviation: "
    f"{len(et_mean_values)}"
)

print(
    f"ET maximum validation deviation: "
    f"{len(et_max_values)}"
)

print(
    f"EEG epoch retention rate: "
    f"{len(eeg_values)}"
)

print(f"EEG IC rejection ratio (participants): {len(eeg_ic_values)}")

print("\nFigures saved to:", OUT_DIR.relative_to(PROJECT_ROOT))
print("Finished.")
