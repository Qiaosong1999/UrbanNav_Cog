# -*- coding: utf-8 -*-
"""Plot EEG–ET blink onset differences from saved analysis CSVs.

Run step2_et_blink_detection_aligned.py first. No raw data processing or rematching
is needed. Axis limits affect display only; statistics use all paired events.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

# ============================================================
# 1. Paths and plot configuration
# ============================================================
PROJECT_ROOT = Path(__file__).resolve().parents[3]

RESULT_ROOT = (
    PROJECT_ROOT / "data" / "eeg_validation"
    / "time_synchronization" / "blink_onset_difference"
)

MATCH_FILE = RESULT_ROOT / "all_participants_matches.csv"
STATS_FILE = RESULT_ROOT / "onset_difference_overall.csv"
FIGURE_ROOT = PROJECT_ROOT / "figure" / "eeg_validation" / "time_synchronization"

# Figure size and export
FIGURE_SIZE = (6, 5)
FIGURE_DPI = 300

# Histogram and x-axis settings (display only)
PLOT_RANGE_MS = (-400, 400)
PLOT_TICK_STEP_MS = 200
PLOT_BINS = 30

# Y-axis settings (percentage points, 0–100)
Y_RANGE_PERCENT = (0, 22)
Y_TICKS_PERCENT = [0, 5, 10, 15, 20]
Y_TICK_DECIMALS = 0
Y_SHOW_PERCENT_SIGN = False

# Typography
FONT_FAMILY = "Arial"
AXIS_LABEL_FONT_SIZE = 22
TICK_LABEL_FONT_SIZE = 22
AXIS_LABEL_FONT_WEIGHT = "normal"
AXIS_LABEL_PAD = 6
X_LABEL = "EEG onset - ET onset (ms)"
Y_LABEL = "Percentage of blinks (%)"

# Legend appearance
LEGEND_FONT_SIZE = 14
LEGEND_TITLE_FONT_SIZE = 14
LEGEND_LOCATION = "best"
LEGEND_FRAME_ON = True
LEGEND_FRAME_LINE_WIDTH = 0.8
LEGEND_HANDLE_LENGTH = 0.8     # line segment length in legend
LEGEND_HANDLE_TEXT_PAD = 0.4     # spacing between line and text
LEGEND_BORDER_PAD = 0.4          # padding to frame
LEGEND_LABEL_SPACING = 0.5       # vertical spacing between entries

# Histogram appearance
HIST_COLOR = "#7296b5"
HIST_EDGE_COLOR = "white"
HIST_EDGE_WIDTH = 0.8
HIST_ALPHA = 0.8

# Median line
MEDIAN_COLOR = "#ba423c"
MEDIAN_LINE_WIDTH = 2.0
MEDIAN_LINE_STYLE = "-"

# Quartile lines
QUARTILE_COLOR = "#d58c24"
QUARTILE_LINE_WIDTH = 1.5
QUARTILE_LINE_STYLE = "--"

# Interquartile shading
IQR_SHADE_COLOR = "#d58c24"
IQR_SHADE_ALPHA = 0.12

# Axis and tick appearance
AXIS_LINE_WIDTH = 1.2
TICK_LINE_WIDTH = 1.2
TICK_LENGTH = 4
TICK_PAD = 4
TICK_DIRECTION = "out"
SHOW_TOP_SPINE = True
SHOW_RIGHT_SPINE = True

# ============================================================
# 2. Plot distribution
# ============================================================
def plot_onset_difference_distribution(
    values: pd.Series,
    stats: dict,
    out_path: Path
) -> None:
    """Draw the histogram and full-data statistical markers."""

    x_min, x_max = PLOT_RANGE_MS

    # Validate histogram configuration.
    if not (
        np.isfinite([x_min, x_max, PLOT_TICK_STEP_MS]).all()
        and x_min < x_max
        and PLOT_TICK_STEP_MS > 0
    ):
        raise ValueError("Invalid plot range or tick step.")
    if not isinstance(PLOT_BINS, int) or PLOT_BINS < 1:
        raise ValueError("PLOT_BINS must be a positive integer.")

    # Apply a consistent font to all figure text.
    # Keep SVG text editable for subsequent figure editing.
    with plt.rc_context({
        "font.family": FONT_FAMILY,
        "font.size": TICK_LABEL_FONT_SIZE,
        "axes.unicode_minus": True,
        "svg.fonttype": "none",
    }):
        fig, ax = plt.subplots(figsize=FIGURE_SIZE)

        # 2.1 Histogram
        # Normalize by all paired events, including events
        # outside the displayed histogram range.
        weights = np.full(len(values), 100.0 / len(values))
        ax.hist(
            values,
            bins=PLOT_BINS,
            range=PLOT_RANGE_MS,
            weights=weights,
            color=HIST_COLOR,
            edgecolor=HIST_EDGE_COLOR,
            linewidth=HIST_EDGE_WIDTH,
            alpha=HIST_ALPHA
        )

        # 2.2 Interquartile shading
        ax.axvspan(
            stats["Q1_ms"],
            stats["Q3_ms"],
            color=IQR_SHADE_COLOR,
            alpha=IQR_SHADE_ALPHA,
            linewidth=0
        )

        # 2.3 Q1, median and Q3 reference lines
        ax.axvline(
            stats["Q1_ms"],
            color=QUARTILE_COLOR,
            linestyle=QUARTILE_LINE_STYLE,
            linewidth=QUARTILE_LINE_WIDTH,
            label=f'Q1 = {stats["Q1_ms"]:.2f} ms'
        )
        ax.axvline(
            stats["Median_ms"],
            color=MEDIAN_COLOR,
            linestyle=MEDIAN_LINE_STYLE,
            linewidth=MEDIAN_LINE_WIDTH,
            label=f'Med = {stats["Median_ms"]:.2f} ms'
        )
        ax.axvline(
            stats["Q3_ms"],
            color=QUARTILE_COLOR,
            linestyle=QUARTILE_LINE_STYLE,
            linewidth=QUARTILE_LINE_WIDTH,
            label=f'Q3 = {stats["Q3_ms"]:.2f} ms'
        )

        # 2.4 X-axis ticks and limits
        ticks = np.arange(
            x_min, x_max + PLOT_TICK_STEP_MS, PLOT_TICK_STEP_MS
        )
        ax.set_xticks(ticks[ticks <= x_max])
        ax.set_xlim(x_min, x_max)

        # 2.5 Y-axis ticks and limits
        if Y_TICKS_PERCENT is not None:
            ax.set_yticks(Y_TICKS_PERCENT)
        # Apply limits after setting ticks because set_yticks
        # may expand the visible axis range.
        if Y_RANGE_PERCENT is not None:
            ax.set_ylim(*Y_RANGE_PERCENT)
        else:
            ax.set_ylim(bottom=0)
        ax.yaxis.set_major_formatter(
            PercentFormatter(
                xmax=100,
                decimals=Y_TICK_DECIMALS,
                symbol="%" if Y_SHOW_PERCENT_SIGN else ""
            )
        )

        # 2.6 Axis labels
        ax.set_xlabel(
            X_LABEL,
            fontsize=AXIS_LABEL_FONT_SIZE,
            fontweight=AXIS_LABEL_FONT_WEIGHT,
            labelpad=AXIS_LABEL_PAD
        )
        ax.set_ylabel(
            Y_LABEL,
            fontsize=AXIS_LABEL_FONT_SIZE,
            fontweight=AXIS_LABEL_FONT_WEIGHT,
            labelpad=AXIS_LABEL_PAD
        )

        # 2.7 Tick appearance
        ax.tick_params(
            axis="both",
            which="major",
            labelsize=TICK_LABEL_FONT_SIZE,
            width=TICK_LINE_WIDTH,
            length=TICK_LENGTH,
            pad=TICK_PAD,
            direction=TICK_DIRECTION
        )

        # 2.8 Axis spine appearance
        for spine in ax.spines.values():
            spine.set_linewidth(AXIS_LINE_WIDTH)
        ax.spines["top"].set_visible(SHOW_TOP_SPINE)
        ax.spines["right"].set_visible(SHOW_RIGHT_SPINE)

        # 2.9 Statistical legend
        # Preserve Q1, median, Q3 and IQR annotations.
        # Legend handle length and spacing affect only the
        # legend, not the reference lines in the histogram.
        legend = ax.legend(
            title=f'IQR = {stats["IQR_ms"]:.2f} ms',
            loc=LEGEND_LOCATION,
            fontsize=LEGEND_FONT_SIZE,
            title_fontsize=LEGEND_TITLE_FONT_SIZE,
            frameon=LEGEND_FRAME_ON,
            handlelength=LEGEND_HANDLE_LENGTH,
            handletextpad=LEGEND_HANDLE_TEXT_PAD,
            borderpad=LEGEND_BORDER_PAD,
            labelspacing=LEGEND_LABEL_SPACING
        )
        legend.get_frame().set_linewidth(LEGEND_FRAME_LINE_WIDTH)

        # 2.10 Export figure
        # No top title or zero-difference reference line.
        fig.tight_layout()
        fig.savefig(out_path, dpi=FIGURE_DPI)
        plt.close(fig)

# ============================================================
# 3. Main
# ============================================================
def main() -> None:

    # 3.1 Check input files
    for path in (MATCH_FILE, STATS_FILE):
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing analysis result: {path}. Run Step 2 first."
            )

    # 3.2 Load saved analysis results
    matches = pd.read_csv(MATCH_FILE, encoding="utf-8-sig")
    summary = pd.read_csv(STATS_FILE, encoding="utf-8-sig")
    if len(summary) != 1:
        raise ValueError(
            "Overall statistics must contain exactly one row."
        )

    # 3.3 Extract paired onset differences
    # Select only EEG blinks with an available nearest ET onset.
    matched = (
        matches["matched"]
        .astype(str)
        .str.lower()
        .eq("true")
    )
    values = pd.to_numeric(
        matches.loc[matched, "onset_difference_ms"],
        errors="raise"
    ).dropna()
    if values.empty:
        print(
            "[WARNING] No nearest-onset pairs; "
            "no figure generated. Check for stale figures."
        )
        return
    if not np.isfinite(values).all():
        raise ValueError("Non-finite onset differences.")

    # 3.4 Validate full-data statistics
    # Statistics are calculated from all paired events,
    # rather than only those within the displayed range.
    stats = summary.iloc[0].to_dict()
    if stats["N"] != len(values):
        raise ValueError(
            "CSV event count does not match the overall summary. "
            "Rerun Step 2."
        )
    stats["N"] = int(stats["N"])
    expected = values.quantile([0.25, 0.5, 0.75]).to_numpy()
    saved = [stats["Q1_ms"], stats["Median_ms"], stats["Q3_ms"]]
    if (
        not np.allclose(expected, saved)
        or not np.isclose(expected[2] - expected[0], stats["IQR_ms"])
    ):
        raise ValueError(
            "CSV statistics are inconsistent. Rerun Step 2."
        )

    # 3.5 Generate and save figures
    FIGURE_ROOT.mkdir(parents=True, exist_ok=True)
    for suffix in (".png",):
        path = FIGURE_ROOT / f"onset_difference_distribution{suffix}"
        plot_onset_difference_distribution(values, stats, path)
        print(f"[SAVED] {path}")

if __name__ == "__main__":
    main()