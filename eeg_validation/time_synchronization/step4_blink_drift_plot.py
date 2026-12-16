# -*- coding: utf-8 -*-
"""Plot participant-level EEG–ET onset differences over normalized time.

Read the saved Step 2 results; no raw data processing or rematching is needed.
For each participant, normalize EEG onset times using the first retained EEG
blink onset and the last retained EEG blink end. Compute the median difference
in each equal-width time bin, then plot the across-participant median with a Q1–Q3 interquartile band.
Bins below a participant-specific minimum paired-blink count remain missing.
Each eligible participant has equal weight within a bin.
Tracking-ratio screening is performed upstream, not in this script.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# 1. Paths and configuration
# ============================================================
PROJECT_ROOT = Path(__file__).resolve().parents[3]
RESULT_ROOT = PROJECT_ROOT / "data" / "eeg_validation" / "time_synchronization" / "blink_onset_difference"
MATCH_FILE = RESULT_ROOT / "all_participants_matches.csv"
FIGURE_ROOT = PROJECT_ROOT / "figure" / "eeg_validation" / "time_synchronization"

N_TIME_BINS = 50  # Number of equal-width normalized time bins.
MIN_BIN_MEAN_FRACTION = 0.50  # Minimum fraction of the expected per-bin count.
# Figure size and export (consistent with Step 3).
FIGURE_SIZE = (6, 5)
FIGURE_DPI = 300

# Axis settings (display only).
X_TICK_STEP = 0.2
Y_RANGE_MS = None  # e.g. (-100, 100).
Y_TICKS_MS = None  # e.g. [-100, -50, 0, 50, 100].

# Typography.
FONT_FAMILY = "Arial"
AXIS_LABEL_FONT_SIZE = 22
TICK_LABEL_FONT_SIZE = 22
AXIS_LABEL_FONT_WEIGHT = "normal"
AXIS_LABEL_PAD = 6
X_LABEL = "Normalized recording time"
Y_LABEL = "EEG onset - ET onset (ms)"

# Legend appearance.
LEGEND_FONT_SIZE = 14
LEGEND_LOCATION = "best"
LEGEND_FRAME_ON = True
LEGEND_FRAME_LINE_WIDTH = 0.8
LEGEND_HANDLE_LENGTH = 1.0
LEGEND_HANDLE_TEXT_PAD = 0.4
LEGEND_BORDER_PAD = 0.4
LEGEND_LABEL_SPACING = 0.5

# Median curve and interquartile shading.
LINE_COLOR = "#427ca5"
LINE_WIDTH = 2.0
LINE_STYLE = "-"
MARKER_STYLE = "o"  # Set to None to hide markers.
MARKER_SIZE = 3
SHADE_COLOR = "#7296b5"
SHADE_ALPHA = 0.40

# Zero reference line (excluded from the legend).
SHOW_ZERO_LINE = True
ZERO_LINE_COLOR = "black"
ZERO_LINE_STYLE = ":"
ZERO_LINE_WIDTH = 1.0

# Axis and tick appearance.
AXIS_LINE_WIDTH = 1.2
TICK_LINE_WIDTH = 1.2
TICK_LENGTH = 4
TICK_PAD = 4
TICK_DIRECTION = "out"
SHOW_TOP_SPINE = True
SHOW_RIGHT_SPINE = True


# ============================================================
# 2. Participant-level temporal bins
# ============================================================
def bin_edges() -> np.ndarray:
    """Return K equal-width bins spanning normalized time [0, 1]."""
    if not isinstance(N_TIME_BINS, int) or N_TIME_BINS < 1:
        raise ValueError("N_TIME_BINS must be a positive integer.")
    return np.linspace(0.0, 1.0, N_TIME_BINS + 1)


def build_participant_curves(df: pd.DataFrame) -> pd.DataFrame:
    required = {"participant", "start_unix_ms", "end_unix_ms", "matched", "onset_difference_ms"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    edges = bin_edges()
    if not np.isfinite(MIN_BIN_MEAN_FRACTION) or not 0 <= MIN_BIN_MEAN_FRACTION <= 1:
        raise ValueError("MIN_BIN_MEAN_FRACTION must be between 0 and 1.")
    df = df.copy()
    for col in ("start_unix_ms", "end_unix_ms", "onset_difference_ms"):
        df[col] = pd.to_numeric(df[col], errors="raise")
    if df["participant"].isna().any():
        raise ValueError("Missing participant ID.")
    if not np.isfinite(df[["start_unix_ms", "end_unix_ms"]].to_numpy()).all():
        raise ValueError("Invalid EEG blink timestamps.")
    if (df["end_unix_ms"] < df["start_unix_ms"]).any():
        raise ValueError("EEG blink end precedes onset.")
    matched = df["matched"].astype(str).str.strip().str.lower()
    if not matched.isin(["true", "false"]).all():
        raise ValueError("Unexpected matched flag.")
    df["matched"] = matched.eq("true")
    if not np.isfinite(df.loc[df["matched"], "onset_difference_ms"]).all():
        raise ValueError("Invalid onset difference in matched rows.")

    rows = []
    for participant, group in df.groupby("participant", sort=True):
        group = group.sort_values("start_unix_ms", kind="stable")
        # Use all retained EEG anchors for the time boundaries, including
        # anchors without an available ET candidate.
        t_start = float(group["start_unix_ms"].iloc[0])
        t_end = float(group["end_unix_ms"].iloc[-1])
        if t_end <= t_start or t_end < group["start_unix_ms"].max():
            print(f"[SKIP] {participant}: invalid time span")
            continue
        paired = group.loc[group["matched"]].copy()
        if paired.empty:
            print(f"[SKIP] {participant}: no nearest-onset pairs")
            continue
        # Derive the minimum from all paired blinks for this participant.
        # The corresponding fraction of the participant total is alpha / B.
        min_blinks = max(1, int(np.ceil(MIN_BIN_MEAN_FRACTION * len(paired) / N_TIME_BINS)))
        # Normalize onset position, not onset difference. Keep gaps in time.
        normalized = (paired["start_unix_ms"].to_numpy() - t_start) / (t_end - t_start)
        # Assign each event to exactly one bin: [left, right), except
        # the final bin includes 1. Apply the participant-specific minimum.
        differences = paired["onset_difference_ms"].to_numpy(dtype=float)
        indices = np.searchsorted(edges, normalized, side="right") - 1
        indices = np.clip(indices, 0, N_TIME_BINS - 1)
        medians = np.full(N_TIME_BINS, np.nan)
        for k in range(N_TIME_BINS):
            values = differences[indices == k]
            if values.size >= min_blinks:
                medians[k] = np.median(values)
        print(f"[BIN QC] {participant}: paired blinks={len(paired)}, "
              f"minimum per bin={min_blinks}, "
              f"eligible bins={np.isfinite(medians).sum()}/{N_TIME_BINS}")
        rows.append(pd.Series(medians, index=range(N_TIME_BINS), name=participant))
    if not rows:
        raise RuntimeError("No participant has valid paired blinks.")
    return pd.DataFrame(rows)


# ============================================================
# 3. Group median and interquartile range
# ============================================================
def compute_group_curve(curves: pd.DataFrame) -> pd.DataFrame:
    n = curves.count(axis=0)
    # Each participant contributes one median per eligible bin.
    # Quantiles ignore missing participant-bin values.
    median = curves.median(axis=0)
    q1 = curves.quantile(0.25, axis=0)
    q3 = curves.quantile(0.75, axis=0)
    return pd.DataFrame({
        "normalized_time": (bin_edges()[:-1] + bin_edges()[1:]) / 2,
        "median_ms": median.to_numpy(),
        "q1_ms": q1.to_numpy(),
        "q3_ms": q3.to_numpy(),
        "iqr_ms": (q3 - q1).to_numpy(),
        "n_participants": n.to_numpy(),
    })


# ============================================================
# 4. Visualization
# ============================================================
def plot_drift(stats: pd.DataFrame, output_root: Path) -> None:
    x = stats["normalized_time"].to_numpy(dtype=float)
    median = stats["median_ms"].to_numpy(dtype=float)
    q1 = stats["q1_ms"].to_numpy(dtype=float)
    q3 = stats["q3_ms"].to_numpy(dtype=float)
    if not np.isfinite(X_TICK_STEP) or X_TICK_STEP <= 0:
        raise ValueError("X_TICK_STEP must be positive and finite.")

    # Apply a consistent font and retain editable SVG text.
    with plt.rc_context({
        "font.family": FONT_FAMILY,
        "font.size": TICK_LABEL_FONT_SIZE,
        "axes.unicode_minus": True,
        "svg.fonttype": "none",
    }):
        fig, ax = plt.subplots(figsize=FIGURE_SIZE)

        # Keep the zero reference line but exclude it from the legend.
        if SHOW_ZERO_LINE:
            ax.axhline(0, color=ZERO_LINE_COLOR, linestyle=ZERO_LINE_STYLE,
                       linewidth=ZERO_LINE_WIDTH, label="_nolegend_")

        ax.plot(x, median, color=LINE_COLOR, linewidth=LINE_WIDTH,
                linestyle=LINE_STYLE, marker=MARKER_STYLE,
                markersize=MARKER_SIZE, label="Across-participant median",
                zorder=3)
        # The band describes between-participant dispersion, not uncertainty.
        # Empty bins remain NaN; a single participant gives a zero-width band.
        ax.fill_between(x, q1, q3, color=SHADE_COLOR,
                        alpha=SHADE_ALPHA, linewidth=0, label="Across-participant Q1–Q3", zorder=1)

        # Apply axis limits after ticks to avoid unwanted range expansion.
        ticks = np.arange(0, 1 + 1e-9, X_TICK_STEP)
        ax.set_xticks(ticks[ticks <= 1 + 1e-9])
        ax.set_xlim(0, 1)
        if Y_TICKS_MS is not None:
            ax.set_yticks(Y_TICKS_MS)
        if Y_RANGE_MS is not None:
            ax.set_ylim(*Y_RANGE_MS)

        ax.set_xlabel(X_LABEL, fontsize=AXIS_LABEL_FONT_SIZE,
                      fontweight=AXIS_LABEL_FONT_WEIGHT, labelpad=AXIS_LABEL_PAD)
        ax.set_ylabel(Y_LABEL, fontsize=AXIS_LABEL_FONT_SIZE,
                      fontweight=AXIS_LABEL_FONT_WEIGHT, labelpad=AXIS_LABEL_PAD)
        ax.tick_params(axis="both", which="major", labelsize=TICK_LABEL_FONT_SIZE,
                       width=TICK_LINE_WIDTH, length=TICK_LENGTH,
                       pad=TICK_PAD, direction=TICK_DIRECTION)
        for spine in ax.spines.values():
            spine.set_linewidth(AXIS_LINE_WIDTH)
        ax.spines["top"].set_visible(SHOW_TOP_SPINE)
        ax.spines["right"].set_visible(SHOW_RIGHT_SPINE)

        legend = ax.legend(loc=LEGEND_LOCATION, fontsize=LEGEND_FONT_SIZE,
                           frameon=LEGEND_FRAME_ON,
                           handlelength=LEGEND_HANDLE_LENGTH,
                           handletextpad=LEGEND_HANDLE_TEXT_PAD,
                           borderpad=LEGEND_BORDER_PAD,
                           labelspacing=LEGEND_LABEL_SPACING)
        legend.get_frame().set_linewidth(LEGEND_FRAME_LINE_WIDTH)

        # No top title; preserve the original output filenames.
        fig.tight_layout()
        output_root.mkdir(parents=True, exist_ok=True)
        for suffix in ("png",):
            path = output_root / f"blink_onset_temporal_drift.{suffix}"
            fig.savefig(path, dpi=FIGURE_DPI)
            print(f"[SAVED] {path}")
        plt.close(fig)


# ============================================================
# 5. Main
# ============================================================
def main() -> None:
    if not MATCH_FILE.is_file():
        raise FileNotFoundError(f"Missing Step 2 result: {MATCH_FILE}")
    matches = pd.read_csv(MATCH_FILE, encoding="utf-8-sig")
    curves = build_participant_curves(matches)
    stats = compute_group_curve(curves)
    plot_drift(stats, FIGURE_ROOT)
    print(f"Time bins: {len(stats)}")
    print(f"Minimum fraction of expected bin count: {MIN_BIN_MEAN_FRACTION:.2f}")
    print(f"Minimum fraction of participant total: {100 * MIN_BIN_MEAN_FRACTION / N_TIME_BINS:.4g}%")
    print(f"Participants contributing to curve: {curves.notna().any(axis=1).sum()}")
    print(f"Participants per bin (min-max): {stats['n_participants'].min()}-{stats['n_participants'].max()}")


if __name__ == "__main__":
    main()
