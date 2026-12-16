# -*- coding: utf-8 -*-
"""
STEP 2: Plot channel-level ERPs for Tasks 2-6.

Input:
    MATLAB v7.3 subject x channel x time arrays from step1_erp.m.

Output:
    Three figures (Fz, Pz, Oz), each containing five task curves.

Methods:
    - Each participant has equal weight within a task.
    - Optional Gaussian smoothing is applied along the time axis.
    - Group-level mean and uncertainty are calculated after smoothing.
    - No additional baseline correction, resampling or interpolation.
    - Original subject-level ERP data remain unchanged.
"""

from pathlib import Path

import h5py
import numpy as np
import matplotlib.pyplot as plt

from scipy.stats import t as student_t
from scipy.ndimage import gaussian_filter1d


# ============================================================
# 1. Project paths and configuration
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[3]

MAT_ROOT = (
    PROJECT_ROOT
    / "data"
    / "eeg_validation"
    / "erp"
    / "erp_channel"
)

OUT_DIR = (
    PROJECT_ROOT
    / "figure"
    / "eeg_validation"
    / "erp"
    / "erp_channel"
)

TASKS = [2, 3, 4, 5, 6]

CHANNELS = ["Fz", "Pz", "Oz"]

SAMPLING_RATE = 500

COLORS = {
    2: "#6F8FBF",
    3: "#7CB38A",
    4: "#D07A7A",
    5: "#9A88BD",
    6: "#7FB8C9",
}


# ============================================================
# 2. Figure settings
# ============================================================

# Figure size and resolution
FIG_SIZE = (7.2, 4.8)
DPI = 300

# Axis limits and ticks
X_LIM = None
X_TICK_STEP = 200

Y_LIM = (-1.6, 1.6)
Y_TICKS = [-1.6, -0.8, 0, 0.8, 1.6]

# Examples:
# X_LIM = (-200, 1000)
# Y_LIM = (-2.5, 2.5)
# Y_TICKS = [-2, -1, 0, 1, 2]

INVERT_Y_AXIS = True

# ERP curve settings
LINE_WIDTH = 3

# Gaussian smoothing settings
# Sigma is expressed in samples, not milliseconds.
# At 500 Hz, one sample corresponds to 2 ms.
# Set to 0 to disable smoothing.
SMOOTH_SIGMA = 7
SMOOTH_MODE = "reflect"

# Shaded uncertainty band
SHOW_SHADE = True
SHADE_MODE = "sem"  # "sem", "std", or "ci95"
SHADE_ALPHA = 0.10

# Font settings
FONT_FAMILY = "Arial"

LABEL_FONT_SIZE = 26
TICK_FONT_SIZE = 26

LABEL_FONT_WEIGHT = "bold"
TICK_FONT_WEIGHT = "normal"

# Axis appearance
AXIS_LINEWIDTH = 1.2

TICK_WIDTH = 1.2
TICK_LENGTH = 6
TICK_PAD = 6

# Legend settings
SHOW_LEGEND = False  # True: show legend; False: hide legend.
LEGEND_FONT_SIZE = 10
LEGEND_LOCATION = "best"

# Title settings
SHOW_TITLE = False
TITLE_FONT_SIZE = 18
TITLE_FONT_WEIGHT = "bold"

# Reference lines
REF_LINE_COLOR = "dimgray"
REF_LINE_WIDTH = 1.2
REF_LINE_ALPHA = 0.85
REF_LINE_STYLE = "--"

# Global matplotlib settings
plt.rcParams["font.family"] = [
    FONT_FAMILY,
    "DejaVu Sans"
]

plt.rcParams["axes.unicode_minus"] = True


# ============================================================
# 3. Read MATLAB v7.3 data
# ============================================================

def read_cellstr(f, name):
    """Decode a MATLAB cell array of character vectors."""

    return [
        "".join(
            chr(int(c))
            for c in f[ref][()].ravel()
        ).strip()
        for ref in f[name][()].ravel()
    ]


def read_task(task):
    """Read subject-level channel ERP data for one task.

    Returns
    -------
    times : ndarray, shape (n_times,)
        Stimulus-relative time axis in milliseconds.

    data : ndarray, shape (n_subjects, n_selected_channels, n_times)
        Subject-level ERP data for the selected channels.
    """

    path = MAT_ROOT / f"task{task}_erp_channel_subject.mat"

    if not path.is_file():
        raise FileNotFoundError(
            f"Missing MAT file: {path}"
        )

    with h5py.File(path, "r") as f:

        times = (
            f["times_ms"][()]
            .ravel()
            .astype(float)
        )

        labels = read_cellstr(f, "chan_labels")
        subjects = read_cellstr(f, "sub_ids")

        counts = (
            f["n_epochs_used"][()]
            .ravel()
            .astype(float)
        )

        available = (
            f["n_epochs_available"][()]
            .ravel()
            .astype(float)
        )

        # MATLAB v7.3 stores dimensions in reverse order in HDF5.
        # Convert time x channel x subject to
        # subject x channel x time.
        erp = (
            f["ERP_all"][()]
            .transpose(2, 1, 0)
            .astype(float)
        )

    # Validate ERP dimensions.
    expected_shape = (
        len(subjects),
        len(labels),
        len(times)
    )

    if erp.shape != expected_shape:
        raise ValueError(
            f"Task {task}: unexpected ERP shape {erp.shape}; "
            f"expected {expected_shape}."
        )

    # Validate the stimulus-relative time axis.
    sample_interval_ms = 1000.0 / SAMPLING_RATE

    expected_times = (
        -200
        + sample_interval_ms * np.arange(len(times))
    )

    if (
        len(times) < 2
        or not np.allclose(
            times,
            expected_times,
            atol=1e-6,
            rtol=0
        )
    ):
        raise ValueError(
            f"Task {task}: invalid {SAMPLING_RATE} Hz "
            "stimulus-relative time axis."
        )

    # Validate participant metadata.
    if (
        len(set(subjects)) != len(subjects)
        or len(counts) != len(subjects)
        or len(available) != len(subjects)
    ):
        raise ValueError(
            f"Task {task}: invalid participant metadata."
        )

    # Validate epoch counts.
    valid_counts = (
        np.isfinite(counts)
        & (counts > 0)
        & (counts == np.floor(counts))
    )

    if (
        not np.all(valid_counts)
        or not np.array_equal(counts, available)
    ):
        raise ValueError(
            f"Task {task}: invalid or incomplete epoch counts."
        )

    # Match channel names without case sensitivity.
    lookup = {
        label.casefold(): i
        for i, label in enumerate(labels)
    }

    if len(lookup) != len(labels):
        raise ValueError(
            f"Task {task}: duplicate channel labels."
        )

    missing = [
        ch
        for ch in CHANNELS
        if ch.casefold() not in lookup
    ]

    if missing:
        raise ValueError(
            f"Task {task}: missing channels {missing}"
        )

    channel_indices = [
        lookup[ch.casefold()]
        for ch in CHANNELS
    ]

    data = erp[:, channel_indices, :]

    # Ensure that all selected ERP values are finite.
    if not np.isfinite(data).all():
        raise ValueError(
            f"Task {task}: non-finite ERP values."
        )

    print(
        f"Task {task}: "
        f"{len(subjects)} participants, "
        f"{int(counts.sum())} epochs, "
        f"{times[0]:g} to {times[-1]:g} ms"
    )

    return times, data


# ============================================================
# 4. Calculate participant-level mean and uncertainty
# ============================================================

def mean_and_band(data):
    """Calculate the grand-average ERP and uncertainty band.

    Gaussian smoothing is applied independently to each
    participant's ERP along the time axis before group-level
    statistics are calculated.

    Parameters
    ----------
    data : ndarray, shape (n_subjects, n_times)
        Subject-level ERP waveforms for one channel.

    Returns
    -------
    mean : ndarray, shape (n_times,)
        Grand-average ERP waveform.

    band : ndarray, shape (n_times,)
        Between-participant uncertainty band.
    """

    if data.ndim != 2:
        raise ValueError(
            f"Expected a 2D ERP array, got {data.shape}."
        )

    n = data.shape[0]

    if n == 0:
        raise ValueError("No participants.")

    # Apply optional Gaussian smoothing along the time axis.
    # The original input array remains unchanged.
    if SMOOTH_SIGMA > 0:

        data = gaussian_filter1d(
            data,
            sigma=SMOOTH_SIGMA,
            axis=-1,
            mode=SMOOTH_MODE
        )

    # Calculate the grand-average ERP.
    mean = data.mean(axis=0)

    # Uncertainty cannot be estimated from one participant.
    if n < 2:
        return mean, np.full_like(mean, np.nan)

    # Calculate between-participant standard deviation.
    sd = data.std(axis=0, ddof=1)

    # Calculate the standard error of the mean.
    sem = sd / np.sqrt(n)

    if SHADE_MODE == "std":
        return mean, sd

    if SHADE_MODE == "sem":
        return mean, sem

    if SHADE_MODE == "ci95":

        critical_value = student_t.ppf(
            0.975,
            df=n - 1
        )

        return mean, critical_value * sem

    raise ValueError(
        f"Invalid SHADE_MODE: {SHADE_MODE}"
    )


# ============================================================
# 5. Determine common display limits
# ============================================================

def get_limits(results):
    """Determine shared axis limits for all channel figures.

    Task-specific time axes are retained without additional
    truncation, interpolation or padding.
    """

    # Determine the union of all task-specific time windows.
    if X_LIM is None:

        xlim = (
            min(
                v[0][0]
                for v in results.values()
            ),
            max(
                v[0][-1]
                for v in results.values()
            )
        )

    else:
        xlim = X_LIM

    # Determine the amplitude range across all tasks
    # and selected channels.
    low = 0.0
    high = 0.0

    for times, mean, band in results.values():

        if SHOW_SHADE:

            width = np.where(
                np.isfinite(band),
                band,
                0
            )

        else:
            width = 0

        low = min(
            low,
            float(np.min(mean - width))
        )

        high = max(
            high,
            float(np.max(mean + width))
        )

    # Add padding and round to the nearest 0.5 uV.
    padding = max(
        0.1,
        0.05 * (high - low)
    )

    limit = (
        np.ceil(
            max(
                abs(low - padding),
                abs(high + padding)
            ) * 2
        ) / 2
    )

    if Y_LIM is None:
        ylim = (-limit, limit)
    else:
        ylim = Y_LIM

    # Warn if manually specified limits clip the data.
    if X_LIM is not None:

        if any(
            v[0][0] < xlim[0]
            or v[0][-1] > xlim[1]
            for v in results.values()
        ):
            print(
                "[WARNING] Custom X_LIM clips "
                "some task data."
            )

    if low < ylim[0] or high > ylim[1]:
        print(
            "[WARNING] Custom Y_LIM clips "
            "some amplitudes or shading."
        )

    return xlim, ylim


# ============================================================
# 6. Draw one figure per channel
# ============================================================

def plot_channel(channel, results, xlim, ylim):
    """Plot five task-specific ERP curves for one channel."""

    fig, ax = plt.subplots(
        figsize=FIG_SIZE
    )

    # Plot ERP waveforms and uncertainty bands.
    for task in TASKS:

        times, mean, band = results[
            (channel, task)
        ]

        color = COLORS[task]

        # Shaded uncertainty band.
        if SHOW_SHADE:

            ax.fill_between(
                times,
                mean - band,
                mean + band,
                color=color,
                alpha=SHADE_ALPHA,
                linewidth=0,
                zorder=1
            )

        # Grand-average ERP waveform.
        ax.plot(
            times,
            mean,
            color=color,
            linewidth=LINE_WIDTH,
            label=f"Task {task}",
            zorder=3
        )

    # --------------------------------------------------------
    # Axis limits and ticks
    # --------------------------------------------------------

    ticks = np.arange(
        np.ceil(
            xlim[0] / X_TICK_STEP
        ) * X_TICK_STEP,
        xlim[1] + 1e-8,
        X_TICK_STEP
    )

    ax.set_xticks(ticks)

    if Y_TICKS is not None:
        ax.set_yticks(Y_TICKS)

    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)

    if INVERT_Y_AXIS:
        ax.invert_yaxis()

    # --------------------------------------------------------
    # Axis labels and title
    # --------------------------------------------------------

    ax.set_xlabel(
        "Time (ms)",
        fontsize=LABEL_FONT_SIZE,
        fontweight=LABEL_FONT_WEIGHT
    )

    ax.set_ylabel(
        "Amplitude (µV)",
        fontsize=LABEL_FONT_SIZE,
        fontweight=LABEL_FONT_WEIGHT
    )

    if SHOW_TITLE:

        ax.set_title(
            channel,
            fontsize=TITLE_FONT_SIZE,
            fontweight=TITLE_FONT_WEIGHT
        )

    # --------------------------------------------------------
    # Tick appearance
    # --------------------------------------------------------

    ax.tick_params(
        axis="both",
        labelsize=TICK_FONT_SIZE,
        width=TICK_WIDTH,
        length=TICK_LENGTH,
        pad=TICK_PAD
    )

    for label in ax.get_xticklabels():
        label.set_fontweight(
            TICK_FONT_WEIGHT
        )

    for label in ax.get_yticklabels():
        label.set_fontweight(
            TICK_FONT_WEIGHT
        )

    # --------------------------------------------------------
    # Axis spines
    # --------------------------------------------------------

    for spine in ("left", "bottom"):

        ax.spines[spine].set_linewidth(
            AXIS_LINEWIDTH
        )

    for spine in ("top", "right"):

        ax.spines[spine].set_visible(
            False
        )

    # --------------------------------------------------------
    # Reference lines
    # --------------------------------------------------------

    ax.axvline(
        0,
        color=REF_LINE_COLOR,
        linestyle=REF_LINE_STYLE,
        linewidth=REF_LINE_WIDTH,
        alpha=REF_LINE_ALPHA,
        zorder=2
    )

    ax.axhline(
        0,
        color=REF_LINE_COLOR,
        linestyle=REF_LINE_STYLE,
        linewidth=REF_LINE_WIDTH,
        alpha=REF_LINE_ALPHA,
        zorder=2
    )

    # --------------------------------------------------------
    # Legend
    # --------------------------------------------------------

    if SHOW_LEGEND:

        ax.legend(
            frameon=False,
            fontsize=LEGEND_FONT_SIZE,
            loc=LEGEND_LOCATION
        )

    # --------------------------------------------------------
    # Save figure
    # --------------------------------------------------------

    fig.tight_layout()

    output = (
        OUT_DIR
        / f"erp_{channel}_task2-6.png"
    )

    fig.savefig(
        output,
        dpi=DPI,
        bbox_inches="tight",
        facecolor="white"
    )

    plt.close(fig)

    print(f"[OK] Saved: {output}")


# ============================================================
# 7. Main
# ============================================================

def main():

    print("=" * 70)
    print("STEP 2: CHANNEL-LEVEL ERP PLOTTING")
    print("=" * 70)

    print(f"Input directory: {MAT_ROOT}")
    print(f"Output directory: {OUT_DIR}")

    print(f"Tasks: {TASKS}")
    print(f"Channels: {CHANNELS}")
    print(f"Sampling rate: {SAMPLING_RATE} Hz")

    # Validate configuration.
    if SHADE_MODE not in ("sem", "std", "ci95"):

        raise ValueError(
            f"Invalid SHADE_MODE: {SHADE_MODE}"
        )

    if (
        not np.isfinite(SMOOTH_SIGMA)
        or SMOOTH_SIGMA < 0
    ):

        raise ValueError(
            "SMOOTH_SIGMA must be finite and non-negative."
        )

    if (
        not np.isfinite(X_TICK_STEP)
        or X_TICK_STEP <= 0
    ):

        raise ValueError(
            "X_TICK_STEP must be finite and positive."
        )

    # Report Gaussian smoothing settings.
    sigma_ms = (
        SMOOTH_SIGMA
        * 1000.0
        / SAMPLING_RATE
    )

    if SMOOTH_SIGMA > 0:

        print(
            f"Gaussian smoothing: enabled "
            f"(sigma = {SMOOTH_SIGMA:g} samples, "
            f"{sigma_ms:g} ms)"
        )

    else:

        print("Gaussian smoothing: disabled")

    print(f"Shaded band: {SHADE_MODE.upper()}")
    print("-" * 70)

    # Read task-specific ERP data and calculate group statistics.
    results = {}

    for task in TASKS:

        times, data = read_task(task)

        for i, channel in enumerate(CHANNELS):

            mean, band = mean_and_band(
                data[:, i, :]
            )

            results[(channel, task)] = (
                times,
                mean,
                band
            )

    # Determine shared display limits for all three figures.
    xlim, ylim = get_limits(results)

    OUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("-" * 70)

    print(
        f"Shared display limits: "
        f"X={xlim}, Y={ylim}"
    )

    # Generate one figure per channel.
    for channel in CHANNELS:

        plot_channel(
            channel,
            results,
            xlim,
            ylim
        )

    print("=" * 70)
    print("STEP 2 COMPLETED SUCCESSFULLY.")
    print("=" * 70)


if __name__ == "__main__":
    main()