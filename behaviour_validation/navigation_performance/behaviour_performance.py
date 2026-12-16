# -*- coding: utf-8 -*-
"""
Plot behavioural performance and reaction-time distributions
using dual-axis raincloud plots.

Task 2: Accuracy and reaction time.
Task 3: Absolute distance error and reaction time.
Task 4: Absolute circular angular error and reaction time.
Task 5: ICC(2,1), ICC(2,k), and reaction time.
Task 6: Accuracy and reaction time.

Aggregation levels:
    scene: One observation per scene.
    individual: One observation per participant.
    subject_scene: One observation per participant and scene.

Input:
    data/behavior_validation/navigation_performance/task2_summary.csv
    data/behavior_validation/navigation_performance/task3_summary.csv
    data/behavior_validation/navigation_performance/task4_summary.csv
    data/behavior_validation/navigation_performance/task6_summary.csv
    data/behavior_validation/navigation_performance/task5/*.csv
    data/behavior_validation/navigation_performance/task3/{subject_id}_{scene_name}.csv

Output:
    figure/behavior_validation/navigation_performance/{task}_{aggregation}_behavior.png

All documented paths are relative to the repository root.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
import pingouin as pg
from matplotlib.ticker import FormatStrFormatter, MultipleLocator

# ============================================================
# 1. Paths and configuration
# ============================================================
# Resolve paths from the script location, independent of the working directory.
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[2]
DATA_ROOT = PROJECT_ROOT / "data" / "behavior_validation" / "navigation_performance"
FIGURE_ROOT = PROJECT_ROOT / "figure" / "behavior_validation" / "navigation_performance"

AGG_TYPE = "individual"  # "scene", "individual", or "subject_scene"
TASK_LIST = ["task2", "task3", "task4", "task6"]

CSV_MAP = {
    task: DATA_ROOT / f"{task}_summary.csv"
    for task in TASK_LIST
}
OUT_PNG = {
    task: FIGURE_ROOT / f"{task}_{AGG_TYPE}_behavior.png"
    for task in TASK_LIST
}

# Task 5 input: raw participant-level landmark ratings and reaction times.
# ICC is calculated directly from these files during this script run;
# no intermediate ICC CSV is read or written.
TASK5_RAW_DIR = DATA_ROOT / "task5"
TASK5_OUT_PNG = FIGURE_ROOT / f"task5_{AGG_TYPE}_behavior.png"

# Task 5 uses three distributions while retaining the common figure dimensions.
TASK5_FIG_SIZE = (15.28, 5.5)
TASK5_ICC_YLIM = (-0.2, 1.01)
TASK5_ICC_YTICK_INTERVAL = 0.2
TASK5_X_POSITIONS = [0.88, 1.48, 2.08]
TASK5_X_LIM = (0.48, 2.48)
# Slightly tighter raincloud split for Task 5's three-group layout.
TASK5_OFFSET = 0.10
ICC_FONTSIZE = 28

# ============================================================
# 2. Global font configuration
# ============================================================
mpl.rcParams["font.family"] = "Arial"
mpl.rcParams["font.sans-serif"] = ["Arial"]
mpl.rcParams["pdf.fonttype"] = 42
mpl.rcParams["ps.fonttype"] = 42

# ============================================================
# 3. Task-specific metrics and axis configuration
# ============================================================
PALETTE = ["#4C72B0", "#DD8452", "#C44E52", "#8172B2"]

TASK_CONFIG = {
    "task2": {
        "title": "Task 2",
        "metric": "mean_accuracy",
        "ylabel": "Accuracy",
        "ylim": (0, 1.05),
        "ytick_interval": 0.2,
        "format": "%.1f",
        "color": PALETTE[0],
        "y_jitter": 0.003
    },
    "task3": {
        "title": "Task 3",
        "metric": "mean_abs_diff",
        "ylabel": "Distance error (frames)",
        "ylim": (0, 40),
        "ytick_interval": 10,
        "format": "%.0f",
        "color": PALETTE[1],
        "y_jitter": 0.12
    },
    "task4": {
        "title": "Task 4",
        "metric": "mean_abs_diff",
        "ylabel": "Angular error (°)",
        "ylim": (0, 180),
        "ytick_interval": 45,
        "format": "%.0f",
        "color": PALETTE[2],
        "y_jitter": 0.54
    },
    "task6": {
        "title": "Task 6",
        "metric": "mean_accuracy",
        "ylabel": "Accuracy",
        "ylim": (-0.05, 1.05),
        "ytick_interval": 0.2,
        "format": "%.1f",
        "color": PALETTE[3],
        "y_jitter": 0.003
    }
}

RT_METRIC = "mean_rt"
RT_YLABEL = "Reaction time (s)"
RT_YLIM = (0, 12)
RT_TICK_INTERVAL = 3
RT_FORMAT = "%.1f"
RT_Y_JITTER = 0.003

# All three Task 5 distributions share one colour, distinct from Tasks 2, 3, 4, and 6.
TASK5_COLOR = "#6F9E9A"
TASK5_RT_YLIM = RT_YLIM
TASK5_RT_YTICK_INTERVAL = RT_TICK_INTERVAL

# ============================================================
# 4. Figure and axis styling
# ============================================================
FIG_SIZE = (7.5, 5.5)
DPI = 300

YTICK_FONT_SIZE = 28
YLABEL_FONT_SIZE = 28
XLABEL_FONT_SIZE = 28

# Axis label spacing in points.
LEFT_YLABEL_PAD = 4
RIGHT_YLABEL_PAD = 2
XLABEL_PAD = 10

AXIS_LINEWIDTH = 1.2
TICK_WIDTH = 1.2
XTICK_LENGTH = 10
YTICK_LENGTH = 7
TICK_PAD = 8

SHOW_TITLE = True
SHOW_GRID = False
GRID_ALPHA = 0.18

SHOW_DIVIDER = True
DIVIDER_COLOR = "#B0B0B0"
DIVIDER_LINEWIDTH = 1.0
DIVIDER_ALPHA = 0.65
DIVIDER_STYLE = "--"

# Random-guessing baseline styling.
SHOW_CHANCE_LEVEL = True
CHANCE_LINEWIDTH = 1.5
CHANCE_LINESTYLE = "--"
CHANCE_LINE_ALPHA = 0.9
DISTANCE_RESPONSE_MIN = 0.0
DISTANCE_RESPONSE_MAX = 40.0

# ============================================================
# 5. Raincloud geometry and distribution parameters
# ============================================================
PERFORMANCE_POSITION = 1.0
RT_POSITION = 1.8
X_LIM = (0.55, 2.25)

OFFSET = 0.14
VIOLIN_WIDTH = 0.30
BOX_WIDTH = 0.26

POINT_SIZE = 16
POINT_ALPHA = 0.55
VIOLIN_ALPHA = 0.26
BOX_ALPHA = 0.7

MAX_W = 0.14
MIN_W = 0.02

BOX_LINEWIDTH = 2.0
WHISKER_LINEWIDTH = 2.0
CAP_LINEWIDTH = 2.0
MEDIAN_LINEWIDTH = 2.4
MEDIAN_POINT_SIZE = 42
MEDIAN_COLOR = "white"

WHIS = (5, 95)
RANDOM_SEED = 0

WINSORIZE_TASK6 = False
WINSOR_LOW = 1
WINSOR_HIGH = 99

# ============================================================
# 6. Utility functions
# ============================================================


def winsorize(arr, low=1, high=99):
    """Clip values to the specified percentile range."""
    arr = np.asarray(arr, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return arr
    lo = np.percentile(arr, low)
    hi = np.percentile(arr, high)
    return np.clip(arr, lo, hi)


def _make_half_violin(bodies, centers, side="right"):
    """Convert full violin bodies into half violins."""
    for body, center in zip(bodies, centers):
        verts = body.get_paths()[0].vertices
        if side == "right":
            verts[:, 0] = np.maximum(verts[:, 0], center)
        else:
            verts[:, 0] = np.minimum(verts[:, 0], center)


def _kde_density_at_points(samples, points):
    """Estimate local kernel density for density-dependent point jitter."""
    x = np.asarray(samples, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 2:
        return np.ones_like(points)

    std = np.std(x, ddof=1)
    q75, q25 = np.percentile(x, [75, 25])
    iqr = q75 - q25
    sigma = min(std, iqr / 1.34) if (std > 0 and iqr > 0) else max(std, 1.0)

    h = 0.9 * sigma * n ** (-1 / 5)
    h = h if h > 1e-6 else 1.0

    diffs = (points[:, None] - x[None, :]) / h
    dens = np.exp(-0.5 * diffs ** 2).sum(axis=1)
    dens /= n * h * np.sqrt(2 * np.pi)
    return dens


def _darker(hex_color, factor=0.8):
    """Generate a darker colour for individual data points."""
    h = hex_color.lstrip("#")
    r, g, b = [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    return r * factor, g * factor, b * factor

# ============================================================
# 7. Load subject-by-scene behavioural summaries
# ============================================================


def read_summary(csv_path, metric):
    """Read and validate a subject-by-scene behavioural summary."""
    if not csv_path.is_file():
        raise FileNotFoundError(f"Input CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)
    required = [
        "subject_id", "scene_name", "n_trials",
        metric, RT_METRIC
    ]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in {csv_path.name}: {missing}")
    if df.empty:
        raise ValueError(f"Empty summary CSV: {csv_path.name}")

    df = df[required].copy()

    # Validate participant and scene identifiers.
    for col in ["subject_id", "scene_name"]:
        df[col] = df[col].astype("string").str.strip().str.lower()
        invalid = df[col].isna() | df[col].eq("").fillna(False)
        if invalid.any():
            raise ValueError(f"Missing {col} values in {csv_path.name}")

    # Validate numerical behavioural values.
    for col in ["n_trials", metric, RT_METRIC]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    numeric_valid = np.isfinite(
        df[["n_trials", metric, RT_METRIC]].to_numpy(dtype=float)
    ).all(axis=1)

    if not numeric_valid.all():
        raise ValueError(f"Missing or non-finite behavioural values: {csv_path.name}")

    if df["n_trials"].le(0).any():
        raise ValueError(f"Invalid trial counts: {csv_path.name}")
    if not df["n_trials"].eq(np.floor(df["n_trials"])).all():
        raise ValueError(f"Non-integer trial counts: {csv_path.name}")
    if df[RT_METRIC].lt(0).any():
        raise ValueError(f"Negative reaction times: {csv_path.name}")

    if metric == "mean_accuracy":
        if not df[metric].between(0, 1).all():
            raise ValueError(f"Invalid accuracy values: {csv_path.name}")
    else:
        if df[metric].lt(0).any():
            raise ValueError(f"Negative absolute error values: {csv_path.name}")

    # Reject duplicated participant-by-scene records.
    duplicate_cols = ["subject_id", "scene_name"]
    duplicates = df.duplicated(subset=duplicate_cols, keep=False)

    if duplicates.any():
        examples = df.loc[duplicates, duplicate_cols].drop_duplicates()
        raise ValueError(
            f"Duplicate participant-by-scene records in {csv_path.name}:\n"
            + examples.head(10).to_string(index=False)
        )

    return df

# ============================================================
# 8. Aggregate behavioural performance
# ============================================================


def aggregate_behaviour(df, metric):
    """Aggregate behavioural metrics at the selected analysis level."""
    metrics = [metric, RT_METRIC]

    if AGG_TYPE == "scene":
        # Each observation represents one scene.
        # Participants within a scene receive equal weight.
        grouped = (
            df.groupby("scene_name", as_index=False)[metrics]
            .mean()
            .sort_values("scene_name", kind="mergesort")
        )

    elif AGG_TYPE == "individual":
        # Each observation represents one participant.
        # Scenes completed by a participant receive equal weight.
        grouped = (
            df.groupby("subject_id", as_index=False)[metrics]
            .mean()
            .sort_values("subject_id", kind="mergesort")
        )

    elif AGG_TYPE == "subject_scene":
        # Retain the original participant-by-scene observations.
        grouped = (
            df[["subject_id", "scene_name", *metrics]]
            .copy()
            .sort_values(
                ["scene_name", "subject_id"],
                kind="mergesort"
            )
        )

    else:
        raise ValueError(f"Invalid aggregation type: {AGG_TYPE}")

    performance = grouped[metric].to_numpy(dtype=float)
    reaction_time = grouped[RT_METRIC].to_numpy(dtype=float)

    if len(performance) == 0 or len(reaction_time) == 0:
        raise ValueError("No valid aggregated behavioural observations")

    return performance, reaction_time


def validate_values(values, ylim, metric, task):
    """Check that axis limits cover the plotted observations."""
    if np.any(values < ylim[0]) or np.any(values > ylim[1]):
        raise ValueError(
            f"{task}: {metric} values exceed axis limits {ylim}. "
            f"Observed range: ({values.min():.3f}, {values.max():.3f})"
        )

# ============================================================
# Random-guessing baselines
# ============================================================


def expected_distance_error(gt):
    """Expected absolute error under a continuous uniform response."""
    gt = np.asarray(gt, dtype=float)
    a, b = DISTANCE_RESPONSE_MIN, DISTANCE_RESPONSE_MAX
    if b <= a:
        raise ValueError("Invalid distance response range")
    # The formula also covers ground truth outside the response range.
    inside = ((gt - a) ** 2 + (b - gt) ** 2) / (2 * (b - a))
    return np.where(gt < a, (a + b) / 2 - gt,
                    np.where(gt > b, gt - (a + b) / 2, inside))


def calculate_chance_level(task, df):
    """Calculate the baseline at the same aggregation level as the plot."""
    if task == "task2":
        return 1.0 / 2.0
    if task == "task4":
        return 180.0 / 2.0
    if task == "task6":
        return 1.0 / 3.0
    if task != "task3":
        raise ValueError(f"Unsupported task: {task}")

    # Read only trial files corresponding to the current summary records.
    # This avoids including stale or unrelated trial files.
    records = []
    for row in df.itertuples(index=False):
        path = DATA_ROOT / "task3" / f"{row.subject_id}_{row.scene_name}.csv"
        if not path.is_file():
            raise FileNotFoundError(f"Missing Task 3 trial file: {path}")
        trials = pd.read_csv(path)
        required = {"subject_id", "scene_name", "gt"}
        if not required.issubset(trials.columns):
            raise ValueError(f"Missing trial columns: {path.name}")
        if len(trials) != row.n_trials:
            raise ValueError(f"Trial count mismatch: {path.name}")
        for col in ("subject_id", "scene_name"):
            ids = trials[col].astype("string").str.strip().str.lower()
            if not ids.eq(getattr(row, col)).fillna(False).all():
                raise ValueError(f"Inconsistent {col}: {path.name}")
        gt = pd.to_numeric(trials["gt"], errors="coerce").to_numpy(dtype=float)
        if not np.isfinite(gt).all() or np.any(gt < 0):
            raise ValueError(f"Invalid ground-truth distance: {path.name}")
        records.append({
            "subject_id": row.subject_id,
            "scene_name": row.scene_name,
            "chance_error": float(expected_distance_error(gt).mean())
        })

    baseline = pd.DataFrame(records)
    if AGG_TYPE == "scene":
        values = baseline.groupby("scene_name")["chance_error"].mean()
    elif AGG_TYPE == "individual":
        values = baseline.groupby("subject_id")["chance_error"].mean()
    elif AGG_TYPE == "subject_scene":
        values = baseline["chance_error"]
    else:
        raise ValueError(f"Invalid aggregation type: {AGG_TYPE}")
    return float(values.mean())


# ============================================================
# 9. Draw a single raincloud distribution
# ============================================================


def plot_raincloud(ax, data, position, color, y_jitter, rng, offset=None):
    """Draw a half violin, boxplot and density-jittered observations.

    offset controls the horizontal separation between the boxplot and
    the half-violin/point-cloud layer. It can be adjusted per task.
    """
    data = np.asarray(data, dtype=float)
    data = data[np.isfinite(data)]

    if len(data) == 0:
        raise ValueError("Cannot plot an empty distribution")

    local_offset = OFFSET if offset is None else offset
    violin_position = position + local_offset
    box_position = position - local_offset

    # Half violin.
    if len(data) > 1 and np.ptp(data) > 0:
        violin = ax.violinplot(
            [data],
            positions=[violin_position],
            widths=VIOLIN_WIDTH,
            showextrema=False
        )

        _make_half_violin(
            violin["bodies"],
            [violin_position],
            side="right"
        )

        for body in violin["bodies"]:
            body.set_facecolor(color)
            body.set_alpha(VIOLIN_ALPHA)
            body.set_edgecolor("none")
            body.set_zorder(1)

    # Boxplot.
    bp = ax.boxplot(
        [data],
        positions=[box_position],
        widths=BOX_WIDTH,
        patch_artist=True,
        showfliers=False,
        whis=WHIS,
        notch=False,
        manage_ticks=False,
        zorder=2
    )

    for box in bp["boxes"]:
        box.set(
            facecolor=color,
            edgecolor=color,
            linewidth=BOX_LINEWIDTH,
            alpha=BOX_ALPHA
        )

    for whisker in bp["whiskers"]:
        whisker.set(
            color=color,
            linewidth=WHISKER_LINEWIDTH
        )

    for cap in bp["caps"]:
        cap.set(
            color=color,
            linewidth=CAP_LINEWIDTH
        )

    for median in bp["medians"]:
        median.set(
            color=MEDIAN_COLOR,
            linewidth=MEDIAN_LINEWIDTH
        )

    # Density-dependent scatter points.
    density = _kde_density_at_points(data, data)
    density /= density.max() if density.max() > 0 else 1

    x = violin_position + rng.random(len(data)) * (
        MIN_W + density * MAX_W
    )
    y_plot = data + rng.normal(0, y_jitter, len(data))

    # Keep jittered points within the visible axis range.
    y_min, y_max = ax.get_ylim()
    y_plot = np.clip(y_plot, y_min, y_max)

    ax.scatter(
        x,
        y_plot,
        s=POINT_SIZE,
        alpha=POINT_ALPHA,
        c=[_darker(color)],
        edgecolors="none",
        zorder=3
    )

    # White median marker.
    ax.scatter(
        box_position,
        np.median(data),
        s=MEDIAN_POINT_SIZE,
        c=MEDIAN_COLOR,
        edgecolors="none",
        zorder=5
    )

# ============================================================
# 10. Configure dual y-axes
# ============================================================


def configure_axes(ax_left, ax_right, config):
    """Configure independent performance and reaction-time axes."""
    # Left y-axis: behavioural performance.
    ax_left.set_ylim(*config["ylim"])
    ax_left.set_ylabel(
        config["ylabel"],
        fontsize=YLABEL_FONT_SIZE,
        fontweight="bold",
        labelpad=LEFT_YLABEL_PAD
    )
    ax_left.yaxis.set_major_locator(
        MultipleLocator(config["ytick_interval"])
    )
    ax_left.yaxis.set_major_formatter(
        FormatStrFormatter(config["format"])
    )

    # Right y-axis: reaction time.
    ax_right.set_ylim(*RT_YLIM)
    ax_right.set_ylabel(
        RT_YLABEL,
        fontsize=YLABEL_FONT_SIZE,
        fontweight="bold",
        labelpad=RIGHT_YLABEL_PAD
    )
    ax_right.yaxis.set_major_locator(
        MultipleLocator(RT_TICK_INTERVAL)
    )
    ax_right.yaxis.set_major_formatter(
        FormatStrFormatter(RT_FORMAT)
    )

    # Shared x-axis with ticks but without category labels.
    ax_left.set_xlim(*X_LIM)
    ax_left.set_xticks([PERFORMANCE_POSITION, RT_POSITION])
    ax_left.tick_params(
        axis="x",
        which="major",
        bottom=True,
        top=False,
        labelbottom=False,
        width=TICK_WIDTH,
        length=XTICK_LENGTH,
        pad=TICK_PAD
    )

    # Axis line widths.
    for spine in ["left", "bottom", "top"]:
        ax_left.spines[spine].set_linewidth(AXIS_LINEWIDTH)

    ax_left.spines["right"].set_visible(False)
    ax_right.spines["right"].set_linewidth(AXIS_LINEWIDTH)
    ax_right.spines["left"].set_visible(False)
    ax_right.spines["bottom"].set_visible(False)
    ax_right.spines["top"].set_visible(False)

    # Independent y-axis ticks.
    for ax in [ax_left, ax_right]:
        ax.tick_params(
            axis="y",
            width=TICK_WIDTH,
            length=YTICK_LENGTH,
            labelsize=YTICK_FONT_SIZE,
            pad=TICK_PAD
        )

    # Keep the secondary axis transparent.
    ax_right.patch.set_visible(False)

    # Optional horizontal gridlines.
    ax_left.set_axisbelow(True)
    if SHOW_GRID:
        ax_left.grid(
            True,
            axis="y",
            alpha=GRID_ALPHA
        )
    else:
        ax_left.grid(False)

    ax_right.grid(False)

    # Separate performance and reaction-time distributions.
    if SHOW_DIVIDER:
        divider_position = (
            PERFORMANCE_POSITION + RT_POSITION
        ) / 2

        ax_left.axvline(
            divider_position,
            color=DIVIDER_COLOR,
            linewidth=DIVIDER_LINEWIDTH,
            linestyle=DIVIDER_STYLE,
            alpha=DIVIDER_ALPHA,
            zorder=0
        )

    # Place the task title below the x-axis.
    if SHOW_TITLE:
        ax_left.set_xlabel(
            config["title"],
            fontsize=XLABEL_FONT_SIZE,
            fontweight="bold",
            labelpad=XLABEL_PAD
        )

# ============================================================
# 11. Plot behavioural performance and reaction time
# ============================================================


def plot_task(task, performance, reaction_time, chance_level):
    """Plot one task using independent left and right y-axes."""
    config = TASK_CONFIG[task]
    color = config["color"]

    validate_values(
        performance,
        config["ylim"],
        config["metric"],
        task
    )
    validate_values(
        reaction_time,
        RT_YLIM,
        RT_METRIC,
        task
    )

    fig, ax_left = plt.subplots(figsize=FIG_SIZE)
    ax_right = ax_left.twinx()

    configure_axes(ax_left, ax_right, config)
    rng = np.random.default_rng(RANDOM_SEED)

    # Behavioural performance on the left y-axis.
    plot_raincloud(
        ax=ax_left,
        data=performance,
        position=PERFORMANCE_POSITION,
        color=color,
        y_jitter=config["y_jitter"],
        rng=rng
    )

    # Reaction time on the right y-axis.
    # Both distributions use the same task-specific colour.
    plot_raincloud(
        ax=ax_right,
        data=reaction_time,
        position=RT_POSITION,
        color=color,
        y_jitter=RT_Y_JITTER,
        rng=rng
    )

    # Chance-level reference line on the performance half only.
    if SHOW_CHANCE_LEVEL:
        validate_values(np.array([chance_level]), config["ylim"],
                        "chance_level", task)
        ax_left.hlines(
            y=chance_level,
            xmin=X_LIM[0],
            xmax=(PERFORMANCE_POSITION + RT_POSITION) / 2,
            color=_darker(color),
            linewidth=CHANCE_LINEWIDTH,
            linestyle=CHANCE_LINESTYLE,
            alpha=CHANCE_LINE_ALPHA,
            zorder=4
        )

    out_path = OUT_PNG[task]
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig.tight_layout()
    fig.savefig(
        out_path,
        dpi=DPI,
        bbox_inches="tight",
        facecolor="white"
    )
    plt.close(fig)

    print(f"[OK] Saved: {out_path.relative_to(PROJECT_ROOT)}")

# ============================================================
# 12. Descriptive statistics
# ============================================================


def print_statistics(values, label):
    """Print descriptive statistics for the plotted observations."""
    values = np.asarray(values, dtype=float)

    mean = np.mean(values)
    median = np.median(values)
    std = np.std(values, ddof=1) if len(values) > 1 else np.nan
    minimum = np.min(values)
    maximum = np.max(values)

    print(
        f"{label}: "
        f"n={len(values)}, "
        f"mean={mean:.3f}, "
        f"SD={std:.3f}, "
        f"median={median:.3f}, "
        f"min={minimum:.3f}, "
        f"max={maximum:.3f}"
    )


# ============================================================
# 13. Task 5: ICC and reaction-time distributions
# ============================================================


def calculate_task5_icc(raw_dir):
    """Calculate scene-level ICC(2,1) and ICC(2,k) directly from raw ratings.

    Ratings are filtered to the valid 1-7 range before scene-wise analysis.
    No ICC result CSV or other intermediate result file is created.
    """
    if not raw_dir.is_dir():
        raise FileNotFoundError(f"Task 5 raw data directory not found: {raw_dir}")

    files = sorted(raw_dir.rglob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No Task 5 trial-level CSV files found: {raw_dir}")

    required_cols = ["subject_id", "scene_name", "landmark_name", "response"]
    frames = []

    for csv_path in files:
        temp = pd.read_csv(csv_path)
        missing = [col for col in required_cols if col not in temp.columns]
        if missing:
            raise ValueError(
                f"Missing columns in Task 5 rating file {csv_path.name}: {missing}"
            )
        frames.append(temp[required_cols].copy())

    ratings_df = pd.concat(frames, ignore_index=True)

    for col in ["subject_id", "scene_name", "landmark_name"]:
        ratings_df[col] = ratings_df[col].astype("string").str.strip()

    ratings_df["scene_name"] = ratings_df["scene_name"].str.lower()
    ratings_df["response"] = pd.to_numeric(
        ratings_df["response"], errors="coerce"
    )

    # Retain complete required fields and scores from 1 to 7.
    ratings_df = ratings_df.dropna(subset=required_cols).copy()
    ratings_df = ratings_df[ratings_df["response"].between(1, 7)].copy()

    if ratings_df.empty:
        raise ValueError("No valid Task 5 landmark ratings (1-7) found.")

    duplicate_mask = ratings_df.duplicated(
        ["scene_name", "landmark_name", "subject_id"], keep=False
    )
    if duplicate_mask.any():
        examples = ratings_df.loc[
            duplicate_mask,
            ["scene_name", "landmark_name", "subject_id"]
        ].drop_duplicates().head(10)
        raise ValueError(
            "Duplicate Task 5 ratings found for the same scene, landmark, "
            "and participant. Examples:\n" + examples.to_string(index=False)
        )

    results = []
    failed_scenes = []

    for scene, group in ratings_df.groupby("scene_name", sort=True):
        matrix = group.pivot(
            index="landmark_name",
            columns="subject_id",
            values="response"
        )

        n_landmarks, n_subjects = matrix.shape

        if matrix.isna().any().any():
            failed_scenes.append((scene, "Incomplete rating matrix"))
            continue

        if n_landmarks < 2 or n_subjects < 2:
            failed_scenes.append((scene, "Insufficient landmarks or participants"))
            continue

        scene_ratings = group[
            ["landmark_name", "subject_id", "response"]
        ].copy()

        try:
            icc_table = pg.intraclass_corr(
                data=scene_ratings,
                targets="landmark_name",
                raters="subject_id",
                ratings="response",
                nan_policy="raise"
            )

            single_rows = icc_table[
                icc_table["Type"].isin(["ICC2", "ICC(A,1)"])
            ]
            average_rows = icc_table[
                icc_table["Type"].isin(["ICC2k", "ICC(A,k)"])
            ]

            if single_rows.empty or average_rows.empty:
                raise ValueError(
                    "Unexpected ICC types: "
                    f"{icc_table['Type'].tolist()}"
                )

            icc21 = float(single_rows.iloc[0]["ICC"])
            icc2k = float(average_rows.iloc[0]["ICC"])

            if not np.isfinite([icc21, icc2k]).all():
                raise ValueError("Non-finite ICC estimate")

            results.append({
                "scene_name": scene,
                "n_landmarks": n_landmarks,
                "n_subjects": n_subjects,
                "n_ratings": len(group),
                "ICC_2_1": icc21,
                "ICC_2_k": icc2k
            })

        except Exception as exc:
            failed_scenes.append((scene, str(exc)))

    if not results:
        details = "\n".join(
            f"  {scene}: {reason}" for scene, reason in failed_scenes[:20]
        )
        raise ValueError(
            "No valid scene-level ICC results were calculated."
            + (f"\nFailed scenes:\n{details}" if details else "")
        )

    icc_df = pd.DataFrame(results).sort_values(
        "scene_name", kind="mergesort"
    ).reset_index(drop=True)

    print(f"Task 5 rating files: {len(files)}")
    print(f"Task 5 valid ratings: {len(ratings_df)}")
    print(f"Task 5 scenes with valid ICC: {len(icc_df)}")
    print(f"Task 5 scenes skipped: {len(failed_scenes)}")
    for scene, reason in failed_scenes:
        print(f"  [ICC SKIP] {scene}: {reason}")

    return ratings_df, icc_df, failed_scenes


def read_task5_rt(raw_dir):
    """Read Task 5 trial-level files and aggregate RT at AGG_TYPE level."""
    if not raw_dir.is_dir():
        raise FileNotFoundError(f"Task 5 raw data directory not found: {raw_dir}")

    files = sorted(raw_dir.glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No Task 5 trial-level CSV files found: {raw_dir}")

    required = ["subject_id", "scene_name", "rt"]
    frames = []

    for csv_path in files:
        df = pd.read_csv(csv_path)
        if df.empty:
            continue

        missing = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError(
                f"Missing columns in Task 5 file {csv_path.name}: {missing}"
            )

        df = df[required].copy()
        df["subject_id"] = (
            df["subject_id"].astype("string").str.strip().str.lower()
        )
        df["scene_name"] = (
            df["scene_name"].astype("string").str.strip().str.lower()
        )
        df["rt"] = pd.to_numeric(df["rt"], errors="coerce")

        if df[["subject_id", "scene_name", "rt"]].isna().any().any():
            raise ValueError(f"Missing Task 5 RT values in {csv_path.name}")
        if df["subject_id"].eq("").any() or df["scene_name"].eq("").any():
            raise ValueError(f"Empty identifiers in {csv_path.name}")
        if not np.isfinite(df["rt"].to_numpy(dtype=float)).all():
            raise ValueError(f"Non-finite RT values in {csv_path.name}")
        if df["rt"].lt(0).any():
            raise ValueError(f"Negative RT values in {csv_path.name}")

        frames.append(df)

    if not frames:
        raise ValueError("All Task 5 trial-level CSV files are empty.")

    all_rt = pd.concat(frames, ignore_index=True)

    if AGG_TYPE == "individual":
        grouped = (
            all_rt.groupby("subject_id", as_index=False)["rt"]
            .mean()
            .sort_values("subject_id", kind="mergesort")
        )
    elif AGG_TYPE == "scene":
        grouped = (
            all_rt.groupby("scene_name", as_index=False)["rt"]
            .mean()
            .sort_values("scene_name", kind="mergesort")
        )
    elif AGG_TYPE == "subject_scene":
        grouped = (
            all_rt.groupby(["subject_id", "scene_name"], as_index=False)["rt"]
            .mean()
            .sort_values(["scene_name", "subject_id"], kind="mergesort")
        )
    else:
        raise ValueError(f"Invalid aggregation type: {AGG_TYPE}")

    values = grouped["rt"].to_numpy(dtype=float)
    if len(values) == 0:
        raise ValueError("No Task 5 RT observations after aggregation.")

    return all_rt, grouped, values


def plot_task5(icc_df, rt_values):
    """Plot single-rater ICC, average-rater ICC, and RT on dual y-axes."""
    icc21 = icc_df["ICC_2_1"].to_numpy(dtype=float)
    icc2k = icc_df["ICC_2_k"].to_numpy(dtype=float)

    for label, values in [("ICC(2,1)", icc21), ("ICC(2,k)", icc2k)]:
        if not np.isfinite(values).all():
            raise ValueError(f"Non-finite values in Task 5 {label}.")

    # ICC estimates can be negative; extend the lower limit when necessary.
    observed_min = float(min(np.min(icc21), np.min(icc2k)))
    icc_ymin = min(
        TASK5_ICC_YLIM[0],
        np.floor(observed_min / TASK5_ICC_YTICK_INTERVAL)
        * TASK5_ICC_YTICK_INTERVAL
    )
    icc_ymax = TASK5_ICC_YLIM[1]

    validate_values(
        rt_values, TASK5_RT_YLIM, "Task 5 reaction time", "task5"
    )

    fig, ax_left = plt.subplots(figsize=TASK5_FIG_SIZE)
    ax_right = ax_left.twinx()

    # Left axis: intraclass correlation coefficients.
    ax_left.set_ylim(icc_ymin, icc_ymax)
    ax_left.set_ylabel(
        "ICC",
        fontsize=YLABEL_FONT_SIZE,
        fontweight="bold",
        labelpad=LEFT_YLABEL_PAD
    )
    ax_left.yaxis.set_major_locator(
        MultipleLocator(TASK5_ICC_YTICK_INTERVAL)
    )
    ax_left.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))

    # Right axis: reaction time.
    ax_right.set_ylim(*TASK5_RT_YLIM)
    ax_right.set_ylabel(
        RT_YLABEL,
        fontsize=YLABEL_FONT_SIZE,
        fontweight="bold",
        labelpad=RIGHT_YLABEL_PAD
    )
    ax_right.yaxis.set_major_locator(
        MultipleLocator(TASK5_RT_YTICK_INTERVAL)
    )
    ax_right.yaxis.set_major_formatter(FormatStrFormatter(RT_FORMAT))

    # Hide all x-tick text, consistent with the other task figures.
    ax_left.set_xlim(*TASK5_X_LIM)
    ax_left.set_xticks(TASK5_X_POSITIONS)
    ax_left.tick_params(
        axis="x",
        which="major",
        bottom=True,
        top=False,
        labelbottom=False,
        width=TICK_WIDTH,
        length=XTICK_LENGTH,
        pad=TICK_PAD
    )

    # Identify the two ICC distributions below the rainclouds,
    # without using x-tick labels.
    ax_left.text(
        TASK5_X_POSITIONS[0], 0.025, "Single-rater",
        transform=ax_left.get_xaxis_transform(),
        ha="center", va="bottom",
        fontsize=ICC_FONTSIZE, fontweight="bold"
    )
    ax_left.text(
        TASK5_X_POSITIONS[1], 0.025, "Average-rater",
        transform=ax_left.get_xaxis_transform(),
        ha="center", va="bottom",
        fontsize=ICC_FONTSIZE, fontweight="bold"
    )

    # Match the task-name x-axis label used in the other tasks.
    ax_left.set_xlabel(
        "Task 5",
        fontsize=XLABEL_FONT_SIZE,
        fontweight="bold",
        labelpad=XLABEL_PAD
    )

    for spine in ["left", "bottom", "top"]:
        ax_left.spines[spine].set_linewidth(AXIS_LINEWIDTH)
    ax_left.spines["right"].set_visible(False)
    ax_right.spines["right"].set_linewidth(AXIS_LINEWIDTH)
    ax_right.spines["left"].set_visible(False)
    ax_right.spines["bottom"].set_visible(False)
    ax_right.spines["top"].set_visible(False)
    ax_right.patch.set_visible(False)

    for ax in [ax_left, ax_right]:
        ax.tick_params(
            axis="y",
            width=TICK_WIDTH,
            length=YTICK_LENGTH,
            labelsize=YTICK_FONT_SIZE,
            pad=TICK_PAD
        )

    ax_left.set_axisbelow(True)
    ax_left.grid(False)
    ax_right.grid(False)

    rng = np.random.default_rng(RANDOM_SEED)

    # Both ICC distributions use the left y-axis.
    plot_raincloud(
        ax=ax_left,
        data=icc21,
        position=TASK5_X_POSITIONS[0],
        color=TASK5_COLOR,
        y_jitter=0.003,
        rng=rng,
        offset=TASK5_OFFSET
    )
    plot_raincloud(
        ax=ax_left,
        data=icc2k,
        position=TASK5_X_POSITIONS[1],
        color=TASK5_COLOR,
        y_jitter=0.003,
        rng=rng,
        offset=TASK5_OFFSET
    )

    # Reaction-time distribution uses the right y-axis.
    plot_raincloud(
        ax=ax_right,
        data=rt_values,
        position=TASK5_X_POSITIONS[2],
        color=TASK5_COLOR,
        y_jitter=RT_Y_JITTER,
        rng=rng,
        offset=TASK5_OFFSET
    )

    # Divider between ICC measures and reaction time.
    if SHOW_DIVIDER:
        ax_left.axvline(
            (TASK5_X_POSITIONS[1] + TASK5_X_POSITIONS[2]) / 2,
            color=DIVIDER_COLOR,
            linewidth=DIVIDER_LINEWIDTH,
            linestyle=DIVIDER_STYLE,
            alpha=DIVIDER_ALPHA,
            zorder=0
        )

    TASK5_OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(
        TASK5_OUT_PNG,
        dpi=DPI,
        bbox_inches="tight",
        facecolor="white"
    )
    plt.close(fig)

    print(f"[OK] Saved: {TASK5_OUT_PNG.relative_to(PROJECT_ROOT)}")


# 14. Main processing
# ============================================================


def main():
    if AGG_TYPE not in {"scene", "individual", "subject_scene"}:
        raise ValueError(f"Invalid aggregation type: {AGG_TYPE}")

    for csv_path in CSV_MAP.values():
        if not csv_path.is_file():
            raise FileNotFoundError(f"Input CSV not found: {csv_path}")

    FIGURE_ROOT.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("Behavioural performance and reaction-time distributions")
    print(f"Aggregation level: {AGG_TYPE}")
    print(f"Input: {DATA_ROOT.relative_to(PROJECT_ROOT)}")
    print(f"Output: {FIGURE_ROOT.relative_to(PROJECT_ROOT)}")
    print("=" * 60)

    # Tasks 2, 3, 4, and 6: original dual-axis figures.
    for task in TASK_LIST:
        config = TASK_CONFIG[task]
        metric = config["metric"]

        df = read_summary(CSV_MAP[task], metric)
        performance, reaction_time = aggregate_behaviour(df, metric)

        print(f"\n[{config['title']}]")
        print(f"Input summary: {CSV_MAP[task].name}")
        print(f"Participants: {df['subject_id'].nunique()}")
        print(f"Scenes: {df['scene_name'].nunique()}")
        print(f"Subject-by-scene records: {len(df)}")
        print(f"Total trials: {int(df['n_trials'].sum())}")

        if task == "task6" and WINSORIZE_TASK6:
            performance = winsorize(
                performance, WINSOR_LOW, WINSOR_HIGH
            )
            reaction_time = winsorize(
                reaction_time, WINSOR_LOW, WINSOR_HIGH
            )
            print(
                f"[INFO] Winsorisation applied: "
                f"{WINSOR_LOW}th–{WINSOR_HIGH}th percentiles"
            )

        print_statistics(performance, config["ylabel"])
        print_statistics(reaction_time, RT_YLABEL)

        chance_level = calculate_chance_level(task, df)
        print(f"Chance level: {chance_level:.4f}")

        plot_task(task, performance, reaction_time, chance_level)

    # Task 5: calculate ICC directly from raw ratings, without writing result files.
    print("\n[Task 5]")
    task5_ratings, icc_df, failed_icc_scenes = calculate_task5_icc(
        TASK5_RAW_DIR
    )
    task5_rt_all, task5_rt_grouped, task5_rt_values = read_task5_rt(
        TASK5_RAW_DIR
    )

    print(f"Task 5 RT records: {len(task5_rt_all)}")
    print(f"Task 5 RT observations ({AGG_TYPE}): {len(task5_rt_values)}")

    print_statistics(icc_df["ICC_2_1"].to_numpy(dtype=float), "ICC(2,1)")
    print_statistics(icc_df["ICC_2_k"].to_numpy(dtype=float), "ICC(2,k)")
    print_statistics(task5_rt_values, RT_YLABEL)

    plot_task5(icc_df, task5_rt_values)

    print("=" * 60)
    print("[DONE] Figures for Tasks 2–6 generated.")


if __name__ == "__main__":
    main()