# -*- coding: utf-8 -*-
"""Generate polar plots of saccade direction distributions (Task 1 by default)."""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ============================================================
# 1. Paths and configuration
# ============================================================
PROJECT_ROOT = Path(__file__).resolve().parents[3]
INPUT_ROOT = PROJECT_ROOT / "data" / "et_validation" / "metrics_extraction" / "saccade_directions"
OUTPUT_ROOT = PROJECT_ROOT / "figure" / "et_validation" / "cognitive_indicator" / "saccade_direction"
TASK_LIST = [f"task{i}" for i in range(1, 2)]

INPUT_CSV = {task: INPUT_ROOT / task / "saccade_direction.csv" for task in TASK_LIST}
OUTPUT_DIRS = {task: OUTPUT_ROOT / task for task in TASK_LIST}

# ============================================================
# 2. Data and plotting configuration
# ============================================================
BIN_WIDTH = 15
DIR_COLS = [f"dir_{i}_{i + BIN_WIDTH}" for i in range(0, 360, BIN_WIDTH)]
ANGLES = np.deg2rad([i + BIN_WIDTH / 2 for i in range(0, 360, BIN_WIDTH)])

REQUIRED_COLS = ["scene", "frame_txt", *DIR_COLS]

START_ROW = 0

FIGSIZE = (4, 4)
DPI = 300
BAR_COLOR = "#578FD8"
BAR_ALPHA = 0.90
BAR_WIDTH = np.deg2rad(BIN_WIDTH)

THETA_TICKS = [0, 45, 90, 135, 180, 225, 270, 315]
THETA_LABELS = ["0°", "45°", "90°", "135°", "180°", "225°", "270°", "315°"]

# ============================================================
# 3. Read and validate direction data
# ============================================================
def read_direction_data(csv_path):
    df = pd.read_csv(csv_path)
    missing = [col for col in REQUIRED_COLS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing columns {missing}: {csv_path}")
    for col in DIR_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df

# ============================================================
# 4. Generate one polar plot
# ============================================================
def generate_polar_plot(row, output_dir):
    scene = str(row["scene"])
    frame_txt = str(row["frame_txt"])
    image_id = Path(frame_txt).stem

    vals = row[DIR_COLS].to_numpy(dtype=float)
    if not np.isfinite(vals).any() or np.nansum(vals) <= 0:
        return False

    vals = np.nan_to_num(vals, nan=0.0, posinf=0.0, neginf=0.0)
    vals_closed = np.r_[vals, vals[0]]
    angles_closed = np.r_[ANGLES, ANGLES[0]]

    fig = plt.figure(figsize=FIGSIZE)
    ax = plt.subplot(111, polar=True)

    ax.bar(
        angles_closed[:-1],
        vals_closed[:-1],
        width=BAR_WIDTH,
        bottom=0.0,
        color=BAR_COLOR,
        edgecolor="none",
        linewidth=0.8,
        alpha=BAR_ALPHA,
    )

    # Set zero direction to east and increase clockwise.
    ax.set_theta_zero_location("E")
    ax.set_theta_direction(-1)

    # Configure angular ticks.
    ax.set_thetagrids(THETA_TICKS, labels=THETA_LABELS)
    ax.set_rlabel_position(225)
    ax.tick_params(axis="x", labelsize=16, pad=10)
    ax.grid(alpha=0.25)
    ax.set_yticklabels([])

    # Save polar plot.
    out_path = output_dir / f"{scene}_{image_id}.jpg"
    fig.tight_layout()
    fig.savefig(out_path, dpi=DPI)
    plt.close(fig)

    return True

# ============================================================
# 5. Process one task
# ============================================================
def process_task(task_name, input_csv, output_dir):
    print("\n" + "=" * 60)
    print(f"[TASK] {task_name}")
    print(f"[INPUT] {input_csv}")
    print(f"[OUTPUT] {output_dir}")

    df = read_direction_data(input_csv)
    print(f"[INFO] Total frames: {len(df)}")

    # Preserve the original starting-row selection.
    df = df.iloc[START_ROW:].reset_index(drop=True)
    print(f"[INFO] Frames after row selection: {len(df)}")

    saved_count = 0
    skipped_count = 0

    for i, (_, row) in enumerate(df.iterrows(), 1):
        if i == 1 or i % 20 == 0:
            print(f"  -> Processing {i}/{len(df)}: {row['scene']}_{Path(str(row['frame_txt'])).stem}")

        if generate_polar_plot(row, output_dir):
            saved_count += 1
        else:
            skipped_count += 1

    print(f"[OK] Saved polar plots: {saved_count}")
    print(f"[INFO] Skipped frames: {skipped_count}")
    print(f"[DONE] {task_name}")

# ============================================================
# 6. Main
# ============================================================
def main():
    for task in TASK_LIST:
        if not INPUT_CSV[task].is_file():
            raise FileNotFoundError(f"Input CSV not found: {INPUT_CSV[task]}")

    for task in TASK_LIST:
        OUTPUT_DIRS[task].mkdir(parents=True, exist_ok=True)
        process_task(
            task_name=task,
            input_csv=INPUT_CSV[task],
            output_dir=OUTPUT_DIRS[task],
        )

    print("\n" + "=" * 60)
    print("[ALL FINISHED] Saccade direction validation")
    print("=" * 60)

if __name__ == "__main__":
    main()