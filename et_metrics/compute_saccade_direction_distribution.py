# -*- coding: utf-8 -*-
"""
Compute saccade direction distributions for all navigation tasks.

For each image-level saccade file, the script:
1. Computes the saccade direction angle
2. Assigns each saccade to one of 24 angular bins
3. Calculates the proportion of saccades in each bin

Input
-----
UrbanNav_Cog/preprocessed_et/<task>/saccade/
    scene-xxxx/
        1.txt
        2.txt
        ...

Output
------
results/et_metrics/saccade_directions/<task>/
    saccade_direction_distribution.csv
"""

from pathlib import Path
import numpy as np
import pandas as pd


TASKS = [f"task{i}" for i in range(1, 7)]

DATA_ROOT = Path("UrbanNav_Cog") / "preprocessed_et"
RESULT_ROOT = Path("results") / "et_metrics" / "saccade_directions"

DIRECTION_BINS = [
    (0, 15), (15, 30), (30, 45), (45, 60),
    (60, 75), (75, 90), (90, 105), (105, 120),
    (120, 135), (135, 150), (150, 165), (165, 180),
    (180, 195), (195, 210), (210, 225), (225, 240),
    (240, 255), (255, 270), (270, 285), (285, 300),
    (300, 315), (315, 330), (330, 345), (345, 360),
]

BIN_NAMES = [f"dir_{start}_{end}" for start, end in DIRECTION_BINS]

REQUIRED_COLUMNS = [
    "Start Loc.X",
    "Start Loc.Y",
    "End Loc.X",
    "End Loc.Y",
    "stimuli",
    "subject_id",
]


def read_saccade_file(file_path: Path) -> pd.DataFrame | None:
    """Read a tab-delimited saccade file."""
    try:
        return pd.read_csv(file_path, sep="\t")
    except Exception as exc:
        print(f"[Warning] Failed to read {file_path}: {exc}")
        return None


def compute_direction_angles(df: pd.DataFrame) -> np.ndarray:
    """Compute saccade direction angles in degrees within [0, 360)."""
    dx = df["End Loc.X"] - df["Start Loc.X"]
    dy = df["End Loc.Y"] - df["Start Loc.Y"]

    angles = np.degrees(np.arctan2(dy, dx))
    angles = (angles + 360) % 360
    return angles.to_numpy()


def clean_saccade_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean required coordinate columns and remove invalid rows."""
    missing_columns = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_columns:
        return pd.DataFrame()

    for column in ["Start Loc.X", "Start Loc.Y", "End Loc.X", "End Loc.Y"]:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    df = df.dropna(subset=REQUIRED_COLUMNS)
    return df


def process_task(task_name: str) -> None:
    """Compute saccade direction distributions for a single task."""
    input_dir = DATA_ROOT / task_name / "saccade"
    output_dir = RESULT_ROOT / task_name
    output_dir.mkdir(parents=True, exist_ok=True)

    output_csv = output_dir / "saccade_direction_distribution.csv"

    if not input_dir.exists():
        print(f"[Warning] Input directory not found: {input_dir}")
        return

    rows = []
    scene_dirs = sorted([path for path in input_dir.iterdir() if path.is_dir()])

    print("\n==================================================")
    print(f"Task   : {task_name}")
    print(f"Input  : {input_dir}")
    print(f"Output : {output_csv}")
    print(f"Scenes : {len(scene_dirs)}")

    for scene_dir in scene_dirs:
        txt_files = sorted(scene_dir.glob("*.txt"))

        for txt_file in txt_files:
            df = read_saccade_file(txt_file)
            if df is None or df.empty:
                continue

            df = clean_saccade_data(df)
            if df.empty:
                continue

            angles = compute_direction_angles(df)
            n_saccades = len(angles)

            if n_saccades == 0:
                continue

            row = {
                "task": task_name,
                "scene": scene_dir.name,
                "frame_txt": txt_file.name,
                "stimuli": df["stimuli"].iloc[0],
                "n_subjects": int(df["subject_id"].nunique()),
                "n_saccades": int(n_saccades),
            }

            for (start, end), bin_name in zip(DIRECTION_BINS, BIN_NAMES):
                row[bin_name] = float(((angles >= start) & (angles < end)).sum()) / n_saccades

            rows.append(row)

    output_df = pd.DataFrame(rows)
    output_df.to_csv(output_csv, index=False)

    print(f"[Saved] {output_csv}")


def main() -> None:
    print("========== Saccade direction distribution extraction started ==========")
    for task_name in TASKS:
        process_task(task_name)
    print("\nAll tasks have been processed.")


if __name__ == "__main__":
    main()