# -*- coding: utf-8 -*-
"""
Extract pupil-based eye-tracking features at the subject-scene level.

This script:
1. Reads pupil-related records for all navigation tasks.
2. Computes per-subject accumulative pupil statistics within each stimulus file.
3. Aggregates pupil statistics across all stimulus files within each scene.
4. Exports one subject-scene-level feature table for all tasks.

Features
--------
- n_stimuli        : Number of stimulus files available for a subject within a scene
- stim_duration_s  : Total stimulus duration
- n_pupil_samples  : Total number of valid pupil samples
- mean_pupil       : Mean pupil size
- std_pupil        : Standard deviation of pupil size
- cv_pupil         : Coefficient of variation of pupil size

Input
-----
UrbanNav_Cog/preprocessed_et/<task>/fixation/
    scene-xxxx/
        1.txt
        2.txt
        ...

Each file must include:
- subject_id
- stimuli
- Avg. Pupil Size X / Avg. Pupil Size Y
  or equivalent pupil-size columns

If both pupil columns are available, the pupil value of each row is computed
as the average of the two columns. If only one column is available, that
column is used directly.

Output
------
results/et_features/pupil_features/
    pupil_features_subject_scene_all_tasks.csv
"""

import warnings
from pathlib import Path
import numpy as np
import pandas as pd


TASKS = [f"task{i}" for i in range(1, 7)]

DATA_ROOT = Path("UrbanNav_Cog") / "preprocessed_et"
RESULT_ROOT = Path("results") / "et_features" / "pupil_features"
RESULT_ROOT.mkdir(parents=True, exist_ok=True)

OUT_CSV_SUBJECT_SCENE = RESULT_ROOT / "pupil_features_subject_scene_all_tasks.csv"

STIM_DURATION_S = 1.0

SUBJECT_CANDIDATES = ["subject_id"]
STIMULUS_CANDIDATES = ["stimuli"]

PUPIL_X_CANDIDATES = [
    "Avg. Pupil Size X",
    "Pupil Size X",
    "Avg Pupil Size X",
    "Pupil X",
]

PUPIL_Y_CANDIDATES = [
    "Avg. Pupil Size Y",
    "Pupil Size Y",
    "Avg Pupil Size Y",
    "Pupil Y",
]


def pick_column(df: pd.DataFrame, candidates: list[str]) -> str | None:
    """Return the first matching column name."""
    columns_lower = {col.lower(): col for col in df.columns}

    for candidate in candidates:
        key = candidate.lower()
        if key in columns_lower:
            return columns_lower[key]

    for col in df.columns:
        col_lower = col.lower()
        for candidate in candidates:
            if candidate.lower() in col_lower:
                return col

    return None


def read_table_auto(file_path: Path) -> pd.DataFrame:
    """Read a TXT, TSV, or CSV file with automatic delimiter detection."""
    for sep in ["\t", ",", ";"]:
        try:
            df = pd.read_csv(file_path, sep=sep, engine="python", encoding="utf-8-sig")
            if df.shape[1] >= 3:
                return df
        except Exception:
            pass

    return pd.read_csv(file_path, engine="python", encoding="utf-8-sig")


def to_numeric(series: pd.Series) -> pd.Series:
    """Convert a series to numeric values."""
    return pd.to_numeric(series, errors="coerce")


def infer_scene_name(file_path: Path) -> str:
    """Infer scene identifier from the file path."""
    parent_name = file_path.parent.name

    if parent_name.startswith("scene-"):
        return parent_name

    for part in reversed(file_path.parts):
        if isinstance(part, str) and part.startswith("scene-"):
            return part

    return parent_name


def infer_image_id(file_path: Path) -> str:
    """Extract image identifier from filename."""
    return file_path.stem


def build_stimulus_key(task_name: str, scene_name: str, image_id: str, df: pd.DataFrame) -> str:
    """Build a stimulus identifier."""
    stimulus_col = pick_column(df, STIMULUS_CANDIDATES)

    if stimulus_col is not None:
        values = df[stimulus_col].dropna().astype(str)
        if len(values) > 0:
            return values.iloc[0]

    return f"{task_name}/{scene_name}/{image_id}.jpg"


def build_pupil_series(
    df: pd.DataFrame,
    pupil_x_col: str | None,
    pupil_y_col: str | None,
) -> pd.Series | None:
    """Build a unified pupil-size series from one or two pupil columns."""
    if pupil_x_col is None and pupil_y_col is None:
        return None

    if pupil_x_col is not None:
        df[pupil_x_col] = to_numeric(df[pupil_x_col])

    if pupil_y_col is not None:
        df[pupil_y_col] = to_numeric(df[pupil_y_col])

    if pupil_x_col is not None and pupil_y_col is not None:
        return (df[pupil_x_col] + df[pupil_y_col]) / 2.0

    if pupil_x_col is not None:
        return df[pupil_x_col]

    return df[pupil_y_col]


def process_one_file(task_name: str, file_path: Path) -> list[dict]:
    """
    Compute per-subject accumulative pupil statistics for one stimulus file.

    Returns
    -------
    A list of subject-level rows that can be aggregated later at the subject-scene level.
    """
    df = read_table_auto(file_path)

    subject_col = pick_column(df, SUBJECT_CANDIDATES)
    pupil_x_col = pick_column(df, PUPIL_X_CANDIDATES)
    pupil_y_col = pick_column(df, PUPIL_Y_CANDIDATES)

    if subject_col is None:
        warnings.warn(f"[Skip] Missing subject_id column in {file_path}")
        return []

    if pupil_x_col is None and pupil_y_col is None:
        warnings.warn(f"[Skip] Missing pupil-size columns in {file_path}")
        return []

    df = df.copy()
    df[subject_col] = df[subject_col].astype(str)

    pupil_series = build_pupil_series(df, pupil_x_col, pupil_y_col)
    if pupil_series is None:
        return []

    df["pupil"] = pupil_series
    df = df.dropna(subset=[subject_col, "pupil"])

    if df.empty:
        return []

    scene_name = infer_scene_name(file_path)
    image_id = infer_image_id(file_path)
    stimulus_key = build_stimulus_key(task_name, scene_name, image_id, df)

    rows = []

    for subject_id, group in df.groupby(subject_col, sort=False):
        pupil_values = group["pupil"].to_numpy(dtype=float)
        pupil_values = pupil_values[np.isfinite(pupil_values)]

        n_samples = int(pupil_values.shape[0])
        if n_samples <= 0:
            continue

        rows.append(
            {
                "task": task_name,
                "scene": scene_name,
                "subject_id": str(subject_id),
                "stimulus_key": stimulus_key,
                "n_pupil_samples": n_samples,
                "sum_pupil": float(np.sum(pupil_values)),
                "sum_pupil2": float(np.sum(pupil_values * pupil_values)),
            }
        )

    return rows


def finalize_subject_scene(df_raw: pd.DataFrame) -> pd.DataFrame:
    """Aggregate raw accumulative pupil statistics to the subject-scene level."""
    stimulus_count = (
        df_raw.groupby(["task", "scene", "subject_id"])["stimulus_key"]
        .nunique()
        .rename("n_stimuli")
        .reset_index()
    )

    aggregated = (
        df_raw.groupby(["task", "scene", "subject_id"], as_index=False)
        .agg(
            n_pupil_samples=("n_pupil_samples", "sum"),
            sum_pupil=("sum_pupil", "sum"),
            sum_pupil2=("sum_pupil2", "sum"),
        )
    )

    df = aggregated.merge(stimulus_count, on=["task", "scene", "subject_id"], how="left")
    df["n_stimuli"] = df["n_stimuli"].fillna(0).astype(int)

    df["stim_duration_s"] = df["n_stimuli"] * float(STIM_DURATION_S)

    n = df["n_pupil_samples"].to_numpy(dtype=float)
    mean_pupil = np.where(n > 0, df["sum_pupil"].to_numpy(dtype=float) / n, 0.0)
    ex2 = np.where(n > 0, df["sum_pupil2"].to_numpy(dtype=float) / n, 0.0)
    var_pupil = np.maximum(ex2 - mean_pupil * mean_pupil, 0.0)

    df["mean_pupil"] = mean_pupil
    df["std_pupil"] = np.sqrt(var_pupil)
    df["cv_pupil"] = np.where(df["mean_pupil"] > 0, df["std_pupil"] / df["mean_pupil"], 0.0)

    output_columns = [
        "task",
        "scene",
        "subject_id",
        "n_stimuli",
        "stim_duration_s",
        "n_pupil_samples",
        "mean_pupil",
        "std_pupil",
        "cv_pupil",
    ]

    df = df[output_columns].sort_values(["task", "scene", "subject_id"]).reset_index(drop=True)
    return df


def main() -> None:
    all_rows_raw = []
    total_files = 0
    used_files = 0
    skipped_files = 0

    for task_name in TASKS:
        input_dir = DATA_ROOT / task_name / "fixation"

        if not input_dir.exists():
            warnings.warn(f"[Skip Task] Input directory not found: {input_dir}")
            continue

        scene_dirs = sorted([path for path in input_dir.iterdir() if path.is_dir()])

        if not scene_dirs:
            warnings.warn(f"[Skip Task] No scene directories found: {input_dir}")
            continue

        print(f"[{task_name}] Found {len(scene_dirs)} scene directories under {input_dir}")

        for scene_dir in scene_dirs:
            txt_files = sorted(scene_dir.glob("*.txt"))

            if not txt_files:
                continue

            for txt_file in txt_files:
                total_files += 1
                rows = process_one_file(task_name, txt_file)

                if rows:
                    all_rows_raw.extend(rows)
                    used_files += 1
                else:
                    skipped_files += 1

    print(f"\n[File summary] total={total_files}, used={used_files}, skipped={skipped_files}")

    if len(all_rows_raw) == 0:
        raise RuntimeError("No valid pupil rows were generated.")

    df_raw = pd.DataFrame(all_rows_raw)
    df_output = finalize_subject_scene(df_raw)

    df_output.to_csv(OUT_CSV_SUBJECT_SCENE, index=False)
    print(f"[Saved] {OUT_CSV_SUBJECT_SCENE}")

    print("\n[Preview]")
    print(df_output.head(8).to_string(index=False))


if __name__ == "__main__":
    main()