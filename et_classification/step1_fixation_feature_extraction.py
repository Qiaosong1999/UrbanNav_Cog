# -*- coding: utf-8 -*-
"""
Extract fixation-based eye-tracking features at the subject-scene level.

This script:
1. Reads fixation files for all navigation tasks.
2. Computes per-subject accumulative statistics within each stimulus file.
3. Aggregates fixation statistics across all stimulus files within each scene.
4. Exports one subject-scene-level feature table for all tasks.

Features
--------
- n_stimuli         : Number of stimulus files available for a subject within a scene
- stim_duration_s   : Total stimulus duration
- fix_count         : Total number of fixations
- fix_freq_hz       : Mean fixation frequency across the scene
- std_fix_freq_hz   : Standard deviation of stimulus-level fixation frequency
- mean_fix_dur_ms   : Mean fixation duration
- std_fix_dur_ms    : Standard deviation of fixation duration
- fix_dispersion    : Spatial dispersion of fixation coordinates
- fix_std_x         : Standard deviation of fixation x-coordinates
- fix_std_y         : Standard deviation of fixation y-coordinates

Input
-----
UrbanNav_Cog/preprocessed_et/<task>/fixation/
    scene-xxxx/
        1.txt
        2.txt
        ...

Each file must include:
- Duration
- Location X
- Location Y
- subject_id
- stimuli

Output
------
results/et_features/fixation_features/
    fixation_features_subject_scene_all_tasks.csv
"""

import warnings
from pathlib import Path
import numpy as np
import pandas as pd


TASKS = [f"task{i}" for i in range(1, 7)]

DATA_ROOT = Path("UrbanNav_Cog") / "preprocessed_et"
RESULT_ROOT = Path("results") / "et_features" / "fixation_features"
RESULT_ROOT.mkdir(parents=True, exist_ok=True)

OUT_CSV_SUBJECT_SCENE = RESULT_ROOT / "fixation_features_subject_scene_all_tasks.csv"

STIM_DURATION_S = 1.0

DURATION_CANDIDATES = ["Duration"]
X_CANDIDATES = ["Location X"]
Y_CANDIDATES = ["Location Y"]
SUBJECT_CANDIDATES = ["subject_id"]
STIMULUS_CANDIDATES = ["stimuli"]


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


def process_one_file(task_name: str, file_path: Path) -> list[dict]:
    """
    Compute per-subject accumulative statistics for one stimulus file.

    Returns
    -------
    A list of subject-level rows that can be aggregated later at the subject-scene level.
    """
    df = read_table_auto(file_path)

    duration_col = pick_column(df, DURATION_CANDIDATES)
    x_col = pick_column(df, X_CANDIDATES)
    y_col = pick_column(df, Y_CANDIDATES)
    subject_col = pick_column(df, SUBJECT_CANDIDATES)

    if duration_col is None or x_col is None or y_col is None:
        warnings.warn(f"[Skip] Missing required columns in {file_path}")
        return []

    if subject_col is None:
        warnings.warn(f"[Skip] Missing subject_id column in {file_path}")
        return []

    df = df.copy()
    df[duration_col] = to_numeric(df[duration_col])
    df[x_col] = to_numeric(df[x_col])
    df[y_col] = to_numeric(df[y_col])
    df[subject_col] = df[subject_col].astype(str)

    df = df.dropna(subset=[duration_col, x_col, y_col, subject_col])

    if df.empty:
        return []

    scene_name = infer_scene_name(file_path)
    image_id = infer_image_id(file_path)
    stimulus_key = build_stimulus_key(task_name, scene_name, image_id, df)

    rows = []

    for subject_id, group in df.groupby(subject_col, sort=False):
        n_fix = int(len(group))
        if n_fix <= 0:
            continue

        durations = group[duration_col].to_numpy(dtype=float)
        x = group[x_col].to_numpy(dtype=float)
        y = group[y_col].to_numpy(dtype=float)

        sum_dur = float(np.nansum(durations))
        sum_dur2 = float(np.nansum(durations * durations))

        sum_x = float(np.nansum(x))
        sum_y = float(np.nansum(y))
        sum_x2 = float(np.nansum(x * x))
        sum_y2 = float(np.nansum(y * y))

        fix_freq_this_stim = n_fix / float(STIM_DURATION_S)

        rows.append(
            {
                "task": task_name,
                "scene": scene_name,
                "subject_id": str(subject_id),
                "stimulus_key": stimulus_key,
                "fix_n": n_fix,
                "sum_dur_ms": sum_dur,
                "sum_dur2_ms2": sum_dur2,
                "sum_x": sum_x,
                "sum_y": sum_y,
                "sum_x2": sum_x2,
                "sum_y2": sum_y2,
                "fix_freq_stim": fix_freq_this_stim,
            }
        )

    return rows


def finalize_subject_scene(df_raw: pd.DataFrame) -> pd.DataFrame:
    """Aggregate raw accumulative statistics to the subject-scene level."""
    stimulus_count = (
        df_raw.groupby(["task", "scene", "subject_id"])["stimulus_key"]
        .nunique()
        .rename("n_stimuli")
        .reset_index()
    )

    aggregated = (
        df_raw.groupby(["task", "scene", "subject_id"], as_index=False)
        .agg(
            fix_count=("fix_n", "sum"),
            sum_dur_ms=("sum_dur_ms", "sum"),
            sum_dur2_ms2=("sum_dur2_ms2", "sum"),
            sum_x=("sum_x", "sum"),
            sum_y=("sum_y", "sum"),
            sum_x2=("sum_x2", "sum"),
            sum_y2=("sum_y2", "sum"),
        )
    )

    df = aggregated.merge(stimulus_count, on=["task", "scene", "subject_id"], how="left")
    df["n_stimuli"] = df["n_stimuli"].fillna(0).astype(int)

    df["stim_duration_s"] = df["n_stimuli"] * float(STIM_DURATION_S)

    df["mean_fix_dur_ms"] = np.where(
        df["fix_count"] > 0,
        df["sum_dur_ms"] / df["fix_count"],
        0.0,
    )

    n = df["fix_count"].to_numpy(dtype=float)

    ex2_dur = np.where(n > 0, df["sum_dur2_ms2"].to_numpy(dtype=float) / n, 0.0)
    mu_dur = df["mean_fix_dur_ms"].to_numpy(dtype=float)
    var_dur = np.maximum(ex2_dur - mu_dur * mu_dur, 0.0)
    df["std_fix_dur_ms"] = np.sqrt(var_dur)

    mean_x = np.where(n > 0, df["sum_x"].to_numpy(dtype=float) / n, 0.0)
    mean_y = np.where(n > 0, df["sum_y"].to_numpy(dtype=float) / n, 0.0)

    ex2_x = np.where(n > 0, df["sum_x2"].to_numpy(dtype=float) / n, 0.0)
    ex2_y = np.where(n > 0, df["sum_y2"].to_numpy(dtype=float) / n, 0.0)

    var_x = np.maximum(ex2_x - mean_x * mean_x, 0.0)
    var_y = np.maximum(ex2_y - mean_y * mean_y, 0.0)

    df["fix_std_x"] = np.sqrt(var_x)
    df["fix_std_y"] = np.sqrt(var_y)
    df["fix_dispersion"] = np.sqrt(df["fix_std_x"] ** 2 + df["fix_std_y"] ** 2)

    df["fix_freq_hz"] = np.where(
        df["stim_duration_s"] > 0,
        df["fix_count"] / df["stim_duration_s"],
        0.0,
    )

    frequency_std = (
        df_raw.groupby(["task", "scene", "subject_id"])["fix_freq_stim"]
        .std(ddof=0)
        .rename("std_fix_freq_hz")
        .reset_index()
    )

    df = df.merge(frequency_std, on=["task", "scene", "subject_id"], how="left")
    df["std_fix_freq_hz"] = df["std_fix_freq_hz"].fillna(0.0)

    output_columns = [
        "task",
        "scene",
        "subject_id",
        "n_stimuli",
        "stim_duration_s",
        "fix_count",
        "fix_freq_hz",
        "std_fix_freq_hz",
        "mean_fix_dur_ms",
        "std_fix_dur_ms",
        "fix_dispersion",
        "fix_std_x",
        "fix_std_y",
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
        raise RuntimeError("No valid fixation rows were generated.")

    df_raw = pd.DataFrame(all_rows_raw)
    df_output = finalize_subject_scene(df_raw)

    df_output.to_csv(OUT_CSV_SUBJECT_SCENE, index=False)
    print(f"[Saved] {OUT_CSV_SUBJECT_SCENE}")

    print("\n[Preview]")
    print(df_output.head(8).to_string(index=False))


if __name__ == "__main__":
    main()