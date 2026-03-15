# -*- coding: utf-8 -*-
"""
Extract saccade-based eye-tracking features at the subject-scene level.

This script:
1. Reads saccade files for all navigation tasks.
2. Computes per-subject accumulative statistics within each stimulus file.
3. Aggregates saccade statistics across all stimulus files within each scene.
4. Exports one subject-scene-level feature table for all tasks.

Features
--------
- n_stimuli         : Number of stimulus files available for a subject within a scene
- stim_duration_s   : Total stimulus duration
- sacc_count        : Total number of saccades
- sacc_freq_hz      : Mean saccade frequency across the scene
- mean_sacc_dur_ms  : Mean saccade duration
- std_sacc_dur_ms   : Standard deviation of saccade duration
- mean_sacc_amp     : Mean saccade amplitude
- std_sacc_amp      : Standard deviation of saccade amplitude
- mean_sacc_speed   : Mean saccade speed
- std_sacc_speed    : Standard deviation of saccade speed

Input
-----
UrbanNav_Cog/preprocessed_et/<task>/saccade/
    scene-xxxx/
        1.txt
        2.txt
        ...

Each file must include:
- Duration
- Amplitude
- Average Speed
- subject_id
- stimuli

If an event-type column is available, only rows corresponding to saccades
are retained.

Output
------
results/et_features/saccade_features/
    saccade_features_subject_scene_all_tasks.csv
"""

import warnings
from pathlib import Path
import numpy as np
import pandas as pd


TASKS = [f"task{i}" for i in range(1, 7)]

DATA_ROOT = Path("UrbanNav_Cog") / "preprocessed_et"
RESULT_ROOT = Path("results") / "et_features" / "saccade_features"
RESULT_ROOT.mkdir(parents=True, exist_ok=True)

OUT_CSV_SUBJECT_SCENE = RESULT_ROOT / "saccade_features_subject_scene_all_tasks.csv"

STIM_DURATION_S = 1.0

DURATION_CANDIDATES = ["Duration"]
AMPLITUDE_CANDIDATES = ["Amplitude"]
SPEED_CANDIDATES = ["Average Speed", "Avg Speed", "AverageSpeed"]
SUBJECT_CANDIDATES = ["subject_id"]
STIMULUS_CANDIDATES = ["stimuli"]
EVENT_TYPE_CANDIDATES = ["Event Type", "EventType", "Type"]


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
    Compute per-subject accumulative saccade statistics for one stimulus file.

    Returns
    -------
    A list of subject-level rows that can be aggregated later at the subject-scene level.
    """
    df = read_table_auto(file_path)

    duration_col = pick_column(df, DURATION_CANDIDATES)
    amplitude_col = pick_column(df, AMPLITUDE_CANDIDATES)
    speed_col = pick_column(df, SPEED_CANDIDATES)
    subject_col = pick_column(df, SUBJECT_CANDIDATES)
    event_type_col = pick_column(df, EVENT_TYPE_CANDIDATES)

    if duration_col is None or amplitude_col is None or speed_col is None:
        warnings.warn(f"[Skip] Missing required columns in {file_path}")
        return []

    if subject_col is None:
        warnings.warn(f"[Skip] Missing subject_id column in {file_path}")
        return []

    if event_type_col is not None:
        df = df[df[event_type_col].astype(str).str.contains("sacc", case=False, na=False)]

    df = df.copy()
    df[subject_col] = df[subject_col].astype(str)
    df[duration_col] = to_numeric(df[duration_col])
    df[amplitude_col] = to_numeric(df[amplitude_col])
    df[speed_col] = to_numeric(df[speed_col])

    df = df.dropna(subset=[subject_col, duration_col, amplitude_col, speed_col])

    if df.empty:
        return []

    scene_name = infer_scene_name(file_path)
    image_id = infer_image_id(file_path)
    stimulus_key = build_stimulus_key(task_name, scene_name, image_id, df)

    rows = []

    for subject_id, group in df.groupby(subject_col, sort=False):
        n_sacc = int(len(group))
        if n_sacc <= 0:
            continue

        duration_values = group[duration_col].to_numpy(dtype=float)
        amplitude_values = group[amplitude_col].to_numpy(dtype=float)
        speed_values = group[speed_col].to_numpy(dtype=float)

        rows.append(
            {
                "task": task_name,
                "scene": scene_name,
                "subject_id": str(subject_id),
                "stimulus_key": stimulus_key,
                "sacc_n": n_sacc,
                "sum_dur": float(np.nansum(duration_values)),
                "sum_amp": float(np.nansum(amplitude_values)),
                "sum_spd": float(np.nansum(speed_values)),
                "sum_dur2": float(np.nansum(duration_values * duration_values)),
                "sum_amp2": float(np.nansum(amplitude_values * amplitude_values)),
                "sum_spd2": float(np.nansum(speed_values * speed_values)),
            }
        )

    return rows


def finalize_subject_scene(df_raw: pd.DataFrame) -> pd.DataFrame:
    """Aggregate raw accumulative saccade statistics to the subject-scene level."""
    stimulus_count = (
        df_raw.groupby(["task", "scene", "subject_id"])["stimulus_key"]
        .nunique()
        .rename("n_stimuli")
        .reset_index()
    )

    aggregated = (
        df_raw.groupby(["task", "scene", "subject_id"], as_index=False)
        .agg(
            sacc_count=("sacc_n", "sum"),
            sum_dur=("sum_dur", "sum"),
            sum_amp=("sum_amp", "sum"),
            sum_spd=("sum_spd", "sum"),
            sum_dur2=("sum_dur2", "sum"),
            sum_amp2=("sum_amp2", "sum"),
            sum_spd2=("sum_spd2", "sum"),
        )
    )

    df = aggregated.merge(stimulus_count, on=["task", "scene", "subject_id"], how="left")
    df["n_stimuli"] = df["n_stimuli"].fillna(0).astype(int)

    df["stim_duration_s"] = df["n_stimuli"] * float(STIM_DURATION_S)

    n = df["sacc_count"].to_numpy(dtype=float)

    df["mean_sacc_dur_ms"] = np.where(n > 0, df["sum_dur"] / n, 0.0)
    df["mean_sacc_amp"] = np.where(n > 0, df["sum_amp"] / n, 0.0)
    df["mean_sacc_speed"] = np.where(n > 0, df["sum_spd"] / n, 0.0)

    ex2_dur = np.where(n > 0, df["sum_dur2"].to_numpy(dtype=float) / n, 0.0)
    ex2_amp = np.where(n > 0, df["sum_amp2"].to_numpy(dtype=float) / n, 0.0)
    ex2_spd = np.where(n > 0, df["sum_spd2"].to_numpy(dtype=float) / n, 0.0)

    mean_dur = df["mean_sacc_dur_ms"].to_numpy(dtype=float)
    mean_amp = df["mean_sacc_amp"].to_numpy(dtype=float)
    mean_spd = df["mean_sacc_speed"].to_numpy(dtype=float)

    var_dur = np.maximum(ex2_dur - mean_dur * mean_dur, 0.0)
    var_amp = np.maximum(ex2_amp - mean_amp * mean_amp, 0.0)
    var_spd = np.maximum(ex2_spd - mean_spd * mean_spd, 0.0)

    df["std_sacc_dur_ms"] = np.sqrt(var_dur)
    df["std_sacc_amp"] = np.sqrt(var_amp)
    df["std_sacc_speed"] = np.sqrt(var_spd)

    df["sacc_freq_hz"] = np.where(
        df["stim_duration_s"] > 0,
        df["sacc_count"] / df["stim_duration_s"],
        0.0,
    )

    output_columns = [
        "task",
        "scene",
        "subject_id",
        "n_stimuli",
        "stim_duration_s",
        "sacc_count",
        "sacc_freq_hz",
        "mean_sacc_dur_ms",
        "std_sacc_dur_ms",
        "mean_sacc_amp",
        "std_sacc_amp",
        "mean_sacc_speed",
        "std_sacc_speed",
    ]

    df = df[output_columns].sort_values(["task", "scene", "subject_id"]).reset_index(drop=True)
    return df


def main() -> None:
    all_rows_raw = []
    total_files = 0
    used_files = 0
    skipped_files = 0

    for task_name in TASKS:
        input_dir = DATA_ROOT / task_name / "saccade"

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
        raise RuntimeError("No valid saccade rows were generated.")

    df_raw = pd.DataFrame(all_rows_raw)
    df_output = finalize_subject_scene(df_raw)

    df_output.to_csv(OUT_CSV_SUBJECT_SCENE, index=False)
    print(f"[Saved] {OUT_CSV_SUBJECT_SCENE}")

    print("\n[Preview]")
    print(df_output.head(8).to_string(index=False))


if __name__ == "__main__":
    main()