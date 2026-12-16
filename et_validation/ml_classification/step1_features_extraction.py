# -*- coding: utf-8 -*-
"""Unified eye-tracking feature extraction for Task 1 to Task 6.

Task 2 uses the row-level expriment_scene field as the experimental route
identifier. Other tasks retain the source-scene directory identifier.
All output tables retain the original task, scene, subject_id schema.
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# 1. Project paths and configuration
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[3]
ET_ROOT = PROJECT_ROOT / "UrbanNav_Cog" / "preprocessed_et"
OUTPUT_ROOT = PROJECT_ROOT / "data" / "et_validation" / "ml_classification" / "et_features"

TASKS = [f"task{i}" for i in range(1, 7)]
STIM_DURATION_S = 1.0

FIXATION_DIR_NAME = "fixation"
PUPIL_DIR_NAME = "fixation"
SACCADE_DIR_NAME = "saccade"

FIXATION_OUTPUT = OUTPUT_ROOT / "fixation_features_subject_scene_all_tasks.csv"
PUPIL_OUTPUT = OUTPUT_ROOT / "pupil_features_subject_scene_all_tasks.csv"
SACCADE_OUTPUT = OUTPUT_ROOT / "saccade_features_subject_scene_all_tasks.csv"
MERGED_OUTPUT = OUTPUT_ROOT / "et_features_subject_scene_all_tasks.csv"

OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. Source TXT columns
#    These names follow the TXT-reading scripts.
# ============================================================

SUBJECT_COLUMN = "Participant"
STIMULUS_COLUMN = "stimuli"
EXPERIMENT_SCENE_COLUMN = "expriment_scene"

FIXATION_DURATION_COLUMN = "Duration"
FIXATION_X_COLUMN = "Fixation Position X [px]"
FIXATION_Y_COLUMN = "Fixation Position Y [px]"
PUPIL_DIAMETER_COLUMN = "Fixation Average Pupil Diameter [mm]"

SACCADE_DURATION_COLUMN = "Duration"
SACCADE_AMPLITUDE_COLUMN = "Saccade Amplitude [°]"
SACCADE_SPEED_COLUMN = "Saccade Velocity Average [°/s]"

EVENT_TYPE_CANDIDATES = ["Event Type", "EventType", "Type"]


# ============================================================
# 3. Shared utilities
# ============================================================

def read_table_auto(file_path):
    """Read a TXT, TSV, or CSV file with automatic delimiter detection."""
    for separator in ["\t", ",", ";"]:
        try:
            dataframe = pd.read_csv(
                file_path,
                sep=separator,
                engine="python",
                encoding="utf-8-sig"
            )
            if dataframe.shape[1] >= 3:
                return dataframe
        except Exception:
            pass

    return pd.read_csv(
        file_path,
        engine="python",
        encoding="utf-8-sig"
    )


def to_numeric(series):
    return pd.to_numeric(series, errors="coerce")


def infer_scene_name(file_path):
    """Infer scene identifier from the input file path."""
    if file_path.parent.name.startswith("scene-"):
        return file_path.parent.name

    for part in reversed(file_path.parts):
        if str(part).startswith("scene-"):
            return str(part)

    return file_path.parent.name


def infer_image_id(file_path):
    return file_path.stem


def get_stimulus_key(task_name, scene_name, file_path, dataframe):
    """Use the stimulus column when available; otherwise use the file identity."""
    if STIMULUS_COLUMN in dataframe.columns:
        values = dataframe[STIMULUS_COLUMN].dropna().astype(str)
        if not values.empty:
            return values.iloc[0]

    return f"{task_name}/{scene_name}/{infer_image_id(file_path)}"


def validate_task2_scene(task_name, file_path, dataframe):
    """Fail fast if the Task 2 experimental-route metadata is missing or invalid."""
    if task_name != "task2":
        return
    if EXPERIMENT_SCENE_COLUMN not in dataframe.columns:
        raise ValueError(
            f"Missing Task 2 column '{EXPERIMENT_SCENE_COLUMN}': {file_path}. "
            "Use the released preprocessed Task 2 data with experimental-scene labels."
        )
    scenes = dataframe[EXPERIMENT_SCENE_COLUMN].astype("string").str.strip()
    invalid = ~scenes.str.fullmatch(r"scene-\d+", na=False)
    if invalid.any():
        raise ValueError(
            f"Invalid Task 2 experimental scene in {file_path}: "
            f"{scenes[invalid].unique().tolist()}"
        )
    dataframe[EXPERIMENT_SCENE_COLUMN] = scenes


def iter_subject_scene_groups(task_name, file_path, dataframe):
    """Yield one subject/experimental-scene/stimulus group at a time.

    A Task 2 source-image file can contain several experimental scenes.
    Split rows by experimental scene, participant and stimulus before
    calculating any per-stimulus statistics. Other tasks are unchanged.
    """
    if task_name == "task2":
        stimulus = dataframe[STIMULUS_COLUMN].astype("string").str.strip()
        invalid = stimulus.isna() | stimulus.eq("")
        if invalid.any():
            raise ValueError(f"Missing Task 2 stimulus identifier: {file_path}")
        for (scene, subject_id, stimulus_key), group in dataframe.groupby(
            [EXPERIMENT_SCENE_COLUMN, SUBJECT_COLUMN, STIMULUS_COLUMN],
            sort=False
        ):
            yield str(scene), str(subject_id), str(stimulus_key), group
    else:
        scene = infer_scene_name(file_path)
        stimulus_key = get_stimulus_key(task_name, scene, file_path, dataframe)
        for subject_id, group in dataframe.groupby(SUBJECT_COLUMN, sort=False):
            yield scene, str(subject_id), stimulus_key, group


def collect_files(input_dir):
    """Collect supported event files recursively."""
    files = []
    for pattern in ["**/*.txt", "**/*.tsv", "**/*.csv"]:
        files.extend(input_dir.glob(pattern))
    return sorted(path for path in set(files) if path.is_file())


def require_columns(dataframe, required_columns, file_path, modality):
    missing = [
        column for column in required_columns
        if column not in dataframe.columns
    ]
    if missing:
        warnings.warn(
            f"[{modality} Skip] Missing TXT columns {missing}: {file_path}"
        )
        return False
    return True


def file_summary(modality, total, used, skipped):
    print(
        f"[{modality}] Files: total={total}, "
        f"used={used}, skipped={skipped}"
    )


# ============================================================
# 4. Fixation features
#    Feature definitions and aggregation follow step1_fx_metrics_extraction.py.
# ============================================================

def process_fixation_file(task_name, file_path):
    dataframe = read_table_auto(file_path)
    validate_task2_scene(task_name, file_path, dataframe)

    required = [
        SUBJECT_COLUMN,
        FIXATION_DURATION_COLUMN,
        FIXATION_X_COLUMN,
        FIXATION_Y_COLUMN,
        STIMULUS_COLUMN,
    ]
    if not require_columns(dataframe, required, file_path, "Fixation"):
        if task_name == "task2":
            raise ValueError(f"Invalid Task 2 Fixation input: {file_path}")
        return []

    dataframe = dataframe.copy()
    dataframe[SUBJECT_COLUMN] = dataframe[SUBJECT_COLUMN].astype(str)
    dataframe[FIXATION_DURATION_COLUMN] = to_numeric(
        dataframe[FIXATION_DURATION_COLUMN]
    )
    dataframe[FIXATION_X_COLUMN] = to_numeric(
        dataframe[FIXATION_X_COLUMN]
    )
    dataframe[FIXATION_Y_COLUMN] = to_numeric(
        dataframe[FIXATION_Y_COLUMN]
    )

    dataframe = dataframe.dropna(
        subset=[
            SUBJECT_COLUMN,
            FIXATION_DURATION_COLUMN,
            FIXATION_X_COLUMN,
            FIXATION_Y_COLUMN,
        ]
    )
    if dataframe.empty:
        return []

    rows = []
    for scene, subject_id, stimulus_key, group in iter_subject_scene_groups(
        task_name, file_path, dataframe
    ):
        n = int(len(group))
        if n <= 0:
            continue

        duration = group[FIXATION_DURATION_COLUMN].to_numpy(dtype=float)
        x = group[FIXATION_X_COLUMN].to_numpy(dtype=float)
        y = group[FIXATION_Y_COLUMN].to_numpy(dtype=float)

        rows.append({
            "task": task_name,
            "scene": scene,
            "subject_id": str(subject_id),
            "stimulus_key": stimulus_key,
            "fix_n": n,
            "sum_dur_ms": float(np.nansum(duration)),
            "sum_dur2_ms2": float(np.nansum(duration * duration)),
            "sum_x": float(np.nansum(x)),
            "sum_y": float(np.nansum(y)),
            "sum_x2": float(np.nansum(x * x)),
            "sum_y2": float(np.nansum(y * y)),
            "fix_freq_stim": n / float(STIM_DURATION_S),
        })

    return rows


def finalize_fixation_features(raw_dataframe):
    keys = ["task", "scene", "subject_id"]

    stimulus_count = (
        raw_dataframe.groupby(keys)["stimulus_key"]
        .nunique()
        .rename("n_stimuli")
        .reset_index()
    )

    aggregated = (
        raw_dataframe.groupby(keys, as_index=False)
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

    dataframe = aggregated.merge(stimulus_count, on=keys, how="left")
    dataframe["n_stimuli"] = dataframe["n_stimuli"].fillna(0).astype(int)
    dataframe["stim_duration_s"] = (
        dataframe["n_stimuli"] * float(STIM_DURATION_S)
    )

    n = dataframe["fix_count"].to_numpy(dtype=float)
    sum_duration = dataframe["sum_dur_ms"].to_numpy(dtype=float)
    sum_duration2 = dataframe["sum_dur2_ms2"].to_numpy(dtype=float)

    mean_duration = np.where(n > 0, sum_duration / n, 0.0)
    expected_duration2 = np.where(n > 0, sum_duration2 / n, 0.0)
    variance_duration = np.maximum(
        expected_duration2 - mean_duration * mean_duration,
        0.0
    )

    dataframe["mean_fix_dur_ms"] = mean_duration
    dataframe["std_fix_dur_ms"] = np.sqrt(variance_duration)

    mean_x = np.where(
        n > 0,
        dataframe["sum_x"].to_numpy(dtype=float) / n,
        0.0
    )
    mean_y = np.where(
        n > 0,
        dataframe["sum_y"].to_numpy(dtype=float) / n,
        0.0
    )
    expected_x2 = np.where(
        n > 0,
        dataframe["sum_x2"].to_numpy(dtype=float) / n,
        0.0
    )
    expected_y2 = np.where(
        n > 0,
        dataframe["sum_y2"].to_numpy(dtype=float) / n,
        0.0
    )

    variance_x = np.maximum(expected_x2 - mean_x * mean_x, 0.0)
    variance_y = np.maximum(expected_y2 - mean_y * mean_y, 0.0)

    dataframe["fix_std_x"] = np.sqrt(variance_x)
    dataframe["fix_std_y"] = np.sqrt(variance_y)
    dataframe["fix_dispersion"] = np.sqrt(
        dataframe["fix_std_x"] ** 2 + dataframe["fix_std_y"] ** 2
    )

    dataframe["fix_freq_hz"] = np.where(
        dataframe["stim_duration_s"] > 0,
        dataframe["fix_count"] / dataframe["stim_duration_s"],
        0.0
    )

    frequency_std = (
        raw_dataframe.groupby(keys)["fix_freq_stim"]
        .std(ddof=0)
        .rename("std_fix_freq_hz")
        .reset_index()
    )
    dataframe = dataframe.merge(frequency_std, on=keys, how="left")
    dataframe["std_fix_freq_hz"] = (
        dataframe["std_fix_freq_hz"].fillna(0.0)
    )

    output_columns = [
        "task", "scene", "subject_id",
        "n_stimuli", "stim_duration_s",
        "fix_count", "fix_freq_hz", "std_fix_freq_hz",
        "mean_fix_dur_ms", "std_fix_dur_ms",
        "fix_dispersion", "fix_std_x", "fix_std_y",
    ]

    return (
        dataframe[output_columns]
        .sort_values(keys)
        .reset_index(drop=True)
    )


def extract_fixation_features():
    all_rows = []
    total = used = skipped = 0

    for task_name in TASKS:
        input_dir = ET_ROOT / task_name / FIXATION_DIR_NAME
        if not input_dir.is_dir():
            warnings.warn(f"[Fixation Skip Task] Directory not found: {input_dir}")
            continue

        files = collect_files(input_dir)
        if task_name == "task2":
            nested = [path for path in files if len(path.relative_to(input_dir).parts) != 2]
            if nested:
                raise ValueError(
                    f"Unexpected nested Task 2 output: {nested[0]}. "
                    "Remove stale outputs from the previous directory layout."
                )
        print(f"[Fixation] {task_name}: found {len(files)} files")

        for file_path in files:
            total += 1
            rows = process_fixation_file(task_name, file_path)
            if rows:
                all_rows.extend(rows)
                used += 1
            else:
                skipped += 1

    file_summary("Fixation", total, used, skipped)
    if not all_rows:
        raise RuntimeError("No valid fixation feature rows were generated.")

    result = finalize_fixation_features(pd.DataFrame(all_rows))
    result.to_csv(FIXATION_OUTPUT, index=False, encoding="utf-8-sig")
    print(f"[Fixation Saved] {FIXATION_OUTPUT} | rows={len(result)}")
    return result


# ============================================================
# 5. Pupil features
#    Feature definitions follow step1_pi_metrics_extraction.py.
#    The source TXT contains one average pupil-diameter column.
# ============================================================

def extract_pupil_value(dataframe):
    """Read the average pupil diameter from the source fixation TXT."""
    if PUPIL_DIAMETER_COLUMN not in dataframe.columns:
        return None

    return to_numeric(dataframe[PUPIL_DIAMETER_COLUMN])


def process_pupil_file(task_name, file_path):
    dataframe = read_table_auto(file_path)
    validate_task2_scene(task_name, file_path, dataframe)

    required = [SUBJECT_COLUMN, STIMULUS_COLUMN, PUPIL_DIAMETER_COLUMN]
    if not require_columns(dataframe, required, file_path, "Pupil"):
        if task_name == "task2":
            raise ValueError(f"Invalid Task 2 Pupil input: {file_path}")
        return []

    dataframe = dataframe.copy()
    dataframe[SUBJECT_COLUMN] = dataframe[SUBJECT_COLUMN].astype(str)
    dataframe["pupil"] = extract_pupil_value(dataframe)

    dataframe = dataframe.dropna(subset=[SUBJECT_COLUMN, "pupil"])
    if dataframe.empty:
        return []

    rows = []
    for scene, subject_id, stimulus_key, group in iter_subject_scene_groups(
        task_name, file_path, dataframe
    ):
        pupil_values = group["pupil"].to_numpy(dtype=float)
        pupil_values = pupil_values[np.isfinite(pupil_values)]
        n = int(pupil_values.shape[0])
        if n <= 0:
            continue

        rows.append({
            "task": task_name,
            "scene": scene,
            "subject_id": str(subject_id),
            "stimulus_key": stimulus_key,
            "n_pupil_samples": n,
            "sum_pupil": float(np.sum(pupil_values)),
            "sum_pupil2": float(np.sum(pupil_values * pupil_values)),
        })

    return rows


def finalize_pupil_features(raw_dataframe):
    keys = ["task", "scene", "subject_id"]

    stimulus_count = (
        raw_dataframe.groupby(keys)["stimulus_key"]
        .nunique()
        .rename("n_stimuli")
        .reset_index()
    )

    aggregated = (
        raw_dataframe.groupby(keys, as_index=False)
        .agg(
            n_pupil_samples=("n_pupil_samples", "sum"),
            sum_pupil=("sum_pupil", "sum"),
            sum_pupil2=("sum_pupil2", "sum"),
        )
    )

    dataframe = aggregated.merge(stimulus_count, on=keys, how="left")
    dataframe["n_stimuli"] = dataframe["n_stimuli"].fillna(0).astype(int)
    dataframe["stim_duration_s"] = (
        dataframe["n_stimuli"] * float(STIM_DURATION_S)
    )

    n = dataframe["n_pupil_samples"].to_numpy(dtype=float)
    mean_pupil = np.where(
        n > 0,
        dataframe["sum_pupil"].to_numpy(dtype=float) / n,
        0.0
    )
    expected_pupil2 = np.where(
        n > 0,
        dataframe["sum_pupil2"].to_numpy(dtype=float) / n,
        0.0
    )
    variance = np.maximum(
        expected_pupil2 - mean_pupil * mean_pupil,
        0.0
    )

    dataframe["mean_pupil"] = mean_pupil
    dataframe["std_pupil"] = np.sqrt(variance)
    dataframe["cv_pupil"] = np.where(
        dataframe["mean_pupil"] > 0,
        dataframe["std_pupil"] / dataframe["mean_pupil"],
        0.0
    )

    output_columns = [
        "task", "scene", "subject_id",
        "n_stimuli", "stim_duration_s", "n_pupil_samples",
        "mean_pupil", "std_pupil", "cv_pupil",
    ]

    return (
        dataframe[output_columns]
        .sort_values(keys)
        .reset_index(drop=True)
    )


def extract_pupil_features():
    all_rows = []
    total = used = skipped = 0

    for task_name in TASKS:
        input_dir = ET_ROOT / task_name / PUPIL_DIR_NAME
        if not input_dir.is_dir():
            warnings.warn(f"[Pupil Skip Task] Directory not found: {input_dir}")
            continue

        files = collect_files(input_dir)
        if task_name == "task2":
            nested = [path for path in files if len(path.relative_to(input_dir).parts) != 2]
            if nested:
                raise ValueError(
                    f"Unexpected nested Task 2 output: {nested[0]}. "
                    "Remove stale outputs from the previous directory layout."
                )
        print(f"[Pupil] {task_name}: found {len(files)} files")

        for file_path in files:
            total += 1
            rows = process_pupil_file(task_name, file_path)
            if rows:
                all_rows.extend(rows)
                used += 1
            else:
                skipped += 1

    file_summary("Pupil", total, used, skipped)
    if not all_rows:
        raise RuntimeError("No valid pupil feature rows were generated.")

    result = finalize_pupil_features(pd.DataFrame(all_rows))
    result.to_csv(PUPIL_OUTPUT, index=False, encoding="utf-8-sig")
    print(f"[Pupil Saved] {PUPIL_OUTPUT} | rows={len(result)}")
    return result


# ============================================================
# 6. Saccade features
#    Feature definitions and aggregation follow step1_sc_metrics_extraction.py.
# ============================================================

def process_saccade_file(task_name, file_path):
    dataframe = read_table_auto(file_path)
    validate_task2_scene(task_name, file_path, dataframe)

    required = [
        SUBJECT_COLUMN,
        STIMULUS_COLUMN,
        SACCADE_DURATION_COLUMN,
        SACCADE_AMPLITUDE_COLUMN,
        SACCADE_SPEED_COLUMN,
    ]
    if not require_columns(dataframe, required, file_path, "Saccade"):
        if task_name == "task2":
            raise ValueError(f"Invalid Task 2 Saccade input: {file_path}")
        return []

    event_type_column = None
    for candidate in EVENT_TYPE_CANDIDATES:
        if candidate in dataframe.columns:
            event_type_column = candidate
            break

    if event_type_column is not None:
        dataframe = dataframe[
            dataframe[event_type_column]
            .astype(str)
            .str.contains("sacc", case=False, na=False)
        ].copy()

    dataframe = dataframe.copy()
    dataframe[SUBJECT_COLUMN] = dataframe[SUBJECT_COLUMN].astype(str)
    dataframe[SACCADE_DURATION_COLUMN] = to_numeric(
        dataframe[SACCADE_DURATION_COLUMN]
    )
    dataframe[SACCADE_AMPLITUDE_COLUMN] = to_numeric(
        dataframe[SACCADE_AMPLITUDE_COLUMN]
    )
    dataframe[SACCADE_SPEED_COLUMN] = to_numeric(
        dataframe[SACCADE_SPEED_COLUMN]
    )

    dataframe = dataframe.dropna(
        subset=[
            SUBJECT_COLUMN,
            SACCADE_DURATION_COLUMN,
            SACCADE_AMPLITUDE_COLUMN,
            SACCADE_SPEED_COLUMN,
        ]
    )
    if dataframe.empty:
        return []

    rows = []
    for scene, subject_id, stimulus_key, group in iter_subject_scene_groups(
        task_name, file_path, dataframe
    ):
        n = int(len(group))
        if n <= 0:
            continue

        duration = group[SACCADE_DURATION_COLUMN].to_numpy(dtype=float)
        amplitude = group[SACCADE_AMPLITUDE_COLUMN].to_numpy(dtype=float)
        speed = group[SACCADE_SPEED_COLUMN].to_numpy(dtype=float)

        rows.append({
            "task": task_name,
            "scene": scene,
            "subject_id": str(subject_id),
            "stimulus_key": stimulus_key,
            "sacc_n": n,
            "sum_dur": float(np.nansum(duration)),
            "sum_amp": float(np.nansum(amplitude)),
            "sum_spd": float(np.nansum(speed)),
            "sum_dur2": float(np.nansum(duration * duration)),
            "sum_amp2": float(np.nansum(amplitude * amplitude)),
            "sum_spd2": float(np.nansum(speed * speed)),
        })

    return rows


def finalize_saccade_features(raw_dataframe):
    keys = ["task", "scene", "subject_id"]

    stimulus_count = (
        raw_dataframe.groupby(keys)["stimulus_key"]
        .nunique()
        .rename("n_stimuli")
        .reset_index()
    )

    aggregated = (
        raw_dataframe.groupby(keys, as_index=False)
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

    dataframe = aggregated.merge(stimulus_count, on=keys, how="left")
    dataframe["n_stimuli"] = dataframe["n_stimuli"].fillna(0).astype(int)
    dataframe["stim_duration_s"] = (
        dataframe["n_stimuli"] * float(STIM_DURATION_S)
    )

    n = dataframe["sacc_count"].to_numpy(dtype=float)

    mean_duration = np.where(
        n > 0, dataframe["sum_dur"].to_numpy(dtype=float) / n, 0.0
    )
    mean_amplitude = np.where(
        n > 0, dataframe["sum_amp"].to_numpy(dtype=float) / n, 0.0
    )
    mean_speed = np.where(
        n > 0, dataframe["sum_spd"].to_numpy(dtype=float) / n, 0.0
    )

    expected_duration2 = np.where(
        n > 0, dataframe["sum_dur2"].to_numpy(dtype=float) / n, 0.0
    )
    expected_amplitude2 = np.where(
        n > 0, dataframe["sum_amp2"].to_numpy(dtype=float) / n, 0.0
    )
    expected_speed2 = np.where(
        n > 0, dataframe["sum_spd2"].to_numpy(dtype=float) / n, 0.0
    )

    dataframe["mean_sacc_dur_ms"] = mean_duration
    dataframe["mean_sacc_amp"] = mean_amplitude
    dataframe["mean_sacc_speed"] = mean_speed

    dataframe["std_sacc_dur_ms"] = np.sqrt(
        np.maximum(expected_duration2 - mean_duration * mean_duration, 0.0)
    )
    dataframe["std_sacc_amp"] = np.sqrt(
        np.maximum(expected_amplitude2 - mean_amplitude * mean_amplitude, 0.0)
    )
    dataframe["std_sacc_speed"] = np.sqrt(
        np.maximum(expected_speed2 - mean_speed * mean_speed, 0.0)
    )

    dataframe["sacc_freq_hz"] = np.where(
        dataframe["stim_duration_s"] > 0,
        dataframe["sacc_count"] / dataframe["stim_duration_s"],
        0.0
    )

    output_columns = [
        "task", "scene", "subject_id",
        "n_stimuli", "stim_duration_s",
        "sacc_count", "sacc_freq_hz",
        "mean_sacc_dur_ms", "std_sacc_dur_ms",
        "mean_sacc_amp", "std_sacc_amp",
        "mean_sacc_speed", "std_sacc_speed",
    ]

    return (
        dataframe[output_columns]
        .sort_values(keys)
        .reset_index(drop=True)
    )


def extract_saccade_features():
    all_rows = []
    total = used = skipped = 0

    for task_name in TASKS:
        input_dir = ET_ROOT / task_name / SACCADE_DIR_NAME
        if not input_dir.is_dir():
            warnings.warn(f"[Saccade Skip Task] Directory not found: {input_dir}")
            continue

        files = collect_files(input_dir)
        if task_name == "task2":
            nested = [path for path in files if len(path.relative_to(input_dir).parts) != 2]
            if nested:
                raise ValueError(
                    f"Unexpected nested Task 2 output: {nested[0]}. "
                    "Remove stale outputs from the previous directory layout."
                )
        print(f"[Saccade] {task_name}: found {len(files)} files")

        for file_path in files:
            total += 1
            rows = process_saccade_file(task_name, file_path)
            if rows:
                all_rows.extend(rows)
                used += 1
            else:
                skipped += 1

    file_summary("Saccade", total, used, skipped)
    if not all_rows:
        raise RuntimeError("No valid saccade feature rows were generated.")

    result = finalize_saccade_features(pd.DataFrame(all_rows))
    result.to_csv(SACCADE_OUTPUT, index=False, encoding="utf-8-sig")
    print(f"[Saccade Saved] {SACCADE_OUTPUT} | rows={len(result)}")
    return result


# ============================================================
# 7. Merge modality-specific subject-scene feature tables
# ============================================================

def merge_feature_tables(fixation, pupil, saccade):
    keys = ["task", "scene", "subject_id"]

    merged = fixation.merge(
        pupil,
        on=keys,
        how="outer",
        suffixes=("_fixation", "_pupil"),
        validate="one_to_one"
    )
    merged = merged.merge(
        saccade,
        on=keys,
        how="outer",
        validate="one_to_one"
    )

    merged = merged.sort_values(keys).reset_index(drop=True)
    merged.to_csv(MERGED_OUTPUT, index=False, encoding="utf-8-sig")
    print(f"[Merged Saved] {MERGED_OUTPUT} | rows={len(merged)}")
    return merged


# ============================================================
# 8. Main
# ============================================================

def main():
    print("=" * 72)
    print("UNIFIED EYE-TRACKING FEATURE EXTRACTION")
    print("=" * 72)
    print(f"Project root: {PROJECT_ROOT}")
    print(f"Input root  : {ET_ROOT}")
    print(f"Output root : {OUTPUT_ROOT}")
    print(f"Tasks       : {', '.join(TASKS)}")
    print("=" * 72)

    fixation_features = extract_fixation_features()
    pupil_features = extract_pupil_features()
    saccade_features = extract_saccade_features()

    merged_features = merge_feature_tables(
        fixation_features,
        pupil_features,
        saccade_features
    )

    print("\n" + "=" * 72)
    print("FEATURE EXTRACTION COMPLETED")
    print("=" * 72)
    print(f"Fixation rows: {len(fixation_features)}")
    print(f"Pupil rows  : {len(pupil_features)}")
    print(f"Saccade rows: {len(saccade_features)}")
    print(f"Merged rows : {len(merged_features)}")
    print(f"Output      : {OUTPUT_ROOT}")
    print("=" * 72)


if __name__ == "__main__":
    main()
