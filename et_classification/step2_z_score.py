# -*- coding: utf-8 -*-
"""
Merge subject-scene-level fixation, saccade, and pupil feature tables.

This script:
1. Loads subject-scene-level feature tables.
2. Merges fixation, saccade, and pupil features using shared keys.
3. Removes selected columns.
4. Exports the merged raw feature table.
5. Removes rows containing zero values in selected columns.
6. Applies z-score normalization to the filtered table.
7. Exports both the filtered raw table and the normalized table.

Inputs
------
results/et_features/fixation_features/
    fixation_features_subject_scene_all_tasks.csv

results/et_features/saccade_features/
    saccade_features_subject_scene_all_tasks.csv

results/et_features/pupil_features/
    pupil_features_subject_scene_all_tasks.csv

Outputs
-------
results/et_features/
    et_features_merged_raw.csv
    et_features_merged_raw_no0.csv
    et_features_merged_zscore_no0.csv
"""

from pathlib import Path
import numpy as np
import pandas as pd


RESULT_ROOT = Path("results") / "et_features"

FIX_CSV = RESULT_ROOT / "fixation_features" / "fixation_features_subject_scene_all_tasks.csv"
SAC_CSV = RESULT_ROOT / "saccade_features" / "saccade_features_subject_scene_all_tasks.csv"
PUP_CSV = RESULT_ROOT / "pupil_features" / "pupil_features_subject_scene_all_tasks.csv"

OUT_RAW = RESULT_ROOT / "et_features_merged_raw.csv"
OUT_RAW_NO0 = RESULT_ROOT / "et_features_merged_raw_no0.csv"
OUT_ZSCORE_NO0 = RESULT_ROOT / "et_features_merged_zscore_no0.csv"

KEY_COLUMNS = ["task", "scene", "subject_id"]

NORM_MODE = "continuous_only"
DROP_ZERO_MODE = "norm_cols"

DROP_COLUMNS = []

DUPLICATE_METADATA_COLUMNS = ["stim_duration_s", "n_stimuli"]


def clean_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """Remove BOM characters and surrounding spaces from column names."""
    data = df.copy()
    data.columns = (
        data.columns.astype(str)
        .str.replace("\ufeff", "", regex=False)
        .str.strip()
    )
    return data


def check_key_columns(df: pd.DataFrame, table_name: str) -> None:
    """Check whether all key columns are available."""
    missing = [col for col in KEY_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"[{table_name}] Missing key columns: {missing}")


def zscore(series: pd.Series) -> pd.Series:
    """Apply z-score normalization to a numeric series."""
    values = pd.to_numeric(series, errors="coerce")
    mean_value = values.mean()
    std_value = values.std(ddof=0)

    if std_value == 0 or np.isnan(std_value):
        return values * 0.0

    return (values - mean_value) / std_value


def select_normalization_columns(df: pd.DataFrame) -> list[str]:
    """Select columns for z-score normalization."""
    excluded = set(KEY_COLUMNS)

    count_like_columns = []
    for col in df.columns:
        col_lower = col.lower()
        if ("count" in col_lower) or ("freq" in col_lower) or col_lower.startswith("n_"):
            count_like_columns.append(col)

    if NORM_MODE == "all_numeric":
        columns = []
        for col in df.columns:
            if col in excluded:
                continue
            if np.issubdtype(df[col].dtype, np.number):
                columns.append(col)
        return columns

    columns = []
    for col in df.columns:
        if col in excluded:
            continue
        if col in count_like_columns:
            continue
        if np.issubdtype(df[col].dtype, np.number):
            columns.append(col)

    return columns


def select_zero_check_columns(df: pd.DataFrame, normalization_columns: list[str]) -> list[str]:
    """Select columns used to remove rows containing zero values."""
    if DROP_ZERO_MODE == "all_numeric":
        columns = []
        for col in df.columns:
            if col in KEY_COLUMNS:
                continue
            if np.issubdtype(df[col].dtype, np.number):
                columns.append(col)
        return columns

    return list(normalization_columns)


def main() -> None:
    print("========== Subject-scene ET feature merge started ==========")

    print(f"[Load] Fixation features: {FIX_CSV}")
    df_fix = pd.read_csv(FIX_CSV, low_memory=False)

    print(f"[Load] Saccade features: {SAC_CSV}")
    df_sac = pd.read_csv(SAC_CSV, low_memory=False)

    print(f"[Load] Pupil features: {PUP_CSV}")
    df_pup = pd.read_csv(PUP_CSV, low_memory=False)

    df_fix = clean_column_names(df_fix)
    df_sac = clean_column_names(df_sac)
    df_pup = clean_column_names(df_pup)

    check_key_columns(df_fix, "fixation")
    check_key_columns(df_sac, "saccade")
    check_key_columns(df_pup, "pupil")

    for df_part in [df_sac, df_pup]:
        columns_to_drop = [
            col for col in DUPLICATE_METADATA_COLUMNS
            if col in df_part.columns and col not in KEY_COLUMNS
        ]
        if columns_to_drop:
            df_part.drop(columns=columns_to_drop, inplace=True)

    print("[Merge] Fixation + saccade")
    df_merged = df_fix.merge(df_sac, on=KEY_COLUMNS, how="left", suffixes=("", "_sacc"))

    print("[Merge] + pupil")
    df_merged = df_merged.merge(df_pup, on=KEY_COLUMNS, how="left", suffixes=("", "_pupil"))

    existing_drop_columns = [col for col in DROP_COLUMNS if col in df_merged.columns]
    if existing_drop_columns:
        print(f"[Drop] {existing_drop_columns}")
        df_merged.drop(columns=existing_drop_columns, inplace=True)

    df_merged.to_csv(OUT_RAW, index=False)
    print(f"[Saved] {OUT_RAW}")

    normalization_columns = select_normalization_columns(df_merged)

    print("\n[Normalize] Columns selected for z-score normalization:")
    for col in normalization_columns:
        print(f"  - {col}")

    zero_check_columns = select_zero_check_columns(df_merged, normalization_columns)
    numeric_subset = df_merged[zero_check_columns].apply(pd.to_numeric, errors="coerce")
    zero_mask = (numeric_subset == 0).any(axis=1)

    rows_before = len(df_merged)
    df_no0 = df_merged.loc[~zero_mask].reset_index(drop=True)
    rows_after = len(df_no0)

    print(
        f"\n[Filter] Drop rows containing zero values in {DROP_ZERO_MODE}: "
        f"{rows_before} -> {rows_after} (dropped {rows_before - rows_after})"
    )

    df_no0.to_csv(OUT_RAW_NO0, index=False)
    print(f"[Saved] {OUT_RAW_NO0}")

    df_zscore = df_no0.copy()
    for col in normalization_columns:
        df_zscore[col] = zscore(df_zscore[col])

    df_zscore.to_csv(OUT_ZSCORE_NO0, index=False)
    print(f"[Saved] {OUT_ZSCORE_NO0}")

    print("\n[Preview]")
    print(df_zscore.head(3).to_string(index=False))


if __name__ == "__main__":
    main()