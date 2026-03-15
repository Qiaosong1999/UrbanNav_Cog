# -*- coding: utf-8 -*-
"""
Run overall Friedman tests for eye-tracking metrics across all navigation tasks.

The script performs within-subject statistical testing on subject-level
task summaries for:

1. Fixation and pupil metrics
   - MFD_ms
   - FSD
   - MPS

2. Saccade metrics
   - MSD_ms
   - MSA
   - MSS

Input
-----
results/et_metrics/fixation_pupil_metrics/<task>/
    fixation_pupil_metrics_subject_task_level.csv

results/et_metrics/saccade_metrics/<task>/
    saccade_metrics_subject_task_level.csv

Output
------
results/statistical_tests/eye_tracking/
    fixation_MFD_ms_friedman.txt
    fixation_FSD_friedman.txt
    fixation_MPS_friedman.txt
    saccade_MSD_ms_friedman.txt
    saccade_MSA_friedman.txt
    saccade_MSS_friedman.txt
"""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats


TASKS = [f"task{i}" for i in range(1, 7)]

FIXATION_ROOT = Path("results") / "et_metrics" / "fixation_pupil_metrics"
SACCADE_ROOT = Path("results") / "et_metrics" / "saccade_metrics"
OUTPUT_DIR = Path("results") / "statistical_tests" / "eye_tracking"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FIXATION_FILENAME = "fixation_pupil_metrics_subject_task_level.csv"
SACCADE_FILENAME = "saccade_metrics_subject_task_level.csv"

FIXATION_METRICS = {
    "MFD_ms": "Mean Fixation Duration",
    "FSD": "Fixation Spatial Dispersion",
    "MPS": "Mean Pupil Size",
}

SACCADE_METRICS = {
    "MSD_ms": "Mean Saccade Duration",
    "MSA": "Mean Saccade Amplitude",
    "MSS": "Mean Saccade Speed",
}


def load_task_tables(metric_root: Path, filename: str) -> pd.DataFrame:
    """Load and concatenate subject-task-level tables across all tasks."""
    tables = []

    for task_name in TASKS:
        file_path = metric_root / task_name / filename
        if not file_path.exists():
            raise FileNotFoundError(f"Missing file: {file_path}")

        df = pd.read_csv(file_path)

        if "task" not in df.columns:
            df["task"] = task_name

        df["task"] = df["task"].astype(str).str.lower()
        df["subject_id"] = df["subject_id"].astype(str)

        tables.append(df)

    merged = pd.concat(tables, ignore_index=True)
    merged = merged[merged["task"].isin(TASKS)].copy()
    return merged


def make_wide_table(df_long: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Convert long-format subject-task data to a subject-by-task table."""
    df = df_long[["subject_id", "task", metric]].copy()
    df[metric] = pd.to_numeric(df[metric], errors="coerce")
    df = df.dropna(subset=[metric])

    df_wide = df.pivot(index="subject_id", columns="task", values=metric)
    df_wide = df_wide.reindex(columns=TASKS)

    return df_wide


def run_friedman_test(df_wide: pd.DataFrame) -> tuple[float, float, int]:
    """Run a Friedman test using complete cases only."""
    df_complete = df_wide.dropna(axis=0, how="any")
    n_complete = df_complete.shape[0]

    if n_complete < 3:
        return np.nan, np.nan, n_complete

    arrays = [df_complete[task_name].values for task_name in TASKS]
    chi2, p_value = stats.friedmanchisquare(*arrays)

    return float(chi2), float(p_value), int(n_complete)


def format_p_value(p_value: float) -> str:
    """Format a p-value for reporting."""
    if not np.isfinite(p_value):
        return "NA"
    if p_value < 1e-16:
        return "< 1e-16"
    if p_value < 0.001:
        return "< 0.001"
    return f"= {p_value:.4f}"


def save_result(
    output_path: Path,
    dataset_name: str,
    metric_name: str,
    metric_label: str,
    chi2: float,
    p_value: float,
    n_complete: int,
    df_wide: pd.DataFrame,
) -> None:
    """Save Friedman test results to a text file."""
    per_task_counts = {
        task_name: int(df_wide[task_name].notna().sum())
        for task_name in TASKS
    }

    with open(output_path, "w", encoding="utf-8") as file:
        file.write(f"Dataset: {dataset_name}\n")
        file.write(f"Metric: {metric_name}\n")
        file.write(f"Description: {metric_label}\n")
        file.write("Design: within-subject\n")
        file.write("Overall test: Friedman\n")
        file.write(f"Tasks: {', '.join(TASKS)}\n")
        file.write(f"chi2(df=5) = {chi2:.6f}\n")
        file.write(f"p {format_p_value(p_value)}\n")
        file.write(f"n_complete_subjects = {n_complete}\n")
        file.write(f"n_subjects_per_task = {per_task_counts}\n")


def process_metric_group(
    df_all: pd.DataFrame,
    metrics: dict[str, str],
    dataset_name: str,
    output_prefix: str,
) -> None:
    """Run Friedman tests for a group of metrics."""
    for metric_name, metric_label in metrics.items():
        print(f"\n[{dataset_name}] {metric_name}")

        df_wide = make_wide_table(df_all, metric_name)
        chi2, p_value, n_complete = run_friedman_test(df_wide)

        print(
            f"chi2 = {chi2:.4f}, "
            f"p {format_p_value(p_value)}, "
            f"n_complete = {n_complete}"
        )

        output_path = OUTPUT_DIR / f"{output_prefix}_{metric_name}_friedman.txt"
        save_result(
            output_path=output_path,
            dataset_name=dataset_name,
            metric_name=metric_name,
            metric_label=metric_label,
            chi2=chi2,
            p_value=p_value,
            n_complete=n_complete,
            df_wide=df_wide,
        )

        print(f"[Saved] {output_path}")


def main() -> None:
    print("========== Friedman tests for eye-tracking metrics ==========")
    print(f"Output directory: {OUTPUT_DIR}")

    fixation_df = load_task_tables(FIXATION_ROOT, FIXATION_FILENAME)
    saccade_df = load_task_tables(SACCADE_ROOT, SACCADE_FILENAME)

    print(
        f"Fixation rows: {len(fixation_df)} | "
        f"subjects: {fixation_df['subject_id'].nunique()}"
    )
    print(
        f"Saccade rows: {len(saccade_df)} | "
        f"subjects: {saccade_df['subject_id'].nunique()}"
    )

    process_metric_group(
        df_all=fixation_df,
        metrics=FIXATION_METRICS,
        dataset_name="Fixation and pupil metrics",
        output_prefix="fixation",
    )

    process_metric_group(
        df_all=saccade_df,
        metrics=SACCADE_METRICS,
        dataset_name="Saccade metrics",
        output_prefix="saccade",
    )

    print("\nAll statistical tests have been completed.")


if __name__ == "__main__":
    main()