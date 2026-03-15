# -*- coding: utf-8 -*-
"""
Run pairwise post-hoc Wilcoxon signed-rank tests for eye-tracking metrics
across all navigation tasks.

The script performs within-subject pairwise comparisons for:

1. Fixation and pupil metrics
   - MFD_ms
   - FSD
   - MPS

2. Saccade metrics
   - MSD_ms
   - MSA
   - MSS

Statistical settings
--------------------
- Two-sided Wilcoxon signed-rank test
- Holm correction for multiple comparisons
- Effect size: r = |z| / sqrt(n_nonzero)

Input
-----
results/et_metrics/fixation_pupil_metrics/<task>/
    fixation_pupil_metrics_subject_task_level.csv

results/et_metrics/saccade_metrics/<task>/
    saccade_metrics_subject_task_level.csv

Output
------
results/statistical_tests/eye_tracking/
    fixation_MFD_ms_pairwise_wilcoxon_holm.csv
    fixation_FSD_pairwise_wilcoxon_holm.csv
    fixation_MPS_pairwise_wilcoxon_holm.csv
    saccade_MSD_ms_pairwise_wilcoxon_holm.csv
    saccade_MSA_pairwise_wilcoxon_holm.csv
    saccade_MSS_pairwise_wilcoxon_holm.csv
"""

from pathlib import Path
import itertools
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests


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

ALPHA = 0.05
P_ADJ_METHOD = "holm"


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


def approximate_z_from_wilcoxon(differences: np.ndarray, w_stat: float) -> tuple[float, int]:
    """
    Approximate the Wilcoxon z value without tie correction.

    This approximation is used only for computing the effect size r.
    """
    differences = np.asarray(differences, dtype=float)
    differences = differences[np.isfinite(differences)]
    differences = differences[differences != 0]

    n_nonzero = len(differences)
    if n_nonzero < 3:
        return np.nan, n_nonzero

    mean_w = n_nonzero * (n_nonzero + 1) / 4.0
    var_w = n_nonzero * (n_nonzero + 1) * (2 * n_nonzero + 1) / 24.0

    if var_w <= 0:
        return np.nan, n_nonzero

    z_value = (w_stat - mean_w) / np.sqrt(var_w)
    return float(z_value), n_nonzero


def add_significance_mark(p_value: float) -> str:
    """Convert a p-value to significance stars."""
    if not np.isfinite(p_value):
        return ""
    if p_value < 0.001:
        return "***"
    if p_value < 0.01:
        return "**"
    if p_value < 0.05:
        return "*"
    return ""


def run_pairwise_wilcoxon(df_wide: pd.DataFrame) -> pd.DataFrame:
    """Run all pairwise Wilcoxon signed-rank tests across tasks."""
    rows = []
    p_values = []

    for task_a, task_b in itertools.combinations(TASKS, 2):
        pair_df = pd.DataFrame(
            {
                "a": df_wide[task_a],
                "b": df_wide[task_b],
            }
        ).dropna()

        x = pair_df["a"].to_numpy(dtype=float)
        y = pair_df["b"].to_numpy(dtype=float)

        differences = x - y
        nonzero_differences = differences[differences != 0]

        if len(nonzero_differences) < 3:
            rows.append(
                {
                    "task_a": task_a,
                    "task_b": task_b,
                    "n_pair": int(len(pair_df)),
                    "n_nonzero": int(len(nonzero_differences)),
                    "W": np.nan,
                    "p_raw": np.nan,
                    "z_approx": np.nan,
                    "effect_r": np.nan,
                    "median_diff_a_minus_b": np.nan,
                }
            )
            p_values.append(np.nan)
            continue

        result = stats.wilcoxon(
            x,
            y,
            alternative="two-sided",
            zero_method="wilcox",
        )

        w_stat = float(result.statistic)
        p_raw = float(result.pvalue)

        z_value, n_nonzero = approximate_z_from_wilcoxon(differences, w_stat)
        effect_r = (
            abs(z_value) / np.sqrt(n_nonzero)
            if np.isfinite(z_value) and n_nonzero > 0
            else np.nan
        )

        rows.append(
            {
                "task_a": task_a,
                "task_b": task_b,
                "n_pair": int(len(pair_df)),
                "n_nonzero": int(len(nonzero_differences)),
                "W": w_stat,
                "p_raw": p_raw,
                "z_approx": z_value,
                "effect_r": effect_r,
                "median_diff_a_minus_b": float(np.median(nonzero_differences)),
            }
        )
        p_values.append(p_raw)

    output_df = pd.DataFrame(rows)

    valid_mask = output_df["p_raw"].notna()
    valid_p = output_df.loc[valid_mask, "p_raw"].to_numpy()

    reject, p_adj, _, _ = multipletests(
        valid_p,
        alpha=ALPHA,
        method=P_ADJ_METHOD,
    )

    output_df.loc[valid_mask, "p_adj"] = p_adj
    output_df.loc[valid_mask, "reject"] = reject
    output_df["reject"] = output_df["reject"].fillna(False)
    output_df["significance"] = output_df["p_adj"].apply(
        lambda p: add_significance_mark(p) if np.isfinite(p) else ""
    )
    output_df.loc[~output_df["reject"], "significance"] = ""

    output_df = output_df.sort_values(
        ["p_adj", "p_raw"],
        na_position="last",
    ).reset_index(drop=True)

    return output_df


def process_metric_group(
    df_all: pd.DataFrame,
    metrics: dict[str, str],
    dataset_name: str,
    output_prefix: str,
) -> None:
    """Run pairwise Wilcoxon tests for a group of metrics."""
    for metric_name, metric_label in metrics.items():
        print(f"\n[{dataset_name}] {metric_name}")

        df_wide = make_wide_table(df_all, metric_name)
        pairwise_df = run_pairwise_wilcoxon(df_wide)

        pairwise_df.insert(0, "metric", metric_name)
        pairwise_df.insert(1, "description", metric_label)

        output_path = OUTPUT_DIR / f"{output_prefix}_{metric_name}_pairwise_wilcoxon_holm.csv"
        pairwise_df.to_csv(output_path, index=False)

        print(f"[Saved] {output_path}")

        significant_df = pairwise_df[pairwise_df["reject"] == True]
        if significant_df.empty:
            print("[Info] No significant pairs after Holm correction.")
        else:
            print("[Info] Significant pairs after Holm correction:")
            for _, row in significant_df.iterrows():
                print(
                    f"  {row['task_a']} vs {row['task_b']}: "
                    f"p_adj={row['p_adj']:.3e}, "
                    f"r={row['effect_r']:.3f}, "
                    f"median_diff={row['median_diff_a_minus_b']:.4f}"
                )


def main() -> None:
    print("========== Pairwise Wilcoxon tests for eye-tracking metrics ==========")
    print(f"Output directory: {OUTPUT_DIR}")
    print(f"Alpha: {ALPHA}")
    print(f"Correction method: {P_ADJ_METHOD}")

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

    print("\nAll pairwise statistical tests have been completed.")


if __name__ == "__main__":
    main()