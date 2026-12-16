# -*- coding: utf-8 -*-
"""
Paired post-hoc pairwise tests for Task1~Task6 (within-subject):

- Pairwise Wilcoxon signed-rank test (two-sided)
- Strict multiple-comparison correction: Holm
- Report effect size: r = |z| / sqrt(n)  (common nonparametric effect size)
- Save results to CSV
- No pairwise heatmap is generated

NOTE:
- No normality test needed.
- Use only subjects with complete data for each compared pair.
"""

import os
from pathlib import Path
import itertools
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

# ===================== Paths and configuration =====================
PROJECT_ROOT = Path(__file__).resolve().parents[3]
METRIC_ROOT = PROJECT_ROOT / "data" / "et_validation" / "metrics_extraction" / "fixation_metrics"
OUT_DIR = PROJECT_ROOT / "data" / "et_validation" / "cognitive_indicator" / "fixation_indicator" / "pairwise"

TASKS = ["task1", "task2", "task3", "task4", "task5", "task6"]
SUBTASK_FILENAME = "fixation_metrics_subject_task_level.csv"

METRICS = {
    "MFD_ms": "Mean Fixation Duration (ms)",
    "FSD":    "Fixation Spatial Dispersion",
    "MPS":    "Mean Pupil Size (mm)",
}

ALPHA = 0.05
P_ADJ_METHOD = "holm"     # strict, recommended
# =======================================================

# ---------- Optional task display labels ----------
TASK_DISPLAY = {t: t.upper() for t in TASKS}


def load_all_tasks_long():
    dfs = []
    for t in TASKS:
        p = os.path.join(METRIC_ROOT, t, SUBTASK_FILENAME)
        if not os.path.exists(p):
            raise FileNotFoundError(f"Missing file: {p}")
        df = pd.read_csv(p)
        if "task" not in df.columns:
            df["task"] = t
        df["task"] = df["task"].astype(str).str.lower()
        df["subject_id"] = df["subject_id"].astype(str)
        dfs.append(df)
    out = pd.concat(dfs, ignore_index=True)
    out = out[out["task"].isin(TASKS)].copy()
    return out


def make_wide(df_long: pd.DataFrame, metric: str) -> pd.DataFrame:
    df = df_long[["subject_id", "task", metric]].copy()
    df[metric] = pd.to_numeric(df[metric], errors="coerce")
    df = df.dropna(subset=[metric])
    wide = df.pivot(index="subject_id", columns="task", values=metric)
    wide = wide.reindex(columns=TASKS)
    return wide


def normal_approx_z_from_wilcoxon(diffs, W):
    """
    Approximate z for Wilcoxon signed-rank (no tie correction).
    Good enough for effect size r in supplementary.
    """
    diffs = np.asarray(diffs, dtype=float)
    diffs = diffs[np.isfinite(diffs)]
    diffs = diffs[diffs != 0]
    n = len(diffs)
    if n < 3:
        return np.nan, n

    mean_W = n * (n + 1) / 4.0
    var_W  = n * (n + 1) * (2*n + 1) / 24.0
    if var_W <= 0:
        return np.nan, n

    z = (W - mean_W) / np.sqrt(var_W)
    return float(z), n


def p_to_star(p):
    if not np.isfinite(p):
        return ""
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""


def pairwise_wilcoxon(wide: pd.DataFrame):
    pairs = list(itertools.combinations(range(len(TASKS)), 2))
    rows = []
    pvals = []

    for i, j in pairs:
        ta, tb = TASKS[i], TASKS[j]
        a = wide[ta]
        b = wide[tb]

        df_pair = pd.DataFrame({"a": a, "b": b}).dropna()
        x = df_pair["a"].values.astype(float)
        y = df_pair["b"].values.astype(float)

        diffs = x - y
        diffs_nz = diffs[diffs != 0]  # Wilcoxon ignores zeros conceptually

        if len(diffs_nz) < 3:
            rows.append({
                "task_a": ta, "task_b": tb,
                "n_pair": len(df_pair),
                "n_nonzero": len(diffs_nz),
                "W": np.nan,
                "p_raw": np.nan,
                "z_approx": np.nan,
                "effect_r": np.nan,
                "median_diff(a-b)": np.nan
            })
            pvals.append(np.nan)
            continue

        # Wilcoxon signed-rank (paired), two-sided
        # zero_method: "wilcox" drops zeros; good default
        res = stats.wilcoxon(x, y, alternative="two-sided", zero_method="wilcox")
        W = float(res.statistic)
        p = float(res.pvalue)

        # effect size r = |z| / sqrt(n_nonzero)
        z, n_nz = normal_approx_z_from_wilcoxon(diffs, W)
        r = abs(z) / np.sqrt(n_nz) if np.isfinite(z) and n_nz > 0 else np.nan

        rows.append({
            "task_a": ta, "task_b": tb,
            "n_pair": int(len(df_pair)),
            "n_nonzero": int(len(diffs_nz)),
            "W": W,
            "p_raw": p,
            "z_approx": z,
            "effect_r": r,
            "median_diff(a-b)": float(np.median(diffs_nz))
        })
        pvals.append(p)

    df = pd.DataFrame(rows)

    # Holm correction (ignore NaNs)
    df["p_adj"] = np.nan
    df["reject"] = False
    valid = df["p_raw"].notna()
    if valid.any():
        p_raw_valid = df.loc[valid, "p_raw"].values
        reject, p_adj, _, _ = multipletests(p_raw_valid, alpha=ALPHA, method=P_ADJ_METHOD)
        df.loc[valid, "p_adj"] = p_adj
        df.loc[valid, "reject"] = reject
    df["star"] = df["p_adj"].apply(lambda x: p_to_star(x) if np.isfinite(x) else "")
    df.loc[~df["reject"], "star"] = ""

    # nicer labels
    df["task_a_disp"] = df["task_a"].map(TASK_DISPLAY)
    df["task_b_disp"] = df["task_b"].map(TASK_DISPLAY)

    # sort by adjusted p
    df = df.sort_values(["p_adj", "p_raw"], na_position="last").reset_index(drop=True)
    return df


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("========== Pairwise Wilcoxon (paired) + Holm ==========")
    print(f"[INFO] METRIC_ROOT: {METRIC_ROOT}")
    print(f"[INFO] OUT_DIR    : {OUT_DIR}")
    print(f"[INFO] TASKS      : {TASKS}")
    print(f"[INFO] alpha={ALPHA}, p_adj={P_ADJ_METHOD}")

    df_all = load_all_tasks_long()
    print(f"[INFO] Loaded rows: {len(df_all)} | subjects={df_all['subject_id'].nunique()}")

    for metric, ylabel in METRICS.items():
        print(f"\n========== Metric: {metric} ==========")
        wide = make_wide(df_all, metric)

        # pairwise
        df_pairs = pairwise_wilcoxon(wide)

        out_csv = OUT_DIR / f"{metric}_pairwise_wilcoxon_holm.csv"
        df_pairs.to_csv(out_csv, index=False, encoding="utf-8-sig")
        print(f"[OK] Saved pairwise CSV: {out_csv}")

        # print top significant pairs
        sig = df_pairs[df_pairs["reject"] == True].copy()
        if sig.empty:
            print("[INFO] No significant pairs after Holm correction.")
        else:
            print("[SIG] Significant pairs (Holm-corrected) top 10:")
            for _, r in sig.head(10).iterrows():
                print(f"  {r['task_a']} vs {r['task_b']}: p_adj={r['p_adj']:.3e}, "
                      f"r={r['effect_r']:.3f}, median_diff(a-b)={r['median_diff(a-b)']:.4f}, {r['star']}")

    print("\n========== DONE ==========")


if __name__ == "__main__":
    main()
