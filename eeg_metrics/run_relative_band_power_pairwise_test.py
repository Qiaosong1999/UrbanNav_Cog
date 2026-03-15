# -*- coding: utf-8 -*-
"""
Run pairwise post-hoc tests for relative band power across tasks 1-6.

Relative band power is computed as:

    relative_power = ∫_band PSD(f) df / ∫_1^45 PSD(f) df

Bands
-----
- Theta: 3-7 Hz
- Alpha: 8-12 Hz
- Beta : 13-20 Hz

Statistical analysis
--------------------
- Pairwise Wilcoxon signed-rank test (two-sided)
- Holm correction for multiple comparisons
- Effect size: r = |z| / sqrt(n_nonzero)

Input
-----
results/psd/{task}_psd_roi_subject.mat

Expected variables
------------------
- freqs_hz
- sub_ids
- psd: ROI fields (Frontal, Central, Parietal, Occipital, Temporal)

Output
------
results/psd_relative_power_stats/
    rel_theta_pairwise_wilcoxon_holm.csv
    rel_alpha_pairwise_wilcoxon_holm.csv
    rel_beta_pairwise_wilcoxon_holm.csv
    relative_band_power_pairwise_summary.csv
"""

from pathlib import Path
import itertools
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests


PSD_DIR = Path("results") / "psd"
OUTPUT_DIR = Path("results") / "psd_relative_power_stats"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TASKS = ["task1", "task2", "task3", "task4", "task5", "task6"]
MAT_NAME = "{task}_psd_roi_subject.mat"

ROI_NAMES = ["Frontal", "Central", "Parietal", "Occipital", "Temporal"]

F_TOTAL = (1, 45)

BANDS = {
    "theta": (3, 7),
    "alpha": (8, 12),
    "beta": (13, 20),
}

BAND_LABELS = {
    "theta": "Relative Theta Power",
    "alpha": "Relative Alpha Power",
    "beta": "Relative Beta Power",
}

TASK_DISPLAY = {
    "task1": "Task 1",
    "task2": "Task 2",
    "task3": "Task 3",
    "task4": "Task 4",
    "task5": "Task 5",
    "task6": "Task 6",
}

ALPHA = 0.05
P_ADJ_METHOD = "holm"
USE_LOG10_RATIO = False
EPS = 1e-12


def try_loadmat_scipy(path: Path):
    """Try loading a MAT file with scipy."""
    try:
        from scipy.io import loadmat
        data = loadmat(path, squeeze_me=True, struct_as_record=False)
        return data, "scipy"
    except NotImplementedError:
        return None, "need_h5py"
    except Exception as exc:
        raise RuntimeError(f"scipy loadmat failed for {path}: {exc}")


def h5_read_numeric(file_obj, key: str):
    """Read a numeric dataset from an HDF5 MAT file."""
    if key not in file_obj:
        raise KeyError(f"H5 key not found: {key}")
    return np.squeeze(np.array(file_obj[key]))


def h5_read_string_from_dataset(dataset):
    """Read a string dataset from an HDF5 MAT file."""
    arr = np.array(dataset)
    arr = np.squeeze(arr)

    if isinstance(arr, bytes):
        return arr.decode("utf-8", errors="ignore").strip()
    if isinstance(arr, str):
        return arr.strip()

    if isinstance(arr, np.ndarray) and arr.dtype.kind in {"u", "i"}:
        try:
            return "".join(chr(int(c)) for c in arr.flatten() if int(c) != 0).strip()
        except Exception:
            return str(arr).strip()

    if isinstance(arr, np.ndarray) and arr.dtype.kind in {"S", "U"}:
        if arr.ndim == 0:
            return str(arr).strip()
        return "".join(arr.flatten().astype(str)).strip()

    return str(arr).strip()


def h5_read_cellstr(file_obj, key: str):
    """Read a cell array of strings from an HDF5 MAT file."""
    if key not in file_obj:
        raise KeyError(f"H5 key not found: {key}")

    import h5py

    dataset = file_obj[key]
    raw = np.squeeze(dataset[()])

    result = []
    if isinstance(raw, np.ndarray) and raw.dtype == h5py.ref_dtype:
        for ref in raw.flatten():
            if not ref:
                result.append("")
                continue
            obj = file_obj[ref]
            result.append(h5_read_string_from_dataset(obj))
        return [s.strip() for s in result]

    if isinstance(raw, h5py.Reference):
        obj = file_obj[raw]
        return [h5_read_string_from_dataset(obj).strip()]

    return [h5_read_string_from_dataset(dataset).strip()]


def fix_psd_shape(psd_mat, nsub_expected=None, f_expected=None):
    """Ensure PSD matrix shape is [Nsub, F]."""
    x = np.asarray(psd_mat).astype(float)
    x = np.squeeze(x)

    if x.ndim != 2:
        raise ValueError(f"PSD matrix should be 2D, got shape={x.shape}")

    n0, n1 = x.shape

    if nsub_expected is not None and f_expected is not None:
        if (n0, n1) == (nsub_expected, f_expected):
            return x
        if (n0, n1) == (f_expected, nsub_expected):
            return x.T

    if n0 < n1:
        return x.T
    return x


def deduplicate_subjects(sub_ids, psd_nf):
    """Average duplicated subject rows if they exist."""
    sub_ids = [str(s).strip() for s in sub_ids]
    df = pd.DataFrame({"subject_id": sub_ids})
    df["row"] = np.arange(len(sub_ids))
    groups = df.groupby("subject_id")["row"].apply(list)

    if (groups.apply(len) > 1).any():
        unique_ids = []
        unique_psd = []
        for sid, idxs in groups.items():
            idxs = np.array(idxs, dtype=int)
            unique_psd.append(np.nanmean(psd_nf[idxs, :], axis=0))
            unique_ids.append(sid)
        return unique_ids, np.stack(unique_psd, axis=0)

    return sub_ids, psd_nf


def load_task_mat_roiavg(task: str):
    """
    Load one task MAT file and average PSD across ROIs.

    Returns
    -------
    freqs : np.ndarray
        Frequency axis.
    sub_ids : list[str]
        Subject IDs.
    psd_roi_mean : np.ndarray
        PSD averaged across ROIs, shape [Nsub, F].
    """
    path = PSD_DIR / MAT_NAME.format(task=task)
    if not path.exists():
        raise FileNotFoundError(f"Missing mat file: {path}")

    data, mode = try_loadmat_scipy(path)

    if mode == "scipy":
        freqs = np.squeeze(np.asarray(data.get("freqs_hz", None)))
        if freqs is None or freqs.size == 0:
            raise ValueError(f"[{task}] freqs_hz not found in {path}")
        freqs = freqs.flatten().astype(float)

        sub_ids_raw = data.get("sub_ids", None)
        if sub_ids_raw is None:
            raise ValueError(f"[{task}] sub_ids not found in {path}")
        arr = np.asarray(sub_ids_raw).squeeze()
        sub_ids = [str(v).strip() for v in (arr.flatten() if arr.ndim > 0 else [arr])]

        psd_struct = data.get("psd", None)
        if psd_struct is None:
            raise ValueError(f"[{task}] psd not found in {path}")

        n_freqs = len(freqs)
        n_sub = len(sub_ids)

        roi_fixed = []
        for roi_name in ROI_NAMES:
            if not hasattr(psd_struct, roi_name):
                raise ValueError(f"[{task}] psd.{roi_name} not found")
            mat = np.asarray(getattr(psd_struct, roi_name))
            roi_fixed.append(fix_psd_shape(mat, nsub_expected=n_sub, f_expected=n_freqs))

        roi_stack = np.stack(roi_fixed, axis=0)
        psd_roi_mean = np.nanmean(roi_stack, axis=0)

        sub_ids, psd_roi_mean = deduplicate_subjects(sub_ids, psd_roi_mean)
        return freqs, sub_ids, psd_roi_mean

    import h5py

    with h5py.File(path, "r") as file_obj:
        freqs = h5_read_numeric(file_obj, "freqs_hz").astype(float).flatten()
        sub_ids = h5_read_cellstr(file_obj, "sub_ids")

        if "psd" not in file_obj:
            raise ValueError(f"[{task}] 'psd' group not found in {path}")
        group = file_obj["psd"]

        n_freqs = len(freqs)
        n_sub = len(sub_ids)

        roi_fixed = []
        for roi_name in ROI_NAMES:
            if roi_name not in group:
                raise ValueError(f"[{task}] psd/{roi_name} not found. Found: {list(group.keys())}")
            mat = np.array(group[roi_name])
            roi_fixed.append(fix_psd_shape(mat, nsub_expected=n_sub, f_expected=n_freqs))

        roi_stack = np.stack(roi_fixed, axis=0)
        psd_roi_mean = np.nanmean(roi_stack, axis=0)

        sub_ids, psd_roi_mean = deduplicate_subjects(sub_ids, psd_roi_mean)
        return freqs, sub_ids, psd_roi_mean


def compute_relative_band(freqs, psd_nf, band_num, band_den):
    """
    Compute relative band power:
        ∫ PSD(f) df over band_num / ∫ PSD(f) df over band_den
    """
    fmin_num, fmax_num = band_num
    fmin_den, fmax_den = band_den

    mask_num = (freqs >= fmin_num) & (freqs <= fmax_num)
    mask_den = (freqs >= fmin_den) & (freqs <= fmax_den)

    if not np.any(mask_num):
        raise ValueError(f"No frequencies in numerator band {band_num}")
    if not np.any(mask_den):
        raise ValueError(f"No frequencies in denominator band {band_den}")

    numerator = np.trapz(psd_nf[:, mask_num], freqs[mask_num], axis=1)
    denominator = np.trapz(psd_nf[:, mask_den], freqs[mask_den], axis=1)

    relative_power = numerator / np.maximum(denominator, EPS)

    if USE_LOG10_RATIO:
        relative_power = np.log10(np.maximum(relative_power, EPS))

    return relative_power


def build_long_table(band_name: str, band_range):
    """Build long-format subject-task table for one band."""
    rows = []

    for task in TASKS:
        freqs, sub_ids, psd_roi_mean = load_task_mat_roiavg(task)
        rel_power = compute_relative_band(freqs, psd_roi_mean, band_range, F_TOTAL)

        for sid, value in zip(sub_ids, rel_power):
            rows.append(
                {
                    "subject_id": str(sid),
                    "task": task,
                    "value": float(value),
                    "band": band_name,
                }
            )

    df = pd.DataFrame(rows)
    df["task"] = df["task"].astype(str).str.lower()
    df["subject_id"] = df["subject_id"].astype(str)
    return df


def make_wide_table(df_long: pd.DataFrame):
    """Convert long-format table to subject-by-task wide table."""
    df = df_long.copy()
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df = df.dropna(subset=["value"])
    wide = df.pivot_table(index="subject_id", columns="task", values="value", aggfunc="mean")
    wide = wide.reindex(columns=TASKS)
    return wide


def normal_approx_z_from_wilcoxon(differences, w_stat):
    """Approximate z for the Wilcoxon signed-rank test."""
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


def p_to_star(p_value):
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


def pairwise_wilcoxon_holm(wide: pd.DataFrame):
    """Run pairwise Wilcoxon signed-rank tests with Holm correction."""
    rows = []

    for task_a, task_b in itertools.combinations(TASKS, 2):
        pair_df = pd.DataFrame(
            {
                "a": wide[task_a],
                "b": wide[task_b],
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
            continue

        result = stats.wilcoxon(
            x,
            y,
            alternative="two-sided",
            zero_method="wilcox",
        )

        w_stat = float(result.statistic)
        p_raw = float(result.pvalue)

        z_value, n_nonzero = normal_approx_z_from_wilcoxon(differences, w_stat)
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

    output_df["star"] = output_df["p_adj"].apply(
        lambda p: p_to_star(p) if np.isfinite(p) else ""
    )
    output_df.loc[~output_df["reject"], "star"] = ""

    output_df["task_a_disp"] = output_df["task_a"].map(TASK_DISPLAY)
    output_df["task_b_disp"] = output_df["task_b"].map(TASK_DISPLAY)

    output_df = output_df.sort_values(
        ["p_adj", "p_raw"],
        na_position="last",
    ).reset_index(drop=True)

    return output_df


def process_band(band_name: str, band_range):
    """Run pairwise Wilcoxon tests for one band."""
    print(f"\n========== {band_name.upper()} ==========")

    df_long = build_long_table(band_name, band_range)
    print(f"[INFO] Loaded rows: {len(df_long)} | subjects={df_long['subject_id'].nunique()}")

    wide = make_wide_table(df_long)
    df_pairs = pairwise_wilcoxon_holm(wide)

    output_csv = OUTPUT_DIR / f"rel_{band_name}_pairwise_wilcoxon_holm.csv"
    df_pairs.to_csv(output_csv, index=False)

    print(f"[OK] Saved pairwise CSV: {output_csv}")

    significant_df = df_pairs[df_pairs["reject"] == True]
    if significant_df.empty:
        print("[INFO] No significant pairs after Holm correction.")
    else:
        print("[SIG] Significant pairs after Holm correction:")
        for _, row in significant_df.head(10).iterrows():
            print(
                f"  {row['task_a']} vs {row['task_b']}: "
                f"p_adj={row['p_adj']:.3e}, "
                f"r={row['effect_r']:.3f}, "
                f"median_diff={row['median_diff_a_minus_b']:.6f}, "
                f"{row['star']}"
            )

    summary_rows = []
    for _, row in df_pairs.iterrows():
        summary_rows.append(
            {
                "band": band_name,
                "metric": BAND_LABELS[band_name],
                "task_a": row["task_a"],
                "task_b": row["task_b"],
                "task_a_disp": row["task_a_disp"],
                "task_b_disp": row["task_b_disp"],
                "fmin": band_range[0],
                "fmax": band_range[1],
                "fmin_total": F_TOTAL[0],
                "fmax_total": F_TOTAL[1],
                "n_pair": row["n_pair"],
                "n_nonzero": row["n_nonzero"],
                "W": row["W"],
                "p_raw": row["p_raw"],
                "p_adj": row.get("p_adj", np.nan),
                "reject": row.get("reject", False),
                "star": row.get("star", ""),
                "z_approx": row["z_approx"],
                "effect_r": row["effect_r"],
                "median_diff_a_minus_b": row["median_diff_a_minus_b"],
                "use_log10_ratio": USE_LOG10_RATIO,
                "p_adj_method": P_ADJ_METHOD,
                "alpha": ALPHA,
            }
        )

    return pd.DataFrame(summary_rows)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("========== Relative Band Power Pairwise Wilcoxon + Holm ==========")
    print(f"[INFO] PSD_DIR         : {PSD_DIR}")
    print(f"[INFO] OUTPUT_DIR      : {OUTPUT_DIR}")
    print(f"[INFO] TASKS           : {TASKS}")
    print(f"[INFO] ROI_NAMES       : {ROI_NAMES}")
    print(f"[INFO] F_TOTAL         : {F_TOTAL}")
    print(f"[INFO] alpha           : {ALPHA}")
    print(f"[INFO] p_adj_method    : {P_ADJ_METHOD}")
    print(f"[INFO] USE_LOG10_RATIO : {USE_LOG10_RATIO}")

    all_summary = []

    for band_name, band_range in BANDS.items():
        print(f"[INFO] {band_name.upper()} band: {band_range}")
        band_summary = process_band(band_name, band_range)
        all_summary.append(band_summary)

    summary_df = pd.concat(all_summary, ignore_index=True)
    summary_csv = OUTPUT_DIR / "relative_band_power_pairwise_summary.csv"
    summary_df.to_csv(summary_csv, index=False)

    print(f"\n[OK] Saved summary CSV: {summary_csv}")
    print("========== DONE ==========")


if __name__ == "__main__":
    main()