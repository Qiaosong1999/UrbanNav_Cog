# -*- coding: utf-8 -*-
"""
Compute relative band power from ROI-level PSD MAT files and perform
Friedman tests across tasks.

Relative band power (linear):
    relative_power = ∫_band PSD(f) df / ∫_1^45 PSD(f) df

Bands
-----
- Theta: 3-7 Hz
- Alpha: 8-12 Hz
- Beta : 13-20 Hz

Notes
-----
- Relative power is computed in the linear PSD domain.
- No visualization is generated.
- Both standard MAT files and MATLAB v7.3 files are supported.

Input
-----
results/psd/taskX_psd_roi_subject.mat

Expected variables
------------------
- freqs_hz
- sub_ids
- psd: ROI fields (Frontal, Central, Parietal, Occipital, Temporal)

Output
------
results/psd_relative_power_stats/
    rel_theta_friedman_overall.txt
    rel_alpha_friedman_overall.txt
    rel_beta_friedman_overall.txt
    relative_band_power_friedman_summary.csv
"""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats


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


def friedman_overall(df_wide: pd.DataFrame):
    """Run Friedman test on complete cases only."""
    df_complete = df_wide.dropna(axis=0, how="any")
    n_complete = df_complete.shape[0]

    if n_complete < 3:
        return np.nan, np.nan, n_complete

    arrays = [df_complete[task].values for task in TASKS]
    chi2, p = stats.friedmanchisquare(*arrays)
    return float(chi2), float(p), n_complete


def format_p(p: float):
    """Format p-value for reporting."""
    if not np.isfinite(p):
        return "NA"
    if p < 1e-16:
        return "< 1e-16"
    if p < 0.001:
        return "< 0.001"
    return f"= {p:.4f}"


def process_band(band_name: str, band_range):
    """Compute one relative band and run Friedman test."""
    print(f"\n========== {band_name.upper()} ==========")

    df_long = build_long_table(band_name, band_range)
    duplicated_pairs = df_long.duplicated(subset=["subject_id", "task"]).sum()

    print(
        f"[INFO] Loaded rows: {len(df_long)} | "
        f"subjects={df_long['subject_id'].nunique()} | "
        f"duplicated_pairs={duplicated_pairs}"
    )

    df_wide = make_wide_table(df_long)
    chi2, p, n_complete = friedman_overall(df_wide)
    p_str = format_p(p)

    out_txt = OUTPUT_DIR / f"rel_{band_name}_friedman_overall.txt"
    with open(out_txt, "w", encoding="utf-8") as file:
        file.write(f"Metric: {BAND_LABELS[band_name]}\n")
        file.write(
            f"Definition: ∫_{band_range[0]}^{band_range[1]} PSD(f)df / "
            f"∫_{F_TOTAL[0]}^{F_TOTAL[1]} PSD(f)df\n"
        )
        file.write("PSD domain: linear\n")
        file.write("Design: within-subject (paired)\n")
        file.write("Overall test: Friedman\n")
        file.write(f"chi2(df=5) = {chi2:.6f}\n")
        file.write(f"p {p_str}\n")
        file.write(f"n_complete_subjects = {n_complete}\n")
        file.write(f"ROI averaged across: {ROI_NAMES}\n")
        file.write(f"USE_LOG10_RATIO = {USE_LOG10_RATIO}\n")

    print(f"[FRIEDMAN] chi2={chi2:.4f}, p{p_str}, n_complete={n_complete}")
    print(f"[OK] Saved stats: {out_txt}")

    return {
        "band": band_name,
        "metric": BAND_LABELS[band_name],
        "fmin": band_range[0],
        "fmax": band_range[1],
        "fmin_total": F_TOTAL[0],
        "fmax_total": F_TOTAL[1],
        "chi2_df5": chi2,
        "p_value": p,
        "p_formatted": p_str,
        "n_complete_subjects": n_complete,
        "n_subjects_total": int(df_long["subject_id"].nunique()),
        "duplicated_pairs": int(duplicated_pairs),
        "use_log10_ratio": USE_LOG10_RATIO,
    }


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("========== Relative Band Power Friedman Statistics ==========")
    print(f"[INFO] TASKS           : {TASKS}")
    print(f"[INFO] ROI_NAMES       : {ROI_NAMES}")
    print(f"[INFO] F_TOTAL         : {F_TOTAL}")
    print(f"[INFO] USE_LOG10_RATIO : {USE_LOG10_RATIO}")
    print(f"[INFO] PSD_DIR         : {PSD_DIR}")
    print(f"[INFO] OUTPUT_DIR      : {OUTPUT_DIR}")

    summary_rows = []

    for band_name, band_range in BANDS.items():
        print(f"[INFO] {band_name.upper()} band: {band_range}")
        summary_rows.append(process_band(band_name, band_range))

    summary_df = pd.DataFrame(summary_rows)
    summary_csv = OUTPUT_DIR / "relative_band_power_friedman_summary.csv"
    summary_df.to_csv(summary_csv, index=False)

    print(f"\n[OK] Saved summary: {summary_csv}")
    print("========== DONE ==========")


if __name__ == "__main__":
    main()