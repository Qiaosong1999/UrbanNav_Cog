# -*- coding: utf-8 -*-

"""
Convert merged Task1-Task6 .mat files to NPY files for EEGNet training.

This script:
1. Reads task-level MATLAB v7.3 files from the merged EEG directory.
2. Checks bin consistency across all tasks.
3. Writes one NPY file for each time bin using open_memmap.
4. Writes y.npy, subject_id.npy, and meta.csv.

Input
-----
results/eegnet_merged/
    Task1.mat
    Task2.mat
    ...
    Task6.mat

Each task-level .mat file is expected to contain:
- bin_00, bin_01, ...
- subject_id

Each bin dataset must have shape:
- (N_task, C, T)

Outputs
-------
results/eegnet_npy/
    X_bin_00.npy
    X_bin_01.npy
    ...
    y.npy
    subject_id.npy
    meta.csv
"""

from pathlib import Path
import re

import h5py
import numpy as np
import pandas as pd


# =========================================================
# Paths
# =========================================================
MAT_ROOT = Path("results") / "eegnet_merged"
OUT_DIR = Path("results") / "eegnet_npy"
OUT_DIR.mkdir(parents=True, exist_ok=True)

TASK_IDS = [1, 2, 3, 4, 5, 6]


def list_bin_keys(mat_file: h5py.File) -> list[str]:
    """List all bin datasets in one merged task file."""
    keys = [key for key in mat_file.keys() if re.match(r"bin_\d{2}$", key)]
    keys = sorted(keys)

    if not keys:
        raise KeyError("No bin_XX datasets found in this .mat file.")

    return keys


def decode_subject_id_array(raw_values) -> list[str]:
    """Decode subject_id values from an HDF5 dataset."""
    output = []

    for value in np.asarray(raw_values).flatten():
        if isinstance(value, (bytes, bytearray)):
            output.append(value.decode("utf-8", errors="ignore"))
        else:
            output.append(str(value))

    return output


def main() -> None:
    task_paths = []

    for task_id in TASK_IDS:
        task_path = MAT_ROOT / f"Task{task_id}.mat"
        if not task_path.exists():
            raise FileNotFoundError(task_path)
        task_paths.append((task_id, task_path))

    # =====================================================
    # Pass 1: scan files and check consistency
    # =====================================================
    print("========== Pass 1: scanning merged task files ==========")

    bin_keys_ref = None
    total_n = 0
    per_task_n = []
    c_ref = None
    t_ref = None
    max_subject_len = 1

    for task_id, task_path in task_paths:
        with h5py.File(task_path, "r") as mat_file:
            bin_keys = list_bin_keys(mat_file)

            if bin_keys_ref is None:
                bin_keys_ref = bin_keys
                print(f"[Info] Discovered bins ({len(bin_keys_ref)}): {bin_keys_ref}")
            else:
                if bin_keys != bin_keys_ref:
                    raise ValueError(
                        f"[Error] Bin keys mismatch in {task_path.name}.\n"
                        f"Reference: {bin_keys_ref}\n"
                        f"Current  : {bin_keys}"
                    )

            shape = mat_file[bin_keys_ref[0]].shape
            if len(shape) != 3:
                raise ValueError(
                    f"[Error] {task_path.name}:{bin_keys_ref[0]} has shape {shape}, expected 3D (N, C, T)."
                )

            n_task, c_task, t_task = map(int, shape)

            if "subject_id" not in mat_file:
                raise KeyError(f"[Error] {task_path.name} is missing subject_id.")

            raw_subjects = mat_file["subject_id"][:]
            subjects = decode_subject_id_array(raw_subjects)

            if len(subjects) != n_task:
                raise ValueError(
                    f"[Error] {task_path.name}: subject_id length {len(subjects)} does not match N={n_task}."
                )

            for subject in subjects:
                max_subject_len = max(max_subject_len, len(subject))

            for bin_key in bin_keys_ref:
                if tuple(mat_file[bin_key].shape) != (n_task, c_task, t_task):
                    raise ValueError(
                        f"[Error] {task_path.name}:{bin_key} shape {mat_file[bin_key].shape} "
                        f"does not match {(n_task, c_task, t_task)}."
                    )

            if c_ref is None:
                c_ref, t_ref = c_task, t_task
            else:
                if c_task != c_ref or t_task != t_ref:
                    raise ValueError(
                        f"[Error] {task_path.name} channel/time mismatch. "
                        f"Reference=(C={c_ref}, T={t_ref}), Current=(C={c_task}, T={t_task})."
                    )

            per_task_n.append(n_task)
            total_n += n_task

            print(f"[OK] {task_path.name}: N={n_task}, C={c_task}, T={t_task}")

    if bin_keys_ref is None:
        raise RuntimeError("No bin keys were discovered.")

    n_bins = len(bin_keys_ref)
    subject_dtype = f"U{max_subject_len}"

    print(f"\n[Summary] total_N={total_n}, C={c_ref}, T={t_ref}, nBins={n_bins}")
    print(f"[Summary] subject_id max length={max_subject_len}, dtype={subject_dtype}")

    # =====================================================
    # Create output memmaps
    # =====================================================
    print("\n========== Creating output NPY files ==========")

    x_memmaps = {}

    for bin_key in bin_keys_ref:
        out_path = OUT_DIR / f"X_{bin_key}.npy"
        x_memmaps[bin_key] = np.lib.format.open_memmap(
            out_path,
            mode="w+",
            dtype=np.float32,
            shape=(total_n, c_ref, t_ref),
        )
        print(f"[OK] Created {out_path.name} with shape {(total_n, c_ref, t_ref)}")

    y_path = OUT_DIR / "y.npy"
    y_memmap = np.lib.format.open_memmap(
        y_path,
        mode="w+",
        dtype=np.int64,
        shape=(total_n,),
    )
    print(f"[OK] Created {y_path.name} with shape {(total_n,)}")

    subject_path = OUT_DIR / "subject_id.npy"
    subject_memmap = np.lib.format.open_memmap(
        subject_path,
        mode="w+",
        dtype=subject_dtype,
        shape=(total_n,),
    )
    print(f"[OK] Created {subject_path.name} with shape {(total_n,)} and dtype {subject_dtype}")

    meta_rows = []

    # =====================================================
    # Pass 2: write data
    # =====================================================
    print("\n========== Pass 2: writing data ==========")

    cursor = 0

    for (task_id, task_path), n_task in zip(task_paths, per_task_n):
        y_value = task_id - 1

        with h5py.File(task_path, "r") as mat_file:
            subjects = decode_subject_id_array(mat_file["subject_id"][:])

            y_memmap[cursor:cursor + n_task] = y_value
            subject_memmap[cursor:cursor + n_task] = np.array(subjects, dtype=subject_dtype)

            for bin_key in bin_keys_ref:
                block = mat_file[bin_key][:].astype(np.float32)
                x_memmaps[bin_key][cursor:cursor + n_task, :, :] = block

            for idx in range(n_task):
                meta_rows.append(
                    {
                        "global_index": cursor + idx,
                        "task_id": task_id,
                        "y": y_value,
                        "subject_id": subjects[idx],
                        "sample_index_in_task": idx,
                        "source_task_mat": task_path.name,
                    }
                )

        print(f"[OK] Wrote {task_path.name} -> rows [{cursor}, {cursor + n_task})")
        cursor += n_task

    if cursor != total_n:
        raise RuntimeError("Final cursor does not match total sample count.")

    for bin_key in bin_keys_ref:
        x_memmaps[bin_key].flush()
    y_memmap.flush()
    subject_memmap.flush()

    meta_csv_path = OUT_DIR / "meta.csv"
    pd.DataFrame(meta_rows).to_csv(meta_csv_path, index=False, encoding="utf-8-sig")

    print("\n========== Done ==========")
    print(f"[OK] Saved {len(bin_keys_ref)} X_bin files, y.npy, subject_id.npy, and meta.csv")
    print(f"[OK] Output directory: {OUT_DIR}")


if __name__ == "__main__":
    main()