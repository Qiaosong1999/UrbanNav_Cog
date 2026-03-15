# -*- coding: utf-8 -*-

"""
Merge subject-level EEGNet .mat files into task-level .mat files.

Input structure
---------------
results/eegnet/
    task1/
        task1_P01.mat
        task1_P02.mat
        ...
    task2/
        task2_P01.mat
        ...
    ...
    task6/

Each subject-level .mat file is expected to contain:
- TASK
- sub_id
- labels_ref
- X_bins
- bin_names

Assumption
----------
Each bin array is stored as (T, C, S):
- T: time points
- C: channels
- S: scenes

The script converts each bin to canonical shape (S, C, T),
then concatenates all subjects within each task along the scene dimension.

Output
------
results/eegnet_merged/
    Task1.mat
    Task2.mat
    ...
    Task6.mat

Each output file contains:
- TASK
- labels_ref
- bin_names
- bin_00, bin_01, ...
- subject_id
- scene_index
- source_mat
"""

from pathlib import Path
import numpy as np
import h5py


# =========================================================
# Paths
# =========================================================
INPUT_ROOT = Path("results") / "eegnet"
OUTPUT_ROOT = Path("results") / "eegnet_merged"
OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

TASKS = [f"task{i}" for i in range(1, 7)]

# =========================================================
# Settings
# =========================================================
EXPECTED_CH = 32
EXPECTED_T = 100


def read_matlab_char_array(dataset: h5py.Dataset) -> str:
    """Read a MATLAB char array stored in v7.3 format."""
    values = dataset[()].flatten()

    if values.dtype == np.uint16:
        return "".join(chr(int(x)) for x in values if int(x) != 0)

    if values.dtype.kind in ("S", "U"):
        try:
            return "".join(
                x.decode("utf-8") if isinstance(x, (bytes, bytearray)) else str(x)
                for x in values
            )
        except Exception:
            return "".join(str(x) for x in values)

    return str(dataset[()])


def read_scalar_string(mat_file: h5py.File, key: str) -> str:
    """Read one scalar string variable."""
    obj = mat_file.get(key, None)
    if obj is None:
        raise KeyError(f"Missing key: {key}")

    if isinstance(obj, h5py.Dataset):
        return read_matlab_char_array(obj)

    return str(obj)


def read_cell_string_list(mat_file: h5py.File, key: str) -> list[str]:
    """Read a MATLAB cell array of strings stored as references."""
    obj = mat_file.get(key, None)
    if obj is None:
        raise KeyError(f"Missing key: {key}")

    if isinstance(obj, h5py.Dataset) and obj.dtype == h5py.ref_dtype:
        refs = obj[()].flatten()
        output = []

        for ref in refs:
            ds = mat_file[ref]
            output.append(read_matlab_char_array(ds))

        return output

    raise TypeError(f"Unsupported cell-string format for key={key}")


def read_xbins_refs(mat_file: h5py.File):
    """Read references to X_bins."""
    xbins = mat_file.get("X_bins", None)
    if xbins is None:
        raise KeyError("Missing variable: X_bins")

    if not (isinstance(xbins, h5py.Dataset) and xbins.dtype == h5py.ref_dtype):
        raise TypeError("X_bins is not stored as a reference dataset.")

    return xbins[()].flatten()


def write_string_dataset(group: h5py.Group, name: str, values):
    """Write a UTF-8 string dataset."""
    dtype = h5py.string_dtype(encoding="utf-8")
    group.create_dataset(name, data=np.asarray(values, dtype=object), dtype=dtype)


def to_sct(array_tcs: np.ndarray) -> np.ndarray:
    """
    Convert (T, C, S) to (S, C, T).
    """
    if array_tcs.ndim != 3:
        raise ValueError(f"Expected a 3D array, got shape={array_tcs.shape}")

    t, c, s = array_tcs.shape

    if c != EXPECTED_CH:
        raise ValueError(f"Expected {EXPECTED_CH} channels, got shape={array_tcs.shape}")

    if EXPECTED_T is not None and t != EXPECTED_T:
        raise ValueError(f"Expected T={EXPECTED_T}, got shape={array_tcs.shape}")

    return np.transpose(array_tcs, (2, 1, 0))


def merge_one_task(task_name: str, files: list[Path]) -> None:
    """Merge all subject-level .mat files for one task."""
    if not files:
        print(f"[Warning] {task_name}: no files found, skipped.")
        return

    print(f"\n=== Merging {task_name}: {len(files)} subject files ===")

    with h5py.File(files[0], "r") as mat_template:
        task0 = read_scalar_string(mat_template, "TASK")
        labels_ref0 = read_cell_string_list(mat_template, "labels_ref")
        bin_names0 = read_cell_string_list(mat_template, "bin_names")
        xbins_refs0 = read_xbins_refs(mat_template)
        n_bins = len(xbins_refs0)

        bin0 = mat_template[xbins_refs0[0]][()]
        if bin0.ndim != 3:
            raise ValueError(f"Template {files[0].name}: bin0 shape is not 3D: {bin0.shape}")

        t0, c0, _ = bin0.shape

        if c0 != EXPECTED_CH:
            raise ValueError(
                f"Template {files[0].name}: expected {EXPECTED_CH} channels, got {bin0.shape}"
            )

        if EXPECTED_T is not None and t0 != EXPECTED_T:
            raise ValueError(
                f"Template {files[0].name}: expected T={EXPECTED_T}, got {bin0.shape}"
            )

        if task0.lower() != task_name.lower():
            raise ValueError(
                f"Template {files[0].name}: TASK='{task0}' does not match '{task_name}'"
            )

        print(f"[Info] Template bin0 shape (T, C, S) = {bin0.shape}")

    total_scenes = 0
    per_file_scene_counts = []

    for file_path in files:
        with h5py.File(file_path, "r") as mat_file:
            task_i = read_scalar_string(mat_file, "TASK")
            if task_i.lower() != task_name.lower():
                raise ValueError(
                    f"{file_path.name}: TASK='{task_i}' does not match '{task_name}'"
                )

            labels_i = read_cell_string_list(mat_file, "labels_ref")
            if [x.lower() for x in labels_i] != [x.lower() for x in labels_ref0]:
                raise ValueError(f"{file_path.name}: labels_ref mismatch")

            bin_names_i = read_cell_string_list(mat_file, "bin_names")
            if bin_names_i != bin_names0:
                raise ValueError(f"{file_path.name}: bin_names mismatch")

            xbins_refs = read_xbins_refs(mat_file)
            if len(xbins_refs) != n_bins:
                raise ValueError(
                    f"{file_path.name}: number of bins mismatch ({len(xbins_refs)} vs {n_bins})"
                )

            bin0_i = mat_file[xbins_refs[0]][()]
            if bin0_i.ndim != 3:
                raise ValueError(f"{file_path.name}: bin0 is not 3D, got {bin0_i.shape}")

            t_i, c_i, s_i = bin0_i.shape

            if c_i != EXPECTED_CH:
                raise ValueError(f"{file_path.name}: expected {EXPECTED_CH} channels, got {bin0_i.shape}")

            if EXPECTED_T is not None and t_i != EXPECTED_T:
                raise ValueError(f"{file_path.name}: expected T={EXPECTED_T}, got {bin0_i.shape}")

            for bi, ref in enumerate(xbins_refs):
                arr = mat_file[ref]
                if arr.shape != (t_i, c_i, s_i):
                    raise ValueError(
                        f"{file_path.name}: bin_{bi:02d} shape {arr.shape} "
                        f"does not match expected {(t_i, c_i, s_i)}"
                    )

            per_file_scene_counts.append(s_i)
            total_scenes += s_i

    print(f"[Info] {task_name}: total scenes = {total_scenes}")

    out_path = OUTPUT_ROOT / f"Task{task_name[-1]}.mat"
    string_dtype = h5py.string_dtype(encoding="utf-8")

    with h5py.File(out_path, "w") as out_file:
        write_string_dataset(out_file, "TASK", [task_name])
        write_string_dataset(out_file, "labels_ref", labels_ref0)
        write_string_dataset(out_file, "bin_names", bin_names0)

        ds_subject_id = out_file.create_dataset("subject_id", shape=(total_scenes,), dtype=string_dtype)
        ds_source_mat = out_file.create_dataset("source_mat", shape=(total_scenes,), dtype=string_dtype)
        ds_scene_index = out_file.create_dataset("scene_index", shape=(total_scenes,), dtype=np.int32)

        target_t = EXPECTED_T if EXPECTED_T is not None else t0

        bin_datasets = []
        for bi in range(n_bins):
            bin_datasets.append(
                out_file.create_dataset(
                    f"bin_{bi:02d}",
                    shape=(total_scenes, EXPECTED_CH, target_t),
                    dtype=np.float32,
                    chunks=(min(256, total_scenes), EXPECTED_CH, target_t),
                    compression="gzip",
                    compression_opts=4,
                )
            )

        cursor = 0
        for file_path, scene_count in zip(files, per_file_scene_counts):
            with h5py.File(file_path, "r") as mat_file:
                subject_id = read_scalar_string(mat_file, "sub_id")
                xbins_refs = read_xbins_refs(mat_file)

                ds_subject_id[cursor:cursor + scene_count] = np.asarray(
                    [subject_id] * scene_count, dtype=object
                )
                ds_source_mat[cursor:cursor + scene_count] = np.asarray(
                    [file_path.name] * scene_count, dtype=object
                )
                ds_scene_index[cursor:cursor + scene_count] = np.arange(scene_count, dtype=np.int32)

                for bi, ref in enumerate(xbins_refs):
                    arr_tcs = mat_file[ref][()].astype(np.float32)
                    arr_sct = to_sct(arr_tcs)
                    bin_datasets[bi][cursor:cursor + scene_count, :, :] = arr_sct

            cursor += scene_count
            print(f"  - {file_path.name}: +{scene_count} scenes -> {cursor}/{total_scenes}")

        if cursor != total_scenes:
            raise RuntimeError("Final cursor does not match total scene count.")

        out_file.attrs["nBins"] = n_bins
        out_file.attrs["nChan"] = EXPECTED_CH
        out_file.attrs["T"] = target_t

    print(f"[Saved] {out_path}")


def main() -> None:
    for task_name in TASKS:
        task_dir = INPUT_ROOT / task_name
        files = sorted(task_dir.glob(f"{task_name}_P*.mat")) if task_dir.exists() else []
        merge_one_task(task_name, files)


if __name__ == "__main__":
    main()