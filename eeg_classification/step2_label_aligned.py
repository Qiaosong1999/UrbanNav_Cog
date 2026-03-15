# -*- coding: utf-8 -*-

"""
Build a label-aligned manifest for EEGNet training.

This script:
1. Reads subject-level MATLAB v7.3 files exported for EEGNet.
2. Extracts task, subject, scene, and bin information.
3. Assigns labels according to the selected label mode.
4. Saves a manifest table for downstream training.
5. Optionally saves a label-to-id mapping.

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

Each .mat file is expected to contain:
- TASK
- sub_id
- labels_ref
- X_bins
- bin_names
- scenes
- N_POST_SAMPLES
- BIN_STEP_SAMP

Outputs
-------
results/eegnet/
    manifest.csv
    label_map.json
"""

from pathlib import Path
import re
import json
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import h5py


# =========================================================
# Paths
# =========================================================
EEGNET_ROOT = Path("results") / "eegnet"
OUT_MANIFEST = EEGNET_ROOT / "manifest.csv"

# =========================================================
# Settings
# =========================================================
# Label mode:
# - "task": use task1-task6 as labels
# - "scene_csv": load labels from an external CSV
LABEL_MODE = "task"

# Required only when LABEL_MODE == "scene_csv"
SCENE_LABEL_CSV = Path("results") / "eegnet" / "scene_labels.csv"

# If True, each (scene, bin) becomes one row
# If False, each (scene) becomes one row
EXPAND_BINS = False


def read_matlab_char_array(dataset: h5py.Dataset) -> str:
    """Read a MATLAB char array stored in v7.3 format."""
    values = dataset[()]

    if isinstance(values, np.ndarray):
        flat = values.flatten()

        if flat.dtype == np.uint16:
            return "".join(chr(int(x)) for x in flat if int(x) != 0)

        if flat.dtype.kind in ("S", "O", "U"):
            try:
                return "".join(
                    x.decode("utf-8") if isinstance(x, (bytes, bytearray)) else str(x)
                    for x in flat
                )
            except Exception:
                return "".join(str(x) for x in flat)

    return str(values)


def read_scalar_string(mat_file: h5py.File, key: str) -> str:
    """Read one scalar string variable from a MATLAB v7.3 file."""
    obj = mat_file.get(key, None)
    if obj is None:
        raise KeyError(f"Missing key in mat file: {key}")

    if isinstance(obj, h5py.Dataset):
        return read_matlab_char_array(obj)

    if isinstance(obj, h5py.Group):
        for sub_key in obj.keys():
            if isinstance(obj[sub_key], h5py.Dataset):
                return read_matlab_char_array(obj[sub_key])
        return str(list(obj.keys()))

    return str(obj)


def read_cell_string_list(mat_file: h5py.File, key: str) -> List[str]:
    """Read a MATLAB cell array of strings stored as references."""
    obj = mat_file.get(key, None)
    if obj is None:
        raise KeyError(f"Missing key in mat file: {key}")

    if isinstance(obj, h5py.Dataset) and obj.dtype == h5py.ref_dtype:
        refs = obj[()].flatten()
        output = []

        for ref in refs:
            if not ref:
                output.append("")
                continue

            ds = mat_file[ref]
            if isinstance(ds, h5py.Dataset):
                output.append(read_matlab_char_array(ds))
            else:
                output.append(str(ds))

        return output

    if isinstance(obj, h5py.Dataset):
        values = obj[()]
        if isinstance(values, np.ndarray) and values.dtype.kind in ("U", "S"):
            return [str(x) for x in values.flatten().tolist()]
        return [read_matlab_char_array(obj)]

    raise TypeError(f"Unsupported MATLAB cell-string format for key: {key}")


def infer_task_id(task_name: str) -> int:
    """Convert task name such as task1 to zero-based label id."""
    match = re.match(r"task(\d+)", task_name.strip().lower())
    if not match:
        raise ValueError(f"Cannot parse task id from TASK='{task_name}'")
    return int(match.group(1)) - 1


def load_scene_label_table(csv_path: Path) -> Tuple[Dict[Tuple[str, str], int], Dict[str, int]]:
    """
    Load scene-level labels from CSV.

    Required columns:
    - task
    - scene
    - y
      or
    - label
    """
    df = pd.read_csv(csv_path)
    columns_lower = {col.lower(): col for col in df.columns}

    if "task" not in columns_lower or "scene" not in columns_lower:
        raise ValueError(
            f"Scene label CSV must contain columns 'task' and 'scene'. Got: {list(df.columns)}"
        )

    task_col = columns_lower["task"]
    scene_col = columns_lower["scene"]

    if "y" in columns_lower:
        y_col = columns_lower["y"]
        df[y_col] = df[y_col].astype(int)

        mapping = {
            (str(task).strip(), str(scene).strip()): int(y)
            for task, scene, y in zip(df[task_col], df[scene_col], df[y_col])
        }
        return mapping, {}

    if "label" in columns_lower:
        label_col = columns_lower["label"]
        label_names = sorted(df[label_col].astype(str).unique().tolist())
        label_to_id = {label: i for i, label in enumerate(label_names)}

        mapping = {
            (str(task).strip(), str(scene).strip()): label_to_id[str(label)]
            for task, scene, label in zip(df[task_col], df[scene_col], df[label_col])
        }
        return mapping, label_to_id

    raise ValueError(
        f"Scene label CSV must contain either 'y' or 'label'. Got: {list(df.columns)}"
    )


def collect_mat_files(root_dir: Path) -> List[Path]:
    """Collect all subject-level .mat files from task subdirectories."""
    mat_files = []

    for task_dir in sorted(root_dir.glob("task*")):
        if task_dir.is_dir():
            mat_files.extend(sorted(task_dir.glob("task*_P*.mat")))

    return mat_files


def main() -> None:
    mat_files = collect_mat_files(EEGNET_ROOT)
    if not mat_files:
        raise FileNotFoundError(f"No .mat files found under: {EEGNET_ROOT}")

    scene_label_map = None
    label_to_id: Dict[str, int] = {}

    if LABEL_MODE == "scene_csv":
        if not SCENE_LABEL_CSV.exists():
            raise FileNotFoundError(f"Scene label CSV not found: {SCENE_LABEL_CSV}")
        scene_label_map, label_to_id = load_scene_label_table(SCENE_LABEL_CSV)

    rows = []

    for file_path in mat_files:
        with h5py.File(file_path, "r") as mat_file:
            task_name = read_scalar_string(mat_file, "TASK")
            subject_id = read_scalar_string(mat_file, "sub_id")

            try:
                scenes = read_cell_string_list(mat_file, "scenes")
            except Exception as exc:
                raise KeyError(
                    f"Missing or unreadable 'scenes' in {file_path.name}"
                ) from exc

            bin_names = read_cell_string_list(mat_file, "bin_names")

            if LABEL_MODE == "task":
                y_task = infer_task_id(task_name)
                label_to_id = {f"task{i}": i - 1 for i in range(1, 7)}

                if not EXPAND_BINS:
                    for scene_index, scene_name in enumerate(scenes):
                        rows.append(
                            {
                                "task": task_name,
                                "subject_id": subject_id,
                                "scene": scene_name,
                                "scene_index": scene_index,
                                "y": y_task,
                                "mat_path": str(file_path),
                            }
                        )
                else:
                    for scene_index, scene_name in enumerate(scenes):
                        for bin_idx, bin_name in enumerate(bin_names):
                            rows.append(
                                {
                                    "task": task_name,
                                    "subject_id": subject_id,
                                    "scene": scene_name,
                                    "scene_index": scene_index,
                                    "bin_idx": bin_idx,
                                    "bin_name": bin_name,
                                    "y": y_task,
                                    "mat_path": str(file_path),
                                }
                            )

            elif LABEL_MODE == "scene_csv":
                if scene_label_map is None:
                    raise RuntimeError("Scene label map is not initialized.")

                if not EXPAND_BINS:
                    for scene_index, scene_name in enumerate(scenes):
                        key = (task_name.strip(), scene_name.strip())
                        if key not in scene_label_map:
                            raise KeyError(
                                f"Missing label for (task, scene)=({task_name}, {scene_name})"
                            )

                        rows.append(
                            {
                                "task": task_name,
                                "subject_id": subject_id,
                                "scene": scene_name,
                                "scene_index": scene_index,
                                "y": int(scene_label_map[key]),
                                "mat_path": str(file_path),
                            }
                        )
                else:
                    for scene_index, scene_name in enumerate(scenes):
                        key = (task_name.strip(), scene_name.strip())
                        if key not in scene_label_map:
                            raise KeyError(
                                f"Missing label for (task, scene)=({task_name}, {scene_name})"
                            )

                        y_scene = int(scene_label_map[key])

                        for bin_idx, bin_name in enumerate(bin_names):
                            rows.append(
                                {
                                    "task": task_name,
                                    "subject_id": subject_id,
                                    "scene": scene_name,
                                    "scene_index": scene_index,
                                    "bin_idx": bin_idx,
                                    "bin_name": bin_name,
                                    "y": y_scene,
                                    "mat_path": str(file_path),
                                }
                            )
            else:
                raise ValueError(f"Unknown LABEL_MODE: {LABEL_MODE}")

    manifest = pd.DataFrame(rows)

    required_columns = (
        ["task", "subject_id", "scene", "bin_idx", "y", "mat_path"]
        if EXPAND_BINS
        else ["task", "subject_id", "scene", "y", "mat_path"]
    )

    for column in required_columns:
        if column not in manifest.columns:
            raise RuntimeError(f"Manifest is missing required column: {column}")

    manifest.to_csv(OUT_MANIFEST, index=False, encoding="utf-8-sig")

    out_label_map = EEGNET_ROOT / "label_map.json"
    if label_to_id:
        with open(out_label_map, "w", encoding="utf-8") as file:
            json.dump(label_to_id, file, ensure_ascii=False, indent=2)

    print(f"[Saved] {OUT_MANIFEST}")
    if label_to_id:
        print(f"[Saved] {out_label_map}")
    print(f"Rows: {len(manifest)} | LABEL_MODE={LABEL_MODE} | EXPAND_BINS={EXPAND_BINS}")


if __name__ == "__main__":
    main()