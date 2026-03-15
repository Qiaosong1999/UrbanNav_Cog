# -*- coding: utf-8 -*-
"""
Compute fixation-centered semantic proportions within a circular buffer.

This script analyzes the semantic context surrounding fixation locations
for a single navigation task.

Data organization
-----------------
1. Eye-tracking data (included in UrbanNav_Cog)
   UrbanNav_Cog/preprocessed_et/<task>/fixation/
       scene-xxxx/
           1.txt
           2.txt
           ...

   Each TXT file contains fixation records for one image or frame.
   Required columns include:
   - Location X
   - Location Y
   - Event Type
   - stimuli

2. Semantic segmentation maps (to be prepared by the user)
   external_semantic/semantic/
       scene-xxxx/
           1.png
           2.png
           ...

   These images should correspond to the same frames as the eye-tracking data.
   Users may generate them using any semantic segmentation model.

3. Semantic label definition files (to be prepared by the user)
   external_semantic/semantic_id/
       color_to_id.json
       id_to_name.json
       category.json

   These files define the mapping between RGB colors, semantic class IDs,
   and higher-level semantic categories used in the analysis.

Output
------
results/gaze_semantic_buffer/<task>/
    scene-xxxx_gaze_semantic_r50.csv

Each output row corresponds to one frame and reports the proportion of
semantic categories within a fixation-centered circular buffer.
"""

from pathlib import Path
import json
import re
import numpy as np
import pandas as pd
from PIL import Image


TASK_NAME = "task1"

ET_ROOT = Path("UrbanNav_Cog") / "preprocessed_et" / TASK_NAME / "fixation"
SEM_ROOT = Path("external_semantic") / "semantic"
SEM_ID_ROOT = Path("external_semantic") / "semantic_id"

OUTPUT_DIR = Path("results") / "gaze_semantic_buffer" / TASK_NAME
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RADIUS = 50


def read_eye_tracking_file(file_path: Path) -> pd.DataFrame | None:
    """Read an eye-tracking table with separator fallback."""
    try:
        df = pd.read_csv(file_path, sep="\t", engine="python")
        if df.shape[1] <= 2:
            df = pd.read_csv(file_path, sep=",", engine="python")
        return df
    except Exception:
        try:
            return pd.read_csv(file_path, engine="python")
        except Exception as exc:
            print(f"[Warning] Failed to read {file_path}: {exc}")
            return None


def parse_frame_from_stimuli(stimuli: str) -> int | None:
    """Extract the frame index from a stimulus path."""
    if not isinstance(stimuli, str):
        return None

    stimuli = stimuli.replace("\\", "/")
    match = re.search(r"/(\d+)\.jpg$", stimuli)
    if match:
        return int(match.group(1))

    match = re.search(r"(\d+)\.jpg", stimuli)
    if match:
        return int(match.group(1))

    return None


def load_semantic_definitions(semantic_id_root: Path):
    """Load semantic label mappings."""
    with open(semantic_id_root / "id_to_name.json", "r", encoding="utf-8") as file:
        id_to_name = {int(k): v for k, v in json.load(file).items()}

    with open(semantic_id_root / "color_to_id.json", "r", encoding="utf-8") as file:
        color_to_id_raw = json.load(file)

    with open(semantic_id_root / "category.json", "r", encoding="utf-8") as file:
        category_map = json.load(file)

    rgb_to_id = {
        tuple(map(int, key.split(","))): int(value)
        for key, value in color_to_id_raw.items()
    }

    category_order = list(category_map.keys())

    name_to_category = {}
    for category_name, class_names in category_map.items():
        for class_name in class_names:
            name_to_category[class_name] = category_name

    id_to_category_index = {}
    for class_id, class_name in id_to_name.items():
        category_name = name_to_category.get(class_name)
        if category_name is not None:
            id_to_category_index[class_id] = category_order.index(category_name)

    return rgb_to_id, id_to_name, category_map, category_order, id_to_category_index


def precompute_circular_offsets(radius: int) -> np.ndarray:
    """Precompute pixel offsets within a circular buffer."""
    offsets = []
    radius_squared = radius * radius

    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            if dx * dx + dy * dy <= radius_squared:
                offsets.append((dy, dx))

    return np.array(offsets, dtype=np.int16)


def load_semantic_id_map(
    png_path: Path,
    rgb_to_id: dict[tuple[int, int, int], int]
) -> np.ndarray:
    """Convert an RGB semantic PNG to a class ID map."""
    image = Image.open(png_path).convert("RGB")
    array = np.array(image, dtype=np.uint8)

    flat = array.reshape(-1, 3)
    flat_keys = (
        (flat[:, 0].astype(np.int32) << 16)
        | (flat[:, 1].astype(np.int32) << 8)
        | flat[:, 2].astype(np.int32)
    )

    packed_rgb_to_id = {
        (r << 16) | (g << 8) | b: class_id
        for (r, g, b), class_id in rgb_to_id.items()
    }

    unique_keys, inverse_indices = np.unique(flat_keys, return_inverse=True)
    unique_ids = np.zeros_like(unique_keys, dtype=np.int16)

    for index, key in enumerate(unique_keys):
        unique_ids[index] = packed_rgb_to_id.get(int(key), -1)

    return unique_ids[inverse_indices].reshape(array.shape[0], array.shape[1])


def accumulate_buffer_counts(
    id_map: np.ndarray,
    fixation_xy: np.ndarray,
    offsets: np.ndarray,
    category_order: list[str],
    id_to_category_index: dict[int, int],
) -> np.ndarray:
    """Accumulate semantic category counts within fixation-centered buffers."""
    height, width = id_map.shape
    category_counts = np.zeros(len(category_order), dtype=np.int64)

    dy_offsets = offsets[:, 0].astype(np.int32)
    dx_offsets = offsets[:, 1].astype(np.int32)

    for x, y in fixation_xy:
        if np.isnan(x) or np.isnan(y):
            continue

        center_x = int(round(float(x)))
        center_y = int(round(float(y)))

        ys = center_y + dy_offsets
        xs = center_x + dx_offsets

        valid = (xs >= 0) & (xs < width) & (ys >= 0) & (ys < height)
        xs = xs[valid]
        ys = ys[valid]

        if xs.size == 0:
            continue

        class_ids = id_map[ys, xs]
        class_ids = class_ids[class_ids >= 0]

        if class_ids.size == 0:
            continue

        unique_ids, counts = np.unique(class_ids, return_counts=True)
        for class_id, count in zip(unique_ids, counts):
            category_index = id_to_category_index.get(int(class_id))
            if category_index is not None:
                category_counts[category_index] += int(count)

    return category_counts


def main() -> None:
    print("========== Fixation-centered semantic buffer analysis ==========")
    print(f"Task            : {TASK_NAME}")
    print(f"Eye-tracking    : {ET_ROOT}")
    print(f"Semantic maps   : {SEM_ROOT}")
    print(f"Semantic labels : {SEM_ID_ROOT}")
    print(f"Output          : {OUTPUT_DIR}")
    print(f"Buffer radius   : {RADIUS} px")

    if not ET_ROOT.exists():
        raise FileNotFoundError(f"Eye-tracking directory not found: {ET_ROOT}")
    if not SEM_ID_ROOT.exists():
        raise FileNotFoundError(f"Semantic label directory not found: {SEM_ID_ROOT}")

    rgb_to_id, _, _, category_order, id_to_category_index = load_semantic_definitions(SEM_ID_ROOT)
    offsets = precompute_circular_offsets(RADIUS)

    scene_dirs = sorted([path for path in ET_ROOT.iterdir() if path.is_dir()])
    print(f"Scenes found: {len(scene_dirs)}")

    for scene_index, scene_dir in enumerate(scene_dirs, start=1):
        txt_files = sorted(scene_dir.glob("*.txt"))
        if not txt_files:
            print(f"[Warning] {scene_dir.name}: no TXT files found")
            continue

        print(f"\n[Scene {scene_index}/{len(scene_dirs)}] {scene_dir.name}")

        frame_tables = []

        for txt_file in txt_files:
            df = read_eye_tracking_file(txt_file)
            if df is None or df.empty:
                continue

            required_columns = ["Location X", "Location Y", "Event Type", "stimuli"]
            missing_columns = [col for col in required_columns if col not in df.columns]
            if missing_columns:
                print(f"[Warning] Missing columns in {txt_file.name}: {missing_columns}")
                continue

            df = df[df["Event Type"].astype(str).str.contains("Fixation", na=False)].copy()
            if df.empty:
                continue

            df["frame"] = df["stimuli"].apply(parse_frame_from_stimuli)
            df["Location X"] = pd.to_numeric(df["Location X"], errors="coerce")
            df["Location Y"] = pd.to_numeric(df["Location Y"], errors="coerce")

            df = df.dropna(subset=["frame", "Location X", "Location Y"])
            if df.empty:
                continue

            frame_tables.append(df[["frame", "Location X", "Location Y"]])

        if not frame_tables:
            print(f"[Warning] {scene_dir.name}: no valid fixation records found")
            continue

        fixation_df = pd.concat(frame_tables, ignore_index=True)
        fixation_df["frame"] = fixation_df["frame"].astype(int)

        rows = []
        for frame in sorted(fixation_df["frame"].unique()):
            semantic_png = SEM_ROOT / scene_dir.name / f"{frame}.png"
            frame_fixations = fixation_df[fixation_df["frame"] == frame]
            n_fixations = int(len(frame_fixations))

            if not semantic_png.exists():
                rows.append(
                    {
                        "scene": scene_dir.name,
                        "frame": int(frame),
                        "num_fixations": n_fixations,
                        **{category: np.nan for category in category_order},
                    }
                )
                continue

            id_map = load_semantic_id_map(semantic_png, rgb_to_id)
            fixation_xy = frame_fixations[["Location X", "Location Y"]].to_numpy(dtype=np.float32)

            category_counts = accumulate_buffer_counts(
                id_map=id_map,
                fixation_xy=fixation_xy,
                offsets=offsets,
                category_order=category_order,
                id_to_category_index=id_to_category_index,
            )

            total_count = category_counts.sum()
            if total_count == 0:
                ratios = {category: 0.0 for category in category_order}
            else:
                ratios = {
                    category_order[i]: float(category_counts[i] / total_count)
                    for i in range(len(category_order))
                }

            rows.append(
                {
                    "scene": scene_dir.name,
                    "frame": int(frame),
                    "num_fixations": n_fixations,
                    **ratios,
                }
            )

        output_df = pd.DataFrame(rows).sort_values(["frame"])
        output_csv = OUTPUT_DIR / f"{scene_dir.name}_gaze_semantic_r{RADIUS}.csv"
        output_df.to_csv(output_csv, index=False)
        print(f"[Saved] {output_csv}")


if __name__ == "__main__":
    main()