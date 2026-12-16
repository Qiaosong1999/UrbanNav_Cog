# -*- coding: utf-8 -*-
"""Batch generate combined saccade overlay heatmaps for configured tasks (Task 1 by default)."""

from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import re

# ============================================================
# 1. Paths and configuration
# ============================================================
PROJECT_ROOT = Path(__file__).resolve().parents[3]
INPUT_ROOT = PROJECT_ROOT / "UrbanNav_Cog" / "preprocessed_et"
OUTPUT_ROOT = PROJECT_ROOT / "figure" / "et_validation" / "metrics_extraction" / "saccade_heatmaps"
STIMULI_ROOT = PROJECT_ROOT / "UrbanNav_Cog" / "stimuli"
TASK_LIST = [f"task{i}" for i in range(1, 2)]

INPUT_DIRS = {task: INPUT_ROOT / task / "saccade" for task in TASK_LIST}
OUTPUT_DIRS = {task: OUTPUT_ROOT / task for task in TASK_LIST}
STATS_ROOT = PROJECT_ROOT / "data" / "et_validation" / "metrics_extraction" / "saccade_heatmaps"
OUT_STATS_CSV = {task: STATS_ROOT / task / f"{task}_saccade_overlay_stats.csv" for task in TASK_LIST}

IMG_ROOTS = {
    "task1": STIMULI_ROOT / "stimuli",
    "task2": STIMULI_ROOT / "stimuli",
    "task3": STIMULI_ROOT / "stimuli",
    "task4": STIMULI_ROOT / "stimuli",
    "task5": STIMULI_ROOT / "landmark",
    "task6": STIMULI_ROOT / "stimuli",
}

# ============================================================
# 2. Column configuration
# ============================================================
START_X_COL = "Saccade Start Position X [px]"
START_Y_COL = "Saccade Start Position Y [px]"
END_X_COL = "Saccade End Position X [px]"
END_Y_COL = "Saccade End Position Y [px]"
DURATION_COL = "Duration"
AMPLITUDE_COL = "Saccade Amplitude [°]"
VELOCITY_COL = "Saccade Velocity Average [°/s]"
PARTICIPANT_COL = "Participant"
SUBJECT_COL = "subject_id"
STIMULI_COL = "stimuli"

COORD_COLS = [START_X_COL, START_Y_COL, END_X_COL, END_Y_COL]
REQ_COLS = [*COORD_COLS, PARTICIPANT_COL, STIMULI_COL]
OPT_COLS = [DURATION_COL, AMPLITUDE_COL, VELOCITY_COL]
STATS_COLS = ["scene", "frame_txt", STIMULI_COL, "W", "H", "n_subjects", "n_saccades", "comb_mean", "comb_max", "out_file"]

# ============================================================
# 3. Heatmap configuration
# ============================================================
IMAGE_WIDTH = 1600
IMAGE_HEIGHT = 900
SIGMA = 20
LINE_THICKNESS = 5

POINT_WEIGHT_MODE = "uniform"
PATH_WEIGHT_MODE = "amplitude"
POINT_RATIO = 0.5
PATH_RATIO = 0.5

OVERLAY_ALPHA_IMG = 0.65
OVERLAY_ALPHA_HEAT = 0.35
COLORMAP = cv2.COLORMAP_JET

FILTER_MIN_DURATION_MS = 1.0
FILTER_MIN_DISPLACEMENT = 0.0
SAVE_STATS_CSV = False

WEIGHT_COLS = {
    "duration": DURATION_COL,
    "amplitude": AMPLITUDE_COL,
    "avg_speed": VELOCITY_COL,
}

# ============================================================
# 4. Read and clean saccade data
# ============================================================
def read_saccade_data(txt_path):
    df = pd.read_csv(txt_path, sep="\t", dtype={PARTICIPANT_COL: str, STIMULI_COL: str})
    missing = [col for col in REQ_COLS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing columns {missing}: {txt_path}")
    return df.rename(columns={PARTICIPANT_COL: SUBJECT_COL})

def clean_saccade_data(df):
    df = df.copy()
    for col in COORD_COLS + [c for c in OPT_COLS if c in df.columns]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=[*COORD_COLS, STIMULI_COL, SUBJECT_COL])
    df = df[np.isfinite(df[COORD_COLS]).all(axis=1)]

    if DURATION_COL in df.columns and FILTER_MIN_DURATION_MS is not None:
        df = df[df[DURATION_COL].isna() | (df[DURATION_COL] >= FILTER_MIN_DURATION_MS)]

    if FILTER_MIN_DISPLACEMENT > 0:
        dx = df[END_X_COL] - df[START_X_COL]
        dy = df[END_Y_COL] - df[START_Y_COL]
        displacement = np.sqrt(dx ** 2 + dy ** 2)
        df = df[displacement >= FILTER_MIN_DISPLACEMENT]

    return df

# ============================================================
# 5. Heatmap utility functions
# ============================================================
def normalize01(x, eps=1e-6):
    x = x.astype(np.float32)
    mn, mx = float(np.min(x)), float(np.max(x))
    return (x - mn) / (mx - mn + eps)

def get_weight(row, mode):
    if mode == "uniform":
        return 1.0
    if mode not in WEIGHT_COLS:
        raise ValueError(f"Unsupported weight mode: {mode}")
    value = row.get(WEIGHT_COLS[mode], np.nan)
    return float(value) if pd.notna(value) and np.isfinite(value) else 1.0

def load_image(img_root, stimuli):
    stimuli_rel = Path(str(stimuli).replace("\\", "/"))
    img_path = img_root / stimuli_rel
    if not img_path.is_file():
        return None

    img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    if img is None:
        return None

    # Match the coordinate system of the processed saccade data.
    if img.shape[:2] != (IMAGE_HEIGHT, IMAGE_WIDTH):
        img = cv2.resize(img, (IMAGE_WIDTH, IMAGE_HEIGHT), interpolation=cv2.INTER_LINEAR)
    return img

def safe_name_from_stimuli(stimuli):
    s = str(stimuli).replace("\\", "/")
    parts = s.split("/")
    if len(parts) >= 3:
        scene, camera, filename = parts[-3], parts[-2], parts[-1]
        return f"{scene}__{camera}__{Path(filename).stem}"
    return re.sub(r"[^0-9a-zA-Z_\-]+", "_", Path(s).stem)

# ============================================================
# 6. Generate point and path heatmaps
# ============================================================
def build_point_heatmap(df, width, height, sigma, weight_mode):
    canvas = np.zeros((height, width), dtype=np.float32)
    for _, row in df.iterrows():
        weight = get_weight(row, weight_mode)
        points = [
            (row[START_X_COL], row[START_Y_COL]),
            (row[END_X_COL], row[END_Y_COL]),
        ]
        for x, y in points:
            xi, yi = int(round(x)), int(round(y))
            if 0 <= xi < width and 0 <= yi < height:
                canvas[yi, xi] += weight

    canvas = cv2.GaussianBlur(canvas, (0, 0), sigmaX=sigma, sigmaY=sigma)
    return normalize01(canvas)

def build_path_heatmap(df, width, height, sigma, thickness, weight_mode):
    canvas = np.zeros((height, width), dtype=np.float32)
    for _, row in df.iterrows():
        weight = get_weight(row, weight_mode)
        x1, y1 = int(round(row[START_X_COL])), int(round(row[START_Y_COL]))
        x2, y2 = int(round(row[END_X_COL])), int(round(row[END_Y_COL]))

        if not (0 <= x1 < width and 0 <= y1 < height and 0 <= x2 < width and 0 <= y2 < height):
            continue

        tmp = np.zeros((height, width), dtype=np.float32)
        cv2.line(tmp, (x1, y1), (x2, y2), color=float(weight), thickness=thickness, lineType=cv2.LINE_AA)
        canvas += tmp

    canvas = cv2.GaussianBlur(canvas, (0, 0), sigmaX=sigma, sigmaY=sigma)
    return normalize01(canvas)

def build_combined_heatmap(df, width, height):
    point = build_point_heatmap(df, width, height, SIGMA, POINT_WEIGHT_MODE)
    path = build_path_heatmap(df, width, height, SIGMA, LINE_THICKNESS, PATH_WEIGHT_MODE)
    return normalize01(POINT_RATIO * point + PATH_RATIO * path)

def overlay_on_image(img, heatmap):
    heat_u8 = (np.clip(heatmap, 0, 1) * 255.0).astype(np.uint8)
    heat_color = cv2.applyColorMap(heat_u8, COLORMAP)
    return cv2.addWeighted(img, OVERLAY_ALPHA_IMG, heat_color, OVERLAY_ALPHA_HEAT, 0)

# ============================================================
# 7. Process one task
# ============================================================
def process_task(task_name, input_dir, img_root, output_dir, out_stats_csv):
    stats_rows = []
    saved_count = 0
    skipped_count = 0
    output_names = set()
    scenes = sorted(p for p in input_dir.iterdir() if p.is_dir())

    print("\n" + "=" * 60)
    print(f"[TASK] {task_name}")
    print(f"[INPUT] {input_dir}")
    print(f"[IMAGE] {img_root}")
    print(f"[OUTPUT] {output_dir}")
    print(f"[SCENES] {len(scenes)}")

    for s_idx, scene_dir in enumerate(scenes, 1):
        scene = scene_dir.name
        txt_files = sorted(p for p in scene_dir.iterdir() if p.is_file() and p.suffix.lower() == ".txt")

        if not txt_files:
            print(f"[WARN] {scene}: no txt files")
            continue

        print(f"[SCENE {s_idx}/{len(scenes)}] {scene} | {len(txt_files)} files")

        for i, txt_path in enumerate(txt_files, 1):
            if i == 1 or i % 20 == 0:
                print(f"  -> Reading {i}/{len(txt_files)}: {txt_path.name}")

            df = read_saccade_data(txt_path)
            df = clean_saccade_data(df)
            if df.empty:
                skipped_count += 1
                continue

            if df[STIMULI_COL].nunique() != 1:
                raise ValueError(f"Multiple stimuli in one file: {txt_path}")

            stimuli = str(df[STIMULI_COL].iloc[0])
            img = load_image(img_root, stimuli)
            if img is None:
                print(f"[SKIP] Image not found: {stimuli}")
                skipped_count += 1
                continue

            height, width = img.shape[:2]

            # Generate the combined overlay without saving intermediate maps.
            combined = build_combined_heatmap(df, width, height)
            overlay = overlay_on_image(img, combined)

            # Save the final overlay.
            out_path = output_dir / f"{scene}_{txt_path.stem}.jpg"

            if out_path.name.lower() in output_names:
                raise ValueError(f"Duplicate output filename: {out_path}")
            output_names.add(out_path.name.lower())

            if not cv2.imwrite(str(out_path), overlay):
                raise IOError(f"Failed to save image: {out_path}")

            saved_count += 1

            if SAVE_STATS_CSV:
                stats_rows.append({
                    "scene": scene,
                    "frame_txt": txt_path.name,
                    STIMULI_COL: stimuli,
                    "W": int(width),
                    "H": int(height),
                    "n_subjects": int(df[SUBJECT_COL].nunique()),
                    "n_saccades": int(len(df)),
                    "comb_mean": float(np.mean(combined)),
                    "comb_max": float(np.max(combined)),
                    "out_file": str(out_path.relative_to(PROJECT_ROOT)),
                })

    if SAVE_STATS_CSV:
        out_stats_csv.parent.mkdir(parents=True, exist_ok=True)
        stats_df = pd.DataFrame(stats_rows, columns=STATS_COLS)
        stats_df.to_csv(out_stats_csv, index=False, encoding="utf-8-sig")
        print(f"[OK] Statistics: {out_stats_csv}")

    print(f"[OK] Saved overlays: {saved_count}")
    print(f"[INFO] Skipped files: {skipped_count}")
    print(f"[DONE] {task_name}")

# ============================================================
# 8. Main
# ============================================================
def main():
    for task in TASK_LIST:
        if not INPUT_DIRS[task].is_dir():
            raise FileNotFoundError(f"Input directory not found: {INPUT_DIRS[task]}")
        if IMG_ROOTS[task] is None:
            raise ValueError(f"Image root is not configured: {task}")
        if not IMG_ROOTS[task].is_dir():
            raise FileNotFoundError(f"Image directory not found: {IMG_ROOTS[task]}")

    for task in TASK_LIST:
        OUTPUT_DIRS[task].mkdir(parents=True, exist_ok=True)
        process_task(
            task_name=task,
            input_dir=INPUT_DIRS[task],
            img_root=IMG_ROOTS[task],
            output_dir=OUTPUT_DIRS[task],
            out_stats_csv=OUT_STATS_CSV[task],
        )

    print("\n" + "=" * 60)
    print("[ALL FINISHED] Saccade heatmaps for configured tasks")
    print("=" * 60)

if __name__ == "__main__":
    main()