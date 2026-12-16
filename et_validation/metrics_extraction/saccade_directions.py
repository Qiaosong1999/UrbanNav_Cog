# -*- coding: utf-8 -*-
"""Batch compute saccade direction distributions for Task 1–6."""

from pathlib import Path
import numpy as np
import pandas as pd

# ============================================================
# 1. Paths and configuration
# ============================================================
PROJECT_ROOT = Path(__file__).resolve().parents[3]
INPUT_ROOT = PROJECT_ROOT / "UrbanNav_Cog" / "preprocessed_et"
OUTPUT_ROOT = PROJECT_ROOT / "data" / "et_validation" / "metrics_extraction" / "saccade_directions"
TASK_LIST = [f"task{i}" for i in range(1, 7)]

INPUT_DIRS = {task: INPUT_ROOT / task / "saccade" for task in TASK_LIST}
OUTPUT_DIRS = {task: OUTPUT_ROOT / task for task in TASK_LIST}
OUT_CSV = {task: OUTPUT_DIRS[task] / "saccade_direction.csv" for task in TASK_LIST}

# ============================================================
# 2. Column configuration
# ============================================================
START_X_COL = "Saccade Start Position X [px]"
START_Y_COL = "Saccade Start Position Y [px]"
END_X_COL = "Saccade End Position X [px]"
END_Y_COL = "Saccade End Position Y [px]"
PARTICIPANT_COL = "Participant"
SUBJECT_COL = "subject_id"
STIMULI_COL = "stimuli"

COORD_COLS = [START_X_COL, START_Y_COL, END_X_COL, END_Y_COL]
REQ_COLS = [*COORD_COLS, PARTICIPANT_COL, STIMULI_COL]

# ============================================================
# 3. Direction configuration
# ============================================================
BIN_WIDTH = 15
BINS = [(a, a + BIN_WIDTH) for a in range(0, 360, BIN_WIDTH)]
BIN_NAMES = [f"dir_{a}_{b}" for a, b in BINS]
OUTPUT_COLS = ["scene", "frame_txt", STIMULI_COL, "n_saccades", *BIN_NAMES]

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
    for col in COORD_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=[*COORD_COLS, STIMULI_COL, SUBJECT_COL])
    return df

# ============================================================
# 5. Compute saccade direction
# ============================================================
def compute_direction_angles(df):
    dx = df[END_X_COL] - df[START_X_COL]
    dy = df[END_Y_COL] - df[START_Y_COL]
    angles = np.degrees(np.arctan2(dy, dx))
    return (angles + 360) % 360

def compute_direction_ratios(angles):
    n = len(angles)
    ratios = {}
    for (a, b), name in zip(BINS, BIN_NAMES):
        ratios[name] = float(((angles >= a) & (angles < b)).sum()) / n
    return ratios

# ============================================================
# 6. Process one task
# ============================================================
def process_task(task_name, input_dir, out_csv):
    rows = []
    scenes = sorted(p for p in input_dir.iterdir() if p.is_dir())

    print("\n" + "=" * 60)
    print(f"[TASK] {task_name}")
    print(f"[INPUT] {input_dir}")
    print(f"[OUTPUT] {out_csv.parent}")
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
                print(f"     [SKIP] No valid saccades: {txt_path.name}")
                continue

            # Compute direction angles and proportions
            angles = compute_direction_angles(df)
            ratios = compute_direction_ratios(angles)

            # Image-level direction distribution
            row = {
                "scene": scene,
                "frame_txt": txt_path.name,
                STIMULI_COL: df[STIMULI_COL].iloc[0],
                "n_saccades": int(len(angles)),
            }
            row.update(ratios)
            rows.append(row)

    # Save direction distributions
    out_df = pd.DataFrame(rows, columns=OUTPUT_COLS)
    out_df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(f"[OK] Saccade direction: {len(out_df)} rows")
    print(f"     {out_csv}")
    print(f"[DONE] {task_name}")

# ============================================================
# 7. Main
# ============================================================
def main():
    for task in TASK_LIST:
        if not INPUT_DIRS[task].is_dir():
            raise FileNotFoundError(f"Input directory not found: {INPUT_DIRS[task]}")

    for task in TASK_LIST:
        OUTPUT_DIRS[task].mkdir(parents=True, exist_ok=True)
        process_task(
            task_name=task,
            input_dir=INPUT_DIRS[task],
            out_csv=OUT_CSV[task],
        )

    print("\n" + "=" * 60)
    print("[ALL FINISHED] Task 1–6 saccade direction")
    print("=" * 60)

if __name__ == "__main__":
    main()