# -*- coding: utf-8 -*-
"""Batch compute fixation metrics for Task 1–6."""

from pathlib import Path
import pandas as pd
import numpy as np

# ============================================================
# 1. Paths and configuration
# ============================================================
PROJECT_ROOT = Path(__file__).resolve().parents[3]
INPUT_ROOT = PROJECT_ROOT / "UrbanNav_Cog" / "preprocessed_et"
OUTPUT_ROOT = PROJECT_ROOT / "data" / "et_validation" / "metrics_extraction" / "fixation_metrics"
TASK_LIST = [f"task{i}" for i in range(1, 7)]

INPUT_DIRS = {task: INPUT_ROOT / task / "fixation" for task in TASK_LIST}
OUTPUT_DIRS = {task: OUTPUT_ROOT / task for task in TASK_LIST}

OUT_IMG_CSV = {task: OUTPUT_DIRS[task] / "fixation_metrics_image_level.csv" for task in TASK_LIST}
OUT_SUBIMG_CSV = {task: OUTPUT_DIRS[task] / "fixation_metrics_subject_image_level.csv" for task in TASK_LIST}
OUT_SUBTASK_CSV = {task: OUTPUT_DIRS[task] / "fixation_metrics_subject_task_level.csv" for task in TASK_LIST}

# ============================================================
# 2. Column configuration
# ============================================================
DURATION_COL = "Duration"
X_COL = "Fixation Position X [px]"
Y_COL = "Fixation Position Y [px]"
PUPIL_COL = "Fixation Average Pupil Diameter [mm]"
PARTICIPANT_COL = "Participant"
SUBJECT_COL = "subject_id"
STIMULI_COL = "stimuli"

REQ_COLS = [DURATION_COL, X_COL, Y_COL, PUPIL_COL, PARTICIPANT_COL, STIMULI_COL]
METRIC_COLS = ["MFD_ms", "FSD", "MPS"]
IMAGE_LEVEL_COLS = ["task", "scene", "image", "txt_file", "n_subjects", "n_fixations", *METRIC_COLS]
SUBJECT_IMAGE_LEVEL_COLS = ["task", "scene", "image", SUBJECT_COL, "n_fixations", *METRIC_COLS]
SUBJECT_TASK_LEVEL_COLS = ["task", SUBJECT_COL, *METRIC_COLS]

# ============================================================
# 3. Compute fixation metrics
# ============================================================
def compute_metrics(df):
    # Mean Fixation Duration (ms)
    duration = pd.to_numeric(df[DURATION_COL], errors="coerce")
    mfd = duration.mean()

    # Fixation Spatial Dispersion (px)
    x = pd.to_numeric(df[X_COL], errors="coerce").to_numpy()
    y = pd.to_numeric(df[Y_COL], errors="coerce").to_numpy()
    valid = np.isfinite(x) & np.isfinite(y)
    x, y = x[valid], y[valid]

    if len(x) <= 1:
        fsd = 0.0
    else:
        std_x = np.std(x, ddof=0)
        std_y = np.std(y, ddof=0)
        fsd = np.sqrt(std_x ** 2 + std_y ** 2)

    # Mean Pupil Size (mm)
    pupil = pd.to_numeric(df[PUPIL_COL], errors="coerce")
    mps = pupil.mean()

    return float(mfd), float(fsd), float(mps)

# ============================================================
# 4. Read fixation data
# ============================================================
def read_fixation_data(txt_path):
    df = pd.read_csv(txt_path, sep="\t", dtype={PARTICIPANT_COL: str, STIMULI_COL: str})
    missing = [col for col in REQ_COLS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing columns {missing}: {txt_path}")
    return df.rename(columns={PARTICIPANT_COL: SUBJECT_COL})

# ============================================================
# 5. Process one task
# ============================================================
def process_task(task_name, input_dir, out_img_csv, out_subimg_csv, out_subtask_csv):
    rows_image = []
    rows_subimg = []
    scenes = sorted(p for p in input_dir.iterdir() if p.is_dir())

    print("\n" + "=" * 60)
    print(f"[TASK] {task_name}")
    print(f"[INPUT] {input_dir}")
    print(f"[OUTPUT] {out_img_csv.parent}")
    print(f"[SCENES] {len(scenes)}")

    for s_idx, scene_dir in enumerate(scenes, 1):
        scene = scene_dir.name
        txt_files = sorted(scene_dir.glob("*.txt"))

        if not txt_files:
            print(f"[WARN] {scene}: no txt files")
            continue

        print(f"[SCENE {s_idx}/{len(scenes)}] {scene} | {len(txt_files)} files")

        for i, txt_path in enumerate(txt_files, 1):
            if i == 1 or i % 20 == 0:
                print(f"  -> Reading {i}/{len(txt_files)}: {txt_path.name}")

            df = read_fixation_data(txt_path)
            if df.empty:
                continue

            image_name = df[STIMULI_COL].iloc[0]

            # Image-level metrics
            mfd, fsd, mps = compute_metrics(df)
            rows_image.append({
                "task": task_name,
                "scene": scene,
                "image": image_name,
                "txt_file": txt_path.name,
                "n_subjects": int(df[SUBJECT_COL].nunique()),
                "n_fixations": int(len(df)),
                "MFD_ms": mfd,
                "FSD": fsd,
                "MPS": mps,
            })

            # Subject-image-level metrics
            for sid, g in df.groupby(SUBJECT_COL):
                g = g.dropna(subset=[DURATION_COL])
                if g.empty:
                    continue

                mfd_s, fsd_s, mps_s = compute_metrics(g)
                rows_subimg.append({
                    "task": task_name,
                    "scene": scene,
                    "image": image_name,
                    SUBJECT_COL: str(sid),
                    "n_fixations": int(len(g)),
                    "MFD_ms": mfd_s,
                    "FSD": fsd_s,
                    "MPS": mps_s,
                })

    # Save image-level metrics
    df_img = pd.DataFrame(rows_image, columns=IMAGE_LEVEL_COLS)
    df_img = df_img.sort_values(["scene", "image"])
    df_img.to_csv(out_img_csv, index=False, encoding="utf-8-sig")
    print(f"[OK] Image-level: {len(df_img)} rows")
    print(f"     {out_img_csv}")

    # Save subject-image-level metrics
    df_subimg = pd.DataFrame(rows_subimg, columns=SUBJECT_IMAGE_LEVEL_COLS)
    df_subimg = df_subimg.sort_values([SUBJECT_COL, "scene", "image"])
    df_subimg.to_csv(out_subimg_csv, index=False, encoding="utf-8-sig")
    print(f"[OK] Subject-image-level: {len(df_subimg)} rows")
    print(f"     {out_subimg_csv}")

    # Compute and save subject-task-level metrics
    if not df_subimg.empty:
        df_subtask = df_subimg.groupby(["task", SUBJECT_COL], as_index=False)[METRIC_COLS].mean()
    else:
        df_subtask = pd.DataFrame(columns=SUBJECT_TASK_LEVEL_COLS)

    df_subtask.to_csv(out_subtask_csv, index=False, encoding="utf-8-sig")
    print(f"[OK] Subject-task-level: {len(df_subtask)} rows")
    print(f"     {out_subtask_csv}")
    print(f"[DONE] {task_name}")

# ============================================================
# 6. Main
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
            out_img_csv=OUT_IMG_CSV[task],
            out_subimg_csv=OUT_SUBIMG_CSV[task],
            out_subtask_csv=OUT_SUBTASK_CSV[task],
        )

    print("\n" + "=" * 60)
    print("[ALL FINISHED] Task 1–6 fixation metrics")
    print("=" * 60)

if __name__ == "__main__":
    main()