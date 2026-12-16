# -*- coding: utf-8 -*-
"""Batch compute saccade metrics for Task 1–6."""

from pathlib import Path
import pandas as pd

# ============================================================
# 1. Paths and configuration
# ============================================================
PROJECT_ROOT = Path(__file__).resolve().parents[3]
INPUT_ROOT = PROJECT_ROOT / "UrbanNav_Cog" / "preprocessed_et"
OUTPUT_ROOT = PROJECT_ROOT / "data" / "et_validation" / "metrics_extraction" / "saccade_metrics"
TASK_LIST = [f"task{i}" for i in range(1, 7)]

INPUT_DIRS = {task: INPUT_ROOT / task / "saccade" for task in TASK_LIST}
OUTPUT_DIRS = {task: OUTPUT_ROOT / task for task in TASK_LIST}

OUT_IMG_CSV = {task: OUTPUT_DIRS[task] / "saccade_metrics_image_level.csv" for task in TASK_LIST}
OUT_SUBIMG_CSV = {task: OUTPUT_DIRS[task] / "saccade_metrics_subject_image_level.csv" for task in TASK_LIST}
OUT_SUBTASK_CSV = {task: OUTPUT_DIRS[task] / "saccade_metrics_subject_task_level.csv" for task in TASK_LIST}

# ============================================================
# 2. Column configuration
# ============================================================
DURATION_COL = "Duration"
AMPLITUDE_COL = "Saccade Amplitude [°]"
VELOCITY_COL = "Saccade Velocity Average [°/s]"
PARTICIPANT_COL = "Participant"
SUBJECT_COL = "subject_id"
STIMULI_COL = "stimuli"

NUM_COLS = [DURATION_COL, AMPLITUDE_COL, VELOCITY_COL]
REQ_COLS = [*NUM_COLS, PARTICIPANT_COL, STIMULI_COL]
METRIC_COLS = ["MSD_ms", "MSA", "MSS"]
IMAGE_LEVEL_COLS = ["task", "scene", "frame_txt", STIMULI_COL, "n_subjects", "n_saccades", *METRIC_COLS]
SUBJECT_IMAGE_LEVEL_COLS = ["task", "scene", "frame_txt", STIMULI_COL, SUBJECT_COL, "n_saccades", *METRIC_COLS]
SUBJECT_TASK_LEVEL_COLS = ["task", SUBJECT_COL, *METRIC_COLS]

# ============================================================
# 3. Clean data and compute saccade metrics
# ============================================================
def clean_saccade_data(df):
    df = df.copy()
    for col in NUM_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Remove missing values
    df = df.dropna(subset=[*NUM_COLS, STIMULI_COL, SUBJECT_COL])

    # Retain positive duration and average velocity
    df = df[(df[DURATION_COL] > 0) & (df[VELOCITY_COL] > 0)]
    return df

def compute_metrics(df):
    # Mean Saccade Duration (ms)
    msd = df[DURATION_COL].mean()

    # Mean Saccade Amplitude (deg)
    msa = df[AMPLITUDE_COL].mean()

    # Mean Saccade Speed (deg/s)
    mss = df[VELOCITY_COL].mean()

    return float(msd), float(msa), float(mss)

# ============================================================
# 4. Read saccade data
# ============================================================
def read_saccade_data(txt_path):
    df = pd.read_csv(txt_path, sep="\t", dtype={PARTICIPANT_COL: str, STIMULI_COL: str})
    missing = [col for col in REQ_COLS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing columns {missing}: {txt_path}")
    return df.rename(columns={PARTICIPANT_COL: SUBJECT_COL})

def frame_num(filename):
    try:
        return int(Path(str(filename)).stem)
    except ValueError:
        return 10**9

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
                continue

            stimuli = df[STIMULI_COL].iloc[0]

            # Image-level metrics
            msd, msa, mss = compute_metrics(df)
            rows_image.append({
                "task": task_name,
                "scene": scene,
                "frame_txt": txt_path.name,
                STIMULI_COL: stimuli,
                "n_subjects": int(df[SUBJECT_COL].nunique()),
                "n_saccades": int(len(df)),
                "MSD_ms": msd,
                "MSA": msa,
                "MSS": mss,
            })

            # Subject-image-level metrics
            for sid, g in df.groupby(SUBJECT_COL):
                msd_s, msa_s, mss_s = compute_metrics(g)
                rows_subimg.append({
                    "task": task_name,
                    "scene": scene,
                    "frame_txt": txt_path.name,
                    STIMULI_COL: stimuli,
                    SUBJECT_COL: str(sid),
                    "n_saccades": int(len(g)),
                    "MSD_ms": msd_s,
                    "MSA": msa_s,
                    "MSS": mss_s,
                })

    # Save image-level metrics
    df_img = pd.DataFrame(rows_image, columns=IMAGE_LEVEL_COLS)
    if not df_img.empty:
        df_img["frame_index"] = df_img["frame_txt"].apply(frame_num)
        df_img = df_img.sort_values(["scene", "frame_index"]).drop(columns=["frame_index"])
    df_img.to_csv(out_img_csv, index=False, encoding="utf-8-sig")
    print(f"[OK] Image-level: {len(df_img)} rows")
    print(f"     {out_img_csv}")

    # Save subject-image-level metrics
    df_subimg = pd.DataFrame(rows_subimg, columns=SUBJECT_IMAGE_LEVEL_COLS)
    if not df_subimg.empty:
        df_subimg["frame_index"] = df_subimg["frame_txt"].apply(frame_num)
        df_subimg = df_subimg.sort_values([SUBJECT_COL, "scene", "frame_index"]).drop(columns=["frame_index"])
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
    print("[ALL FINISHED] Task 1–6 saccade metrics")
    print("=" * 60)

if __name__ == "__main__":
    main()