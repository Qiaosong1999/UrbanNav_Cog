# -*- coding: utf-8 -*-
"""
Compute saccade-related metrics for all navigation tasks.

Metrics
-------
- MSD_ms : Mean Saccade Duration
- MSA    : Mean Saccade Amplitude
- MSS    : Mean Saccade Speed

Input
-----
UrbanNav_Cog/preprocessed_et/<task>/saccade/
    scene-xxxx/
        1.txt
        2.txt
        ...

Each TXT file contains saccade records from multiple subjects and must
include the following columns:
- Duration
- Amplitude
- Average Speed
- stimuli
- subject_id

Outputs
-------
results/et_metrics/saccade_metrics/<task>/
    saccade_metrics_image_level.csv
    saccade_metrics_subject_image_level.csv
    saccade_metrics_subject_task_level.csv
"""

from pathlib import Path
import numpy as np
import pandas as pd


TASKS = [f"task{i}" for i in range(1, 7)]

DATA_ROOT = Path("UrbanNav_Cog") / "preprocessed_et"
RESULT_ROOT = Path("results") / "et_metrics" / "saccade_metrics"

REQUIRED_COLUMNS = ["Duration", "Amplitude", "Average Speed", "stimuli", "subject_id"]


def read_saccade_file(file_path: Path) -> pd.DataFrame | None:
    """Read a tab-delimited saccade file."""
    try:
        return pd.read_csv(file_path, sep="\t", engine="python")
    except Exception as exc:
        print(f"[Warning] Failed to read {file_path}: {exc}")
        return None


def compute_saccade_metrics(df: pd.DataFrame) -> tuple[pd.DataFrame, float, float, float] | None:
    """Clean saccade records and compute MSD_ms, MSA, and MSS."""
    data = df.copy()

    for column in ["Duration", "Amplitude", "Average Speed"]:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    data = data.dropna(subset=REQUIRED_COLUMNS)
    data = data[(data["Duration"] > 0) & (data["Average Speed"] > 0)]

    if data.empty:
        return None

    msd = float(data["Duration"].mean())
    msa = float(data["Amplitude"].mean())
    mss = float(data["Average Speed"].mean())

    return data, msd, msa, mss


def extract_frame_index(filename: str) -> int:
    """Extract numeric frame index from a TXT filename."""
    try:
        return int(Path(filename).stem)
    except Exception:
        return 10**9


def process_task(task_name: str) -> None:
    """Process saccade metrics for a single task."""
    input_dir = DATA_ROOT / task_name / "saccade"
    output_dir = RESULT_ROOT / task_name
    output_dir.mkdir(parents=True, exist_ok=True)

    image_level_csv = output_dir / "saccade_metrics_image_level.csv"
    subject_image_level_csv = output_dir / "saccade_metrics_subject_image_level.csv"
    subject_task_level_csv = output_dir / "saccade_metrics_subject_task_level.csv"

    if not input_dir.exists():
        print(f"[Warning] Input directory not found: {input_dir}")
        return

    image_level_rows = []
    subject_image_rows = []

    scene_dirs = sorted([path for path in input_dir.iterdir() if path.is_dir()])

    print("\n==================================================")
    print(f"Task   : {task_name}")
    print(f"Input  : {input_dir}")
    print(f"Output : {output_dir}")
    print(f"Scenes : {len(scene_dirs)}")

    for scene_index, scene_dir in enumerate(scene_dirs, start=1):
        txt_files = sorted(scene_dir.glob("*.txt"))

        if not txt_files:
            print(f"[Warning] {scene_dir.name}: no TXT files found")
            continue

        print(f"[Scene {scene_index}/{len(scene_dirs)}] {scene_dir.name}")

        for txt_file in txt_files:
            df = read_saccade_file(txt_file)
            if df is None or df.empty:
                continue

            missing_columns = [col for col in REQUIRED_COLUMNS if col not in df.columns]
            if missing_columns:
                print(f"[Warning] Missing columns {missing_columns} in {txt_file}")
                continue

            result = compute_saccade_metrics(df)
            if result is None:
                continue

            data, msd, msa, mss = result

            stimuli = str(data["stimuli"].iloc[0])
            n_subjects = int(data["subject_id"].nunique())

            image_level_rows.append(
                {
                    "task": task_name,
                    "scene": scene_dir.name,
                    "frame_txt": txt_file.name,
                    "stimuli": stimuli,
                    "n_subjects": n_subjects,
                    "n_saccades": int(len(data)),
                    "MSD_ms": msd,
                    "MSA": msa,
                    "MSS": mss,
                }
            )

            for subject_id, group in data.groupby("subject_id"):
                if group.empty:
                    continue

                try:
                    msd_subject = float(group["Duration"].mean())
                    msa_subject = float(group["Amplitude"].mean())
                    mss_subject = float(group["Average Speed"].mean())
                except Exception:
                    continue

                subject_image_rows.append(
                    {
                        "task": task_name,
                        "scene": scene_dir.name,
                        "frame_txt": txt_file.name,
                        "stimuli": stimuli,
                        "subject_id": str(subject_id),
                        "n_saccades": int(len(group)),
                        "MSD_ms": msd_subject,
                        "MSA": msa_subject,
                        "MSS": mss_subject,
                    }
                )

    df_image = pd.DataFrame(image_level_rows)
    df_subject_image = pd.DataFrame(subject_image_rows)

    if not df_image.empty:
        df_image["frame_index"] = df_image["frame_txt"].apply(extract_frame_index)
        df_image = df_image.sort_values(["scene", "frame_index"]).drop(columns=["frame_index"])
    df_image.to_csv(image_level_csv, index=False)

    if not df_subject_image.empty:
        df_subject_image["frame_index"] = df_subject_image["frame_txt"].apply(extract_frame_index)
        df_subject_image = df_subject_image.sort_values(
            ["subject_id", "scene", "frame_index"]
        ).drop(columns=["frame_index"])
    df_subject_image.to_csv(subject_image_level_csv, index=False)

    if not df_subject_image.empty:
        df_subject_task = (
            df_subject_image
            .groupby(["task", "subject_id"], as_index=False)[["MSD_ms", "MSA", "MSS"]]
            .mean()
        )
        df_subject_task.to_csv(subject_task_level_csv, index=False)
        print(f"[Saved] {subject_task_level_csv}")
    else:
        print("[Warning] Subject-task table was skipped because no valid subject-level records were found.")

    print(f"[Saved] {image_level_csv}")
    print(f"[Saved] {subject_image_level_csv}")


def main() -> None:
    print("========== Saccade metric extraction started ==========")
    for task_name in TASKS:
        process_task(task_name)
    print("\nAll tasks have been processed.")


if __name__ == "__main__":
    main()