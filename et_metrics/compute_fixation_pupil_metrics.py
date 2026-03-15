# -*- coding: utf-8 -*-
"""
Compute fixation- and pupil-related metrics for all navigation tasks.

Metrics
-------
- MFD_ms : Mean Fixation Duration
- FSD    : Fixation Spatial Dispersion
- MPS    : Mean Pupil Size

Input
-----
UrbanNav_Cog/preprocessed_et/<task>/fixation/
    scene-xxxx/
        1.txt
        2.txt
        ...

Each TXT file contains fixation records from multiple subjects and must
include a 'subject_id' column.

Outputs
-------
results/et_metrics/fixation_pupil_metrics/<task>/
    fixation_pupil_metrics_image_level.csv
    fixation_pupil_metrics_subject_image_level.csv
    fixation_pupil_metrics_subject_task_level.csv
"""

from pathlib import Path
import numpy as np
import pandas as pd


TASKS = [f"task{i}" for i in range(1, 7)]

DATA_ROOT = Path("UrbanNav_Cog") / "preprocessed_et"
RESULT_ROOT = Path("results") / "et_metrics" / "fixation_pupil_metrics"


def find_column(df: pd.DataFrame, candidates: list[str]) -> str | None:
    """Return the first matching column using exact or partial matching."""
    column_map = {col.lower(): col for col in df.columns}

    for candidate in candidates:
        matched = column_map.get(candidate.lower())
        if matched is not None:
            return matched

    for col in df.columns:
        col_lower = col.lower()
        for candidate in candidates:
            if candidate.lower() in col_lower:
                return col

    return None


def compute_fixation_pupil_metrics(df: pd.DataFrame) -> tuple[float, float, float]:
    """Compute fixation duration, spatial dispersion, and mean pupil size."""
    required_columns = ["Duration", "Avg. Pupil Size X", "Avg. Pupil Size Y"]
    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    mfd = pd.to_numeric(df["Duration"], errors="coerce").mean()

    x_col = find_column(
        df,
        ["Location X", "Loc.X", "Fixation X", "X", "x", "GazeX", "Start Loc.X", "Start X"],
    )
    y_col = find_column(
        df,
        ["Location Y", "Loc.Y", "Fixation Y", "Y", "y", "GazeY", "Start Loc.Y", "Start Y"],
    )

    if x_col is None or y_col is None:
        raise ValueError("Fixation coordinate columns were not found.")

    x = pd.to_numeric(df[x_col], errors="coerce").to_numpy()
    y = pd.to_numeric(df[y_col], errors="coerce").to_numpy()

    valid = np.isfinite(x) & np.isfinite(y)
    x = x[valid]
    y = y[valid]

    if len(x) <= 1:
        fsd = 0.0
    else:
        fsd = float(np.sqrt(np.std(x, ddof=0) ** 2 + np.std(y, ddof=0) ** 2))

    pupil = (
        df[["Avg. Pupil Size X", "Avg. Pupil Size Y"]]
        .apply(pd.to_numeric, errors="coerce")
        .mean(axis=1)
    )
    mps = pupil.mean()

    return float(mfd), float(fsd), float(mps)


def read_fixation_file(file_path: Path) -> pd.DataFrame | None:
    """Read a tab-delimited fixation file."""
    try:
        return pd.read_csv(file_path, sep="\t")
    except Exception as exc:
        print(f"[Warning] Failed to read {file_path}: {exc}")
        return None


def process_task(task_name: str) -> None:
    """Process fixation and pupil metrics for a single task."""
    input_dir = DATA_ROOT / task_name / "fixation"
    output_dir = RESULT_ROOT / task_name
    output_dir.mkdir(parents=True, exist_ok=True)

    image_level_csv = output_dir / "fixation_pupil_metrics_image_level.csv"
    subject_image_level_csv = output_dir / "fixation_pupil_metrics_subject_image_level.csv"
    subject_task_level_csv = output_dir / "fixation_pupil_metrics_subject_task_level.csv"

    if not input_dir.exists():
        print(f"[Warning] Input directory not found: {input_dir}")
        return

    image_level_rows = []
    subject_image_rows = []

    scene_dirs = sorted([p for p in input_dir.iterdir() if p.is_dir()])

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
            df = read_fixation_file(txt_file)
            if df is None or df.empty:
                continue

            image_name = df["stimuli"].iloc[0] if "stimuli" in df.columns else txt_file.stem

            if "subject_id" not in df.columns:
                raise ValueError(f"Missing 'subject_id' column in {txt_file}")

            try:
                mfd, fsd, mps = compute_fixation_pupil_metrics(df)
            except Exception as exc:
                print(f"[Warning] Metric computation failed for {txt_file}: {exc}")
                continue

            image_level_rows.append(
                {
                    "task": task_name,
                    "scene": scene_dir.name,
                    "image": image_name,
                    "n_subjects": int(df["subject_id"].nunique()),
                    "n_fixations": int(len(df)),
                    "MFD_ms": mfd,
                    "FSD": fsd,
                    "MPS": mps,
                }
            )

            for subject_id, group in df.groupby("subject_id"):
                group = group.dropna(subset=["Duration"])
                if group.empty:
                    continue

                try:
                    mfd_s, fsd_s, mps_s = compute_fixation_pupil_metrics(group)
                except Exception:
                    continue

                subject_image_rows.append(
                    {
                        "task": task_name,
                        "scene": scene_dir.name,
                        "image": image_name,
                        "subject_id": str(subject_id),
                        "n_fixations": int(len(group)),
                        "MFD_ms": mfd_s,
                        "FSD": fsd_s,
                        "MPS": mps_s,
                    }
                )

    df_image = pd.DataFrame(image_level_rows)
    df_subject_image = pd.DataFrame(subject_image_rows)

    if not df_image.empty:
        df_image = df_image.sort_values(["scene", "image"])
    df_image.to_csv(image_level_csv, index=False)

    if not df_subject_image.empty:
        df_subject_image = df_subject_image.sort_values(["subject_id", "scene", "image"])
    df_subject_image.to_csv(subject_image_level_csv, index=False)

    if not df_subject_image.empty:
        df_subject_task = (
            df_subject_image
            .groupby(["task", "subject_id"], as_index=False)[["MFD_ms", "FSD", "MPS"]]
            .mean()
        )
        df_subject_task.to_csv(subject_task_level_csv, index=False)

    print(f"[Saved] {image_level_csv}")
    print(f"[Saved] {subject_image_level_csv}")
    if not df_subject_image.empty:
        print(f"[Saved] {subject_task_level_csv}")
    else:
        print("[Warning] Subject-task table was skipped because no valid subject-level records were found.")


def main() -> None:
    print("========== Fixation and pupil metric extraction started ==========")
    for task_name in TASKS:
        process_task(task_name)
    print("\nAll tasks have been processed.")


if __name__ == "__main__":
    main()