# -*- coding: utf-8 -*-
"""
Task 3: Distance estimation behavioural data processing.
Extract trial-level behavioural data from raw experimental logs and
calculate subject-by-scene behavioural performance summaries.

Input:
    UrbanNav_Cog/timestamp/log/p*_scene-*_task3_time_log.txt
Output:
    data/behavior_validation/navigation_performance/task3/{subject_id}_{scene_name}.csv
    data/behavior_validation/navigation_performance/task3_summary.csv

Ground-truth distance is defined as the absolute difference between
the frame indices of the two stimulus images. Estimation performance
is measured using absolute distance error. Original participant
estimates and ground-truth distances are retained in the trial-level
CSV files. Distances and errors are measured in frames, and response
times are measured in seconds.

All documented paths are relative to the repository root.
"""

from pathlib import Path
from decimal import Decimal, InvalidOperation
import re
import csv
import pandas as pd
import numpy as np

# ============================================================
# 1. Paths and configuration
# ============================================================
# Resolve paths from the script location, independent of the working directory.
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[2]
LOG_ROOT = PROJECT_ROOT / "UrbanNav_Cog" / "timestamp" / "log"
RESULT_ROOT = PROJECT_ROOT / "data" / "behavior_validation" / "navigation_performance"
OUT_DIR = RESULT_ROOT / "task3"
SUMMARY_PATH = RESULT_ROOT / "task3_summary.csv"

# ============================================================
# 2. Regular expressions and output fields
# ============================================================
FILENAME = re.compile(r"(p\d{2})_(scene-\d{4})_task3_time_log\.txt", re.I)
FRONT = re.compile(r"(scene-\d{4})/CAM_FRONT/+(\d+\.jpg)$", re.I)
TRIAL_FIELDS = [
    "subject_id", "scene_name", "stim1", "stim2",
    "response", "gt", "abs_diff", "rt"
]
SUMMARY_FIELDS = [
    "subject_id", "scene_name", "n_trials", "mean_abs_diff", "mean_rt"
]

# ============================================================
# 3. Utility functions
# ============================================================


def front_name(path):
    """Convert a CAM_FRONT image path to a standard stimulus identifier."""
    match = FRONT.search(path.strip().replace("\\", "/"))
    if not match:
        raise ValueError(f"Invalid CAM_FRONT stimulus path: {path}")
    return f"{match[1].lower()}/CAM_FRONT/{match[2]}"


def extract_frame_id(stimulus):
    """Extract the numerical frame index from a stimulus identifier."""
    return int(Path(stimulus).stem)


def read_log(path):
    """Read raw experimental events and timestamps in seconds."""
    rows = []
    with path.open(encoding="utf-8-sig") as file:
        for line_no, raw in enumerate(file, 1):
            if not raw.strip():
                continue
            parts = raw.strip().split("\t")
            if len(parts) < 2:
                raise ValueError(f"Invalid log line {line_no}")
            try:
                timestamp = Decimal(parts[-1].strip())
                if not timestamp.is_finite():
                    raise ValueError("Non-finite timestamp")
            except (InvalidOperation, ValueError) as exc:
                raise ValueError(f"Invalid timestamp at line {line_no}") from exc
            event = parts[0].strip()
            value = "\t".join(parts[1:-1]).strip() or "None"
            rows.append({
                "event": event,
                "value": value,
                "timestamp": timestamp,
                "line_no": line_no
            })
    if not rows:
        raise ValueError("Empty experimental log")
    return rows


def parse_response(value, line_no):
    """Parse the original numerical distance estimate."""
    try:
        response = Decimal(value)
        if not response.is_finite():
            raise ValueError("Non-finite response")
    except (InvalidOperation, ValueError) as exc:
        raise ValueError(f"Invalid distance estimate at line {line_no}: {value}") from exc
    return response


def safe_mean(values):
    """Calculate the mean of finite numerical values."""
    values = pd.to_numeric(values, errors="coerce")
    values = values.replace([np.inf, -np.inf], np.nan).dropna()
    return float(values.mean()) if len(values) else np.nan

# ============================================================
# 4. Trial-level behavioural data extraction
# ============================================================


def extract_trials(log_path):
    """Extract distance estimation trials in their original presentation order."""
    match = FILENAME.fullmatch(log_path.name)
    if not match:
        raise ValueError(f"Invalid log filename: {log_path.name}")
    subject_id = match[1].lower()
    scene_name = match[2].lower()
    events = read_log(log_path)
    trials = []
    stimuli = []
    slider_start = None
    stimulus_count = 0
    slider_count = 0
    matched_stimulus_ends = set()

    for i, row in enumerate(events):
        event = row["event"]

        # Identify stimulus images using the standard stimulus-log rules.
        if event == "Stimuli" or (event.startswith("Stimuli ") and event != "Stimuli END"):
            if slider_start is not None:
                raise ValueError(f"Stimulus presented during an active slider response at line {row['line_no']}")
            if len(stimuli) >= 2:
                raise ValueError(f"More than two stimuli in a trial at line {row['line_no']}")

            # Validate the corresponding stimulus offset event.
            if i + 1 >= len(events) or events[i + 1]["event"] != "Stimuli END":
                raise ValueError(f"Missing Stimuli END at line {row['line_no']}")
            if events[i + 1]["timestamp"] < row["timestamp"]:
                raise ValueError(f"Negative stimulus duration at line {row['line_no']}")

            # Extract and normalise the original stimulus path.
            stimulus = front_name(event.removeprefix("Stimuli "))
            if stimulus.split("/")[0] != scene_name:
                raise ValueError(f"Stimulus scene mismatch at line {row['line_no']}: {stimulus}")
            stimuli.append({
                "name": stimulus,
                "start": row["timestamp"],
                "end": events[i + 1]["timestamp"]
            })
            matched_stimulus_ends.add(i + 1)
            stimulus_count += 1
            continue

        # Check for unmatched stimulus offset events.
        if event == "Stimuli END":
            if i not in matched_stimulus_ends:
                raise ValueError(f"Unmatched Stimuli END at line {row['line_no']}")
            continue

        # Identify the beginning of the distance estimation response.
        if event == "Slider":
            if slider_start is not None:
                raise ValueError(f"Repeated Slider event at line {row['line_no']}")
            if len(stimuli) != 2:
                raise ValueError(f"Expected two stimuli before Slider at line {row['line_no']}, found {len(stimuli)}")
            if stimuli[1]["start"] < stimuli[0]["end"]:
                raise ValueError(f"Overlapping stimulus intervals at line {row['line_no']}")
            if row["timestamp"] < stimuli[1]["end"]:
                raise ValueError(f"Slider starts before stimulus offset at line {row['line_no']}")
            slider_start = row["timestamp"]
            continue

        # Extract the original participant estimate.
        if event == "Slider END" or event.startswith("Slider END "):
            slider_count += 1
            if slider_start is None:
                raise ValueError(f"Slider END without Slider at line {row['line_no']}")
            if len(stimuli) != 2:
                raise ValueError(f"Invalid stimulus count at line {row['line_no']}")
            if row["timestamp"] < slider_start:
                raise ValueError(f"Negative response time at line {row['line_no']}")

            # Use the same response extraction rule as stimulus-log processing.
            value = row["value"] if row["value"] != "None" else event[len("Slider END"):].strip()
            if not value:
                raise ValueError(f"Missing distance estimate at line {row['line_no']}")
            response = parse_response(value, row["line_no"])

            # Preserve stimulus presentation order.
            stim1 = stimuli[0]["name"]
            stim2 = stimuli[1]["name"]
            frame1 = extract_frame_id(stim1)
            frame2 = extract_frame_id(stim2)

            # Calculate ground-truth distance and absolute error in frames.
            gt = abs(frame2 - frame1)
            abs_diff = abs(response - Decimal(gt))

            # Calculate response time in seconds.
            rt = float(row["timestamp"] - slider_start)

            # Retain the original estimate and ground-truth distance.
            trials.append({
                "subject_id": subject_id,
                "scene_name": scene_name,
                "stim1": stim1,
                "stim2": stim2,
                "response": format(response, "f"),
                "gt": gt,
                "abs_diff": format(abs_diff, "f"),
                "rt": rt
            })

            # Reset the trial state.
            stimuli = []
            slider_start = None
            continue

    # Validate trial completeness and stimulus-response correspondence.
    if stimuli or slider_start is not None:
        raise ValueError("Incomplete trial at the end of the experimental log")
    if not trials:
        raise ValueError("No valid distance estimation trials found")
    if stimulus_count != 2 * len(trials):
        raise ValueError(f"Stimulus count mismatch: {stimulus_count} stimuli for {len(trials)} trials")
    if slider_count != len(trials):
        raise ValueError(f"Response count mismatch: {slider_count} responses for {len(trials)} trials")
    return trials

# ============================================================
# 5. Trial-level CSV output
# ============================================================


def save_trials(trials):
    """Save original distance estimates, ground truth, errors and response times."""
    subject_id = trials[0]["subject_id"]
    scene_name = trials[0]["scene_name"]
    out_path = OUT_DIR / f"{subject_id}_{scene_name}.csv"
    with out_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=TRIAL_FIELDS)
        writer.writeheader()
        writer.writerows(trials)
    return out_path

# ============================================================
# 6. Subject-by-scene behavioural summary
# ============================================================


def summarize_behaviour(csv_files):
    """Calculate behavioural performance for each participant and scene."""
    rows = []
    for csv_path in sorted(csv_files):
        df = pd.read_csv(csv_path)
        missing = set(TRIAL_FIELDS) - set(df.columns)
        if missing:
            raise ValueError(f"Missing columns in {csv_path.name}: {sorted(missing)}")
        if df.empty:
            raise ValueError(f"Empty trial-level file: {csv_path.name}")

        subject_id = df["subject_id"].iloc[0]
        scene_name = df["scene_name"].iloc[0]
        if df["subject_id"].nunique() != 1 or df["scene_name"].nunique() != 1:
            raise ValueError(f"Inconsistent subject or scene identifiers: {csv_path.name}")

        # Calculate mean absolute distance error and mean response time.
        n_trials = len(df)
        mean_abs_diff = safe_mean(df["abs_diff"])
        mean_rt = safe_mean(df["rt"])

        rows.append({
            "subject_id": subject_id,
            "scene_name": scene_name,
            "n_trials": n_trials,
            "mean_abs_diff": mean_abs_diff,
            "mean_rt": mean_rt
        })

    out_df = pd.DataFrame(rows, columns=SUMMARY_FIELDS)
    out_df = out_df.sort_values(["scene_name", "subject_id"], kind="mergesort")
    out_df.to_csv(SUMMARY_PATH, index=False, encoding="utf-8-sig")
    print(f"[OK] Summary: {SUMMARY_PATH.relative_to(PROJECT_ROOT)}")
    print(f"[INFO] Subject-by-scene records: {len(out_df)}")

# ============================================================
# 7. Main processing
# ============================================================


def main():
    if not LOG_ROOT.is_dir():
        raise FileNotFoundError(f"Log directory not found: {LOG_ROOT.relative_to(PROJECT_ROOT)}")
    log_files = sorted(
        path for path in LOG_ROOT.iterdir()
        if path.is_file() and FILENAME.fullmatch(path.name)
    )
    if not log_files:
        raise FileNotFoundError("No Task 3 experimental logs found")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    generated_files = []
    failed_files = []
    total_trials = 0
    processed_ids = set()

    print("=" * 60)
    print("Task 3: Distance estimation behavioural data processing")
    print(f"Input: {LOG_ROOT.relative_to(PROJECT_ROOT)}")
    print(f"Output: {OUT_DIR.relative_to(PROJECT_ROOT)}")
    print(f"Number of experimental logs: {len(log_files)}")
    print("=" * 60)

    for log_path in log_files:
        try:
            trials = extract_trials(log_path)
            record_id = (trials[0]["subject_id"], trials[0]["scene_name"])
            if record_id in processed_ids:
                raise ValueError(f"Duplicate subject-by-scene record: {record_id}")
            out_path = save_trials(trials)
            processed_ids.add(record_id)
            generated_files.append(out_path)
            total_trials += len(trials)
            print(f"[OK] {log_path.name} -> {out_path.name} | trials={len(trials)}")
        except Exception as exc:
            failed_files.append(log_path.name)
            print(f"[FAIL] {log_path.name}: {exc}")

    print("=" * 60)
    print(f"Successful logs: {len(generated_files)}")
    print(f"Failed logs: {len(failed_files)}")
    print(f"Total trials: {total_trials}")

    if failed_files:
        raise RuntimeError("Log validation failed. Resolve the reported errors before generating the summary.")
    if not generated_files:
        raise RuntimeError("No trial-level behavioural data generated")

    summarize_behaviour(generated_files)
    print("[DONE] Task 3 behavioural data processing completed.")

if __name__ == "__main__":
    main()