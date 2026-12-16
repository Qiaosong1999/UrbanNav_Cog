# -*- coding: utf-8 -*-
"""
Task 2: Scene recognition behavioural data processing.
Extract trial-level behavioural data from raw experimental logs and
calculate subject-by-scene behavioural performance summaries.

Input:
    UrbanNav_Cog/timestamp/log/p*_scene-*_task2_time_log.txt
Output:
    data/behavior_validation/navigation_performance/task2/{subject_id}_{scene_name}.csv
    data/behavior_validation/navigation_performance/task2_summary.csv

Stimulus identification follows the standardised stimulus-log processing
rules. Original participant responses and ground-truth responses are
retained in the trial-level CSV files. Accuracy is defined as the
proportion of correct responses. Response times are measured in seconds.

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
OUT_DIR = RESULT_ROOT / "task2"
SUMMARY_PATH = RESULT_ROOT / "task2_summary.csv"

# ============================================================
# 2. Regular expressions and output fields
# ============================================================
FILENAME = re.compile(r"(p\d{2})_(scene-\d{4})_task2_time_log\.txt", re.I)
FRONT = re.compile(r"(scene-\d{4})/CAM_FRONT/+(\d+\.jpg)$", re.I)
TRIAL_FIELDS = [
    "subject_id", "target_scene", "stimulus", "stim_scene",
    "response", "gt", "is_correct", "rt"
]
SUMMARY_FIELDS = [
    "subject_id", "scene_name", "n_trials", "mean_accuracy",
    "mean_rt", "mean_rt_correct", "mean_rt_incorrect"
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


def safe_mean(values):
    """Calculate the mean of finite numerical values."""
    values = pd.to_numeric(values, errors="coerce")
    values = values.replace([np.inf, -np.inf], np.nan).dropna()
    return float(values.mean()) if len(values) else np.nan

# ============================================================
# 4. Trial-level behavioural data extraction
# ============================================================


def extract_trials(log_path):
    """Extract scene recognition trials in their original presentation order."""
    match = FILENAME.fullmatch(log_path.name)
    if not match:
        raise ValueError(f"Invalid log filename: {log_path.name}")
    subject_id = match[1].lower()
    target_scene = match[2].lower()
    events = read_log(log_path)
    trials = []
    used_responses = set()
    stimulus_count = 0

    for i, row in enumerate(events):
        if row["event"] != "Stimuli":
            continue
        stimulus_count += 1

        # Validate the complete trial structure:
        # Stimuli -> Stimuli END -> ISI -> ISI END -> image path -> y/n
        if i + 5 >= len(events):
            raise ValueError(f"Incomplete trial at line {row['line_no']}")

        expected_events = ["Stimuli END", "ISI", "ISI END"]
        actual_events = [r["event"] for r in events[i + 1:i + 4]]
        if actual_events != expected_events:
            raise ValueError(f"Invalid trial sequence at line {row['line_no']}")

        stimulus_row = events[i + 4]
        response_row = events[i + 5]

        # Use the actual recognition image recorded in the raw log.
        stimulus = front_name(stimulus_row["event"])
        stim_scene = stimulus.split("/")[0]

        # Retain the original categorical response.
        response = response_row["event"].lower()
        if response not in ("y", "n"):
            raise ValueError(f"Invalid response at line {response_row['line_no']}")

        # Validate the chronological order of the trial events.
        timestamps = [r["timestamp"] for r in events[i:i + 6]]
        if any(b < a for a, b in zip(timestamps, timestamps[1:])):
            raise ValueError(f"Non-chronological trial at line {row['line_no']}")

        # Determine the ground truth from the stimulus scene identity.
        gt = "y" if stim_scene == target_scene else "n"
        is_correct = int(response == gt)

        # Calculate response time from recognition image onset in seconds.
        rt = float(response_row["timestamp"] - stimulus_row["timestamp"])

        trials.append({
            "subject_id": subject_id,
            "target_scene": target_scene,
            "stimulus": stimulus,
            "stim_scene": stim_scene,
            "response": response,
            "gt": gt,
            "is_correct": is_correct,
            "rt": rt
        })
        used_responses.add(i + 5)

    # Check for responses that were not assigned to a valid trial.
    response_indices = {
        i for i, row in enumerate(events)
        if row["event"].lower() in ("y", "n")
    }
    unmatched_responses = response_indices - used_responses
    if unmatched_responses:
        lines = [events[i]["line_no"] for i in sorted(unmatched_responses)]
        raise ValueError(f"Unmatched responses at lines: {lines}")
    if not trials:
        raise ValueError("No valid scene recognition trials found")
    if len(trials) != stimulus_count:
        raise ValueError("Stimulus and trial counts do not match")
    return trials

# ============================================================
# 5. Trial-level CSV output
# ============================================================


def save_trials(trials):
    """Save original responses and ground-truth labels for every trial."""
    subject_id = trials[0]["subject_id"]
    scene_name = trials[0]["target_scene"]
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
        scene_name = df["target_scene"].iloc[0]
        if df["subject_id"].nunique() != 1 or df["target_scene"].nunique() != 1:
            raise ValueError(f"Inconsistent subject or scene identifiers: {csv_path.name}")

        n_trials = len(df)
        mean_accuracy = safe_mean(df["is_correct"])
        mean_rt = safe_mean(df["rt"])
        mean_rt_correct = safe_mean(df.loc[df["is_correct"] == 1, "rt"])
        mean_rt_incorrect = safe_mean(df.loc[df["is_correct"] == 0, "rt"])

        rows.append({
            "subject_id": subject_id,
            "scene_name": scene_name,
            "n_trials": n_trials,
            "mean_accuracy": mean_accuracy,
            "mean_rt": mean_rt,
            "mean_rt_correct": mean_rt_correct,
            "mean_rt_incorrect": mean_rt_incorrect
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
        raise FileNotFoundError("No Task 2 experimental logs found")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    generated_files = []
    failed_files = []
    total_trials = 0
    processed_ids = set()

    print("=" * 60)
    print("Task 2: Scene recognition behavioural data processing")
    print(f"Input: {LOG_ROOT.relative_to(PROJECT_ROOT)}")
    print(f"Output: {OUT_DIR.relative_to(PROJECT_ROOT)}")
    print(f"Number of experimental logs: {len(log_files)}")
    print("=" * 60)

    for log_path in log_files:
        try:
            trials = extract_trials(log_path)
            record_id = (trials[0]["subject_id"], trials[0]["target_scene"])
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
    print("[DONE] Task 2 behavioural data processing completed.")

if __name__ == "__main__":
    main()