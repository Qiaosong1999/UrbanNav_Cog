# -*- coding: utf-8 -*-
"""
Task 6: Route decision-making behavioural data processing.
Extract decision-level behavioural data from raw experimental logs
and calculate subject-by-scene behavioural performance summaries.

Input:
    UrbanNav_Cog/timestamp/log/p*_scene-*_task6_time_log.txt
    UrbanNav_Cog/stimuli/
    code/behavior_validation/navigation_performance/decision_point.csv
Output:
    data/behavior_validation/navigation_performance/task6/{subject_id}_{scene_name}.csv
    data/behavior_validation/navigation_performance/task6_summary.csv

Stimulus presentation order is recovered from the numerical indices
of CAM_BACK images. Decision responses are matched to the corresponding
decision-point images and ground-truth actions. A response is correct
when it exactly matches the ground-truth action. Response times are
measured in seconds.

All documented paths are relative to the repository root.
"""

from pathlib import Path
from collections import defaultdict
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
STIMULI_ROOT = PROJECT_ROOT / "UrbanNav_Cog" / "stimuli"
GT_PATH = SCRIPT_DIR / "decision_point.csv"
RESULT_ROOT = PROJECT_ROOT / "data" / "behavior_validation" / "navigation_performance"
OUT_DIR = RESULT_ROOT / "task6"
SUMMARY_PATH = RESULT_ROOT / "task6_summary.csv"

# ============================================================
# 2. Regular expressions and output fields
# ============================================================
FILENAME = re.compile(r"(p\d{2})_(scene-\d{4})_task6_time_log\.txt", re.I)
SCENE = re.compile(r"scene-\d{4}", re.I)
BACK = re.compile(r"(\d+)(?:_d)?\.jpg", re.I)
DECISION_IMAGE = re.compile(r"(\d+)_d\.jpg", re.I)

# Accept legacy Chinese response labels through Unicode escape sequences.
ACTION_MAP = {
    "\u5de6": "left",
    "\u53f3": "right",
    "\u524d": "straight",
    "left": "left",
    "right": "right",
    "straight": "straight"
}
VALID_ACTIONS = {"left", "right", "straight"}

TRIAL_FIELDS = [
    "subject_id", "scene_name", "stimulus", "decision_index",
    "response", "gt", "is_correct", "rt"
]
SUMMARY_FIELDS = [
    "subject_id", "scene_name", "n_trials", "mean_accuracy",
    "mean_rt", "mean_rt_correct", "mean_rt_incorrect"
]

# ============================================================
# 3. Utility functions
# ============================================================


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
    """Convert an original decision response to its English action label."""
    value = str(value).strip().lower()
    response = ACTION_MAP.get(value)
    if response is None:
        raise ValueError(f"Invalid decision response at line {line_no}: {value}")
    return response


def validate_event_pair(events, i, event):
    """Validate consecutive onset and offset events."""
    if i + 1 >= len(events):
        raise ValueError(f"Missing {event} END at line {events[i]['line_no']}")
    end_row = events[i + 1]
    if end_row["event"] != event + " END":
        raise ValueError(f"Missing {event} END at line {events[i]['line_no']}")
    if end_row["timestamp"] < events[i]["timestamp"]:
        raise ValueError(f"Negative {event} duration at line {events[i]['line_no']}")
    return end_row["timestamp"]


def safe_mean(values):
    """Calculate the mean of finite numerical values."""
    values = pd.to_numeric(values, errors="coerce")
    values = values.replace([np.inf, -np.inf], np.nan).dropna()
    return float(values.mean()) if len(values) else np.nan

# ============================================================
# 4. Load ground-truth decision actions
# ============================================================


def load_gt_map():
    """Load ground-truth actions indexed by scene and decision image."""
    if not GT_PATH.is_file():
        raise FileNotFoundError(f"Ground-truth CSV not found: {GT_PATH}")
    df = pd.read_csv(GT_PATH, encoding="utf-8-sig", dtype=str)
    required = {"scene_name", "d_image_name", "gt_action_en"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing ground-truth columns: {sorted(missing)}")
    if df.empty:
        raise ValueError("Empty ground-truth CSV")

    gt_map = {}
    duplicate_count = 0

    for row in df.itertuples(index=False):
        scene = str(row.scene_name).strip().lower()
        image = str(row.d_image_name).strip().lower()
        action = str(row.gt_action_en).strip().lower()

        # Validate the scene, decision image and ground-truth action.
        if not SCENE.fullmatch(scene):
            raise ValueError(f"Invalid ground-truth scene: {scene}")
        if not DECISION_IMAGE.fullmatch(image):
            raise ValueError(f"Invalid ground-truth decision image: {scene}/{image}")
        if action not in VALID_ACTIONS:
            raise ValueError(f"Invalid ground-truth action: {scene}/{image}: {action}")

        key = (scene, image)

        # Reject conflicting ground-truth actions for the same decision point.
        if key in gt_map:
            if gt_map[key] != action:
                raise ValueError(f"Conflicting ground-truth actions: {scene}/{image}")
            duplicate_count += 1
            continue

        gt_map[key] = action

    print(f"[INFO] Ground-truth scenes: {len({key[0] for key in gt_map})}")
    print(f"[INFO] Ground-truth decision points: {len(gt_map)}")
    print(f"[INFO] Identical duplicate GT records: {duplicate_count}")
    return gt_map

# ============================================================
# 5. Index CAM_BACK stimulus materials
# ============================================================


def index_back_materials():
    """Index CAM_BACK directories using the reference stimulus-log rules."""
    if not STIMULI_ROOT.is_dir():
        raise FileNotFoundError(f"Stimuli directory not found: {STIMULI_ROOT}")
    back_dirs = defaultdict(list)

    for path in STIMULI_ROOT.rglob("*"):
        if path.is_dir() and path.name.upper() == "CAM_BACK":
            scene = path.parent.name.lower()
            if SCENE.fullmatch(scene):
                back_dirs[scene].append(path)

    if not back_dirs:
        raise ValueError("No CAM_BACK stimulus directories found")

    print(f"[INFO] Indexed CAM_BACK scenes: {len(back_dirs)}")
    return back_dirs


def back_order(scene, back_dirs):
    """Recover the complete CAM_BACK stimulus presentation order."""
    dirs = back_dirs.get(scene, [])
    if len(dirs) != 1:
        raise ValueError(f"Expected one CAM_BACK directory for {scene}, found {len(dirs)}")

    # Include both ordinary images and decision-point images.
    files = [
        path for path in dirs[0].iterdir()
        if path.is_file() and BACK.fullmatch(path.name)
    ]
    indices = [int(BACK.fullmatch(path.name)[1]) for path in files]

    if not files:
        raise ValueError(f"No CAM_BACK stimuli found for {scene}")
    if len(indices) != len(set(indices)):
        raise ValueError(f"Ambiguous CAM_BACK frame indices for {scene}")

    # Preserve the numerical presentation order of all CAM_BACK images.
    files = sorted(files, key=lambda path: int(BACK.fullmatch(path.name)[1]))
    return [f"{scene}/CAM_BACK/{path.name}" for path in files]


def validate_decision_ground_truth(scene, stimuli, gt_map):
    """Validate ground-truth coverage for all indexed decision images."""
    decision_stimuli = [
        stimulus for stimulus in stimuli
        if DECISION_IMAGE.fullmatch(Path(stimulus).name)
    ]
    if not decision_stimuli:
        raise ValueError(f"No decision-point stimuli found for {scene}")

    for stimulus in decision_stimuli:
        image = Path(stimulus).name.lower()
        if (scene, image) not in gt_map:
            raise ValueError(f"Missing ground-truth action: {stimulus}")

    return decision_stimuli

# ============================================================
# 6. Trial-level behavioural data extraction
# ============================================================


def extract_trials(log_path, back_dirs, gt_map):
    """Extract decision responses in their original presentation order."""
    match = FILENAME.fullmatch(log_path.name)
    if not match:
        raise ValueError(f"Invalid log filename: {log_path.name}")

    subject_id = match[1].lower()
    scene_name = match[2].lower()

    # Recover the complete stimulus order using the reference rules.
    stimuli = back_order(scene_name, back_dirs)
    decision_stimuli = validate_decision_ground_truth(
        scene_name, stimuli, gt_map
    )

    events = read_log(log_path)
    trials = []
    stimulus_count = 0
    decision_count = 0
    response_count = 0
    current_stimulus = None
    stimulus_end = None
    decision_start = None
    previous_response_end = None
    pending_decision = False
    matched_stimulus_ends = set()

    for i, row in enumerate(events):
        event = row["event"]

        # Match each Stimuli event to the next CAM_BACK image.
        if event == "Stimuli":
            if decision_start is not None or pending_decision:
                raise ValueError(f"Incomplete decision before Stimuli at line {row['line_no']}")

            if stimulus_count >= len(stimuli):
                raise ValueError(f"More Stimuli events than indexed images at line {row['line_no']}")

            if stimulus_end is not None and row["timestamp"] < stimulus_end:
                raise ValueError(f"Overlapping stimulus intervals at line {row['line_no']}")
            if previous_response_end is not None and row["timestamp"] < previous_response_end:
                raise ValueError(f"Stimulus starts before previous decision ends at line {row['line_no']}")

            # Validate the stimulus onset and offset pair.
            stimulus_end = validate_event_pair(events, i, "Stimuli")
            matched_stimulus_ends.add(i + 1)

            current_stimulus = stimuli[stimulus_count]
            stimulus_count += 1

            # Only decision-point images require a decision response.
            pending_decision = bool(
                DECISION_IMAGE.fullmatch(Path(current_stimulus).name)
            )
            continue

        # Reject unmatched stimulus offset events.
        if event == "Stimuli END":
            if i not in matched_stimulus_ends:
                raise ValueError(f"Unmatched Stimuli END at line {row['line_no']}")
            continue

        # Identify the beginning of a decision response.
        if event == "Decision":
            if current_stimulus is None:
                raise ValueError(f"Decision without Stimuli at line {row['line_no']}")
            if not pending_decision:
                raise ValueError(f"Decision associated with a non-decision stimulus at line {row['line_no']}")
            if decision_start is not None:
                raise ValueError(f"Repeated Decision event at line {row['line_no']}")
            if stimulus_end is None or row["timestamp"] < stimulus_end:
                raise ValueError(f"Decision starts before stimulus offset at line {row['line_no']}")

            if decision_count >= len(decision_stimuli):
                raise ValueError(f"More Decision events than indexed decision points at line {row['line_no']}")

            # Validate the decision-point presentation order.
            expected_stimulus = decision_stimuli[decision_count]
            if current_stimulus != expected_stimulus:
                raise ValueError(
                    f"Decision stimulus mismatch at line {row['line_no']}: "
                    f"expected {expected_stimulus}, found {current_stimulus}"
                )

            decision_start = row["timestamp"]
            decision_count += 1
            continue

        # Extract the original participant decision response.
        if event == "Decision END" or event.startswith("Decision END "):
            response_count += 1

            if decision_start is None:
                raise ValueError(f"Decision END without Decision at line {row['line_no']}")
            if i == 0 or events[i - 1]["event"] != "Decision":
                raise ValueError(f"Missing Decision immediately before response at line {row['line_no']}")
            if current_stimulus is None or not pending_decision:
                raise ValueError(f"Response without a decision-point stimulus at line {row['line_no']}")
            if row["timestamp"] < decision_start:
                raise ValueError(f"Negative response time at line {row['line_no']}")

            # Use the same response extraction rule as stimulus-log processing.
            value = event[len("Decision END"):].strip() or row["value"]
            if not value or value == "None":
                raise ValueError(f"Missing decision response at line {row['line_no']}")

            response = parse_response(value, row["line_no"])

            # Match the ground-truth action using scene and image identifiers.
            image = Path(current_stimulus).name.lower()
            gt = gt_map.get((scene_name, image))
            if gt is None:
                raise ValueError(f"Missing ground-truth action: {current_stimulus}")

            # Determine decision correctness using exact action matching.
            is_correct = int(response == gt)

            # Calculate response time in seconds.
            rt = float(row["timestamp"] - decision_start)

            trials.append({
                "subject_id": subject_id,
                "scene_name": scene_name,
                "stimulus": current_stimulus,
                "decision_index": decision_count,
                "response": response,
                "gt": gt,
                "is_correct": is_correct,
                "rt": rt
            })

            # Reset the decision response state.
            previous_response_end = row["timestamp"]
            decision_start = None
            pending_decision = False
            continue

    # Validate the final decision state.
    if decision_start is not None or pending_decision:
        raise ValueError("Incomplete decision at the end of the experimental log")

    # Validate the complete stimulus presentation sequence.
    if stimulus_count != len(stimuli):
        raise ValueError(
            f"Stimulus count mismatch: expected {len(stimuli)}, "
            f"found {stimulus_count}"
        )

    # Validate decision-point and response counts.
    expected_decisions = len(decision_stimuli)
    if decision_count != expected_decisions:
        raise ValueError(
            f"Decision count mismatch: expected {expected_decisions}, "
            f"found {decision_count}"
        )

    if response_count != expected_decisions:
        raise ValueError(
            f"Decision response count mismatch: expected {expected_decisions}, "
            f"found {response_count}"
        )

    if len(trials) != expected_decisions:
        raise ValueError(
            f"Trial count mismatch: expected {expected_decisions}, "
            f"found {len(trials)}"
        )

    if not trials:
        raise ValueError("No valid decision responses found")

    # Validate the final decision stimulus order.
    actual_order = [row["stimulus"] for row in trials]
    if actual_order != decision_stimuli:
        raise ValueError("Final decision stimulus order mismatch")

    return trials

# ============================================================
# 7. Trial-level CSV output
# ============================================================


def save_trials(trials):
    """Save decision responses, ground truth, correctness and response times."""
    subject_id = trials[0]["subject_id"]
    scene_name = trials[0]["scene_name"]
    out_path = OUT_DIR / f"{subject_id}_{scene_name}.csv"

    with out_path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=TRIAL_FIELDS)
        writer.writeheader()
        writer.writerows(trials)

    return out_path

# ============================================================
# 8. Subject-by-scene behavioural summary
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

        if df[TRIAL_FIELDS].isna().any().any():
            raise ValueError(f"Missing trial-level values: {csv_path.name}")

        subject_id = df["subject_id"].iloc[0]
        scene_name = df["scene_name"].iloc[0]

        if df["subject_id"].nunique() != 1 or df["scene_name"].nunique() != 1:
            raise ValueError(f"Inconsistent subject or scene identifiers: {csv_path.name}")

        # Validate decision indices and stimulus identifiers.
        decision_indices = pd.to_numeric(df["decision_index"], errors="coerce")
        expected_indices = np.arange(1, len(df) + 1)
        if not np.array_equal(decision_indices.to_numpy(), expected_indices):
            raise ValueError(f"Invalid decision indices: {csv_path.name}")
        if df["stimulus"].duplicated().any():
            raise ValueError(f"Duplicate decision stimuli: {csv_path.name}")

        # Validate response and ground-truth action labels.
        if not df["response"].isin(VALID_ACTIONS).all():
            raise ValueError(f"Invalid decision response: {csv_path.name}")
        if not df["gt"].isin(VALID_ACTIONS).all():
            raise ValueError(f"Invalid ground-truth action: {csv_path.name}")

        # Validate numerical correctness and response-time values.
        df["is_correct"] = pd.to_numeric(df["is_correct"], errors="coerce")
        df["rt"] = pd.to_numeric(df["rt"], errors="coerce")

        numeric_valid = np.isfinite(
            df[["is_correct", "rt"]].to_numpy(dtype=float)
        ).all(axis=1)
        if not numeric_valid.all():
            raise ValueError(f"Missing or non-finite behavioural values: {csv_path.name}")
        if not df["is_correct"].isin([0, 1]).all():
            raise ValueError(f"Invalid correctness values: {csv_path.name}")
        if df["rt"].lt(0).any():
            raise ValueError(f"Negative response times: {csv_path.name}")

        # Verify correctness against the saved response and ground truth.
        expected_correct = df["response"].eq(df["gt"]).astype(int)
        if not df["is_correct"].eq(expected_correct).all():
            raise ValueError(f"Inconsistent decision correctness: {csv_path.name}")

        # Calculate overall behavioural performance.
        n_trials = len(df)
        mean_accuracy = float(df["is_correct"].mean())
        mean_rt = safe_mean(df["rt"])

        # Calculate response times for correct and incorrect decisions.
        mean_rt_correct = safe_mean(
            df.loc[df["is_correct"].eq(1), "rt"]
        )
        mean_rt_incorrect = safe_mean(
            df.loc[df["is_correct"].eq(0), "rt"]
        )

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
# 9. Main processing
# ============================================================


def main():
    if not LOG_ROOT.is_dir():
        raise FileNotFoundError(f"Log directory not found: {LOG_ROOT.relative_to(PROJECT_ROOT)}")

    log_files = sorted(
        path for path in LOG_ROOT.iterdir()
        if path.is_file() and FILENAME.fullmatch(path.name)
    )
    if not log_files:
        raise FileNotFoundError("No Task 6 experimental logs found")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    generated_files = []
    failed_files = []
    total_trials = 0
    processed_ids = set()

    print("=" * 60)
    print("Task 6: Route decision-making behavioural data processing")
    print(f"Input: {LOG_ROOT.relative_to(PROJECT_ROOT)}")
    print(f"Stimuli: {STIMULI_ROOT.relative_to(PROJECT_ROOT)}")
    print(f"Ground truth: {GT_PATH.relative_to(PROJECT_ROOT)}")
    print(f"Output: {OUT_DIR.relative_to(PROJECT_ROOT)}")
    print(f"Number of experimental logs: {len(log_files)}")
    print("=" * 60)

    gt_map = load_gt_map()
    back_dirs = index_back_materials()
    print("=" * 60)

    for log_path in log_files:
        try:
            trials = extract_trials(log_path, back_dirs, gt_map)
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
    print(f"Total decision responses: {total_trials}")

    if failed_files:
        raise RuntimeError("Log validation failed. Resolve the reported errors before generating the summary.")
    if not generated_files:
        raise RuntimeError("No trial-level behavioural data generated")

    summarize_behaviour(generated_files)
    print("[DONE] Task 6 behavioural data processing completed.")

if __name__ == "__main__":
    main()