# -*- coding: utf-8 -*-
"""
Task 5: Landmark identification behavioural data processing.
Extract landmark-level behavioural data from raw experimental logs
and calculate scene-by-landmark statistics across participants.

Input:
    UrbanNav_Cog/timestamp/log/p*_scene-*_task5_time_log.txt
    code/behavior_validation/navigation_performance/scene_landmark_dict_order.csv
    UrbanNav_Cog/stimuli/
Output:
    data/behavior_validation/navigation_performance/task5/{subject_id}_{scene_name}.csv
    data/behavior_validation/navigation_performance/task5_summary.csv

Stimulus and landmark presentation orders are determined by the
landmark order CSV, with the zero-landmark stimulus in scene-0093
explicitly retained. Original participant responses are preserved,
and response times are measured in seconds.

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
ORDER_CSV = SCRIPT_DIR / "scene_landmark_dict_order.csv"
RESULT_ROOT = PROJECT_ROOT / "data" / "behavior_validation" / "navigation_performance"
OUT_DIR = RESULT_ROOT / "task5"
SUMMARY_PATH = RESULT_ROOT / "task5_summary.csv"

# ============================================================
# 2. Regular expressions and output fields
# ============================================================
FILENAME = re.compile(r"(p\d{2})_(scene-\d{4})_task5_time_log\.txt", re.I)
SCENE = re.compile(r"scene-\d{4}", re.I)
LANDMARK = re.compile(r"(\d+)_(\d+)\.(?:jpg|jpeg|png|bmp|webp)", re.I)
TRIAL_FIELDS = [
    "subject_id", "scene_name", "stimulus_name",
    "landmark_name", "response", "rt"
]
SUMMARY_FIELDS = [
    "scene_name", "landmark_name", "mean_response",
    "std_response", "mean_rt", "std_rt", "n_subjects"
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
    """Parse the original integer landmark identification response."""
    try:
        response = Decimal(value)
        if not response.is_finite():
            raise ValueError("Non-finite response")
        if response != response.to_integral_value():
            raise ValueError("Non-integer response")
        if response < 0:
            raise ValueError("Negative response")
    except (InvalidOperation, ValueError) as exc:
        raise ValueError(f"Invalid landmark response at line {line_no}: {value}") from exc
    return int(response)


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

# ============================================================
# 4. Load stimulus and landmark presentation orders
# ============================================================


def load_landmark_orders():
    """Load stimulus and landmark orders from the reference order CSV."""
    if not ORDER_CSV.is_file():
        raise FileNotFoundError(f"Order CSV not found: {ORDER_CSV}")
    result = {}

    with ORDER_CSV.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not {"scene_name", "landmark_order"}.issubset(reader.fieldnames or []):
            raise ValueError("Order CSV requires scene_name and landmark_order")

        for row in reader:
            scene = row["scene_name"].strip().lower()
            if not SCENE.fullmatch(scene):
                raise ValueError(f"Invalid scene name in order CSV: {scene}")
            if scene in result:
                raise ValueError(f"Duplicate scene in order CSV: {scene}")

            # Preserve stimulus and landmark insertion order.
            groups = {}
            for entry in row["landmark_order"].split(";"):
                entry = entry.strip().replace("\\", "/")
                if not entry:
                    continue

                name = entry.rsplit("/", 1)[-1]
                match = LANDMARK.fullmatch(name)
                if not match:
                    raise ValueError(f"Invalid landmark name: {entry}")

                stimulus_name = f"{match[1]}.jpg"
                groups.setdefault(stimulus_name, []).append(name)

            if not groups:
                raise ValueError(f"No landmark order found for {scene}")

            # Preserve the zero-landmark stimulus in scene-0093.
            # This correction follows the reference stimulus-log processing.
            if scene == "scene-0093":
                expected_order = ["11.jpg", "1.jpg", "30.jpg", "39.jpg"]
                if list(groups) != ["11.jpg", "30.jpg", "39.jpg"]:
                    raise ValueError(f"Unexpected landmark group order for {scene}")
                if [len(groups[name]) for name in groups] != [4, 7, 4]:
                    raise ValueError(f"Unexpected landmark group counts for {scene}")

                groups["1.jpg"] = []
                groups = {name: groups[name] for name in expected_order}

            # Reject repeated landmark identifiers within a scene.
            all_landmarks = [
                name.lower()
                for names in groups.values()
                for name in names
            ]
            if len(all_landmarks) != len(set(all_landmarks)):
                raise ValueError(f"Duplicate landmark identifiers in order CSV: {scene}")

            result[scene] = list(groups.items())

    if not result:
        raise ValueError("No valid scene orders found")

    print(f"[INFO] Indexed scenes: {len(result)}")
    print(f"[INFO] Indexed stimulus blocks: {sum(len(groups) for groups in result.values())}")
    print(f"[INFO] Indexed landmarks: {sum(len(names) for groups in result.values() for _, names in groups)}")
    return result

# ============================================================
# 5. Index experimental landmark materials
# ============================================================


def index_landmark_materials():
    """Index landmark files without inferring their presentation order."""
    if not STIMULI_ROOT.is_dir():
        raise FileNotFoundError(f"Stimuli directory not found: {STIMULI_ROOT}")

    landmarks = defaultdict(list)
    for path in STIMULI_ROOT.rglob("*"):
        if not path.is_file() or not LANDMARK.fullmatch(path.name):
            continue

        # Identify the scene directory containing the landmark image.
        for parent in path.parents:
            if SCENE.fullmatch(parent.name):
                scene = parent.name.lower()
                landmarks[(scene, path.name.lower())].append(path)
                break

    if not landmarks:
        raise ValueError("No landmark materials found")

    print(f"[INFO] Indexed landmark material keys: {len(landmarks)}")
    return landmarks


def landmark_name(scene, name, landmarks):
    """Resolve a landmark using the reference stimulus-log naming rules."""
    candidates = landmarks.get((scene, name.lower()), [])
    if not candidates:
        raise FileNotFoundError(f"Missing landmark material: {scene}/{name}")
    if len(candidates) > 1:
        raise ValueError(f"Ambiguous landmark material: {scene}/{name}")

    # Preserve legacy type/scene/file labels when supplied by the layout.
    parts = candidates[0].relative_to(STIMULI_ROOT).parts
    for i, part in enumerate(parts):
        if part.lower() == "landmark":
            return "/".join(parts[i + 1:])

    return f"{scene}/{name}"

# ============================================================
# 6. Trial-level behavioural data extraction
# ============================================================


def extract_trials(log_path, orders, landmarks):
    """Extract landmark responses in their original presentation order."""
    match = FILENAME.fullmatch(log_path.name)
    if not match:
        raise ValueError(f"Invalid log filename: {log_path.name}")

    subject_id = match[1].lower()
    scene_name = match[2].lower()
    groups = orders.get(scene_name, [])
    if not groups:
        raise ValueError(f"No landmark order for {scene_name}")

    events = read_log(log_path)
    trials = []
    stimulus_count = 0
    landmark_count = 0
    response_count = 0
    current_stimulus = None
    current_landmarks = []
    active_landmark = None
    stimulus_end = None
    landmark_end = None
    previous_response_end = None
    slider_start = None
    matched_stimulus_ends = set()
    matched_landmark_ends = set()

    for i, row in enumerate(events):
        event = row["event"]

        # Identify the next stimulus block using the reference order.
        if event == "Stimuli":
            if slider_start is not None or active_landmark is not None:
                raise ValueError(f"Incomplete landmark response before Stimuli at line {row['line_no']}")

            # Validate the completed stimulus block, including empty groups.
            if current_stimulus is not None:
                if landmark_count != len(current_landmarks):
                    raise ValueError(
                        f"Landmark count mismatch for {current_stimulus}: "
                        f"expected {len(current_landmarks)}, found {landmark_count}"
                    )

            if stimulus_count >= len(groups):
                raise ValueError(f"More Stimuli events than indexed images at line {row['line_no']}")

            if stimulus_end is not None and row["timestamp"] < stimulus_end:
                raise ValueError(f"Overlapping stimulus intervals at line {row['line_no']}")
            if previous_response_end is not None and row["timestamp"] < previous_response_end:
                raise ValueError(f"Stimulus starts before previous response ends at line {row['line_no']}")

            # Validate the stimulus onset and offset pair.
            stimulus_end = validate_event_pair(events, i, "Stimuli")
            matched_stimulus_ends.add(i + 1)

            # Recover the original stimulus and landmark presentation order.
            image, current_landmarks = groups[stimulus_count]
            current_stimulus = f"{scene_name}/CAM_FRONT/{image}"

            stimulus_count += 1
            landmark_count = 0
            active_landmark = None
            landmark_end = None
            slider_start = None
            continue

        # Reject unmatched stimulus offset events.
        if event == "Stimuli END":
            if i not in matched_stimulus_ends:
                raise ValueError(f"Unmatched Stimuli END at line {row['line_no']}")
            continue

        # Identify the next landmark within the current stimulus block.
        if event == "Landmark":
            if current_stimulus is None:
                raise ValueError(f"Landmark without Stimuli at line {row['line_no']}")
            if active_landmark is not None or slider_start is not None:
                raise ValueError(f"Previous landmark response incomplete at line {row['line_no']}")
            if landmark_count >= len(current_landmarks):
                raise ValueError(f"More Landmark events than indexed files at line {row['line_no']}")
            if row["timestamp"] < stimulus_end:
                raise ValueError(f"Landmark starts before stimulus offset at line {row['line_no']}")
            if previous_response_end is not None and row["timestamp"] < previous_response_end:
                raise ValueError(f"Landmark starts before previous response ends at line {row['line_no']}")

            # Validate the landmark onset and offset pair.
            landmark_end = validate_event_pair(events, i, "Landmark")
            matched_landmark_ends.add(i + 1)

            # Recover the indexed landmark name without sorting.
            name = current_landmarks[landmark_count]
            active_landmark = landmark_name(scene_name, name, landmarks)
            landmark_count += 1
            continue

        # Reject unmatched landmark offset events.
        if event == "Landmark END":
            if i not in matched_landmark_ends:
                raise ValueError(f"Unmatched Landmark END at line {row['line_no']}")
            continue

        # Identify the beginning of the landmark response.
        if event == "Slider":
            if current_stimulus is None or active_landmark is None:
                raise ValueError(f"Slider without an indexed landmark at line {row['line_no']}")
            if slider_start is not None:
                raise ValueError(f"Repeated Slider event at line {row['line_no']}")
            if landmark_end is None or row["timestamp"] < landmark_end:
                raise ValueError(f"Slider starts before landmark offset at line {row['line_no']}")

            slider_start = row["timestamp"]
            continue

        # Extract the original participant response.
        if event == "Slider END" or event.startswith("Slider END "):
            response_count += 1
            if slider_start is None:
                raise ValueError(f"Slider END without Slider at line {row['line_no']}")
            if i == 0 or events[i - 1]["event"] != "Slider":
                raise ValueError(f"Missing Slider immediately before response at line {row['line_no']}")
            if current_stimulus is None or active_landmark is None:
                raise ValueError(f"Response without an indexed landmark at line {row['line_no']}")
            if row["timestamp"] < slider_start:
                raise ValueError(f"Negative response time at line {row['line_no']}")

            # Use the same response extraction rule as stimulus-log processing.
            value = row["value"] if row["value"] != "None" else event[len("Slider END"):].strip()
            if not value:
                raise ValueError(f"Missing landmark response at line {row['line_no']}")

            response = parse_response(value, row["line_no"])

            # Calculate response time in seconds.
            rt = float(row["timestamp"] - slider_start)

            # Preserve the original behavioural CSV naming convention.
            trials.append({
                "subject_id": subject_id,
                "scene_name": scene_name,
                "stimulus_name": Path(current_stimulus).name,
                "landmark_name": Path(active_landmark).name,
                "response": response,
                "rt": rt
            })

            # Reset the landmark response state.
            previous_response_end = row["timestamp"]
            active_landmark = None
            landmark_end = None
            slider_start = None
            continue

    # Validate the final stimulus block and response state.
    if slider_start is not None or active_landmark is not None:
        raise ValueError("Incomplete landmark response at the end of the experimental log")

    if stimulus_count != len(groups):
        raise ValueError(
            f"Stimulus count mismatch: expected {len(groups)}, found {stimulus_count}"
        )

    if landmark_count != len(current_landmarks):
        raise ValueError(
            f"Final landmark count mismatch: expected {len(current_landmarks)}, "
            f"found {landmark_count}"
        )

    # Validate the total number of expected landmark responses.
    expected_landmarks = sum(len(names) for _, names in groups)
    if len(trials) != expected_landmarks:
        raise ValueError(
            f"Landmark response count mismatch: expected {expected_landmarks}, "
            f"found {len(trials)}"
        )
    if response_count != len(trials):
        raise ValueError(
            f"Slider response count mismatch: {response_count} responses "
            f"for {len(trials)} trials"
        )
    if not trials:
        raise ValueError("No valid landmark responses found")

    # Reject repeated landmark responses within a participant-by-scene record.
    trial_keys = [
        (row["subject_id"], row["scene_name"], row["landmark_name"])
        for row in trials
    ]
    if len(trial_keys) != len(set(trial_keys)):
        raise ValueError("Duplicate landmark responses found")

    return trials

# ============================================================
# 7. Trial-level CSV output
# ============================================================


def save_trials(trials):
    """Save original landmark responses and response times."""
    subject_id = trials[0]["subject_id"]
    scene_name = trials[0]["scene_name"]
    out_path = OUT_DIR / f"{subject_id}_{scene_name}.csv"

    with out_path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=TRIAL_FIELDS)
        writer.writeheader()
        writer.writerows(trials)

    return out_path

# ============================================================
# 8. Scene-by-landmark behavioural summary
# ============================================================


def summarize_behaviour(csv_files):
    """Calculate scene-by-landmark statistics across participants."""
    dfs = []
    for csv_path in sorted(csv_files):
        df = pd.read_csv(csv_path)
        missing = set(TRIAL_FIELDS) - set(df.columns)
        if missing:
            raise ValueError(f"Missing columns in {csv_path.name}: {sorted(missing)}")
        if df.empty:
            raise ValueError(f"Empty trial-level file: {csv_path.name}")

        if df["subject_id"].nunique() != 1 or df["scene_name"].nunique() != 1:
            raise ValueError(f"Inconsistent subject or scene identifiers: {csv_path.name}")

        dfs.append(df[TRIAL_FIELDS].copy())

    if not dfs:
        raise ValueError("No trial-level behavioural data available")

    all_df = pd.concat(dfs, ignore_index=True)

    # Validate numerical responses and response times.
    for col in ["response", "rt"]:
        all_df[col] = pd.to_numeric(all_df[col], errors="coerce")

    numeric_valid = np.isfinite(
        all_df[["response", "rt"]].to_numpy(dtype=float)
    ).all(axis=1)

    if not numeric_valid.all():
        raise ValueError("Missing or non-finite behavioural values found")
    if all_df["rt"].lt(0).any():
        raise ValueError("Negative response times found")
    if all_df[["subject_id", "scene_name", "landmark_name"]].isna().any().any():
        raise ValueError("Missing participant, scene or landmark identifiers found")

    # Reject duplicate participant-by-scene-by-landmark records.
    duplicate_cols = ["subject_id", "scene_name", "landmark_name"]
    duplicates = all_df.duplicated(subset=duplicate_cols, keep=False)

    if duplicates.any():
        examples = all_df.loc[duplicates, duplicate_cols].drop_duplicates()
        raise ValueError(
            "Duplicate participant-by-scene-by-landmark records found:\n"
            + examples.head(10).to_string(index=False)
        )

    # Preserve the original scene-by-landmark aggregation.
    out_df = (
        all_df
        .groupby(["scene_name", "landmark_name"], as_index=False)
        .agg(
            mean_response=("response", "mean"),
            std_response=("response", "std"),
            mean_rt=("rt", "mean"),
            std_rt=("rt", "std"),
            n_subjects=("subject_id", "nunique")
        )
        .sort_values(["scene_name", "landmark_name"], kind="mergesort")
    )

    out_df = out_df[SUMMARY_FIELDS]
    out_df.to_csv(SUMMARY_PATH, index=False, encoding="utf-8-sig")

    print(f"[OK] Summary: {SUMMARY_PATH.relative_to(PROJECT_ROOT)}")
    print(f"[INFO] Scene-by-landmark records: {len(out_df)}")
    print(f"[INFO] Summarized scenes: {out_df['scene_name'].nunique()}")
    print(f"[INFO] Summarized participants: {all_df['subject_id'].nunique()}")
    print(f"[INFO] Summarized landmark responses: {len(all_df)}")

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
        raise FileNotFoundError("No Task 5 experimental logs found")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    generated_files = []
    failed_files = []
    total_trials = 0
    processed_ids = set()

    print("=" * 60)
    print("Task 5: Landmark identification behavioural data processing")
    print(f"Input: {LOG_ROOT.relative_to(PROJECT_ROOT)}")
    print(f"Order CSV: {ORDER_CSV.relative_to(PROJECT_ROOT)}")
    print(f"Stimuli: {STIMULI_ROOT.relative_to(PROJECT_ROOT)}")
    print(f"Output: {OUT_DIR.relative_to(PROJECT_ROOT)}")
    print(f"Number of experimental logs: {len(log_files)}")
    print("=" * 60)

    orders = load_landmark_orders()
    landmarks = index_landmark_materials()
    print("=" * 60)

    for log_path in log_files:
        try:
            trials = extract_trials(log_path, orders, landmarks)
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
    print(f"Total landmark responses: {total_trials}")

    if failed_files:
        raise RuntimeError("Log validation failed. Resolve the reported errors before generating the summary.")
    if not generated_files:
        raise RuntimeError("No trial-level behavioural data generated")

    summarize_behaviour(generated_files)
    print("[DONE] Task 5 behavioural data processing completed.")

if __name__ == "__main__":
    main()