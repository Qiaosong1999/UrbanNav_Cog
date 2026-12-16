# -*- coding: utf-8 -*-
"""
Task 4: Direction estimation behavioural data processing.
Extract trial-level behavioural data from raw experimental logs and
calculate subject-by-scene behavioural performance summaries.

Input:
    UrbanNav_Cog/timestamp/log/p*_scene-*_task4_time_log.txt
    code/behavior_validation/navigation_performance/nuscenes_ego_pose.csv
Output:
    data/behavior_validation/navigation_performance/task4/{subject_id}_{scene_name}.csv
    data/behavior_validation/navigation_performance/task4_summary.csv

Ground-truth direction is calculated from the local heading at the
first stimulus and the displacement vector from the first stimulus
to the second stimulus. Angles are measured clockwise from the local
heading, with 0 degrees corresponding to the forward direction.
Estimation performance is measured using absolute circular error.
Directions and errors are measured in degrees, and response times
are measured in seconds.

All documented paths are relative to the repository root.
"""

from pathlib import Path
from decimal import Decimal, InvalidOperation
import re
import csv
import math
import pandas as pd
import numpy as np

# ============================================================
# 1. Paths and configuration
# ============================================================
# Resolve paths from the script location, independent of the working directory.
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[2]
LOG_ROOT = PROJECT_ROOT / "UrbanNav_Cog" / "timestamp" / "log"
METADATA_CSV = SCRIPT_DIR / "nuscenes_ego_pose.csv"
RESULT_ROOT = PROJECT_ROOT / "data" / "behavior_validation" / "navigation_performance"
OUT_DIR = RESULT_ROOT / "task4"
SUMMARY_PATH = RESULT_ROOT / "task4_summary.csv"

K = 1

# ============================================================
# 2. Regular expressions and output fields
# ============================================================
FILENAME = re.compile(r"(p\d{2})_(scene-\d{4})_task4_time_log\.txt", re.I)
FRONT = re.compile(r"(scene-\d{4})/CAM_FRONT/+(\d+\.jpg)$", re.I)
TRIAL_FIELDS = [
    "subject_id", "scene_name", "stim1", "stim2",
    "response", "gt", "abs_diff", "rt"
]
SUMMARY_FIELDS = [
    "subject_id", "scene_name", "n_trials", "mean_abs_diff", "mean_rt"
]
METADATA_FIELDS = [
    "scenenames", "frame_id", "frame_index",
    "camera", "translations_x", "translations_y"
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
    """Parse the original numerical direction estimate."""
    try:
        response = Decimal(value)
        if not response.is_finite():
            raise ValueError("Non-finite response")
        response = float(response)
        if not math.isfinite(response):
            raise ValueError("Non-finite response")
    except (InvalidOperation, ValueError, OverflowError) as exc:
        raise ValueError(f"Invalid direction estimate at line {line_no}: {value}") from exc
    return response


def safe_mean(values):
    """Calculate the mean of finite numerical values."""
    values = pd.to_numeric(values, errors="coerce")
    values = values.replace([np.inf, -np.inf], np.nan).dropna()
    return float(values.mean()) if len(values) else np.nan

# ============================================================
# 4. Load frame-level ego positions
# ============================================================


def build_scene_frame_xy(csv_path):
    """Build a scene-by-frame lookup of CAM_FRONT ego positions."""
    if not csv_path.is_file():
        raise FileNotFoundError(f"Metadata file not found: {csv_path}")
    df = pd.read_csv(csv_path)
    missing = set(METADATA_FIELDS) - set(df.columns)
    if missing:
        raise ValueError(f"Missing metadata columns: {sorted(missing)}")

    # Select CAM_FRONT records for direction estimation.
    camera_mask = df["camera"].astype("string").str.strip().str.upper().eq("CAM_FRONT")
    df = df.loc[camera_mask.fillna(False), METADATA_FIELDS].copy()

    # Exclude metadata records without assigned stimulus frame indices.
    frame_keys = df["frame_index"].astype("string").str.strip()
    valid_keys = frame_keys.notna() & frame_keys.ne("").fillna(False)
    df = df.loc[valid_keys].copy()
    if df.empty:
        raise ValueError("No CAM_FRONT metadata with valid stimulus frame indices found")

    scene_frame_xy = {}
    duplicate_count = 0

    for row in df.itertuples(index=False):
        scene = str(row.scenenames).strip().lower()

        # Validate the correspondence between scene, frame ID and stimulus path.
        stimulus = front_name(str(row.frame_index))
        stimulus_scene = stimulus.split("/")[0]
        stimulus_frame = extract_frame_id(stimulus)

        try:
            frame_value = Decimal(str(row.frame_id))
            if not frame_value.is_finite() or frame_value != frame_value.to_integral_value():
                raise ValueError("Invalid frame ID")
            frame_id = int(frame_value)
        except (InvalidOperation, ValueError, OverflowError) as exc:
            raise ValueError(f"Invalid frame ID for {stimulus}: {row.frame_id}") from exc

        if stimulus_scene != scene or stimulus_frame != frame_id:
            raise ValueError(f"Inconsistent metadata identifiers: {stimulus}")

        # Retain the original planar ego-position coordinates.
        try:
            x = float(row.translations_x)
            y = float(row.translations_y)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid ego-position coordinates: {stimulus}") from exc

        if not math.isfinite(x) or not math.isfinite(y):
            raise ValueError(f"Non-finite ego-position coordinates: {stimulus}")

        # Reject ambiguous coordinates for the same scene and frame.
        frame_map = scene_frame_xy.setdefault(scene, {})
        if frame_id in frame_map:
            if frame_map[frame_id] != (x, y):
                raise ValueError(f"Conflicting ego-position coordinates: {stimulus}")
            duplicate_count += 1
            continue

        frame_map[frame_id] = (x, y)

    total_frames = sum(len(frame_map) for frame_map in scene_frame_xy.values())
    print(f"[INFO] Metadata scenes: {len(scene_frame_xy)}")
    print(f"[INFO] Metadata CAM_FRONT frames: {total_frames}")
    print(f"[INFO] Identical duplicate records: {duplicate_count}")
    print(f"[INFO] Heading window: K={K}")
    return scene_frame_xy

# ============================================================
# 5. Ground-truth direction and absolute circular error
# ============================================================


def compute_heading(scene_xy, frame_id, k):
    """Calculate the local heading vector at the first stimulus."""
    p_i = scene_xy.get(frame_id)
    if p_i is None:
        return None

    x_i, y_i = p_i
    p_plus = scene_xy.get(frame_id + k)
    p_minus = scene_xy.get(frame_id - k)

    # Use a central difference when both neighbouring frames exist.
    if p_plus is not None and p_minus is not None:
        hx = p_plus[0] - p_minus[0]
        hy = p_plus[1] - p_minus[1]

    # Use a forward difference at the beginning of a route.
    elif p_plus is not None:
        hx = p_plus[0] - x_i
        hy = p_plus[1] - y_i

    # Use a backward difference at the end of a route.
    elif p_minus is not None:
        hx = x_i - p_minus[0]
        hy = y_i - p_minus[1]

    else:
        return None

    if hx == 0 and hy == 0:
        return None
    return hx, hy


def angle_signed_deg(hx, hy, vx, vy):
    """Calculate the signed angle in degrees, with counterclockwise positive."""
    cross = hx * vy - hy * vx
    dot = hx * vx + hy * vy
    if cross == 0 and dot == 0:
        return None
    return math.degrees(math.atan2(cross, dot))


def compute_gt_deg(scene_frame_xy, stim1, stim2, k):
    """Calculate the clockwise target direction relative to the local heading."""
    scene1 = stim1.split("/")[0]
    scene2 = stim2.split("/")[0]
    if scene1 != scene2:
        raise ValueError(f"Stimulus scene mismatch: {stim1}, {stim2}")

    scene_xy = scene_frame_xy.get(scene1)
    if scene_xy is None:
        raise ValueError(f"Missing scene metadata: {scene1}")

    frame1 = extract_frame_id(stim1)
    frame2 = extract_frame_id(stim2)
    p1 = scene_xy.get(frame1)
    p2 = scene_xy.get(frame2)

    if p1 is None:
        raise ValueError(f"Missing ego-position metadata: {stim1}")
    if p2 is None:
        raise ValueError(f"Missing ego-position metadata: {stim2}")

    # Calculate the local heading at the first stimulus.
    heading = compute_heading(scene_xy, frame1, k)
    if heading is None:
        raise ValueError(f"Cannot calculate local heading: {stim1}")
    hx, hy = heading

    # Calculate the target displacement from the first to the second stimulus.
    vx = p2[0] - p1[0]
    vy = p2[1] - p1[1]
    if vx == 0 and vy == 0:
        raise ValueError(f"Zero target displacement: {stim1}, {stim2}")

    # Calculate the signed angle between heading and target vectors.
    signed = angle_signed_deg(hx, hy, vx, vy)
    if signed is None:
        raise ValueError(f"Undefined target direction: {stim1}, {stim2}")

    # Convert counterclockwise angles to clockwise angles in [0, 360).
    gt = (-signed) % 360.0
    return gt


def circular_error_deg(response, gt):
    """Calculate absolute circular error in degrees within [0, 180]."""
    diff = abs(response - gt) % 360.0
    return min(diff, 360.0 - diff)

# ============================================================
# 6. Trial-level behavioural data extraction
# ============================================================


def extract_trials(log_path, scene_frame_xy):
    """Extract direction estimation trials in their original presentation order."""
    match = FILENAME.fullmatch(log_path.name)
    if not match:
        raise ValueError(f"Invalid log filename: {log_path.name}")
    subject_id = match[1].lower()
    scene_name = match[2].lower()
    events = read_log(log_path)
    trials = []
    stimuli = []
    pointer_start = None
    stimulus_count = 0
    pointer_count = 0
    matched_stimulus_ends = set()

    for i, row in enumerate(events):
        event = row["event"]

        # Identify stimulus images using the standard stimulus-log rules.
        if event == "Stimuli" or (event.startswith("Stimuli ") and event != "Stimuli END"):
            if pointer_start is not None:
                raise ValueError(f"Stimulus presented during an active pointer response at line {row['line_no']}")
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

        # Identify the beginning of the direction estimation response.
        if event == "Pointer":
            if pointer_start is not None:
                raise ValueError(f"Repeated Pointer event at line {row['line_no']}")
            if len(stimuli) != 2:
                raise ValueError(f"Expected two stimuli before Pointer at line {row['line_no']}, found {len(stimuli)}")
            if stimuli[1]["start"] < stimuli[0]["end"]:
                raise ValueError(f"Overlapping stimulus intervals at line {row['line_no']}")
            if row["timestamp"] < stimuli[1]["end"]:
                raise ValueError(f"Pointer starts before stimulus offset at line {row['line_no']}")
            pointer_start = row["timestamp"]
            continue

        # Extract the original participant direction estimate.
        if event == "Pointer END" or event.startswith("Pointer END "):
            pointer_count += 1
            if pointer_start is None:
                raise ValueError(f"Pointer END without Pointer at line {row['line_no']}")
            if i == 0 or events[i - 1]["event"] != "Pointer":
                raise ValueError(f"Missing Pointer immediately before response at line {row['line_no']}")
            if len(stimuli) != 2:
                raise ValueError(f"Invalid stimulus count at line {row['line_no']}")
            if row["timestamp"] < pointer_start:
                raise ValueError(f"Negative response time at line {row['line_no']}")

            # Use the same response extraction rule as stimulus-log processing.
            value = event[len("Pointer END"):].strip() or row["value"]
            if not value or value == "None":
                raise ValueError(f"Missing direction estimate at line {row['line_no']}")
            response = parse_response(value, row["line_no"])

            # Preserve stimulus presentation order.
            stim1 = stimuli[0]["name"]
            stim2 = stimuli[1]["name"]

            # Calculate the ground-truth direction in degrees.
            gt = compute_gt_deg(scene_frame_xy, stim1, stim2, K)

            # Calculate absolute circular error in degrees.
            abs_diff = circular_error_deg(response, gt)

            # Calculate response time in seconds.
            rt = float(row["timestamp"] - pointer_start)

            # Retain the original estimate and ground-truth direction.
            trials.append({
                "subject_id": subject_id,
                "scene_name": scene_name,
                "stim1": stim1,
                "stim2": stim2,
                "response": response,
                "gt": gt,
                "abs_diff": abs_diff,
                "rt": rt
            })

            # Reset the trial state.
            stimuli = []
            pointer_start = None
            continue

    # Validate trial completeness and stimulus-response correspondence.
    if stimuli or pointer_start is not None:
        raise ValueError("Incomplete trial at the end of the experimental log")
    if not trials:
        raise ValueError("No valid direction estimation trials found")
    if stimulus_count != 2 * len(trials):
        raise ValueError(f"Stimulus count mismatch: {stimulus_count} stimuli for {len(trials)} trials")
    if pointer_count != len(trials):
        raise ValueError(f"Response count mismatch: {pointer_count} responses for {len(trials)} trials")
    return trials

# ============================================================
# 7. Trial-level CSV output
# ============================================================


def save_trials(trials):
    """Save original direction estimates, ground truth, errors and response times."""
    subject_id = trials[0]["subject_id"]
    scene_name = trials[0]["scene_name"]
    out_path = OUT_DIR / f"{subject_id}_{scene_name}.csv"
    with out_path.open("w", encoding="utf-8", newline="") as file:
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

        subject_id = df["subject_id"].iloc[0]
        scene_name = df["scene_name"].iloc[0]
        if df["subject_id"].nunique() != 1 or df["scene_name"].nunique() != 1:
            raise ValueError(f"Inconsistent subject or scene identifiers: {csv_path.name}")

        # Calculate mean absolute circular error and mean response time.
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
# 9. Main processing
# ============================================================


def main():
    if not LOG_ROOT.is_dir():
        raise FileNotFoundError(f"Log directory not found: {LOG_ROOT.relative_to(PROJECT_ROOT)}")
    if not isinstance(K, int) or K < 1:
        raise ValueError("K must be a positive integer")

    log_files = sorted(
        path for path in LOG_ROOT.iterdir()
        if path.is_file() and FILENAME.fullmatch(path.name)
    )
    if not log_files:
        raise FileNotFoundError("No Task 4 experimental logs found")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    generated_files = []
    failed_files = []
    total_trials = 0
    processed_ids = set()

    print("=" * 60)
    print("Task 4: Direction estimation behavioural data processing")
    print(f"Input: {LOG_ROOT.relative_to(PROJECT_ROOT)}")
    print(f"Metadata: {METADATA_CSV.relative_to(PROJECT_ROOT)}")
    print(f"Output: {OUT_DIR.relative_to(PROJECT_ROOT)}")
    print(f"Number of experimental logs: {len(log_files)}")
    print("=" * 60)

    scene_frame_xy = build_scene_frame_xy(METADATA_CSV)
    print("=" * 60)

    for log_path in log_files:
        try:
            trials = extract_trials(log_path, scene_frame_xy)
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
    print("[DONE] Task 4 behavioural data processing completed.")

if __name__ == "__main__":
    main()