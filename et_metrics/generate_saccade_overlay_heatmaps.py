# -*- coding: utf-8 -*-
"""
Generate combined saccade overlay heatmaps for a single navigation task.

The script builds two heatmaps from saccade records:
1. Point-based heatmap (start/end points)
2. Path-based heatmap (saccade trajectories)

The two maps are combined and overlayed on the corresponding stimulus image.

Input
-----
UrbanNav_Cog/preprocessed_et/<task>/saccade/
    scene-xxxx/
        1.txt
        2.txt
        ...

Stimulus images:
UrbanNav_Cog/stimuli/landmark/scene-xxxx/CAM_FRONT/*.jpg

Output
------
results/saccade_overlay_heatmaps/<task>/
    <scene>_<stimulus_id>.jpg
"""

from pathlib import Path
import re
import cv2
import numpy as np
import pandas as pd


TASK_NAME = "task1"

SACCADE_ROOT = Path("UrbanNav_Cog") / "preprocessed_et" / TASK_NAME / "saccade"
IMAGE_ROOT = Path("UrbanNav_Cog") / "stimuli" / "stimuli"
OUTPUT_DIR = Path("results") / "saccade_overlay_heatmaps" / TASK_NAME

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SIGMA = 20
LINE_THICKNESS = 5

POINT_WEIGHT_MODE = "uniform"
PATH_WEIGHT_MODE = "amplitude"

OVERLAY_ALPHA_IMAGE = 0.65
OVERLAY_ALPHA_HEATMAP = 0.35
COLORMAP = cv2.COLORMAP_JET

MIN_DURATION_MS = 1.0
MIN_DISPLACEMENT = 0.0

REQUIRED_COLUMNS = [
    "Start Loc.X",
    "Start Loc.Y",
    "End Loc.X",
    "End Loc.Y",
    "stimuli",
    "subject_id",
]

OPTIONAL_COLUMNS = ["Duration", "Amplitude", "Average Speed"]


def normalize01(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    x = x.astype(np.float32)
    mn, mx = float(np.min(x)), float(np.max(x))
    return (x - mn) / (mx - mn + eps)


def read_saccade_file(path: Path):
    try:
        return pd.read_csv(path, sep="\t", engine="python")
    except Exception:
        return None


def get_weight(row, mode: str):
    if mode == "duration":
        v = row.get("Duration", np.nan)
        return float(v) if not pd.isna(v) else 1.0
    if mode == "amplitude":
        v = row.get("Amplitude", np.nan)
        return float(v) if not pd.isna(v) else 1.0
    if mode == "avg_speed":
        v = row.get("Average Speed", np.nan)
        return float(v) if not pd.isna(v) else 1.0
    return 1.0


def load_image(stimuli: str):
    rel = Path(str(stimuli).replace("\\", "/"))
    img_path = IMAGE_ROOT / rel
    if img_path.exists():
        return cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    return None


def clean_dataframe(df: pd.DataFrame):
    for c in REQUIRED_COLUMNS:
        if c not in df.columns:
            return pd.DataFrame()

    numeric_cols = ["Start Loc.X", "Start Loc.Y", "End Loc.X", "End Loc.Y"]
    numeric_cols += [c for c in OPTIONAL_COLUMNS if c in df.columns]

    for c in numeric_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df = df.dropna(subset=REQUIRED_COLUMNS)

    if "Duration" in df.columns:
        df = df[(df["Duration"].isna()) | (df["Duration"] >= MIN_DURATION_MS)]

    if MIN_DISPLACEMENT > 0:
        dx = df["End Loc.X"] - df["Start Loc.X"]
        dy = df["End Loc.Y"] - df["Start Loc.Y"]
        disp = np.sqrt(dx * dx + dy * dy)
        df = df[disp >= MIN_DISPLACEMENT]

    return df


def build_point_heatmap(df, W, H):
    canvas = np.zeros((H, W), dtype=np.float32)

    for _, r in df.iterrows():
        w = get_weight(r, POINT_WEIGHT_MODE)
        pts = [(r["Start Loc.X"], r["Start Loc.Y"]), (r["End Loc.X"], r["End Loc.Y"])]

        for x, y in pts:
            xi, yi = int(round(x)), int(round(y))
            if 0 <= xi < W and 0 <= yi < H:
                canvas[yi, xi] += w

    canvas = cv2.GaussianBlur(canvas, (0, 0), sigmaX=SIGMA, sigmaY=SIGMA)
    return normalize01(canvas)


def build_path_heatmap(df, W, H):
    canvas = np.zeros((H, W), dtype=np.float32)

    for _, r in df.iterrows():
        w = get_weight(r, PATH_WEIGHT_MODE)

        x1, y1 = int(round(r["Start Loc.X"])), int(round(r["Start Loc.Y"]))
        x2, y2 = int(round(r["End Loc.X"])), int(round(r["End Loc.Y"]))

        if not (0 <= x1 < W and 0 <= y1 < H and 0 <= x2 < W and 0 <= y2 < H):
            continue

        tmp = np.zeros((H, W), dtype=np.float32)

        cv2.line(
            tmp,
            (x1, y1),
            (x2, y2),
            color=float(w),
            thickness=LINE_THICKNESS,
            lineType=cv2.LINE_AA,
        )

        canvas += tmp

    canvas = cv2.GaussianBlur(canvas, (0, 0), sigmaX=SIGMA, sigmaY=SIGMA)
    return normalize01(canvas)


def overlay(img, heat):
    heat_u8 = (np.clip(heat, 0, 1) * 255).astype(np.uint8)
    heat_color = cv2.applyColorMap(heat_u8, COLORMAP)

    return cv2.addWeighted(
        img,
        OVERLAY_ALPHA_IMAGE,
        heat_color,
        OVERLAY_ALPHA_HEATMAP,
        0,
    )


def safe_name(stimuli: str):
    s = str(stimuli).replace("\\", "/")
    parts = s.split("/")

    if len(parts) >= 3:
        scene, cam, fname = parts[-3], parts[-2], parts[-1]
        stem = Path(fname).stem
        return f"{scene}__{cam}__{stem}"

    return re.sub(r"[^0-9a-zA-Z_\-]+", "_", Path(s).stem)


def main():

    scenes = [p for p in sorted(SACCADE_ROOT.iterdir()) if p.is_dir()]

    for scene_dir in scenes:

        txt_files = sorted(scene_dir.glob("*.txt"))

        for txt_path in txt_files:

            df = read_saccade_file(txt_path)
            if df is None or df.empty:
                continue

            df = clean_dataframe(df)
            if df.empty:
                continue

            stimuli = str(df["stimuli"].iloc[0])

            img = load_image(stimuli)
            if img is None:
                continue

            H, W = img.shape[:2]

            point = build_point_heatmap(df, W, H)
            path = build_path_heatmap(df, W, H)

            comb = normalize01(0.5 * point + 0.5 * path)

            out = overlay(img, comb)

            base = safe_name(stimuli)
            out_path = OUTPUT_DIR / f"{base}.jpg"

            cv2.imwrite(str(out_path), out)

            print(f"[Saved] {out_path}")


if __name__ == "__main__":
    main()