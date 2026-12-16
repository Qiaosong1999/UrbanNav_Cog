# -*- coding: utf-8 -*-
"""Match Task 1 fixation and saccade metrics to nuScenes coordinates and plot spatial distributions."""

from pathlib import Path
from collections import defaultdict
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image

# ============================================================
# 1. Paths and configuration
# ============================================================
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = Path(__file__).resolve().parents[3]
METADATA_CSV = SCRIPT_DIR / "map" / "nuscenes_frame_metadata.csv"
INPUT_ROOT = PROJECT_ROOT / "data" / "et_validation" / "metrics_extraction"
MAP_ROOT = SCRIPT_DIR / "map"
RESULT_ROOT = PROJECT_ROOT / "data" / "et_validation" / "spatiotemporal_distribution" / "spatial_distribution"
FIGURE_ROOT = PROJECT_ROOT / "figure" / "et_validation" / "spatiotemporal_distribution" / "spatial_distribution"
TASK_LIST = ["task1"]
METRICS = {"fixation": ["MFD_ms", "FSD", "MPS"], "saccade": ["MSD_ms", "MSA", "MSS"]}
LOCATIONS = ["boston-seaport"]
INPUT_CSV = {(task, kind): INPUT_ROOT / f"{kind}_metrics" / task / f"{kind}_metrics_image_level.csv" for task in TASK_LIST for kind in METRICS}
RESULT_DIRS = {task: RESULT_ROOT / task for task in TASK_LIST}
FIGURE_DIRS = {task: FIGURE_ROOT / task for task in TASK_LIST}
OUT_CSV = {(task, kind): RESULT_DIRS[task] / f"{kind}_with_translation_latlon.csv" for task in TASK_LIST for kind in METRICS}
BASE_MAP_PATHS = {loc: MAP_ROOT / f"{loc}.png" for loc in LOCATIONS}
OUT_PNG = {(task, loc, metric): FIGURE_DIRS[task] / f"{loc}_{metric}.png" for task in TASK_LIST for loc in LOCATIONS for metrics in METRICS.values() for metric in metrics}

# ============================================================
# 2. Column and coordinate configuration
# ============================================================
ALL_FRAME_COL = "frame_index"
ALL_X_COL = "translations_x"
ALL_Y_COL = "translations_y"
ALL_LOC_COL = "locations"
ALL_SCENE_COL = "scenenames"
ALL_ORIG_IDX_COL = "Unnamed: 0"
IMAGE_KEY_COLS = ["image", "stimuli"]
ROUTE_COL = "scenenames"
FRAME_COL = "frame_key"
LATLON_ANCHOR = {
    "boston-seaport": (42.336849169438615, -71.05785369873047),
    "singapore-onenorth": (1.2882100868743724, 103.78475189208984),
    "singapore-hollandvillage": (1.2993652317780957, 103.78217697143555),
    "singapore-queenstown": (1.2782562240223188, 103.76741409301758),
}
EARTH_RADIUS = 6378137.0
SPATIAL_COLS = ["match_found", "match_mode", "match_count", "all_row_index", "all_orig_index", ALL_X_COL, ALL_Y_COL, ALL_LOC_COL, ALL_SCENE_COL, "lat", "lon"]

# ============================================================
# 3. Smoothing and plotting configuration
# ============================================================
K = 11
USE_GLOBAL_NORM = False
ROUTE_CLIP_PERCENTILE = (0, 100)
POINT_SIZE = 25
BLACK_THRESHOLD = 40
BLACK_REPLACEMENT = (210, 210, 210)
CMAP_NAME = "plasma"
FIG_SIZE = (10, 10)
DPI = 300

# ============================================================
# 4. Load metadata and match eye-tracking records
# ============================================================
def norm_path_keep_ext(value):
    return "" if pd.isna(value) else str(value).replace("\\", "/").strip()

def norm_path_no_ext(value):
    return re.sub(r"\.(jpg|png|jpeg)$", "", norm_path_keep_ext(value), flags=re.IGNORECASE)

def check_columns(df, required, path):
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing columns {missing}: {path}")

def load_metadata(csv_path):
    df = pd.read_csv(csv_path)
    check_columns(df, [ALL_FRAME_COL, ALL_X_COL, ALL_Y_COL, ALL_LOC_COL, ALL_SCENE_COL], csv_path)
    for col in [ALL_X_COL, ALL_Y_COL]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    lut_ext, lut_noext = defaultdict(list), defaultdict(list)
    for idx, value in enumerate(df[ALL_FRAME_COL]):
        key = norm_path_keep_ext(value)
        if key:
            lut_ext[key].append(idx)
            lut_noext[norm_path_no_ext(key)].append(idx)
    return df, lut_ext, lut_noext

def xy_to_latlon_vec(x, y, lat0, lon0):
    lat = lat0 + np.rad2deg(y / EARTH_RADIUS)
    lon = lon0 + np.rad2deg(x / (EARTH_RADIUS * np.cos(np.deg2rad(lat0))))
    return lat, lon

def match_et_data(csv_path, metrics, metadata, lut_ext, lut_noext):
    df = pd.read_csv(csv_path)
    check_columns(df, metrics, csv_path)
    key_col = next((col for col in IMAGE_KEY_COLS if col in df.columns), None)
    if key_col is None:
        raise ValueError(f"Missing image key column (image or stimuli): {csv_path}")
    rows = []
    for value in df[key_col]:
        key = norm_path_keep_ext(value)
        candidates = lut_ext.get(key, [])
        mode = "ext"
        if not candidates:
            candidates = lut_noext.get(norm_path_no_ext(key), [])
            mode = "noext"
        record = {col: np.nan for col in SPATIAL_COLS}
        record.update({"match_found": 0, "match_mode": "unmatched", "match_count": len(candidates)})
        if candidates:
            matches = metadata.iloc[candidates]
            # Do not assign ambiguous coordinates to an image.
            if len(matches[[ALL_X_COL, ALL_Y_COL, ALL_LOC_COL, ALL_SCENE_COL]].drop_duplicates()) > 1:
                record["match_mode"] = "ambiguous"
            else:
                idx = candidates[0]
                a = metadata.iloc[idx]
                record.update({"match_found": 1, "match_mode": mode, "all_row_index": idx, "all_orig_index": a.get(ALL_ORIG_IDX_COL, np.nan), ALL_X_COL: a[ALL_X_COL], ALL_Y_COL: a[ALL_Y_COL], ALL_LOC_COL: a[ALL_LOC_COL], ALL_SCENE_COL: a[ALL_SCENE_COL]})
        rows.append(record)
    # Retain original metrics even when a spatial match is unavailable.
    out = df.copy()
    out[FRAME_COL] = df[key_col].map(norm_path_keep_ext)
    if "MFD_ms" in metrics:
        out["fixation_key"] = out[FRAME_COL]
    out = pd.concat([out, pd.DataFrame(rows, columns=SPATIAL_COLS)], axis=1)
    valid = out["match_found"].eq(1) & np.isfinite(pd.to_numeric(out[ALL_X_COL], errors="coerce")) & np.isfinite(pd.to_numeric(out[ALL_Y_COL], errors="coerce"))
    for loc, (lat0, lon0) in LATLON_ANCHOR.items():
        idx = valid & out[ALL_LOC_COL].eq(loc)
        if idx.any():
            lat, lon = xy_to_latlon_vec(out.loc[idx, ALL_X_COL].to_numpy(dtype=float), out.loc[idx, ALL_Y_COL].to_numpy(dtype=float), lat0, lon0)
            out.loc[idx, "lat"] = lat
            out.loc[idx, "lon"] = lon
    return out

# ============================================================
# 5. Frame smoothing and normalization
# ============================================================
def extract_frame_number(value):
    name = norm_path_keep_ext(value).split("/")[-1]
    match = re.fullmatch(r"(\d+)\.[^.]+", name)
    return int(match.group(1)) if match else np.nan

def distance_weighted_average(values, k):
    values = np.asarray(values, dtype=float)
    result = np.empty(len(values), dtype=float)
    half = k // 2
    for i in range(len(values)):
        left = max(0, i - half)
        right = min(len(values), i + half + 1)
        weights = half + 1 - np.abs(np.arange(left, right) - i)
        result[i] = np.sum(values[left:right] * weights) / np.sum(weights)
    return result

def normalize_values(values):
    values = np.asarray(values, dtype=float)
    p_lo, p_hi = np.percentile(values, ROUTE_CLIP_PERCENTILE)
    clipped = np.clip(values, p_lo, p_hi)
    return (clipped - p_lo) / (p_hi - p_lo) if p_hi > p_lo else np.zeros_like(values)

def prepare_plot_data(data, location, metric, width, height):
    df = data.loc[data[ALL_LOC_COL].eq(location) & data["match_found"].eq(1)].copy()
    df = df.dropna(subset=[ALL_X_COL, ALL_Y_COL, metric, ROUTE_COL, FRAME_COL])
    df["_frame_num"] = df[FRAME_COL].map(extract_frame_number)
    df = df.dropna(subset=["_frame_num"]).copy()
    df["_frame_num"] = df["_frame_num"].astype(int)
    df["_x"] = pd.to_numeric(df[ALL_X_COL], errors="coerce")
    df["_y"] = pd.to_numeric(df[ALL_Y_COL], errors="coerce")
    df["_w"] = pd.to_numeric(df[metric], errors="coerce")
    df = df.loc[np.isfinite(df[["_x", "_y", "_w"]]).all(axis=1)].copy()
    # Preserve the original map-coordinate convention (1 coordinate unit per pixel).
    df["_xi"] = np.rint(df["_x"]).astype(np.int64)
    df["_yi_img"] = ((height - 1) - np.rint(df["_y"])).astype(np.int64)
    inside = df["_xi"].between(0, width - 1) & df["_yi_img"].between(0, height - 1)
    df = df.loc[inside].sort_values([ROUTE_COL, "_frame_num"]).copy()
    if df.empty:
        return df
    df["_w_smooth"] = np.nan
    df["_frame_group"] = df[FRAME_COL].str.rsplit("/", n=1).str[0]
    for _, group in df.groupby([ROUTE_COL, "_frame_group"]):
        group = group.sort_values("_frame_num")
        frames = group["_frame_num"].to_numpy()
        # Never smooth across missing frames or different camera paths.
        segment_ids = np.cumsum(np.r_[True, np.diff(frames) != 1])
        for _, segment in group.groupby(segment_ids):
            df.loc[segment.index, "_w_smooth"] = distance_weighted_average(segment["_w"].to_numpy(dtype=float), K)
    df["_w_norm"] = 0.0
    if USE_GLOBAL_NORM:
        df["_w_norm"] = normalize_values(df["_w_smooth"].to_numpy())
    else:
        for _, group in df.groupby(ROUTE_COL):
            df.loc[group.index, "_w_norm"] = normalize_values(group["_w_smooth"].to_numpy())
    return df.sort_values("_w_norm")

# ============================================================
# 6. Plot spatial distribution
# ============================================================
def load_base_map(path):
    with Image.open(path) as img:
        rgb = np.array(img.convert("RGB"))
    rgb[np.all(rgb <= BLACK_THRESHOLD, axis=-1)] = BLACK_REPLACEMENT
    return rgb

def plot_spatial_distribution(df, img_rgb, out_png):
    height, width = img_rgb.shape[:2]
    fig, ax = plt.subplots(figsize=FIG_SIZE)
    ax.imshow(img_rgb)
    ax.scatter(df["_xi"].to_numpy(), df["_yi_img"].to_numpy(), c=df["_w_norm"].to_numpy(), cmap=CMAP_NAME, vmin=0, vmax=1, s=POINT_SIZE, edgecolors="none", alpha=1.0)
    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)
    ax.set_aspect("equal")
    ax.axis("off")
    plt.tight_layout()
    fig.savefig(out_png, bbox_inches="tight", pad_inches=0.1, dpi=DPI)
    plt.close(fig)

# ============================================================
# 7. Main
# ============================================================
def main():
    if K < 1 or K % 2 == 0:
        raise ValueError("K must be a positive odd integer.")
    for path in [METADATA_CSV, *INPUT_CSV.values(), *BASE_MAP_PATHS.values()]:
        if not path.is_file():
            raise FileNotFoundError(f"Missing input: {path}")
    metadata, lut_ext, lut_noext = load_metadata(METADATA_CSV)
    print(f"[INFO] Metadata rows: {len(metadata)}")
    print(f"[INFO] K={K} | Normalization={'Global' if USE_GLOBAL_NORM else 'Route-wise'}")
    for task in TASK_LIST:
        RESULT_DIRS[task].mkdir(parents=True, exist_ok=True)
        FIGURE_DIRS[task].mkdir(parents=True, exist_ok=True)
        for kind, metrics in METRICS.items():
            data = match_et_data(INPUT_CSV[task, kind], metrics, metadata, lut_ext, lut_noext)
            data.to_csv(OUT_CSV[task, kind], index=False, encoding="utf-8-sig")
            print(f"[TASK] {task} / {kind} | rows={len(data)} | matched={int(data['match_found'].sum())} | latlon={data['lat'].notna().sum()} | duplicates={data['match_count'].gt(1).sum()} | ambiguous={data['match_mode'].eq('ambiguous').sum()}")
            print(f"[OK] {OUT_CSV[task, kind]}")
            for location in LOCATIONS:
                if not data[ALL_LOC_COL].eq(location).any():
                    print(f"[SKIP] {task} / {kind} / {location}: no matched frames")
                    continue
                img_rgb = load_base_map(BASE_MAP_PATHS[location])
                height, width = img_rgb.shape[:2]
                for metric in metrics:
                    df = prepare_plot_data(data, location, metric, width, height)
                    if df.empty:
                        print(f"[SKIP] {task} / {kind} / {location} / {metric}: no valid points")
                        continue
                    out_png = OUT_PNG[task, location, metric]
                    plot_spatial_distribution(df, img_rgb, out_png)
                    print(f"[OK] {task} / {kind} / {location} / {metric} | points={len(df)} | routes={df[ROUTE_COL].nunique()} | {out_png.name}")
    print("[ALL FINISHED] Task 1 fixation and saccade spatial distribution")

if __name__ == "__main__":
    main()
