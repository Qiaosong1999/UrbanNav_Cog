# -*- coding: utf-8 -*-
"""Compute Task 1 fixation-centered semantic proportions and plot dominant semantic rasters."""
from pathlib import Path
import re
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image

# ============================================================
# 1. Paths and configuration
# ============================================================
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = Path(__file__).resolve().parents[3]
ET_ROOT = PROJECT_ROOT / "UrbanNav_Cog" / "preprocessed_et" / "task1" / "fixation"
SEM_ROOT = SCRIPT_DIR / "environment_semantic" / "semantic"
SEM_ID_ROOT = SCRIPT_DIR / "environment_semantic" / "semantic_id"
RESULT_ROOT = PROJECT_ROOT / "data" / "et_validation" / "spatiotemporal_distribution" / "temporal_interaction" / "fixation_semantic"
FIGURE_ROOT = PROJECT_ROOT / "figure" / "et_validation" / "spatiotemporal_distribution" / "temporal_interaction" / "fixation_semantic"
ID_TO_NAME_JSON = SEM_ID_ROOT / "id_to_name.json"
COLOR_TO_ID_JSON = SEM_ID_ROOT / "color_to_id.json"
CATEGORY_JSON = SEM_ID_ROOT / "category.json"
SCENE_GLOB = "scene-*"
ET_FILE_GLOB = "*.txt"
SEM_FILE_SUFFIX = ".png"
RADIUS = 50
CSV_SUFFIX = f"_gaze_semantic.csv"
FIGURE_SUFFIX = f"_dominant_semantic.png"
X_COL = "Fixation Position X [px]"
Y_COL = "Fixation Position Y [px]"
STIMULI_COL = "stimuli"
REQUIRED_COLS = [X_COL, Y_COL, STIMULI_COL]
IMAGE_WIDTH = 1600
IMAGE_HEIGHT = 900

# ============================================================
# 2. Plotting configuration (original style)
# ============================================================
DPI = 300
SHOW_X_AXIS = False
Y_LABEL_SIZE = 23
LEFT_PAD_X = 0.6
YLABEL_PAD = 110
FONT_FAMILY = "Arial"
FIG_WIDTH_SCALE = 0.065
FIG_MIN_WIDTH = 10.5
FIG_MAX_WIDTH = 26.0
FIG_HEIGHT = 3.0
XTICK_FONT_SIZE = 10
XLABEL_FONT_SIZE = 12
XLABEL_PAD = 8
XLABEL_TEXT = "Navigation progress"
XTICK_LENGTH = 3
XTICK_COLOR = "#666666"
X_PROGRESS_MAX = 40
X_PROGRESS_STEP = 5
BACKGROUND_COLOR = "white"
BLOCK_WIDTH = 1.0
BLOCK_HEIGHT = 1.0
BLOCK_EDGE_COLOR = "none"
SEPARATOR_COLOR = "#E9E9E9"
SEPARATOR_LINE_WIDTH = 0.8
USE_CONSTRAINED_LAYOUT = True

# Semantic rows are ordered from bottom to top.
CLASSES = ["Drivable", "Traffic", "Natural", "Built", "Dynamic"]
COLORS = {
    "Drivable": "#6B8FC9",
    "Traffic": "#E3A070",
    "Built": "#78B08A",
    "Natural": "#9B8FC3",
    "Dynamic": "#D57A7E",
}
TIE_PRIORITY = ["Dynamic", "Traffic", "Drivable", "Built", "Natural"]
plt.rcParams["font.family"] = FONT_FAMILY
plt.rcParams["font.sans-serif"] = [FONT_FAMILY]

# ============================================================
# 3. Semantic definitions and buffer offsets
# ============================================================
def load_semantic_definitions():
    with ID_TO_NAME_JSON.open("r", encoding="utf-8") as f:
        id2name = {int(k): v for k, v in json.load(f).items()}
    with COLOR_TO_ID_JSON.open("r", encoding="utf-8") as f:
        color2id_raw = json.load(f)
    with CATEGORY_JSON.open("r", encoding="utf-8") as f:
        super_map = json.load(f)
    super_order = list(super_map.keys())
    missing = [c for c in CLASSES if c not in super_order]
    if missing:
        raise ValueError(f"Missing semantic categories: {missing}")
    rgb2id = {tuple(map(int, k.split(","))): int(v) for k, v in color2id_raw.items()}
    name2super = {}
    for super_name, names in super_map.items():
        for name in names:
            name2super[name] = super_name
    id2super_idx = {}
    for cid, name in id2name.items():
        super_name = name2super.get(name)
        if super_name is not None:
            id2super_idx[cid] = super_order.index(super_name)
    known_key2id = {(r << 16) | (g << 8) | b: cid for (r, g, b), cid in rgb2id.items()}
    print(f"[INFO] Semantic IDs: {len(id2name)} | colors: {len(rgb2id)} | classes: {super_order}")
    return known_key2id, id2super_idx, super_order

def prepare_circular_offsets(radius):
    offsets = [(dy, dx) for dy in range(-radius, radius + 1) for dx in range(-radius, radius + 1) if dx * dx + dy * dy <= radius * radius]
    offsets = np.array(offsets, dtype=np.int16)
    print(f"[INFO] Radius: {radius}px | pixels per complete buffer: {len(offsets)}")
    return offsets

# ============================================================
# 4. Read fixation events and semantic images
# ============================================================
def safe_read_table(path):
    try:
        df = pd.read_csv(path, sep="\t", engine="python")
        if df.shape[1] <= 2:
            df = pd.read_csv(path, sep=",", engine="python")
        return df
    except Exception:
        return pd.read_csv(path, engine="python")

def parse_frame_from_stimuli(stimuli):
    if not isinstance(stimuli, str):
        return None
    path = stimuli.replace("\\", "/")
    match = re.search(r"/(\d+)\.jpg$", path)
    if match:
        return int(match.group(1))
    match = re.search(r"(\d+)\.jpg", path)
    return int(match.group(1)) if match else None

def load_scene_fixations(scene_dir):
    txts = sorted(scene_dir.glob(ET_FILE_GLOB))
    dfs = []
    print(f"[INFO] Found {len(txts)} TXT files")
    for i, txt_path in enumerate(txts, 1):
        if i == 1 or i % 20 == 0:
            print(f"  [TXT {i}/{len(txts)}] {txt_path.name}")
        df = safe_read_table(txt_path)
        missing = [c for c in REQUIRED_COLS if c not in df.columns]
        if missing:
            print(f"[WARN] Missing columns {missing}: {txt_path.name}")
            continue
        df = df[REQUIRED_COLS].copy()
        # Input already contains fixation events only.
        df["frame"] = df[STIMULI_COL].map(parse_frame_from_stimuli)
        df[X_COL] = pd.to_numeric(df[X_COL], errors="coerce")
        df[Y_COL] = pd.to_numeric(df[Y_COL], errors="coerce")
        df = df.dropna(subset=["frame", X_COL, Y_COL])
        df = df.loc[np.isfinite(df[[X_COL, Y_COL]]).all(axis=1)]
        if not df.empty:
            dfs.append(df[["frame", X_COL, Y_COL]])
    if not dfs:
        return pd.DataFrame(columns=["frame", X_COL, Y_COL])
    all_fix = pd.concat(dfs, ignore_index=True)
    all_fix["frame"] = all_fix["frame"].astype(int)
    return all_fix.sort_values("frame").reset_index(drop=True)

def load_semantic_idmap(png_path, known_key2id):
    with Image.open(png_path) as img:
        arr = np.array(img.convert("RGB"), dtype=np.uint8)
    h, w = arr.shape[:2]
    if (w, h) != (IMAGE_WIDTH, IMAGE_HEIGHT):
        raise ValueError(f"Semantic image size mismatch: {png_path} | actual={w}x{h}, expected={IMAGE_WIDTH}x{IMAGE_HEIGHT}")
    flat = arr.reshape(-1, 3)
    flat_key = (flat[:, 0].astype(np.int32) << 16) | (flat[:, 1].astype(np.int32) << 8) | flat[:, 2].astype(np.int32)
    uniq_keys, inv = np.unique(flat_key, return_inverse=True)
    uniq_ids = np.zeros_like(uniq_keys, dtype=np.int16)
    for i, key in enumerate(uniq_keys):
        uniq_ids[i] = known_key2id.get(int(key), -1)
    return uniq_ids[inv].reshape(h, w)

# ============================================================
# 5. Fixation buffer semantic proportions
# ============================================================
def accumulate_buffer_counts(id_map, fix_xy, offsets, id2super_idx, super_order):
    h, w = id_map.shape
    super_counts = np.zeros(len(super_order), dtype=np.int64)
    dys = offsets[:, 0].astype(np.int32)
    dxs = offsets[:, 1].astype(np.int32)
    for x, y in fix_xy:
        if not np.isfinite(x) or not np.isfinite(y):
            continue
        cx, cy = int(round(float(x))), int(round(float(y)))
        ys, xs = cy + dys, cx + dxs
        mask = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
        ids = id_map[ys[mask], xs[mask]]
        ids = ids[ids >= 0]
        if ids.size == 0:
            continue
        unique_ids, counts = np.unique(ids, return_counts=True)
        for cid, count in zip(unique_ids, counts):
            super_idx = id2super_idx.get(int(cid))
            if super_idx is not None:
                super_counts[super_idx] += int(count)
    return super_counts

def compute_scene_semantic(scene, all_fix, known_key2id, id2super_idx, super_order, offsets):
    frames = sorted(all_fix["frame"].unique())
    rows = []
    print(f"[INFO] Fixations: {len(all_fix)} | frames: {len(frames)} | range: {frames[0]} .. {frames[-1]}")
    for i, frame in enumerate(frames, 1):
        sem_png = SEM_ROOT / scene / f"{frame}{SEM_FILE_SUFFIX}"
        sub = all_fix.loc[all_fix["frame"].eq(frame)]
        if i == 1 or i % 20 == 0:
            print(f"  [FRAME {i}/{len(frames)}] {frame}.png")
        if not sem_png.is_file():
            print(f"[WARN] Missing semantic image: {sem_png}")
            ratios = {c: np.nan for c in super_order}
        else:
            id_map = load_semantic_idmap(sem_png, known_key2id)
            fix_xy = sub[[X_COL, Y_COL]].to_numpy(dtype=np.float32)
            super_counts = accumulate_buffer_counts(id_map, fix_xy, offsets, id2super_idx, super_order)
            # Denominator: classified buffer pixels, including repeated overlaps.
            total = super_counts.sum()
            ratios = {c: float(super_counts[j] / total) if total > 0 else 0.0 for j, c in enumerate(super_order)}
        rows.append({"scene": scene, "frame": int(frame), "num_fixations": int(len(sub)), **ratios})
    return pd.DataFrame(rows).sort_values("frame").reset_index(drop=True)

# ============================================================
# 6. Dominant semantic raster (latest original plotting style)
# ============================================================
def pick_dominant(row):
    """Pick dominant class (argmax). If all NaN/<=0 -> None. Tie -> priority."""
    vals = {}
    for c in CLASSES:
        v = row.get(c, np.nan)
        vals[c] = float(v) if pd.notna(v) else np.nan

    if all(pd.isna(v) for v in vals.values()):
        return None

    maxv = np.nanmax(list(vals.values()))
    if not np.isfinite(maxv) or maxv <= 0:
        return None

    tied = [k for k, v in vals.items() if np.isfinite(v) and v == maxv]
    for p in TIE_PRIORITY:
        if p in tied:
            return p
    return tied[0] if tied else None


def ensure_full_frames(df: pd.DataFrame) -> pd.DataFrame:
    """Fill missing frames between the first and last available frame."""
    if "frame" not in df.columns:
        raise ValueError("Missing frame column.")

    df = df.copy()
    df["frame"] = pd.to_numeric(df["frame"], errors="coerce")
    df = df.dropna(subset=["frame"])
    df["frame"] = df["frame"].astype(int)

    if df.empty:
        return df

    fmin, fmax = int(df["frame"].min()), int(df["frame"].max())
    full = pd.DataFrame({"frame": np.arange(fmin, fmax + 1, dtype=int)})
    return full.merge(df, on="frame", how="left")


def set_x_ticks_progress_0_40(ax, N: int):
    """x-axis ticks fixed to 0,5,...,40; 40 maps to last column (N-1)."""
    if N <= 1:
        ax.set_xticks([0])
        ax.set_xticklabels(["0"], fontsize=XTICK_FONT_SIZE)
        return

    progress_vals = np.arange(0, X_PROGRESS_MAX + 1, X_PROGRESS_STEP)
    tick_pos = progress_vals / X_PROGRESS_MAX * (N - 1)

    ax.set_xticks(tick_pos)
    ax.set_xticklabels([str(int(p)) for p in progress_vals], fontsize=XTICK_FONT_SIZE)


def plot_dominant_semantic(df, out_png):
    """Plot one scene directly from the computed DataFrame."""
    df = ensure_full_frames(df)
    if df.empty:
        print(f"[WARN] {out_png.name}: empty after frame parsing")
        return None

    df = df.sort_values("frame").reset_index(drop=True)
    N = len(df)

    dom = df.apply(pick_dominant, axis=1).tolist()

    width = float(np.clip(N * FIG_WIDTH_SCALE, FIG_MIN_WIDTH, FIG_MAX_WIDTH))
    height = FIG_HEIGHT
    fig, ax = plt.subplots(figsize=(width, height), constrained_layout=USE_CONSTRAINED_LAYOUT)
    ax.set_facecolor(BACKGROUND_COLOR)

    for j, cls in enumerate(dom):
        if cls is None:
            continue
        y = CLASSES.index(cls)
        ax.add_patch(Rectangle((j, y), BLOCK_WIDTH, BLOCK_HEIGHT, facecolor=COLORS[cls], edgecolor=BLOCK_EDGE_COLOR))

    ax.set_xlim(-LEFT_PAD_X, N)
    ax.set_ylim(0, len(CLASSES))

    ax.set_yticks(np.arange(len(CLASSES)) + 0.5)
    ax.set_yticklabels(CLASSES, fontsize=Y_LABEL_SIZE, ha="left", fontweight='bold')
    ax.tick_params(axis="y", pad=YLABEL_PAD, length=0)

    if SHOW_X_AXIS:
        set_x_ticks_progress_0_40(ax, N)
        ax.set_xlabel(XLABEL_TEXT, fontsize=XLABEL_FONT_SIZE, labelpad=XLABEL_PAD)
        ax.tick_params(axis="x", length=XTICK_LENGTH, color=XTICK_COLOR)
    else:
        ax.set_xticks([])
        ax.set_xlabel("")
        ax.tick_params(axis="x", length=0)

    for y in range(1, len(CLASSES)):
        ax.hlines(y, -LEFT_PAD_X, N, colors=SEPARATOR_COLOR, linewidth=SEPARATOR_LINE_WIDTH)

    for spine in ax.spines.values():
        spine.set_visible(False)

    fig.savefig(out_png, dpi=DPI, bbox_inches="tight", facecolor=BACKGROUND_COLOR)
    plt.close(fig)
    return out_png

# ============================================================
# 7. Main
# ============================================================
def main():
    print("========== Fixation-semantic temporal interaction ==========")
    if not isinstance(RADIUS, int) or RADIUS < 1:
        raise ValueError("RADIUS must be a positive integer.")
    for path in [ET_ROOT, SEM_ROOT, SEM_ID_ROOT]:
        if not path.is_dir():
            raise FileNotFoundError(f"Missing directory: {path}")
    for path in [ID_TO_NAME_JSON, COLOR_TO_ID_JSON, CATEGORY_JSON]:
        if not path.is_file():
            raise FileNotFoundError(f"Missing file: {path}")
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    FIGURE_ROOT.mkdir(parents=True, exist_ok=True)
    known_key2id, id2super_idx, super_order = load_semantic_definitions()
    offsets = prepare_circular_offsets(RADIUS)
    scene_dirs = sorted(p for p in ET_ROOT.glob(SCENE_GLOB) if p.is_dir())
    if not scene_dirs:
        raise FileNotFoundError(f"No scene folders found: {ET_ROOT}")
    total_fixations = total_frames = saved_csvs = saved_figures = 0
    for i, scene_dir in enumerate(scene_dirs, 1):
        scene = scene_dir.name
        print(f"\n[SCENE {i}/{len(scene_dirs)}] {scene}")
        all_fix = load_scene_fixations(scene_dir)
        if all_fix.empty:
            print(f"[SKIP] {scene}: no valid fixation events")
            continue
        df_scene = compute_scene_semantic(scene, all_fix, known_key2id, id2super_idx, super_order, offsets)
        out_csv = RESULT_ROOT / f"{scene}{CSV_SUFFIX}"
        out_png = FIGURE_ROOT / f"{scene}{FIGURE_SUFFIX}"
        df_scene.to_csv(out_csv, index=False, encoding="utf-8-sig")
        saved_csvs += 1
        total_fixations += len(all_fix)
        total_frames += len(df_scene)
        print(f"[OK] Saved CSV: {out_csv.name} | rows={len(df_scene)}")
        if plot_dominant_semantic(df_scene, out_png) is not None:
            saved_figures += 1
            print(f"[OK] Saved figure: {out_png.name}")
    print(f"\n[SUMMARY] Scenes={len(scene_dirs)} | CSVs={saved_csvs} | figures={saved_figures} | skipped={len(scene_dirs) - saved_csvs} | fixations={total_fixations} | frames={total_frames}")
    print("[ALL FINISHED] Fixation-semantic temporal interaction")

if __name__ == "__main__":
    main()
