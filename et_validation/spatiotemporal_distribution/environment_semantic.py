
# -*- coding: utf-8 -*-
"""Compute image-level and scene-level semantic proportions and plot scene-level bar charts."""

from pathlib import Path
import re
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image

# ============================================================
# 1. Paths and configuration
# ============================================================
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = Path(__file__).resolve().parents[3]
SEM_ROOT = SCRIPT_DIR / "environment_semantic" / "semantic"
SEM_ID_ROOT = SCRIPT_DIR / "environment_semantic" / "semantic_id"
RESULT_ROOT = PROJECT_ROOT / "data" / "et_validation" / "spatiotemporal_distribution" / "temporal_interaction" / "environment_semantic"
FIGURE_ROOT = PROJECT_ROOT / "figure" / "et_validation" / "spatiotemporal_distribution" / "temporal_interaction" / "environment_semantic"

ID_TO_NAME_JSON = SEM_ID_ROOT / "id_to_name.json"
COLOR_TO_ID_JSON = SEM_ID_ROOT / "color_to_id.json"
CATEGORY_JSON = SEM_ID_ROOT / "category.json"

OUT_IMAGE_CSV = RESULT_ROOT / "semantic_5class_image_level.csv"
OUT_SCENE_CSV = RESULT_ROOT / "semantic_5class_scene_level.csv"
OUTPUT_SUFFIX = "_5class_bar.png"

SCENE_GLOB = "scene-*"
IMAGE_GLOB = "*.png"

# ============================================================
# 2. Semantic category configuration
# ============================================================
CLASSES = ["Dynamic", "Built", "Natural", "Traffic", "Drivable"]

COLORS = {
    "Dynamic": "#D57A7E",
    "Built": "#78B08A",
    "Natural": "#9B8FC3",
    "Traffic": "#E3A070",
    "Drivable": "#6B8FC9",
}

# ============================================================
# 3. Plotting configuration
# ============================================================
FIG_SIZE = (6.4, 4.5)
DPI = 300
USE_CONSTRAINED_LAYOUT = True
SAVE_TIGHT = True
SAVE_PAD_INCHES = 0.05
BACKGROUND_COLOR = "white"

# Bar style
BAR_WIDTH = 0.6
BAR_ALPHA = 1.0
BAR_EDGE_COLOR = "none"
BAR_LINE_WIDTH = 0

# Axis limits and ticks
Y_LIM = (0, 0.5)
YTICKS = [0, 0.1, 0.2, 0.3, 0.4, 0.5]
X_MARGIN = 0.05

# X-axis label
SHOW_XLABEL = False
XLABEL_TEXT = "Environmental Semantic Proportions"
XLABEL_FONT_SIZE = 15
XLABEL_FONT_WEIGHT = "bold"
XLABEL_PAD = 10

# Y-axis label
SHOW_YLABEL = False
YLABEL_TEXT = "Proportion"
YLABEL_FONT_SIZE = 14
YLABEL_FONT_WEIGHT = "bold"
YLABEL_PAD = 8

# Font and tick style
FONT_FAMILY = "Arial"
XTICK_FONT_SIZE = 22
YTICK_FONT_SIZE = 26
XTICK_FONT_WEIGHT = "bold"
YTICK_FONT_WEIGHT = "bold"
XTICK_ROTATION = 0
XTICK_PAD = 5
YTICK_PAD = 5
TICK_LENGTH = 3
TICK_WIDTH = 0.8
TICK_COLOR = "#000000"

# Grid style
SHOW_Y_GRID = True
GRID_COLOR = "#E9E9E9"
GRID_LINE_WIDTH = 1.0
GRID_ALPHA = 1.0
GRID_STYLE = "-"

# Spine style
SHOW_SPINES = True
SPINE_COLOR = "#D0D0D0"
SPINE_LINE_WIDTH = 1.0

plt.rcParams["font.family"] = FONT_FAMILY
plt.rcParams["font.sans-serif"] = [FONT_FAMILY]
plt.rcParams["axes.unicode_minus"] = False

# ============================================================
# 4. Load semantic definitions
# ============================================================
def load_semantic_definitions():
    """Load RGB-to-ID, ID-to-name, and name-to-superclass mappings."""
    with ID_TO_NAME_JSON.open("r", encoding="utf-8") as f:
        id2name = {int(k): v for k, v in json.load(f).items()}
    with COLOR_TO_ID_JSON.open("r", encoding="utf-8") as f:
        color2id_raw = json.load(f)
    with CATEGORY_JSON.open("r", encoding="utf-8") as f:
        super_map = json.load(f)

    rgb2id = {
        tuple(map(int, k.split(","))): int(v)
        for k, v in color2id_raw.items()
    }

    name2super = {}
    for super_name, names in super_map.items():
        for name in names:
            name2super[name] = super_name

    super_order = list(super_map.keys())
    missing_classes = [c for c in CLASSES if c not in super_order]
    if missing_classes:
        raise ValueError(f"Missing semantic categories: {missing_classes}")

    known_key2id = {
        (r << 16) | (g << 8) | b: cid
        for (r, g, b), cid in rgb2id.items()
    }

    print(f"[INFO] Semantic classes: {len(id2name)}")
    print(f"[INFO] Semantic colors: {len(rgb2id)}")
    print(f"[INFO] Super classes: {super_order}")
    return id2name, known_key2id, name2super, super_order

# ============================================================
# 5. Semantic proportion calculation
# ============================================================
def parse_frame_id(filename):
    """Extract the frame number from an image filename."""
    stem = Path(filename).stem
    match = re.search(r"(\d+)$", stem)
    if match:
        return int(match.group(1))
    match = re.search(r"(\d+)", stem)
    if match:
        return int(match.group(1))
    return stem

def rgb_to_id_map(img_rgb, known_key2id):
    """Convert an RGB semantic image into a semantic ID map."""
    h, w, _ = img_rgb.shape
    flat = img_rgb.reshape(-1, 3)

    flat_key = (
        (flat[:, 0].astype(np.int32) << 16)
        | (flat[:, 1].astype(np.int32) << 8)
        | flat[:, 2].astype(np.int32)
    )

    uniq_keys, inv = np.unique(flat_key, return_inverse=True)
    uniq_ids = np.zeros_like(uniq_keys, dtype=np.int16)

    for i, key in enumerate(uniq_keys):
        uniq_ids[i] = known_key2id.get(int(key), -1)

    return uniq_ids[inv].reshape(h, w)

def compute_5class_ratio(id_map, id2name, name2super, super_order):
    """Calculate semantic proportions using all image pixels as the denominator."""
    flat = id_map.reshape(-1)
    total = flat.size
    counts = {c: 0 for c in super_order}

    valid = flat >= 0
    ids, cnts = np.unique(flat[valid], return_counts=True)

    for cid, count in zip(ids, cnts):
        name = id2name.get(int(cid))
        if name is None:
            continue
        super_name = name2super.get(name)
        if super_name is None:
            continue
        counts[super_name] += int(count)

    return {c: counts[c] / total for c in super_order}

# ============================================================
# 6. Compute image-level semantic proportions
# ============================================================
def compute_image_level(id2name, known_key2id, name2super, super_order):
    """Compute five-class semantic proportions for every image."""
    scene_dirs = sorted(p for p in SEM_ROOT.glob(SCENE_GLOB) if p.is_dir())
    print(f"[INFO] Found {len(scene_dirs)} scenes")

    image_rows = []
    total_images = 0

    for s_idx, scene_dir in enumerate(scene_dirs, 1):
        scene = scene_dir.name
        pngs = sorted(scene_dir.glob(IMAGE_GLOB))

        if not pngs:
            print(f"[WARN] {scene}: no PNG files, skipped")
            continue

        print(f"\n[SCENE {s_idx}/{len(scene_dirs)}] {scene} | images={len(pngs)}")

        for i, png_path in enumerate(pngs, 1):
            frame = parse_frame_id(png_path)
            total_images += 1

            if i == 1 or i % 20 == 0:
                print(f"  [IMAGE {i}/{len(pngs)}] {png_path.name}")

            with Image.open(png_path) as img:
                arr = np.array(img.convert("RGB"), dtype=np.uint8)

            id_map = rgb_to_id_map(arr, known_key2id)
            ratios = compute_5class_ratio(id_map, id2name, name2super, super_order)

            image_rows.append({
                "scene": scene,
                "frame": frame,
                "png_path": png_path.relative_to(PROJECT_ROOT).as_posix(),
                **ratios,
            })

    if not image_rows:
        raise ValueError(f"No semantic images found: {SEM_ROOT}")

    df_img = pd.DataFrame(image_rows)
    df_img = df_img.sort_values(["scene", "frame"]).reset_index(drop=True)

    print(f"\n[INFO] Total processed images: {total_images}")
    return df_img

# ============================================================
# 7. Compute scene-level semantic proportions
# ============================================================
def compute_scene_level(df_img, super_order):
    """Calculate the arithmetic mean of image-level proportions for each scene."""
    df_scene = df_img.groupby("scene", as_index=False)[super_order].mean()

    image_counts = df_img.groupby("scene")["png_path"].count()
    df_scene["num_images"] = df_scene["scene"].map(image_counts)

    return df_scene.sort_values("scene").reset_index(drop=True)

# ============================================================
# 8. Plot scene-level semantic proportions
# ============================================================
def plot_semantic_proportions(row, out_png):
    """Plot semantic proportions using the original visualization style."""
    values = [row[c] for c in CLASSES]
    x = np.arange(len(CLASSES))

    fig, ax = plt.subplots(
        figsize=FIG_SIZE,
        constrained_layout=USE_CONSTRAINED_LAYOUT
    )

    # Draw bars
    ax.bar(
        x, values,
        width=BAR_WIDTH,
        color=[COLORS[c] for c in CLASSES],
        alpha=BAR_ALPHA,
        edgecolor=BAR_EDGE_COLOR,
        linewidth=BAR_LINE_WIDTH,
        zorder=3
    )

    # Axis limits and ticks
    ax.set_ylim(*Y_LIM)
    ax.set_yticks(YTICKS)
    ax.margins(x=X_MARGIN)
    ax.set_xticks(x)
    ax.set_xticklabels(
        CLASSES,
        fontsize=XTICK_FONT_SIZE,
        fontweight=XTICK_FONT_WEIGHT,
        rotation=XTICK_ROTATION
    )

    # X-axis label
    if SHOW_XLABEL:
        ax.set_xlabel(
            XLABEL_TEXT,
            fontsize=XLABEL_FONT_SIZE,
            fontweight=XLABEL_FONT_WEIGHT,
            labelpad=XLABEL_PAD
        )

    # Y-axis label
    if SHOW_YLABEL:
        ax.set_ylabel(
            YLABEL_TEXT,
            fontsize=YLABEL_FONT_SIZE,
            fontweight=YLABEL_FONT_WEIGHT,
            labelpad=YLABEL_PAD
        )

    # Tick style
    ax.tick_params(
        axis="x",
        labelsize=XTICK_FONT_SIZE,
        length=TICK_LENGTH,
        width=TICK_WIDTH,
        colors=TICK_COLOR,
        pad=XTICK_PAD
    )
    ax.tick_params(
        axis="y",
        labelsize=YTICK_FONT_SIZE,
        length=TICK_LENGTH,
        width=TICK_WIDTH,
        colors=TICK_COLOR,
        pad=YTICK_PAD
    )

    for label in ax.get_xticklabels():
        label.set_fontweight(XTICK_FONT_WEIGHT)
    for label in ax.get_yticklabels():
        label.set_fontweight(YTICK_FONT_WEIGHT)

    # Grid style
    ax.set_axisbelow(True)
    if SHOW_Y_GRID:
        ax.yaxis.grid(
            True,
            color=GRID_COLOR,
            linewidth=GRID_LINE_WIDTH,
            alpha=GRID_ALPHA,
            linestyle=GRID_STYLE
        )

    # Spine style
    for spine in ax.spines.values():
        spine.set_visible(SHOW_SPINES)
        spine.set_color(SPINE_COLOR)
        spine.set_linewidth(SPINE_LINE_WIDTH)

    # Save figure
    fig.savefig(
        out_png,
        dpi=DPI,
        bbox_inches="tight" if SAVE_TIGHT else None,
        pad_inches=SAVE_PAD_INCHES,
        facecolor=BACKGROUND_COLOR
    )
    plt.close(fig)

def plot_all_scenes(df_scene):
    """Generate one semantic proportion bar chart for each scene."""
    total = len(df_scene)

    for i, (_, row) in enumerate(df_scene.iterrows(), 1):
        scene = str(row["scene"])
        out_png = FIGURE_ROOT / f"{scene}{OUTPUT_SUFFIX}"
        plot_semantic_proportions(row, out_png)

        if i == 1 or i % 20 == 0:
            print(f"[PLOT {i}/{total}] {out_png.name}")

    print(f"[INFO] Total saved figures: {total}")

# ============================================================
# 9. Main
# ============================================================
def main():
    print("========== Environmental semantic proportion analysis ==========")
    print(f"[INFO] Semantic root: {SEM_ROOT}")
    print(f"[INFO] Semantic ID root: {SEM_ID_ROOT}")
    print(f"[INFO] Result root: {RESULT_ROOT}")
    print(f"[INFO] Figure root: {FIGURE_ROOT}")

    # Check input paths
    if not SEM_ROOT.is_dir():
        raise FileNotFoundError(f"Missing directory: {SEM_ROOT}")

    for path in [ID_TO_NAME_JSON, COLOR_TO_ID_JSON, CATEGORY_JSON]:
        if not path.is_file():
            raise FileNotFoundError(f"Missing file: {path}")

    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    FIGURE_ROOT.mkdir(parents=True, exist_ok=True)

    # Load semantic definitions
    print("\n========== Step 1: Load semantic definitions ==========")
    id2name, known_key2id, name2super, super_order = load_semantic_definitions()

    # Compute image-level proportions
    print("\n========== Step 2: Compute image-level proportions ==========")
    df_img = compute_image_level(id2name, known_key2id, name2super, super_order)
    df_img.to_csv(OUT_IMAGE_CSV, index=False, encoding="utf-8-sig")
    print(f"[OK] Saved: {OUT_IMAGE_CSV}")

    # Compute scene-level proportions
    print("\n========== Step 3: Compute scene-level proportions ==========")
    df_scene = compute_scene_level(df_img, super_order)
    df_scene.to_csv(OUT_SCENE_CSV, index=False, encoding="utf-8-sig")
    print(f"[OK] Saved: {OUT_SCENE_CSV}")

    # Plot scene-level proportions
    print("\n========== Step 4: Plot scene-level proportions ==========")
    plot_all_scenes(df_scene)

    # Report processing summary
    print("\n========== Summary ==========")
    print(f"[INFO] Total images: {len(df_img)}")
    print(f"[INFO] Total scenes: {len(df_scene)}")
    print(f"[INFO] Semantic categories: {super_order}")
    print(f"[INFO] Image-level CSV: {OUT_IMAGE_CSV}")
    print(f"[INFO] Scene-level CSV: {OUT_SCENE_CSV}")
    print(f"[INFO] Figure directory: {FIGURE_ROOT}")
    print("\n[ALL FINISHED] Environmental semantic proportion analysis")

if __name__ == "__main__":
    main()
