# -*- coding: utf-8 -*-
"""
Match fixation-level records to vehicle pose data in all.csv and convert
local x/y coordinates to latitude/longitude using location-specific anchors.
"""

import os
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd


ALL_CSV = Path("meta.csv")
# Example using fixation and pupil metrics
FIX_CSV = Path("results") / "et_metrics" / "fixation_pupil_metrics" / "task1" / "fixation_pupil_metrics_image_level.csv"
OUT_CSV = Path("results") / "fixation_pupil_with_translation_latlon.csv"

ALL_FRAME_COL = "frame_index"
ALL_X_COL = "translations_x"
ALL_Y_COL = "translations_y"
ALL_LOC_COL = "locations"
ALL_SCENE_COL = "scenenames"
ALL_ORIG_IDX_COL = "Unnamed: 0"

FIX_KEY_COL = "image"
PRIMARY_VALUE_COL = "FSD" 
OTHER_COLS = ["MPS", "MFD_ms"]

LATLON_ANCHOR = {
    "boston-seaport": (42.336849169438615, -71.05785369873047),
    "singapore-onenorth": (1.2882100868743724, 103.78475189208984),
    "singapore-hollandvillage": (1.2993652317780957, 103.78217697143555),
    "singapore-queenstown": (1.2782562240223188, 103.76741409301758),
}


def normalize_path_with_ext(path_str):
    return str(path_str).replace("\\", "/").strip()


def normalize_path_without_ext(path_str):
    path_str = normalize_path_with_ext(path_str)
    for ext in [".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"]:
        if path_str.endswith(ext):
            return path_str[: -len(ext)]
    return path_str


def xy_to_latlon(x, y, lat0, lon0):
    radius = 6378137.0
    lat = lat0 + np.rad2deg(y / radius)
    lon = lon0 + np.rad2deg(x / (radius * np.cos(np.deg2rad(lat0))))
    return lat, lon


def check_required_columns(df, required_cols, table_name):
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in {table_name}: {missing}")


def build_lookup_tables(all_df):
    all_df["_frame_norm_ext"] = all_df[ALL_FRAME_COL].apply(normalize_path_with_ext)
    all_df["_frame_norm_noext"] = all_df[ALL_FRAME_COL].apply(normalize_path_without_ext)

    lookup_ext = defaultdict(list)
    lookup_noext = defaultdict(list)

    for idx, (key_ext, key_noext) in enumerate(
        zip(all_df["_frame_norm_ext"].tolist(), all_df["_frame_norm_noext"].tolist())
    ):
        lookup_ext[key_ext].append(idx)
        lookup_noext[key_noext].append(idx)

    return lookup_ext, lookup_noext


def match_fixation_rows(fix_df, all_df, lookup_ext, lookup_noext):
    fix_df["_fix_key_ext"] = fix_df[FIX_KEY_COL].apply(normalize_path_with_ext)
    fix_df["_fix_key_noext"] = fix_df[FIX_KEY_COL].apply(normalize_path_without_ext)

    matched_rows = []

    for _, row in fix_df.iterrows():
        key_ext = row["_fix_key_ext"]
        key_noext = row["_fix_key_noext"]

        candidate_indices = lookup_ext.get(key_ext, [])
        match_mode = "ext"

        if len(candidate_indices) == 0:
            candidate_indices = lookup_noext.get(key_noext, [])
            match_mode = "noext"

        if len(candidate_indices) == 0:
            matched_rows.append(
                {
                    "fixation_key": key_ext,
                    PRIMARY_VALUE_COL: row[PRIMARY_VALUE_COL],
                    "match_found": 0,
                    "match_mode": match_mode,
                    "match_count": 0,
                    "all_row_index": np.nan,
                    "translations_x": np.nan,
                    "translations_y": np.nan,
                    "lat": np.nan,
                    "lon": np.nan,
                    "locations": np.nan,
                    "scenenames": np.nan,
                    **{col: row[col] for col in OTHER_COLS},
                }
            )
            continue

        matched_idx = candidate_indices[0]
        matched_row = all_df.iloc[matched_idx]

        matched_rows.append(
            {
                "fixation_key": key_ext,
                PRIMARY_VALUE_COL: row[PRIMARY_VALUE_COL],
                "match_found": 1,
                "match_mode": match_mode,
                "match_count": len(candidate_indices),
                "all_row_index": int(matched_idx),
                "translations_x": matched_row[ALL_X_COL],
                "translations_y": matched_row[ALL_Y_COL],
                "lat": np.nan,
                "lon": np.nan,
                "locations": matched_row[ALL_LOC_COL],
                "scenenames": (
                    matched_row[ALL_SCENE_COL]
                    if ALL_SCENE_COL in all_df.columns
                    else np.nan
                ),
                **{col: row[col] for col in OTHER_COLS},
            }
        )

    return pd.DataFrame(matched_rows)


def convert_coordinates_to_latlon(out_df):
    valid_mask = (
        (out_df["match_found"] == 1)
        & out_df["translations_x"].notna()
        & out_df["translations_y"].notna()
        & out_df["locations"].notna()
    )

    for location, (lat0, lon0) in LATLON_ANCHOR.items():
        idx = valid_mask & (out_df["locations"] == location)
        if not idx.any():
            continue

        x = out_df.loc[idx, "translations_x"].to_numpy(dtype=float)
        y = out_df.loc[idx, "translations_y"].to_numpy(dtype=float)
        lat, lon = xy_to_latlon(x, y, lat0, lon0)

        out_df.loc[idx, "lat"] = lat
        out_df.loc[idx, "lon"] = lon

    return out_df


def main():
    all_df = pd.read_csv(ALL_CSV)
    fix_df = pd.read_csv(FIX_CSV)

    check_required_columns(
        all_df,
        [ALL_FRAME_COL, ALL_X_COL, ALL_Y_COL, ALL_LOC_COL],
        "all.csv",
    )
    check_required_columns(
        fix_df,
        [FIX_KEY_COL, PRIMARY_VALUE_COL] + OTHER_COLS,
        "fixation csv",
    )

    lookup_ext, lookup_noext = build_lookup_tables(all_df)
    out_df = match_fixation_rows(fix_df, all_df, lookup_ext, lookup_noext)
    out_df = convert_coordinates_to_latlon(out_df)

    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    out_df.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")

    total_rows = len(out_df)
    matched_rows = int((out_df["match_found"] == 1).sum())
    latlon_rows = int(out_df["lat"].notna().sum())
    duplicate_matches = int((out_df["match_count"] > 1).sum())

    print(f"Saved: {OUT_CSV}")
    print(f"Total rows: {total_rows}")
    print(f"Matched rows: {matched_rows}")
    print(f"Rows with latitude/longitude: {latlon_rows}")
    print(f"Rows with duplicate matches: {duplicate_matches}")


if __name__ == "__main__":
    main()