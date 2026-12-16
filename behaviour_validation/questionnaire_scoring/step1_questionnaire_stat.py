# -*- coding: utf-8 -*-
from pathlib import Path
import os
import pandas as pd

# ===================== Path configuration =====================
# Resolve paths from the script location, independent of the working directory.
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[2]
IN_PATH = PROJECT_ROOT / "UrbanNav_Cog" / "questionnaire" / "questionnaire_result.csv"
OUT_PATH = (PROJECT_ROOT / "data" / "behavior_validation" / "questionnaire_scoring"
            / "wayfinding_questionnaire_scored.csv")

# ===================== Read questionnaire CSV =====================
# Row 1 contains subscale labels; row 2 contains the actual column names.
# Match items by their explicit question numbers, not column positions.
df = pd.read_csv(IN_PATH, header=1, dtype={"Id": str})
ITEM_COLS = {i: str(i) for i in range(1, 23)}
item_cols = list(ITEM_COLS.values())
expected_cols = ["Id", *item_cols]
if len(df.columns) != len(expected_cols) or set(df.columns) != set(expected_cols):
    raise ValueError("Expected Id and question columns 1–22 in the second header row.")
if df["Id"].isna().any() or df["Id"].str.strip().eq("").any() or df["Id"].duplicated().any():
    raise ValueError("Missing or duplicate participant IDs.")

# ===================== Subscale mapping =====================
# Use the original scoring key. The first header row is descriptive only.
# Questions 8–15 belong to SA under this scoring key.
SUBSCALES = {
    "NO": [1, 2, 3, 6, 7, 16, 18, 19, 20, 21, 22],
    "DE": [4, 5, 17],
    "SA": [8, 9, 10, 11, 12, 13, 14, 15],
}

# ===================== Data validity checks =====================
df[item_cols] = df[item_cols].apply(
    pd.to_numeric,
    errors="coerce"
)

invalid = (
    df[item_cols].isna()
    | ~df[item_cols].ge(1)
    | ~df[item_cols].le(7)
)

if invalid.any().any():
    raise ValueError(
        f"Found {int(invalid.sum().sum())} missing or out-of-range (1–7) scores. "
        "Check the original questionnaire data."
    )

# ===================== Calculate subscale total and mean scores =====================
for subscale, items in SUBSCALES.items():
    cols = [ITEM_COLS[i] for i in items]

    df[f"{subscale}_sum"] = df[cols].sum(axis=1)
    df[f"{subscale}_mean"] = df[cols].mean(axis=1)

# ===================== Normalisation =====================
# NO: 11 items, range 11–77
# DE: 3 items, range 3–21
# SA: 8 items, range 8–56
#
# SA is reverse-normalised only when constructing the composite score.

df["NO_norm"] = (df["NO_sum"] - 11) / 66

df["DE_norm"] = (df["DE_sum"] - 3) / 18

df["SA_norm"] = (56 - df["SA_sum"]) / 48

# ===================== Composite Score =====================
df["Composite_score"] = df[
    ["NO_norm", "DE_norm", "SA_norm"]
].mean(axis=1)

# ===================== Export =====================
out_cols = [
    "Id",
    "NO_sum", "NO_mean",
    "DE_sum", "DE_mean",
    "SA_sum", "SA_mean",
    "NO_norm", "DE_norm", "SA_norm",
    "Composite_score",
]

os.makedirs(
    os.path.dirname(OUT_PATH),
    exist_ok=True
)

df[out_cols].to_csv(
    OUT_PATH,
    index=False,
    encoding="utf-8-sig"
)

print("Wayfinding questionnaire scoring finished.")
print("Number of participants:", len(df))
print(df[out_cols].head())

# ===================== Summary statistics =====================
print("\nScore summary:")
print(
    df[
        ["NO_sum", "DE_sum", "SA_sum", "Composite_score"]
    ].describe().round(4)
)
