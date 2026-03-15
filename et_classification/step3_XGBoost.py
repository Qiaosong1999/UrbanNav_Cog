# -*- coding: utf-8 -*-
"""
Standard XGBoost baseline for subject-scene-level eye-tracking feature classification.

This script:
1. Loads the merged z-score-normalized subject-scene-level feature table.
2. Optionally excludes selected task labels.
3. Evaluates four feature sets:
   - fixation
   - saccade
   - pupil
   - fusion
4. Uses StratifiedKFold cross-validation.
5. Handles label imbalance using sample weights derived from class weights.
6. Exports one summary CSV containing all feature-set results.
"""

from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.utils.class_weight import compute_class_weight

from xgboost import XGBClassifier


CSV_PATH = Path("results") / "et_features" / "et_features_merged_zscore_no0.csv"
OUT_DIR = CSV_PATH.parent / "XGBoost"
OUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_NAME = "XGBoost"
EXCLUDE_TASKS = set()

N_ESTIMATORS = 1000
LEARNING_RATE = 0.02
MAX_DEPTH = 5
SUBSAMPLE = 0.9
COLSAMPLE_BYTREE = 0.9
MIN_CHILD_WEIGHT = 1.0
REG_LAMBDA = 1.0
N_JOBS = -1

N_SPLITS = 5
RANDOM_STATE = 42
PRINT_CLASS_COUNT_PER_FOLD = True

OUT_SUMMARY_CSV = OUT_DIR / f"{MODEL_NAME}_task16_{N_ESTIMATORS}_{LEARNING_RATE}_{MAX_DEPTH}.csv"

FEATURE_GROUPS = {
    "fixation": [
        "fix_freq_hz",
        "std_fix_freq_hz",
        "mean_fix_dur_ms",
        "std_fix_dur_ms",
        "fix_dispersion",
        "fix_std_x",
        "fix_std_y",
    ],
    "saccade": [
        "mean_sacc_dur_ms",
        "mean_sacc_amp",
        "mean_sacc_speed",
        "std_sacc_dur_ms",
        "std_sacc_amp",
        "std_sacc_speed",
    ],
    "pupil": [
        "mean_pupil",
        "std_pupil",
        "cv_pupil",
    ],
    "fusion": [
        "fix_freq_hz",
        "std_fix_freq_hz",
        "mean_fix_dur_ms",
        "std_fix_dur_ms",
        "fix_dispersion",
        "fix_std_x",
        "fix_std_y",
        "mean_sacc_dur_ms",
        "mean_sacc_amp",
        "mean_sacc_speed",
        "std_sacc_dur_ms",
        "std_sacc_amp",
        "std_sacc_speed",
        "mean_pupil",
        "std_pupil",
        "cv_pupil",
    ],
}

LABEL_COLUMN = "task"
KEY_COLUMNS = ["task", "scene", "subject_id"]


def check_min_class_count(y: np.ndarray, n_splits: int, class_names=None) -> None:
    """Check whether each class has enough samples for cross-validation."""
    unique, counts = np.unique(y, return_counts=True)
    too_small = unique[counts < n_splits]

    if len(too_small) == 0:
        return

    if class_names is None:
        raise ValueError(f"Some classes have fewer than {n_splits} samples: {list(too_small)}")

    invalid = []
    for class_id in too_small:
        count = int(counts[list(unique).index(class_id)])
        invalid.append((class_names[class_id], count))

    raise ValueError(f"Some classes have fewer than {n_splits} samples: {invalid}")


def format_fold_class_counts(y_test: np.ndarray, encoder: LabelEncoder) -> str:
    """Format class counts in the test split of one fold."""
    counts = np.bincount(y_test, minlength=len(encoder.classes_))
    return ", ".join(
        f"{encoder.classes_[i]}={int(counts[i])}" for i in range(len(encoder.classes_))
    )


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float, float, float]:
    """Compute accuracy, macro precision, macro recall, and macro F1."""
    accuracy = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="macro",
        zero_division=0,
    )
    return accuracy, precision, recall, f1


def make_sample_weights(y_train: np.ndarray, num_classes: int) -> np.ndarray:
    """Convert class weights into sample weights for the training split."""
    classes = np.arange(num_classes)
    class_weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=y_train,
    )
    class_weight_map = {class_id: class_weights[class_id] for class_id in classes}
    sample_weights = np.array([class_weight_map[int(label)] for label in y_train], dtype=np.float32)
    return sample_weights


def run_cross_validation(X: np.ndarray, y: np.ndarray, encoder: LabelEncoder):
    """Run StratifiedKFold cross-validation with XGBoost."""
    check_min_class_count(y, N_SPLITS, class_names=encoder.classes_)

    skf = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    accuracies = []
    precisions = []
    recalls = []
    f1_scores = []

    num_classes = len(encoder.classes_)

    for fold, (train_idx, test_idx) in enumerate(skf.split(X, y), start=1):
        y_train = y[train_idx]
        sample_weights = make_sample_weights(y_train, num_classes=num_classes)

        model = XGBClassifier(
            n_estimators=N_ESTIMATORS,
            learning_rate=LEARNING_RATE,
            max_depth=MAX_DEPTH,
            subsample=SUBSAMPLE,
            colsample_bytree=COLSAMPLE_BYTREE,
            min_child_weight=MIN_CHILD_WEIGHT,
            reg_lambda=REG_LAMBDA,
            objective="multi:softprob",
            num_class=num_classes,
            tree_method="hist",
            n_jobs=N_JOBS,
            random_state=RANDOM_STATE,
            eval_metric="mlogloss",
        )

        model.fit(
            X[train_idx],
            y_train,
            sample_weight=sample_weights,
        )

        y_pred = model.predict(X[test_idx])
        accuracy, precision, recall, f1 = compute_metrics(y[test_idx], y_pred)

        accuracies.append(accuracy)
        precisions.append(precision)
        recalls.append(recall)
        f1_scores.append(f1)

        if PRINT_CLASS_COUNT_PER_FOLD:
            print(f"    Fold {fold}: [test class counts] {format_fold_class_counts(y[test_idx], encoder)}")

        print(
            f"    Fold {fold}: "
            f"Acc={accuracy:.4f}, "
            f"P={precision:.4f}, "
            f"R={recall:.4f}, "
            f"F1={f1:.4f}"
        )

    return (
        np.array(accuracies),
        np.array(precisions),
        np.array(recalls),
        np.array(f1_scores),
    )


def main() -> None:
    print("[Load CSV]")
    df = pd.read_csv(CSV_PATH, low_memory=False)
    print(f"  rows: {len(df)} | cols: {len(df.columns)}")

    missing_key_columns = [col for col in KEY_COLUMNS if col not in df.columns]
    if missing_key_columns:
        raise ValueError(
            f"[Error] Missing key columns in merged CSV: {missing_key_columns}"
        )

    before_rows = len(df)
    if EXCLUDE_TASKS:
        df = df[~df[LABEL_COLUMN].astype(str).isin(EXCLUDE_TASKS)].copy()
    after_rows = len(df)

    print(f"\n[Exclude] {EXCLUDE_TASKS} | rows: {before_rows} -> {after_rows}")

    print("\n[Class distribution after exclusion]")
    print(df[LABEL_COLUMN].astype(str).value_counts().to_string())

    encoder = LabelEncoder()
    encoder.fit(df[LABEL_COLUMN].astype(str).values)

    print("\n[Classes]")
    print(list(encoder.classes_))
    print(f"Total samples: {len(df)}")

    print(
        f"\n========== {MODEL_NAME} | "
        f"{N_SPLITS}-fold StratifiedKFold | "
        f"Sample weights from class weights =========="
    )

    summary_rows = []

    for feature_set_name, feature_columns in FEATURE_GROUPS.items():
        print(f"\n[Feature set] {feature_set_name}")

        missing_columns = [col for col in feature_columns if col not in df.columns]
        if missing_columns:
            print(f"  [Skip] Missing columns: {missing_columns}")
            continue

        subset = df[feature_columns + [LABEL_COLUMN]].copy().dropna(axis=0)

        X = subset[feature_columns].values.astype(np.float32)
        y = encoder.transform(subset[LABEL_COLUMN].astype(str).values)

        print(f"  Used samples after dropna: {len(subset)}")

        accuracies, precisions, recalls, f1_scores = run_cross_validation(X, y, encoder)

        result_row = {
            "model": MODEL_NAME,
            "input_csv": CSV_PATH.name,
            "exclude_tasks": ",".join(sorted(EXCLUDE_TASKS)) if EXCLUDE_TASKS else "",
            "feature_set": feature_set_name,
            "n_samples_used": len(subset),
            "accuracy_mean": accuracies.mean(),
            "accuracy_std": accuracies.std(),
            "precision_macro_mean": precisions.mean(),
            "precision_macro_std": precisions.std(),
            "recall_macro_mean": recalls.mean(),
            "recall_macro_std": recalls.std(),
            "f1_macro_mean": f1_scores.mean(),
            "f1_macro_std": f1_scores.std(),
        }
        summary_rows.append(result_row)

        print(f"  -> Acc : {result_row['accuracy_mean']:.4f} ± {result_row['accuracy_std']:.4f}")
        print(f"  -> P   : {result_row['precision_macro_mean']:.4f} ± {result_row['precision_macro_std']:.4f}")
        print(f"  -> R   : {result_row['recall_macro_mean']:.4f} ± {result_row['recall_macro_std']:.4f}")
        print(f"  -> F1  : {result_row['f1_macro_mean']:.4f} ± {result_row['f1_macro_std']:.4f}")

    if summary_rows:
        summary_df = pd.DataFrame(summary_rows)
        summary_df.to_csv(OUT_SUMMARY_CSV, index=False)

        print("\n========== Summary ==========")
        print(summary_df.to_string(index=False))
        print(f"\n[Saved] {OUT_SUMMARY_CSV}")
    else:
        print("[Warning] No results were generated.")


if __name__ == "__main__":
    main()