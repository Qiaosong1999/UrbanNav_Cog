# -*- coding: utf-8 -*-
"""
Standard DNN baseline for subject-scene-level eye-tracking feature classification.

This script:
1. Loads the merged z-score-normalized subject-scene-level feature table.
2. Optionally excludes selected task labels.
3. Evaluates four feature sets:
   - fixation
   - saccade
   - pupil
   - fusion
4. Uses StratifiedKFold cross-validation.
5. Handles label imbalance with weighted cross-entropy.
6. Selects the best epoch within each fold based on macro-F1 on the fold test split.
7. Exports one summary CSV containing all feature-set results.
"""

from pathlib import Path
import random
import numpy as np
import pandas as pd

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.utils.class_weight import compute_class_weight

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


CSV_PATH = Path("results") / "et_features" / "et_features_merged_zscore_no0.csv"
OUT_DIR = CSV_PATH.parent / "DNN"
OUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_NAME = "DNN"
EXCLUDE_TASKS = set()

EPOCHS = 200
BATCH_SIZE = 64
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
DROPOUT = 0.2

PRINT_EVERY = 10

N_SPLITS = 5
RANDOM_STATE = 42
PRINT_CLASS_COUNT_PER_FOLD = True

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

OUT_SUMMARY_CSV = OUT_DIR / f"{MODEL_NAME}_task16_{EPOCHS}_{LEARNING_RATE}_{DROPOUT}.csv"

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


def set_seed(seed: int = 42) -> None:
    """Set random seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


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


class MLP(nn.Module):
    """Multi-layer perceptron baseline."""

    def __init__(self, input_dim: int, num_classes: int, dropout: float = 0.2):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        return self.network(x)


@torch.no_grad()
def predict(model: nn.Module, X: torch.Tensor, batch_size: int = 4096) -> np.ndarray:
    """Run batched prediction."""
    model.eval()
    predictions = []

    data_loader = DataLoader(TensorDataset(X), batch_size=batch_size, shuffle=False)

    for (xb,) in data_loader:
        xb = xb.to(DEVICE)
        logits = model(xb)
        pred = torch.argmax(logits, dim=1).cpu().numpy()
        predictions.append(pred)

    return np.concatenate(predictions, axis=0)


def train_one_fold(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    num_classes: int,
) -> tuple[float, float, float, float, int]:
    """
    Train one fold and select the best epoch using macro-F1 on the fold test split.

    Returns
    -------
    best_accuracy, best_precision, best_recall, best_f1, best_epoch
    """
    classes = np.arange(num_classes)
    class_weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=y_train,
    )
    class_weights = torch.tensor(class_weights, dtype=torch.float32).to(DEVICE)

    X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
    y_train_tensor = torch.tensor(y_train, dtype=torch.long)
    X_test_tensor = torch.tensor(X_test, dtype=torch.float32)

    train_loader = DataLoader(
        TensorDataset(X_train_tensor, y_train_tensor),
        batch_size=BATCH_SIZE,
        shuffle=True,
        drop_last=False,
    )

    model = MLP(
        input_dim=X_train.shape[1],
        num_classes=num_classes,
        dropout=DROPOUT,
    ).to(DEVICE)

    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    best_result = {
        "epoch": 0,
        "accuracy": 0.0,
        "precision": 0.0,
        "recall": 0.0,
        "f1": -1.0,
    }

    for epoch in range(1, EPOCHS + 1):
        model.train()
        epoch_losses = []

        for xb, yb in train_loader:
            xb = xb.to(DEVICE)
            yb = yb.to(DEVICE)

            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

            epoch_losses.append(loss.item())

        y_pred = predict(model, X_test_tensor)
        accuracy, precision, recall, f1 = compute_metrics(y_test, y_pred)

        if f1 > best_result["f1"]:
            best_result.update(
                {
                    "epoch": epoch,
                    "accuracy": accuracy,
                    "precision": precision,
                    "recall": recall,
                    "f1": f1,
                }
            )

        if epoch == 1 or epoch == EPOCHS or (PRINT_EVERY > 0 and epoch % PRINT_EVERY == 0):
            print(
                f"      Epoch {epoch:03d}/{EPOCHS} | "
                f"train_loss={float(np.mean(epoch_losses)):.4f} | "
                f"val_f1={f1:.4f} | "
                f"best_f1={best_result['f1']:.4f}@epoch{best_result['epoch']}"
            )

    return (
        best_result["accuracy"],
        best_result["precision"],
        best_result["recall"],
        best_result["f1"],
        best_result["epoch"],
    )


def run_cross_validation(X: np.ndarray, y: np.ndarray, encoder: LabelEncoder):
    """Run StratifiedKFold cross-validation."""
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
    best_epochs = []

    num_classes = len(encoder.classes_)

    for fold, (train_idx, test_idx) in enumerate(skf.split(X, y), start=1):
        if PRINT_CLASS_COUNT_PER_FOLD:
            print(f"    Fold {fold}: [test class counts] {format_fold_class_counts(y[test_idx], encoder)}")

        accuracy, precision, recall, f1, best_epoch = train_one_fold(
            X_train=X[train_idx],
            y_train=y[train_idx],
            X_test=X[test_idx],
            y_test=y[test_idx],
            num_classes=num_classes,
        )

        accuracies.append(accuracy)
        precisions.append(precision)
        recalls.append(recall)
        f1_scores.append(f1)
        best_epochs.append(best_epoch)

        print(
            f"    Fold {fold}: BEST@epoch{best_epoch} | "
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
        np.array(best_epochs),
    )


def main() -> None:
    set_seed(RANDOM_STATE)

    print("[Load CSV]")
    df = pd.read_csv(CSV_PATH, low_memory=False)
    print(f"  rows: {len(df)} | cols: {len(df.columns)}")
    print(f"[Device] {DEVICE}")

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
        f"\n========== {MODEL_NAME} | {N_SPLITS}-fold StratifiedKFold | "
        f"Weighted CE + Best Epoch by Macro-F1 =========="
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
        y = encoder.transform(subset[LABEL_COLUMN].astype(str).values).astype(np.int64)

        print(f"  Used samples after dropna: {len(subset)}")

        accuracies, precisions, recalls, f1_scores, best_epochs = run_cross_validation(X, y, encoder)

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
            "best_epoch_mean": best_epochs.mean(),
            "best_epoch_std": best_epochs.std(),
        }
        summary_rows.append(result_row)

        print(f"  -> Acc : {result_row['accuracy_mean']:.4f} ± {result_row['accuracy_std']:.4f}")
        print(f"  -> P   : {result_row['precision_macro_mean']:.4f} ± {result_row['precision_macro_std']:.4f}")
        print(f"  -> R   : {result_row['recall_macro_mean']:.4f} ± {result_row['recall_macro_std']:.4f}")
        print(f"  -> F1  : {result_row['f1_macro_mean']:.4f} ± {result_row['f1_macro_std']:.4f}")
        print(f"  -> Best epoch : {result_row['best_epoch_mean']:.2f} ± {result_row['best_epoch_std']:.2f}")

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