# -*- coding: utf-8 -*-
"""Step 4: subject-grouped classification using the frozen Step 3 folds.
Run from the same directory as Steps 1-3. No global feature scaling.
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight

PROJECT_ROOT = Path(__file__).resolve().parents[3]
ROOT = PROJECT_ROOT / "data" / "et_validation" / "ml_classification"
CSV_PATH = ROOT / "common_samples" / "et_features_common_samples.csv"
FOLD_PATH = ROOT / "cv_splits" / "sample_fold_mapping.csv"
N_SPLITS = 5
RANDOM_STATE = 42
KEYS = ["task", "scene", "subject_id"]
TASKS = [f"task{i}" for i in range(1, 7)]
FEATURE_GROUPS = {
    "fixation": ["fix_freq_hz", "std_fix_freq_hz", "mean_fix_dur_ms",
                 "std_fix_dur_ms", "fix_dispersion", "fix_std_x", "fix_std_y"],
    "saccade": ["mean_sacc_dur_ms", "mean_sacc_amp", "mean_sacc_speed",
                "std_sacc_dur_ms", "std_sacc_amp", "std_sacc_speed"],
    "pupil": ["mean_pupil", "std_pupil", "cv_pupil"],
}
FEATURE_GROUPS["fusion"] = sum(list(FEATURE_GROUPS.values()), [])


def load_data(csv_path, fold_path):
    df = pd.read_csv(csv_path, dtype={k: str for k in KEYS})
    mapping = pd.read_csv(fold_path, dtype={k: str for k in KEYS})
    for table, name, required in [(df, "samples", KEYS + FEATURE_GROUPS["fusion"]),
                                  (mapping, "mapping", KEYS + ["test_fold"])]:
        if not set(required).issubset(table.columns):
            raise ValueError(f"Missing columns in {name}: {set(required)-set(table.columns)}")
        if table[KEYS].isna().any().any() or table.duplicated(KEYS).any():
            raise ValueError(f"Missing or duplicate keys in {name}")
        if not table.subject_id.str.fullmatch(r"P\d{2}").all():
            raise ValueError(f"Non-normalized participant IDs in {name}")
    df = df.merge(mapping[KEYS + ["test_fold"]], on=KEYS, how="outer",
                  validate="one_to_one", indicator=True)
    if not df["_merge"].eq("both").all():
        raise ValueError("Step 2 and Step 3 keys differ; regenerate fold mapping")
    df = df.drop(columns="_merge").sort_values(KEYS).reset_index(drop=True)
    folds = pd.to_numeric(df.test_fold, errors="raise")
    if not folds.isin(range(1, N_SPLITS+1)).all() or set(folds) != set(range(1, N_SPLITS+1)):
        raise ValueError("Unexpected fold IDs")
    df["test_fold"] = folds.astype(int)
    if df.groupby("subject_id").test_fold.nunique().ne(1).any():
        raise ValueError("Participant leakage in fold mapping")
    if set(df.task) != set(TASKS):
        raise ValueError("Expected all six tasks")
    cols = FEATURE_GROUPS["fusion"]
    df[cols] = df[cols].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(df[cols].to_numpy(dtype=float)).all():
        raise ValueError("Invalid features: rerun Step 2; no model-specific filtering")
    for fold in range(1, N_SPLITS+1):
        tr, te = df[df.test_fold.ne(fold)], df[df.test_fold.eq(fold)]
        if set(tr.subject_id) & set(te.subject_id):
            raise ValueError(f"Participant overlap in fold {fold}")
        if set(tr.task) != set(TASKS) or set(te.task) != set(TASKS):
            raise ValueError(f"Missing task in fold {fold}")
    return df


def metrics(y, pred):
    precision, recall, f1, _ = precision_recall_fscore_support(
        y, pred, labels=np.arange(len(TASKS)), average="macro", zero_division=0)
    return dict(accuracy=accuracy_score(y, pred), precision_macro=precision,
                recall_macro=recall, f1_macro=f1)


def scale_train_test(X_train, X_test):
    scaler = StandardScaler()
    return scaler.fit_transform(X_train).astype(np.float32), scaler.transform(X_test).astype(np.float32)


import random
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import StratifiedGroupKFold

MODEL_NAME = "DNN"
EPOCHS = 200
BATCH_SIZE = 64
LR = 2e-3
WEIGHT_DECAY = 1e-4
DROPOUT = 0.2
PRINT_EVERY = 10
INNER_SPLITS = 5
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
EXTRA_SUMMARY = ["best_epoch"]
SUMMARY_NAME = f"task16_{EPOCHS}_{LR}_{DROPOUT}"


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class MLP(nn.Module):
    def __init__(self, in_dim, num_classes, dropout=DROPOUT):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, 128), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Linear(128, 64), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Linear(64, num_classes))

    def forward(self, x):
        return self.net(x)


def setup_training(X, y, seed):
    set_seed(seed)
    model = MLP(X.shape[1], len(TASKS)).to(DEVICE)
    weights = compute_class_weight(class_weight="balanced", classes=np.arange(len(TASKS)), y=y)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=DEVICE))
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    loader = DataLoader(TensorDataset(torch.tensor(X, dtype=torch.float32),
                        torch.tensor(y, dtype=torch.long)), batch_size=BATCH_SIZE, shuffle=True)
    return model, criterion, optimizer, loader


def train_epoch(model, criterion, optimizer, loader):
    model.train()
    for xb, yb in loader:
        xb, yb = xb.to(DEVICE), yb.to(DEVICE)
        optimizer.zero_grad()
        loss = criterion(model(xb), yb)
        loss.backward()
        optimizer.step()


@torch.no_grad()
def predict(model, X):
    model.eval()
    return model(torch.tensor(X, dtype=torch.float32, device=DEVICE)).argmax(dim=1).cpu().numpy()


def fit_fold(X_train, y_train, groups, X_test, fold):
    # Choose the first deterministic inner fold containing all classes on both sides.
    # The same inner split is used for all feature sets; no outer test data is used.
    inner = StratifiedGroupKFold(n_splits=INNER_SPLITS, shuffle=True, random_state=RANDOM_STATE + fold)
    candidates = inner.split(X_train, y_train, groups)
    for itr, iva in candidates:
        if len(np.unique(y_train[itr])) == len(TASKS) and len(np.unique(y_train[iva])) == len(TASKS):
            break
    else:
        raise ValueError(f"No inner split with all classes in outer fold {fold}")
    if set(groups[itr]) & set(groups[iva]):
        raise RuntimeError("Inner participant overlap")
    Xi, Xv = scale_train_test(X_train[itr], X_train[iva])
    seed = RANDOM_STATE + fold
    model, criterion, optimizer, loader = setup_training(Xi, y_train[itr], seed)
    best_f1, best_epoch = -1.0, 1
    for epoch in range(1, EPOCHS+1):
        train_epoch(model, criterion, optimizer, loader)
        f1 = metrics(y_train[iva], predict(model, Xv))["f1_macro"]
        if f1 > best_f1:
            best_f1, best_epoch = f1, epoch
        if epoch == 1 or epoch == EPOCHS or epoch % PRINT_EVERY == 0:
            print(f"Fold {fold} | epoch {epoch}/{EPOCHS} | inner F1={f1:.4f} | best={best_epoch}", flush=True)
    # Reinitialize and refit using ALL outer training participants for the chosen epoch count.
    # Fit a fresh scaler on the full outer training fold, never on the outer test fold.
    Xt, Xe = scale_train_test(X_train, X_test)
    model, criterion, optimizer, loader = setup_training(Xt, y_train, seed)
    for _ in range(best_epoch):
        train_epoch(model, criterion, optimizer, loader)
    return predict(model, Xe), dict(best_epoch=best_epoch, inner_val_f1=best_f1,
        inner_train_subjects=len(set(groups[itr])), inner_val_subjects=len(set(groups[iva])),
        inner_train_samples=len(itr), inner_val_samples=len(iva),
        inner_val_subject_ids=";".join(sorted(set(groups[iva]))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=CSV_PATH)
    parser.add_argument("--folds", type=Path, default=FOLD_PATH)
    parser.add_argument("--output", type=Path, default=ROOT / MODEL_NAME)
    args = parser.parse_args()
    df = load_data(args.input, args.folds)
    args.output.mkdir(parents=True, exist_ok=True)
    encoder = LabelEncoder().fit(TASKS)
    y = encoder.transform(df.task)
    groups = df.subject_id.to_numpy()
    folds = df.test_fold.to_numpy()
    summaries, details, predictions = [], [], []
    print(f"[{MODEL_NAME}] {len(df)} samples; {df.subject_id.nunique()} participants")
    for feature_set, cols in FEATURE_GROUPS.items():
        X = df[cols].to_numpy(dtype=np.float64)
        oof = np.full(len(df), -1, dtype=int)
        records = []
        for fold in range(1, N_SPLITS+1):
            tr = np.flatnonzero(folds != fold)
            te = np.flatnonzero(folds == fold)
            if set(groups[tr]) & set(groups[te]):
                raise RuntimeError("Participant overlap")
            pred, extra = fit_fold(X[tr], y[tr], groups[tr], X[te], fold)
            oof[te] = pred
            record = dict(model=MODEL_NAME, feature_set=feature_set, fold=fold,
                          train_samples=len(tr), test_samples=len(te),
                          train_subjects=len(set(groups[tr])), test_subjects=len(set(groups[te])),
                          subject_overlap=0, **metrics(y[te], pred), **extra)
            records.append(record)
            print(record, flush=True)
        if (oof < 0).any():
            raise RuntimeError("Missing out-of-fold predictions")
        details.extend(records)
        result = pd.DataFrame(records)
        summary = dict(model=MODEL_NAME, input_csv=args.input.name, exclude_tasks="",
                       feature_set=feature_set, n_samples_used=len(df))
        for col in ["accuracy", "precision_macro", "recall_macro", "f1_macro"] + EXTRA_SUMMARY:
            summary[col+"_mean"] = result[col].mean()
            summary[col+"_std"] = result[col].std(ddof=1)
        summaries.append(summary)
        pred_table = df[KEYS + ["test_fold"]].copy()
        pred_table["feature_set"] = feature_set
        pred_table["y_true"] = encoder.inverse_transform(y)
        pred_table["y_pred"] = encoder.inverse_transform(oof)
        predictions.append(pred_table)
        cm = confusion_matrix(y, oof, labels=np.arange(len(TASKS)))
        pd.DataFrame(cm, index=encoder.classes_, columns=encoder.classes_).to_csv(
            args.output / f"{MODEL_NAME}_{feature_set}_confusion_matrix.csv", encoding="utf-8-sig", index_label="true_task")
    for table, suffix in [(pd.DataFrame(summaries), SUMMARY_NAME),
                          (pd.DataFrame(details), "fold_metrics"),
                          (pd.concat(predictions, ignore_index=True), "oof_predictions")]:
        table.to_csv(args.output / f"{MODEL_NAME}_{suffix}.csv", index=False, encoding="utf-8-sig")
    print(pd.DataFrame(summaries).to_string(index=False))


if __name__ == "__main__":
    main()
