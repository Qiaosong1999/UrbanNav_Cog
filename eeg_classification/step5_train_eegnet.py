# -*- coding: utf-8 -*-

"""
EEGNet 5-fold training on NPY windows with subject-wise GroupKFold.

This script:
1. Automatically discovers all X_bin_*.npy files under results/eegnet_npy.
2. Trains EEGNet on each bin separately.
3. Uses subject-wise GroupKFold to avoid subject leakage.
4. Saves fold-level checkpoints and metrics.
5. Saves summary results for each bin.

Input
-----
results/eegnet_npy/
    X_bin_00.npy
    X_bin_01.npy
    ...
    y.npy
    subject_id.npy

Output
------
results/eegnet/<experiment_name>/
    bin_00/
        fold_01/
            best.pt
            fold_metrics.json
        ...
        summary_5fold.csv
        summary_mean_std.json
    bin_01/
        ...
"""

import json
import random
from pathlib import Path
from typing import Dict, Optional, List

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from sklearn.model_selection import GroupKFold
from sklearn.metrics import accuracy_score, precision_recall_fscore_support


# =========================================================
# Paths
# =========================================================
RESULT_ROOT = Path("results")
NPY_DIR = RESULT_ROOT / "eegnet_npy"

# =========================================================
# Settings
# =========================================================
BIN_KEYS = "AUTO"   # "AUTO" or ["bin_00", "bin_01"]

N_SPLITS = 5
NUM_CLASSES = 6

SEED = 42
BATCH_SIZE = 32
EPOCHS = 100
LR = 3e-3
KERNEL_LENGTH = 16
WEIGHT_DECAY = 1e-4

USE_CLASS_WEIGHTS = True
USE_AMP = True
NUM_WORKERS = 0
PIN_MEMORY = True

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

EXPERIMENT_NAME = f"{KERNEL_LENGTH}_{BATCH_SIZE}_{LR}_{WEIGHT_DECAY}_{EPOCHS}"
OUT_DIR = RESULT_ROOT / "eegnet" / EXPERIMENT_NAME


def set_seed(seed: int) -> None:
    """Set random seed."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class EEGNpyDataset(Dataset):
    """
    Dataset for EEG NPY arrays.

    X shape: (N, C, T)
    y shape: (N,)
    """

    def __init__(self, X, y: np.ndarray, indices: np.ndarray):
        self.X = X
        self.y = y
        self.indices = indices.astype(np.int64)

    def __len__(self) -> int:
        return int(self.indices.shape[0])

    def __getitem__(self, idx: int):
        i = int(self.indices[idx])
        x = self.X[i]  # (C, T)
        y = int(self.y[i])
        x = torch.from_numpy(np.asarray(x, dtype=np.float32)).unsqueeze(0)  # (1, C, T)
        return x, torch.tensor(y, dtype=torch.long)


class EEGNet(nn.Module):
    """EEGNet. Input shape: (B, 1, C, T)"""

    def __init__(
        self,
        num_classes: int,
        chans: int,
        samples: int,
        F1: int = 16,
        D: int = 2,
        F2: Optional[int] = None,
        kern_length: int = KERNEL_LENGTH,
        dropout: float = 0.25,
    ):
        super().__init__()

        if F2 is None:
            F2 = F1 * D

        self.conv1 = nn.Conv2d(
            1,
            F1,
            (1, kern_length),
            padding=(0, kern_length // 2),
            bias=False,
        )
        self.bn1 = nn.BatchNorm2d(F1)

        self.depthwise = nn.Conv2d(
            F1,
            F1 * D,
            (chans, 1),
            groups=F1,
            bias=False,
        )
        self.bn2 = nn.BatchNorm2d(F1 * D)

        self.pool1 = nn.AvgPool2d((1, 4), stride=(1, 4))
        self.drop1 = nn.Dropout(dropout)

        self.separable_dw = nn.Conv2d(
            F1 * D,
            F1 * D,
            (1, 16),
            padding=(0, 8),
            groups=F1 * D,
            bias=False,
        )
        self.separable_pw = nn.Conv2d(F1 * D, F2, (1, 1), bias=False)
        self.bn3 = nn.BatchNorm2d(F2)

        self.pool2 = nn.AvgPool2d((1, 4), stride=(1, 4))
        self.drop2 = nn.Dropout(dropout)

        with torch.no_grad():
            dummy = torch.zeros(1, 1, chans, samples)
            z = self._features(dummy)
            feat_dim = z.shape[-1]

        self.classifier = nn.Linear(feat_dim, num_classes)

    def _features(self, x):
        x = F.elu(self.bn1(self.conv1(x)))
        x = F.elu(self.bn2(self.depthwise(x)))
        x = self.drop1(self.pool1(x))
        x = F.elu(self.bn3(self.separable_pw(self.separable_dw(x))))
        x = self.drop2(self.pool2(x))
        return torch.flatten(x, start_dim=1)

    def forward(self, x):
        return self.classifier(self._features(x))


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader) -> Dict[str, float]:
    """Evaluate model on one loader."""
    model.eval()
    y_true_all = []
    y_pred_all = []

    for x, y in loader:
        x = x.to(DEVICE, non_blocking=True)
        y = y.to(DEVICE, non_blocking=True)

        logits = model(x)
        pred = torch.argmax(logits, dim=1)

        y_true_all.append(y.cpu().numpy())
        y_pred_all.append(pred.cpu().numpy())

    y_true = np.concatenate(y_true_all)
    y_pred = np.concatenate(y_pred_all)

    acc = accuracy_score(y_true, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="macro",
        zero_division=0,
    )

    return {
        "acc": float(acc),
        "macro_prec": float(prec),
        "macro_rec": float(rec),
        "macro_f1": float(f1),
    }


def compute_class_weights(y_train: np.ndarray, num_classes: int) -> torch.Tensor:
    """Compute class weights from the training split."""
    counts = np.bincount(y_train, minlength=num_classes).astype(np.float32)
    counts[counts == 0] = 1.0
    weights = counts.sum() / counts
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32)


def train_one_fold(
    fold_id: int,
    X,
    y: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    fold_out: Path,
):
    """Train one fold and save the best checkpoint."""
    ds_train = EEGNpyDataset(X, y, train_idx)
    ds_test = EEGNpyDataset(X, y, test_idx)

    x0, _ = ds_train[0]
    _, chans, samples = x0.shape

    dl_train = DataLoader(
        ds_train,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY,
        drop_last=False,
    )
    dl_test = DataLoader(
        ds_test,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY,
        drop_last=False,
    )

    model = EEGNet(
        num_classes=NUM_CLASSES,
        chans=chans,
        samples=samples,
    ).to(DEVICE)

    if USE_CLASS_WEIGHTS:
        weights = compute_class_weights(y[train_idx], NUM_CLASSES).to(DEVICE)
        criterion = nn.CrossEntropyLoss(weight=weights)
    else:
        criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=WEIGHT_DECAY,
    )

    use_amp = bool(USE_AMP and DEVICE == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_f1 = -1.0
    best_state = None

    for epoch in range(1, EPOCHS + 1):
        model.train()
        running_loss = 0.0
        n_samples = 0

        for x, y_batch in dl_train:
            x = x.to(DEVICE, non_blocking=True)
            y_batch = y_batch.to(DEVICE, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(x)
                loss = criterion(logits, y_batch)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += float(loss.item()) * x.size(0)
            n_samples += x.size(0)

        metrics = evaluate(model, dl_test)

        if metrics["macro_f1"] > best_f1:
            best_f1 = metrics["macro_f1"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if epoch == 1 or epoch % 5 == 0:
            train_loss = running_loss / max(1, n_samples)
            print(
                f"[Fold {fold_id:02d}] Epoch {epoch:03d} | "
                f"loss={train_loss:.4f} | "
                f"acc={metrics['acc']:.4f} | "
                f"macroF1={metrics['macro_f1']:.4f}"
            )

    fold_out.mkdir(parents=True, exist_ok=True)

    if best_state is not None:
        torch.save(best_state, fold_out / "best.pt")
        model.load_state_dict(best_state)

    final_metrics = evaluate(model, dl_test)

    with open(fold_out / "fold_metrics.json", "w", encoding="utf-8") as f:
        json.dump(final_metrics, f, ensure_ascii=False, indent=2)

    return final_metrics


def discover_bins(npy_dir: Path) -> List[str]:
    """Find all X_bin_*.npy and return sorted bin keys."""
    keys = []

    for path in npy_dir.glob("X_bin_*.npy"):
        stem = path.stem  # X_bin_00
        if stem.startswith("X_"):
            keys.append(stem[2:])  # bin_00

    def sort_key(key: str):
        try:
            return int(key.split("_")[-1])
        except Exception:
            return key

    return sorted(set(keys), key=sort_key)


def run_one_bin(bin_key: str, y: np.ndarray, subject_id: np.ndarray) -> None:
    """Run training for one bin."""
    x_path = NPY_DIR / f"X_{bin_key}.npy"
    if not x_path.exists():
        raise FileNotFoundError(x_path)

    X = np.load(x_path, mmap_mode="r")  # (N, C, T)

    n_total = int(y.shape[0])
    if X.shape[0] != n_total or subject_id.shape[0] != n_total:
        raise ValueError(
            f"[{bin_key}] Length mismatch: "
            f"X={X.shape[0]}, y={n_total}, subject_id={subject_id.shape[0]}"
        )

    run_root = OUT_DIR / bin_key
    run_root.mkdir(parents=True, exist_ok=True)

    gkf = GroupKFold(n_splits=N_SPLITS)

    all_rows: List[Dict[str, float]] = []
    fold_id = 0

    for train_idx, test_idx in gkf.split(np.zeros(n_total), y, groups=subject_id):
        fold_id += 1
        fold_out = run_root / f"fold_{fold_id:02d}"
        metrics = train_one_fold(fold_id, X, y, train_idx, test_idx, fold_out)
        all_rows.append({"fold": fold_id, **metrics})
        print(f"[{bin_key}] [Fold {fold_id:02d}] DONE -> {metrics}")

    df = pd.DataFrame(all_rows)
    df.to_csv(run_root / "summary_5fold.csv", index=False, encoding="utf-8-sig")

    mean_metrics = df[["acc", "macro_prec", "macro_rec", "macro_f1"]].mean().to_dict()
    std_metrics = df[["acc", "macro_prec", "macro_rec", "macro_f1"]].std(ddof=1).to_dict()

    summary = {
        "BIN_KEY": bin_key,
        "optimizer": "AdamW",
        "lr": LR,
        "weight_decay": WEIGHT_DECAY,
        "mean": mean_metrics,
        "std": std_metrics,
        "folds": all_rows,
    }

    with open(run_root / "summary_mean_std.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"\n[{bin_key}] ===== 5-fold results =====")
    print("Mean:", mean_metrics)
    print("Std :", std_metrics)
    print(f"[{bin_key}] [OK] Saved to: {run_root}\n")


def main() -> None:
    set_seed(SEED)

    if DEVICE == "cuda":
        torch.backends.cudnn.benchmark = True

    y_path = NPY_DIR / "y.npy"
    subject_path = NPY_DIR / "subject_id.npy"

    if not y_path.exists():
        raise FileNotFoundError(y_path)
    if not subject_path.exists():
        raise FileNotFoundError(subject_path)

    y = np.load(y_path)
    subject_id = np.load(subject_path)

    if BIN_KEYS == "AUTO":
        bins = discover_bins(NPY_DIR)
        if len(bins) == 0:
            raise FileNotFoundError(f"No X_bin_*.npy found in: {NPY_DIR}")
    else:
        bins = list(BIN_KEYS)

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("===== Bins to run =====")
    for bin_key in bins:
        print(" -", bin_key)
    print("=======================\n")

    for bin_key in bins:
        print(f"========== RUN {bin_key} ==========")
        run_one_bin(bin_key, y, subject_id)

    print("\nALL BINS DONE.")
    print(f"[OK] Results saved under: {OUT_DIR}")


if __name__ == "__main__":
    main()