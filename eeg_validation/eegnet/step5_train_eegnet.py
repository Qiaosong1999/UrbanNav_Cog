# -*- coding: utf-8 -*-
"""Step 5: Subject-disjoint EEGNet training using fixed Step 4 splits.
Requires numpy, pandas, scikit-learn and PyTorch (2.3+).
All metrics are fractions, not percentages. Test data are used only after
validation-based checkpoint selection. No resampling or additional averaging.
"""
from pathlib import Path
from typing import Optional
import hashlib
import json
import random

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

# 1. Project-relative configuration
PROJECT_ROOT = Path(__file__).resolve().parents[3]
BASE = PROJECT_ROOT / 'data' / 'eeg_validation' / 'eegnet'
USE_TEST_INPUT = False
SUFFIX = '_test' if USE_TEST_INPUT else ''
INPUT_DIR = BASE / ('step3_data_org' + SUFFIX)
SPLIT_DIR = BASE / ('step4_check' + SUFFIX)
FIXED_N = 5
N_SPLITS = 5
NUM_CLASSES = 6
LABELS = np.arange(NUM_CLASSES)
TASKS = [f'task{i}' for i in range(1, 7)]
BIN_KEYS = ['full', 'bin_00', 'bin_01', 'bin_02', 'bin_03', 'bin_04']
SEED = 42
BATCH_SIZE = 32
EPOCHS = 100
LR = 5e-3
WEIGHT_DECAY = 1e-4
KERNEL_LENGTH = 16
USE_CLASS_WEIGHTS = True
USE_AMP = True
NUM_WORKERS = 0
CHUNK_SIZE = 256
EPS_STD = 1e-6
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
OUT_DIR = BASE / (f'N_{FIXED_N}' + SUFFIX)
METRICS = ['acc', 'macro_prec', 'macro_rec', 'macro_f1']


def require(ok, message):
    if not ok:
        raise ValueError(message)


def save_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding='utf-8')


def csv(df, path):
    df.to_csv(path, index=False, encoding='utf-8-sig')


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


# 2. Load and validate the fixed outer/inner partitions.
def load_inputs():
    params = json.loads((SPLIT_DIR / 'split_parameters.json').read_text(encoding='utf-8'))
    require(params['fixed_n'] == FIXED_N and params['outer_splits'] == N_SPLITS, 'Step 4 configuration mismatch')
    require(params['label_map'] == dict(zip(TASKS, range(NUM_CLASSES))), 'Label map mismatch')
    for name, expected in params['input_hashes'].items():
        require(digest(INPUT_DIR / name) == expected, f'Step 3 file changed after splitting: {name}')
    y = np.load(INPUT_DIR / 'y.npy', allow_pickle=False)
    sub = np.load(INPUT_DIR / 'subject_id.npy', allow_pickle=False)
    meta = pd.read_csv(INPUT_DIR / 'meta.csv', dtype={'SampleID': str, 'subject_id': str}, keep_default_na=False)
    n = len(y)
    require(y.shape == (n,) and y.dtype.kind in 'iu' and set(y) == set(LABELS), 'Invalid labels')
    require(sub.shape == (n,) and sub.dtype.kind == 'U' and 'P77_2' not in sub, 'Invalid subject IDs')
    require(n == params['sample_count'] and len(np.unique(sub)) == params['subject_count'], 'Sample or subject count mismatch')
    require(len(meta) == n and np.array_equal(meta.global_index, np.arange(n)), 'Metadata row mismatch')
    require(np.array_equal(meta.y, y) and np.array_equal(meta.subject_id, sub), 'Metadata label/subject mismatch')
    require(meta.SampleID.is_unique and meta.FixedN.eq(FIXED_N).all(), 'Invalid sample metadata')
    seen = np.zeros(n, dtype=np.int64)
    folds = []
    for fold in range(1, N_SPLITS + 1):
        folder = SPLIT_DIR / 'folds' / f'fold_{fold:02d}'
        parts = []
        for name in ['train', 'val', 'test']:
            ix = np.load(folder / f'{name}_idx.npy', allow_pickle=False)
            require(ix.ndim == 1 and ix.dtype.kind in 'iu' and len(ix) > 0, f'Invalid {name} indices')
            require(np.all((ix >= 0) & (ix < n)), f'Out-of-range {name} indices')
            require(set(y[ix]) == set(LABELS), f'Fold {fold} {name}: missing class')
            parts.append(ix.astype(np.int64))
        tr, va, te = parts
        require(np.array_equal(np.sort(np.concatenate(parts)), np.arange(n)), f'Fold {fold}: incomplete or overlapping indices')
        groups = [set(sub[ix]) for ix in parts]
        require(not any(groups[i] & groups[j] for i in range(3) for j in range(i+1, 3)), f'Fold {fold}: subject leakage')
        seen[te] += 1
        counts = np.bincount(y[tr], minlength=NUM_CLASSES)
        weights = 1.0 / counts
        weights /= weights.mean()
        saved = np.load(folder / 'class_weights.npy', allow_pickle=False)
        require(saved.shape == (NUM_CLASSES,) and np.allclose(saved, weights, rtol=1e-6), f'Fold {fold}: class weight mismatch')
        folds.append((tr, va, te, saved.astype(np.float32)))
    require(np.all(seen == 1), 'Outer test coverage is not exactly once per sample')
    return y, sub, meta, folds, params


# 3. Fit channel-wise normalisation on training samples only.
def fit_normalisation(X, indices):
    total = np.zeros(X.shape[1], dtype=np.float64)
    squares = np.zeros_like(total)
    count = 0
    for start in range(0, len(indices), CHUNK_SIZE):
        block = np.asarray(X[indices[start:start+CHUNK_SIZE]], dtype=np.float64)
        require(np.isfinite(block).all(), 'Non-finite training EEG')
        total += block.sum(axis=(0, 2))
        squares += np.square(block).sum(axis=(0, 2))
        count += block.shape[0] * block.shape[2]
    mean = total / count
    sd = np.sqrt(np.maximum(squares / count - mean**2, 0))
    return mean.astype(np.float32), np.maximum(sd, EPS_STD).astype(np.float32)


class EEGNpyDataset(Dataset):
    def __init__(self, X, y, indices, mean, sd):
        self.X, self.y, self.indices = X, y, indices
        self.mean, self.sd = mean[:, None], sd[:, None]

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, k):
        i = int(self.indices[k])
        x = (np.asarray(self.X[i], dtype=np.float32) - self.mean) / self.sd
        return torch.from_numpy(x).unsqueeze(0), torch.tensor(int(self.y[i]), dtype=torch.long)


# 4. Original EEGNet architecture (same layers and hyperparameters).
class EEGNet(nn.Module):
    """Input: (B,1,C,T)"""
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

        self.conv1 = nn.Conv2d(1, F1, (1, kern_length),
                               padding=(0, kern_length // 2), bias=False)
        self.bn1 = nn.BatchNorm2d(F1)

        self.depthwise = nn.Conv2d(F1, F1 * D, (chans, 1),
                                   groups=F1, bias=False)
        self.bn2 = nn.BatchNorm2d(F1 * D)

        self.pool1 = nn.AvgPool2d((1, 4), stride=(1, 4))
        self.drop1 = nn.Dropout(dropout)

        self.separable_dw = nn.Conv2d(F1 * D, F1 * D, (1, 16),
                                      padding=(0, 8), groups=F1 * D, bias=False)
        self.separable_pw = nn.Conv2d(F1 * D, F2, (1, 1), bias=False)
        self.bn3 = nn.BatchNorm2d(F2)

        self.pool2 = nn.AvgPool2d((1, 4), stride=(1, 4))
        self.drop2 = nn.Dropout(dropout)

        self.eval()  # Shape inference must not update BatchNorm statistics.
        with torch.no_grad():
            dummy = torch.zeros(1, 1, chans, samples)
            z = self._features(dummy)
            feat_dim = z.shape[-1]

        self.classifier = nn.Linear(feat_dim, num_classes)
        self.train()

    def _features(self, x):
        x = F.elu(self.bn1(self.conv1(x)))
        x = F.elu(self.bn2(self.depthwise(x)))
        x = self.drop1(self.pool1(x))
        x = F.elu(self.bn3(self.separable_pw(self.separable_dw(x))))
        x = self.drop2(self.pool2(x))
        return torch.flatten(x, start_dim=1)

    def forward(self, x):
        return self.classifier(self._features(x))


# 5. Training and evaluation helpers.
def metrics_for(y_true, y_pred):
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=LABELS, average='macro', zero_division=0)
    return {'acc': float(accuracy_score(y_true, y_pred)), 'macro_prec': float(p), 'macro_rec': float(r), 'macro_f1': float(f)}


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    ys, probs = [], []
    for x, y in loader:
        logits = model(x.to(DEVICE, non_blocking=True))
        probs.append(torch.softmax(logits, dim=1).cpu().numpy())
        ys.append(y.numpy())
    true, prob = np.concatenate(ys), np.concatenate(probs)
    require(np.isfinite(prob).all(), 'Non-finite model predictions')
    pred = prob.argmax(axis=1)
    return metrics_for(true, pred), true, pred, prob


def save_confusion(path, true, pred, normalised=False):
    cm = confusion_matrix(true, pred, labels=LABELS)
    if normalised:
        cm = np.divide(cm, cm.sum(axis=1, keepdims=True), out=np.zeros_like(cm, dtype=float), where=cm.sum(axis=1, keepdims=True) != 0)
    df = pd.DataFrame(cm, index=TASKS, columns=TASKS)
    df.index.name = 'true_task / predicted_task'
    df.to_csv(path, encoding='utf-8-sig')


def train_one_fold(X, y, meta, fold, split, folder):
    tr, va, te, weights = split
    set_seed(SEED + fold)
    folder.mkdir(parents=True, exist_ok=False)
    mean, sd = fit_normalisation(X, tr)
    np.savez(folder / 'normalisation.npz', mean=mean, std=sd, train_count=len(tr))
    def loader(ix, shuffle=False):
        generator = torch.Generator().manual_seed(SEED + fold)
        return DataLoader(EEGNpyDataset(X, y, ix, mean, sd), batch_size=BATCH_SIZE,
                          shuffle=shuffle, num_workers=NUM_WORKERS, pin_memory=DEVICE.type == 'cuda',
                          drop_last=False, generator=generator)
    dl_tr, dl_va = loader(tr, True), loader(va)
    model = EEGNet(NUM_CLASSES, X.shape[1], X.shape[2]).to(DEVICE)
    criterion = nn.CrossEntropyLoss(weight=torch.as_tensor(weights, device=DEVICE) if USE_CLASS_WEIGHTS else None)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    amp = USE_AMP and DEVICE.type == 'cuda'
    scaler = torch.amp.GradScaler('cuda', enabled=amp)
    best_f1, best_epoch, best_state = -1.0, 0, None
    history = []
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss, total_weight = 0.0, 0.0
        for x, target in dl_tr:
            x, target = x.to(DEVICE, non_blocking=True), target.to(DEVICE, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(DEVICE.type, enabled=amp):
                loss = criterion(model(x), target)
            require(bool(torch.isfinite(loss).item()), f'Non-finite loss: fold {fold}, epoch {epoch}')
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            batch_weight = float(criterion.weight[target].sum().item()) if USE_CLASS_WEIGHTS else len(target)
            total_loss += float(loss.item()) * batch_weight
            total_weight += batch_weight
        val, _, _, _ = evaluate(model, dl_va)
        history.append({'epoch': epoch, 'train_loss': total_loss / total_weight, **{f'val_{k}': v for k,v in val.items()}})
        # Earliest epoch wins exact ties. No test score is consulted.
        if val['macro_f1'] > best_f1:
            best_f1, best_epoch = val['macro_f1'], epoch
            best_state = {k: v.detach().cpu().clone() for k,v in model.state_dict().items()}
        if epoch == 1 or epoch % 5 == 0 or epoch == EPOCHS:
            print(f'[Fold {fold:02d}] Epoch {epoch:03d}/{EPOCHS} | loss={history[-1]["train_loss"]:.4f} | val_acc={val["acc"]:.4f} | val_macro_f1={val["macro_f1"]:.4f}', flush=True)
    require(best_state is not None, 'No validation checkpoint selected')
    torch.save(best_state, folder / 'best.pt')
    csv(pd.DataFrame(history), folder / 'training_history.csv')
    model.load_state_dict(best_state)
    # The held-out test loader is first constructed and evaluated here.
    test, true, pred, prob = evaluate(model, loader(te))
    require(np.array_equal(true, y[te]), 'Test prediction order mismatch')
    majority = int(np.argmax(np.bincount(y[tr], minlength=NUM_CLASSES)))
    base = metrics_for(true, np.full_like(true, majority))
    result = {**test, 'best_epoch': best_epoch, 'best_val_macro_f1': best_f1,
              'train_samples': len(tr), 'val_samples': len(va), 'test_samples': len(te),
              'majority_label': majority, **{f'majority_{k}': v for k,v in base.items()},
              'uniform_expected_accuracy': 1 / NUM_CLASSES, 'uniform_expected_balanced_accuracy': 1 / NUM_CLASSES}
    save_json(folder / 'fold_metrics.json', result)
    predictions = meta.iloc[te].copy()
    predictions['fold'] = fold
    predictions['y_true'] = true
    predictions['y_pred'] = pred
    predictions['true_task'] = np.asarray(TASKS)[true]
    predictions['predicted_task'] = np.asarray(TASKS)[pred]
    for k in LABELS:
        predictions[f'prob_{TASKS[k]}'] = prob[:, k]
    csv(predictions, folder / 'test_predictions.csv')
    save_confusion(folder / 'confusion_matrix.csv', true, pred)
    save_confusion(folder / 'confusion_matrix_normalised.csv', true, pred, True)
    print(f'[Fold {fold:02d}] Test acc={test["acc"]:.4f}, macro-F1={test["macro_f1"]:.4f}, selected epoch={best_epoch}', flush=True)
    return result, predictions


# 6. Run each window with identical partitions; aggregate held-out predictions.
def run_one_bin(key, y, meta, folds):
    X = np.load(INPUT_DIR / f'X_{key}.npy', mmap_mode='r', allow_pickle=False)
    expected_t = 500 if key == 'full' else 100
    require(X.shape == (len(y), 32, expected_t) and X.dtype == np.float32, f'Invalid array: {key}')
    for start in range(0, len(y), CHUNK_SIZE):
        require(np.isfinite(X[start:start+CHUNK_SIZE]).all(), f'Non-finite data: {key}')
    root = OUT_DIR / key
    require(not root.exists(), f'Output exists; rename or remove before rerunning: {root}')
    root.mkdir(parents=True)
    rows, predictions = [], []
    for fold, split in enumerate(folds, 1):
        result, pred = train_one_fold(X, y, meta, fold, split, root / f'fold_{fold:02d}')
        rows.append({'fold': fold, **result})
        predictions.append(pred)
    df = pd.DataFrame(rows)
    csv(df, root / 'summary_5fold.csv')
    oof = pd.concat(predictions, ignore_index=True).sort_values('global_index').reset_index(drop=True)
    require(np.array_equal(oof.global_index, np.arange(len(y))) and np.array_equal(oof.y_true, y), 'Invalid OOF coverage')
    csv(oof, root / 'oof_predictions.csv')
    true, pred = oof.y_true.to_numpy(), oof.y_pred.to_numpy()
    save_confusion(root / 'confusion_matrix_counts.csv', true, pred)
    save_confusion(root / 'confusion_matrix_normalised.csv', true, pred, True)
    p,r,f,s = precision_recall_fscore_support(true, pred, labels=LABELS, zero_division=0)
    csv(pd.DataFrame({'task':TASKS, 'precision':p, 'recall':r, 'f1':f, 'support':s}), root/'oof_per_class_metrics.csv')
    baseline_cols = [f'majority_{k}' for k in METRICS] + ['uniform_expected_accuracy','uniform_expected_balanced_accuracy']
    summary = {'BIN_KEY':key, 'mean':df[METRICS].mean().to_dict(), 'std':df[METRICS].std(ddof=1).to_dict(),
               'baseline_mean':df[baseline_cols].mean().to_dict(), 'baseline_std':df[baseline_cols].std(ddof=1).to_dict(),
               'oof_metrics':metrics_for(true,pred), 'folds':rows, 'optimizer':'AdamW','lr':LR,'weight_decay':WEIGHT_DECAY}
    save_json(root / 'summary_mean_std.json', summary)
    print(f'[OK] {key} mean={summary["mean"]}, std={summary["std"]}', flush=True)


def main():
    require(N_SPLITS >= 2 and EPOCHS >= 1 and BATCH_SIZE >= 1, 'Invalid training configuration')
    y, sub, meta, folds, split_params = load_inputs()
    valid_keys = {'full', *[f'bin_{i:02d}' for i in range(5)]}
    require(len(BIN_KEYS) > 0 and len(set(BIN_KEYS)) == len(BIN_KEYS) and set(BIN_KEYS) <= valid_keys, 'Invalid BIN_KEYS')
    for key in BIN_KEYS:
        require((INPUT_DIR / f'X_{key}.npy').is_file(), f'Missing EEG array: {key}')
        require(not (OUT_DIR / key).exists(), f'Existing result directory: {OUT_DIR / key}')
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    config = {'fixed_n':FIXED_N, 'n_splits':N_SPLITS, 'seed':SEED, 'batch_size':BATCH_SIZE, 'epochs':EPOCHS,
              'lr':LR,'weight_decay':WEIGHT_DECAY,'kernel_length':KERNEL_LENGTH,'class_weights':USE_CLASS_WEIGHTS,
              'amp':USE_AMP and DEVICE.type=='cuda','torch_version':str(torch.__version__), 'device':str(DEVICE),
              'normalisation':'Per-channel training-only population mean/std, fitted separately for each window and fold',
              'checkpoint_selection':'Maximum validation macro-F1; earliest epoch breaks ties',
              'split_parameters':split_params,
              'split_hashes':{f'fold_{i:02d}/{name}_idx.npy':digest(SPLIT_DIR/'folds'/f'fold_{i:02d}'/f'{name}_idx.npy') for i in range(1,N_SPLITS+1) for name in ('train','val','test')}}
    path = OUT_DIR/'training_parameters.json'
    if path.exists():
        require(json.loads(path.read_text(encoding='utf-8')) == config, 'Training configuration differs from existing results; use a new OUT_DIR')
    else:
        save_json(path, config)
    print(f'[OK] {len(y)} samples | {len(np.unique(sub))} subjects | device={DEVICE}', flush=True)
    for key in BIN_KEYS:
        print(f'\n=== Training {key} ===', flush=True)
        run_one_bin(key, y, meta, folds)
    print(f'All requested windows completed: {OUT_DIR}')


if __name__ == '__main__':
    main()
