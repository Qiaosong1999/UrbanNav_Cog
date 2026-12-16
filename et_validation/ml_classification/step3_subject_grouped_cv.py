# -*- coding: utf-8 -*-
"""Step 3: generate shared subject-wise outer cross-validation splits.
Place at the same directory depth as Steps 1 and 2.
No feature scaling, model fitting, or test-fold model selection is performed.
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

PROJECT_ROOT = Path(__file__).resolve().parents[3]
ROOT = PROJECT_ROOT / 'data' / 'et_validation' / 'ml_classification'
INPUT_CSV = ROOT / 'common_samples' / 'et_features_common_samples.csv'
OUTPUT_ROOT = ROOT / 'cv_splits'
N_SPLITS = 5
RANDOM_STATE = 42
MAX_SPLIT_ATTEMPTS = 50
KEYS = ['task', 'scene', 'subject_id']
TASKS = [f'task{i}' for i in range(1, 7)]


def load_samples(path):
    df = pd.read_csv(path, encoding='utf-8-sig', dtype={key: 'string' for key in KEYS})
    missing = set(KEYS) - set(df.columns)
    if missing:
        raise ValueError(f'Missing key columns: {sorted(missing)}')
    df = df[KEYS].copy()
    for key in KEYS:
        if df[key].isna().any() or df[key].str.strip().eq('').any():
            raise ValueError(f'Missing or empty values in {key}')
        if not df[key].eq(df[key].str.strip()).all():
            raise ValueError(f'Unexpected whitespace in {key}')
    if not df['subject_id'].str.fullmatch(r'P\d{2}').all():
        raise ValueError('Participant IDs must be normalized to Pxx before CV.')
    if not df['scene'].str.fullmatch(r'scene-\d+').all():
        raise ValueError('Unexpected scene identifiers.')
    if set(df['task']) != set(TASKS):
        raise ValueError('The input must contain all six task labels and no unknown labels.')
    if df.duplicated(KEYS).any():
        raise ValueError('Duplicate task-scene-subject keys in input.')
    return df.sort_values(KEYS, kind='mergesort').reset_index(drop=True)


def build_splits(df, n_splits):
    groups = df['subject_id'].to_numpy(dtype=str)
    labels = df['task'].to_numpy(dtype=str)
    if not 2 <= n_splits <= len(set(groups)):
        raise ValueError('Invalid number of folds for available participants.')
    # Select a reproducible feasible split using labels and participant IDs only.
    # No EEG/eye-tracking features or model performance are used.
    splits = None
    for seed in range(RANDOM_STATE, RANDOM_STATE + MAX_SPLIT_ATTEMPTS):
        cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        candidate = list(cv.split(np.zeros(len(df)), labels, groups=groups))
        if all(set(labels[tr]) == set(labels[te]) == set(TASKS) for tr, te in candidate):
            splits = candidate
            break
    if splits is None:
        raise ValueError('No feasible stratified grouped split with all six classes.')
    print(f'Outer split seed: {seed}')
    fold_ids = np.zeros(len(df), dtype=int)
    test_hits = np.zeros(len(df), dtype=int)
    records = []
    for fold, (train_idx, test_idx) in enumerate(splits, 1):
        train_subjects = set(groups[train_idx])
        test_subjects = set(groups[test_idx])
        overlap = train_subjects & test_subjects
        if overlap:
            raise RuntimeError(f'Fold {fold}: participant leakage: {sorted(overlap)}')
        if set(train_idx) & set(test_idx) or len(train_idx) + len(test_idx) != len(df):
            raise RuntimeError(f'Fold {fold}: invalid sample partition.')
        fold_ids[test_idx] = fold
        test_hits[test_idx] += 1
        record = {'fold': fold, 'train_subjects': len(train_subjects), 'test_subjects': len(test_subjects),
                  'train_samples': len(train_idx), 'test_samples': len(test_idx), 'subject_overlap': len(overlap), 'split_seed': seed}
        for task in TASKS:
            record[f'train_{task}'] = int(np.sum(labels[train_idx] == task))
            record[f'test_{task}'] = int(np.sum(labels[test_idx] == task))
            if not record[f'train_{task}'] or not record[f'test_{task}']:
                raise ValueError(f'Fold {fold}: {task} missing from train or test. Review grouped CV design.')
        records.append(record)
    if not np.all(test_hits == 1) or not np.all(fold_ids > 0):
        raise RuntimeError('Each sample must appear in exactly one outer test fold.')
    samples = df.assign(test_fold=fold_ids)
    if not samples.groupby('subject_id')['test_fold'].nunique().eq(1).all():
        raise RuntimeError('A participant is assigned to multiple test folds.')
    subjects = (samples.groupby(['subject_id', 'test_fold'], as_index=False)
                .size().rename(columns={'size': 'n_samples'})
                .sort_values('subject_id').reset_index(drop=True))
    return subjects, samples, pd.DataFrame(records)


def baseline_tables(samples):
    """Calculate fold-specific majority and theoretical uniform baselines.

    Macro metrics are derived from the confusion matrix; undefined precision
    is set to zero, matching the trained-model evaluation. Uniform prediction
    uses expected counts, not a finite Monte Carlo draw.
    """
    rows = []
    k = len(TASKS)
    metrics = ['accuracy', 'precision_macro', 'recall_macro', 'f1_macro']

    def scores(cm):
        tp = np.diag(cm)
        actual = cm.sum(axis=1)
        predicted = cm.sum(axis=0)
        precision = np.divide(tp, predicted, out=np.zeros(k), where=predicted > 0)
        recall = np.divide(tp, actual, out=np.zeros(k), where=actual > 0)
        f1 = np.divide(2 * tp, actual + predicted, out=np.zeros(k), where=actual + predicted > 0)
        return dict(zip(metrics, [tp.sum() / cm.sum(), precision.mean(), recall.mean(), f1.mean()]))

    for fold in sorted(samples.test_fold.unique()):
        tr = samples[samples.test_fold.ne(fold)]
        te = samples[samples.test_fold.eq(fold)]
        train_counts = tr.task.value_counts().reindex(TASKS, fill_value=0).to_numpy(dtype=float)
        test_counts = te.task.value_counts().reindex(TASKS, fill_value=0).to_numpy(dtype=float)
        if (train_counts <= 0).any() or (test_counts <= 0).any():
            raise ValueError(f'Fold {fold}: missing class')
        majority_idx = int(np.argmax(train_counts))  # ties follow TASKS order
        majority_cm = np.zeros((k, k))
        majority_cm[:, majority_idx] = test_counts
        uniform_cm = np.repeat(test_counts[:, None] / k, k, axis=1)
        row = dict(fold=int(fold), majority_task=TASKS[majority_idx])
        for name, cm in [('majority', majority_cm), ('uniform_chance', uniform_cm)]:
            row.update({f'{name}_{metric}': value for metric, value in scores(cm).items()})
        rows.append(row)
    baseline = pd.DataFrame(rows)
    cols = [f'{name}_{metric}' for name in ['majority', 'uniform_chance'] for metric in metrics]
    summary = pd.DataFrame({'baseline': cols, 'mean': baseline[cols].mean().values,
                            'std': baseline[cols].std(ddof=1).values})
    # Wide table matching the manuscript's four performance columns.
    wide = []
    for name in ['majority', 'uniform_chance']:
        record = {'baseline': name}
        for metric in metrics:
            values = baseline[f'{name}_{metric}']
            record[f'{metric}_mean'] = values.mean()
            record[f'{metric}_std'] = values.std(ddof=1)
        wide.append(record)
    return baseline, summary, pd.DataFrame(wide)


def save_baselines(samples, output):
    baseline, summary, wide = baseline_tables(samples)
    for name, table in [('baseline_by_fold.csv', baseline), ('baseline_mean_std.csv', summary),
                        ('baseline_table.csv', wide)]:
        table.to_csv(output / name, index=False, encoding='utf-8-sig')
    print(wide.to_string(index=False))


def load_frozen_splits(df, output, n_splits):
    """Reuse the exact outer folds used by the already trained models."""
    mapping = pd.read_csv(output / 'sample_fold_mapping.csv', dtype={key: 'string' for key in KEYS})
    if not set(KEYS + ['test_fold']).issubset(mapping.columns) or mapping.duplicated(KEYS).any():
        raise ValueError('Invalid existing sample fold mapping')
    samples = df.merge(mapping[KEYS + ['test_fold']], on=KEYS, how='outer', validate='one_to_one', indicator=True)
    if not samples['_merge'].eq('both').all():
        raise ValueError('Current samples differ from frozen folds. Do not reuse old trained models.')
    samples = samples.drop(columns='_merge')
    folds = pd.to_numeric(samples.test_fold, errors='raise')
    if set(folds) != set(range(1, n_splits + 1)):
        raise ValueError('Existing mapping has unexpected folds')
    samples['test_fold'] = folds.astype(int)
    if not samples.groupby('subject_id').test_fold.nunique().eq(1).all():
        raise ValueError('Participant leakage in existing mapping')
    for fold in range(1, n_splits + 1):
        tr, te = samples[samples.test_fold.ne(fold)], samples[samples.test_fold.eq(fold)]
        if set(tr.task) != set(te.task) or set(te.task) != set(TASKS):
            raise ValueError(f'Fold {fold}: missing class')
    return samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=INPUT_CSV)
    parser.add_argument('--output', type=Path, default=OUTPUT_ROOT)
    parser.add_argument('--n-splits', type=int, default=N_SPLITS)
    parser.add_argument('--regenerate-splits', action='store_true', help='Create new folds; requires retraining both models.')
    args = parser.parse_args()
    df = load_samples(args.input)
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / 'sample_fold_mapping.csv').exists() and not args.regenerate_splits:
        samples = load_frozen_splits(df, args.output, args.n_splits)
        print('[PASS] Existing fold mapping preserved; no retraining required.')
    else:
        subjects, samples, summary = build_splits(df, args.n_splits)
        for name, table in [('subject_fold_mapping.csv', subjects), ('sample_fold_mapping.csv', samples), ('fold_summary.csv', summary)]:
            table.to_csv(args.output / name, index=False, encoding='utf-8-sig')
        print('[WARNING] New folds generated. Retrain both models before Step 5.')
        print(summary.to_string(index=False))
    distribution = (samples.groupby('task').size().reindex(TASKS)
                    .rename('n_samples').reset_index())
    distribution['proportion'] = distribution.n_samples / len(samples)
    distribution.to_csv(args.output / 'class_distribution.csv', index=False, encoding='utf-8-sig')
    fold_rows = []
    for fold in range(1, args.n_splits + 1):
        tr, te = samples[samples.test_fold.ne(fold)], samples[samples.test_fold.eq(fold)]
        for split, part in [('train', tr), ('test', te)]:
            for task in TASKS:
                count = int(part.task.eq(task).sum())
                fold_rows.append(dict(fold=fold, split=split, task=task, n_samples=count,
                                      proportion=count / len(part)))
    pd.DataFrame(fold_rows).to_csv(args.output / 'fold_class_distribution.csv', index=False, encoding='utf-8-sig')
    save_baselines(samples, args.output)
    print(f'{args.n_splits} folds | {samples.subject_id.nunique()} participants | {len(samples)} samples')
    print(f'Output: {args.output}')
    print('[PASS] No participant overlap; every sample is tested exactly once.')


if __name__ == '__main__':
    main()
