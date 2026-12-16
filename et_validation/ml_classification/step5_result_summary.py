# -*- coding: utf-8 -*-
"""Step 5: audit and summarize subject-grouped classification results.

Run after both Step 4 scripts. No training or scaling. Includes confusion-matrix plotting.
All overall and task-wise CV statistics use five outer folds and ddof=1,
matching Step 4. Pooled OOF metrics are reported separately.
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

PROJECT_ROOT = Path(__file__).resolve().parents[3]
ROOT = PROJECT_ROOT / 'data' / 'et_validation' / 'ml_classification'
FIGURE_ROOT = PROJECT_ROOT / 'figure' / 'et_validation' / 'ml_classification' / 'confusion_matrices'
KEYS = ['task', 'scene', 'subject_id']
TASKS = [f'task{i}' for i in range(1, 7)]
FEATURE_SETS = ['fixation', 'saccade', 'pupil', 'fusion']
FEATURE_DIMS = dict(fixation=7, saccade=6, pupil=3, fusion=16)
MODELS = {'DNN': 'DNN_task16_200_0.002_0.2.csv', 'XGBoost': 'XGBoost_task16_1000_0.02_6.csv'}
FOLDS = list(range(1, 6))
METRICS = ['accuracy', 'precision_macro', 'recall_macro', 'f1_macro']


def read_csv(path, required):
    df = pd.read_csv(path, dtype={k: str for k in KEYS})
    missing = set(required) - set(df.columns)
    if missing:
        raise ValueError(f'Missing columns in {path}: {sorted(missing)}')
    return df


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_keys(df, keys, name):
    require(not df[keys].isna().any().any(), f'Missing keys: {name}')
    require(not df.duplicated(keys).any(), f'Duplicate keys: {name}')


def check_equal(actual, expected, name):
    try:
        np.testing.assert_allclose(np.asarray(actual, dtype=float), np.asarray(expected, dtype=float), rtol=1e-9, atol=1e-10)
    except AssertionError as exc:
        raise ValueError(f'Inconsistent values: {name}') from exc


def load_reference(root):
    samples = read_csv(root / 'common_samples' / 'et_features_common_samples.csv', KEYS)
    mapping = read_csv(root / 'cv_splits' / 'sample_fold_mapping.csv', KEYS + ['test_fold'])
    check_keys(samples, KEYS, 'Step 2')
    check_keys(mapping, KEYS, 'Step 3')
    ref = samples[KEYS].merge(mapping[KEYS + ['test_fold']], on=KEYS, how='outer', validate='one_to_one', indicator=True)
    require(ref['_merge'].eq('both').all(), 'Step 2 and Step 3 samples differ')
    ref = ref.drop(columns='_merge')
    require(ref.subject_id.str.fullmatch(r'P\d{2}').all(), 'Invalid participant IDs')
    require(set(ref.task) == set(TASKS), 'Expected six tasks')
    require(set(ref.test_fold) == set(FOLDS), 'Expected five folds')
    require(ref.groupby('subject_id').test_fold.nunique().eq(1).all(), 'Participant leakage in Step 3')
    for fold in FOLDS:
        tr, te = ref[ref.test_fold.ne(fold)], ref[ref.test_fold.eq(fold)]
        require(set(tr.task) == set(te.task) == set(TASKS), f'Missing task in fold {fold}')
    return ref.sort_values(KEYS).reset_index(drop=True)


def compute_metrics(y, pred):
    p, r, f, _ = precision_recall_fscore_support(y, pred, labels=TASKS, average='macro', zero_division=0)
    return dict(accuracy=accuracy_score(y, pred), precision_macro=p, recall_macro=r, f1_macro=f)


def class_metrics(y, pred):
    p, r, f, support = precision_recall_fscore_support(y, pred, labels=TASKS, zero_division=0)
    return pd.DataFrame(dict(task=TASKS, precision=p, recall=r, f1=f, support=support))


def mean_sd(table, columns):
    return {key: value for col in columns for key, value in [(col + '_mean', table[col].mean()), (col + '_std', table[col].std(ddof=1))]}


def analyze_model(root, model, ref):
    folder = root / model
    pred = read_csv(folder / f'{model}_oof_predictions.csv', KEYS + ['test_fold', 'feature_set', 'y_true', 'y_pred'])
    counts = ['train_samples', 'test_samples', 'train_subjects', 'test_subjects', 'subject_overlap']
    extra = ['best_epoch', 'inner_val_f1', 'inner_train_subjects', 'inner_val_subjects', 'inner_train_samples', 'inner_val_samples', 'inner_val_subject_ids'] if model == 'DNN' else []
    detail = read_csv(folder / f'{model}_fold_metrics.csv', ['model', 'feature_set', 'fold'] + counts + METRICS + extra)
    summary_cols = [f'{m}_{s}' for m in METRICS + (['best_epoch'] if model == 'DNN' else []) for s in ['mean', 'std']]
    original = read_csv(folder / MODELS[model], ['model', 'feature_set', 'n_samples_used'] + summary_cols)
    check_keys(pred, ['feature_set'] + KEYS, f'{model} OOF')
    check_keys(detail, ['feature_set', 'fold'], f'{model} fold metrics')
    check_keys(original, ['feature_set'], f'{model} summary')
    for table in [pred, detail, original]:
        require(set(table.feature_set) == set(FEATURE_SETS), f'{model}: unexpected feature sets')
    require(detail.model.eq(model).all() and original.model.eq(model).all(), f'{model}: model name mismatch')
    require(len(detail) == len(FEATURE_SETS)*len(FOLDS), f'{model}: incomplete fold results')
    require(original.n_samples_used.eq(len(ref)).all(), f'{model}: sample count mismatch')
    require(pred.y_true.eq(pred.task).all(), f'{model}: incorrect true labels')
    require(pred.y_pred.isin(TASKS).all(), f'{model}: invalid predicted labels')
    overall, fold_rows, class_rows, pooled, pooled_class, matrices, audits = [], [], [], [], [], [], []
    for feature in FEATURE_SETS:
        tag = dict(model=model, feature_set=feature)
        p = pred[pred.feature_set.eq(feature)].merge(ref, on=KEYS, how='outer', validate='one_to_one', suffixes=('', '_ref'), indicator=True)
        require(p['_merge'].eq('both').all(), f'{tag}: OOF sample keys differ from Step 3')
        require(p.test_fold.eq(p.test_fold_ref).all(), f'{tag}: OOF fold assignments differ from Step 3')
        d = detail[detail.feature_set.eq(feature)].set_index('fold')
        require(set(d.index) == set(FOLDS), f'{tag}: incomplete folds')
        feature_folds, feature_classes = [], []
        for fold in FOLDS:
            tr = ref[ref.test_fold.ne(fold)]
            te = p[p.test_fold.eq(fold)]
            overlap = set(tr.subject_id) & set(te.subject_id)
            require(not overlap, f'{tag}, fold {fold}: participant leakage')
            info = dict(train_samples=len(tr), test_samples=len(te), train_subjects=tr.subject_id.nunique(), test_subjects=te.subject_id.nunique(), subject_overlap=len(overlap))
            values = compute_metrics(te.y_true, te.y_pred)
            for key, val in {**info, **values}.items():
                check_equal(d.loc[fold, key], val, f'{tag}, fold {fold}, {key}')
            record = dict(**tag, fold=fold, **info, **values)
            if model == 'DNN':
                saved = d.loc[fold]
                ids = str(saved.inner_val_subject_ids).split(';')
                val_ids = set(ids)
                require(len(ids) == len(val_ids) and val_ids <= set(tr.subject_id), f'{tag}, fold {fold}: invalid inner validation participants')
                inner_val = tr[tr.subject_id.isin(val_ids)]
                inner_train = tr[~tr.subject_id.isin(val_ids)]
                require(set(inner_val.task) == set(inner_train.task) == set(TASKS), f'{tag}, fold {fold}: missing inner task')
                for key, val in dict(inner_train_subjects=inner_train.subject_id.nunique(), inner_val_subjects=inner_val.subject_id.nunique(), inner_train_samples=len(inner_train), inner_val_samples=len(inner_val)).items():
                    check_equal(saved[key], val, f'{tag}, fold {fold}, {key}')
                require(float(saved.best_epoch).is_integer() and 1 <= saved.best_epoch <= 200 and 0 <= saved.inner_val_f1 <= 1, f'{tag}, fold {fold}: invalid epoch or validation F1')
                record.update({k: saved[k] for k in extra})
            feature_folds.append(record)
            c = class_metrics(te.y_true, te.y_pred).assign(**tag, fold=fold)
            feature_classes.append(c)
        ftable = pd.DataFrame(feature_folds)
        ctable = pd.concat(feature_classes, ignore_index=True)
        summary = dict(**tag, n_features=FEATURE_DIMS[feature], n_samples_used=len(ref), n_subjects=ref.subject_id.nunique(), n_folds=len(FOLDS), **mean_sd(ftable, METRICS + (['best_epoch'] if model == 'DNN' else [])))
        old = original.set_index('feature_set').loc[feature]
        for key in summary_cols:
            check_equal(summary[key], old[key], f'{tag}, summary {key}')
        overall.append(summary)
        fold_rows.extend(feature_folds)
        for task in TASKS:
            c = ctable[ctable.task.eq(task)]
            class_rows.append(dict(**tag, task=task, support=int(c.support.sum()), **mean_sd(c, ['precision', 'recall', 'f1'])))
        pooled.append(dict(**tag, n_samples=len(p), **compute_metrics(p.y_true, p.y_pred)))
        pooled_class.append(class_metrics(p.y_true, p.y_pred).assign(**tag))
        cm = confusion_matrix(p.y_true, p.y_pred, labels=TASKS)
        saved_cm = pd.read_csv(folder / f'{model}_{feature}_confusion_matrix.csv', index_col='true_task')
        require(set(saved_cm.index) == set(saved_cm.columns) == set(TASKS), f'{tag}: invalid confusion matrix labels')
        check_equal(saved_cm.loc[TASKS, TASKS], cm, f'{tag}, confusion matrix')
        for i, true in enumerate(TASKS):
            for j, predicted in enumerate(TASKS):
                matrices.append(dict(**tag, true_task=true, predicted_task=predicted, count=int(cm[i,j]), row_proportion=cm[i,j]/cm[i].sum()))
        audits.append(dict(**tag, samples=len(p), participants=p.subject_id.nunique(), folds=len(FOLDS), subject_overlap=0, oof_keys='PASS', fold_mapping='PASS', fold_metrics='PASS', summary='PASS', confusion_matrix='PASS', inner_subjects='PASS' if model == 'DNN' else 'NOT_APPLICABLE'))
    return dict(classification_summary=pd.DataFrame(overall), classification_fold_metrics=pd.DataFrame(fold_rows), classification_task_metrics=pd.DataFrame(class_rows), classification_oof_metrics=pd.DataFrame(pooled), classification_oof_task_metrics=pd.concat(pooled_class, ignore_index=True), classification_confusion_matrices=pd.DataFrame(matrices), classification_audit=pd.DataFrame(audits))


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


def report_baselines(ref, output):
    distribution = ref.task.value_counts().reindex(TASKS).rename('n_samples').rename_axis('task').reset_index()
    distribution['proportion'] = distribution.n_samples / len(ref)
    distribution.to_csv(output / 'class_distribution.csv', index=False, encoding='utf-8-sig')
    save_baselines(ref, output)


def plot_confusion_matrices(table, figure_root, matrix_root):
    figure_root.mkdir(parents=True, exist_ok=True)
    matrix_root.mkdir(parents=True, exist_ok=True)
    for (model, feature), group in table.groupby(['model', 'feature_set']):
        for metric, suffix in [('count', 'counts'), ('row_proportion', 'normalised')]:
            matrix = group.pivot(index='true_task', columns='predicted_task', values=metric).loc[TASKS, TASKS]
            values = matrix.to_numpy(dtype=float)
            if metric == 'row_proportion':
                values *= 100
            matrix.to_csv(matrix_root / f'{model}_{feature}_{suffix}.csv', index_label='true_task')
            fig, ax = plt.subplots(figsize=(8, 7))
            vmax = 100 if metric == 'row_proportion' else max(1, values.max())
            im = ax.imshow(values, cmap='Blues', vmin=0, vmax=vmax)
            for i in range(len(TASKS)):
                for j in range(len(TASKS)):
                    label = f'{values[i,j]:.1f}%' if metric == 'row_proportion' else f'{values[i,j]:.0f}'
                    ax.text(j, i, label, ha='center', va='center', fontsize=12,
                            color='white' if values[i,j] > vmax * .55 else 'black')
            ticks = [f'Task {i}' for i in range(1, 7)]
            ax.set_xticks(range(6), ticks, rotation=30, ha='right')
            ax.set_yticks(range(6), ticks)
            ax.set_xlabel('Predicted task', fontsize=15)
            ax.set_ylabel('True task', fontsize=15)
            ax.set_title(f'{model} – {feature.capitalize()}')
            fig.colorbar(im, ax=ax, label='Percentage (%)' if metric == 'row_proportion' else 'Samples')
            fig.tight_layout()
            for ext in ['png', 'pdf']:
                fig.savefig(figure_root / f'{model}_{feature}_{suffix}.{ext}', dpi=300, bbox_inches='tight')
            plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--output', type=Path, default=None)
    parser.add_argument('--figure-output', type=Path, default=FIGURE_ROOT)
    args = parser.parse_args()
    ref = load_reference(args.root)
    results = [analyze_model(args.root, model, ref) for model in MODELS]
    output = args.output or args.root / 'classification_results'
    output.mkdir(parents=True, exist_ok=True)
    for name in results[0]:
        table = pd.concat([result[name] for result in results], ignore_index=True)
        table.to_csv(output / f'{name}.csv', index=False, encoding='utf-8-sig')
        if name == 'classification_summary':
            print(table[['model', 'feature_set', 'n_samples_used'] + [m + '_mean' for m in METRICS]].to_string(index=False))
        print(f'[SAVED] {name}.csv | rows={len(table)}')
    report_baselines(ref, output)
    model_table = pd.concat([r['classification_summary'] for r in results], ignore_index=True)
    metric_cols = [f'{m}_{stat}' for m in METRICS for stat in ['mean', 'std']]
    model_table = model_table[['model', 'feature_set'] + metric_cols]
    baseline_table = pd.read_csv(output / 'baseline_table.csv').rename(columns={'baseline': 'model'})
    baseline_table['model'] = baseline_table['model'].map({'majority': 'Majority-class baseline', 'uniform_chance': 'Balanced-chance baseline'})
    baseline_table['feature_set'] = 'not_applicable'
    combined = pd.concat([model_table, baseline_table[model_table.columns]], ignore_index=True)
    combined.to_csv(output / 'classification_summary_with_baselines.csv', index=False, encoding='utf-8-sig')
    plot_confusion_matrices(pd.concat([r['classification_confusion_matrices'] for r in results], ignore_index=True), args.figure_output, output / 'confusion_matrices')
    print(f'[PASS] Both models: {len(ref)} samples, {ref.subject_id.nunique()} participants, five shared folds')
    print(f'[OUTPUT] {output}')
    print(f'[FIGURES] {args.figure_output}')


if __name__ == '__main__':
    main()
