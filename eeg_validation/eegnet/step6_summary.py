# -*- coding: utf-8 -*-
"""Step 6: Summarise independent EEGNet test predictions and plot confusion matrices.
Requires numpy, pandas, matplotlib and scikit-learn. No model training.
Fold means are unweighted; standard deviations use ddof=1. Pooled OOF
metrics are reported separately. All CSV metrics are fractions unless marked pct.
"""
from pathlib import Path
import json
import hashlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

PROJECT_ROOT = Path(__file__).resolve().parents[3]
USE_TEST_INPUT = False
FIXED_N = 5
SUFFIX = '_test' if USE_TEST_INPUT else ''
BASE = PROJECT_ROOT / 'data' / 'eeg_validation' / 'eegnet'
DATA_DIR = BASE / ('step3_data_org' + SUFFIX)
SPLIT_DIR = BASE / ('step4_check' + SUFFIX)
RESULT_ROOT = BASE / (f'N_{FIXED_N}' + SUFFIX)
OUT_DIR = RESULT_ROOT / 'summary'
FIGURE_DIR = PROJECT_ROOT / 'figure' / 'eeg_validation' / 'eegnet' / (f'N_{FIXED_N}' + SUFFIX)
WINDOW_KEYS = ['full', 'bin_00', 'bin_01', 'bin_02', 'bin_03', 'bin_04']
ALLOW_PARTIAL = False  # True permits a subset of completed windows.
N_SPLITS = 5
TASKS = [f'task{i}' for i in range(1, 7)]
LABELS = np.arange(6)
METRICS = ['acc', 'macro_prec', 'macro_rec', 'macro_f1']
DISPLAY = ['Accuracy', 'Macro-Precision', 'Macro-Recall', 'Macro-F1']
DPI = 300
FIG_SIZE = (8, 7)
FONT_SIZE = 16
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'DejaVu Sans'], 'font.size': FONT_SIZE, 'pdf.fonttype': 42})


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def save_csv(df, name):
    df.to_csv(OUT_DIR / name, index=False, encoding='utf-8-sig')


def metrics(true, pred):
    p, r, f, _ = precision_recall_fscore_support(true, pred, labels=LABELS, average='macro', zero_division=0)
    return dict(zip(METRICS, [float(np.mean(true == pred)), p, r, f]))


def verify_metrics(actual, expected, context):
    for k in actual:
        require(np.isclose(actual[k], expected[k], atol=1e-9, rtol=1e-7), f'{context}: {k} mismatch')


def window_label(key):
    if key == 'full':
        return '0–1000 ms (full)'
    i = int(key.split('_')[-1])
    return f'{200*i}–{200*(i+1)} ms'


def plot_matrix(matrix, key, normalised):
    fig, ax = plt.subplots(figsize=FIG_SIZE)
    image = ax.imshow(matrix, cmap='Blues', vmin=0, vmax=1 if normalised else max(1, matrix.max()))
    threshold = 0.5 if normalised else matrix.max()/2
    for i in LABELS:
        for j in LABELS:
            value = matrix[i, j]
            ax.text(j, i, f'{value:.1%}' if normalised else f'{value:,d}', ha='center', va='center', color='white' if value > threshold else 'black', fontsize=14)
    names = [f'Task {i}' for i in range(1, 7)]
    ax.set_xticks(LABELS, names, rotation=35, ha='right')
    ax.set_yticks(LABELS, names)
    ax.set_xlabel('Predicted task', fontweight='bold')
    ax.set_ylabel('True task', fontweight='bold')
    ax.set_title(window_label(key))
    cb = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    if normalised:
        from matplotlib.ticker import PercentFormatter
        cb.ax.yaxis.set_major_formatter(PercentFormatter(1))
    cb.set_label('Proportion' if normalised else 'Count')
    fig.tight_layout()
    stem = FIGURE_DIR / f'{key}_confusion_{"normalised" if normalised else "counts"}'
    for ext in ['png', 'pdf']:
        fig.savefig(stem.with_suffix('.'+ext), dpi=DPI, bbox_inches='tight')
    plt.close(fig)


def main():
    config = read_json(RESULT_ROOT / 'training_parameters.json')
    require(config['fixed_n'] == FIXED_N and config['n_splits'] == N_SPLITS, 'Training configuration mismatch')
    for name, expected in config['split_hashes'].items():
        require(digest(SPLIT_DIR / 'folds' / name) == expected, f'Split changed: {name}')
    for name, expected in config['split_parameters']['input_hashes'].items():
        require(digest(DATA_DIR / name) == expected, f'Input changed: {name}')
    y = np.load(DATA_DIR / 'y.npy', allow_pickle=False)
    sub = np.load(DATA_DIR / 'subject_id.npy', allow_pickle=False)
    meta = pd.read_csv(DATA_DIR / 'meta.csv', dtype={'SampleID': str, 'subject_id': str}, keep_default_na=False)
    require(len(meta) == len(y) == len(sub) and np.array_equal(meta.global_index, np.arange(len(y))) and np.array_equal(meta.y, y) and np.array_equal(meta.subject_id, sub), 'Input alignment mismatch')
    require(set(y) == set(LABELS), 'Missing task class')
    splits = []
    for fold in range(1, N_SPLITS+1):
        root = SPLIT_DIR / 'folds' / f'fold_{fold:02d}'
        tr, va, te = [np.load(root / f'{part}_idx.npy', allow_pickle=False) for part in ('train','val','test')]
        require(np.array_equal(np.sort(np.concatenate([tr, va, te])), np.arange(len(y))), f'Invalid partition: {fold}')
        groups = [set(sub[ix]) for ix in (tr, va, te)]
        require(not any(groups[i]&groups[j] for i in range(3) for j in range(i+1,3)), f'Subject leakage: {fold}')
        require(all(set(y[ix]) == set(LABELS) for ix in (tr, va, te)), f'Missing class: {fold}')
        splits.append((tr, va, te))
    require(np.array_equal(np.sort(np.concatenate([s[2] for s in splits])), np.arange(len(y))), 'Incomplete OOF coverage')
    keys = [k for k in WINDOW_KEYS if (RESULT_ROOT/k/'summary_mean_std.json').is_file()]
    missing = sorted(set(WINDOW_KEYS)-set(keys))
    require(keys and (ALLOW_PARTIAL or not missing), f'Missing completed windows: {missing}')
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    counts = np.bincount(y, minlength=6)
    save_csv(pd.DataFrame({'task': TASKS, 'samples': counts, 'share_pct': 100*counts/len(y), 'subjects':[len(np.unique(sub[y==i])) for i in LABELS]}), 'class_distribution.csv')
    baselines=[]
    for fold,(tr,va,te) in enumerate(splits,1):
        majority=int(np.argmax(np.bincount(y[tr], minlength=6)))
        p = np.bincount(y[te], minlength=6)/len(te)
        q = 1/6
        # Metrics of the expected confusion matrix, not a finite random simulation.
        baselines.append({'fold':fold,'majority_task':TASKS[majority], **metrics(y[te],np.full(len(te),majority)),
                          'uniform_expected_accuracy':q,'uniform_expected_balanced_accuracy':q,
                          'uniform_expected_macro_precision':q,'uniform_expected_macro_recall':q,
                          'uniform_population_macro_f1':float(np.mean(2*p*q/(p+q)))})
    base=pd.DataFrame(baselines)
    save_csv(base,'baseline_by_fold.csv')
    uniform_cols=['uniform_expected_accuracy','uniform_expected_macro_precision','uniform_expected_macro_recall','uniform_population_macro_f1']
    base_cols=METRICS+uniform_cols+['uniform_expected_balanced_accuracy']
    save_csv(pd.DataFrame({'metric':base_cols,'mean':[base[k].mean() for k in base_cols],'std':[base[k].std(ddof=1) for k in base_cols]}),'baseline_mean_std.csv')
    baseline_paper=[]
    for label,cols in [('Majority-class baseline',METRICS),('Balanced-chance baseline',uniform_cols)]:
        baseline_paper.append({'Time window':label,**{d:f'{base[k].mean():.4f} ± {base[k].std(ddof=1):.4f}' for k,d in zip(cols,DISPLAY)}})
    save_csv(pd.DataFrame(baseline_paper),'baseline_table.csv')
    all_folds=[]; numeric=[]; paper=[]; pooled=[]; per_class=[]
    for key in keys:
        root=RESULT_ROOT/key
        summary=read_json(root/'summary_mean_std.json')
        require(summary['BIN_KEY']==key, f'Window mismatch: {key}')
        oof=pd.read_csv(root/'oof_predictions.csv',dtype={'SampleID':str,'subject_id':str},keep_default_na=False).sort_values('global_index').reset_index(drop=True)
        require(np.array_equal(oof.global_index,np.arange(len(y))) and np.array_equal(oof.y_true,y) and np.array_equal(oof.SampleID,meta.SampleID) and np.array_equal(oof.subject_id,sub), f'OOF alignment mismatch: {key}')
        require(oof.y_pred.isin(LABELS).all(), f'Invalid predictions: {key}')
        fold_rows=[]
        for fold,(_,_,te) in enumerate(splits,1):
            part=oof.loc[oof.fold.eq(fold)]
            require(np.array_equal(part.global_index,np.sort(te)),f'Test indices mismatch: {key}/{fold}')
            m=metrics(part.y_true.to_numpy(),part.y_pred.to_numpy())
            stored=read_json(root/f'fold_{fold:02d}'/'fold_metrics.json')
            verify_metrics(m,stored,f'{key}/{fold}')
            verify_metrics({f'majority_{k}':base.iloc[fold-1][k] for k in METRICS},stored,f'{key}/{fold} baseline')
            fold_rows.append({'window':key,'time_window':window_label(key),'fold':fold,'test_samples':len(te),'best_epoch':stored['best_epoch'],**m})
        df=pd.DataFrame(fold_rows)
        all_folds.extend(fold_rows)
        mean=df[METRICS].mean(); sd=df[METRICS].std(ddof=1)
        verify_metrics(mean.to_dict(),summary['mean'],key+' mean')
        verify_metrics(sd.to_dict(),summary['std'],key+' std')
        numeric.append({'window':key,'time_window':window_label(key),**{f'{k}_{s}':float(v[k]) for s,v in [('mean',mean),('std',sd)] for k in METRICS}})
        paper.append({'Time window':window_label(key),**{d:f'{mean[k]:.4f} ± {sd[k]:.4f}' for k,d in zip(METRICS,DISPLAY)}})
        pred=oof.y_pred.to_numpy(dtype=int)
        pm=metrics(y,pred)
        verify_metrics(pm,summary['oof_metrics'],key+' pooled')
        pooled.append({'window':key,'time_window':window_label(key),**pm})
        p,r,f,s=precision_recall_fscore_support(y,pred,labels=LABELS,zero_division=0)
        per_class.extend({'window':key,'task':TASKS[i],'precision':p[i],'recall':r[i],'f1':f[i],'support':s[i]} for i in LABELS)
        cm=confusion_matrix(y,pred,labels=LABELS)
        norm=cm/cm.sum(axis=1,keepdims=True)
        for matrix,kind in [(cm,'counts'),(norm,'normalised')]:
            pd.DataFrame(matrix,index=TASKS,columns=TASKS).rename_axis('true_task / predicted_task').to_csv(OUT_DIR/f'{key}_confusion_{kind}.csv',encoding='utf-8-sig')
            plot_matrix(matrix,key,kind=='normalised')
        print(f'[OK] {key}: {len(y)} independent predictions, {N_SPLITS} folds')
    save_csv(pd.DataFrame(all_folds),'fold_metrics_all_windows.csv')
    save_csv(pd.DataFrame(numeric),'time_window_summary_numeric.csv')
    table=pd.DataFrame(paper)
    save_csv(table,'time_window_summary_mean_std.csv')
    save_csv(pd.concat([table,pd.DataFrame(baseline_paper)],ignore_index=True),'time_window_summary_with_baselines.csv')
    save_csv(pd.DataFrame(pooled),'oof_metrics_all_windows.csv')
    save_csv(pd.DataFrame(per_class),'oof_per_class_all_windows.csv')
    report={'fixed_n':FIXED_N,'samples':len(y),'subjects':len(np.unique(sub)),'completed_windows':keys,'missing_windows':missing,'folds':N_SPLITS,'units':'Fractions (0–1); class share_pct is percentage','summary':'Unweighted fold mean ± sample SD; pooled OOF metrics reported separately','confusion':'Pooled OOF, rows true and columns predicted; row-normalised','baseline':'Training majority predicted on each held-out test fold; uniform prediction metrics computed from expected confusion matrix per test fold; SD reflects fold composition, not random prediction variability','interpretation':'Descriptive only; no statistical ranking of time windows'}
    (OUT_DIR/'summary_report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print('\n'+table.to_string(index=False))
    print(f'\nResults: {OUT_DIR}\nFigures: {FIGURE_DIR}')


if __name__ == '__main__':
    main()
