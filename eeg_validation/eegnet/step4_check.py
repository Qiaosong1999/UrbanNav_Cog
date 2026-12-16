# -*- coding: utf-8 -*-
"""Step 4: Validate EEGNet arrays and save subject-disjoint CV splits.
Requires numpy, pandas and scikit-learn >= 1.1.
No EEG normalisation, resampling, or class resampling is performed here.
"""
from pathlib import Path
import hashlib
import json
import shutil
import tempfile

import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import StratifiedGroupKFold

# 1. Project-relative paths and configuration
PROJECT_ROOT = Path(__file__).resolve().parents[3]
BASE = PROJECT_ROOT / 'data' / 'eeg_validation' / 'eegnet'
USE_TEST_INPUT = False
SUFFIX = '_test' if USE_TEST_INPUT else ''
INPUT_DIR = BASE / ('step3_data_org' + SUFFIX)
OUTPUT_DIR = BASE / ('step4_check' + SUFFIX)
FIXED_N = 5
N_SPLITS = 5
INNER_SPLITS = 5  # One inner fold is reserved for validation.
SEED = 42
MAX_SPLIT_ATTEMPTS = 50
CHUNK_SIZE = 256
TASKS = [f'task{i}' for i in range(1, 7)]
K = len(TASKS)
LABELS = np.arange(K)
C, T, WIN = 32, 500, 100


def require(ok, message):
    if not ok:
        raise ValueError(message)


def counts(y):
    return np.bincount(y, minlength=K)


def csv(df, path):
    df.to_csv(path, index=False, encoding='utf-8-sig')


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def validate_inputs():
    y = np.load(INPUT_DIR / 'y.npy', allow_pickle=False)
    sub = np.load(INPUT_DIR / 'subject_id.npy', allow_pickle=False)
    meta = pd.read_csv(INPUT_DIR / 'meta.csv', dtype={'SampleID': str, 'Subject': str, 'subject_id': str}, keep_default_na=False)
    members = pd.read_csv(INPUT_DIR / 'sample_members.csv', dtype=str, keep_default_na=False)
    n = len(y)
    require(y.ndim == 1 and y.dtype.kind in 'iu' and set(y) == set(LABELS), 'Invalid six-class labels')
    require(sub.shape == (n,) and sub.dtype.kind == 'U', 'Invalid subject array')
    require(all(s.strip() == s and s and s.upper() == s for s in sub), 'Invalid subject identifiers')
    require(not np.any(sub == 'P77_2'), 'P77_2 must be consolidated into P77')
    require(len(meta) == n and np.array_equal(meta.global_index, np.arange(n)), 'Metadata row order mismatch')
    require(np.array_equal(meta.y, y) and np.array_equal(meta.subject_id, sub) and np.array_equal(meta.Subject, sub), 'Metadata label/subject mismatch')
    require(np.array_equal(meta.Task, np.asarray(TASKS)[y]) and np.array_equal(meta.task_id, y+1), 'Task mapping mismatch')
    require(meta.SampleID.is_unique and meta.SampleID.ne('').all() and meta.FixedN.eq(FIXED_N).all(), 'Invalid SampleID or FixedN')
    require(len(members) == n*FIXED_N and members.SegmentID.is_unique and members.SegmentID.ne('').all(), 'Invalid or reused stimulus membership')
    require(set(members.SampleID) == set(meta.SampleID), 'Membership sample mismatch')
    require(members.groupby('SampleID').size().eq(FIXED_N).all(), 'Incorrect number of members')
    mi = pd.to_numeric(members.MemberIndex, errors='raise')
    require(mi.isin(range(1, FIXED_N+1)).all() and not members.duplicated(['SampleID','MemberIndex']).any(), 'Invalid member indices')
    keys = ['Subject', 'Task', 'ExperimentScene', 'OriginalRecordingID']
    joined = members.merge(meta[['SampleID', 'global_index', *keys]], on='SampleID', suffixes=('', '_sample'), validate='many_to_one')
    for key in keys:
        require(joined[key].eq(joined[key+'_sample']).all(), f'Membership mismatch: {key}')
    require(np.array_equal(pd.to_numeric(joined.global_index), joined.global_index_sample), 'Membership global index mismatch')
    mapping = json.loads((INPUT_DIR/'label_map.json').read_text(encoding='utf-8-sig'))
    require(mapping == dict(zip(TASKS, range(K))), 'Label map mismatch')
    windows = pd.read_csv(INPUT_DIR/'window_mapping.csv')
    require(windows.bin_key.tolist() == [f'bin_{i:02d}' for i in range(T//WIN)], 'Window mapping mismatch')
    for i, row in windows.iterrows():
        require((row.start_ms, row.end_ms_exclusive, row.first_sample_zero_based, row.last_sample_zero_based) == (i*200,(i+1)*200,i*WIN,(i+1)*WIN-1), 'Invalid window boundary')
    expected = {f'X_bin_{i:02d}.npy' for i in range(T//WIN)}
    require({p.name for p in INPUT_DIR.glob('X_bin_*.npy')} == expected, 'Missing or unexpected window arrays')
    full_path = INPUT_DIR/'X_full.npy'
    full = np.load(full_path, mmap_mode='r', allow_pickle=False) if full_path.exists() else None
    if full is not None:
        require(full.shape == (n,C,T) and full.dtype == np.float32, 'Invalid full array')
    for i in range(T//WIN):
        path = INPUT_DIR/f'X_bin_{i:02d}.npy'
        x = np.load(path, mmap_mode='r', allow_pickle=False)
        require(x.shape == (n,C,WIN) and x.dtype == np.float32, f'Invalid array: {path.name}')
        for start in range(0,n,CHUNK_SIZE):
            end = min(start+CHUNK_SIZE,n)
            block = x[start:end]
            require(np.isfinite(block).all(), f'NaN/Inf: {path.name}, rows {start}:{end}')
            if full is not None:
                require(np.array_equal(block,full[start:end,:,i*WIN:(i+1)*WIN]), f'Full/window mismatch: {path.name}, rows {start}:{end}')
        print(f'[OK] {path.name}: {x.shape}, all values finite')
    return y, sub, meta


def split_score(y, parts):
    # Compare each partition's class proportions to its parent population.
    target = counts(y)/len(y)
    return float(np.mean([np.abs(counts(y[p])/len(p)-target).sum() for p in parts]))


def choose_splits(y, sub):
    # Select splits using labels and group IDs only, never EEG or model scores.
    # Try deterministic seeds to ensure every train/validation/test contains all classes.
    best = None
    for attempt in range(MAX_SPLIT_ATTEMPTS):
        seed = SEED+attempt
        outer = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
        folds = list(outer.split(np.zeros(len(y)), y, sub))
        if any(np.any(counts(y[te]) == 0) or np.any(counts(y[dev]) == 0) for dev,te in folds):
            continue
        result = []
        scores = []
        for fold_id,(dev,te) in enumerate(folds,1):
            if len(np.unique(sub[dev])) < INNER_SPLITS:
                break
            inner = StratifiedGroupKFold(n_splits=INNER_SPLITS, shuffle=True, random_state=seed+1000+fold_id)
            candidates = []
            for tr_rel,va_rel in inner.split(np.zeros(len(dev)),y[dev],sub[dev]):
                if np.all(counts(y[dev[tr_rel]])>0) and np.all(counts(y[dev[va_rel]])>0):
                    score = split_score(y[dev],[tr_rel,va_rel]) + abs(len(va_rel)/len(dev)-1/INNER_SPLITS)
                    candidates.append((score, tr_rel, va_rel))
            if not candidates:
                break
            score,tr_rel,va_rel = min(candidates,key=lambda z:z[0])
            result.append((np.sort(dev[tr_rel]),np.sort(dev[va_rel]),np.sort(te)))
            scores.append(score)
        if len(result) != N_SPLITS:
            continue
        score = split_score(y,[z[2] for z in result]) + float(np.mean(scores))
        score += float(np.mean([abs(len(z[2])/len(y)-1/N_SPLITS) for z in result]))
        if best is None or score < best[0]:
            best = (score,seed,result)
    require(best is not None, 'No valid six-class subject-disjoint split found; inspect class coverage or adjust split settings')
    return best[1], best[2], best[0]


def baseline_metrics(y_test, majority):
    p = counts(y_test)/len(y_test)
    # Constant prediction; macro metrics explicitly include all six classes.
    return {'majority_accuracy':float(p[majority]), 'majority_macro_precision':float(p[majority]/K),
            'majority_macro_recall':1/K, 'majority_macro_f1':float(2*p[majority]/(1+p[majority])/K),
            'uniform_expected_accuracy':1/K, 'uniform_expected_macro_precision':1/K,
            'uniform_expected_macro_recall':1/K, 'uniform_expected_balanced_accuracy':1/K,
            'uniform_population_macro_f1':float(np.mean(2*p*(1/K)/(p+1/K)))}


def refresh_existing_baselines():
    """Refresh reports without changing any saved split or training metadata."""
    y, sub, meta = validate_inputs()
    params = json.loads((OUTPUT_DIR/'split_parameters.json').read_text(encoding='utf-8'))
    require(params['fixed_n']==FIXED_N and params['outer_splits']==N_SPLITS, 'Saved configuration mismatch')
    for name, expected in params['input_hashes'].items():
        require(digest(INPUT_DIR/name)==expected, f'Input changed: {name}')
    seen = np.zeros(len(y), dtype=int)
    rows = []
    for fold in range(1,N_SPLITS+1):
        folder = OUTPUT_DIR/'folds'/f'fold_{fold:02d}'
        tr,va,te = [np.load(folder/f'{name}_idx.npy',allow_pickle=False) for name in ('train','val','test')]
        parts = (tr,va,te)
        require(all(ix.ndim==1 and ix.dtype.kind in 'iu' and len(ix)>0 for ix in parts), 'Invalid indices')
        require(np.array_equal(np.sort(np.concatenate(parts)),np.arange(len(y))), 'Invalid saved partition')
        groups = [set(sub[ix]) for ix in parts]
        require(not any(groups[i]&groups[j] for i in range(3) for j in range(i+1,3)), 'Participant leakage')
        require(all(np.all(counts(y[ix])>0) for ix in parts), 'Missing class')
        w = 1/counts(y[tr]).astype(float); w /= w.mean()
        require(np.allclose(w,np.load(folder/'class_weights.npy',allow_pickle=False),rtol=1e-6), 'Class weights changed')
        seen[te] += 1
        majority = int(np.argmax(counts(y[tr])))
        rows.append({'fold':fold,'majority_task':TASKS[majority],'majority_label':majority,**baseline_metrics(y[te],majority)})
    require(np.all(seen==1), 'Invalid test coverage')
    baseline = pd.DataFrame(rows)
    metric_cols = list(baseline_metrics(y,0))
    csv(baseline,OUTPUT_DIR/'baseline_summary.csv')
    csv(pd.DataFrame({'metric':metric_cols,'mean':[baseline[k].mean() for k in metric_cols],
                      'std':[baseline[k].std(ddof=1) for k in metric_cols]}),OUTPUT_DIR/'baseline_mean_std.csv')
    print('[OK] Baselines refreshed. Saved folds, weights and split parameters unchanged.')


def main():
    if OUTPUT_DIR.exists():
        refresh_existing_baselines()
        return
    y,sub,meta = validate_inputs()
    n = len(y)
    print(f'[OK] {n} samples, {len(np.unique(sub))} subjects')
    seed,folds,score = choose_splits(y,sub)
    BASE.mkdir(parents=True,exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=OUTPUT_DIR.name+'_tmp_',dir=BASE))
    class_rows,fold_rows,baseline_rows = [],[],[]
    test_seen = np.zeros(n,dtype=int)
    try:
        overall = counts(y)
        dist = pd.DataFrame({'task':TASKS,'y':LABELS,'samples':overall,'share_pct':overall*100/n,
                             'subjects':[len(np.unique(sub[y==k])) for k in LABELS]})
        csv(dist,tmp/'class_distribution.csv')
        for fold,(tr,va,te) in enumerate(folds,1):
            parts = {'train':tr,'val':va,'test':te}
            require(np.array_equal(np.sort(np.concatenate(list(parts.values()))),np.arange(n)),f'Fold {fold}: incomplete or duplicate indices')
            groups = [set(sub[ix]) for ix in parts.values()]
            require(not any(groups[i]&groups[j] for i in range(3) for j in range(i+1,3)),f'Fold {fold}: subject leakage')
            test_seen[te] += 1
            out = tmp/'folds'/f'fold_{fold:02d}'
            out.mkdir(parents=True)
            row = {'fold':fold}
            for split,ix in parts.items():
                c = counts(y[ix])
                require(np.all(c>0),f'Fold {fold} {split}: missing class')
                np.save(out/f'{split}_idx.npy',ix.astype(np.int64))
                csv(meta.iloc[ix],out/f'{split}.csv')
                row[f'{split}_samples'] = len(ix)
                row[f'{split}_subjects'] = len(np.unique(sub[ix]))
                for k in LABELS:
                    class_rows.append({'fold':fold,'split':split,'task':TASKS[k],'y':k,'samples':c[k],
                                       'share_pct':100*c[k]/len(ix),'subjects':len(np.unique(sub[ix][y[ix]==k]))})
            c = counts(y[tr]).astype(float)
            w = 1/c
            w /= w.mean()  # Same mean-one inverse-frequency weighting as the old EEGNet code.
            np.save(out/'class_weights.npy',w.astype(np.float32))
            csv(pd.DataFrame({'task':TASKS,'y':LABELS,'train_samples':c.astype(int),'weight':w}),out/'class_weights.csv')
            majority = int(np.argmax(c))  # Deterministic tie-break: smallest label.
            baseline_rows.append({'fold':fold,'majority_task':TASKS[majority],'majority_label':majority,**baseline_metrics(y[te],majority)})
            fold_rows.append(row)
            print(f'[OK] Fold {fold:02d}: '+', '.join(f'{s}={len(ix)} samples/{len(np.unique(sub[ix]))} subjects' for s,ix in parts.items()))
        require(np.all(test_seen==1),'Outer test coverage must be exactly once per sample')
        csv(pd.DataFrame(fold_rows),tmp/'fold_summary.csv')
        csv(pd.DataFrame(class_rows),tmp/'fold_class_distribution.csv')
        baseline = pd.DataFrame(baseline_rows)
        csv(baseline,tmp/'baseline_summary.csv')
        metric_cols = list(baseline_metrics(y,0))
        csv(pd.DataFrame({'metric':metric_cols,'mean':[baseline[k].mean() for k in metric_cols],
                          'std':[baseline[k].std(ddof=1) for k in metric_cols]}),tmp/'baseline_mean_std.csv')
        params = {'fixed_n':FIXED_N,'outer_splits':N_SPLITS,'inner_splits':INNER_SPLITS,'seed_start':SEED,
                  'selected_seed':seed,'split_attempts':MAX_SPLIT_ATTEMPTS,'split_score':score,'sklearn_version':sklearn.__version__,
                  'sample_count':n,'subject_count':len(np.unique(sub)),'group':'subject_id','label_map':dict(zip(TASKS,range(K))),
                  'input_hashes':{name:digest(INPUT_DIR/name) for name in ['y.npy','subject_id.npy','meta.csv','sample_members.csv']},
                  'class_weights':'Inverse training class frequency, normalised to mean one',
                  'baseline_units':'Fractions (0 to 1); uniform macro-F1 is a population approximation, not finite-sample expectation',
                  'normalisation':'None; fit on training subset in Step 5 only',
                  'full_array_present':(INPUT_DIR/'X_full.npy').exists()}
        (tmp/'split_parameters.json').write_text(json.dumps(params,indent=2),encoding='utf-8')
        report = 'All integrity checks passed.\nAll five windows finite and aligned.\nEvery sample appears in exactly one outer test fold.\nNo subject overlaps within any fold.\nAll splits contain six classes.\n\n'+dist.to_string(index=False)+'\n\n'+pd.DataFrame(fold_rows).to_string(index=False)+'\n\n'+baseline.to_string(index=False)+'\n'
        (tmp/'check_report.txt').write_text(report,encoding='utf-8')
        tmp.rename(OUTPUT_DIR)
    except BaseException:
        shutil.rmtree(tmp,ignore_errors=True)
        raise
    print(f'\n[OK] Reports and splits saved to: {OUTPUT_DIR}')


if __name__ == '__main__':
    main()
