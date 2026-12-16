# -*- coding: utf-8 -*-
"""Step 3: Organise fixed-count EEG averages into EEGNet-ready NPY arrays.

Requires Python 3, numpy, pandas and h5py. MATLAB v7.3 stores X_samples
(32, 500, N) in reversed HDF5 dimension order (N, 500, 32).
No normalisation, resampling, baseline correction or further averaging.
All windows share exactly the same sample order and labels.
"""
from pathlib import Path
import json
import shutil
import tempfile
import numpy as np
import pandas as pd
import h5py

# 1. Project-relative configuration
PROJECT_ROOT = Path(__file__).resolve().parents[3]
BASE = PROJECT_ROOT / 'data' / 'eeg_validation' / 'eegnet'
USE_TEST_INPUT = False
FIXED_N = 5
SAVE_FULL = True
TASKS = [f'task{i}' for i in range(1, 7)]
FS, C, T, WIN = 500, 32, 500, 100
SUFFIX = '_test' if USE_TEST_INPUT else ''
STEP2 = BASE / ('step2_fixed_epoch_average' + SUFFIX)
INPUT_DIR = STEP2 / f'N_{FIXED_N}'
OUTPUT_DIR = BASE / ('step3_data_org' + SUFFIX)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_csv(path, columns, numeric=()):
    df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding='utf-8-sig')
    require(set(columns).issubset(df.columns), f'{path}: missing {set(columns)-set(df.columns)}')
    for col in columns:
        require(df[col].str.strip().ne('').all(), f'{path}: empty {col}')
    for col in numeric:
        v = pd.to_numeric(df[col], errors='raise').to_numpy(dtype=float)
        require(np.isfinite(v).all() and (v >= 1).all() and (v == np.floor(v)).all(), f'{path}: invalid {col}')
        df[col] = v.astype(np.int64)
    return df


def safe_path(root, rel):
    path = (root / rel.replace('\\', '/')).resolve()
    require(path.is_relative_to(root.resolve()), f'Path outside input directory: {rel}')
    require(path.is_file(), f'Missing input file: {path}')
    return path


def main():
    # 2. Validate manifests and sample membership before loading EEG.
    keys = ['Subject', 'Task', 'ExperimentScene', 'OriginalRecordingID']
    a = read_csv(INPUT_DIR / 'step2_sample_manifest.csv',
                 ['SampleID', *keys, 'FixedN', 'FirstGlobalEpochIndex', 'LastGlobalEpochIndex', 'MATFile', 'MATRow'],
                 ['FixedN', 'FirstGlobalEpochIndex', 'LastGlobalEpochIndex', 'MATRow'])
    j = read_csv(INPUT_DIR / 'step2_sample_members.csv',
                 ['SampleID', 'SegmentID', *keys, 'MemberIndex', 'GlobalEpochIndex', 'StimulusIndex', 'MATFile', 'MATRow'],
                 ['MemberIndex', 'GlobalEpochIndex', 'StimulusIndex', 'MATRow'])
    require(len(a) > 0 and a.SampleID.is_unique, 'Empty or duplicate sample manifest')
    require(j.SegmentID.is_unique, 'Original stimulus reused')
    require(not j.duplicated(['MATFile', 'MATRow']).any(), 'Original MAT row reused')
    require(not a.duplicated(['MATFile', 'MATRow']).any(), 'Duplicate averaged MAT row')
    require(a.FixedN.eq(FIXED_N).all(), 'FixedN mismatch')
    require(set(a.Task) == set(TASKS), 'Expected all six tasks')
    require(not a.Subject.eq('P77_2').any(), 'P77_2 must be consolidated into P77')
    require(set(j.SampleID) == set(a.SampleID), 'Sample/member ID mismatch')
    require(len(j) == FIXED_N * len(a), 'Incorrect total membership count')
    require(not j.duplicated(['SampleID', 'MemberIndex']).any(), 'Duplicate member index')
    require(j.MemberIndex.between(1, FIXED_N).all(), 'Invalid member index')
    require(j.groupby('SampleID').size().eq(FIXED_N).all(), 'Incorrect members per sample')
    joined = j.merge(a[['SampleID', *keys, 'FirstGlobalEpochIndex', 'LastGlobalEpochIndex']], on='SampleID', suffixes=('', '_sample'), validate='many_to_one')
    for key in keys:
        require(joined[key].eq(joined[key+'_sample']).all(), f'Membership crosses {key}')
    require(joined.loc[joined.MemberIndex.eq(1), 'GlobalEpochIndex'].eq(joined.loc[joined.MemberIndex.eq(1), 'FirstGlobalEpochIndex']).all(), 'First epoch index mismatch')
    require(joined.loc[joined.MemberIndex.eq(FIXED_N), 'GlobalEpochIndex'].eq(joined.loc[joined.MemberIndex.eq(FIXED_N), 'LastGlobalEpochIndex']).all(), 'Last epoch index mismatch')
    summary = pd.read_csv(STEP2 / 'step2_task_summary.csv')
    expected = summary.loc[summary.FixedN.eq(FIXED_N)].set_index('Task').AveragedSamples
    counts = a.Task.value_counts().reindex(TASKS)
    require(expected.index.is_unique and counts.eq(expected.reindex(TASKS)).all(), 'Step 2 summary count mismatch')
    # Step 2 preserves channel order from Step 1 for every file. MATLAB string
    # arrays may not be directly readable via h5py; retain original order rather
    # than guessing a mapping from electrode names.
    a = a.sort_values(['Task', 'Subject', 'ExperimentScene', 'OriginalRecordingID', 'MATFile', 'MATRow'], kind='stable').reset_index(drop=True)
    a.insert(0, 'global_index', np.arange(len(a), dtype=np.int64))
    a['task_id'] = a.Task.map({t:i+1 for i,t in enumerate(TASKS)})
    a['y'] = a.task_id - 1
    a['subject_id'] = a.Subject
    j = j.merge(a[['SampleID', 'global_index']], on='SampleID', validate='many_to_one').sort_values(['global_index', 'MemberIndex'])
    # 3. Write to a temporary directory; publish only after all checks pass.
    require(not OUTPUT_DIR.exists(), f'Output already exists; rename or remove it before rerunning: {OUTPUT_DIR}')
    BASE.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=OUTPUT_DIR.name + '_tmp_', dir=BASE))
    arrays = {}
    N = len(a)
    try:
        if SAVE_FULL:
            arrays['full'] = np.lib.format.open_memmap(tmp/'X_full.npy', mode='w+', dtype=np.float32, shape=(N,C,T))
        for b in range(T//WIN):
            arrays[b] = np.lib.format.open_memmap(tmp/f'X_bin_{b:02d}.npy', mode='w+', dtype=np.float32, shape=(N,C,WIN))
        groups = a.groupby('MATFile', sort=False)
        for k, (rel, rows) in enumerate(groups, 1):
            path = safe_path(INPUT_DIR, rel)
            with h5py.File(path, 'r') as f:
                ds = f['X_samples']
                # MATLAB may omit a trailing singleton dimension (one sample).
                if ds.ndim == 2:
                    require(ds.shape == (T,C), f'{path}: unexpected shape {ds.shape}')
                    x = ds[()][None,:,:]
                else:
                    require(ds.ndim == 3 and ds.shape[1:] == (T,C), f'{path}: unexpected shape {ds.shape}')
                    x = ds[()]
                require(len(x) == len(rows), f'{path}: sample count mismatch')
                require(np.array_equal(np.sort(rows.MATRow.to_numpy()), np.arange(1,len(x)+1)), f'{path}: invalid MATRow coverage')
                times = np.asarray(f['segment_times_ms'][()]).reshape(-1)
                require(np.allclose(times, np.arange(T)*1000/FS, rtol=0, atol=1e-8) if len(times)==T else False, f'{path}: time axis mismatch')
                x = np.asarray(x[rows.MATRow.to_numpy()-1].transpose(0,2,1), dtype=np.float32)
                require(np.isfinite(x).all(), f'{path}: NaN or Inf in EEG')
                ix = rows.global_index.to_numpy()
                if SAVE_FULL:
                    arrays['full'][ix] = x
                for b in range(T//WIN):
                    arrays[b][ix] = x[:,:,b*WIN:(b+1)*WIN]
            if k % 100 == 0 or k == len(groups):
                print(f'[{k}/{len(groups)}] MAT files processed')
        for mm in arrays.values():
            mm.flush()
        arrays.clear()
        del mm
        np.save(tmp/'y.npy', a.y.to_numpy(dtype=np.int64))
        np.save(tmp/'subject_id.npy', a.Subject.to_numpy(dtype=str))
        a.to_csv(tmp/'meta.csv', index=False, encoding='utf-8-sig')
        j.to_csv(tmp/'sample_members.csv', index=False, encoding='utf-8-sig')
        # Preserve the authoritative MATLAB channel order and time axis.
        shutil.copy2(INPUT_DIR/'step2_parameters.mat', tmp/'step2_parameters.mat')
        dist = pd.DataFrame({'task':TASKS, 'y':range(6), 'samples':counts.to_numpy(dtype=int), 'share_pct':counts.to_numpy()*100/N, 'subjects':[a.loc[a.Task.eq(t),'Subject'].nunique() for t in TASKS]})
        dist.to_csv(tmp/'class_distribution.csv', index=False, encoding='utf-8-sig')
        (tmp/'label_map.json').write_text(json.dumps({t:i for i,t in enumerate(TASKS)}, indent=2), encoding='utf-8')
        windows = pd.DataFrame([{'bin_key':f'bin_{b:02d}', 'start_ms':b*200, 'end_ms_exclusive':(b+1)*200, 'first_sample_zero_based':b*WIN, 'last_sample_zero_based':(b+1)*WIN-1} for b in range(T//WIN)])
        windows.to_csv(tmp/'window_mapping.csv', index=False)
        report = {'fixed_n':FIXED_N, 'samples':N, 'members':len(j), 'subjects':int(a.Subject.nunique()), 'subjects_with_all_six_tasks':int(a.groupby('Subject').Task.nunique().eq(6).sum()), 'fs_hz':FS, 'channels':C, 'full_samples':T, 'window_samples':WIN, 'majority_class_pct':float(counts.max()*100/N), 'uniform_chance_pct':100/6, 'channel_order':'Preserved from Step 2; see step2_parameters.mat', 'normalisation':'None'}
        (tmp/'check_report.txt').write_text(json.dumps(report, indent=2)+'\n\n'+dist.to_string(index=False)+'\n', encoding='utf-8')
        tmp.rename(OUTPUT_DIR)
    except BaseException:
        arrays.clear()
        print(f'Build failed. Partial output (not published): {tmp}')
        raise
    print(dist.to_string(index=False))
    print(json.dumps(report, indent=2))
    print(f'Output: {OUTPUT_DIR}')


if __name__ == '__main__':
    main()
