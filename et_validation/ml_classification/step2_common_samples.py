# -*- coding: utf-8 -*-
"""Step 2: integrate common eye-tracking samples and report quality.

Place beside Step 1 in code/et_validation/ml_classification/.
No normalisation or cross-validation is performed here.
"""
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[3]
FEATURE_ROOT = PROJECT_ROOT / 'data' / 'et_validation' / 'ml_classification' / 'et_features'
OUTPUT_ROOT = FEATURE_ROOT.parent / 'common_samples'
KEYS = ['task', 'scene', 'subject_id']
TASKS = [f'task{i}' for i in range(1, 7)]
FIXATION = ['fix_freq_hz', 'std_fix_freq_hz', 'mean_fix_dur_ms', 'std_fix_dur_ms', 'fix_dispersion', 'fix_std_x', 'fix_std_y']
PUPIL = ['mean_pupil', 'std_pupil', 'cv_pupil']
SACCADE = ['mean_sacc_dur_ms', 'std_sacc_dur_ms', 'mean_sacc_amp', 'std_sacc_amp', 'mean_sacc_speed', 'std_sacc_speed']
FEATURE_SETS = {'fixation': FIXATION, 'pupil': PUPIL, 'saccade': SACCADE}
MODEL_FEATURES = FIXATION + PUPIL + SACCADE
# Retain these descriptive metrics, but do not use them as classifiers or QC gates.
EXTRA = {'fixation': ['fix_count'], 'pupil': [], 'saccade': ['sacc_count', 'sacc_freq_hz']}
OUTPUT_COLUMNS = KEYS + ['fix_count'] + FIXATION + PUPIL + ['sacc_count', 'sacc_freq_hz', 'mean_sacc_dur_ms', 'std_sacc_dur_ms', 'mean_sacc_amp', 'std_sacc_amp', 'mean_sacc_speed', 'std_sacc_speed']


def save(df, path):
    df.to_csv(path, index=False, encoding='utf-8-sig')


def load_table(name, feature_root):
    path = feature_root / f'{name}_features_subject_scene_all_tasks.csv'
    df = pd.read_csv(path, encoding='utf-8-sig', dtype={key: 'string' for key in KEYS})
    cols = KEYS + EXTRA[name] + FEATURE_SETS[name]
    missing = set(cols) - set(df.columns)
    if missing:
        raise ValueError(f'{path}: missing columns {sorted(missing)}')
    df = df[cols].copy()
    for key in KEYS:
        df[key] = df[key].str.strip()
        if df[key].isna().any() or df[key].eq('').any():
            raise ValueError(f'{path}: missing or empty {key}')
    if not df['task'].isin(TASKS).all():
        raise ValueError(f'{path}: unexpected task labels')
    if not df['scene'].str.fullmatch(r'scene-\d+').all():
        raise ValueError(f'{path}: unexpected scene identifiers')
    if not df['subject_id'].str.fullmatch(r'P\d{2}', case=False).all():
        raise ValueError(f'{path}: unexpected participant identifiers')
    df['subject_id'] = df['subject_id'].str.upper()
    if df.duplicated(KEYS).any():
        raise ValueError(f'{path}: duplicate task/scene/subject keys')
    issues = []
    for col in EXTRA[name] + FEATURE_SETS[name]:
        raw = df[col]
        numeric = pd.to_numeric(raw, errors='coerce')
        arr = numeric.to_numpy(dtype=float, na_value=np.nan)
        issues.append({'modality': name, 'feature': col, 'used_for_classification': col in FEATURE_SETS[name],
                       'missing': int(raw.isna().sum()), 'non_numeric': int((raw.notna() & numeric.isna()).sum()),
                       'infinite': int(np.isinf(arr).sum()), 'negative': int((arr < 0).sum()),
                       'zero': int((arr == 0).sum())})
        df[col] = arr
    df[f'has_{name}'] = True
    return df, issues


def run(feature_root=FEATURE_ROOT, output_root=OUTPUT_ROOT):
    tables, issues = {}, []
    for name in FEATURE_SETS:
        tables[name], report = load_table(name, feature_root)
        issues.extend(report)
    merged = tables['fixation'].merge(tables['pupil'], on=KEYS, how='outer', validate='one_to_one')
    merged = merged.merge(tables['saccade'], on=KEYS, how='outer', validate='one_to_one')
    merged = merged.sort_values(KEYS).reset_index(drop=True)
    presence = pd.DataFrame({name: merged[f'has_{name}'].eq(True) for name in FEATURE_SETS})
    complete = presence.all(axis=1)
    finite = pd.DataFrame(np.isfinite(merged[MODEL_FEATURES].to_numpy(dtype=float)), columns=MODEL_FEATURES, index=merged.index)
    keep = complete & finite.all(axis=1)
    common = merged.loc[keep, OUTPUT_COLUMNS].reset_index(drop=True)
    if common.empty:
        raise RuntimeError('No common valid samples')
    excluded = merged.loc[~keep, KEYS].copy()
    for i in excluded.index:
        missing = [name for name in FEATURE_SETS if not presence.at[i, name]]
        invalid = [col for name, cols in FEATURE_SETS.items() if presence.at[i, name] for col in cols if not finite.at[i, col]]
        excluded.loc[i, 'missing_modalities'] = ';'.join(missing)
        excluded.loc[i, 'invalid_features'] = ';'.join(invalid)
        excluded.loc[i, 'reason'] = ';'.join(([ 'missing_modality'] if missing else []) + (['non_finite_feature'] if invalid else []))
    excluded = excluded.reindex(columns=KEYS + ['missing_modalities', 'invalid_features', 'reason'])
    summary = []
    for task in TASKS + ['all']:
        mask = merged['task'].eq(task) if task != 'all' else pd.Series(True, index=merged.index)
        selected = common[common['task'].eq(task)] if task != 'all' else common
        n_union = int(mask.sum())
        summary.append({'task': task, **{f'n_{name}': int((mask & presence[name]).sum()) for name in FEATURE_SETS},
                        'n_union': n_union, 'n_matched': int((mask & complete).sum()),
                        'n_common_valid': len(selected), 'n_excluded': n_union - len(selected),
                        'retention_pct': 100 * len(selected) / n_union if n_union else np.nan,
                        'n_subjects': selected['subject_id'].nunique(), 'n_scenes': selected['scene'].nunique()})
    summary = pd.DataFrame(summary)
    if set(common['task']) != set(TASKS):
        raise RuntimeError('At least one task has no common valid samples')
    output_root.mkdir(parents=True, exist_ok=True)
    save(common, output_root / 'et_features_common_samples.csv')
    save(excluded, output_root / 'et_features_excluded_samples.csv')
    save(summary, output_root / 'et_features_task_summary.csv')
    save(pd.DataFrame(issues), output_root / 'et_features_quality_report.csv')
    print(summary.to_string(index=False))
    print(f'\nOutput: {output_root}')
    print(f'Classification features: {len(MODEL_FEATURES)}; retained descriptive metrics: 3')
    print('No scaling, imputation, resampling, or train/test splitting performed.')
    return common, excluded, summary


if __name__ == '__main__':
    run()
