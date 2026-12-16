# -*- coding: utf-8 -*-
"""Convert raw Task 1 stimulus logs to recording-relative EEG events.

Input timestamps are UNIX seconds; EEG .info start timestamps are UNIX ms.
Only retained Task 1 recording/scene pairs are required. P77 recordings
remain separate; stimulus numbering follows the original log order.
Outputs are headerless TSV files: event, stimulus path, relative ms.
No EEG samples or original files are modified.
"""
from pathlib import Path
from decimal import Decimal, InvalidOperation
import csv
import re
import shutil
import tempfile

PROJECT_ROOT = Path(__file__).resolve().parents[3]
LOG_DIR = PROJECT_ROOT / 'UrbanNav_Cog' / 'timestamp' / 'log'
INFO_DIR = PROJECT_ROOT / 'UrbanNav_Cog' / 'timestamp' / 'eeg'
REJECTION_LOG = PROJECT_ROOT / 'code' / 'eeg_validation' / 'erp' / 'epoch_rejection_log.csv'
OUT_DIR = PROJECT_ROOT / 'data' / 'eeg_validation' / 'eegnet' / 'step0_timestamp_assign'
LOG_PATTERN = re.compile(r'(p\d{2,3}(?:_\d+)?)_(scene-\d{4})_task1_time_log\.txt', re.I)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def normalize_id(value):
    value = value.strip().upper()
    return {'P010': 'P10', 'P69_2': 'P69'}.get(value, value)


def read_info(path):
    text = path.read_text(encoding='utf-8-sig', errors='replace')
    def field(name):
        lines = [line.strip() for line in text.splitlines() if line.strip().startswith(name)]
        require(len(lines) == 1 and ':' in lines[0], f'{path}: missing/ambiguous {name}')
        match = re.search(r'[-+]?\d+(?:\.\d+)?', lines[0].split(':', 1)[1])
        require(match is not None, f'{path}: invalid {name}')
        return Decimal(match.group())
    start = field('StartDate (firstEEGtimestamp)')
    records = field('Number of records of EEG')
    fs = field('EEG sampling rate')
    require(start >= Decimal('1e12') and start < Decimal('1e14'), f'{path}: expected UNIX milliseconds')
    require(records > 0 and records == records.to_integral_value() and fs == 500, f'{path}: invalid sample count/rate')
    return start, start + records * 1000 / fs


def read_pairs(path, scene):
    rows = []
    for line_no, line in enumerate(path.read_text(encoding='utf-8-sig').splitlines(), 1):
        if not line.strip():
            continue
        parts = line.split('\t')
        require(len(parts) >= 2, f'{path}:{line_no}: invalid log row')
        try:
            t = Decimal(parts[-1].strip())
        except InvalidOperation as exc:
            raise ValueError(f'{path}:{line_no}: invalid timestamp') from exc
        require(t.is_finite() and Decimal('1e9') <= t < Decimal('1e11'), f'{path}:{line_no}: expected UNIX seconds')
        rows.append((parts[0].strip(), t * 1000))
    require(rows and all(a[1] <= b[1] for a,b in zip(rows, rows[1:])), f'{path}: empty or non-monotonic log')
    pairs = []
    for i, (kind, start) in enumerate(rows):
        if kind == 'Stimuli':
            require(i+1 < len(rows) and rows[i+1][0] == 'Stimuli END', f'{path}: unpaired onset')
            end = rows[i+1][1]
            require(end > start and (not pairs or start >= pairs[-1][2]), f'{path}: invalid stimulus interval')
            pairs.append((f'{scene}/CAM_FRONT/{len(pairs)+1}.jpg', start, end))
        elif kind == 'Stimuli END':
            require(i > 0 and rows[i-1][0] == 'Stimuli', f'{path}: unpaired end')
    require(pairs, f'{path}: no stimulus pairs')
    return pairs


def main():
    require(LOG_DIR.is_dir() and INFO_DIR.is_dir() and REJECTION_LOG.is_file(), 'Missing input directory or epoch rejection log')
    require(not OUT_DIR.exists(), f'Output already exists; back up or remove: {OUT_DIR}')
    with REJECTION_LOG.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        require({'Subject','Task','ExperimentScene','Status'} <= set(reader.fieldnames or []), 'Missing rejection log columns')
        inventory = list(reader)
    require(all(r['Status'] in {'Retained','Rejected'} for r in inventory), 'Resolve failed/invalid epochs before extraction')
    required = {(normalize_id(r['Subject']), r['ExperimentScene'].lower()) for r in inventory if r['Task']=='task1' and r['Status']=='Retained'}
    require(required, 'No retained Task 1 epochs')
    info = {}
    for path in sorted(INFO_DIR.glob('*')):
        if not path.is_file() or path.suffix.lower() != '.info':
            continue
        require(re.fullmatch(r'P\d{2,3}(?:_\d+)?', path.stem, re.I), f'Unexpected info filename: {path}')
        rec = normalize_id(path.stem)
        require(rec not in info, f'Duplicate recording: {rec}')
        info[rec] = path
    logs = {}
    for path in sorted(LOG_DIR.iterdir()):
        if not path.is_file():
            continue
        match = LOG_PATTERN.fullmatch(path.name)
        if match:
            key = normalize_id(match[1]), match[2].lower()
            require(key not in logs, f'Duplicate Task 1 log: {key}')
            logs[key] = path
    # Shared P77 log uses the base participant identifier. Other recordings
    # preserve their original normalized identity.
    groups = {}
    for rec, scene in sorted(required):
        key = ('P77' if rec == 'P77_2' else rec, scene)
        groups.setdefault(key, []).append(rec)
    OUT_DIR.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix='step0_timestamp_assign_tmp_', dir=OUT_DIR.parent))
    reports = []
    try:
        (tmp/'task1').mkdir()
        for (participant, scene), needed in sorted(groups.items()):
            require((participant, scene) in logs, f'Missing log: {participant}/{scene}')
            path = logs[participant, scene]
            pairs = read_pairs(path, scene)
            candidates = ['P77','P77_2'] if participant == 'P77' else [participant]
            require(all(rec in info for rec in candidates), f'Missing EEG info for {candidates}')
            intervals = {rec: read_info(info[rec]) for rec in candidates}
            assigned = {rec: [] for rec in candidates}
            unmatched = ambiguous = 0
            for image, start, end in pairs:
                matches = [rec for rec,(a,b) in intervals.items() if a <= start <= end <= b]
                if len(matches) == 1:
                    assigned[matches[0]].append((image,start,end))
                elif not matches:
                    unmatched += 1
                else:
                    ambiguous += 1
            # Do not silently remove events from a required route or renumber images.
            require(not ambiguous, f'{path}: {ambiguous} ambiguous stimulus pairs')
            for rec in candidates:
                selected = assigned[rec]
                if rec in needed:
                    require(selected, f'{path}: no stimulus pairs for required recording {rec}')
                    # Step 1 requires complete, consecutive route sequences starting at image 1.
                    require(len(selected) == len(pairs), f'{path}: incomplete route in {rec}; inspect recording boundaries')
                    target = tmp/'task1'/f'{rec}_{scene}.txt'
                    origin = intervals[rec][0]
                    with target.open('w', encoding='utf-8', newline='') as f:
                        writer = csv.writer(f, delimiter='\t', lineterminator='\n')
                        for image,start,end in selected:
                            writer.writerow(['Stimuli',image,format(start-origin,'f')])
                            writer.writerow(['Stimuli END',image,format(end-origin,'f')])
                reports.append([path.name,rec,scene,len(pairs),len(selected),unmatched,ambiguous,rec in needed])
            print(f'[OK] {path.name}: {len(pairs)} stimulus pairs')
        with (tmp/'timestamp_assignment_summary.csv').open('w', encoding='utf-8-sig', newline='') as f:
            writer=csv.writer(f)
            writer.writerow(['SourceLog','RecordingID','ExperimentScene','TotalPairs','AssignedPairs','UnmatchedPairs','AmbiguousPairs','Required'])
            writer.writerows(reports)
        tmp.rename(OUT_DIR)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    print(f'Output: {OUT_DIR}')


if __name__ == '__main__':
    main()
