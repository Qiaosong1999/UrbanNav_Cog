% =========================================================
% Compute ROI-level PSD at the subject level for tasks 1-6
%
% Data structure:
%   UrbanNav_Cog/preprocessed_eeg/taskX/Pxx/scene-xxxx/frame_name.set
%
% Output:
%   results/psd/taskX_psd_roi_subject.mat
%
% Notes:
%   - EEGLAB must be opened manually before running this script
%   - This script does not initialize EEGLAB
%   - Sampling-rate mismatches caused by small floating-point differences
%     are tolerated by SRATE_TOL_HZ
% =========================================================

clear; clc;

% ===================== Paths =====================
ROOT  = fullfile('.', 'UrbanNav_Cog', 'preprocessed_eeg');
TASKS = {'task1','task2','task3','task4','task5','task6'};

OUT_DIR = fullfile('.', 'results', 'psd');
if ~exist(OUT_DIR, 'dir')
    mkdir(OUT_DIR);
end
% =================================================

% ===================== ROI definitions =====================
roi_def.Frontal   = {'Fp1','Fp2','AF3','AF4','F3','F4','F7','F8','Fz'};
roi_def.Central   = {'FC1','FC2','C3','Cz','C4'};
roi_def.Parietal  = {'CP1','CP2','CP5','CP6','P3','Pz','P4','P7','P8'};
roi_def.Occipital = {'PO3','PO4','O1','Oz','O2'};
roi_def.Temporal  = {'T7','T8'};

roi_names = fieldnames(roi_def);
nROI = numel(roi_names);
% ==========================================================

% ===================== PSD parameters =====================
FMIN = 1;
FMAX = 45;

WIN_SEC = 0.5;
OVERLAP_RATIO = 0.5;

TIME_WINDOW_MS = [0 1000];
% ==========================================================

% ===================== Sampling-rate settings =====================
SRATE_TOL_HZ = 5;
USE_RESAMPLE_IF_MISMATCH = false;
% ================================================================

% ===================== Dependency check =====================
if ~exist('pop_loadset', 'file')
    error('pop_loadset not found. Please open EEGLAB manually before running this script.');
end

if USE_RESAMPLE_IF_MISMATCH && ~exist('pop_resample', 'file')
    error('pop_resample not found. Please make sure EEGLAB is fully available.');
end
% ===========================================================

% ===================== Main loop =====================
for ti = 1:numel(TASKS)
    TASK = TASKS{ti};
    fprintf('\n==================== %s ====================\n', TASK);

    task_root = fullfile(ROOT, TASK);
    if ~exist(task_root, 'dir')
        warning('Task directory not found: %s (skipped)', task_root);
        continue;
    end

    sub_dirs = dir(fullfile(task_root, 'P*'));
    sub_dirs = sub_dirs([sub_dirs.isdir]);
    sub_ids  = {sub_dirs.name};
    nSub     = numel(sub_ids);

    if nSub == 0
        warning('No subject folders were found under: %s (skipped)', task_root);
        continue;
    end

    % ---------- probe file ----------
    probe = dir(fullfile(task_root, 'P*', 'scene-*', '*.set'));
    if isempty(probe)
        warning('No .set files were found under: %s (skipped)', task_root);
        continue;
    end

    probe_found = false;
    for i = 1:numel(probe)
        try
            EEG0 = pop_loadset('filename', fullfile(probe(i).folder, probe(i).name));
            probe_found = true;
            break;
        catch
        end
    end

    if ~probe_found
        warning('No readable .set file was found under: %s (skipped)', task_root);
        continue;
    end

    times_ms  = EEG0.times;
    fs0       = EEG0.srate;
    fs0_round = round(fs0);

    tmask = (times_ms >= TIME_WINDOW_MS(1)) & (times_ms <= TIME_WINDOW_MS(2));
    if ~any(tmask)
        warning('The 0-1000 ms interval is outside EEG.times for %s (skipped)', TASK);
        continue;
    end

    win_samp = max(8, round(WIN_SEC * fs0_round));
    if mod(win_samp, 2) == 1
        win_samp = win_samp + 1;
    end

    noverlap = round(OVERLAP_RATIO * win_samp);
    nfft = 2^nextpow2(win_samp);

    x0 = mean(EEG0.data(:, tmask), 1);
    [~, f_all] = pwelch(double(x0), hamming(win_samp), noverlap, nfft, fs0_round);

    fmask = (f_all >= FMIN) & (f_all <= FMAX);
    freqs_hz = f_all(fmask);
    F = numel(freqs_hz);

    % ---------- preallocation ----------
    psd = struct();
    for r = 1:nROI
        psd.(roi_names{r}) = nan(nSub, F);
    end

    n_files_total      = zeros(nSub, 1);
    n_files_ok         = zeros(nSub, 1);
    n_epochs_used      = zeros(nSub, 1);
    n_srate_mismatch   = zeros(nSub, 1);
    n_srate_resampled  = zeros(nSub, 1);

    % ---------- subject loop ----------
    for si = 1:nSub
        sub_id   = sub_ids{si};
        sub_root = fullfile(task_root, sub_id);
        files    = dir(fullfile(sub_root, 'scene-*', '*.set'));

        n_files_total(si) = numel(files);
        if isempty(files)
            fprintf('[%s] no .set files\n', sub_id);
            continue;
        end

        sum_psd = struct();
        cnt_psd = struct();
        for r = 1:nROI
            rn = roi_names{r};
            sum_psd.(rn) = zeros(1, F);
            cnt_psd.(rn) = 0;
        end

        ok = 0;
        used = 0;
        srate_bad = 0;
        srate_resamp = 0;

        for k = 1:numel(files)
            fpath = fullfile(files(k).folder, files(k).name);

            try
                EEG = pop_loadset('filename', fpath);
                ok = ok + 1;

                if abs(EEG.srate - fs0_round) > SRATE_TOL_HZ
                    if USE_RESAMPLE_IF_MISMATCH
                        try
                            EEG = pop_resample(EEG, fs0_round);
                            srate_resamp = srate_resamp + 1;
                        catch
                            srate_bad = srate_bad + 1;
                            continue;
                        end
                    else
                        srate_bad = srate_bad + 1;
                        continue;
                    end
                end

                if numel(EEG.times) ~= numel(times_ms)
                    continue;
                end

                data = EEG.data;
                if ndims(data) == 3
                    data = mean(data, 3);
                end

                seg = double(data(:, tmask));
                labels = {EEG.chanlocs.labels};

                for r = 1:nROI
                    rn = roi_names{r};
                    want = roi_def.(rn);

                    idx = find(ismember(lower(labels), lower(want)));
                    if isempty(idx)
                        continue;
                    end

                    x = mean(seg(idx, :), 1);
                    [Pxx, ~] = pwelch(x, hamming(win_samp), noverlap, nfft, fs0_round);
                    Pxx = Pxx(fmask);

                    sum_psd.(rn) = sum_psd.(rn) + Pxx(:).';
                    cnt_psd.(rn) = cnt_psd.(rn) + 1;
                end

                used = used + 1;
            catch
                % skip unreadable files
            end
        end

        n_files_ok(si)        = ok;
        n_epochs_used(si)     = used;
        n_srate_mismatch(si)  = srate_bad;
        n_srate_resampled(si) = srate_resamp;

        for r = 1:nROI
            rn = roi_names{r};
            if cnt_psd.(rn) > 0
                psd.(rn)(si, :) = sum_psd.(rn) ./ cnt_psd.(rn);
            end
        end

        fprintf('[%s] total=%d, ok=%d, used=%d, srate_mismatch=%d, resampled=%d\n', ...
            sub_id, n_files_total(si), ok, used, srate_bad, srate_resamp);
    end

    % ---------- save ----------
    task_name = TASK;

    welch_param = struct();
    welch_param.method = 'welch';
    welch_param.fs_template = fs0;
    welch_param.fs_used = fs0_round;
    welch_param.fmin = FMIN;
    welch_param.fmax = FMAX;
    welch_param.win_sec = WIN_SEC;
    welch_param.win_samp = win_samp;
    welch_param.noverlap = noverlap;
    welch_param.nfft = nfft;
    welch_param.window = 'hamming';
    welch_param.overlap_ratio = OVERLAP_RATIO;
    welch_param.srate_tol_hz = SRATE_TOL_HZ;
    welch_param.use_resample_if_mismatch = USE_RESAMPLE_IF_MISMATCH;

    psd_unit  = 'uV^2/Hz (depends on acquisition scaling)';
    psd_scale = 'linear';

    note = ['PSD computed from 0-1000 ms of each epoch. ' ...
            'ROI signals were averaged across channels before Welch PSD. ' ...
            'Sampling-rate float differences were tolerated by SRATE_TOL_HZ. ' ...
            'Welch PSD was computed using fs_used=round(fs_template).'];

    out_mat = fullfile(OUT_DIR, sprintf('%s_psd_roi_subject.mat', TASK));

    save(out_mat, ...
        'task_name', 'sub_ids', 'times_ms', 'TIME_WINDOW_MS', 'freqs_hz', ...
        'roi_def', 'psd', 'psd_unit', 'psd_scale', 'welch_param', ...
        'n_files_total', 'n_files_ok', 'n_epochs_used', ...
        'n_srate_mismatch', 'n_srate_resampled', 'note', ...
        '-v7.3');

    fprintf('\nSaved PSD results to:\n%s\n', out_mat);
end

fprintf('\nAll tasks done. Output folder:\n%s\n', OUT_DIR);