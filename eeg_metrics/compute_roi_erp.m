% =========================================================
% Compute ROI-level ERP at the subject level for tasks 2-6
%
% Epoch:
%   -200 to 1000 ms
%
% Baseline:
%   -200 to 0 ms
%
% Directory structure:
%   UrbanNav_Cog/preprocessed_eeg/taskX/Pxx/scene-xxxx/frame_name.set
%
% Output:
%   results/erp/taskX_erp_roi_subject.mat
%
% Note:
%   - EEGLAB must be opened manually before running this script
%   - This script does not initialize EEGLAB
% =========================================================

clear; clc;

% ===================== Paths =====================
ROOT = fullfile('.', 'UrbanNav_Cog', 'preprocessed_eeg');
TASKS = {'task2','task3','task4','task5','task6'};

OUT_DIR = fullfile('results', 'erp');
if ~exist(OUT_DIR, 'dir')
    mkdir(OUT_DIR);
end
% =================================================

% ===================== ROI definitions =====================
ROI.Frontal   = {'Fp1','Fp2','AF3','AF4','F3','F4','F7','F8','Fz'};
ROI.Central   = {'FC1','FC2','C3','Cz','C4'};
ROI.Parietal  = {'CP1','CP2','CP5','CP6','P3','Pz','P4','P7','P8'};
ROI.Occipital = {'PO3','PO4','O1','Oz','O2'};
ROI.Temporal  = {'T7','T8'};
% ==========================================================

BASELINE_MS = [-200 0];

% ===================== Dependency check =====================
if ~exist('pop_loadset', 'file')
    error('pop_loadset not found. Please open EEGLAB manually before running this script.');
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

    times_ms = EEG0.times;
    T = numel(times_ms);

    bmask = (times_ms >= BASELINE_MS(1)) & (times_ms <= BASELINE_MS(2));
    if ~any(bmask)
        warning('Baseline interval is outside the epoch time range for %s (skipped)', TASK);
        continue;
    end

    roi_names = fieldnames(ROI);
    nROI = numel(roi_names);

    % ---------- preallocation ----------
    ERP = struct();
    for r = 1:nROI
        ERP.(roi_names{r}) = nan(nSub, T);
    end

    n_files_total = zeros(nSub, 1);
    n_files_ok    = zeros(nSub, 1);
    n_epochs_used = zeros(nSub, 1);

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

        sum_roi = struct();
        cnt_roi = struct();
        for r = 1:nROI
            rn = roi_names{r};
            sum_roi.(rn) = zeros(1, T);
            cnt_roi.(rn) = 0;
        end

        ok = 0;
        used = 0;

        for k = 1:numel(files)
            try
                EEG = pop_loadset('filename', fullfile(files(k).folder, files(k).name));
                ok = ok + 1;

                if numel(EEG.times) ~= T
                    continue;
                end

                data = EEG.data;
                if ndims(data) == 3
                    data = mean(data, 3);
                end

                % baseline correction
                data = data - mean(data(:, bmask), 2);

                labels = {EEG.chanlocs.labels};

                for r = 1:nROI
                    rn   = roi_names{r};
                    want = ROI.(rn);

                    idx = find(ismember(lower(labels), lower(want)));
                    if isempty(idx)
                        continue;
                    end

                    y = mean(data(idx, :), 1);
                    sum_roi.(rn) = sum_roi.(rn) + y;
                    cnt_roi.(rn) = cnt_roi.(rn) + 1;
                end

                used = used + 1;
            catch
                % skip unreadable files
            end
        end

        n_files_ok(si)    = ok;
        n_epochs_used(si) = used;

        for r = 1:nROI
            rn = roi_names{r};
            if cnt_roi.(rn) > 0
                ERP.(rn)(si, :) = sum_roi.(rn) ./ cnt_roi.(rn);
            end
        end

        fprintf('[%s] total=%d, ok=%d, used=%d\n', ...
            sub_id, n_files_total(si), ok, used);
    end

    % ---------- save ----------
    out_mat = fullfile(OUT_DIR, sprintf('%s_erp_roi_subject.mat', TASK));

    save(out_mat, ...
        'times_ms', 'sub_ids', 'ERP', 'ROI', 'BASELINE_MS', ...
        'n_files_total', 'n_files_ok', 'n_epochs_used', ...
        '-v7.3');

    fprintf('\nSaved ERP results to:\n%s\n', out_mat);
end

fprintf('\nAll tasks done. Output folder:\n%s\n', OUT_DIR);