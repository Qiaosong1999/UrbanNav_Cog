% =========================================================
% STRICT VERSION
% Subject-wise z-score (no baseline) + scene-level averaging
% 50 ms bins (25 samples per bin at 500 Hz)
%
% Rules
% -----
% - No resampling
% - task2-task6: drop first 100 samples
% - task1: no drop
% - After dropping: remaining length must be exactly 500
% - If any file violates the rules, stop immediately
% =========================================================

clear; clc;

% ===================== Paths =====================
DATA_ROOT  = fullfile('E:\research\dataset_article\UrbanNav_Cog', 'preprocessed_eeg');
RESULT_ROOT = fullfile('results', 'eegnet');
TASKS = {'task1','task2','task3','task4','task5','task6'};

if ~exist(RESULT_ROOT, 'dir')
    mkdir(RESULT_ROOT);
end
% =================================================

% ===================== Settings =====================
DROP_FIRST_SAMPLES_TASK2_6 = 100;
N_POST_SAMPLES = 500;
BIN_STEP_SAMP  = 100; 
EPS_STD = 1e-6;
% ====================================================

if ~exist('pop_loadset','file')
    error('Please open EEGLAB before running this script.');
end

if mod(N_POST_SAMPLES, BIN_STEP_SAMP) ~= 0
    error('N_POST_SAMPLES must be divisible by BIN_STEP_SAMP.');
end

nBins = N_POST_SAMPLES / BIN_STEP_SAMP;
idx_bins = cell(nBins, 1);
bin_names = cell(nBins, 1);

for bi = 1:nBins
    a = (bi - 1) * BIN_STEP_SAMP + 1;
    b = bi * BIN_STEP_SAMP;
    idx_bins{bi} = a:b;
    bin_names{bi} = sprintf('w_%d_%d', (bi - 1) * 50, bi * 50);
end

% =========================================================
% Process all tasks
% =========================================================
for ti = 1:numel(TASKS)

    TASK = TASKS{ti};
    fprintf('\n==================================================\n');
    fprintf('Processing %s ...\n', TASK);

    task_root = fullfile(DATA_ROOT, TASK);
    out_dir = fullfile(RESULT_ROOT, TASK);

    if ~exist(task_root, 'dir')
        error('Task directory not found: %s', task_root);
    end

    if ~exist(out_dir, 'dir')
        mkdir(out_dir);
    end

    sub_dirs = dir(fullfile(task_root, 'P*'));
    sub_dirs = sub_dirs([sub_dirs.isdir]);
    sub_ids = {sub_dirs.name};

    if isempty(sub_ids)
        error('No subject folders found under: %s', task_root);
    end

    % ===== Probe channel order =====
    probe = dir(fullfile(task_root, 'P*', 'scene-*', '*.set'));
    if isempty(probe)
        error('No .set files found under: %s', task_root);
    end

    EEG0 = pop_loadset('filename', fullfile(probe(1).folder, probe(1).name));
    labels_ref = {EEG0.chanlocs.labels};
    C = numel(labels_ref);

    fprintf('Input : %s\n', task_root);
    fprintf('Output: %s\n', out_dir);
    fprintf('Subjects: %d\n', numel(sub_ids));

    % =====================================================
    % Process each subject
    % =====================================================
    for si = 1:numel(sub_ids)

        sub_id = sub_ids{si};
        sub_root = fullfile(task_root, sub_id);
        all_files = dir(fullfile(sub_root, 'scene-*', '*.set'));

        if isempty(all_files)
            error('[%s][%s] No .set files found.', TASK, sub_id);
        end

        % -------------------------------------------------
        % Pass 1: subject-wise mean and std
        % -------------------------------------------------
        count_c = zeros(C, 1);
        mean_c  = zeros(C, 1);
        M2_c    = zeros(C, 1);

        for k = 1:numel(all_files)

            fpath = fullfile(all_files(k).folder, all_files(k).name);
            EEG = pop_loadset('filename', fpath);

            data = double(EEG.data);
            if ndims(data) == 3
                data = mean(data, 3);
            end

            labels = {EEG.chanlocs.labels};
            [~, map_idx] = ismember(lower(labels_ref), lower(labels));
            if any(map_idx == 0)
                error('Channel mismatch: %s', fpath);
            end
            data = data(map_idx, :);

            if strcmpi(TASK, 'task1')
                dropN = 0;
            else
                dropN = DROP_FIRST_SAMPLES_TASK2_6;
            end

            if size(data, 2) < dropN
                error('File length is shorter than drop length: %s', fpath);
            end

            data2 = data(:, dropN + 1:end);

            if size(data2, 2) ~= N_POST_SAMPLES
                error('Remaining length is not %d: %s (got %d)', ...
                    N_POST_SAMPLES, fpath, size(data2, 2));
            end

            % Welford update
            for ch = 1:C
                x = data2(ch, :);
                for t = 1:N_POST_SAMPLES
                    count_c(ch) = count_c(ch) + 1;
                    delta = x(t) - mean_c(ch);
                    mean_c(ch) = mean_c(ch) + delta / count_c(ch);
                    delta2 = x(t) - mean_c(ch);
                    M2_c(ch) = M2_c(ch) + delta * delta2;
                end
            end
        end

        var_c = M2_c ./ (count_c - 1);
        sd_c = sqrt(var_c);
        sd_c(sd_c < EPS_STD) = EPS_STD;

        % -------------------------------------------------
        % Pass 2: scene-level averaging
        % -------------------------------------------------
        scene_dirs = dir(fullfile(sub_root, 'scene-*'));
        scene_dirs = scene_dirs([scene_dirs.isdir]);

        if isempty(scene_dirs)
            error('[%s][%s] No scene directories found.', TASK, sub_id);
        end

        X_bins = cell(nBins, 1);
        for bi = 1:nBins
            X_bins{bi} = [];
        end

        scenes = {};

        for s = 1:numel(scene_dirs)

            scene_name = scene_dirs(s).name;
            files = dir(fullfile(scene_dirs(s).folder, scene_name, '*.set'));

            if isempty(files)
                error('[%s][%s] Scene contains no files: %s', TASK, sub_id, scene_name);
            end

            Z_all = [];

            for k = 1:numel(files)

                fpath = fullfile(files(k).folder, files(k).name);
                EEG = pop_loadset('filename', fpath);

                data = double(EEG.data);
                if ndims(data) == 3
                    data = mean(data, 3);
                end

                labels = {EEG.chanlocs.labels};
                [~, map_idx] = ismember(lower(labels_ref), lower(labels));
                if any(map_idx == 0)
                    error('Channel mismatch: %s', fpath);
                end
                data = data(map_idx, :);

                if strcmpi(TASK, 'task1')
                    dropN = 0;
                else
                    dropN = DROP_FIRST_SAMPLES_TASK2_6;
                end

                data2 = data(:, dropN + 1:end);

                if size(data2, 2) ~= N_POST_SAMPLES
                    error('Remaining length is not %d: %s', N_POST_SAMPLES, fpath);
                end

                data_z = (data2 - mean_c) ./ sd_c;
                Z_all(end + 1, :, :) = single(data_z); 
            end

            Z_scene = squeeze(mean(Z_all, 1));   % C x T

            for bi = 1:nBins
                xw = Z_scene(:, idx_bins{bi});   % C x bin_len
                X_bins{bi}(end + 1, :, :) = single(xw); 
            end

            scenes{end + 1, 1} = scene_name; 
        end

        % -------------------------------------------------
        % Save one subject file
        % -------------------------------------------------
        out_mat = fullfile(out_dir, sprintf('%s_%s.mat', TASK, sub_id));
        save(out_mat, ...
            'TASK', 'sub_id', 'labels_ref', 'X_bins', 'bin_names', 'scenes', ...
            'N_POST_SAMPLES', 'BIN_STEP_SAMP', '-v7.3');

        fprintf('[%s][%s] OK -> %s\n', TASK, sub_id, out_mat);
    end
end

fprintf('\nAll tasks done.\n');