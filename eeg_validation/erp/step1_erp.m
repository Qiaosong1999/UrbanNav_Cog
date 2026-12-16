% ============================================================
% STEP 1: Subject-level channel ERP for Tasks 2-6
% Input: retained single-epoch SET files and the release rejection log.
% Output: subject x channel x time arrays, separately for each task.
% No additional baseline correction, filtering, or resampling.
% ============================================================
clear; clc; close all; eeglab;
%% 1. Project paths and configuration
SCRIPT_DIR = fileparts(mfilename('fullpath'));
PROJECT_ROOT = fileparts(fileparts(fileparts(SCRIPT_DIR)));
INPUT_DIR = fullfile(PROJECT_ROOT,'UrbanNav_Cog','preprocessed_eeg');
OUTPUT_DIR = fullfile(PROJECT_ROOT,'data','eeg_validation','erp','erp_channel');
TASKS = "task" + string(2:6);
EXPECTED_CHANNELS = 32;
EXPECTED_SRATE = 500;
% Determine the common time window independently for each task.
START_MS = -200;
BASELINE_MS = [-200 0];
assert(isfolder(INPUT_DIR),'Missing input directory: %s',INPUT_DIR);
if ~isfolder(OUTPUT_DIR), mkdir(OUTPUT_DIR); end
%% 2. Read and validate rejection log
logPath = fullfile(SCRIPT_DIR,'epoch_rejection_log.csv');
assert(isfile(logPath),'Missing rejection log: %s',logPath);
opts = detectImportOptions(logPath);
opts = setvartype(opts,{'OutputSubject','Task','OutputFile','Status'},'string');
opts = setvartype(opts,{'GlobalEpochIndex','EpochPoints'},'double');
L = readtable(logPath,opts);
assert(all(isfinite(L.GlobalEpochIndex) & L.GlobalEpochIndex>=1 & ...
    L.GlobalEpochIndex==fix(L.GlobalEpochIndex)),'Invalid global epoch index.');
assert(~any(L.Status=="Failed"),'Step 8 contains failed epochs. Resolve them first.');
assert(all(ismember(L.Status,["Retained","Rejected"])),'Unexpected rejection status.');
keys = L.OutputSubject + "|" + string(L.GlobalEpochIndex);
assert(numel(unique(keys))==height(L),'Duplicate participant-level epoch index.');
%% 3. Compute participant-level ERP separately for each task
for task = TASKS
    R = L(L.Task==task & L.Status=="Retained",:);
    assert(~isempty(R),'No retained epochs for %s.',char(task));
    R = sortrows(R,{'OutputSubject','GlobalEpochIndex'});
    sub_ids = cellstr(unique(R.OutputSubject,'stable'));
    nSub = numel(sub_ids);
    % Use the shortest retained epoch in this task so every epoch contributes.
    points = double(R.EpochPoints);
    assert(all(isfinite(points) & points==fix(points) & points>101), ...
        'Invalid retained epoch lengths for %s.',char(task));
    T = min(points);
    times_ms = START_MS + (0:T-1)*(1000/EXPECTED_SRATE);
    TIME_WINDOW_MS = [times_ms(1),times_ms(end)];
    fprintf('%s: common window %.0f to %.0f ms; retained lengths %d to %d samples\n', ...
        char(task),times_ms(1),times_ms(end),T,max(points));
    ERP_all = nan(nSub,EXPECTED_CHANNELS,T);
    n_epochs_used = zeros(nSub,1);
    n_epochs_available = zeros(nSub,1);
    chan_labels = {};
    taskDir = fullfile(INPUT_DIR,char(task));
    fprintf('\nProcessing %s\n',char(task));
    % The release log stores paths relative to preprocessed_eeg, including task.
    R.OutputFile = replace(R.OutputFile, char(92), '/');
    assert(~any(ismissing(R.OutputFile)), 'Missing retained file path.');
    for ri = 1:height(R)
        parts = split(R.OutputFile(ri), '/');
        assert(numel(parts)==4 && parts(1)==task && parts(2)==R.OutputSubject(ri), ...
            'Invalid release path: %s',char(R.OutputFile(ri)));
        assert(~isempty(regexp(char(parts(3)),'^scene-\d{4}$','once')), ...
            'Invalid scene directory: %s',char(parts(3)));
        token = regexp(char(parts(4)),'^[A-Za-z0-9_-]+_(\d+)\.set$','tokens','once');
        assert(~isempty(token) && str2double(token{1})==R.GlobalEpochIndex(ri), ...
            'Filename/index mismatch: %s',char(R.OutputFile(ri)));
    end
    files = dir(fullfile(taskDir,'**','*.set'));
    actual = strings(numel(files),1);
    for fi = 1:numel(files)
        absolute = fullfile(files(fi).folder,files(fi).name);
        actual(fi) = replace(string(absolute(numel(INPUT_DIR)+2:end)),char(92),'/');
    end
    assert(numel(unique(R.OutputFile))==height(R),'Duplicate retained file path.');
    assert(isequal(sort(actual),sort(R.OutputFile)), ...
        'Retained files do not match the release log for %s.',char(task));
    for si = 1:nSub
        Q = R(R.OutputSubject==string(sub_ids{si}),:);
        n_epochs_available(si) = height(Q);
        sum_ch = zeros(EXPECTED_CHANNELS,T);
        for k = 1:height(Q)
            % Resolve the nested release path without changing the working directory.
            [epochDir,epochName,epochExt] = fileparts(fullfile(INPUT_DIR,char(Q.OutputFile(k))));
            EEG = pop_loadset('filename',[epochName epochExt],'filepath',epochDir);
            assert(EEG.trials==1 && EEG.nbchan==EXPECTED_CHANNELS && EEG.srate==EXPECTED_SRATE, ...
                'Unexpected EEG dimensions: %s',char(Q.OutputFile(k)));
            X = EEG.etc.epoch_restore;
            assert(string(EEG.subject)==Q.OutputSubject(k) && string(EEG.condition)==task && ...
                X.global_epoch_index==Q.GlobalEpochIndex(k),'Epoch identity mismatch.');
            assert(EEG.etc.epoch_extraction.baseline_corrected,'Missing baseline correction.');
            t = double(X.stimulus_relative_times_ms(:)');
            assert(numel(t)==EEG.pnts && all(abs(t-(-200+(0:EEG.pnts-1)*2))<1e-6), ...
                'Invalid stimulus-relative time axis.');
            % Verify the logged length and crop only for ERP averaging.
            assert(numel(t)==Q.EpochPoints(k) && numel(t)>=T, ...
                'Epoch length differs from release log: %s',char(Q.OutputFile(k)));
            assert(all(abs(t(1:T)-times_ms)<1e-6),'Time axis mismatch.');
            labels = {EEG.chanlocs.labels};
            assert(numel(unique(lower(string(labels))))==EXPECTED_CHANNELS,'Duplicate channel labels.');
            if isempty(chan_labels), chan_labels = labels; end
            [tf,loc] = ismember(lower(string(chan_labels)),lower(string(labels)));
            assert(all(tf),'Channel mismatch: %s',char(Q.OutputFile(k)));
            data = double(EEG.data(loc,1:T));
            assert(all(isfinite(data(:))),'Non-finite EEG data.');
            sum_ch = sum_ch + data;
            n_epochs_used(si) = n_epochs_used(si)+1;
        end
        if n_epochs_used(si)>0
            ERP_all(si,:,:) = reshape(sum_ch/n_epochs_used(si),[1,EXPECTED_CHANNELS,T]);
        end
        fprintf('[%s] Used %d/%d retained epochs\n',sub_ids{si},n_epochs_used(si),height(Q));
    end
    assert(isequal(n_epochs_used,n_epochs_available),'Not all retained epochs contributed.');
    out = fullfile(OUTPUT_DIR,sprintf('%s_erp_channel_subject.mat',char(task)));
    save(out,'ERP_all','times_ms','chan_labels','sub_ids','n_epochs_used', ...
        'n_epochs_available','BASELINE_MS','TIME_WINDOW_MS','-v7.3');
    fprintf('Saved: %s\n',out);
end
