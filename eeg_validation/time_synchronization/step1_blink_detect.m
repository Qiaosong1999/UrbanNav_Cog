%% ============================================================
% STEP 1: Continuous EEG Preparation and BLINKER Detection
% Filter 0.1-30 Hz, interpolate bad channels, average re-reference.
% All preparation is performed in memory; no intermediate EEG is saved.
%
% Subjects: All EEG .set files
% Channels: Fp1, Fp2
% Sampling rate: 500 Hz
%
% Input:
%   UrbanNav_Cog/eeg/ (SET/FDT pairs)
%   interp_summary.csv (alongside this script)
%
% Output:
%   data/eeg_validation/time_synchronization/blink_detection/
%       {subject}.csv
%
% Blink landmarks:
%   Start : leftZero
%   Peak  : maxFrame
%   End   : rightZero
%
% Timestamps are relative to the first EEG sample (0 ms).
%
% Only CSV files are saved.
% No additional blink rejection is performed.
% Original EEG data are not overwritten.
%
% ============================================================

%% ==================== 1. Initialization =====================
clc;
clear;
close all;
eeglab;

%% ==================== 2. Project Paths ======================
SCRIPT_DIR = fileparts(mfilename('fullpath'));
PROJECT_ROOT = fileparts(fileparts(fileparts(SCRIPT_DIR)));
EEG_DIR = fullfile(PROJECT_ROOT, 'UrbanNav_Cog', 'eeg');
CSV_PATH = fullfile(SCRIPT_DIR, 'interp_summary.csv');
OUTPUT_ROOT = fullfile(PROJECT_ROOT, 'data', 'eeg_validation', ...
    'time_synchronization', 'blink_detection');

assert(isfolder(EEG_DIR), 'Missing EEG directory: %s', EEG_DIR);
assert(isfile(CSV_PATH), 'Missing interpolation CSV: %s', CSV_PATH);
requiredFunctions = {'pop_loadset','pop_eegfiltnew','pop_interp', ...
    'pop_reref','pop_blinker','getBlinkerDefaults','checkBlinkerDefaults'};
for k = 1:numel(requiredFunctions)
    assert(exist(requiredFunctions{k}, 'file') ~= 0, ...
        'Missing required function: %s', requiredFunctions{k});
end
T = readtable(CSV_PATH, 'FileType', 'text', 'TextType', 'string');
assert(all(ismember({'subject','interpolated_channels'}, ...
    T.Properties.VariableNames)), 'Missing interpolation CSV columns.');
T.subject = normalizeChannelLabels(T.subject);
assert(~any(ismissing(T.subject) | T.subject == ""), 'Empty recording ID.');
assert(numel(unique(T.subject)) == height(T), 'Duplicate recording IDs.');

if ~exist(OUTPUT_ROOT, 'dir')
    mkdir(OUTPUT_ROOT);
end

%% ==================== 3. Configuration ======================
SELECTED_CHANNELS = {'Fp1', 'Fp2'};
EXPECTED_SRATE = 500;
EXPECTED_CHANNELS = 32;
HIGH_PASS = 0.1;
LOW_PASS = 30;

% Find all continuous EEG datasets.
setFiles = dir(fullfile(EEG_DIR, '*.set'));

assert(~isempty(setFiles), ...
    'No EEG .set files found.');

% Sort EEG files by filename.
[~, fileOrder] = sort({setFiles.name});
setFiles = setFiles(fileOrder);

nFiles = numel(setFiles);
% Validate complete configuration before processing any recording.
for k = 1:nFiles
    [~, id] = fileparts(setFiles(k).name);
    assert(any(T.subject == upper(string(id))), ...
        'Missing interpolation configuration: %s', id);
end
processingLog = cell(nFiles, 5);

% Initialize batch processing counters.
successCount = 0;
failedCount = 0;
failedFiles = {};

fprintf('\n========== BLINKER Batch Processing ==========\n');
fprintf('Number of EEG files : %d\n', nFiles);
fprintf('Sampling rate       : %d Hz\n', EXPECTED_SRATE);
fprintf('Candidate channels  : %s\n', ...
    strjoin(SELECTED_CHANNELS, ', '));

%% ==================== 4. Batch Processing ===================
for fileIdx = 1:nFiles

    %% ---------------- 4.1 Subject Information ----------------
    setName = setFiles(fileIdx).name;

    % Preserve the complete original filename without extension.
    [~, subjectID, ~] = fileparts(setName);

    fprintf('\n');
    fprintf('============================================================\n');
    fprintf('Processing [%d/%d]: %s\n', ...
        fileIdx, nFiles, subjectID);
    fprintf('============================================================\n');

    try
        % Do not leave a stale result for a recording that fails on rerun.
        oldCSV = fullfile(OUTPUT_ROOT, [subjectID '.csv']);
        if isfile(oldCSV), delete(oldCSV); end

        %% ---------------- 4.2 Load EEG ------------------------
        EEG = pop_loadset( ...
            'filename', setName, ...
            'filepath', EEG_DIR);

        EEG = eeg_checkset(EEG);

        assert(EEG.trials == 1, ...
            'Input must be continuous EEG.');

        assert(EEG.srate == EXPECTED_SRATE, ...
            'Unexpected sampling rate.');

        % Use the actual EEG sampling rate for time conversion.
        Fs = EEG.srate;

        fprintf('\n========== EEG Information ==========\n');
        fprintf('Subject       : %s\n', subjectID);
        fprintf('Sampling rate : %.2f Hz\n', Fs);
        fprintf('Channels      : %d\n', EEG.nbchan);
        fprintf('Data points   : %d\n', EEG.pnts);
        fprintf('Duration      : %.2f s\n', EEG.pnts / Fs);

        %% ---------------- 4.3 Prepare Continuous EEG -----------
        assert(EEG.nbchan == EXPECTED_CHANNELS, 'Expected 32 EEG channels.');
        assert(numel(EEG.chanlocs) == EEG.nbchan, 'Invalid channel locations.');
        assert(all(isfinite(EEG.data(:))), 'Non-finite EEG samples.');
        assert(isempty(EEG.event) || isempty(eeg_findboundaries(EEG.event)), ...
            'Boundary events detected; original time axis must be continuous.');
        originalPoints = EEG.pnts;
        originalLabels = {EEG.chanlocs.labels};
        originalXmin = EEG.xmin;
        originalXmax = EEG.xmax;
        % Preserve the original two separate FIR filtering operations.
        EEG = pop_eegfiltnew(EEG, 'locutoff', HIGH_PASS);
        EEG = pop_eegfiltnew(EEG, 'hicutoff', LOW_PASS);
        EEG = eeg_checkset(EEG);

        % Apply the manually specified bad-channel configuration.
        idx = find(T.subject == upper(string(subjectID)));
        chanStr = strtrim(T.interpolated_channels(idx));
        badIdx = [];
        badLabels = strings(0,1);
        if ismissing(chanStr) || strlength(chanStr) == 0 || ...
                strcmpi(chanStr, "unknown") || strcmpi(chanStr, "none")
            fprintf('No bad channels specified. Interpolation skipped.\n');
        else
            badLabels = normalizeChannelLabels(split(chanStr, ';'));
            badLabels(badLabels == "") = [];
            allLabels = normalizeChannelLabels(string({EEG.chanlocs.labels}));
            assert(~any(ismissing(allLabels) | allLabels == ""), 'Empty channel label.');
            assert(numel(unique(allLabels)) == EEG.nbchan, 'Duplicate channel labels.');
            [matched, loc] = ismember(badLabels, allLabels);
            assert(all(matched), 'Unknown bad-channel labels: %s', ...
                char(strjoin(badLabels(~matched), '; ')));
            badIdx = unique(loc);
            assert(numel(badIdx) < EEG.nbchan, 'Cannot interpolate all channels.');
        end
        if ~isempty(badIdx)
            fprintf('Interpolating: %s\n', char(strjoin(badLabels, '; ')));
            EEG = pop_interp(EEG, badIdx, 'spherical');
            EEG = eeg_checkset(EEG);
        end
        EEG = pop_reref(EEG, []);
        EEG = eeg_checkset(EEG);
        % No operation may alter the recording's sample time axis.
        assert(EEG.trials == 1 && EEG.pnts == originalPoints && ...
            EEG.srate == Fs && EEG.xmin == originalXmin && EEG.xmax == originalXmax, ...
            'EEG time axis changed during preparation.');
        assert(EEG.nbchan == EXPECTED_CHANNELS && ...
            isequal({EEG.chanlocs.labels}, originalLabels), 'Channel order changed.');
        assert(all(isfinite(EEG.data(:))), 'Non-finite prepared EEG samples.');

        %% ---------------- 4.3b Check Channels -----------------

        channelLabels = {EEG.chanlocs.labels};

        for chIdx = 1:numel(SELECTED_CHANNELS)

            idx = find(strcmpi( ...
                channelLabels, SELECTED_CHANNELS{chIdx}), 1);

            assert(~isempty(idx), ...
                'Required channel not found: %s', ...
                SELECTED_CHANNELS{chIdx});

            fprintf('Channel %-5s | Index: %d\n', ...
                SELECTED_CHANNELS{chIdx}, idx);

        end

        %% ---------------- 4.4 Configure BLINKER ---------------
        params = checkBlinkerDefaults( ...
            struct(), getBlinkerDefaults(EEG));

        params.subjectID = subjectID;
        params.task = 'Continuous';
        params.experiment = 'Navigation';
        params.uniqueName = [subjectID '_Continuous'];
        params.fileName = fullfile(EEG_DIR, setName);

        %% ---------------- 4.5 Specify Electrodes --------------
        % Fp1 and Fp2 are treated as candidate signals.
        % BLINKER automatically selects the best candidate signal.
        params.signalTypeIndicator = 'UseLabels';
        params.signalLabels = SELECTED_CHANNELS;

        %% ---------------- 4.6 Output Configuration ------------
        % Disable all native BLINKER file outputs.
        % Only the custom CSV file will be saved.
        params.dumpBlinkerStructures = false;
        params.dumpBlinkPositions = false;
        params.dumpBlinkImages = false;

        % Disable blink amplitude distribution figures.
        params.showMaxDistribution = false;

        % Retain command-window processing messages.
        params.verbose = true;

        %% ---------------- 4.7 Run BLINKER ---------------------
        fprintf('\n========== Running BLINKER ==========\n');

        [EEG, ~, blinks, blinkFits, ~, ~, params] = ...
            pop_blinker(EEG, params);

        %% ---------------- 4.8 Display Detection Results -------
        fprintf('\n========== BLINKER Results ==========\n');
        fprintf('\nDetection status:\n');
        disp(blinks.status);
        fprintf('\nSelected signal:\n');
        disp(blinks.usedSignal);

        % Warn if BLINKER selects a marginal signal.
        if isscalar(blinks.usedSignal) && blinks.usedSignal < 0
            warning('%s: BLINKER selected a marginal signal.', ...
                subjectID);
        end

        %% ---------------- 4.9 Extract Blink Events ------------
        % Each blink is represented by three landmarks:
        %
        % leftZero  : Blink onset
        % maxFrame  : Blink peak
        % rightZero : Blink offset
        %
        % These landmarks are sample indices in the continuous EEG.
        if isempty(blinkFits)

            % Preserve an empty CSV table if no blink fits exist.
            startSample = zeros(0, 1);
            peakSample  = zeros(0, 1);
            endSample   = zeros(0, 1);

            fprintf('\nNo blink fits returned.\n');

        else

            requiredFields = { ...
                'leftZero', ...
                'maxFrame', ...
                'rightZero'};

            assert(all(isfield(blinkFits, requiredFields)), ...
                'Required blinkFits fields are missing.');

            % Extract original sample indices.
            startSample = double([blinkFits.leftZero]);
            peakSample  = double([blinkFits.maxFrame]);
            endSample   = double([blinkFits.rightZero]);

            % Convert all variables into column vectors.
            startSample = startSample(:);
            peakSample  = peakSample(:);
            endSample   = endSample(:);

            % Ensure each blink contains one value per landmark.
            assert( ...
                numel(startSample) == numel(blinkFits) && ...
                numel(peakSample)  == numel(blinkFits) && ...
                numel(endSample)   == numel(blinkFits), ...
                'Unexpected blink landmark dimensions.');

        end

        %% ---------------- 4.10 Convert Blink Timestamps -------
        % MATLAB sample indices start from 1.
        %
        % Sample 1 corresponds to 0 ms.
        % At 500 Hz, each sampling interval is 2 ms.
        %
        % Time (ms) = (sample index - 1) / Fs * 1000
        startTime = (startSample - 1) / Fs * 1000;
        peakTime = (peakSample - 1) / Fs * 1000;
        endTime = (endSample - 1) / Fs * 1000;

        % Blink duration in milliseconds.
        duration = endTime - startTime;

        %% ---------------- 4.11 Create Blink Table --------------
        blinkEvents = table( ...
            startSample, ...
            peakSample, ...
            endSample, ...
            startTime, ...
            peakTime, ...
            endTime, ...
            duration, ...
            'VariableNames', { ...
                'start_sample', ...
                'peak_sample', ...
                'end_sample', ...
                'start_time_ms', ...
                'peak_time_ms', ...
                'end_time_ms', ...
                'duration_ms'});

        %% ---------------- 4.12 Sort Blink Events --------------
        % Sort according to the original EEG sampling sequence.
        blinkEvents = sortrows(blinkEvents, 'peak_sample');

        % Assign sequential IDs after chronological sorting.
        blinkID = (1:height(blinkEvents))';

        blinkEvents = addvars( ...
            blinkEvents, blinkID, ...
            'Before', 1, ...
            'NewVariableNames', 'blink_id');

        %% ---------------- 4.13 Validate Blink Events ----------
        % Expected temporal relationship:
        %
        %   start_sample <= peak_sample <= end_sample
        %
        % All sample indices should be within the EEG recording.
        invalidMask = ...
            ~isfinite(blinkEvents.start_sample) | ...
            ~isfinite(blinkEvents.peak_sample) | ...
            ~isfinite(blinkEvents.end_sample) | ...
            blinkEvents.start_sample < 1 | ...
            blinkEvents.end_sample > EEG.pnts | ...
            blinkEvents.start_sample > blinkEvents.peak_sample | ...
            blinkEvents.peak_sample > blinkEvents.end_sample;

        nInvalid = sum(invalidMask);

        if nInvalid > 0
            warning('%s contains %d invalid blink events.', ...
                subjectID, nInvalid);
        end

        % Invalid events are reported but not removed.
        % No additional blink rejection is performed.

        %% ---------------- 4.14 Export CSV ---------------------
        % One CSV file corresponds to one original EEG .set file.
        % Existing CSV files with the same name are overwritten.
        csvFile = fullfile( ...
            OUTPUT_ROOT, [subjectID '.csv']);

        writetable(blinkEvents, csvFile);

        fprintf('\n========== CSV Export ==========\n');
        fprintf('Number of blink rows : %d\n', height(blinkEvents));
        fprintf('Invalid blink events : %d\n', nInvalid);
        fprintf('CSV file:\n%s\n', csvFile);

        % Display the first 10 blink events.
        if ~isempty(blinkEvents)
            disp(blinkEvents( ...
                1:min(10, height(blinkEvents)), :));
        end

        %% ---------------- 4.15 Subject Summary ----------------
        fprintf('\n');
        fprintf('============================================================\n');
        fprintf('SUBJECT PROCESSING COMPLETED\n');
        fprintf('============================================================\n');
        fprintf('Subject           : %s\n', subjectID);
        fprintf('Sampling rate     : %.2f Hz\n', Fs);
        fprintf('Candidate channels: %s\n', ...
            strjoin(SELECTED_CHANNELS, ', '));
        fprintf('Detection status  : %s\n', blinks.status);
        fprintf('Blink rows        : %d\n', height(blinkEvents));
        fprintf('Output file:\n%s\n', csvFile);
        fprintf('============================================================\n');

        processingLog(fileIdx,:) = {subjectID, char(strjoin(badLabels, '; ')), ...
            height(blinkEvents), 'Success', ''};
        successCount = successCount + 1;

    catch ME

        %% ---------------- 4.16 Error Handling -----------------
        % Record processing errors and continue with the next EEG.
        processingLog(fileIdx,:) = {subjectID, '', NaN, 'Failed', ME.message};
        failedCount = failedCount + 1;
        failedFiles{end + 1} = setName;

        fprintf('\n========== PROCESSING FAILED ==========\n');
        fprintf('EEG file : %s\n', setName);
        fprintf('Error    : %s\n', ME.message);
        fprintf('=======================================\n');

    end

    %% ---------------- 4.17 Release Variables ------------------
    clear EEG blinks blinkFits params blinkEvents
    clear startSample peakSample endSample
    clear startTime peakTime endTime duration
    clear blinkID invalidMask

    close all;

end

%% ==================== 5. Batch Summary ======================
logTable = cell2table(processingLog, 'VariableNames', ...
    {'Subject','InterpolatedChannels','BlinkCount','Status','ErrorMessage'});
writetable(logTable, fullfile(OUTPUT_ROOT, 'step1_processing_log.csv'));

fprintf('\n');
fprintf('============================================================\n');
fprintf('BLINKER BATCH PROCESSING COMPLETED\n');
fprintf('============================================================\n');
fprintf('Total EEG files : %d\n', nFiles);
fprintf('Successful runs : %d\n', successCount);
fprintf('Failed runs     : %d\n', failedCount);

if ~isempty(failedFiles)
    fprintf('\nFailed EEG files:\n');
    for i = 1:numel(failedFiles)
        fprintf('  %s\n', failedFiles{i});
    end
end

fprintf('\nCSV output directory:\n%s\n', OUTPUT_ROOT);
fprintf('============================================================\n');
if failedCount > 0
    error('Step 1 incomplete: %d recordings failed. Review the processing log.', failedCount);
end

%% ==================== 6. Local Functions ====================
function labels = normalizeChannelLabels(labels)
    labels = upper(strtrim(string(labels)));
    labels = replace(labels, "'", "");
    labels = replace(labels, '"', "");
    labels = replace(labels, " ", "");
end
