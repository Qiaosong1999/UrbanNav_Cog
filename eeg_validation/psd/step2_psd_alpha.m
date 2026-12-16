% ============================================================
% STEP 2: Channel-level Alpha power from revised Step 1 PSD files.
% Main: first 1 s per stimulus in all six tasks.
% Supplement: all complete windows, averaged within each stimulus first.
% Relative power = integral of band PSD / integral of 1-30 Hz PSD.
% Exact band boundaries are inserted by linear interpolation.
% No EEG loading, filtering, baseline correction or FFT is repeated.
% ============================================================
clear; clc;
%% 1. Project-relative paths and configuration
SCRIPT_DIR = fileparts(mfilename('fullpath'));
PROJECT_ROOT = fileparts(fileparts(fileparts(SCRIPT_DIR)));
INPUT_DIR = fullfile(PROJECT_ROOT,'data','eeg_validation','psd','step1_psd');
OUT_DIR = fullfile(PROJECT_ROOT,'data','eeg_validation','psd','psd_topomap');
USE_TEST_INPUT = false; % true: read step1_psd_test and write psd_topomap_test
if USE_TEST_INPUT
    INPUT_DIR = [INPUT_DIR '_test']; OUT_DIR = [OUT_DIR '_test'];
end
TASKS = "task" + string(1:6);
F_TOTAL = [1 30];
F_ALPHA = [8 13];
FS = 500; NFFT = 1024; NCHAN = 32;
WIN_SEC = 1; OVERLAP_RATIO = 0; TIME_WINDOW_MS = [0 1000];
assert(isfolder(INPUT_DIR),'Missing Step 1 directory: %s',INPUT_DIR);
LOG_PATH = fullfile(INPUT_DIR,'processing_audit.tsv');
assert(isfile(LOG_PATH),'Missing Step 1 audit: %s',LOG_PATH);
if ~isfolder(OUT_DIR), mkdir(OUT_DIR); end
%% 2. Read and validate Step 1 audit
opts = detectImportOptions(LOG_PATH,'FileType','text','Delimiter','\t');
textFields = {'OutputSubject','Task','PSDFile','Status'};
required = [textFields,{'GlobalEpochIndex','Windows'}];
assert(all(ismember(required,opts.VariableNames)),'Missing Step 1 audit fields.');
opts = setvartype(opts,textFields,'string');
A = readtable(LOG_PATH,opts);
assert(~isempty(A) && all(ismember(A.Status,["OK","TooShort","Failed"])),'Invalid Step 1 audit.');
assert(~any(A.Status=="Failed"),'Step 1 contains failed epochs. Resolve them first.');
assert(all(ismember(A.Task,TASKS)),'Invalid task in audit.');
assert(all(~ismissing(A.OutputSubject) & strlength(A.OutputSubject)>0),'Invalid subject IDs.');
assert(all(isfinite(A.GlobalEpochIndex) & A.GlobalEpochIndex>=1 & A.GlobalEpochIndex==fix(A.GlobalEpochIndex)),'Invalid epoch index.');
assert(numel(unique(A.OutputSubject+"|"+string(A.GlobalEpochIndex)))==height(A),'Duplicate global epoch index.');
M = A(A.Status=="OK",:);
assert(~isempty(M),'No valid PSD files.');
assert(all(~ismissing(M.PSDFile) & strlength(M.PSDFile)>0),'Missing PSD filenames.');
assert(all(isfinite(M.Windows) & M.Windows>=1 & M.Windows==fix(M.Windows)),'Invalid window count.');
assert(all(M.Windows(M.Task~="task1")==1),'Task 2-6 must have one window per epoch.');
assert(numel(unique(M.Task+"/"+M.PSDFile))==height(M),'Duplicate PSD filenames.');
assert(all(A.Windows(A.Status=="TooShort")==0) && all(A.Task(A.Status=="TooShort")=="task1"),'Unexpected short epoch.');
M = sortrows(M,{'OutputSubject','GlobalEpochIndex'});
% Use a common channel order for all tasks; align by channel label.
D = load(fullfile(INPUT_DIR,char(M.Task(1)),char(M.PSDFile(1))),'labels','chanlocs','freqs_hz');
chan_labels = cellstr(string(D.labels(:)))'; chanlocs = D.chanlocs;
assert(numel(chan_labels)==NCHAN && numel(unique(lower(string(chan_labels))))==NCHAN,'Invalid reference labels.');
assert(numel(chanlocs)==NCHAN && isequal(lower(string({chanlocs.labels})),lower(string(chan_labels))),'Reference channel locations mismatch.');
freqs_hz = double(D.freqs_hz(:));
expected_f = (0:NFFT/2)'*FS/NFFT;
assert(isequal(size(freqs_hz),size(expected_f)) && max(abs(freqs_hz-expected_f))<1e-8,'Unexpected Step 1 frequency grid.');
% Precompute integration weights once (piecewise-linear PSD).
wTotal = integration_weights(freqs_hz,F_TOTAL);
wBand = integration_weights(freqs_hz,F_ALPHA);
%% 3. Compute band power, then aggregate at the participant level
for ti = 1:numel(TASKS)
    TASK = char(TASKS(ti));
    task_rows = A(A.Task==TASKS(ti),:);
    R = M(M.Task==TASKS(ti),:);
    task_dir = fullfile(INPUT_DIR,TASK);
    assert(isfolder(task_dir),'Missing task folder: %s',task_dir);
    F = dir(fullfile(task_dir,'*.mat'));
    assert(isequal(sort(string({F.name})'),sort(R.PSDFile(:))),'PSD file/audit mismatch: %s',TASK);
    if isempty(R), warning('No valid PSD files: %s',TASK); continue; end
    sub_ids = cellstr(unique(task_rows.OutputSubject,'stable'))';
    nSub = numel(sub_ids);
    [found,si_map] = ismember(R.OutputSubject,string(sub_ids));
    assert(all(found),'Subject mapping failed.');
    % Main: mean of per-channel, per-stimulus first-window ratios.
    % Supplement: mean of window ratios within each stimulus, then mean
    % across stimuli. Long Task 1 stimuli do not receive extra weight.
    sum_rel = zeros(nSub,NCHAN); sum_abs = sum_rel; sum_total = sum_rel;
    sum_rel_all = sum_rel; sum_abs_all = sum_rel; sum_total_all = sum_rel;
    n_used = zeros(nSub,1); n_windows = n_used;
    n_files_total = n_used; n_files_ok = n_used; n_too_short = n_used;
    for s = 1:nSub
        mask = task_rows.OutputSubject==string(sub_ids{s});
        n_files_total(s) = sum(mask);
        n_too_short(s) = sum(mask & task_rows.Status=="TooShort");
    end
    % Preserve individual window results for eye-tracking sensitivity tests.
    % Rows correspond to windows; columns correspond to EEG channels.
    nw_total = sum(R.Windows);
    rel_window = nan(nw_total,NCHAN,'single');
    abs_window = nan(nw_total,NCHAN,'single');
    total_window = nan(nw_total,NCHAN,'single');
    Subject = strings(nw_total,1); GlobalEpochIndex = zeros(nw_total,1);
    WindowIndex = zeros(nw_total,1); StartMs = zeros(nw_total,1);
    EndMsExclusive = zeros(nw_total,1); SourceFirstSample = zeros(nw_total,1);
    SourceLastSample = zeros(nw_total,1); PSDFile = strings(nw_total,1);
    IsFirstWindow = false(nw_total,1); pos = 0;
    for k = 1:height(R)
        Q = R(k,:); s = si_map(k);
        file = fullfile(task_dir,char(Q.PSDFile));
        try
            D = load(file,'psd','freqs_hz','meta','params','task','subject','labels');
            assert(string(D.task)==Q.Task && string(D.subject)==Q.OutputSubject,'Subject/task mismatch.');
            p = D.params;
            assert(p.fs_hz==FS && p.nfft==NFFT && p.window_samples==FS && p.window_ms==1000 && p.overlap_samples==0 && p.remove_window_mean && p.baseline_excluded && strcmp(p.window,'symmetric Hamming') && strcmp(p.method,'one-sided modified periodogram'),'Inconsistent Step 1 parameters.');
            assert(isequal(double(D.freqs_hz(:)),freqs_hz),'Frequency axis mismatch.');
            labels_now = lower(string(D.labels(:)));
            assert(numel(labels_now)==NCHAN && numel(unique(labels_now))==NCHAN,'Invalid channel labels.');
            [hit,idx] = ismember(lower(string(chan_labels)),labels_now);
            assert(all(hit),'Channel mismatch.');
            nw = Q.Windows;
            assert(size(D.psd,1)==numel(freqs_hz) && size(D.psd,2)==NCHAN && size(D.psd,3)==nw && numel(D.meta)==nw,'PSD dimensions mismatch.');
            assert(all([D.meta.global_epoch_index]==Q.GlobalEpochIndex),'Global epoch index mismatch.');
            assert(isequal([D.meta.window_index],1:nw) && isequal([D.meta.start_ms],(0:nw-1)*1000) && isequal([D.meta.end_ms_exclusive],(1:nw)*1000) && isequal(logical([D.meta.is_first_window]),(1:nw)==1),'Window timing mismatch.');
            P = reshape(double(D.psd(:,idx,:)),numel(freqs_hz),[]);
            assert(isreal(P) && all(isfinite(P(:))) && all(P(:)>=0),'Invalid PSD values.');
            T = reshape(wTotal'*P,NCHAN,nw)';
            B = reshape(wBand'*P,NCHAN,nw)';
            assert(all(T(:)>0) && all(B(:)>=0),'Zero/invalid total or band power.');
            RP = B./T;
            assert(all(RP(:)<=1+1e-10),'Relative power exceeds one.');
            ii = pos+(1:nw);
            rel_window(ii,:) = single(RP); abs_window(ii,:) = single(B); total_window(ii,:) = single(T);
            Subject(ii) = Q.OutputSubject; GlobalEpochIndex(ii) = Q.GlobalEpochIndex;
            WindowIndex(ii) = [D.meta.window_index]'; StartMs(ii) = [D.meta.start_ms]';
            EndMsExclusive(ii) = [D.meta.end_ms_exclusive]';
            SourceFirstSample(ii) = [D.meta.source_first_sample]'; SourceLastSample(ii) = [D.meta.source_last_sample]';
            PSDFile(ii) = Q.PSDFile; IsFirstWindow(ii) = [D.meta.is_first_window]';
            pos = pos+nw;
            sum_rel(s,:) = sum_rel(s,:)+RP(1,:);
            sum_abs(s,:) = sum_abs(s,:)+B(1,:);
            sum_total(s,:) = sum_total(s,:)+T(1,:);
            sum_rel_all(s,:) = sum_rel_all(s,:)+mean(RP,1);
            sum_abs_all(s,:) = sum_abs_all(s,:)+mean(B,1);
            sum_total_all(s,:) = sum_total_all(s,:)+mean(T,1);
            n_used(s) = n_used(s)+1; n_files_ok(s) = n_files_ok(s)+1;
            n_windows(s) = n_windows(s)+nw;
        catch ME
            error('Band power failed for %s (index %d): %s',char(Q.PSDFile),Q.GlobalEpochIndex,ME.message);
        end
        if mod(k,500)==0 || k==height(R)
            fprintf('[%s] %d/%d epochs\n',TASK,k,height(R));
        end
    end
    assert(pos==nw_total && sum(n_used)==height(R),'Window or epoch accounting mismatch.');
    denominator = n_used; denominator(denominator==0) = NaN;
    rel_alpha_ch = sum_rel./denominator;
    abs_alpha_ch = sum_abs./denominator;
    total_power_ch = sum_total./denominator;
    rel_alpha_ch_all = sum_rel_all./denominator;
    abs_alpha_ch_all = sum_abs_all./denominator;
    total_power_ch_all = sum_total_all./denominator;
    task_mean = mean(rel_alpha_ch,1,'omitnan');
    task_mean_all = mean(rel_alpha_ch_all,1,'omitnan');
    task_mean_abs = mean(abs_alpha_ch,1,'omitnan');
    task_mean_abs_all = mean(abs_alpha_ch_all,1,'omitnan');
    % Legacy variable names retained for existing topographic plotting code.
    fs_used = FS; fs_template = FS; times_ms = (0:FS-1)*1000/FS;
    note = 'Alpha: main first 1 s; all-window supplement stimulus-weighted; ratios computed per window then averaged. Exact-boundary linear interpolation and trapezoidal integration; total 1-30 Hz. Absolute power in uV^2 if input EEG is in uV.';
    out_mat = fullfile(OUT_DIR,sprintf('%s_relalpha_channel_subject.mat',TASK));
    save(out_mat,'TASK','sub_ids','chan_labels','chanlocs','times_ms','TIME_WINDOW_MS', ...
        'F_TOTAL','F_ALPHA','WIN_SEC','OVERLAP_RATIO','fs_template','fs_used','NFFT','freqs_hz', ...
        'rel_alpha_ch','abs_alpha_ch','total_power_ch','rel_alpha_ch_all','abs_alpha_ch_all','total_power_ch_all', ...
        'task_mean','task_mean_all','task_mean_abs','task_mean_abs_all','n_files_total','n_files_ok','n_used','n_too_short','n_windows','note','-v7.3');
    window_meta = table(Subject,GlobalEpochIndex,WindowIndex,StartMs,EndMsExclusive,SourceFirstSample,SourceLastSample,PSDFile,IsFirstWindow);
    save(fullfile(OUT_DIR,sprintf('%s_alpha_power_window.mat',TASK)), ...
        'TASK','chan_labels','chanlocs','F_TOTAL','F_ALPHA','window_meta','rel_window','abs_window','total_window','note','-v7.3');
    summary = table(string(sub_ids(:)),n_files_total,n_files_ok,n_too_short,n_windows, ...
        'VariableNames',{'Subject','RetainedEpochs','ProcessedEpochs','TooShortEpochs','Windows'});
    writetable(summary,fullfile(OUT_DIR,sprintf('%s_alpha_summary.csv',TASK)));
    fprintf('Saved: %s\n',out_mat);
end
fprintf('Alpha power completed: %s\n',OUT_DIR);
%% Local function: integrate piecewise-linear PSD over exact band limits
function w = integration_weights(f,band)
    assert(band(1)>=f(1) && band(2)<=f(end) && band(2)>band(1),'Band outside frequency grid.');
    % Integrate each overlapping linear interval analytically. Equivalent
    % to inserting exact boundary values using interp1 and applying trapz.
    w = zeros(numel(f),1);
    for i = 1:numel(f)-1
        lo = max(f(i),band(1)); hi = min(f(i+1),band(2));
        if hi<=lo, continue; end
        h = f(i+1)-f(i);
        t0 = (lo-f(i))/h; t1 = (hi-f(i))/h;
        right = (hi-lo)*(t0+t1)/2;
        w(i) = w(i)+(hi-lo)-right;
        w(i+1) = w(i+1)+right;
    end
    assert(abs(sum(w)-diff(band))<1e-10,'Integration weights failed.');
end
