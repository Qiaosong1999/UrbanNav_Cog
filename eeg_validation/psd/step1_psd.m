% ============================================================
% STEP 1: Channel-level PSD of retained Step 8 EEG epochs
% Task 1: all complete non-overlapping 1-s stimulus windows.
% Tasks 2-6: first 1 s following stimulus onset.
% No baseline samples before 0 ms, no filtering or ICA repeated.
% Preserve participant-wide global indices and original timing metadata.
% ============================================================
clear; clc;
%% 1. Project-relative paths and configuration
% Script location: PROJECT_ROOT/code/eeg_validation/psd/step1_psd.m
SCRIPT_DIR = fileparts(mfilename('fullpath'));
PROJECT_ROOT = fileparts(fileparts(fileparts(SCRIPT_DIR)));
INPUT_DIR = fullfile(PROJECT_ROOT,'UrbanNav_Cog','preprocessed_eeg');
OUTPUT_DIR = fullfile(PROJECT_ROOT,'data','eeg_validation','psd','step1_psd');
% Share the full release rejection log with the ERP module.
LOG_PATH = fullfile(PROJECT_ROOT,'code','eeg_validation','erp','epoch_rejection_log.csv');
TASKS = "task" + string(1:6);
FS = 500; NCHAN = 32; WIN_MS = 1000; N = FS; NFFT = 1024;
REMOVE_WINDOW_MEAN = true;
TEST_SUBJECTS = strings(0,1); % Example: "P77"; empty means all.
if ~exist('pop_loadset','file'), eeglab; end
assert(isfolder(INPUT_DIR) && isfile(LOG_PATH),'Missing preprocessed EEG directory or release rejection log.');
%% 2. Validate Step 8 log and match all retained files
opts = detectImportOptions(LOG_PATH);
fields = {'Subject','OutputSubject','Task','ExperimentScene','OutputFile','Status','EventType'};
required = [fields,{'EpochIndex','GlobalEpochIndex','TrialRow','SourceStartSample', ...
    'SourceEndSample','CombinedStartSample','CombinedEndSample','EpochPoints'}];
assert(all(ismember(required,opts.VariableNames)),'Missing Step 8 log fields.');
opts = setvartype(opts,fields,'string');
opts = setvartype(opts,required(numel(fields)+1:end),'double');
L = readtable(LOG_PATH,opts);
assert(~isempty(L) && all(ismember(L.Status,["Retained","Rejected","Failed"])),'Invalid Step 8 log.');
assert(~any(L.Status=="Failed"),'Step 8 has failed epochs; resolve before PSD.');
M = L(L.Status=="Retained",:);
assert(~isempty(M),'No retained epochs.');
assert(all(ismember(M.Task,TASKS)),'Invalid task.');
assert(all(isfinite(M.GlobalEpochIndex) & M.GlobalEpochIndex>=1 & M.GlobalEpochIndex==fix(M.GlobalEpochIndex)),'Invalid global index.');
keys = M.OutputSubject+"|"+string(M.GlobalEpochIndex);
assert(numel(unique(keys))==height(M),'Duplicate participant-global index.');
expectedSubject = M.Subject; expectedSubject(expectedSubject=="P77_2")="P77";
assert(isequal(expectedSubject,M.OutputSubject),'Participant consolidation mismatch.');
% OutputFile is relative to preprocessed_eeg and already includes the task.
M.OutputFile = replace(M.OutputFile,char(92),'/');
assert(all(~ismissing(M.OutputFile) & strlength(M.OutputFile)>0),'Missing retained paths.');
assert(numel(unique(M.OutputFile))==height(M),'Duplicate retained paths.');
% Validate identity and precompute unique flat PSD names for downstream scripts.
psd_names = strings(height(M),1);
for k = 1:height(M)
    token = regexp(char(M.OutputFile(k)), ...
        '^(task[1-6])/(P\d+(?:_\d+)?)/(scene-\d{4})/([A-Za-z0-9_-]+)_(\d+)\.set$', ...
        'tokens','once');
    assert(~isempty(token),'Invalid release path: %s',char(M.OutputFile(k)));
    assert(strcmp(token{1},char(M.Task(k))) && ...
           strcmp(token{2},char(M.OutputSubject(k))) && ...
           str2double(token{5})==M.GlobalEpochIndex(k), ...
           'Release filename identity mismatch.');
    psd_names(k) = string(strjoin(token(2:5),'_')) + "_psd.mat";
end
assert(numel(unique(lower(M.Task+"/"+psd_names)))==height(M),'Duplicate PSD destination.');
for task = TASKS
    d = fullfile(INPUT_DIR,char(task));
    assert(isfolder(d),'Missing task directory: %s',d);
    F = dir(fullfile(d,'**','*.set'));
    actual = strings(numel(F),1);
    for fi = 1:numel(F)
        absolute = fullfile(F(fi).folder,F(fi).name);
        actual(fi) = replace(string(absolute(numel(INPUT_DIR)+2:end)),char(92),'/');
    end
    expected = M.OutputFile(M.Task==task);
    assert(isequal(sort(actual(:)),sort(expected(:))),'Release file/log mismatch: %s',d);
end
if ~isempty(TEST_SUBJECTS)
    TEST_SUBJECTS=upper(string(TEST_SUBJECTS));
    TEST_SUBJECTS(TEST_SUBJECTS=="P77_2")="P77";
    M=M(ismember(M.OutputSubject,TEST_SUBJECTS),:);
    OUTPUT_DIR=[OUTPUT_DIR '_test'];
end
assert(~isempty(M),'No selected epochs.');
M=sortrows(M,{'OutputSubject','GlobalEpochIndex'});
if isfolder(OUTPUT_DIR)
    F=dir(fullfile(OUTPUT_DIR,'**','*.mat'));
    assert(isempty(F),'Existing MAT files: back up and clear %s',OUTPUT_DIR);
else
    mkdir(OUTPUT_DIR);
end
for task=TASKS
    d=fullfile(OUTPUT_DIR,char(task)); if ~isfolder(d), mkdir(d); end
end
%% 3. Common spectral parameters
w=0.54-0.46*cos(2*pi*(0:N-1)'/(N-1)); % symmetric Hamming
freqs_hz=(0:NFFT/2)'*FS/NFFT;
params=struct('method','one-sided modified periodogram','fs_hz',FS, ...
    'window_ms',WIN_MS,'window_samples',N,'window','symmetric Hamming', ...
    'overlap_samples',0,'nfft',NFFT,'bin_spacing_hz',FS/NFFT, ...
    'remove_window_mean',REMOVE_WINDOW_MEAN,'analysis_band_hz',[1 30], ...
    'baseline_excluded',true,'psd_unit','uV^2/Hz (assuming EEG input in uV)');
A=M;
A.PSDFile=strings(height(M),1); A.Windows=zeros(height(M),1);
A.PostOnsetSamples=nan(height(M),1); A.UnusedPostOnsetSamples=nan(height(M),1);
A.Status=repmat("Failed",height(M),1); A.ErrorMessage=strings(height(M),1);
fprintf('Input: %s\nOutput: %s\nRetained epochs: %d\n',INPUT_DIR,OUTPUT_DIR,height(M));
%% 4. Compute PSD separately for each retained epoch and channel
for k=1:height(M)
    Q=M(k,:); tmp='';
    try
        task=char(Q.Task); subject=char(Q.OutputSubject);
        source_file=char(Q.OutputFile);
        % Resolve the nested release path without changing directories.
        [epochDir,epochName,epochExt] = fileparts(fullfile(INPUT_DIR,source_file));
        EEG=pop_loadset('filename',[epochName epochExt],'filepath',epochDir);
        assert(EEG.trials==1 && EEG.nbchan==NCHAN && EEG.srate==FS,'Invalid EEG dimensions or sampling rate.');
        assert(isnumeric(EEG.data) && isreal(EEG.data) && isequal(size(EEG.data),[NCHAN EEG.pnts]) && all(isfinite(EEG.data(:))),'Invalid EEG matrix.');
        assert(EEG.pnts==Q.EpochPoints && EEG.pnts==Q.SourceEndSample-Q.SourceStartSample+1 && EEG.pnts==Q.CombinedEndSample-Q.CombinedStartSample+1,'Sample count mismatch.');
        assert(string(EEG.subject)==Q.OutputSubject && string(EEG.condition)==Q.Task,'Subject/task mismatch.');
        X=EEG.etc.epoch_restore;
        assert(EEG.etc.epoch_extraction.baseline_corrected && EEG.etc.epoch_extraction.ica_applied,'Required preprocessing missing.');
        assert(string(X.original_recording_id)==Q.Subject && string(X.output_subject)==Q.OutputSubject && string(X.experiment_scene)==Q.ExperimentScene && X.original_epoch_index==Q.EpochIndex && X.global_epoch_index==Q.GlobalEpochIndex && X.trial_row==Q.TrialRow,'Epoch identity mismatch.');
        assert(X.source_start_sample==Q.SourceStartSample && X.source_end_sample==Q.SourceEndSample && X.combined_start_sample==Q.CombinedStartSample && X.combined_end_sample==Q.CombinedEndSample,'Sample mapping mismatch.');
        source_times_ms=double(X.stimulus_relative_times_ms(:)');
        assert(numel(source_times_ms)==EEG.pnts && all(isfinite(source_times_ms)) && all(abs(source_times_ms-(-200+(0:EEG.pnts-1)*1000/FS))<1e-6),'Invalid stimulus-relative time axis.');
        i0=find(abs(source_times_ms)<1e-6,1);
        assert(~isempty(i0),'Missing stimulus onset.');
        labels={EEG.chanlocs.labels}; chanlocs=EEG.chanlocs;
        assert(numel(labels)==NCHAN && numel(unique(lower(string(labels))))==NCHAN,'Invalid channel labels.');
        % Task 1 assumes the Step 7 epoch ends with stimulus presentation.
        % If the upstream epoch includes a post-stimulus period, replace
        % available with the number of samples inside actual presentation.
        available=EEG.pnts-i0+1;
        A.PostOnsetSamples(k)=available;
        if Q.Task=="task1", nw=floor(available/N); else, nw=min(1,floor(available/N)); end
        A.UnusedPostOnsetSamples(k)=available-nw*N;
        if nw==0
            assert(Q.Task=="task1",'Task 2-6 epoch shorter than 1 s.');
            A.Status(k)="TooShort";
            fprintf('[%d/%d] %s | TooShort\n',k,height(M),source_file);
            continue;
        end
        psd=zeros(numel(freqs_hz),NCHAN,nw,'single');
        meta=repmat(struct('source_trial',1,'epoch_index',Q.GlobalEpochIndex, ...
            'global_epoch_index',Q.GlobalEpochIndex,'original_epoch_index',Q.EpochIndex, ...
            'window_index',0,'start_ms',0,'end_ms_exclusive',0,'first_sample',0, ...
            'last_sample',0,'source_first_sample',0,'source_last_sample',0, ...
            'combined_first_sample',0,'combined_last_sample',0,'is_first_window',false),nw,1);
        for j=1:nw
            a=i0+(j-1)*N; b=a+N-1;
            x=double(EEG.data(:,a:b))'; % samples x channels
            if REMOVE_WINDOW_MEAN, x=x-mean(x,1); end
            F=fft(x.*w,NFFT,1);
            P=abs(F(1:NFFT/2+1,:)).^2/(FS*sum(w.^2));
            P(2:end-1,:)=2*P(2:end-1,:); % exclude DC and Nyquist from doubling
            assert(all(isfinite(P(:))) && all(P(:)<=double(realmax('single'))),'Invalid PSD.');
            psd(:,:,j)=single(P);
            meta(j).window_index=j; meta(j).start_ms=(j-1)*WIN_MS;
            meta(j).end_ms_exclusive=j*WIN_MS;
            meta(j).first_sample=a; meta(j).last_sample=b;
            meta(j).source_first_sample=X.source_start_sample+a-1;
            meta(j).source_last_sample=X.source_start_sample+b-1;
            meta(j).combined_first_sample=X.combined_start_sample+a-1;
            meta(j).combined_last_sample=X.combined_start_sample+b-1;
            meta(j).is_first_window=(j==1);
        end
        source_epoch=EEG.epoch; source_event=EEG.event; source_urevent=EEG.urevent;
        source_sampling_rate=EEG.srate; source_relative_path=source_file;
        epoch_restore=X; epoch_extraction=EEG.etc.epoch_extraction; epoch_mapping=Q;
        parts=split(Q.OutputFile,'/');
        [~,stem]=fileparts(char(parts(4)));
        outname=[char(parts(2)) '_' char(parts(3)) '_' stem '_psd.mat'];
        dest=fullfile(OUTPUT_DIR,task,outname);
        tmp=[tempname(fullfile(OUTPUT_DIR,task)) '.mat'];
        save(tmp,'psd','freqs_hz','meta','params','task','subject','labels','chanlocs', ...
            'source_relative_path','source_times_ms','source_sampling_rate','source_epoch', ...
            'source_event','source_urevent','epoch_restore','epoch_extraction','epoch_mapping','-v7.3');
        [ok,msg]=movefile(tmp,dest); assert(ok,'Save failed: %s',msg);
        A.PSDFile(k)=string(outname); A.Windows(k)=nw; A.Status(k)="OK";
        fprintf('[%d/%d] %s | windows=%d\n',k,height(M),source_file,nw);
    catch ME
        if ~isempty(tmp) && isfile(tmp), delete(tmp); end
        A.ErrorMessage(k)=string(ME.message);
        fprintf(2,'[ERROR] %s index %d: %s\n',char(Q.OutputSubject),Q.GlobalEpochIndex,ME.message);
    end
    clear EEG psd;
end
%% 5. Save audit and participant/task window counts
writetable(A,fullfile(OUTPUT_DIR,'processing_audit.tsv'),'FileType','text','Delimiter','\t');
[g,sub,taskName]=findgroups(A.OutputSubject,A.Task);
S=table(sub,taskName,splitapply(@numel,A.Windows,g), ...
    splitapply(@sum,double(A.Status=="OK"),g), ...
    splitapply(@sum,double(A.Status=="TooShort"),g), ...
    splitapply(@sum,double(A.Status=="Failed"),g),splitapply(@sum,A.Windows,g), ...
    'VariableNames',{'Subject','Task','RetainedEpochs','ProcessedEpochs','TooShortEpochs','FailedEpochs','Windows'});
writetable(S,fullfile(OUTPUT_DIR,'step1_subject_task_summary.csv'));
F=dir(fullfile(OUTPUT_DIR,'**','*.mat'));
assert(numel(F)==sum(A.Status=="OK"),'Output MAT count mismatch.');
fprintf('Processed=%d | Too short=%d | Failed=%d | Windows=%d\n',sum(A.Status=="OK"),sum(A.Status=="TooShort"),sum(A.Status=="Failed"),sum(A.Windows));
assert(~any(A.Status=="Failed"),'PSD incomplete: review processing_audit.tsv.');
assert(any(A.Status=="OK"),'No PSD files created.');
fprintf('STEP 1 COMPLETED. Output: %s\n',OUTPUT_DIR);
