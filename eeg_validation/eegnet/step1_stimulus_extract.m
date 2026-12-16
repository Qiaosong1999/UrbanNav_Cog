% ============================================================
% STEP 1: Extract stimulus-level EEG segments for classification
% Task 1: use recorded image onsets within each route epoch.
% Tasks 2-6: use the stimulus-relative time axis of each epoch.
% Output: 32 channels x 500 samples x number of stimuli per SET.
% No averaging, z-scoring, filtering, resampling or baseline correction.
% Requires EEGLAB and retained Step 8 EEG datasets.
% ============================================================
clear; clc;

%% 1. Project-relative paths and configuration
% Script location: code/eeg_validation/eegnet/
SCRIPT_DIR = fileparts(mfilename('fullpath'));
PROJECT_ROOT = fileparts(fileparts(fileparts(SCRIPT_DIR)));
assert(isfolder(fullfile(PROJECT_ROOT,'UrbanNav_Cog','preprocessed_eeg')), ...
    'Project root not found. Check the script location: %s',PROJECT_ROOT);
INPUT_DIR = fullfile(PROJECT_ROOT,'UrbanNav_Cog','preprocessed_eeg');
EVENT_DIR = fullfile(PROJECT_ROOT,'data','eeg_validation','eegnet','step0_timestamp_assign','task1');
OUTPUT_DIR = fullfile(PROJECT_ROOT,'data','eeg_validation','eegnet','step1_stimulus_extract');
LOG_PATH = fullfile(PROJECT_ROOT,'code','eeg_validation','erp','epoch_rejection_log.csv');
TASKS = "task" + string(1:6);
FS = 500;
NCHAN = 32;
N = 500;
DT = 1000/FS;
ONSET_TOL_MS = DT; % Allow one sample of original epoch-onset quantisation.
TEST_SUBJECTS = strings(0,1); % Example: "P91" or ["P77","P91"]. Empty means all.
if ~exist('pop_loadset','file'), eeglab; end
assert(isfile(LOG_PATH) && isfolder(EVENT_DIR),'Missing Step 8 log or Task 1 event directory.');

%% 2. Read and validate the retained epoch inventory
opts = detectImportOptions(LOG_PATH);
textFields = {'Subject','OutputSubject','Task','ExperimentScene','OutputFile','Status','EventType'};
required = [textFields,{'EpochIndex','GlobalEpochIndex','TrialRow','SourceStartSample', ...
    'SourceEndSample','CombinedStartSample','CombinedEndSample','EpochPoints'}];
assert(all(ismember(required,opts.VariableNames)),'Missing Step 8 log fields.');
opts = setvartype(opts,textFields,'string');
opts = setvartype(opts,required(numel(textFields)+1:end),'double');
L = readtable(LOG_PATH,opts);
assert(all(ismember(L.Status,["Retained","Rejected","Failed"])),'Invalid Step 8 status.');
assert(~any(L.Status=="Failed"),'Resolve failed Step 8 epochs before extraction.');
M = L(L.Status=="Retained",:);
assert(~isempty(M) && all(ismember(M.Task,TASKS)),'Invalid retained epoch inventory.');
assert(all(isfinite(M.GlobalEpochIndex) & M.GlobalEpochIndex>=1 & ...
    M.GlobalEpochIndex==fix(M.GlobalEpochIndex)),'Invalid global epoch indices.');
assert(numel(unique(M.OutputSubject+"|"+string(M.GlobalEpochIndex)))==height(M), ...
    'Duplicate participant-global epoch index.');
expectedSubject = M.Subject;
expectedSubject(expectedSubject=="P77_2") = "P77";
assert(isequal(expectedSubject,M.OutputSubject),'Participant consolidation mismatch.');
% Published paths already include the task; do not prepend it again.
M.OutputFile = replace(M.OutputFile,char(92),'/');
assert(all(~ismissing(M.OutputFile) & strlength(M.OutputFile)>0),'Missing retained paths.');
assert(numel(unique(lower(M.OutputFile)))==height(M),'Duplicate retained paths.');
for k=1:height(M)
    tok=regexp(char(M.OutputFile(k)), ...
        '^(task[1-6])/(P\d+)/(scene-\d{4})/([A-Za-z0-9_-]+)_(\d+)\.set$','tokens','once');
    assert(~isempty(tok),'Invalid release path: %s',char(M.OutputFile(k)));
    assert(string(tok{1})==M.Task(k) && string(tok{2})==M.OutputSubject(k) && ...
        str2double(tok{5})==M.GlobalEpochIndex(k),'Release filename identity mismatch.');
end
for task=TASKS
    d=fullfile(INPUT_DIR,char(task));
    assert(isfolder(d),'Missing task directory: %s',d);
    F=dir(fullfile(d,'**','*.set'));
    actual=strings(numel(F),1);
    for j=1:numel(F)
        absolute=fullfile(F(j).folder,F(j).name);
        actual(j)=replace(string(absolute(numel(INPUT_DIR)+2:end)),char(92),'/');
    end
    expected=M.OutputFile(M.Task==task);
    assert(isequal(sort(actual(:)),sort(expected(:))),'SET/log mismatch: %s',char(task));
end
if ~isempty(TEST_SUBJECTS)
    TEST_SUBJECTS = upper(string(TEST_SUBJECTS));
    TEST_SUBJECTS(TEST_SUBJECTS=="P77_2") = "P77";
    M = M(ismember(M.OutputSubject,TEST_SUBJECTS),:);
    OUTPUT_DIR = [OUTPUT_DIR '_test'];
end
assert(~isempty(M),'No selected retained epochs.');
M = sortrows(M,{'OutputSubject','GlobalEpochIndex'});
assert(~isfolder(OUTPUT_DIR),'Output directory already exists. Back up or remove it: %s',OUTPUT_DIR);
mkdir(OUTPUT_DIR);
for task = TASKS, mkdir(fullfile(OUTPUT_DIR,char(task))); end

%% 3. Index Task 1 event files by original recording and experiment scene
% Support both P91_scene-0385.txt and p91_scene-0385_task1_time_log.txt.
% P77 and P77_2 must remain separate on the EEG recording time axis.
F = dir(fullfile(EVENT_DIR,'*.txt'));
eventMap = containers.Map('KeyType','char','ValueType','any');
for j = 1:numel(F)
    tok = regexpi(F(j).name,'^(p\d+(?:_\d+)?)_(scene-\d{4})(?:_.*)?\.txt$','tokens','once');
    if isempty(tok), continue; end
    rec = upper(string(tok{1}));
    if rec=="P010", rec="P10"; end
    if rec=="P69_2", rec="P69"; end
    key = char(rec+"|"+lower(string(tok{2})));
    path = fullfile(F(j).folder,F(j).name);
    if isKey(eventMap,key)
        paths = eventMap(key); paths{end+1}=path; eventMap(key)=paths;
    else
        eventMap(key)={path};
    end
end

%% 4. Extract segments and retain full provenance
A = M;
A.ExtractionStatus = repmat("Failed",height(M),1);
A.MATFile = strings(height(M),1);
A.ExpectedStimuli = nan(height(M),1);
A.ExtractedStimuli = zeros(height(M),1);
A.SkippedStimuli = zeros(height(M),1);
A.ErrorMessage = strings(height(M),1);
manifestParts = cell(height(M),1);
labels_ref = strings(0,1);
params = struct('fs_hz',FS,'n_channels',NCHAN,'segment_samples',N, ...
    'segment_duration_ms',N*DT,'baseline_excluded',true,'averaged',false,'zscored',false, ...
    'task1_alignment','recorded onset relative to route onset, nearest EEG sample');
fprintf('Input: %s\nOutput: %s\nRetained epochs: %d\n',INPUT_DIR,OUTPUT_DIR,height(M));
for k = 1:height(M)
    Q = M(k,:);
    tmp = '';
    try
        task = char(Q.Task);
        source_file = char(Q.OutputFile);
        token = regexp(source_file,'^(task[1-6])/(P\d+)/(scene-\d{4})/([A-Za-z0-9_-]+)_(\d+)\.set$','tokens','once');
        assert(~isempty(token) && string(token{1})==Q.Task && ...
            string(token{2})==Q.OutputSubject && str2double(token{5})==Q.GlobalEpochIndex, ...
            'Filename identity mismatch.');
        [source_dir,source_stem,source_ext]=fileparts(fullfile(INPUT_DIR,source_file));
        EEG=pop_loadset('filename',[source_stem source_ext],'filepath',source_dir);
        assert(EEG.trials==1 && EEG.nbchan==NCHAN && EEG.srate==FS,'Invalid EEG dimensions or sampling rate.');
        assert(isnumeric(EEG.data) && isreal(EEG.data) && ...
            isequal(size(EEG.data),[NCHAN EEG.pnts]) && all(isfinite(EEG.data(:))),'Invalid EEG matrix.');
        assert(EEG.pnts==Q.EpochPoints && EEG.pnts==Q.SourceEndSample-Q.SourceStartSample+1 && ...
            EEG.pnts==Q.CombinedEndSample-Q.CombinedStartSample+1,'Epoch length mismatch.');
        assert(string(EEG.subject)==Q.OutputSubject && string(EEG.condition)==Q.Task,'Subject/task mismatch.');
        X = EEG.etc.epoch_restore;
        assert(EEG.etc.epoch_extraction.baseline_corrected && EEG.etc.epoch_extraction.ica_applied, ...
            'Required preprocessing missing.');
        assert(string(X.original_recording_id)==Q.Subject && string(X.output_subject)==Q.OutputSubject && ...
            string(X.experiment_scene)==Q.ExperimentScene && X.global_epoch_index==Q.GlobalEpochIndex && ...
            X.original_epoch_index==Q.EpochIndex && X.trial_row==Q.TrialRow,'Epoch identity mismatch.');
        assert(X.source_start_sample==Q.SourceStartSample && X.source_end_sample==Q.SourceEndSample && ...
            X.combined_start_sample==Q.CombinedStartSample && X.combined_end_sample==Q.CombinedEndSample, ...
            'Epoch sample mapping mismatch.');
        timeMs = double(X.stimulus_relative_times_ms(:)');
        assert(numel(timeMs)==EEG.pnts && all(abs(timeMs-(-200+(0:EEG.pnts-1)*DT))<1e-6), ...
            'Unexpected stimulus-relative time axis.');
        zeroIdx = find(abs(timeMs)<1e-6);
        assert(isscalar(zeroIdx),'Missing unique zero-time sample.');
        labels = string({EEG.chanlocs.labels})';
        assert(numel(labels)==NCHAN && numel(unique(lower(labels)))==NCHAN && all(strlength(labels)>0), ...
            'Invalid channel labels.');
        if isempty(labels_ref), labels_ref=labels; end
        [found,order] = ismember(lower(labels_ref),lower(labels));
        assert(all(found),'Channel mismatch.');
        data = single(EEG.data(order,:));
        assert(max(abs(data(:)))<=100,'Retained epoch exceeds Step 8 amplitude threshold.');
        eventFile = "";
        routeOnset = NaN;
        if Q.Task=="task1"
            key = char(Q.Subject+"|"+lower(Q.ExperimentScene));
            assert(isKey(eventMap,key),'Missing Task 1 event file: %s',key);
            paths = eventMap(key);
            assert(numel(paths)==1,'Ambiguous Task 1 event files: %s',key);
            [~,eventStem,eventExt]=fileparts(paths{1});
            eventFile="data/eeg_validation/eegnet/step0_timestamp_assign/task1/"+string([eventStem eventExt]);
            [imagePath,onsetMs,endMs,imageNumber] = read_task1_events(paths{1},Q.ExperimentScene);
            % Match the route start against original continuous EEG coordinates.
            % Source sample indices are MATLAB one-based; first EEG sample is t=0.
            sourceZeroMs = (Q.SourceStartSample+zeroIdx-2)*DT;
            routeCandidates = find(imageNumber==1 & abs(onsetMs-sourceZeroMs)<=ONSET_TOL_MS);
            assert(isscalar(routeCandidates),'No unique route onset near source sample time %.3f ms.',sourceZeroMs);
            a=routeCandidates; b=find(imageNumber(a+1:end)==1,1,'first');
            if isempty(b), b=numel(imageNumber); else, b=a+b-1; end
            imagePath=imagePath(a:b); onsetMs=onsetMs(a:b); endMs=endMs(a:b); imageNumber=imageNumber(a:b);
            assert(isequal(imageNumber(:),(1:numel(imageNumber))'),'Non-consecutive Task 1 image sequence.');
            routeOnset=onsetMs(1);
            relativeMs=onsetMs-routeOnset;
            % The original route zero sample is the anchor. No cumulative rounding.
            firstIdx=zeroIdx+round(relativeMs/DT);
            assert(all(diff(firstIdx)>=N),'Task 1 stimulus segments would overlap.');
        else
            imagePath=string(token{3}); % Preserve original non-Task-1 StimulusID semantics.
            imageNumber=1;
            onsetMs=NaN; endMs=NaN; relativeMs=0;
            firstIdx=zeroIdx;
        end
        nStim=numel(firstIdx);
        A.ExpectedStimuli(k)=nStim;
        lastIdx=firstIdx+N-1;
        status=repmat("Extracted",nStim,1);
        reason=strings(nStim,1);
        for i=1:nStim
            if firstIdx(i)<zeroIdx || lastIdx(i)>EEG.pnts
                status(i)="Skipped"; reason(i)="Outside retained epoch boundaries";
            elseif Q.Task=="task1" && timeMs(lastIdx(i))>=endMs(i)-routeOnset
                status(i)="Skipped"; reason(i)="Segment reaches or exceeds logged stimulus end";
            end
        end
        keep=find(status=="Extracted");
        X_segments=zeros(NCHAN,N,numel(keep),'single');
        for j=1:numel(keep)
            i=keep(j); X_segments(:,:,j)=data(:,firstIdx(i):lastIdx(i));
        end
        % Segment IDs are unique within each participant, without renumbering Step 8 epochs.
        segmentID=Q.OutputSubject+"_"+string(Q.GlobalEpochIndex)+"_"+string(imageNumber(:));
        matRow=nan(nStim,1); matRow(keep)=(1:numel(keep))';
        matRel="";
        if ~isempty(keep)
            stem=strjoin(token(2:5),'_');
            matRel=Q.Task+"/"+string(stem)+".mat";
        end
        actualStartMs=nan(nStim,1);
        validStart=firstIdx>=1 & firstIdx<=EEG.pnts;
        actualStartMs(validStart)=reshape(timeMs(firstIdx(validStart)),[],1);
        meta=table(segmentID,repmat(Q.OutputSubject,nStim,1),repmat(Q.Subject,nStim,1), ...
            repmat(Q.Task,nStim,1),repmat(Q.ExperimentScene,nStim,1), ...
            repmat(Q.GlobalEpochIndex,nStim,1),repmat(Q.EpochIndex,nStim,1), ...
            repmat(Q.TrialRow,nStim,1),imageNumber(:),imagePath(:),onsetMs(:),endMs(:), ...
            relativeMs(:),actualStartMs,actualStartMs-relativeMs(:),firstIdx(:),lastIdx(:), ...
            Q.SourceStartSample+firstIdx(:)-1,Q.SourceStartSample+lastIdx(:)-1, ...
            repmat(string(source_file),nStim,1),repmat(eventFile,nStim,1), ...
            repmat(matRel,nStim,1),matRow,status,reason, ...
            'VariableNames',{'SegmentID','Subject','OriginalRecordingID','Task','ExperimentScene', ...
            'GlobalEpochIndex','OriginalEpochIndex','TrialRow','StimulusIndex','StimulusID', ...
            'EventOnsetMs','EventEndMs','RelativeOnsetMs','ActualStartMs','AlignmentErrorMs', ...
            'EpochStartSample','EpochEndSample','SourceStartSample','SourceEndSample', ...
            'SourceSET','EventFile','MATFile','MATRow','Status','Reason'});
        if ~isempty(keep)
            segment_meta=meta(keep,:);
            segment_times_ms=(0:N-1)*DT;
            dest=fullfile(OUTPUT_DIR,char(matRel));
            tmp=[dest '.tmp.mat'];
            save(tmp,'X_segments','segment_meta','labels_ref','segment_times_ms','params','-v7.3');
            [ok,msg]=movefile(tmp,dest); assert(ok,'Cannot move MAT file: %s',msg);
            tmp='';
        end
        manifestParts{k}=meta;
        A.MATFile(k)=matRel;
        A.ExtractedStimuli(k)=numel(keep);
        A.SkippedStimuli(k)=nStim-numel(keep);
        A.ExtractionStatus(k)="Extracted";
        if isempty(keep), A.ExtractionStatus(k)="NoValidStimuli";
        elseif numel(keep)<nStim, A.ExtractionStatus(k)="Partial"; end
        fprintf('[%d/%d] %s | %s | %d/%d stimuli\n',k,height(M),task,source_file,numel(keep),nStim);
    catch ME
        if ~isempty(tmp) && isfile(tmp), delete(tmp); end
        A.ErrorMessage(k)=string(ME.message);
        fprintf(2,'[ERROR] %s | %s: %s\n',char(Q.Task),char(Q.OutputFile),ME.message);
    end
end

%% 5. Export extraction audit, segment manifest and coverage summaries
writetable(A,fullfile(OUTPUT_DIR,'step1_epoch_audit.csv'));
valid=~cellfun(@isempty,manifestParts);
assert(any(valid),'No stimulus metadata generated. Check step1_epoch_audit.csv.');
S=vertcat(manifestParts{valid});
assert(numel(unique(S.SegmentID))==height(S),'Duplicate stimulus segment IDs.');
assert(sum(A.ExtractedStimuli)==nnz(S.Status=="Extracted"),'Segment accounting mismatch.');
writetable(S,fullfile(OUTPUT_DIR,'step1_stimulus_manifest.csv'));
[g,subject,task,scene]=findgroups(S.Subject,S.Task,S.ExperimentScene);
counts=splitapply(@(x)sum(x=="Extracted"),S.Status,g);
expected=splitapply(@numel,S.Status,g);
C=table(subject,task,scene,expected,counts,expected-counts, ...
    'VariableNames',{'Subject','Task','ExperimentScene','ExpectedStimuli','ValidStimuli','SkippedStimuli'});
writetable(C,fullfile(OUTPUT_DIR,'step1_subject_task_scene_summary.csv'));
T=table(TASKS(:),zeros(6,1),zeros(6,1),zeros(6,1),zeros(6,1),zeros(6,1), ...
    'VariableNames',{'Task','RetainedEpochs','ExpectedStimuli','ValidStimuli','SkippedStimuli','FailedEpochs'});
for i=1:height(T)
    m=A.Task==T.Task(i); s=S.Task==T.Task(i);
    T.RetainedEpochs(i)=nnz(m); T.ExpectedStimuli(i)=nnz(s);
    T.ValidStimuli(i)=nnz(s & S.Status=="Extracted");
    T.SkippedStimuli(i)=nnz(s & S.Status=="Skipped");
    T.FailedEpochs(i)=nnz(m & A.ExtractionStatus=="Failed");
end
writetable(T,fullfile(OUTPUT_DIR,'step1_task_summary.csv'));
save(fullfile(OUTPUT_DIR,'step1_parameters.mat'),'params','labels_ref');
disp(T);
assert(~any(A.ExtractionStatus=="Failed"),'Extraction incomplete. Review step1_epoch_audit.csv before Step 2.');
fprintf('STEP 1 COMPLETED. No averaging or normalisation performed.\n');

%% Local function: read paired Task 1 stimulus events
function [paths,onsets,ends,numbers]=read_task1_events(file,scene)
    fid=fopen(file,'rt'); assert(fid>=0,'Cannot open event file: %s',file);
    closer=onCleanup(@()fclose(fid)); 
    C=textscan(fid,'%s%s%f','Delimiter','\t','Whitespace','','ReturnOnError',false);
    kind=string(C{1}); path=string(C{2}); t=C{3};
    assert(~isempty(t) && numel(kind)==numel(t) && numel(path)==numel(t) && all(isfinite(t)), ...
        'Invalid event table: %s',file);
    assert(all(diff(t)>=0),'Non-monotonic event timestamps: %s',file);
    assert(mod(numel(t),2)==0,'Unpaired stimulus events: %s',file);
    a=(1:2:numel(t))'; b=a+1;
    assert(all(kind(a)=="Stimuli" & kind(b)=="Stimuli END" & path(a)==path(b)), ...
        'Stimulus onset/end pairing mismatch: %s',file);
    paths=path(a); onsets=t(a); ends=t(b);
    assert(all(ends>onsets) && all(onsets(2:end)>=ends(1:end-1)), ...
        'Invalid or overlapping stimulus intervals: %s',file);
    numbers=zeros(numel(a),1);
    for i=1:numel(a)
        p=replace(paths(i),"\","/");
        tok=regexp(char(p),'^(scene-\d{4})/CAM_FRONT/(\d+)\.jpg$','tokens','once');
        assert(~isempty(tok) && strcmpi(tok{1},char(scene)),'Unexpected stimulus path: %s',char(p));
        numbers(i)=str2double(tok{2});
    end
end
