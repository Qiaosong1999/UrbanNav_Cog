% ============================================================
% STEP 2: Fixed-count EEG segment averaging for classification
% Default: evaluate candidate group sizes without loading EEG arrays.
% Optional: construct non-overlapping fixed-count averaged samples.
% Grouping: participant, task, experiment scene, original recording.
% No z-scoring, resampling, additional baseline correction or padding.
% ============================================================
clear; clc;

%% 1. Project-relative paths and settings
SCRIPT_DIR = fileparts(mfilename('fullpath'));
PROJECT_ROOT = fileparts(fileparts(fileparts(SCRIPT_DIR)));
BASE_DIR = fullfile(PROJECT_ROOT,'data','eeg_validation','eegnet');
USE_TEST_INPUT = false;
BUILD_SAMPLES = true; % Build samples using the selected FIXED_N.
CANDIDATE_N = [1 2 3 4 5 10];
FIXED_N = 5;
TASKS = "task" + string(1:6);
NCHAN = 32; NSAMP = 500; FS = 500;
INPUT_DIR = fullfile(BASE_DIR,'step1_stimulus_extract');
OUTPUT_ROOT = fullfile(BASE_DIR,'step2_fixed_epoch_average');
if USE_TEST_INPUT
    INPUT_DIR = [INPUT_DIR '_test'];
    OUTPUT_ROOT = [OUTPUT_ROOT '_test'];
end
assert(isfolder(INPUT_DIR),'Step 1 directory not found: %s',INPUT_DIR);
assert(all(isfinite(CANDIDATE_N) & CANDIDATE_N>=1 & CANDIDATE_N==fix(CANDIDATE_N)), ...
    'Candidate sizes must be positive integers.');
assert(isscalar(FIXED_N) && isfinite(FIXED_N) && FIXED_N>=1 && FIXED_N==fix(FIXED_N), ...
    'FIXED_N must be a positive integer.');
CANDIDATE_N = unique([CANDIDATE_N(:); FIXED_N]);
if ~isfolder(OUTPUT_ROOT), mkdir(OUTPUT_ROOT); end

%% 2. Read the exact Step 1 manifest and validate the inventory
manifestPath = fullfile(INPUT_DIR,'step1_stimulus_manifest.csv');
summaryPath = fullfile(INPUT_DIR,'step1_task_summary.csv');
assert(isfile(manifestPath) && isfile(summaryPath),'Missing Step 1 reports.');
opts = detectImportOptions(manifestPath);
textFields = {'SegmentID','Subject','OriginalRecordingID','Task','ExperimentScene', ...
    'StimulusID','MATFile','Status','SourceSET'};
numFields = {'GlobalEpochIndex','StimulusIndex','MATRow','SourceStartSample','SourceEndSample'};
assert(all(ismember([textFields,numFields],opts.VariableNames)),'Missing manifest fields.');
opts = setvartype(opts,textFields,'string');
opts = setvartype(opts,numFields,'double');
M = readtable(manifestPath,opts);
assert(all(ismember(M.Status,["Extracted","Skipped"])),'Unexpected extraction status.');
assert(numel(unique(M.SegmentID))==height(M),'Duplicate SegmentID.');
S = M(M.Status=="Extracted",:);
assert(~isempty(S),'No extracted stimuli.');
for f = {'SegmentID','Subject','OriginalRecordingID','Task','ExperimentScene','MATFile'}
    v = S.(f{1}); assert(~any(ismissing(v) | strlength(v)==0),'Missing %s.',f{1});
end
assert(all(ismember(S.Task,TASKS)),'Unexpected task.');
assert(~any(S.Subject=="P77_2"),'P77_2 must be consolidated into P77.');
for f = numFields
    v=S.(f{1}); assert(all(isfinite(v) & v>=1 & v==fix(v)),'Invalid %s.',f{1});
end
assert(all(S.SourceEndSample-S.SourceStartSample+1==NSAMP),'Invalid source segment length.');
assert(numel(unique(S.MATFile+"|"+string(S.MATRow)))==height(S),'Duplicate MAT row reference.');
T = readtable(summaryPath,'TextType','string');
assert(~any(T.FailedEpochs>0),'Step 1 contains failed epochs.');
for task=TASKS
    q=T(T.Task==task,:);
    assert(height(q)==1 && q.ValidStimuli==nnz(S.Task==task),'Step 1 count mismatch: %s',char(task));
end
% Verify that every referenced MAT file exists, including in statistics mode.
files=unique(S.MATFile);
for k=1:numel(files)
    assert(isfile(fullfile(INPUT_DIR,char(files(k)))),'Missing MAT file: %s',char(files(k)));
end
% Global epoch indices preserve source order; stimulus indices order Task 1 images.
% Separate original recordings to avoid averaging across recording sessions.
S = sortrows(S,{'Subject','Task','ExperimentScene','OriginalRecordingID', ...
    'GlobalEpochIndex','StimulusIndex'});
[G,sub,task,scene,rec] = findgroups(S.Subject,S.Task,S.ExperimentScene,S.OriginalRecordingID);
assert(all(isfinite(G)),'Missing grouping key.');
rowsByGroup = accumarray(G,(1:height(S))',[],@(x){sort(x)});
counts = cellfun(@numel,rowsByGroup);
B = table(sub,task,scene,rec,counts,'VariableNames', ...
    {'Subject','Task','ExperimentScene','OriginalRecordingID','ValidStimuli'});

%% 3. Evaluate candidate fixed averaging counts
% Each group contributes floor(number of valid stimuli / N) samples.
% Leftover stimuli are discarded; no stimulus is reused within a candidate.
groupParts=cell(numel(CANDIDATE_N),1);
taskParts=cell(numel(CANDIDATE_N),1);
overallParts=cell(numel(CANDIDATE_N),1);
for k=1:numel(CANDIDATE_N)
    n=CANDIDATE_N(k);
    D=B;
    D.FixedN=repmat(n,height(D),1);
    D.AveragedSamples=floor(D.ValidStimuli/n);
    D.UsedStimuli=n*D.AveragedSamples;
    D.UnusedStimuli=D.ValidStimuli-D.UsedStimuli;
    D.UtilisationPct=100*D.UsedStimuli./D.ValidStimuli;
    groupParts{k}=D;
    R=table;
    totalSamples=sum(D.AveragedSamples);
    for t=TASKS
        d=D(D.Task==t,:); kept=d(d.AveragedSamples>0,:);
        total=sum(d.ValidStimuli); used=sum(d.UsedStimuli); samples=sum(d.AveragedSamples);
        % A scene occurrence is a participant-scene pair (not a unique scene name).
        availableScenes=numel(unique(d.Subject+"|"+d.ExperimentScene));
        retainedScenes=numel(unique(kept.Subject+"|"+kept.ExperimentScene));
        r=table(n,t,total,samples,used,total-used,pct(used,total), ...
            numel(unique(d.Subject)),numel(unique(kept.Subject)), ...
            availableScenes,retainedScenes,height(d),height(kept),pct(samples,totalSamples), ...
            'VariableNames',{'FixedN','Task','ValidStimuli','AveragedSamples','UsedStimuli', ...
            'UnusedStimuli','UtilisationPct','AvailableSubjects','RetainedSubjects', ...
            'AvailableSubjectScenes','RetainedSubjectScenes','AvailableGroups','RetainedGroups','ClassSharePct'});
        R=[R;r]; %#ok<AGROW>
    end
    taskParts{k}=R;
    kept=D(D.AveragedSamples>0,:);
    classCounts=R.AveragedSamples;
    maj=""; ratio=NaN;
    if totalSamples>0
        maj=strjoin(R.Task(classCounts==max(classCounts)),"|");
        if min(classCounts)>0, ratio=max(classCounts)/min(classCounts); else, ratio=Inf; end
    end
    % Subjects with at least one averaged sample in each of the six tasks.
    allSubjects=unique(kept.Subject); complete=0;
    for j=1:numel(allSubjects)
        complete=complete+double(numel(unique(kept.Task(kept.Subject==allSubjects(j))))==numel(TASKS));
    end
    overallParts{k}=table(n,sum(D.ValidStimuli),totalSamples,sum(D.UsedStimuli), ...
        sum(D.UnusedStimuli),pct(sum(D.UsedStimuli),sum(D.ValidStimuli)), ...
        numel(unique(B.Subject)),numel(allSubjects),complete,nnz(classCounts),maj, ...
        pct(max(classCounts),totalSamples),100/numel(TASKS),ratio, ...
        'VariableNames',{'FixedN','ValidStimuli','AveragedSamples','UsedStimuli','UnusedStimuli', ...
        'UtilisationPct','AvailableSubjects','RetainedSubjects','SubjectsWithAllSixTasks', ...
        'ClassesPresent','MajorityTask','MajorityClassPct','UniformSixClassChancePct','MaxMinClassRatio'});
end
GROUP_SUMMARY=vertcat(groupParts{:}); TASK_SUMMARY=vertcat(taskParts{:});
OVERALL_SUMMARY=vertcat(overallParts{:});
writetable(GROUP_SUMMARY,fullfile(OUTPUT_ROOT,'step2_group_summary.csv'));
writetable(TASK_SUMMARY,fullfile(OUTPUT_ROOT,'step2_task_summary.csv'));
writetable(OVERALL_SUMMARY,fullfile(OUTPUT_ROOT,'step2_overall_summary.csv'));
W=unstack(TASK_SUMMARY(:,{'FixedN','Task','AveragedSamples'}),'AveragedSamples','Task');
writetable(W,fullfile(OUTPUT_ROOT,'step2_candidate_comparison.csv'));
fprintf('\nCandidate sample counts:\n'); disp(W);
fprintf('\nOverall coverage and class imbalance:\n'); disp(OVERALL_SUMMARY);
fprintf('Reports saved to: %s\n',OUTPUT_ROOT);
if ~BUILD_SAMPLES
    fprintf('Statistics-only mode. No EEG arrays averaged.\n');
    return;
end

%% 4. Optional fixed-count sample construction
n=FIXED_N;
assert(all(TASK_SUMMARY.AveragedSamples(TASK_SUMMARY.FixedN==n)>0), ...
    'Selected N leaves at least one task without samples.');
BUILD_DIR=fullfile(OUTPUT_ROOT,sprintf('N_%d',n));
assert(~isfolder(BUILD_DIR),'Build directory already exists: %s',BUILD_DIR);
mkdir(BUILD_DIR);
P=load(fullfile(INPUT_DIR,'step1_parameters.mat'),'labels_ref');
labels_ref=P.labels_ref;
assert(numel(labels_ref)==NCHAN,'Unexpected channel count.');
segment_times_ms=(0:NSAMP-1)*1000/FS;
params=struct('fixed_n',n,'fs',FS,'n_channels',NCHAN,'n_samples',NSAMP, ...
    'grouping','Subject/Task/ExperimentScene/OriginalRecordingID', ...
    'ordering','GlobalEpochIndex/StimulusIndex','overlap',false,'zscore',false);
for t=TASKS, mkdir(fullfile(BUILD_DIR,char(t))); end
sampleParts=cell(height(B),1); memberParts=cell(height(B),1); leftoverParts=cell(height(B),1);
for g=1:height(B)
    idx=rowsByGroup{g}; Q=S(idx,:); ns=floor(height(Q)/n); nu=ns*n;
    U=Q(nu+1:end,:); U.DiscardReason=repmat("Incomplete fixed-count group",height(U),1);
    leftoverParts{g}=U;
    if ns==0, continue; end
    Q=Q(1:nu,:);
    % Load each source file once per grouping unit and validate its metadata.
    raw=zeros(NCHAN,NSAMP,nu,'single');
    paths=unique(Q.MATFile,'stable');
    for k=1:numel(paths)
        loc=find(Q.MATFile==paths(k));
        F=load(fullfile(INPUT_DIR,char(paths(k))),'X_segments','segment_meta','labels_ref','segment_times_ms');
        assert(size(F.X_segments,1)==NCHAN && size(F.X_segments,2)==NSAMP,'Invalid source EEG shape.');
        assert(size(F.X_segments,3)==height(F.segment_meta),'Source data/metadata mismatch.');
        assert(isequal(string(F.labels_ref(:)),string(labels_ref(:))),'Channel order mismatch.');
        assert(isequal(double(F.segment_times_ms(:)),segment_times_ms(:)),'Time axis mismatch.');
        rr=Q.MATRow(loc);
        assert(all(rr<=size(F.X_segments,3)),'MAT row out of bounds.');
        assert(isequal(string(F.segment_meta.SegmentID(rr)),Q.SegmentID(loc)),'Segment ID mismatch.');
        x=F.X_segments(:,:,rr); assert(all(isfinite(x(:))),'Nonfinite EEG data.');
        raw(:,:,loc)=single(x);
    end
    X_samples=zeros(NCHAN,NSAMP,ns,'single');
    for j=1:ns
        X_samples(:,:,j)=single(mean(double(raw(:,:,(j-1)*n+1:j*n)),3));
    end
    sampleID=B.Subject(g)+"_"+B.Task(g)+"_"+B.ExperimentScene(g)+"_"+ ...
        B.OriginalRecordingID(g)+"_N"+string(n)+"_"+string((1:ns)');
    rel=B.Task(g)+"/"+B.Subject(g)+"_"+B.ExperimentScene(g)+"_"+ ...
        B.OriginalRecordingID(g)+".mat";
    first=(0:ns-1)'*n+1; last=first+n-1;
    sample_meta=table(sampleID,repmat(B.Subject(g),ns,1),repmat(B.Task(g),ns,1), ...
        repmat(B.ExperimentScene(g),ns,1),repmat(B.OriginalRecordingID(g),ns,1), ...
        repmat(n,ns,1),Q.GlobalEpochIndex(first),Q.GlobalEpochIndex(last), ...
        repmat(rel,ns,1),(1:ns)', ...
        'VariableNames',{'SampleID','Subject','Task','ExperimentScene','OriginalRecordingID', ...
        'FixedN','FirstGlobalEpochIndex','LastGlobalEpochIndex','MATFile','MATRow'});
    members=Q;
    % Explicit column orientation also handles a single averaged sample.
    repeatedIDs = repelem(sampleID(:), n);
    members.SampleID = repeatedIDs(:);
    members.MemberIndex = repmat((1:n)', ns, 1);
    assert(height(members) == ns*n, 'Sample membership count mismatch.');
    assert(isequal(members.SampleID, sampleID(ceil((1:nu)'/n))), ...
        'Sample membership order mismatch.');
    member_meta=members;
    dest=fullfile(BUILD_DIR,char(rel)); tmp=[dest '.tmp.mat'];
    save(tmp,'X_samples','sample_meta','member_meta','labels_ref','segment_times_ms','params','-v7.3');
    [ok,msg]=movefile(tmp,dest); assert(ok,'Cannot move output: %s',msg);
    sampleParts{g}=sample_meta; memberParts{g}=members;
    fprintf('[%d/%d] %s | %s | %d averaged samples\n',g,height(B),char(B.Subject(g)),char(B.Task(g)),ns);
end
A=vertcat(sampleParts{~cellfun(@isempty,sampleParts)});
J=vertcat(memberParts{~cellfun(@isempty,memberParts)});
U=vertcat(leftoverParts{:});
assert(height(J)==n*height(A),'Fixed-count membership mismatch.');
assert(numel(unique(J.SegmentID))==height(J),'Stimulus reuse detected.');
assert(numel(unique(A.SampleID))==height(A),'Duplicate sample ID.');
assert(height(J)+height(U)==height(S),'Stimulus accounting mismatch.');
assert(isempty(intersect(J.SegmentID,U.SegmentID)),'Used/unused overlap.');
for t=TASKS
    expected=TASK_SUMMARY.AveragedSamples(TASK_SUMMARY.FixedN==n & TASK_SUMMARY.Task==t);
    assert(nnz(A.Task==t)==expected,'Built sample count mismatch.');
end
writetable(A,fullfile(BUILD_DIR,'step2_sample_manifest.csv'));
writetable(J,fullfile(BUILD_DIR,'step2_sample_members.csv'));
writetable(U,fullfile(BUILD_DIR,'step2_unused_stimuli.csv'));
save(fullfile(BUILD_DIR,'step2_parameters.mat'),'params','labels_ref','segment_times_ms');
fprintf('Build complete: %d samples, %d used stimuli, %d unused stimuli.\n',height(A),height(J),height(U));

function p=pct(a,b)
    if b==0, p=NaN; else, p=100*a/b; end
end
