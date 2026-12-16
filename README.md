# UrbanNav-Cog: A Multimodal Dataset for Human Spatial Navigation
## 1. Purpose and Scope
The **UrbanNav-Cog dataset** is a multimodal dataset designed to investigate the cognitive and neural processes underlying human spatial navigation, addressing the scarcity of publicly available synchronized eye-tracking, electroencephalography (EEG), and behavioral recordings during controlled navigation tasks.
The dataset comprises six navigation task categories: **route perception, scene recognition, distance estimation, direction estimation, landmark identification, and spatial decision-making**. These tasks capture key cognitive stages of spatial navigation through complementary measurements of visual attention, neural activity, and behavioral responses.
The dataset is intended to facilitate research on:
- **Visual perception and attention during navigation:** examining visual attention allocation and gaze behavior in urban environments.
- **Neural correlates of spatial cognition:** investigating EEG activity associated with navigation-related cognitive processes.
- **Spatial representation and decision-making:** examining how distance estimation, direction estimation, and landmark identification contribute to spatial awareness and navigation decisions.
- **Human cognition-informed navigation models:** providing behavioral and neural references for studying the correspondence between human spatial cognition and AI model representations, supporting more interpretable and human-centered navigation systems.
This README describes the repository structure, data modalities, file formats, preprocessing, temporal synchronization, and technical validation, providing guidance on data access, interpretation, and analysis reproducibility.
All paths are relative to the project root, `urbannavcog_dataset/`, unless otherwise specified.


## 2. Project Structure
The repository is organized as follows:
```text
urbannavcog_dataset/
├── README.md
├── code/
│   ├── behavior_validation/
│   │   ├── navigation_performance/
│   │   │   ├── task2.py
│   │   │   ├── task3.py
│   │   │   ├── task4.py
│   │   │   ├── task5.py
│   │   │   ├── task6.py
│   │   │   ├── behaviour_performance.py
│   │   │   ├── decision_point.csv
│   │   │   ├── nuscenes_ego_pose.csv
│   │   │   └── scene_landmark_dict_order.csv
│   │   ├── data_quality/
│   │   │   └── data_quality.py
│   │   └── questionnaire_scoring/
│   │       ├── step1_questionnaire_stat.py
│   │       └── step2_questionnaire_viz.py
│   ├── et_validation/
│   │   ├── metrics_extraction/
│   │   │   ├── fixation_metrics.py
│   │   │   ├── saccade_metrics.py
│   │   │   ├── saccade_directions.py
│   │   │   └── saccade_heatmaps.py
│   │   ├── cognitive_indicator/
│   │   │   ├── fixation_overall_comparison.py
│   │   │   ├── fixation_pairwise_comparison.py
│   │   │   ├── saccade_overall_comparison.py
│   │   │   ├── saccade_pairwise_comparison.py
│   │   │   └── saccade_direction.py
│   │   ├── spatiotemporal_distribution/
│   │   │   ├── environment_semantic.py
│   │   │   ├── fixation_saccade_spatial_distribution.py
│   │   │   ├── fixation_semantic_temporal_interaction.py
│   │   │   ├── environment_semantic/
│   │   │   │   ├── semantic/
│   │   │   │   └── semantic_id/
│   │   │   │       ├── id_to_name.json
│   │   │   │       ├── color_to_id.json
│   │   │   │       └── category.json
│   │   │   └── map/
│   │   │       ├── nuscenes_frame_metadata.csv
│   │   │       └── boston-seaport.png
│   │   └── ml_classification/
│   │       ├── step1_features_extraction.py
│   │       ├── step2_common_samples.py
│   │       ├── step3_subject_grouped_cv.py
│   │       ├── step4_DNN.py
│   │       ├── step4_XGBoost.py
│   │       └── step5_result_summary.py
│   └── eeg_validation/
│       ├── time_synchronization/
│       │   ├── step1_blink_detect.m
│       │   ├── step2_et_blink_detection_aligned.py
│       │   ├── step3_blink_onset_distribution_plot.py
│       │   ├── step4_blink_drift_plot.py
│       │   └── interp_summary.csv
│       ├── erp/
│       │   ├── step1_erp.m
│       │   ├── step2_erp_curve.py
│       │   ├── step3_erp_peak.py
│       │   └── epoch_rejection_log.csv
│       ├── psd/
│       │   ├── step1_psd.m
│       │   ├── step2_psd_delta.m
│       │   ├── step2_psd_theta.m
│       │   ├── step2_psd_alpha.m
│       │   ├── step2_psd_beta.m
│       │   ├── step3_psd_delta.py
│       │   ├── step3_psd_theta.py
│       │   ├── step3_psd_alpha.py
│       │   └── step3_psd_beta.py
│       └── eegnet/
│           ├── step0_timestamp_assign.py
│           ├── step1_stimulus_extract.m
│           ├── step2_fixed_epoch_average.m
│           ├── step3_data_org.py
│           ├── step4_check.py
│           ├── step5_train_eegnet.py
│           └── step6_summary.py
└── UrbanNav_Cog/
    ├── stimuli/
    │   ├── landmark/
    │   └── stimuli/
    ├── timestamp/
    │   ├── log/
    │   ├── et/
    │   └── eeg/
    ├── questionnaire/
    │   ├── participant_detail.csv
    │   └── questionnaire_result.csv
    ├── et/
    ├── preprocessed_et/
    ├── eeg/
    └── preprocessed_eeg/
```

## 3. Environment Setup
### 3.1. Software and Versions
The data processing and validation scripts were developed and executed using the following software versions:

| Software | Version |
| --- | --- |
| Python | 3.10.0 |
| MATLAB | R2025a |
| EEGLAB | 2025.1.0 |
| BeGaze | 2.0 |
| PsychoPy | 2024.2.4 |

The BLINKER plugin is required for EEG-based blink detection. In EEGLAB, navigate to **File → Manage EEGLAB extensions**, search for **BLINKER**, click **Install/Update**, and restart EEGLAB. See the [BLINKER GitHub repository](https://github.com/VisLab/EEG-Blinks) for further documentation.

### 3.2. Dependencies
The required Python packages are grouped by validation module.

#### 3.2.1. Behavioural Validation
- NumPy
- pandas
- Matplotlib
- Pingouin

#### 3.2.2. Eye-tracking Validation
- NumPy
- pandas
- Matplotlib
- SciPy
- Statsmodels
- OpenCV (opencv-python)
- Pillow
- scikit-learn
- PyTorch
- XGBoost

#### 3.2.3. EEG Validation
- NumPy
- pandas
- Matplotlib
- SciPy
- h5py
- Statsmodels
- MNE
- scikit-learn
- PyTorch

## 4. Data Loading and Temporal Synchronization
### 4.1. Loading EEG Data
EEG data are provided in EEGLAB `.set` format and can be loaded using EEGLAB (MATLAB) or MNE (Python).
**MATLAB (EEGLAB):**
```matlab
eeglab;
EEG = pop_loadset('filename', 'P01.set', ...
                  'filepath', 'UrbanNav_Cog/eeg/');
```
**Python (MNE):**
```python
import mne
raw = mne.io.read_raw_eeglab(
    'UrbanNav_Cog/eeg/P01.set', preload=True
)
```
The same loading methods can be used for continuous `.set` files under `preprocessed_eeg/`. EEG amplitudes are expressed in µV in EEGLAB and V in MNE.

### 4.2. Temporal Synchronization
Multimodal data are aligned using a common UNIX time scale. The required timing information is provided in:
- `UrbanNav_Cog/timestamp/log/`: stimulus and behavioural timestamps.
- `UrbanNav_Cog/timestamp/et/`: eye-tracking protocol files.
- `UrbanNav_Cog/timestamp/eeg/`: EEG recording metadata (.info).
Using milliseconds as the common time unit, timestamps are calculated as follows:
**Behavioural data:**
```python
t_behavior = t_psychopy * 1000
```
**Eye-tracking data:**
```python
t_et = (t_device - t_reference) / 1000 + t_host + offset
```
Here, `t_device` is the device-recorded sample timestamp (µs), `t_reference` is the reference device timestamp (µs), `t_host` is the corresponding host UNIX timestamp (ms), and `offset` is the signed temporal correction (ms) estimated from the first spacebar press.
**EEG data:**
```python
t_eeg = firstEEGtimestamp + sample_index * 2
```
`firstEEGtimestamp` is extracted from the `.info` file and expressed in milliseconds. Sample indices start from zero, and the sampling interval is 2 ms (500 Hz).
All modalities can subsequently be aligned using their UNIX timestamps. Timestamp conversion should be performed independently for each recording session.

## 5. Execution Order and Expected Outputs
Run all commands from the repository root, `urbannavcog_dataset/`. Output directories are created automatically.

### 5.1. Behavioural Validation
#### 5.1.1. Navigation Performance
Run the following scripts to extract behavioural responses and calculate performance metrics for Tasks 2–6:
```bash
python code/behavior_validation/navigation_performance/task2.py
python code/behavior_validation/navigation_performance/task3.py
python code/behavior_validation/navigation_performance/task4.py
python code/behavior_validation/navigation_performance/task5.py
python code/behavior_validation/navigation_performance/task6.py
```
**Inputs:**
- `UrbanNav_Cog/timestamp/log/`: raw experimental logs.
- `UrbanNav_Cog/stimuli/`: experimental stimuli.
- `nuscenes_ego_pose.csv`: ego-position metadata (Task 4).
- `scene_landmark_dict_order.csv`: landmark presentation order (Task 5).
- `decision_point.csv`: ground-truth decisions (Task 6).
The three auxiliary CSV files are located in `code/behavior_validation/navigation_performance/`.
**Outputs:**
```text
data/behavior_validation/navigation_performance/
├── task2/
├── task3/
├── task4/
├── task5/
├── task6/
├── task2_summary.csv # Recognition accuracy and reaction time
├── task3_summary.csv # Absolute distance error and reaction time
├── task4_summary.csv # Absolute circular angular error and reaction time
├── task5_summary.csv # Landmark ratings and reaction time by scene and landmark
└── task6_summary.csv # Decision accuracy and reaction time
```
Next, generate raincloud plots of behavioural performance and reaction time:
```bash
python code/behavior_validation/navigation_performance/behaviour_performance.py
```
**Inputs:** behavioural summaries and trial-level records generated above.
**Outputs:**
```text
figure/behavior_validation/navigation_performance/
└── {task}_individual_behavior.png
```
Here, `{task}` denotes `task2`–`task6`. The default aggregation is `AGG_TYPE = "individual"`, with `"scene"` and `"subject_scene"` also supported. Task 5 ICC(2,1) and ICC(2,k) are calculated from scene-level landmark ratings, independently of the aggregation setting.

#### 5.1.2. Data Quality
Run the following script to assess and visualise eye-tracking and EEG data quality:
```bash
python code/behavior_validation/data_quality/data_quality.py
```
**Inputs:** `UrbanNav_Cog/questionnaire/participant_detail.csv`.
**Outputs:**
```text
figure/behavior_validation/data_quality/
├── et_tracking_ratio_distribution.png
├── et_validation_deviation_distribution.png
├── eeg_epoch_retention_distribution.png
└── eeg_ic_rejection_ratio_distribution.png
```
Descriptive statistics are printed to the console.

#### 5.1.3. Questionnaire Scoring
Calculate subscale and composite scores for the 22-item Wayfinding Questionnaire (WQ):
```bash
python code/behavior_validation/questionnaire_scoring/step1_questionnaire_stat.py
```
**Inputs:** `UrbanNav_Cog/questionnaire/questionnaire_result.csv`.
**Outputs:**
```text
data/behavior_validation/questionnaire_scoring/
└── wayfinding_questionnaire_scored.csv
```
The output contains total, mean and normalised subscale scores (NO, DE and SA). The composite score is the mean of the three normalised subscale scores, with SA reverse-normalised.
Next, generate raincloud plots of questionnaire scores:
```bash
python code/behavior_validation/questionnaire_scoring/step2_questionnaire_viz.py
```
**Inputs:** `data/behavior_validation/questionnaire_scoring/wayfinding_questionnaire_scored.csv`.
**Outputs:**
```text
figure/behavior_validation/questionnaire_scoring/
├── wq_NO.png        # Navigation and Orientation
├── wq_DE.png        # Distance Estimation
├── wq_SA.png        # Spatial Anxiety
└── wq_Composite.png # Composite score
```
Reference thresholds for NO, DE and SA are 32, 6 and 44, respectively. Descriptive statistics are printed to the console.

### 5.2. ET Validation
#### 5.2.1. Metrics Extraction
Run the following scripts to extract fixation and saccade metrics, calculate saccade direction distributions, and generate heatmaps:
```bash
python code/et_validation/metrics_extraction/fixation_metrics.py
python code/et_validation/metrics_extraction/saccade_metrics.py
python code/et_validation/metrics_extraction/saccade_directions.py
python code/et_validation/metrics_extraction/saccade_heatmaps.py
```
**Inputs:**
- `UrbanNav_Cog/preprocessed_et/`: preprocessed fixation and saccade data.
- `UrbanNav_Cog/stimuli/`: stimulus images for heatmap generation.
**Outputs:**
```text
data/et_validation/metrics_extraction/
├── fixation_metrics/
│   └── {task}/
│       ├── fixation_metrics_image_level.csv
│       ├── fixation_metrics_subject_image_level.csv
│       └── fixation_metrics_subject_task_level.csv
├── saccade_metrics/
│   └── {task}/
│       ├── saccade_metrics_image_level.csv
│       ├── saccade_metrics_subject_image_level.csv
│       └── saccade_metrics_subject_task_level.csv
└── saccade_directions/
    └── {task}/
        └── saccade_direction.csv
```
Here, `{task}` denotes `task1`–`task6`.
```text
figure/et_validation/metrics_extraction/
└── saccade_heatmaps/
    └── task1/
```
Fixation metrics include mean fixation duration (MFD), fixation spatial dispersion (FSD), and mean pupil size (MPS). Saccade metrics include mean saccade duration (MSD), mean saccade amplitude (MSA), and mean saccade speed (MSS).
Both sets of metrics are calculated at the image, subject-image, and subject-task levels. Saccade direction distributions are calculated at the image level using 24 angular bins of 15°.
Heatmaps are saved as JPG images for Task 1 by default. Additional tasks can be enabled through `TASK_LIST` in `saccade_heatmaps.py`.
The four scripts are independent and can be executed in any order.

#### 5.2.2. Cognitive Indicators
After completing Section 4.2.1, run the following scripts to compare eye-tracking metrics across tasks and visualise saccade direction distributions:
```bash
python code/et_validation/cognitive_indicator/fixation_overall_comparison.py
python code/et_validation/cognitive_indicator/fixation_pairwise_comparison.py
python code/et_validation/cognitive_indicator/saccade_overall_comparison.py
python code/et_validation/cognitive_indicator/saccade_pairwise_comparison.py
python code/et_validation/cognitive_indicator/saccade_direction.py
```
**Inputs:**
- `data/et_validation/metrics_extraction/fixation_metrics/{task}/fixation_metrics_subject_task_level.csv`
- `data/et_validation/metrics_extraction/saccade_metrics/{task}/saccade_metrics_subject_task_level.csv`
- `data/et_validation/metrics_extraction/saccade_directions/{task}/saccade_direction.csv`
**Outputs:**
```text
data/et_validation/cognitive_indicator/
├── fixation_indicator/
│   ├── overall/
│   │   └── {metric}_friedman_overall.txt
│   └── pairwise/
│       └── {metric}_pairwise_wilcoxon_holm.csv
└── saccade_indicator/
    ├── overall/
    │   └── {metric}_friedman_overall.txt
    └── pairwise/
        └── {metric}_pairwise_wilcoxon_holm.csv
```

```text
figure/et_validation/cognitive_indicator/
├── fixation_indicator/
│   └── {metric}_boxplot_subject_level.png
├── saccade_indicator/
│   └── {metric}_boxplot_subject_level.png
└── saccade_direction/
    └── task1/
```
Here, `{metric}` denotes `MFD_ms`, `FSD`, and `MPS` for fixation metrics, and `MSD_ms`, `MSA`, and `MSS` for saccade metrics.
Overall and pairwise differences are assessed using the Friedman test and Wilcoxon signed-rank tests with Holm correction, respectively, at a significance level of 0.05. Pairwise effect sizes are calculated as r = |z| / sqrt(n), where n is the number of non-zero paired differences and z is approximated without tie correction.
The Friedman test uses complete cases across all six tasks, pairwise tests use complete cases for each task pair, and boxplots display all available valid participant-level values.
Saccade direction polar plots are saved as JPG images for Task 1 by default. Additional tasks can be enabled through `TASK_LIST` in `saccade_direction.py`.
The five scripts can be executed independently after Section 4.2.1.

#### 5.2.3. Spatiotemporal Distribution
Run the following scripts to analyse the spatial distribution of eye-tracking metrics, environmental semantic proportions, and fixation-semantic temporal interactions:
```bash
python code/et_validation/spatiotemporal_distribution/environment_semantic.py
python code/et_validation/spatiotemporal_distribution/fixation_saccade_spatial_distribution.py
python code/et_validation/spatiotemporal_distribution/fixation_semantic_temporal_interaction.py
```
**Inputs:**
- `UrbanNav_Cog/preprocessed_et/task1/fixation/`: preprocessed fixation data.
- `data/et_validation/metrics_extraction/fixation_metrics/task1/fixation_metrics_image_level.csv`
- `data/et_validation/metrics_extraction/saccade_metrics/task1/saccade_metrics_image_level.csv`
- `code/et_validation/spatiotemporal_distribution/environment_semantic/semantic/`: semantic segmentation maps.
- `code/et_validation/spatiotemporal_distribution/environment_semantic/semantic_id/`: semantic class and colour mappings.
- `code/et_validation/spatiotemporal_distribution/map/`: nuScenes frame metadata and base maps.
**Outputs:**
```text
data/et_validation/spatiotemporal_distribution/
├── spatial_distribution/
│   └── task1/
│       ├── fixation_with_translation_latlon.csv
│       └── saccade_with_translation_latlon.csv
└── temporal_interaction/
    ├── environment_semantic/
    │   ├── semantic_5class_image_level.csv
    │   └── semantic_5class_scene_level.csv
    └── fixation_semantic/
        └── {scene}_gaze_semantic.csv
```

```text
figure/et_validation/spatiotemporal_distribution/
├── spatial_distribution/
│   └── task1/
│       └── boston-seaport_{metric}.png
└── temporal_interaction/
    ├── environment_semantic/
    │   └── {scene}_5class_bar.png
    └── fixation_semantic/
        └── {scene}_dominant_semantic.png
```
Here, `{scene}` denotes the scene identifier, and `{metric}` denotes `MFD_ms`, `FSD`, `MPS`, `MSD_ms`, `MSA`, or `MSS`.
Image-level eye-tracking metrics are matched to nuScenes spatial coordinates, smoothed using an 11-frame distance-weighted moving window, and normalised within each route. Spatial maps are generated for Task 1 in Boston Seaport by default.
Environmental semantic proportions are calculated at the image and scene levels across five categories: Dynamic, Built, Natural, Traffic, and Drivable.
Fixation-semantic interactions are analysed using 50-pixel-radius buffers around fixation positions on 1,600 × 900 semantic maps. The dominant semantic category at each frame is visualised along the route.
Precomputed semantic maps and category mappings are provided; no additional segmentation model is required.
The three scripts are independent. Spatial distribution analysis requires the image-level metrics from Section 4.2.1.

#### 5.2.4. Machine Learning Classification
Run the following scripts to extract features, construct common samples, generate cross-validation splits, train classifiers, and summarise performance:
```bash
python code/et_validation/ml_classification/step1_features_extraction.py
python code/et_validation/ml_classification/step2_common_samples.py
python code/et_validation/ml_classification/step3_subject_grouped_cv.py
python code/et_validation/ml_classification/step4_DNN.py
python code/et_validation/ml_classification/step4_XGBoost.py
python code/et_validation/ml_classification/step5_result_summary.py
```
**Inputs:**
- `UrbanNav_Cog/preprocessed_et/{task}/fixation/`: fixation and pupil data.
- `UrbanNav_Cog/preprocessed_et/{task}/saccade/`: saccade data.
**Outputs:**
```text
data/et_validation/ml_classification/
├── et_features/
│   └── et_features_subject_scene_all_tasks.csv
├── common_samples/
│   └── et_features_common_samples.csv
├── cv_splits/
│   ├── subject_fold_mapping.csv
│   └── sample_fold_mapping.csv
├── DNN/
│   ├── DNN_fold_metrics.csv
│   └── DNN_oof_predictions.csv
├── XGBoost/
│   ├── XGBoost_fold_metrics.csv
│   └── XGBoost_oof_predictions.csv
└── classification_results/
    ├── classification_summary.csv
    ├── classification_task_metrics.csv
    ├── classification_summary_with_baselines.csv
    └── classification_confusion_matrices.csv
```
Only key output files are listed.
```text
figure/et_validation/ml_classification/
└── confusion_matrices/
    ├── {model}_{feature_set}_counts.png
    ├── {model}_{feature_set}_counts.pdf
    ├── {model}_{feature_set}_normalised.png
    └── {model}_{feature_set}_normalised.pdf
```
Here, `{model}` denotes `DNN` or `XGBoost`, and `{feature_set}` denotes `fixation`, `saccade`, `pupil`, or `fusion`.
Features are extracted at the subject-scene-task level. Four feature configurations are evaluated independently:
- Fixation only (7 features).
- Saccade only (6 features).
- Pupil only (3 features).
- Fusion (16 features).
Only samples with complete and finite values across all 16 features are retained, ensuring identical samples across models and feature configurations.
Both models share five-fold participant-disjoint cross-validation splits generated using `StratifiedGroupKFold`. Feature standardisation and class weights are derived exclusively from training data.
For DNN, the training epoch count is selected using a participant-disjoint inner validation split, followed by model reinitialisation and retraining on the entire outer training fold. XGBoost uses predefined hyperparameters. Neither model uses outer test data for model selection. DNN uses CUDA when available and otherwise runs on the CPU.
Accuracy, macro-precision, macro-recall, and macro-F1 are reported as the mean and sample standard deviation across five outer folds. Task-specific metrics, pooled out-of-fold predictions, majority-class and theoretical uniform-chance baselines, and count-based and row-normalised confusion matrices are also provided.
Steps 1–3 must be executed sequentially, followed by both Step 4 scripts in either order and then Step 5. Existing cross-validation splits are reused by default; generating new splits requires retraining both models.
This module is independent of Sections 4.2.1–4.2.3.

### 5.3. EEG Validation
#### 5.3.1. Time Synchronization
Temporal synchronization between EEG and eye-tracking data is evaluated using independently detected blink onsets.
First, run the following command in MATLAB with EEGLAB and BLINKER installed:
```matlab
run('code/eeg_validation/time_synchronization/step1_blink_detect.m')
```
Then, execute the following Python scripts:
```bash
python code/eeg_validation/time_synchronization/step2_et_blink_detection_aligned.py
python code/eeg_validation/time_synchronization/step3_blink_onset_distribution_plot.py
python code/eeg_validation/time_synchronization/step4_blink_drift_plot.py
```
The scripts perform the following operations:
- `step1_blink_detect.m`: Applies 0.1–30 Hz band-pass filtering, bad-channel interpolation, and common average referencing, followed by BLINKER-based blink detection using Fp1 and Fp2 as candidate channels.
- `step2_et_blink_detection_aligned.py`: Aligns blink timestamps to a common UNIX time scale, merges overlapping eye-tracking blink intervals within each session, and matches each EEG blink onset to the nearest eye-tracking blink onset within eligible recording intervals. Only eye-tracking sessions with a tracking ratio greater than 75% are included.
- `step3_blink_onset_distribution_plot.py`: Visualises signed blink onset differences (EEG minus eye-tracking), including the median, quartiles, and interquartile range.
- `step4_blink_drift_plot.py`: Evaluates temporal stability using 50 equal-width bins across normalised recording time, reporting the across-participant median and interquartile range of participant-level bin medians.
Steps 1 and 2 must be executed sequentially. Steps 3 and 4 are independent after Step 2.
**Inputs:**
```text
UrbanNav_Cog/
├── eeg/
├── timestamp/
│   ├── et/
│   └── eeg/
└── questionnaire/
    └── participant_detail.csv

code/eeg_validation/time_synchronization/
└── interp_summary.csv
```
**Outputs:**
```text
data/eeg_validation/time_synchronization/
├── blink_detection/
│   └── {recording_id}.csv
└── blink_onset_difference/
    ├── {participant}.csv
    ├── et_session_selection.csv
    ├── all_participants_matches.csv
    ├── onset_difference_summary.csv
    └── onset_difference_overall.csv
```

```text
figure/eeg_validation/time_synchronization/
├── onset_difference_distribution.png
└── blink_onset_temporal_drift.png
```
EEG preprocessing is performed in memory without modifying the original files. Blink matching imposes no maximum temporal distance, interval overlap, or one-to-one constraint; the results therefore represent nearest-onset correspondence rather than confirmed physiological blink pairs.

#### 5.3.2. Event-Related Potential (ERP) Analysis
This module computes participant-level ERPs, visualises grand-average waveforms, and estimates peak amplitudes and latencies across Tasks 2–6.
First, run the following command in MATLAB with EEGLAB installed:
```matlab
run('code/eeg_validation/erp/step1_erp.m')
```
Then, execute the following Python scripts:
```bash
python code/eeg_validation/erp/step2_erp_curve.py
python code/eeg_validation/erp/step3_erp_peak.py
```
The scripts perform the following operations:
- `step1_erp.m`: Computes participant-level ERPs for all 32 channels using a common time window determined by the shortest retained epoch within each task.
- `step2_erp_curve.py`: Plots grand-average ERPs at Fz, Pz, and Oz. Participant-level waveforms are Gaussian-smoothed (σ = 7 samples, or 14 ms) before calculating the equally weighted group mean and standard error of the mean (SEM).
- `step3_erp_peak.py`: Estimates peak amplitudes and latencies from unsmoothed grand-average ERPs, with 95% percentile confidence intervals obtained from 10,000 participant-level bootstrap replicates.
Steps 2 and 3 can be executed independently after Step 1 but must remain in the same directory because Step 3 imports data-loading functions from Step 2.
**Inputs:**
```text
UrbanNav_Cog/
└── preprocessed_eeg/

code/eeg_validation/erp/
└── epoch_rejection_log.csv
```
Preprocessed EEG files follow the structure:
```text
preprocessed_eeg/{task}/{participant}/{scene}/{image_id}_{epoch_index}.set
```
The participant-wide global epoch index distinguishes repeated stimulus presentations and preserves epoch-level traceability.
**Outputs:**
```text
data/eeg_validation/erp/
└── erp_channel/
    ├── {task}_erp_channel_subject.mat
    └── step3_erp_peak_summary.csv
```

```text
figure/eeg_validation/erp/
└── erp_channel/
    ├── erp_Fz_task2-6.png
    ├── erp_Pz_task2-6.png
    └── erp_Oz_task2-6.png
```
Here, `{task}` denotes `task2`–`task6`.
All analyses use the stimulus-relative time axis stored in the EEG metadata, without additional filtering, baseline correction, resampling, or artefact rejection. Smoothing is used only for waveform visualisation and corresponding group statistics.
**Exploratory peak analysis:**

| Channel | Peak label | Polarity | Time window (ms) |
| --- | --- | --- | --- |
| Fz | N1 candidate | Negative | 100–150 |
| Fz | Late negativity | Negative | 250–450 |
| Oz | P1 candidate | Positive | 80–140 |
| Oz | Late positivity | Positive | 250–450 |

Boundary peaks and unexpected polarities are flagged. Peak labels are descriptive rather than independently validated ERP component identities.

#### 5.3.3. Power Spectral Density (PSD) Analysis
This module estimates EEG spectral power across Tasks 1–6, compares frequency-band power, and generates boxplots and scalp topographies.
Run the following commands in MATLAB with EEGLAB installed:
```matlab
run('code/eeg_validation/psd/step1_psd.m')
run('code/eeg_validation/psd/step2_psd_delta.m')
run('code/eeg_validation/psd/step2_psd_theta.m')
run('code/eeg_validation/psd/step2_psd_alpha.m')
run('code/eeg_validation/psd/step2_psd_beta.m')
```
Then, execute the following Python scripts:
```bash
python code/eeg_validation/psd/step3_psd_delta.py
python code/eeg_validation/psd/step3_psd_theta.py
python code/eeg_validation/psd/step3_psd_alpha.py
python code/eeg_validation/psd/step3_psd_beta.py
```
The scripts perform the following operations:
- `step1_psd.m`: Computes channel-level PSD using a one-sided modified periodogram. Task 1 uses all complete non-overlapping 1-s post-stimulus windows, whereas Tasks 2–6 use only the first complete window.
- `step2_psd_*.m`: Calculates absolute band power using linear interpolation at frequency boundaries and trapezoidal integration. Relative power is normalised by total power within 1–30 Hz.
- `step3_psd_*.py`: Performs participant-level statistical comparisons and generates boxplots and scalp topographies.
After Step 1, each frequency band can be processed independently, with Step 2 preceding Step 3.
**Spectral analysis parameters:**

| Parameter | Setting |
| --- | --- |
| Sampling rate | 500 Hz |
| EEG channels | 32 |
| Window length | 1,000 ms (500 samples) |
| Window function | Symmetric Hamming |
| Window overlap | 0% |
| FFT length (NFFT) | 1,024 |
| FFT frequency-bin spacing | 0.48828125 Hz |
| Total power range | 1–30 Hz |
| Window mean removal | Yes |
| Prestimulus baseline samples | Excluded |

Zero-padding provides a denser frequency grid without improving the intrinsic spectral resolution of the 1-s window.

**Frequency bands:**

| Frequency band | Frequency range (Hz) |
| --- | --- |
| Delta (δ) | 1–4 |
| Theta (θ) | 4–8 |
| Alpha (α) | 8–13 |
| Beta (β) | 13–30 |

**Analysis modes:**
- `first_1s`: Uses the first complete 1-s post-stimulus window of each epoch.
- `all_windows`: Averages all complete windows within each epoch before participant-level averaging, preventing longer epochs from receiving greater weight.
Absolute power is expressed in µV² for EEG amplitudes measured in µV; relative power is expressed as a fraction between 0 and 1.
The default Step 3 configuration is:
```python
USE_TEST_INPUT = False
USE_ALL_WINDOWS = True
METRIC = 'relative'
PLOT_TOPO = True
```
Set `USE_ALL_WINDOWS = False` for first-window analysis or `METRIC = 'absolute'` for absolute power. Neither change requires repeating Steps 1 and 2.
**Inputs:**
```text
UrbanNav_Cog/
└── preprocessed_eeg/

code/eeg_validation/erp/
└── epoch_rejection_log.csv
```
No additional EEG preprocessing is performed.
**Outputs:**
```text
data/eeg_validation/psd/
├── step1_psd/
│   └── {task}/
│       └── {participant}_{scene}_{image_id}_{epoch_index}_psd.mat
├── psd_topomap/
│   ├── {task}_rel{band}_channel_subject.mat
│   └── {task}_{band}_power_window.mat
└── {band}/
    └── {mode}/
        └── {metric}/
            ├── subject_power_complete.csv
            ├── friedman_overall.csv
            ├── pairwise_wilcoxon_holm.csv
            ├── descriptive_statistics.csv
            └── topomap_channel_means.csv
```

```text
figure/eeg_validation/psd/
└── {band}/
    └── {mode}/
        └── {metric}/
            ├── {prefix}{band}_boxplot_subject_level.png
            ├── topomap_{prefix}{band}_{task}.png
            └── colorbar_{prefix}{band}.png
```
Path placeholders:
- `{task}`: `task1`–`task6`
- `{band}`: `delta`, `theta`, `alpha`, or `beta`
- `{mode}`: `first_1s` or `all_windows`
- `{metric}`: `relative` or `absolute`
- `{prefix}`: `rel` or `abs`
Participant-level power is calculated by averaging channels within each of five regions of interest (ROIs), followed by an equally weighted average across ROIs.

| ROI | EEG channels |
| --- | --- |
| Frontal | Fp1, Fp2, AF3, AF4, F3, F4, F7, F8, Fz |
| Central | FC1, FC2, FC5, FC6, C3, C4, Cz |
| Parietal | CP1, CP2, CP5, CP6, P3, P4, P7, P8, Pz |
| Occipital | PO3, PO4, O1, O2, Oz |
| Temporal | T7, T8 |

Overall and pairwise differences are assessed using the Friedman test and Wilcoxon signed-rank tests, with Kendall's W and signed rank-biserial correlation as effect sizes, respectively. Holm correction is applied to the 15 pairwise comparisons within each frequency band and analysis configuration (α = 0.05).
Statistical comparisons, boxplots, and scalp topographies use the same complete cases across all six tasks within each configuration. Topographies are generated from participant-averaged channel power using MNE (`standard_1020`), with a common colour scale across tasks.

#### 5.3.4. EEGNet Classification
This module evaluates EEG-based classification of Tasks 1–6 across different temporal windows using EEGNet.
First, assign EEG-relative stimulus timestamps for Task 1:
```bash
python code/eeg_validation/eegnet/step0_timestamp_assign.py
```
Next, construct EEG samples in MATLAB with EEGLAB installed:
```matlab
run('code/eeg_validation/eegnet/step1_stimulus_extract.m')
run('code/eeg_validation/eegnet/step2_fixed_epoch_average.m')
```
Finally, organise the data, generate cross-validation splits, train EEGNet, and summarise performance:
```bash
python code/eeg_validation/eegnet/step3_data_org.py
python code/eeg_validation/eegnet/step4_check.py
python code/eeg_validation/eegnet/step5_train_eegnet.py
python code/eeg_validation/eegnet/step6_summary.py
```
The scripts perform the following operations:
- `step0_timestamp_assign.py`: Pairs Task 1 stimulus events, assigns image identifiers, and converts UNIX timestamps from seconds to EEG-relative milliseconds using recording start timestamps from `.info` files.
- `step1_stimulus_extract.m`: Extracts 1,000-ms post-stimulus EEG segments using recorded image presentation timestamps for Task 1 and stimulus-relative epoch metadata for Tasks 2–6. Segments exceeding epoch boundaries or Task 1 stimulus intervals are excluded.
- `step2_fixed_epoch_average.m`: Evaluates candidate averaging counts and constructs fixed-count averaged EEG samples.
- `step3_data_org.py`: Generates aligned NumPy arrays for the full window and five consecutive 200-ms windows.
- `step4_check.py`: Validates data integrity and generates participant-disjoint cross-validation partitions and training-derived class weights.
- `step5_train_eegnet.py`: Trains and evaluates EEGNet independently for each temporal window using the saved partitions.
- `step6_summary.py`: Summarises classification metrics, baselines, pooled out-of-fold (OOF) predictions, and confusion matrices.
Steps 0–6 must be executed sequentially. This module is independent of Sections 4.3.1–4.3.3 but shares the epoch rejection log with ERP and PSD analysis.
**EEG sample construction:**
Each segment contains 32 channels and 500 post-stimulus samples, without additional filtering, ICA, baseline correction, or resampling. The default Step 2 configuration is:
```matlab
CANDIDATE_N = [1 2 3 4 5 10];
FIXED_N = 5;
BUILD_SAMPLES = true;
```
Candidate averaging counts are evaluated using sample availability, participant coverage, stimulus utilisation, and class imbalance.
Segments are grouped by participant, task, experimental scene, and original recording, then ordered by global epoch index and stimulus index. Every five valid segments are averaged without reuse; incomplete groups are discarded.
Set `BUILD_SAMPLES = false` for candidate statistics only. Changing `FIXED_N` requires updating and rerunning Steps 3–6.
**Temporal windows:**

| Window key | Time window (ms) | Input dimensions |
| --- | --- | --- |
| `full` | 0–1,000 | 32 × 500 |
| `bin_00` | 0–200 | 32 × 100 |
| `bin_01` | 200–400 | 32 × 100 |
| `bin_02` | 400–600 | 32 × 100 |
| `bin_03` | 600–800 | 32 × 100 |
| `bin_04` | 800–1,000 | 32 × 100 |

Windows use inclusive starting and exclusive ending boundaries relative to stimulus onset. All six representations share identical samples, labels, ordering, and cross-validation partitions.
**EEGNet architecture and training parameters:**

| Parameter | Setting |
| --- | --- |
| Number of classes | 6 |
| Sampling rate | 500 Hz |
| EEG channels | 32 |
| Fixed averaging count | 5 |
| Temporal filters (F1) | 16 |
| Depth multiplier (D) | 2 |
| Pointwise filters (F2) | 32 |
| Temporal convolution kernel length | 16 |
| Separable convolution kernel length | 16 |
| Average pooling factors | 4 and 4 |
| Activation | ELU |
| Dropout | 0.25 |
| Batch size | 32 |
| Training epochs | 100 |
| Optimizer | AdamW |
| Learning rate | 0.005 |
| Weight decay | 0.0001 |
| Loss function | Weighted cross-entropy |
| Outer cross-validation folds | 5 |
| Inner partitioning folds | 5 |
| Initial random seed | 42 |
| Checkpoint selection | Maximum validation macro-F1 |

EEGNet uses temporal, depthwise spatial, and separable convolutions, with batch normalisation, average pooling, dropout, and a fully connected classifier. Training uses CUDA when available and otherwise runs on the CPU.
**Cross-validation and data leakage prevention:**
Five-fold participant-disjoint outer cross-validation is implemented using `StratifiedGroupKFold`. One validation subset is selected from a five-fold inner partitioning procedure within each outer development set. Partition selection uses only class distributions, partition sizes, and participant identifiers.
- Training, validation, and test subsets contain mutually exclusive participants and all six task classes.
- Channel-wise normalisation and mean-one inverse-frequency class weights are derived exclusively from the training subset.
- The checkpoint with the highest validation macro-F1 is evaluated directly on the held-out test subset, without retraining on the combined training and validation subsets.
- Each sample receives exactly one OOF test prediction per temporal window.
P77 and P77_2 remain separate during timestamp assignment and sample averaging but share the same participant identifier during cross-validation.
**Inputs:**
```text
UrbanNav_Cog/
├── timestamp/
│   ├── log/
│   └── eeg/
└── preprocessed_eeg/

code/eeg_validation/erp/
└── epoch_rejection_log.csv
```
**Outputs:**
```text
data/eeg_validation/eegnet/
├── step0_timestamp_assign/
│   └── task1/
│       └── {recording_id}_{scene}.txt
├── step1_stimulus_extract/
│   ├── {task}/
│   │   └── {participant}_{scene}_{image_id}_{epoch_index}.mat
│   └── step1_stimulus_manifest.csv
├── step2_fixed_epoch_average/
│   ├── step2_candidate_comparison.csv
│   └── N_5/
│       ├── {task}/
│       │   └── {participant}_{scene}_{recording_id}.mat
│       ├── step2_sample_manifest.csv
│       └── step2_sample_members.csv
├── step3_data_org/
│   ├── X_full.npy
│   ├── X_bin_{index}.npy
│   ├── y.npy
│   ├── subject_id.npy
│   └── meta.csv
├── step4_check/
│   ├── folds/
│   │   └── {fold}/
│   │       ├── train_idx.npy
│   │       ├── val_idx.npy
│   │       ├── test_idx.npy
│   │       └── class_weights.npy
│   └── split_parameters.json
└── N_5/
    ├── training_parameters.json
    ├── {window}/
    │   ├── {fold}/
    │   │   ├── best.pt
    │   │   ├── normalisation.npz
    │   │   └── test_predictions.csv
    │   ├── summary_5fold.csv
    │   └── oof_predictions.csv
    └── summary/
        ├── time_window_summary_mean_std.csv
        ├── time_window_summary_with_baselines.csv
        ├── oof_metrics_all_windows.csv
        ├── oof_per_class_all_windows.csv
        ├── {window}_confusion_counts.csv
        └── {window}_confusion_normalised.csv
```
Only key output files are listed. NumPy EEG arrays use `float32` with dimensions `(samples, channels, time samples)`. Task labels range from 0 to 5, corresponding to Tasks 1–6. Sample manifests preserve traceability to constituent EEG segments.
```text
figure/eeg_validation/eegnet/
└── N_5/
    ├── {window}_confusion_counts.png
    ├── {window}_confusion_counts.pdf
    ├── {window}_confusion_normalised.png
    └── {window}_confusion_normalised.pdf
```
Path placeholders:
- `{task}`: `task1`–`task6`
- `{participant}`: Participant identifier
- `{recording_id}`: Original EEG recording identifier
- `{scene}`: Scene identifier
- `{image_id}`: Stimulus image identifier
- `{epoch_index}`: Participant-wide global epoch index
- `{index}`: `00`–`04`
- `{fold}`: `fold_01`–`fold_05`
- `{window}`: `full` or `bin_00`–`bin_04`
**Classification performance evaluation:**
Accuracy, macro-precision, macro-recall, and macro-F1 are reported as unweighted means and sample standard deviations across the five outer test folds. Pooled OOF metrics and task-specific performance are reported separately.
Two reference baselines are provided:
- **Majority-class baseline:** Predicts the most frequent training class on the corresponding held-out test subset.
- **Uniform-chance baseline:** Assigns equal prediction probabilities (1/6), yielding an expected accuracy and macro-recall of 16.67%. Macro-F1 is calculated from the expected confusion matrix using each test fold's class distribution.
Confusion matrices use pooled OOF predictions, with true classes as rows and predicted classes as columns. Both counts and row-normalised proportions are provided. Metrics are expressed as fractions unless otherwise specified.
Temporal-window comparisons are descriptive, without inferential statistical testing.
Reuse the saved cross-validation partitions for reproducibility. Changes to input samples, averaging counts, or partitioning require regenerating the corresponding downstream outputs. Step 6 can be rerun without model retraining.
