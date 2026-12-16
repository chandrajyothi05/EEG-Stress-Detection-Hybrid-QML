# Experimental validation protocol

**Status:** the classical Welch band-power LR/SVM baselines on the saved
seed-42 training-subject folds are complete. No deep-model retraining or
fixed-holdout evaluation was performed. Historical holdout results below
have already been viewed and are descriptive, not confirmatory.

## Research target and claim boundaries

The binary task distinguishes rest/low-workload from arithmetic/high-workload
task conditions. EEGMAT session 1/background and STEW `lo` are label 0;
EEGMAT session 2/arithmetic and STEW `hi`/SIMKAP are label 1. These labels
represent task/workload condition proxies, not clinical stress diagnoses.
Prediction performance and any benefit attributable specifically to the
quantum component are separate claims. No quantum advantage will be claimed
without a fair, matched classical-head comparison.

## Datasets and fixed partitions

| Dataset | Fixed train | Fixed validation | Fixed test | Total |
|---|---:|---:|---:|---:|
| STEW | 28 subjects | 9 subjects | 11 subjects | 48 |
| EEGMAT | 21 subjects | 7 subjects | 8 subjects | 36 |

The complete subject ID lists and per-partition epoch/class counts are in
[`data_integrity_and_oof_report.md`](data/processed/subject_cv/data_integrity_and_oof_report.md).
The split files are `data/processed/stew_subject_split.npz` and
`data/processed/subject_split.npz`.

The current nested grouped CV uses only the fixed training subjects. With
seed 42, five outer folds provide one OOF prediction for each of the 28 STEW
and 21 EEGMAT subjects (and each subject-condition). The fold-level inner
validation sets are used for checkpoint selection; outer-validation subjects
are scored once. Fixed validation/test subjects are excluded from this CV.
This training-subject CV is **not** a fixed-test result.

The fixed validation/test evaluation is a separate, historical experiment
using saved checkpoints and features. Those results have already been
inspected, and test performance is descriptive because of prior repeated
viewing/use during project development. The fixed test set will not be used
for model selection or additional comparisons. If a final holdout report is
later authorized, specify the model/metric/procedure in advance and evaluate
the test set once.

LOSO using all subjects is technically possible as a separate protocol, but
would cause fixed-test subjects to appear in training folds for predictions
on other subjects. It cannot be combined with a claim that the original
fixed-test set remained wholly untouched. Preserve the fixed holdout design
unless a separately labeled alternative protocol is explicitly approved.

## Current preprocessing and architecture

- EEGMAT epochs: 2 seconds, 1-second overlap, per-epoch/per-channel
  time-axis z-normalization; label 0=background, 1=arithmetic task.
- STEW epochs: 2 seconds, 1-second overlap, per-epoch/per-channel
  time-axis z-normalization; label 0=low workload, 1=high workload.
- FASLT features are log-normalized and standardized with statistics derived
  from training subjects. Nested CV recalculates channel means/stds within
  each fold using inner-training subjects only.
- Saved sequence models use 10-epoch windows with stride 5. The CV window
  utility does not permit a window to cross a subject or label-block boundary.
- Existing branch pipelines include ConvMixer/FASLT and EfficientNet/
  azimuthal features, followed by either BiLSTM-attention, MuLHiTA-v1, or
  MuLHiTA-raw sequence representations. Their pooled features feed a
  PennyLane analytic VQC head or a classical MLP head.
- The current VQC uses `default.qubit`, two wires, expectation values of
  Pauli-Z observables, and a four-parameter variational ansatz. The simulator
  is analytic (no finite-shot sampling is configured). PyTorch dropout is
  disabled by evaluation mode; seeds affect training/initialization, not
  analytic inference once weights are fixed.

## Leakage controls

1. Split and group by subject, never by epoch/window.
2. Fit scalers, class weights, feature-selection choices, and other learned
   preprocessing on the relevant training subjects only.
3. Use inner validation only for checkpoint selection. Do not use outer
   validation, fixed validation, or fixed test labels to fit a model.
4. Keep outer OOF subjects disjoint from the corresponding training/inner
   validation subjects. Verify IDs and labels at every inference export.
5. Treat the two condition records and all windows for a subject as a
   cluster for uncertainty/statistical comparisons.
6. Save new runs under `data/processed/experiments/validation_v1/` or a new
   non-existing versioned directory. Refuse to overwrite any existing
   output, checkpoint, prediction, or report.
7. For inference-only score replay, load existing fold checkpoints and their
   recorded train-only scaler statistics. Reconstruct OOF inputs only, and
   abort if replayed hard predictions differ from the saved OOF predictions.
   Do not evaluate the fixed holdout during this stage.

## Known condition-order confound

The two labels are also separate sequential recordings for each subject:
EEGMAT background/session 1 precedes arithmetic/session 2, and STEW low-
workload precedes high-workload. Thus condition is confounded with recording
order. Slow signal drift, fatigue, drowsiness, adaptation, or other temporal
non-stationarity could distinguish the recordings even if they are not
specific to workload. Subject-wise folds prevent subject leakage, but do not
remove this within-subject order confound. Interpret every CV score as
discrimination of the recorded conditions, not proof of workload-specific
or clinical-stress prediction. The approved Welch baseline does not attempt
to correct this confound.

## Welch band-power LR/SVM baseline protocol

**Primary metric:** hard accuracy on subject-condition records after
majority-vote aggregation of epoch predictions. Report per-subject accuracy
(mean correctness over the available conditions) and a 95% subject-cluster
bootstrap interval; resample subjects, keeping all their condition records
together. Aggregate accuracy is the mean of these subject accuracies where
all subjects have both labels.

**Exploratory secondary metrics:** global ROC-AUC from continuous
subject-condition decision scores and within-subject AUC (task score versus
rest score), calculated only for subjects with both conditions. Use
subject-cluster bootstrap intervals and report the contributing subject
count. Neither AUC metric is a selection target or replaces hard accuracy.

- Use the already saved `seed_42` five-fold outer and inner subject lists in
  each fold's `audit_summary.json`; do not regenerate or alter splits.
- For each 2-second epoch and each channel, estimate Welch PSD with a
  one-second segment and 50% overlap. This gives a common 1-Hz frequency
  resolution and three overlapping Welch segments per epoch at both dataset
  sample rates (EEGMAT 500 Hz; STEW 128 Hz).
- Use the same non-overlapping bands for both datasets: Delta [1,4) Hz,
  Theta [4,8) Hz, Alpha [8,13) Hz, Beta [13,30) Hz, Gamma [30,40] Hz.
  Integrate PSD within each band and take log10(power + 1e-12); flatten
  channel-band values. The saved EEG inputs have already received
  per-epoch/per-channel time-axis normalization, as described above.
- Candidate models: L2 Logistic Regression and SVM with linear and RBF
  kernels. LR and SVM use C in {0.01, 0.1, 1, 10, 100}; RBF SVM also uses
  gamma in {scale, auto}. Select hyperparameters by inner-validation
  subject-condition hard accuracy; deterministic candidate order resolves
  ties. This uses the existing inner-validation subjects only, never
  outer-validation or fixed-holdout labels.
- Place StandardScaler inside the model pipeline. Each candidate scaler and
  classifier is fit only on the fold's `inner_training` epochs. Retain the
  existing no-refit evaluation: selected model remains fit on inner-training
  subjects and is applied once to the outer-validation subjects.
- Weight each training epoch by the reciprocal of its subject-condition
  epoch count, so every subject-condition contributes total weight 1. Since
  all original training subjects have both labels, this also equalizes total
  weight between labels. Pass these weights to both StandardScaler and the
  classifier; do not add `class_weight` on top. This avoids letting subjects
  with more epochs dominate fitting and uses no validation/outer labels.
  Report actual epoch counts and the equal-subject-condition weighting.
- Report comparisons against all six existing deep OOF models (three
  sequence architectures × VQC/MLP) as paired subject-level accuracy
  differences, with subject bootstrap CIs and exact sign tests. Apply Holm
  correction across the 24 baseline-vs-deep comparisons (2 baselines × 6
  existing models × 2 datasets). Keep the original deep OOF predictions and
  result files read-only.
- Save all new outputs in the non-existing
  `data/processed/experiments/welch_bandpower_v1/` directory; refuse to
  overwrite it or any prior result.

## Existing viewed holdout results (descriptive, not confirmatory)

The source is `eval_all_vqc_results.csv`, which reports fixed validation/test
aggregates from existing VQC checkpoints. The subject-class unit is one
subject-condition record. The listed confusion matrix is `[[TN, FP],
[FN, TP]]`; positive class is label 1.

| Dataset | VQC pipeline | Split | Accuracy | Stress precision | Stress recall | Stress F1 | Confusion matrix |
|---|---|---|---:|---:|---:|---:|---|
| EEGMAT | BiLSTM | Validation | .786 | .833 | .714 | .769 | [[6,1],[2,5]] |
| EEGMAT | BiLSTM | Test | .500 | .000 | .000 | .000 | [[8,0],[8,0]] |
| EEGMAT | MuLHiTA-v1 | Validation | .786 | .833 | .714 | .769 | [[6,1],[2,5]] |
| EEGMAT | MuLHiTA-v1 | Test | .563 | 1.000 | .125 | .222 | [[8,0],[7,1]] |
| EEGMAT | MuLHiTA-raw | Validation | .714 | .714 | .714 | .714 | [[5,2],[2,5]] |
| EEGMAT | MuLHiTA-raw | Test | .625 | .625 | .625 | .625 | [[5,3],[3,5]] |
| STEW | BiLSTM | Validation | .944 | 1.000 | .889 | .941 | [[9,0],[1,8]] |
| STEW | BiLSTM | Test | 1.000 | 1.000 | 1.000 | 1.000 | [[11,0],[0,11]] |
| STEW | MuLHiTA-v1 | Validation | .944 | 1.000 | .889 | .941 | [[9,0],[1,8]] |
| STEW | MuLHiTA-v1 | Test | 1.000 | 1.000 | 1.000 | 1.000 | [[11,0],[0,11]] |

These are small fixed test sets (8 EEGMAT, 11 STEW subjects), hard-label
summaries without confidence intervals or probability scores. The earlier
training scripts/evaluation flow viewed these test results during development;
therefore they must not be presented as a fresh confirmatory test. Perfect
STEW scores warrant particular caution and independent replication.

## Primary endpoint and planned statistical comparisons

### Paired subject-level architecture endpoint

For each subject, compute the mean correctness across its label-0 and label-1
condition predictions. This gives one paired subject-level accuracy value in
{0, 0.5, 1} per model. A value of 0.5 means exactly one of the two conditions
was correct. Because the two true labels are 0 and 1 and predictions are
binary, that subject's predictions must be the same class for both
conditions (either 0/0 or 1/1). Do not interpret 0.5 as random guessing across
the whole dataset.

The primary comparison uses paired subject bootstrap confidence intervals
and exact two-sided sign tests on non-tied subject differences. The effect is
the mean within-subject difference, comparator minus **MuLHiTA-raw + VQC**,
reported separately for:

1. BiLSTM + VQC versus MuLHiTA-raw + VQC, on STEW.
2. MuLHiTA-v1 + VQC versus MuLHiTA-raw + VQC, on STEW.
3. BiLSTM + VQC versus MuLHiTA-raw + VQC, on EEGMAT.
4. MuLHiTA-v1 + VQC versus MuLHiTA-raw + VQC, on EEGMAT.

Use paired subject bootstrap percentile 95% confidence intervals, resampling
subjects and retaining both conditions together (10,000 resamples, fixed
analysis seed 20261202). Report the numbers of subject wins/losses/ties and
the paired effect size. Use two-sided exact sign tests on non-tied subject
differences and apply Holm correction across the four pre-specified sign tests.
An interval that includes or ends at zero includes the null value; it is not
"near-significant" and should not be described as evidence of a trend.

McNemar's exact test on the supplementary binary endpoint (fully correct
means both conditions are correct) is only a robustness check. List the two
discordant-subject counts and its p-value; it does not replace the primary
bootstrap/sign-test analysis.

The analysis is two-sided, alpha=.05. Do not add or remove comparisons after
inspecting results.

### Score-based metrics from inference-only OOF replay

Save one record per subject-condition with dataset, model, fold, subject ID,
true label, the existing hard prediction, and continuous class-1 probability.
The continuous subject-condition score is the mean class-1 probability across
that condition's windows/sequences; the hard prediction remains the existing
majority-vote rule and is not derived from this score. Calculate ROC-AUC and
average precision/PR-AUC only from continuous scores and only where both
classes are represented. For paired uncertainty, resample subjects as
clusters, retaining both condition records. Report AUC as secondary
descriptive ranking metrics, not as the primary endpoint.

The within-subject paired AUC is the two-score ROC-AUC for each subject: 1
when the task score exceeds the rest score, 0 when it is lower, and 0.5 for a
tie. Summarize its mean and 95% percentile bootstrap interval by resampling
subjects (10,000 resamples, fixed seed 20261202 plus a dataset/model-specific
offset). Also report the count of task-higher, tied, and rest-higher subjects.

For any later matched VQC/MLP test, use identical upstream feature extractor,
fold subjects, training data, and preprocessing. Pre-specify head architectures
and parameter counts; the current heads are not parameter-matched (existing
MLP ~2,098 parameters vs VQC ~344 for a 128-d input). Report training and
inference time and seed variability. A quantum benefit requires consistent
paired evidence and a fair classical comparator; no advantage is assumed.

## Completed inference-only OOF score replay (2026-12-03)

The existing seed-42 fold checkpoints were evaluated in inference mode only.
Each replayed subject-condition hard prediction matched its saved OOF
prediction exactly. Replay used the existing five outer folds and only
original training subjects: STEW 28 subjects, EEGMAT 21 subjects. Fixed
validation/test subjects were checked as excluded and were not evaluated.
No training or model selection was done.

The saved continuous score is the mean class-1 softmax probability over
windows/sequences for a subject-condition. The two-condition rows were
retained together when bootstrapping. The subject-level AUC row count is 294:
168 STEW (28 subjects × 6 models) and 126 EEGMAT (21 × 6). No paired score
ties were observed.

`ROC-AUC` and `PR-AUC (average precision)` below use the 56 STEW or 42 EEGMAT
subject-condition scores per model. Their 95% CIs use subject-cluster
bootstrap resampling, preserving both conditions. `Within-subject AUC` is
the mean of the per-subject two-score AUCs, with a subject bootstrap 95% CI.
`T>R / tie / R>T` counts report task-score higher, tied, and rest-score higher
subjects. `Hard accuracy=.5` counts are subjects whose hard predictions are
the same class for both conditions.

| Dataset | Model | Hard accuracy=.5 (n) | ROC-AUC (95% CI) | PR-AUC (95% CI) | Within-subject AUC (95% CI) | T>R / tie / R>T |
|---|---|---:|---|---|---|---:|
| STEW | BiLSTM + MLP | 12 | .8495 [.7679, .9337] | .8939 [.8334, .9530] | .9286 [.8214, 1.0000] | 26 / 0 / 2 |
| STEW | BiLSTM + VQC | 13 | .8686 [.7870, .9439] | .8930 [.8314, .9521] | .9643 [.8929, 1.0000] | 27 / 0 / 1 |
| STEW | MuLHiTA-raw + MLP | 9 | .9349 [.8661, .9809] | .9388 [.8750, .9829] | .9286 [.8214, 1.0000] | 26 / 0 / 2 |
| STEW | MuLHiTA-raw + VQC | 8 | .9158 [.8393, .9770] | .8902 [.7758, .9796] | .9643 [.8929, 1.0000] | 27 / 0 / 1 |
| STEW | MuLHiTA-v1 + MLP | 13 | .8712 [.7921, .9439] | .9012 [.8407, .9565] | .9286 [.8214, 1.0000] | 26 / 0 / 2 |
| STEW | MuLHiTA-v1 + VQC | 14 | .8138 [.7245, .9069] | .8697 [.8031, .9358] | .8929 [.7848, 1.0000] | 25 / 0 / 3 |
| EEGMAT | BiLSTM + MLP | 16 | .7483 [.6780, .8526] | .7940 [.7340, .8830] | 1.0000 [1.0000, 1.0000] | 21 / 0 / 0 |
| EEGMAT | BiLSTM + VQC | 13 | .7438 [.6531, .8458] | .7809 [.7071, .8777] | .8571 [.7143, 1.0000] | 18 / 0 / 3 |
| EEGMAT | MuLHiTA-raw + MLP | 14 | .6054 [.4875, .7438] | .5775 [.5022, .7532] | .7619 [.5714, .9524] | 16 / 0 / 5 |
| EEGMAT | MuLHiTA-raw + VQC | 15 | .5986 [.4875, .7256] | .5724 [.5072, .7389] | .6667 [.4762, .8571] | 14 / 0 / 7 |
| EEGMAT | MuLHiTA-v1 + MLP | 13 | .8027 [.7324, .8980] | .8263 [.7660, .9151] | 1.0000 [1.0000, 1.0000] | 21 / 0 / 0 |
| EEGMAT | MuLHiTA-v1 + VQC | 12 | .7800 [.6939, .8889] | .8222 [.7298, .9148] | .9524 [.8571, 1.0000] | 20 / 0 / 1 |

These are exploratory estimates on small original-training-subject OOF
samples from one split seed, not fixed-holdout estimates or repeated-CV
results. The paired AUCs measure within-subject score ordering only; they do
not imply calibrated probabilities or population-level diagnostic
performance. The perfect EEGMAT MLP ordering in this small sample needs
independent replication. No quantum advantage is established: comparisons
are descriptive, scores vary by dataset and architecture, and no new matched
head experiment was run here.

Detailed files:

- [`oof_subject_condition_scores.csv`](data/processed/experiments/validation_v1/oof_subject_condition_scores.csv):
  all 588 validated subject-condition score rows.
- [`oof_score_metrics.json`](data/processed/experiments/validation_v1/oof_score_metrics.json):
  ROC-AUC, average precision, and paired ranking summaries with bootstrap
  intervals and checkpoint provenance.
- [`oof_subject_paired_auc.csv`](data/processed/experiments/validation_v1/oof_subject_paired_auc.csv):
  one rest score, task score, and within-subject AUC per subject/model.
- [`oof_subject_paired_auc_summary.json`](data/processed/experiments/validation_v1/oof_subject_paired_auc_summary.json):
  dataset/model estimates, subject-bootstrap intervals, and score ordering
  counts.
- [`checkpoint_manifest.json`](data/processed/experiments/validation_v1/checkpoint_manifest.json):
  existing checkpoints and source summaries used in replay.

## Completed paired hard-prediction comparisons

The four pre-specified comparisons use subject mean accuracy (model A minus
MuLHiTA-raw + VQC). Paired bootstrap CIs and exact sign tests are primary;
Holm correction applies across the four sign tests. McNemar is supplementary
only. In the table, wins are subjects where A has higher subject accuracy;
losses are where raw has higher accuracy.

| Dataset | A vs raw + VQC | Mean diff (A−raw) | Paired bootstrap 95% CI | Wins / losses / ties | Sign p | Holm p | Cohen's dz |
|---|---|---:|---|---:|---:|---:|---:|
| STEW | BiLSTM + VQC | −.0893 | [−.1964, .0179] | 3 / 8 / 17 | .2266 | .6797 | −.292 |
| STEW | MuLHiTA-v1 + VQC | −.1071 | [−.2147, 0] | 3 / 9 / 16 | .1460 | .5840 | −.340 |
| EEGMAT | BiLSTM + VQC | +.0952 | [−.0238, .2143] | 6 / 2 / 13 | .2891 | .6797 | +.317 |
| EEGMAT | MuLHiTA-v1 + VQC | +.0714 | [−.0714, .2143] | 6 / 3 / 12 | .5078 | .6797 | +.218 |

None of the four Holm-adjusted sign tests is significant at .05. All paired
bootstrap intervals include zero or end at zero; this is uncertainty around
the null, not a "near-significant" result. Effect direction changes between
STEW and EEGMAT, so these data do not establish a consistent architecture
improvement.

McNemar robustness counts (A fully correct / raw fully correct discordants)
and two-sided exact p-values were: STEW BiLSTM 3/8, p=.2266 (Holm .6797);
STEW MuLHiTA-v1 3/9, p=.1460 (Holm .5840); EEGMAT BiLSTM 5/2, p=.4531
(Holm .9063); EEGMAT MuLHiTA-v1 5/2, p=.4531 (Holm .9063). This
supplementary endpoint is not used to promote or reject the primary result.

## Seeds, training stopping, and reproducibility

- Existing nested OOF split seed: 42, five outer folds; inner split seed is
  `42 + fold_number * 10007`. The runner derives independent initialization/
  loader seeds from the base seed and model name. The existing records do not
  represent repeated split seeds.
- Inference replay is deterministic in evaluation mode on analytic
  `default.qubit`; no simulator shots are used. Replay predictions must exactly
  match stored OOF hard predictions before score metrics are accepted.
- Existing training rules use validation-only checkpoint selection and
  patience-based stopping: branch maxima are 30 ConvMixer / 20 EfficientNet
  epochs, sequence models 30 epochs with patience 5, VQC heads 50 epochs with
  patience 4, MLP heads 30 epochs with patience 4. These are historical
  settings, not a new experiment’s pre-registration.
- No new training seeds or stopping rules are approved in the current
  score-replay stage. If new model experiments are approved later, seeds,
  parameter budgets, epochs/patience, analysis seed, and primary comparisons
  must be recorded before running them. No result-based early stopping across
  experiments, cherry-picking, or repeat-until-significant behavior.

## Outputs and staged plan

Stages 1-2 and the approved Welch LR/SVM baseline are complete. The Welch
baseline uses the saved seed-42 nested folds and has separate outputs under
`data/processed/experiments/welch_bandpower_v1/`. No fixed-holdout evaluation
was part of these stages.

Later work, requiring separate approval: matched MLP/VQC experiments;
subject-aware shuffle controls; additional repeated grouped-CV seeds;
Integrated Gradients stability, convergence and perturbation validation;
cross-dataset transfer. No further experiment is authorized by the completed
Welch baseline.

## Completed Welch band-power LR/SVM baseline

The run used the saved seed-42 five-fold nested subject splits, comprising
28 STEW and 21 EEGMAT original training subjects. The existing fold audit
subject IDs were validated and reused exactly; no split was generated.
Feature scalers and candidate classifiers were fit on inner-training epochs
only. Hyperparameters were selected using inner-validation
subject-condition hard accuracy. The selected estimator was not refit before
outer-fold scoring, matching the existing nested-CV protocol. Each
subject-condition contributed unit total weight to scaler and classifier
fitting. Fixed validation/test subjects were not scored, and existing deep
model predictions/checkpoints were read-only.

The primary result is subject-condition hard accuracy after epoch majority
vote. The 95% percentile intervals resample subjects and retain both
conditions (10,000 resamples). Precision, recall and F1 are positive-class
point estimates; their uncertainty was not separately bootstrapped. The
confusion matrix is `[[TN, FP], [FN, TP]]`.

| Dataset | Model | Accuracy (95% subject-bootstrap CI) | Balanced accuracy | Precision | Recall | F1 | Confusion matrix |
|---|---|---|---:|---:|---:|---:|---|
| STEW | Logistic Regression | .6964 [.5893, .8036] | .6964 | .7037 | .6786 | .6909 | [[20, 8], [9, 19]] |
| STEW | SVM | .8036 [.7143, .8929] | .8036 | .8148 | .7857 | .8000 | [[23, 5], [6, 22]] |
| EEGMAT | Logistic Regression | .6905 [.5952, .7857] | .6905 | .7000 | .6667 | .6829 | [[15, 6], [7, 14]] |
| EEGMAT | SVM | .6667 [.5714, .7619] | .6667 | .6667 | .6667 | .6667 | [[14, 7], [7, 14]] |

There are exactly two subject-condition records per subject, one per class;
therefore balanced accuracy equals accuracy in these OOF sets. Subject
accuracy was:

| Dataset | Model | 0 correct | .5 correct | 1 correct |
|---|---|---:|---:|---:|
| STEW | Logistic Regression | 1 | 15 | 12 |
| STEW | SVM | 0 | 11 | 17 |
| EEGMAT | Logistic Regression | 0 | 13 | 8 |
| EEGMAT | SVM | 0 | 14 | 7 |

A subject accuracy of .5 means exactly one of its two conditions was
correct; given the opposite binary labels, the model predicted the same
class for both conditions. All per-subject rows are saved in
`welch_subject_level_metrics.csv`.

Global ROC-AUC and within-subject AUC are exploratory secondary metrics.
Global ROC-AUC uses fold-specific decision scores, which may have different
scales across estimators; it must not be interpreted as a primary result.
Within-subject AUC compares the two decision scores from the same
subject/fold, and all 28 STEW or 21 EEGMAT subjects contributed:

| Dataset | Model | Global ROC-AUC (95% subject-bootstrap CI) | Within-subject AUC (95% subject-bootstrap CI) |
|---|---|---|---|
| STEW | Logistic Regression | .8036 [.7143, .8967] | .8929 [.7857, 1.0000] |
| STEW | SVM | .8355 [.7564, .9184] | .9286 [.8214, 1.0000] |
| EEGMAT | Logistic Regression | .7710 [.7029, .8662] | 1.0000 [1.0000, 1.0000] |
| EEGMAT | SVM | .7415 [.6667, .8458] | .9524 [.8571, 1.0000] |

Each baseline was compared with all six existing nested-CV deep OOF models,
paired by subject. Across the 24 comparisons, no Holm-adjusted exact
sign-test p-value was below .9258; none was significant at .05. The
smallest-adjusted comparison was STEW Logistic Regression versus
MuLHiTA-raw+VQC: baseline-minus-deep mean subject accuracy difference
−.1607 (unadjusted exact sign p=.0386, Holm p=.9258; paired bootstrap
95% CI [−.2857, −.0357]). For the remaining comparisons the direction and
size varied; see `welch_paired_deep_comparisons.csv` for every comparison,
paired CI, discordance/tie counts, effect size, and corrected p-value.
These are small, single-seed training-subject OOF samples and do not
establish that either family is generally superior.

The Welch features were computed from the saved epochs, which are already
per-epoch/channel time-axis normalized; they are not absolute calibrated
EEG power. The condition/recording-order confound described above remains
unresolved. No clinical stress claim or quantum advantage follows from this
baseline.

Outputs: `welch_baseline_summary.json`,
`welch_fold_audit.json`, `welch_oof_subject_condition_predictions.csv`,
`welch_subject_level_metrics.csv`, and
`welch_paired_deep_comparisons.csv` in
`data/processed/experiments/welch_bandpower_v1/`.

Reproduction and validation commands:

```powershell
.\.venv\Scripts\python.exe run_welch_baselines.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m py_compile run_welch_baselines.py preprocessing\welch_bandpower.py tests\test_welch_bandpower.py compare_oof_subjects.py preprocessing\subject_cv.py
```

The run emitted non-fatal scikit-learn `FutureWarning`s for the explicit SVC
`probability` argument in the in-memory version started for the run; no
probability estimates were used. The current runner omits that argument and
uses `decision_function` scores. The run completed successfully despite the
warnings.

## Welch label-swap V2 reproducibility metadata

The V2 permutation runner retains the V1 sequential subject-level swap RNG
stream and the existing nested-CV pipeline. It now additionally records the
exact sorted subject IDs whose rest/task labels were swapped for every
permutation as a JSON-array string in `swapped_subject_ids`.

Future runs use the separate
`data/processed/experiments/welch_label_swap_permutation_v2_metadata_v1/`
directory. Before writing permutation checkpoints, V2 writes a configuration
sidecar containing the protocol version, script name, permutation count,
seed base, swap probability, datasets/models, LR and SVM candidate grids,
fixed-holdout status, and SHA-256 source hashes. Existing checkpoints are
resumed only when the sidecar and CSV metadata are compatible. A missing
sidecar, differing grid/seed/protocol/code configuration, or legacy CSV
without `swapped_subject_ids` is rejected instead of silently mixing data.
Existing checkpoints are never deleted or overwritten automatically.

The old smoke-test 10-permutation rows, if/where they exist, remain separate
historical smoke-test artifacts and are not replaced or reclassified by this
metadata change. No old result is evidence of a full 1,000-permutation run.
The statistical null and plus-one empirical p-value definition, subject
grouping, nested CV, and RNG sequence are unchanged.

## Environment diagnosis

The previous Windows Python 3.13 installations intermittently failed to
import SciPy/scikit-learn native extensions with Windows Application Control
blocking a DLL. The project requirements do not pin versions and omit Captum,
which is imported by the IG script. Do not bypass application control or
download unverified binaries.

Recommended reproducible route: use a dedicated Conda environment in a
supported Linux/WSL installation, pin Python and dependency versions, install
from `requirements-lock.txt` (to be generated/approved after confirming
working versions), and record `conda list --explicit` plus platform details.
If WSL is not installed/available, request administrator-approved WSL or
Conda setup; do not silently alter global Python or disable policy. A
platform-neutral `environment.yml` can be added after the working package
matrix is confirmed. Existing tests must actually complete in that
environment before being marked passed.

## Exploratory STEW ratings versus model scores

Model score differences were not significantly associated with self-rated workload differences (n = 27; |ρ| ≤ 0.26 for score differences and |ρ| ≤ 0.29 across all 16 comparisons; all 95% intervals included zero; exploratory). The models should therefore be read as task-versus-rest classifiers rather than graded workload estimators.

The rho bounds in this statement are rounded to two decimal places; the
largest absolute estimate in the saved table is 0.29364495 (0.294 to three
decimal places).
