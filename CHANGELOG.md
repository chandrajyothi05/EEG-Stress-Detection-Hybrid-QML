# Changelog and development history

This file is append-only. It is reconstructed from the Git history available
at repository HEAD `a4cc3b6` (2026-09-30), current working-tree files, and
saved artifacts. Git history does not contain every uncommitted script or
experiment command, so unverified details are marked as unknown rather than
invented. No historical checkpoint or result has been rewritten for this
documentation.

## Reconstructed development history

| Date / stage | Commit | Files / areas changed | Change and rationale | Existing results affected / rerun |
|---|---|---|---|---|
| 2026-08-24 — environment and layout | `acb78d1`, `135cae4` | `.gitignore`, `requirements.txt`, repository data folders | Established Python dependencies and project/data layout. | No model results yet. |
| 2026-08-24 — EEGMAT signal intake | `dd517cc`, `9997413` | `preprocessing/load_eeg.py`, `preprocessing/filtering.py`, `preprocessing/segmentation.py`, `preprocessing/check_psd.py`; PSD/preview images | Added EDF loading, channel selection/filtering, fixed-length epoching, per-epoch normalization, and initial signal inspection. EEGMAT session 1 is mapped to 0 and session 2 to 1. | Changes to segmentation or filtering change derived datasets; downstream experiments need regeneration. |
| 2026-08-24 — subject split and loaders | `9996ce0`, `c98bf4b`, `578b055`, `20998b4` | `preprocessing/splitting.py`, `preprocessing/swt_features.py`, `preprocessing/load_split_data.py` | Introduced subject-grouped train/validation/test splitting and feature/data loading utilities. | Split changes invalidate comparisons; rerun dependent experiments. |
| 2026-08-27 — denoising and FASLT | `93a30e2`, `09668fa`, `3409a73`, `fca3f40`, `86b739f`, `b04b3d5`, `3ff1605`, `0d7f163` | `preprocessing/swt_denoise.py`, `preprocessing/swt_features.py`, `preprocessing/verify_denoised.py` (later moved to root), `preprocessing/test_faslt.py`, `preprocessing/extract_faslt_full.py`, `preprocessing/check_split_balance.py`, `verify_swt.py`, `faslt.py` | Added SWT denoising/FASLT extraction, verification, performance fixes, and split-balance checks. | Feature/denoising changes affect model input; rerun feature extraction and dependent models to claim results for changed preprocessing. |
| 2026-08-28 — ConvMixer baseline | `9bb8d76`, `fbf2167`, `aa62f34` | `preprocessing/faslt_dataset.py`, `models/convmixer.py`, `train_convmixer.py` | Added FASLT dataset interface and ConvMixer training/classification baseline. | Architecture/training changes require retraining for new results. |
| 2026-08-29 — feature and image preprocessing | `8becce4`, `c96af5d`, `3dbe4df`, `c962430`, `63f392b`, `495749a` | `subject14_check.py`, `preprocessing/azimuthal.py`, `preprocessing/log_normalize_faslt.py`, `preprocessing/standardize_faslt.py`, `preprocessing/verify_faslt.py`, `preprocessing/azimuthal_dataset.py`, `preprocessing/extract_azimuthal_full.py`, `models/efficientnet_branch.py` | Added log normalization, train-derived standardization, Welch-based azimuthal band-power/topographic features, dataset interface, and EfficientNet branch. Also evolved ConvMixer/FASLT handling. | Preprocessing/model changes affect inputs or fitted weights; rerun dependent experiments for comparable new claims. |
| 2026-08-29 to 2026-08-30 — EfficientNet training | `360845a`, `347dd86`, `e3e541d` | `train_efficientnet.py`, `check.py`, `preprocessing/verify_denoised.py` (rename recorded in history) | Added EfficientNet training and adjusted its training/freeze behavior to address overfitting. | Training recipe changes require retraining for new estimates. |
| 2026-08-31 — sequence fusion and first VQC | `b65025e` | `build_sequences.py`, `extract_branch_features.py`, `extract_pooled_features.py`, `models/bilstm_attention.py`, `models/feature_fusion.py`, `models/quantum_head.py`, `train_bilstm.py`, `train_efficientnet.py`, `train_vqc.py` | Added branch feature extraction, sequence windows, BiLSTM-attention fusion, feature fusion/reduction, and a PennyLane VQC head; adjusted EfficientNet/BiLSTM/VQC training after implementation issues. | Architecture and training changes require retraining; this is a distinct historical model generation. |
| 2026-09-30 — STEW, MuLHiTA, and evaluation expansion | `a4cc3b6` | STEW preprocessing and split files under `preprocessing/`; `build_*_stew.py`; `models/mulhita.py`, `models/mulhita_raw.py`, `models/quantum_head.py`, `models/feature_fusion.py`; STEW and MuLHiTA training scripts; `eval_all_vqc.py`, `eval_vqc_pooled_subject_level.py`, `evaluate_stew_test.py`; `run_captum_ig.py`; `label_shuffle_control_stew.py`; `run_multi_seed.py`; saved CSV/manifest and IG plots | Added the STEW dataset path, raw and feature-based MuLHiTA variants, VQC variants, pooled feature extraction, subject-level evaluations, IG visualizations, and an initial STEW label-shuffle control. Model/feature-fusion/quantum-head implementations were also revised. | New model/preprocessing code yields distinct experiments. Historical saved metrics are not interchangeable with later nested-CV results. |

## Current working-tree research/evaluation additions observed 2026-12-03

These files are untracked at the time of this documentation; their original
creation dates and complete change histories are not recoverable from Git.
They are preserved as-is.

| Stage | File | Observed change/purpose | Effect on existing results / rerun |
|---|---|---|---|
| Subject-wise nested CV | `run_subject_cv.py` | Adds seeded nested subject-wise folds, fold-local FASLT statistics, branch/sequence/head training, fold audit summaries, per-subject hard predictions, and aggregation. | Does not rewrite historical model checkpoints; running with its default output path can write into existing `data/processed/subject_cv` artifacts. Use a new output directory for any new training. |
| Leakage-aware utilities | `preprocessing/subject_cv.py` | Adds grouped fold/inner split logic, partition assertions, train-only channel statistics, subject-bounded windows, subject-level metrics, and cluster bootstrap. | New evaluation helpers; tests are in the untracked `tests/` tree. |
| Paired inference analysis | `compare_oof_subjects.py`, `tests/test_compare_oof_subjects.py` | Adds subject-alignment checks, paired subject bootstrap, exact sign and fully-correct-subject McNemar tests, Holm adjustment, and row-level output. | Reads saved OOF predictions; writes separate analysis artifacts. No model retraining. |
| Data integrity record | `data/processed/subject_cv/data_integrity_and_oof_report.md` | Records split, array, window, scaling, class-balance, and existing OOF checks. | Documentation only. |
| Workspace-local file | `check 2.py` | Present but not part of available committed history; purpose/change history not established in this audit. | Unknown. |

## 2026-12-03 — validation documentation and score-replay stage

| Date / stage | File | What changed | Why | Existing results affected | Rerun needed |
|---|---|---|---|---|---|
| 2026-12-03 — documentation baseline | `CHANGELOG.md` | Added this reconstructed development history and explicit unknown-history notes. | Preserve available history before new implementation. | No. | No. |
| 2026-12-03 — protocol baseline | `EXPERIMENTAL_VALIDATION.md` | Added existing dataset/model/split/evaluation facts, holdout caveats, and the proposed score-replay protocol. | Pre-specify the research estimands and keep CV distinct from fixed holdout. | No. | No. |
| 2026-12-03 — experiment ledger baseline | `EXPERIMENT_LOG.md` | Added records for existing saved experiments and known failed environment tests. | Separate existing evidence from new results and document provenance/limitations. | No. | No. |
| 2026-12-03 — Stage 1/2 implementation | Pending | No implementation changes have been made yet at the time these initial entries are written. | User approved documentation, environment investigation, tests, and inference-only replay; no training or other experiments. | None. | Pending. |

Append a dated row here for each subsequent code, environment, or experiment
change. Do not edit or replace earlier entries.

## 2026-12-03 — score replay implementation follow-up

| Date / stage | File | What changed | Why | Existing results affected | Rerun needed |
|---|---|---|---|---|---|
| 2026-12-03 — inference-only score utilities | `oof_score_metrics.py`, `score_existing_oof.py` | Added subject-condition probability aggregation, prediction-identity validation, ROC-AUC/average-precision and subject-cluster bootstrap metrics, plus fold-checkpoint replay with fail-closed output handling. Corrected replay to compare only the current fold's saved OOF subjects, resolve repository-relative checkpoint paths, reuse the loaded dataset class, accept analytic PennyLane shot metadata, and select the sequence partition keys used by the existing CV runner. | Add continuous-score metrics from existing predictions without training, new splits, or holdout evaluation. | Existing predictions/checkpoints were read only; no result files were overwritten. | Replay is still in progress; only after exact hard-prediction matching may score outputs be written. |
| 2026-12-03 — checkpoint loading | `models/efficientnet_branch.py` | Added a backward-compatible `pretrained=True` constructor option; checkpoint replay sets it to `False` before restoring the complete saved state dict. | Avoid downloading ImageNet weights during inference-only checkpoint restoration. Existing callers retain pretrained initialization by default. | No saved model was changed. | No retraining; score replay required. |
| 2026-12-03 — metric validation | `tests/test_oof_score_metrics.py` | Corrected the hand-computed continuous-score ROC-AUC expectation to 0.8125 and made the bootstrap-CI assertion check valid interval bounds rather than an incorrect exact endpoint. | Align test expectations with the actual pairwise ranking count and seeded bootstrap behavior. | No model results affected. | Focused suite passed after correction. |
| 2026-12-03 — paired score ordering | `oof_score_metrics.py`, `report_subject_auc.py`, `tests/test_oof_score_metrics.py` | Added per-subject two-condition ROC-AUC (task higher=1, tie=.5, rest higher=0), mean subject-bootstrap intervals, saved hard-prediction/fold alignment checks, and non-overwriting CSV/JSON reporting from the saved score file. | Provide a subject-level paired score-ranking endpoint without repeating model inference. | Reads only new validation-v1 score artifacts and existing OOF summaries/checkpoints; does not change model or prediction files. | No retraining or model inference; report generated from saved scores. |
| 2026-12-03 — review documentation | `EXPERIMENTAL_VALIDATION.md`, `EXPERIMENT_LOG.md` | Recorded successful score replay and paired-AUC results; updated statistical presentation to make paired bootstrap/sign primary and McNemar supplementary; documented zero-touching intervals and the interpretation of 0.5 subject accuracy. | Preserve approved interpretation and distinguish exploratory OOF results from holdout claims. | Documentation only. | No. |

### Completed Stage 2 status (2026-12-03)

The initial replay bug recorded above was corrected; the inference-only replay
then completed and all hard predictions matched. Continuous scores, model
metrics, and paired subject-AUC reports are stored in the separate
`data/processed/experiments/validation_v1/` directory. See
`EXPERIMENT_LOG.md` for exact commands, outputs, validation, and limitations.

## 2026-12-03 — Welch band-power LR/SVM baseline

| Stage | Files / outputs | What changed | Validation and result impact |
|---|---|---|---|
| Welch feature extraction | `preprocessing/welch_bandpower.py`, `tests/test_welch_bandpower.py` | Added consistent Welch band-power extraction for the five documented bands, selected-epoch extraction, subject-condition weights, and epoch-to-subject-condition prediction aggregation. | Focused tests cover band mapping, Nyquist validation, weighted fit behavior, and aggregation. |
| Saved-fold baseline runner | `run_welch_baselines.py` | Added LR and linear/RBF SVM tuning/evaluation using the existing seed-42 nested subject-fold audit IDs, fold-local scaling, subject-condition weighting, OOF predictions, cluster-bootstrap uncertainty, and paired comparisons against six existing deep models. | Ran only on original training subjects; no fixed holdout scoring or deep-model retraining. Existing result and checkpoint files were read-only. |
| Paired bootstrap support | `compare_oof_subjects.py` | Added an explicit resample-count argument to the existing paired bootstrap helper while preserving its prior default. | Used for baseline-versus-deep paired subject comparisons and Holm correction. |
| Results and protocol | `EXPERIMENTAL_VALIDATION.md`, `EXPERIMENT_LOG.md` | Recorded the sequential recording-order confound, completed Welch results, uncertainty, paired tests, exact command, warnings, and limitations. Corrected the weighting description to match subject-condition weights (not a classifier `class_weight`). | All paired comparisons were non-significant after Holm correction across 24 tests; details remain in the new experiment output directory. |
| Changelog | `CHANGELOG.md` | Recorded this approved baseline implementation and run. | Append-only; no historical model results were rewritten. |
### Demo compatibility

- Added a backward-compatible `pretrained` parameter to `EfficientNetBranch`.
- Default `pretrained=True` preserves existing research behaviour.
- Demo inference uses `pretrained=False` to avoid loading ImageNet weights.
- Existing research call sites remain unchanged.
- STEW12 and STEW35 demo parity tests passed.
## 2026-12-09 — V2 permutation checkpoint metadata

| Stage | Files / outputs | What changed | Validation and result impact |
|---|---|---|---|
| V2 reproducibility metadata | `run_welch_label_swap_permutations_v2.py` | Added exact swapped-subject IDs serialized as sorted JSON arrays, LR/SVM candidate-grid metadata, source-code hashes, protocol versioning, and an experiment configuration sidecar. Existing shuffle and nested-CV logic remains unchanged. | Improves replay and auditability; no existing output or checkpoint was modified. |
| Checkpoint compatibility | `run_welch_label_swap_permutations_v2.py` | Added a fail-closed resume gate comparing the existing configuration sidecar and checkpoint header with the requested configuration. Missing or mismatched configuration, grid, seed, protocol, code hash, or legacy missing-ID metadata is rejected rather than mixed. | Protects future resumed runs; does not rewrite or delete any existing checkpoint. |
| Future output location | `run_welch_label_swap_permutations_v2.py` | Changed the default future-run directory to `data/processed/experiments/welch_label_swap_permutation_v2_metadata_v1/`. | Separates metadata-v1 runs from historical V1/V2 smoke-test outputs. |
| Focused tests | `tests/test_welch_bandpower.py` | Added swapped-ID serialization, deterministic swap-sequence replay, exact grid, and checkpoint compatibility tests. | Syntax/unit tests required; no permutation experiment or fixed holdout evaluation was run. |
| Documentation | `CHANGELOG.md`, `EXPERIMENTAL_VALIDATION.md`, `EXPERIMENT_LOG.md` | Records this metadata and resume-safety change and explicitly distinguishes it from old smoke-test runs. | No historical smoke-test metrics or files are reclassified or overwritten. |

## 2026-12-16 — Exploratory STEW ratings versus OOF scores

Analyzed existing STEW training-subject OOF scores from six deep models and
two Welch baselines against `ratings.txt`. For each of the 27 rated subjects,
score difference is task minus rest from the same saved fold; rating
difference is test minus rest. A second measure correlates task score with
test rating. Spearman correlations use 10,000 subject-cluster bootstrap
resamples, with seeds 20261202 through 20261209. No models were trained and
fixed validation/test subjects were not accessed.

| Model | Score difference vs rating difference, rho [95% CI] | Task score vs test rating, rho [95% CI] |
|---|---:|---:|
| bilstm_mlp | 0.261 [-0.146, 0.611] | 0.294 [-0.062, 0.580] |
| bilstm_vqc | 0.232 [-0.164, 0.606] | 0.291 [-0.095, 0.607] |
| mulhita_raw_mlp | -0.026 [-0.399, 0.334] | -0.238 [-0.623, 0.191] |
| mulhita_raw_vqc | -0.037 [-0.403, 0.328] | -0.132 [-0.543, 0.307] |
| mulhita_v1_mlp | 0.252 [-0.170, 0.613] | 0.171 [-0.191, 0.476] |
| mulhita_v1_vqc | 0.141 [-0.255, 0.517] | 0.194 [-0.151, 0.505] |
| logistic_regression | 0.171 [-0.239, 0.538] | 0.277 [-0.118, 0.621] |
| svm | 0.221 [-0.235, 0.617] | 0.288 [-0.120, 0.633] |

Every interval includes zero; results are exploratory, with low statistical
power (n=27), and make no multiple-comparison claims. Recording order is
confounded with condition. Ratings indicate perceived workload, not stress;
interpret these systems as binary rest-versus-task classifiers, not graded
workload estimators.

The optional score-distribution diagnostic used the same rated subjects:

| Model | Min | Q1 | Median | Q3 | Max |
|---|---:|---:|---:|---:|---:|
| bilstm_mlp | -0.0744 | 0.2006 | 0.2938 | 0.4752 | 0.6902 |
| bilstm_vqc | -0.0243 | 0.0651 | 0.1257 | 0.2308 | 0.4133 |
| mulhita_raw_mlp | -0.0665 | 0.1407 | 0.3059 | 0.3497 | 0.6061 |
| mulhita_raw_vqc | -0.0888 | 0.0975 | 0.2382 | 0.3036 | 0.5689 |
| mulhita_v1_mlp | -0.0232 | 0.1803 | 0.2638 | 0.4110 | 0.6226 |
| mulhita_v1_vqc | -0.0186 | 0.0538 | 0.1072 | 0.1681 | 0.3036 |
| logistic_regression | -0.1144 | 0.0824 | 0.3993 | 0.7797 | 1.8004 |
| svm | -0.0625 | 0.3804 | 0.5968 | 0.9502 | 1.8668 |

At probability cutoffs <=0.05 and >=0.95, 1 of 324 deep-model probabilities
was near zero and none were near one; Welch decision scores are not
probabilities. The saved results are under
`data/processed/experiments/stew_ratings_validity_v1/`. No prior scores,
checkpoints, or datasets were modified.
