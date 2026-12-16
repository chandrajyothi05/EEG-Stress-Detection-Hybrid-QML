# Experiment log

This log distinguishes historical saved results from new outputs generated
after this document. Dates and parameters are included only where evidenced
by source files, saved manifests, outputs, or the current session. `Unknown`
means the repository does not preserve that information.

## EXP-HIST-001 — Fixed-split VQC evaluation (existing; descriptive)

- **Date:** 2026-09-29, from output/manifest timestamps.
- **Research question:** How do saved VQC pipelines perform on the existing
  validation and test subject partitions?
- **Datasets/partitions:** STEW (18 validation and 22 test
  subject-condition units); EEGMAT (14 validation and 16 test units).
- **Models/configuration:** BiLSTM+VQC, MuLHiTA-v1+VQC,
  MuLHiTA-raw+VQC where artifacts are listed in the evaluation manifest.
- **Seeds:** Not recorded in the aggregate CSV/manifest.
- **Metrics/results:** See `eval_all_vqc_results.csv` and
  `EXPERIMENTAL_VALIDATION.md`; for example EEGMAT test accuracies are .500
  BiLSTM, .563 MuLHiTA-v1, .625 MuLHiTA-raw; STEW BiLSTM and MuLHiTA-v1 are
  1.000. ROC-AUC/PR-AUC are unavailable because only hard predictions were
  saved by the evaluation script.
- **Outputs/checkpoints:** `eval_all_vqc_results.csv`,
  `eval_manifest.txt`, root/checkpoints VQC state dicts, pooled features.
- **Interpretation/status:** Historical descriptive evaluation; not
  confirmatory. Small fixed test sets, test results previously viewed, no
  probability metrics, repeated development exposure, and perfect STEW
  scores limit inference.
- **Reproduction:** `python eval_all_vqc.py` is the script’s documented
  command, but it writes `eval_all_vqc_results.csv` and `eval_manifest.txt`
  in the repository root and would overwrite existing files. Do not rerun
  without first changing to an isolated copy or adding a safe output path.
  Exact historical invocation is unknown.

## EXP-HIST-002 — Seed-42 nested subject-CV (existing OOF)

- **Date:** Artifacts are present; exact run date/command is unknown.
- **Research question:** Compare three sequence architectures and VQC/MLP
  heads using held-out subjects drawn only from the original training split.
- **Datasets/partitions:** Five outer folds on the original training subjects:
  STEW 28, EEGMAT 21. Original fixed validation/test subjects excluded.
- **Models/configuration:** `bilstm_vqc`, `bilstm_mlp`, `mulhita_v1_vqc`,
  `mulhita_v1_mlp`, `mulhita_raw_vqc`, `mulhita_raw_mlp`; nested training
  without refit to outer-training subjects.
- **Seeds:** Base split seed 42; outer split KFold; inner split seed
  `42 + fold * 10007`; training seeds derived in `run_subject_cv.py`.
- **Metrics/results:** OOF accuracy / positive-class precision, recall, F1:
  - STEW: BiLSTM+VQC .768/.759/.786/.772; MuLHiTA-v1+VQC
    .750/.769/.714/.741; MuLHiTA-raw+VQC .857/.833/.893/.862.
  - EEGMAT: BiLSTM+VQC .690/.786/.524/.629; MuLHiTA-v1+VQC
    .667/.818/.429/.563; MuLHiTA-raw+VQC .595/.600/.571/.585.
  - Paired comparisons after Holm correction were not significant; direction
    differed by dataset.
- **Outputs/checkpoints:** `data/processed/subject_cv/{stew,eegmat}/seed_42/`,
  per-fold `audit_summary.json/.txt`, `checkpoints/`, and
  `out_of_fold_summary.json`.
- **Interpretation/status:** Completed historical OOF evaluation; descriptive
  for original training subjects. Not fixed-test performance. OOF records
  contain hard subject-condition predictions but no continuous scores.
- **Reproduction:** The code interface supports
  `python run_subject_cv.py --dataset all --seeds 42 --folds 1 2 3 4 5
  --output-dir <new-empty-directory>`. This command is a safe reproduction
  template, not confirmed to be the original invocation; training is
  expensive and must be separately approved.

## EXP-HIST-003 — Paired subject-level architecture tests

- **Date:** 2026-12-02 (analysis in prior session).
- **Research question:** Compare BiLSTM+VQC and MuLHiTA-v1+VQC against
  MuLHiTA-raw+VQC on paired subject-condition OOF predictions.
- **Datasets/partitions:** STEW 28 and EEGMAT 21 original training subjects.
- **Model/configuration:** Existing seed-42 OOF hard predictions. Subject
  endpoint is mean correctness over each subject’s two conditions; separate
  fully-correct subject McNemar endpoint.
- **Seeds:** Paired bootstrap 10,000 resamples with analysis seed 20261202;
  exact sign/McNemar tests; Holm across four comparisons per test family.
- **Metrics/results:** Mean paired accuracy differences (comparator minus
  raw): STEW BiLSTM −.0893 (95% CI [−.1964,.0179]), STEW MuLHiTA-v1
  −.1071 ([−.2147,0]); EEGMAT BiLSTM +.0952 ([−.0238,.2143]), EEGMAT
  MuLHiTA-v1 +.0714 ([−.0714,.2143]). All Holm-adjusted sign-test p-values
  >=.584 and all Holm-adjusted McNemar p-values >=.680; no significant
  difference.
- **Outputs:** `compare_oof_subjects.py`,
  `data/processed/subject_cv/paired_oof_comparison/paired_oof_comparison.json`,
  `paired_oof_subject_rows.csv`.
- **Interpretation/status:** Completed and inconclusive; results differ in
  direction across datasets. Subjects, not EEG windows, are the resampling
  units.
- **Reproduction:** `python compare_oof_subjects.py` (reads saved OOF
  summaries and writes only the analysis output directory).

## EXP-HIST-004 — Data integrity audit

- **Date:** 2026-12-02.
- **Question:** Verify fixed split disjointness, saved sequence subject
  membership, fold-level scaler fit IDs, labels, finite values, constant
  channels, and exact duplicate epochs.
- **Partitions:** Full datasets (STEW 48; EEGMAT 36); nested CV audit folds
  cover the original training subjects only.
- **Procedure/results:** No fixed-partition subject overlap; all saved windows
  matched their partition; all ten seed-42 fold audits recorded train-only
  scaler fit subjects; no non-finite raw values, constant-channel epochs, or
  exact duplicate epochs detected. EEGMAT has label imbalance and uneven
  label-0 epochs by subject; Subject31 has 79.
- **Output:** `data/processed/subject_cv/data_integrity_and_oof_report.md`.
- **Status/limitations:** Static audit completed; not an external source
  checksum or full signal-artifact diagnosis.
- **Reproduction:** No standalone audit script was saved; exact ad-hoc
  commands are not reproducible from the repository. Do not claim a
  deterministic rerun from this report alone.

## EXP-HIST-005 — Existing test-suite import failure

- **Date:** 2026-12-02.
- **Question:** Run leakage/CV and paired-analysis unit tests.
- **Environment:** System Python 3.13 and project `.venv` Python 3.13.
- **Command:** `python -m unittest discover -s tests -v`, followed by
  `.venv\Scripts\python.exe -m unittest discover -s tests -v`.
- **Results:** Paired-analysis tests passed; the existing subject-CV test
  module failed to import because Windows Application Control blocked SciPy
  or scikit-learn native extension DLLs (`_decomp_interpolative` /
  `_argkmin_classmode`).
- **Status:** Failed due to environment import restrictions, not a passing
  test suite. WSL is not installed; no Conda/Mamba executable was found.
- **Follow-up:** Stage 1 will retry in the current environment. If the DLL
  failure recurs, document it as unresolved and recommend an administrator-
  approved WSL/Conda environment; do not bypass application control.

## EXP-VAL1-001 — Inference-only OOF score replay (approved; pending)

- **Date:** 2026-12-03.
- **Research question:** Can saved fold checkpoints reproduce existing hard
  OOF predictions and produce valid continuous scores for ROC-AUC, PR-AUC,
  and within-subject task-vs-rest ranking?
- **Datasets/partitions:** STEW and EEGMAT original training subjects only,
  each subject scored only in its existing outer-validation fold. No fixed
  holdout evaluation.
- **Model/configuration:** Existing 11 saved checkpoints per fold for each
  dataset; evaluation mode; analytic PennyLane `default.qubit`; no model
  training. The score is mean class-1 probability across windows/sequences
  within a subject-condition; the hard prediction preserves existing
  majority-vote output.
- **Seeds/stopping:** No new training seeds or stopping. Deterministic
  inference, subject bootstrap analysis seed 20261202, 10,000 resamples.
- **Outputs:** Only after successful prediction matching, write new files
  under `data/processed/experiments/validation_v1/`; fail if the directory
  or target outputs already exist.
- **Metrics/statistical plan:** ROC-AUC, average precision/PR-AUC where valid;
  within-subject ranking accuracy (label-1 score > label-0 score) with
  subject-cluster bootstrap interval; verify predictions exactly match the
  existing OOF records.
- **Status:** Pending execution. No result is claimed.

## 2026-12-03 implementation/test updates

Append dated entries here after each Stage 1/2 command or code change. Record
both successes and failures with exact command, environment, and output path.

## EXP-VAL1-002 — score replay implementation and initial attempt

- **Date:** 2026-12-03.
- **Changes:** Added `score_existing_oof.py` and `oof_score_metrics.py` for
  inference-only score replay and subject-cluster confidence intervals.
  Added a no-pretrained-weight initialization option to
  `models/efficientnet_branch.py`; existing callers retain the default
  pretrained behavior. Replay strictly filters saved expected predictions
  to the current fold, resolves checkpoint paths relative to the repository,
  and uses the same partition names as the existing nested-CV runner.
- **Focused tests:** `.venv\Scripts\python.exe -m unittest discover -s
  tests -v` passed all 12 tests after correcting an erroneous expected
  ROC-AUC value in the new test. `.venv\Scripts\python.exe -m py_compile
  score_existing_oof.py oof_score_metrics.py models\efficientnet_branch.py
  tests\test_oof_score_metrics.py` passed.
- **First replay attempt:** `.venv\Scripts\python.exe score_existing_oof.py`
  loaded the PyTorch/model stack and began replay, then stopped at
  `KeyError: 'branch_sequences'` because the replay partition names did not
  match the existing runner. The partition-key bug was corrected; this first
  attempt produced no output directory and did not evaluate fixed holdout
  subjects or train models.
- **Status:** Corrected replay is currently being rerun. No AUC, PR-AUC, or
  score-based ranking result is available until the rerun completes and all
  replayed hard predictions match saved OOF records.

## EXP-VAL1-003 — validated score replay and paired subject AUC

- **Date:** 2026-12-03.
- **Replay command:** `.venv\Scripts\python.exe score_existing_oof.py`.
- **Result:** Completed successfully for seed-42 OOF only: STEW 28 subjects,
  EEGMAT 21 subjects, six models per dataset. Every replayed subject-condition
  hard label matched the corresponding saved OOF label; fold IDs, train-only
  scaler provenance, fixed-holdout exclusion, and complete training-subject
  fold coverage were verified. No training or fixed validation/test inference
  was performed.
- **Saved scores:** 588 subject-condition rows in
  `data/processed/experiments/validation_v1/oof_subject_condition_scores.csv`.
  The score is mean class-1 probability over sequences/windows for each
  subject-condition; majority-vote hard predictions were retained.
- **Overall score metrics:** Subject-cluster bootstrap ROC-AUC / average
  precision 95% CIs and the fixed-seed analytic VQC inference check are in
  `oof_score_metrics.json`. The full per-model values are tabulated in
  `EXPERIMENTAL_VALIDATION.md`.
- **Paired subject-AUC command:** `.venv\Scripts\python.exe
  report_subject_auc.py`. This reads the validated score CSV and saved OOF
  summaries, rechecks prediction/fold alignment, and does not import or run
  models. It produced 294 subject-model paired-AUC rows and dataset/model
  subject-bootstrap summaries:
  `oof_subject_paired_auc.csv` and
  `oof_subject_paired_auc_summary.json`. Each subject AUC is 1 when task
  score > rest score, .5 for a tie, and 0 when task score < rest score.
  Bootstrap: 10,000 resamples of subjects, with a fixed base seed and
  dataset/model-specific offsets.
- **Paired architecture comparison presentation:** Existing subject-level
  paired bootstrap and exact sign tests are now primary; McNemar is described
  as supplementary robustness only. Holm-adjusted sign-test p-values are
  .6797, .5840, .6797, and .6797. None is significant. Bootstrap intervals
  touching zero are not called near-significant. A .5 subject accuracy means
  exactly one condition was correct and the binary model predicted the same
  class for both condition labels.
- **Validation:** `.venv\Scripts\python.exe -m unittest discover -s tests -v`
  passed all 13 tests; `py_compile` passed for the replay, score metrics,
  EfficientNet branch, subject-AUC report, and score-metric tests.
- **Limitations:** One split seed and small training-subject samples (28 and
  21); subject paired AUC is a coarse two-score ranking endpoint. These are
  exploratory OOF estimates, not untouched fixed-holdout results, repeated
  CV, calibrated probability claims, or evidence of quantum advantage.
- **Status:** Completed. Stop here pending user review; no additional
  experiments are authorized by this entry.

## EXP-WELCH-001 — Welch LR/SVM baseline protocol (pre-run)

- **Date:** 2026-12-03.
- **Datasets/subjects:** STEW and EEGMAT; fixed training subjects only
  (28/21). The existing complete seed-42 outer and inner fold audit subject
  lists are read directly; no split is regenerated.
- **Input/preprocessing:** Saved 2-second, per-epoch/channel-normalized EEG
  epochs; only rows for original fixed-training subjects are transformed.
  Welch PSD uses one-second segments, 50% overlap, common 1-Hz frequency
  resolution, and bands Delta [1,4), Theta [4,8), Alpha [8,13), Beta [13,30),
  Gamma [30,40] Hz. Features are log10 integrated band power plus 1e-12.
- **Fitting/tuning:** Fold-local weighted `StandardScaler` and estimators fit
  only on inner-training epochs. Every subject-condition contributes unit
  total fitting weight. LR is L2 with C in {0.01, .1, 1, 10, 100}; SVM uses
  linear/RBF, the same C grid, and RBF gamma {scale, auto}. Select by
  inner-validation subject-condition hard accuracy; retain the selected
  inner-training fit for outer-validation scoring, matching the existing
  no-refit protocol.
- **Primary/statistical plan:** Hard accuracy from subject-condition
  majority-vote predictions; subject-cluster bootstrap 95% intervals.
  Global ROC-AUC and within-subject task-vs-rest AUC are exploratory
  secondary metrics with subject-cluster uncertainty; report within-AUC
  contributing subjects. Compare LR/SVM against all six saved deep OOF
  models using paired subject-accuracy bootstrap CIs and exact sign tests;
  Holm correction across 24 comparisons.
- **Output/guardrails:** `run_welch_baselines.py` writes only to the new
  `data/processed/experiments/welch_bandpower_v1/` directory and refuses to
  overwrite it. Existing deep results, checkpoint files, and fixed
  validation/test signals are not used as evaluation inputs or modified.
- **Status:** Pre-run protocol record. The run completed successfully; see
  EXP-WELCH-002 for its results and validation.

## EXP-WELCH-002 — Welch LR/SVM baseline results

- **Date:** 2026-12-03.
- **Command:** `.venv\Scripts\python.exe run_welch_baselines.py`.
- **Protocol/result scope:** Completed all five saved seed-42 folds on the
  original training subjects only (STEW 28; EEGMAT 21). The runner loaded and
  validated the existing outer/inner fold audit subject IDs; it did not
  create splits, score fixed validation/test subjects, train deep models, or
  modify deep-model results/checkpoints. The Welch feature/scaler/classifier
  and subject-condition weighting details are recorded in EXP-WELCH-001 and
  `EXPERIMENTAL_VALIDATION.md`.
- **Primary hard accuracy, 95% subject-cluster bootstrap CI:** STEW LR
  .6964 [.5893,.8036], SVM .8036 [.7143,.8929]; EEGMAT LR
  .6905 [.5952,.7857], SVM .6667 [.5714,.7619]. Each CI resamples subjects
  with both subject-condition records retained (10,000 resamples).
- **Secondary exploratory metrics:** Global ROC-AUC / within-subject AUC:
  STEW LR .8036/.8929, SVM .8355/.9286; EEGMAT LR  .7710/1.0000,
  SVM .7415/.9524. All 28 STEW and 21 EEGMAT subjects contributed to the
  within-subject metric. Subject-level accuracy distributions and the
  aggregate accuracy intervals are detailed in `EXPERIMENTAL_VALIDATION.md`;
  precision, recall, F1 and confusion matrices are descriptive aggregate
  metrics in the summary JSON.
- **Comparison to existing deep OOF results:** 24 paired subject comparisons
  (two baselines × six saved models × two datasets); exact two-sided sign
  tests with Holm correction. No adjusted p-value was below .9258. The
  smallest was STEW LR vs MuLHiTA-raw+VQC (raw p=.0386, Holm p=.9258);
  this does not meet the pre-specified .05 threshold. Existing deep results
  remain unchanged.
- **Outputs:** New files only under
  `data/processed/experiments/welch_bandpower_v1/`:
  `welch_baseline_summary.json`, `welch_fold_audit.json`,
  `welch_oof_subject_condition_predictions.csv`,
  `welch_subject_level_metrics.csv`, and
  `welch_paired_deep_comparisons.csv`.
- **Validation:** `.venv\Scripts\python.exe -m unittest discover -s tests -v`
  passed all 19 tests. `.venv\Scripts\python.exe -m py_compile
  run_welch_baselines.py preprocessing\welch_bandpower.py
  tests\test_welch_bandpower.py compare_oof_subjects.py
  preprocessing\subject_cv.py` passed. SHA-256 hashes for both fixed split
  files, both saved OOF summaries, the earlier score-replay CSV/JSON, and the
  historical fixed-evaluation CSV/manifest matched their pre-run values.
- **Warning/limitations:** The run completed with non-fatal scikit-learn
  `FutureWarning`s associated with the explicit SVC `probability` argument
  in the in-memory runner version; it did not use probability outputs.
  Current source omits the argument and uses continuous `decision_function`
  values. Global decision-score AUC is exploratory because scores come from
  fold-specific estimators. Features are powers of epochs that were already
  normalized per epoch/channel, and recording order remains confounded with
  condition.
- **Status:** Completed. Stop here pending user review; no additional
  experiment is authorized by this entry.

## EXP-WELCH-PERM-V2-META-001 — Permutation metadata and checkpoint safety

- **Date:** 2026-12-09.
- **Scope:** Source-only update to
  `run_welch_label_swap_permutations_v2.py` and
  `tests/test_welch_bandpower.py`; no experiment was run.
- **V2 behavior:** Preserved V1's shared `20261205`-derived seeds and
  sequential subject swap RNG stream. Every future permutation row records
  exact sorted swapped-subject IDs as a JSON-array string and records the
  existing LR/SVM candidate grids in a sidecar configuration.
- **Checkpoint safety:** Normal V2 runs write
  `welch_label_swap_config_v2.json` before resuming/appending checkpoints.
  Existing CSV checkpoints are rejected when no compatible sidecar exists,
  configuration fields differ, source hashes differ, or
  `swapped_subject_ids` is absent. No checkpoint is deleted or overwritten
  by this safety logic.
- **Future output:** `data/processed/experiments/welch_label_swap_permutation_v2_metadata_v1/`.
  This is separate from V1 baseline outputs and from the old smoke-test
  directory/results.
- **Validation:** No full permutation run is authorized or performed here.
  Run only `.venv\Scripts\python.exe -m unittest discover -s tests -p
  test_welch_bandpower.py -v` and the requested syntax check for the changed
  source and tests.
- **Limitations:** Existing legacy checkpoints without exact swapped-subject
  IDs cannot be upgraded in place; they must remain in their old directory
  and be excluded from future metadata-v1 runs unless independently
  regenerated under the compatible configuration.

## EXP-STEW-RATINGS-001 — Exploratory STEW ratings versus OOF scores

- **Date:** 2026-12-16.
- **Purpose:** Assess whether saved model scores track self-rated workload.
- **Dataset/sample:** STEW original training-subject OOF cohort only. The
  score files contain 28 training subjects; 27 had a matching rating.
  Subject 5 was the sole unrated subject within this OOF cohort.
- **Method:** For each model and subject, calculate task score minus rest
  score using the two condition scores from the same saved fold, then
  correlate this difference with test rating minus rest rating. Also
  correlate the task score alone with the test rating. Use Spearman
  correlations and 10,000 subject-cluster bootstrap resamples; model seeds
  are 20261202 plus the model's zero-based position in the fixed eight-model
  order. The analysis reads saved OOF scores and ratings only; it does not
  train models or access fixed validation/test subjects.
- **Results:** All 16 estimates use n=27. Every 95% bootstrap interval
  includes zero. Estimates are exploratory; no p-values or
  multiple-comparison claims are made.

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

- **Score-difference diagnostic:** Five-number summaries use the same 27
  rated subjects. For the six deep models, the 54 probabilities per model
  (two conditions per subject) contained one value <=0.05 and none >=0.95
  across all 324 values. These thresholds do not indicate widespread
  endpoint saturation; they do not establish why the correlations are weak.
  Welch outputs are decision scores, not probabilities.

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

- **Interpretation/limitations:** No statistically established association
  between model score differences and self-rated workload differences was
  observed. This exploratory analysis has low statistical power at n=27, and
  recording order is confounded with condition. Ratings represent perceived
  workload, not stress. Treat the models as binary rest-versus-task
  classifiers, not graded workload estimators.
- **Outputs:** `data/processed/experiments/stew_ratings_validity_v1/README.md`
  and `stew_ratings_vs_scores_v1.csv`.
- **Reproduction:** `python demo\analyze_stew_ratings_vs_scores.py --ratings
  "C:\Users\chand\STEW Dataset\STEW Dataset"`. This command reads the saved
  OOF score files and the `ratings.txt` in the supplied directory; it refuses
  to overwrite the output directory.
- **Run environment and input integrity:** Interpreter
  `C:\Users\chand\AppData\Local\Programs\Python\Python313\python.exe`
  (Python 3.13.15, 64-bit). NumPy 2.5.3, pandas 3.0.5 (installed, not imported
  by the analysis script), and SciPy 1.18.1. The external input
  `C:\Users\chand\STEW Dataset\STEW Dataset\ratings.txt` has SHA-256
  `00ACE7CCFDEE57AAF88C6E1153380ACF3064BEB6AAB20E2F52D274CD2991E420`.
