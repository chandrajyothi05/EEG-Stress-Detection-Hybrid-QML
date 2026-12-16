"""Static, source-tagged research content for the dashboard."""

OVERVIEW = (
    {
        "heading": "Research question",
        "text": (
            "This project evaluates classification of recorded rest/low-workload "
            "versus task/high-workload conditions as a workload proxy. It does "
            "not diagnose clinical stress."
        ),
        "source": "EXPERIMENTAL_VALIDATION.md",
    },
    {
        "heading": "Approach",
        "text": (
            "The research pipeline combines FASLT/ConvMixer and azimuthal/"
            "EfficientNet features, then sequence models and either a VQC or "
            "classical MLP head."
        ),
        "source": "EXPERIMENTAL_VALIDATION.md; models/feature_fusion.py; models/quantum_head.py",
    },
    {
        "heading": "Evidence shown here",
        "text": (
            "Primary comparisons use saved nested subject-wise out-of-fold "
            "results on original training subjects. Historical fixed-partition "
            "results are not presented as fresh confirmatory evidence."
        ),
        "source": "EXPERIMENTAL_VALIDATION.md; EXPERIMENT_LOG.md",
    },
    {
        "heading": "Demo scope",
        "text": (
            "The frozen demo inference path is for STEW. EEGMAT preprocessing "
            "and research results are documented, but EEGMAT inference support "
            "in the demo backend is not verified."
        ),
        "source": "demo/inference/pipeline.py; DEMO_SPEC.md",
    },
)

METHODOLOGY = (
    {
        "heading": "Subject-wise nested cross-validation",
        "text": (
            "The saved evaluation uses split seed 42 and five outer folds, "
            "with 28 STEW and 21 EEGMAT original training subjects. Fixed "
            "validation and test subjects are excluded from these OOF results."
        ),
        "source": (
            "data/processed/subject_cv/stew/seed_42/out_of_fold_summary.json; "
            "data/processed/subject_cv/eegmat/seed_42/out_of_fold_summary.json; "
            "EXPERIMENTAL_VALIDATION.md"
        ),
    },
    {
        "heading": "Leakage controls",
        "text": (
            "Subjects, not epochs or windows, define the folds. Learned "
            "preprocessing is fit on training subjects only; outer-fold "
            "subjects are scored once and are not used for checkpoint selection."
        ),
        "source": "EXPERIMENTAL_VALIDATION.md; EXPERIMENT_LOG.md",
    },
    {
        "heading": "Primary metric and uncertainty",
        "text": (
            "Hard predictions are aggregated by subject-condition. Accuracy "
            "intervals in the saved OOF summaries use a percentile bootstrap "
            "that resamples subject clusters; both condition records remain "
            "together. Precision, recall, and F1 are point estimates in the "
            "displayed OOF table."
        ),
        "source": (
            "data/processed/subject_cv/stew/seed_42/out_of_fold_summary.json; "
            "data/processed/subject_cv/eegmat/seed_42/out_of_fold_summary.json; "
            "EXPERIMENTAL_VALIDATION.md"
        ),
    },
    {
        "heading": "Continuous score replay",
        "text": (
            "Saved fold checkpoints were replayed in inference mode; hard "
            "predictions matched the saved OOF labels. Score-based AUC "
            "summaries are secondary ranking measures, not calibrated "
            "probabilities or the primary endpoint."
        ),
        "source": (
            "data/processed/experiments/validation_v1/oof_score_metrics.json; "
            "data/processed/experiments/validation_v1/oof_subject_paired_auc_summary.json; "
            "EXPERIMENT_LOG.md"
        ),
    },
    {
        "heading": "Classical Welch baseline",
        "text": (
            "Logistic Regression and SVM use log integrated Welch band power "
            "for Delta, Theta, Alpha, Beta, and Gamma. Candidate selection "
            "uses inner validation; scalers and estimators are fit on "
            "inner-training subjects only."
        ),
        "source": (
            "data/processed/experiments/welch_bandpower_v1/welch_baseline_summary.json; "
            "EXPERIMENTAL_VALIDATION.md"
        ),
    },
    {
        "heading": "VQC and MLP comparison",
        "text": (
            "The saved pooled-head bootstrap averages per-subject differences "
            "across the three sequence architectures and both datasets. It is "
            "not a parameter-matched head experiment; do not interpret it as "
            "evidence of a quantum advantage."
        ),
        "source": (
            "data/processed/subject_cv/pooled_head_bootstrap_results.json; "
            "EXPERIMENTAL_VALIDATION.md"
        ),
    },
    {
        "heading": "Label-swap record status",
        "text": (
            "Archived smoke outputs have inconsistent provenance: one summary "
            "reports 10 valid permutations, while another sidecar requests "
            "1,000 and its summary reports 1,000 valid permutations. The "
            "experiment log warns that old smoke outputs are not evidence of "
            "a complete 1,000-permutation run. These estimates are withheld "
            "from the results page pending reconciliation."
        ),
        "source": (
            "data/processed/experiments/welch_label_swap_v2_smoke_test/"
            "welch_label_swap_summary_v2.csv; "
            "data/processed/experiments/welch_label_swap_v2_metadata_smoke/"
            "welch_label_swap_config_v2.json; "
            "data/processed/experiments/welch_label_swap_v2_metadata_smoke/"
            "welch_label_swap_summary_v2.csv; EXPERIMENT_LOG.md; "
            "EXPERIMENTAL_VALIDATION.md"
        ),
    },
)

DATASET_FACTS = (
    {
        "dataset": "STEW",
        "total_subjects": 48,
        "training_subjects": 28,
        "validation_subjects": 9,
        "test_subjects": 11,
        "configured_channels": 14,
        "configured_sampling_rate_hz": 128,
        "label_mapping": "lo = rest/low workload (0); hi = task/high workload (1)",
        "note": "The loader assigns a 14-channel order; its source comment flags external channel-order verification.",
        "source": (
            "EXPERIMENTAL_VALIDATION.md; preprocessing/load_stew.py"
        ),
    },
    {
        "dataset": "EEGMAT",
        "total_subjects": 36,
        "training_subjects": 21,
        "validation_subjects": 7,
        "test_subjects": 8,
        "configured_channels": 19,
        "configured_sampling_rate_hz": 500,
        "label_mapping": "Session 1/background = rest (0); session 2/arithmetic = task (1)",
        "note": (
            "The 19 channel names and 500 Hz processing rate are script "
            "configurations. The EDF loader reads header values and does not "
            "enforce them; its documentation describes 23 raw channels."
        ),
        "source": (
            "EXPERIMENTAL_VALIDATION.md; preprocessing/load_eeg.py; "
            "preprocessing/azimuthal.py; models/convmixer.py"
        ),
    },
)

DATASET_METHODS = (
    {
        "text": (
            "Both pipelines use 2-second epochs with 1-second overlap and "
            "per-epoch, per-channel time-axis normalization. STEW uses SWT "
            "db4 at level 3; EEGMAT uses db4 at level 4."
        ),
        "source": (
            "EXPERIMENTAL_VALIDATION.md; preprocessing/segmentation.py; "
            "preprocessing/swt_denoise_stew.py; preprocessing/swt_denoise.py"
        ),
    },
    {
        "text": (
            "The fixed validation/test partitions are historical and have "
            "already been viewed during development; they are not used for "
            "the nested-CV model comparisons."
        ),
        "source": "EXPERIMENTAL_VALIDATION.md; EXPERIMENT_LOG.md",
    },
)

OOF_RESULTS = (
    {
        "dataset": "STEW",
        "model": "BiLSTM + MLP",
        "subjects": 28,
        "subject_condition_records": 56,
        "accuracy": 0.7857,
        "accuracy_ci_95": "[0.6964, 0.8750]",
        "precision": 0.8333,
        "recall": 0.7143,
        "f1": 0.7692,
        "source": "data/processed/subject_cv/stew/seed_42/out_of_fold_summary.json",
    },
    {
        "dataset": "STEW",
        "model": "BiLSTM + VQC",
        "subjects": 28,
        "subject_condition_records": 56,
        "accuracy": 0.7679,
        "accuracy_ci_95": "[0.6786, 0.8571]",
        "precision": 0.7586,
        "recall": 0.7857,
        "f1": 0.7719,
        "source": "data/processed/subject_cv/stew/seed_42/out_of_fold_summary.json",
    },
    {
        "dataset": "STEW",
        "model": "MuLHiTA-raw + MLP",
        "subjects": 28,
        "subject_condition_records": 56,
        "accuracy": 0.8393,
        "accuracy_ci_95": "[0.7500, 0.9286]",
        "precision": 0.8065,
        "recall": 0.8929,
        "f1": 0.8475,
        "source": "data/processed/subject_cv/stew/seed_42/out_of_fold_summary.json",
    },
    {
        "dataset": "STEW",
        "model": "MuLHiTA-raw + VQC",
        "subjects": 28,
        "subject_condition_records": 56,
        "accuracy": 0.8571,
        "accuracy_ci_95": "[0.7679, 0.9286]",
        "precision": 0.8333,
        "recall": 0.8929,
        "f1": 0.8621,
        "source": "data/processed/subject_cv/stew/seed_42/out_of_fold_summary.json",
    },
    {
        "dataset": "STEW",
        "model": "MuLHiTA-v1 + MLP",
        "subjects": 28,
        "subject_condition_records": 56,
        "accuracy": 0.7679,
        "accuracy_ci_95": "[0.6786, 0.8571]",
        "precision": 0.8000,
        "recall": 0.7143,
        "f1": 0.7547,
        "source": "data/processed/subject_cv/stew/seed_42/out_of_fold_summary.json",
    },
    {
        "dataset": "STEW",
        "model": "MuLHiTA-v1 + VQC",
        "subjects": 28,
        "subject_condition_records": 56,
        "accuracy": 0.7500,
        "accuracy_ci_95": "[0.6607, 0.8393]",
        "precision": 0.7692,
        "recall": 0.7143,
        "f1": 0.7407,
        "source": "data/processed/subject_cv/stew/seed_42/out_of_fold_summary.json",
    },
    {
        "dataset": "EEGMAT",
        "model": "BiLSTM + MLP",
        "subjects": 21,
        "subject_condition_records": 42,
        "accuracy": 0.6190,
        "accuracy_ci_95": "[0.5476, 0.7143]",
        "precision": 0.7778,
        "recall": 0.3333,
        "f1": 0.4667,
        "source": "data/processed/subject_cv/eegmat/seed_42/out_of_fold_summary.json",
    },
    {
        "dataset": "EEGMAT",
        "model": "BiLSTM + VQC",
        "subjects": 21,
        "subject_condition_records": 42,
        "accuracy": 0.6905,
        "accuracy_ci_95": "[0.5952, 0.7857]",
        "precision": 0.7857,
        "recall": 0.5238,
        "f1": 0.6286,
        "source": "data/processed/subject_cv/eegmat/seed_42/out_of_fold_summary.json",
    },
    {
        "dataset": "EEGMAT",
        "model": "MuLHiTA-raw + MLP",
        "subjects": 21,
        "subject_condition_records": 42,
        "accuracy": 0.6190,
        "accuracy_ci_95": "[0.5000, 0.7381]",
        "precision": 0.6190,
        "recall": 0.6190,
        "f1": 0.6190,
        "source": "data/processed/subject_cv/eegmat/seed_42/out_of_fold_summary.json",
    },
    {
        "dataset": "EEGMAT",
        "model": "MuLHiTA-raw + VQC",
        "subjects": 21,
        "subject_condition_records": 42,
        "accuracy": 0.5952,
        "accuracy_ci_95": "[0.5000, 0.7143]",
        "precision": 0.6000,
        "recall": 0.5714,
        "f1": 0.5854,
        "source": "data/processed/subject_cv/eegmat/seed_42/out_of_fold_summary.json",
    },
    {
        "dataset": "EEGMAT",
        "model": "MuLHiTA-v1 + MLP",
        "subjects": 21,
        "subject_condition_records": 42,
        "accuracy": 0.6905,
        "accuracy_ci_95": "[0.5952, 0.7857]",
        "precision": 0.9000,
        "recall": 0.4286,
        "f1": 0.5806,
        "source": "data/processed/subject_cv/eegmat/seed_42/out_of_fold_summary.json",
    },
    {
        "dataset": "EEGMAT",
        "model": "MuLHiTA-v1 + VQC",
        "subjects": 21,
        "subject_condition_records": 42,
        "accuracy": 0.6667,
        "accuracy_ci_95": "[0.5476, 0.7857]",
        "precision": 0.8182,
        "recall": 0.4286,
        "f1": 0.5625,
        "source": "data/processed/subject_cv/eegmat/seed_42/out_of_fold_summary.json",
    },
)

OOF_SCORE_RESULTS = (
    {
        "dataset": "STEW",
        "model": "BiLSTM + MLP",
        "roc_auc_95_ci": "0.8495 [0.7679, 0.9337]",
        "pr_auc_95_ci": "0.8939 [0.8334, 0.9530]",
        "within_subject_auc_95_ci": "0.9286 [0.8214, 1.0000]",
        "source": (
            "data/processed/experiments/validation_v1/oof_score_metrics.json; "
            "data/processed/experiments/validation_v1/oof_subject_paired_auc_summary.json"
        ),
    },
    {
        "dataset": "STEW",
        "model": "BiLSTM + VQC",
        "roc_auc_95_ci": "0.8686 [0.7870, 0.9439]",
        "pr_auc_95_ci": "0.8930 [0.8314, 0.9521]",
        "within_subject_auc_95_ci": "0.9643 [0.8929, 1.0000]",
        "source": (
            "data/processed/experiments/validation_v1/oof_score_metrics.json; "
            "data/processed/experiments/validation_v1/oof_subject_paired_auc_summary.json"
        ),
    },
    {
        "dataset": "STEW",
        "model": "MuLHiTA-raw + MLP",
        "roc_auc_95_ci": "0.9349 [0.8661, 0.9809]",
        "pr_auc_95_ci": "0.9388 [0.8750, 0.9829]",
        "within_subject_auc_95_ci": "0.9286 [0.8214, 1.0000]",
        "source": (
            "data/processed/experiments/validation_v1/oof_score_metrics.json; "
            "data/processed/experiments/validation_v1/oof_subject_paired_auc_summary.json"
        ),
    },
    {
        "dataset": "STEW",
        "model": "MuLHiTA-raw + VQC",
        "roc_auc_95_ci": "0.9158 [0.8393, 0.9770]",
        "pr_auc_95_ci": "0.8902 [0.7758, 0.9796]",
        "within_subject_auc_95_ci": "0.9643 [0.8929, 1.0000]",
        "source": (
            "data/processed/experiments/validation_v1/oof_score_metrics.json; "
            "data/processed/experiments/validation_v1/oof_subject_paired_auc_summary.json"
        ),
    },
    {
        "dataset": "STEW",
        "model": "MuLHiTA-v1 + MLP",
        "roc_auc_95_ci": "0.8712 [0.7921, 0.9439]",
        "pr_auc_95_ci": "0.9012 [0.8407, 0.9565]",
        "within_subject_auc_95_ci": "0.9286 [0.8214, 1.0000]",
        "source": (
            "data/processed/experiments/validation_v1/oof_score_metrics.json; "
            "data/processed/experiments/validation_v1/oof_subject_paired_auc_summary.json"
        ),
    },
    {
        "dataset": "STEW",
        "model": "MuLHiTA-v1 + VQC",
        "roc_auc_95_ci": "0.8138 [0.7245, 0.9069]",
        "pr_auc_95_ci": "0.8697 [0.8031, 0.9358]",
        "within_subject_auc_95_ci": "0.8929 [0.7848, 1.0000]",
        "source": (
            "data/processed/experiments/validation_v1/oof_score_metrics.json; "
            "data/processed/experiments/validation_v1/oof_subject_paired_auc_summary.json"
        ),
    },
    {
        "dataset": "EEGMAT",
        "model": "BiLSTM + MLP",
        "roc_auc_95_ci": "0.7483 [0.6780, 0.8526]",
        "pr_auc_95_ci": "0.7940 [0.7340, 0.8830]",
        "within_subject_auc_95_ci": "1.0000 [1.0000, 1.0000]",
        "source": (
            "data/processed/experiments/validation_v1/oof_score_metrics.json; "
            "data/processed/experiments/validation_v1/oof_subject_paired_auc_summary.json"
        ),
    },
    {
        "dataset": "EEGMAT",
        "model": "BiLSTM + VQC",
        "roc_auc_95_ci": "0.7438 [0.6531, 0.8458]",
        "pr_auc_95_ci": "0.7809 [0.7071, 0.8777]",
        "within_subject_auc_95_ci": "0.8571 [0.7143, 1.0000]",
        "source": (
            "data/processed/experiments/validation_v1/oof_score_metrics.json; "
            "data/processed/experiments/validation_v1/oof_subject_paired_auc_summary.json"
        ),
    },
    {
        "dataset": "EEGMAT",
        "model": "MuLHiTA-raw + MLP",
        "roc_auc_95_ci": "0.6054 [0.4875, 0.7438]",
        "pr_auc_95_ci": "0.5775 [0.5022, 0.7532]",
        "within_subject_auc_95_ci": "0.7619 [0.5714, 0.9524]",
        "source": (
            "data/processed/experiments/validation_v1/oof_score_metrics.json; "
            "data/processed/experiments/validation_v1/oof_subject_paired_auc_summary.json"
        ),
    },
    {
        "dataset": "EEGMAT",
        "model": "MuLHiTA-raw + VQC",
        "roc_auc_95_ci": "0.5986 [0.4875, 0.7256]",
        "pr_auc_95_ci": "0.5724 [0.5072, 0.7389]",
        "within_subject_auc_95_ci": "0.6667 [0.4762, 0.8571]",
        "source": (
            "data/processed/experiments/validation_v1/oof_score_metrics.json; "
            "data/processed/experiments/validation_v1/oof_subject_paired_auc_summary.json"
        ),
    },
    {
        "dataset": "EEGMAT",
        "model": "MuLHiTA-v1 + MLP",
        "roc_auc_95_ci": "0.8027 [0.7324, 0.8980]",
        "pr_auc_95_ci": "0.8263 [0.7660, 0.9151]",
        "within_subject_auc_95_ci": "1.0000 [1.0000, 1.0000]",
        "source": (
            "data/processed/experiments/validation_v1/oof_score_metrics.json; "
            "data/processed/experiments/validation_v1/oof_subject_paired_auc_summary.json"
        ),
    },
    {
        "dataset": "EEGMAT",
        "model": "MuLHiTA-v1 + VQC",
        "roc_auc_95_ci": "0.7800 [0.6939, 0.8889]",
        "pr_auc_95_ci": "0.8222 [0.7298, 0.9148]",
        "within_subject_auc_95_ci": "0.9524 [0.8571, 1.0000]",
        "source": (
            "data/processed/experiments/validation_v1/oof_score_metrics.json; "
            "data/processed/experiments/validation_v1/oof_subject_paired_auc_summary.json"
        ),
    },
)

WELCH_RESULTS = (
    {
        "dataset": "STEW",
        "model": "Logistic Regression",
        "accuracy": 0.6964,
        "accuracy_ci_95": "[0.5893, 0.8036]",
        "balanced_accuracy": 0.6964,
        "precision": 0.7037,
        "recall": 0.6786,
        "f1": 0.6909,
        "source": (
            "data/processed/experiments/welch_bandpower_v1/welch_baseline_summary.json; "
            "EXPERIMENTAL_VALIDATION.md"
        ),
    },
    {
        "dataset": "STEW",
        "model": "SVM",
        "accuracy": 0.8036,
        "accuracy_ci_95": "[0.7143, 0.8929]",
        "balanced_accuracy": 0.8036,
        "precision": 0.8148,
        "recall": 0.7857,
        "f1": 0.8000,
        "source": (
            "data/processed/experiments/welch_bandpower_v1/welch_baseline_summary.json; "
            "EXPERIMENTAL_VALIDATION.md"
        ),
    },
    {
        "dataset": "EEGMAT",
        "model": "Logistic Regression",
        "accuracy": 0.6905,
        "accuracy_ci_95": "[0.5952, 0.7857]",
        "balanced_accuracy": 0.6905,
        "precision": 0.7000,
        "recall": 0.6667,
        "f1": 0.6829,
        "source": (
            "data/processed/experiments/welch_bandpower_v1/welch_baseline_summary.json; "
            "EXPERIMENTAL_VALIDATION.md"
        ),
    },
    {
        "dataset": "EEGMAT",
        "model": "SVM",
        "accuracy": 0.6667,
        "accuracy_ci_95": "[0.5714, 0.7619]",
        "balanced_accuracy": 0.6667,
        "precision": 0.6667,
        "recall": 0.6667,
        "f1": 0.6667,
        "source": (
            "data/processed/experiments/welch_bandpower_v1/welch_baseline_summary.json; "
            "EXPERIMENTAL_VALIDATION.md"
        ),
    },
)

RESULT_NOTES = (
    {
        "key": "disclaimer",
        "text": (
            "The results describe rest vs task load (workload proxy); they "
            "are not clinical stress detection."
        ),
        "source": "EXPERIMENTAL_VALIDATION.md; DEMO_SPEC.md",
    },
    {
        "key": "oof",
        "text": (
            "Accuracy intervals are subject-cluster bootstrap intervals. "
            "Precision, recall, and F1 are point estimates in this table; "
            "no intervals for those metrics are shown."
        ),
        "source": (
            "data/processed/subject_cv/stew/seed_42/out_of_fold_summary.json; "
            "data/processed/subject_cv/eegmat/seed_42/out_of_fold_summary.json"
        ),
    },
    {
        "key": "score",
        "text": (
            "Score-based metrics are exploratory ranking measures. They do "
            "not replace hard accuracy or imply calibrated probabilities."
        ),
        "source": (
            "data/processed/experiments/validation_v1/oof_score_metrics.json; "
            "EXPERIMENTAL_VALIDATION.md"
        ),
    },
    {
        "key": "paired",
        "text": (
            "Differences are model A minus MuLHiTA-raw + VQC; subjects are "
            "the paired units. The corrected tests do not establish a "
            "consistent architecture improvement."
        ),
        "source": (
            "data/processed/subject_cv/paired_oof_comparison/paired_oof_comparison.json; "
            "EXPERIMENTAL_VALIDATION.md"
        ),
    },
    {
        "key": "historical",
        "text": (
            "The saved hard-label evaluation CSV is not plotted as primary "
            "evidence: these fixed-partition results were already viewed "
            "during development and have no confidence intervals or saved "
            "continuous probabilities."
        ),
        "source": "eval_all_vqc_results.csv; EXPERIMENTAL_VALIDATION.md",
    },
)

PAIRED_ARCHITECTURE_RESULTS = (
    {
        "dataset": "STEW",
        "comparison": "BiLSTM + VQC vs MuLHiTA-raw + VQC",
        "mean_accuracy_difference": -0.0893,
        "ci_95": "[-0.1964, 0.0179]",
        "wins_losses_ties": "3 / 8 / 17",
        "sign_test_p": 0.2266,
        "holm_adjusted_p": 0.6797,
        "cohens_dz": -0.292,
        "source": (
            "data/processed/subject_cv/paired_oof_comparison/paired_oof_comparison.json; "
            "EXPERIMENTAL_VALIDATION.md"
        ),
    },
    {
        "dataset": "STEW",
        "comparison": "MuLHiTA-v1 + VQC vs MuLHiTA-raw + VQC",
        "mean_accuracy_difference": -0.1071,
        "ci_95": "[-0.2147, 0.0000]",
        "wins_losses_ties": "3 / 9 / 16",
        "sign_test_p": 0.1460,
        "holm_adjusted_p": 0.5840,
        "cohens_dz": -0.340,
        "source": (
            "data/processed/subject_cv/paired_oof_comparison/paired_oof_comparison.json; "
            "EXPERIMENTAL_VALIDATION.md"
        ),
    },
    {
        "dataset": "EEGMAT",
        "comparison": "BiLSTM + VQC vs MuLHiTA-raw + VQC",
        "mean_accuracy_difference": 0.0952,
        "ci_95": "[-0.0238, 0.2143]",
        "wins_losses_ties": "6 / 2 / 13",
        "sign_test_p": 0.2891,
        "holm_adjusted_p": 0.6797,
        "cohens_dz": 0.317,
        "source": (
            "data/processed/subject_cv/paired_oof_comparison/paired_oof_comparison.json; "
            "EXPERIMENTAL_VALIDATION.md"
        ),
    },
    {
        "dataset": "EEGMAT",
        "comparison": "MuLHiTA-v1 + VQC vs MuLHiTA-raw + VQC",
        "mean_accuracy_difference": 0.0714,
        "ci_95": "[-0.0714, 0.2143]",
        "wins_losses_ties": "6 / 3 / 12",
        "sign_test_p": 0.5078,
        "holm_adjusted_p": 0.6797,
        "cohens_dz": 0.218,
        "source": (
            "data/processed/subject_cv/paired_oof_comparison/paired_oof_comparison.json; "
            "EXPERIMENTAL_VALIDATION.md"
        ),
    },
)

POOLED_HEAD_RESULT = (
    {
        "text": (
            "Across three sequence architectures and both datasets, the saved "
            "paired VQC-minus-MLP subject-accuracy difference rounds to "
            "0.0000; the 95% subject-bootstrap interval is "
            "[-0.0272, 0.0272] across 49 aligned subjects. This pooled result "
            "does not establish a difference."
        ),
        "source": (
            "data/processed/subject_cv/pooled_head_bootstrap_results.json"
        ),
    },
    {
        "text": (
            "The compared heads were not parameter matched: the documented "
            "MLP has about 2,098 parameters and the VQC head about 344 for a "
            "128-dimensional input. Treat the comparison as descriptive, not "
            "a fair matched-head test."
        ),
        "source": "EXPERIMENTAL_VALIDATION.md",
    },
)

WELCH_COMPARISON_SUMMARY = (
    {
        "text": (
            "Across 24 paired baseline-versus-deep comparisons, no "
            "Holm-adjusted exact sign-test p-value was below 0.9258. The "
            "smallest adjusted value was 0.9258; none met the documented "
            "0.05 threshold."
        ),
        "source": (
            "data/processed/experiments/welch_bandpower_v1/"
            "welch_paired_deep_comparisons.csv; EXPERIMENTAL_VALIDATION.md"
        ),
    },
)

RECORDING_ORDER_RESULTS = (
    {
        "text": (
            "The saved temporal-half diagnostic reports no Holm-adjusted "
            "p-value below 0.05 across its 24 pre-specified tests; its minimum "
            "adjusted p-value is 0.301. This does not remove the condition/"
            "recording-order confound."
        ),
        "source": (
            "data/processed/experiments/recording_order_diagnostic_v1/"
            "deep_temporal/oof_deep_temporal_summary_v1.json"
        ),
    },
    {
        "text": (
            "The relative-bandpower diagnostic's saved summary contains 40 "
            "rows across the two datasets, conditions, bands, and metrics; "
            "none of its within-family Holm-adjusted tests is below 0.05. "
            "Inputs were already independently normalized per epoch/channel, "
            "so this is not an absolute-power drift test."
        ),
        "source": (
            "data/processed/experiments/recording_order_diagnostic_v1/"
            "relative_power/relative_bandpower_summary_v1.csv; "
            "data/processed/experiments/recording_order_diagnostic_v1/"
            "relative_power/relative_bandpower_config_v1.json"
        ),
    },
)

EXPLAINABILITY = (
    {
        "text": (
            "The VQC head produces Pauli-Z expectation values shown as "
            "<Z0> and <Z1>. These are model outputs, not explanations of a "
            "clinical or physiological mechanism."
        ),
        "source": "models/quantum_head.py; EXPERIMENTAL_VALIDATION.md",
    },
    {
        "text": (
            "Attention weights were described as near-uniform in prior "
            "analysis, so they should not be presented as a strong explanation."
        ),
        "source": "DEMO_SPEC.md",
    },
    {
        "text": (
            "No synthetic clusters, attribution maps, or sample recording "
            "values are generated by this page. Recording-specific plots "
            "belong to returned backend data; static cluster coordinates and "
            "a validated Subject14 attribution case were not established by "
            "the reviewed result CSV/JSON summaries."
        ),
        "source": (
            "DEMO_SPEC.md; data/processed/experiments/validation_v1/"
            "oof_score_metrics.json; data/processed/subject_cv/"
            "pooled_head_bootstrap_results.json"
        ),
    },
)

LIMITATIONS = (
    {
        "text": (
            "The nested-CV evidence uses one split seed and small training "
            "samples: 28 STEW subjects and 21 EEGMAT subjects. It is not "
            "repeated-seed cross-validation."
        ),
        "source": (
            "EXPERIMENTAL_VALIDATION.md; EXPERIMENT_LOG.md; "
            "data/processed/subject_cv/stew/seed_42/out_of_fold_summary.json; "
            "data/processed/subject_cv/eegmat/seed_42/out_of_fold_summary.json"
        ),
    },
    {
        "text": (
            "Condition is confounded with recording order: rest/background "
            "was recorded before task for both datasets. Subject-wise folds "
            "do not remove this within-subject confound."
        ),
        "source": "EXPERIMENTAL_VALIDATION.md; CHANGELOG.md",
    },
    {
        "text": (
            "The fixed test sets contain 11 STEW and 8 EEGMAT subjects, and "
            "their results had already been viewed during development. They "
            "are therefore descriptive, not fresh confirmatory results."
        ),
        "source": "EXPERIMENTAL_VALIDATION.md; EXPERIMENT_LOG.md",
    },
    {
        "text": (
            "The VQC-versus-MLP result is not a parameter-matched comparison, "
            "and the pooled bootstrap interval includes zero. No quantum "
            "advantage is established."
        ),
        "source": (
            "data/processed/subject_cv/pooled_head_bootstrap_results.json; "
            "EXPERIMENTAL_VALIDATION.md"
        ),
    },
    {
        "text": (
            "EEGMAT's documented 500 Hz rate and 19 configured channel names "
            "were not validated against actual EDF headers; EEGMAT inference "
            "in the demo backend remains unverified."
        ),
        "source": (
            "preprocessing/load_eeg.py; preprocessing/azimuthal.py; "
            "models/convmixer.py; DEMO_SPEC.md"
        ),
    },
    {
        "text": (
            "The label-swap smoke-output provenance is unresolved; those "
            "permutation estimates are not shown as confirmatory results."
        ),
        "source": (
            "EXPERIMENT_LOG.md; EXPERIMENTAL_VALIDATION.md; "
            "data/processed/experiments/welch_label_swap_v2_smoke_test/"
            "welch_label_swap_summary_v2.csv; "
            "data/processed/experiments/welch_label_swap_v2_metadata_smoke/"
            "welch_label_swap_config_v2.json"
        ),
    },
    {
        "text": (
            "This work evaluates rest versus task load (workload proxy); it "
            "does not establish clinical stress detection or diagnosis."
        ),
        "source": "EXPERIMENTAL_VALIDATION.md; DEMO_SPEC.md",
    },
)

SOURCE_TAGGED_COLLECTIONS = (
    OVERVIEW,
    METHODOLOGY,
    DATASET_FACTS,
    DATASET_METHODS,
    OOF_RESULTS,
    OOF_SCORE_RESULTS,
    WELCH_RESULTS,
    RESULT_NOTES,
    PAIRED_ARCHITECTURE_RESULTS,
    POOLED_HEAD_RESULT,
    WELCH_COMPARISON_SUMMARY,
    RECORDING_ORDER_RESULTS,
    EXPLAINABILITY,
    LIMITATIONS,
)
