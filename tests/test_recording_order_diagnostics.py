import unittest

import numpy as np

from analyze_recording_order_bandpower import relative_bandpower
from score_oof_deep_temporal_halves import (
    build_temporal_half_sequences,
    summarize_temporal_scores,
    temporal_half_epoch_positions,
)


class RelativeBandpowerTests(unittest.TestCase):
    def test_relative_powers_sum_to_one_and_follow_tone_band(self):
        sample_rate = 128
        time = np.arange(256) / sample_rate
        theta = np.sin(2 * np.pi * 6 * time)
        alpha = np.sin(2 * np.pi * 11 * time)
        epochs = np.asarray([
            [theta + 0.1 * alpha, theta + 0.1 * alpha],
            [alpha + 0.1 * theta, alpha + 0.1 * theta],
        ])

        powers = relative_bandpower(epochs, sample_rate)

        np.testing.assert_allclose(powers.sum(axis=1), 1.0, atol=1e-6)
        self.assertGreater(powers[0, 1], powers[0, 2])
        self.assertGreater(powers[1, 2], powers[1, 1])


class TemporalHalfTests(unittest.TestCase):
    def test_midpoint_straddlers_are_excluded(self):
        early, late, excluded = temporal_half_epoch_positions(61)

        np.testing.assert_array_equal(early, np.arange(30))
        np.testing.assert_array_equal(late, np.arange(31, 61))
        np.testing.assert_array_equal(excluded, np.asarray([30]))

    def test_windows_stay_inside_subject_condition_and_half(self):
        n_per_condition = 61
        n_epochs = n_per_condition * 2
        features = np.arange(n_epochs, dtype=np.float32)[:, None]
        labels = np.repeat([0, 1], n_per_condition)
        subjects = np.repeat("subject-1", n_epochs)
        global_indices = np.arange(n_epochs)

        result = build_temporal_half_sequences(
            (features,), labels, subjects, global_indices
        )

        for half, condition_ranges in (
            ("early", {0: (0, 29), 1: (61, 90)}),
            ("late", {0: (31, 60), 1: (92, 121)}),
        ):
            pack = result[half]
            self.assertEqual(len(pack["labels"]), 10)
            for label, window in zip(pack["labels"], pack["arrays"][0]):
                minimum, maximum = condition_ranges[int(label)]
                values = window[:, 0]
                self.assertGreaterEqual(values.min(), minimum)
                self.assertLessEqual(values.max(), maximum)
                self.assertEqual(values[-1] - values[0], 9)

        self.assertEqual(result["early"]["n_boundary_excluded"][("subject-1", 0, "early")], 1)
        self.assertEqual(result["late"]["n_boundary_excluded"][("subject-1", 1, "late")], 1)

    def test_paired_score_summary_uses_prespecified_tests_and_holm_family(self):
        records = []
        models = (
            "bilstm_vqc",
            "bilstm_mlp",
            "mulhita_v1_vqc",
            "mulhita_v1_mlp",
            "mulhita_raw_vqc",
            "mulhita_raw_mlp",
        )
        for dataset in ("stew", "eegmat"):
            for model in models:
                for subject_index in range(2):
                    subject = f"{dataset}-{subject_index}"
                    for label in (0, 1):
                        early_score = 0.1 if label == 0 else 0.7
                        late_score = early_score + (0.1 if label == 0 else -0.1)
                        for half, score in (("early", early_score), ("late", late_score)):
                            records.append({
                                "dataset": dataset,
                                "model": model,
                                "subject_id": subject,
                                "true_label": label,
                                "condition_label": label,
                                "half": half,
                                "predicted_score": score,
                                "predicted_label": label,
                                "accuracy": 1,
                                "n_epochs_in_half": 30,
                                "n_boundary_excluded": 1,
                                "n_windows": 5,
                                "fold": 1,
                            })

        paired, summaries = summarize_temporal_scores(records)

        self.assertEqual(len(paired), 48)
        self.assertEqual(len(summaries), 24)
        rest = next(row for row in summaries if row["condition"] == "REST")
        task = next(row for row in summaries if row["condition"] == "TASK")
        self.assertEqual(rest["exact_sign_test"]["alternative"], "greater")
        self.assertEqual(task["exact_sign_test"]["alternative"], "two-sided")
        self.assertIn(
            "holm_adjusted_p_within_24_tests",
            rest["exact_sign_test"],
        )


if __name__ == "__main__":
    unittest.main()
