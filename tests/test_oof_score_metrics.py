import unittest

import numpy as np

from oof_score_metrics import (
    aggregate_subject_condition_scores,
    subject_cluster_score_metrics,
    validate_prediction_match,
    within_subject_auc,
)


class OofScoreMetricsTests(unittest.TestCase):
    def test_aggregation_preserves_majority_vote_and_mean_score(self):
        records = aggregate_subject_condition_scores(
            ["S1", "S1", "S1", "S1"],
            [0, 0, 1, 1],
            [0, 1, 1, 1],
            [0.1, 0.8, 0.7, 0.9],
        )
        self.assertEqual(records[0]["predicted_label"], 0)
        self.assertAlmostEqual(records[0]["predicted_score"], 0.45)
        self.assertEqual(records[1]["predicted_label"], 1)
        self.assertAlmostEqual(records[1]["predicted_score"], 0.8)

    def test_prediction_validation_fails_on_changed_hard_label(self):
        expected = [
            {"subject_id": "S1", "true_label": 0, "predicted_label": 0},
            {"subject_id": "S1", "true_label": 1, "predicted_label": 1},
        ]
        replayed = [
            {"subject_id": "S1", "true_label": 0, "predicted_label": 1},
            {"subject_id": "S1", "true_label": 1, "predicted_label": 1},
        ]
        with self.assertRaisesRegex(ValueError, "differ from saved OOF"):
            validate_prediction_match(expected, replayed, "demo")

    def test_auc_and_within_subject_ranking_use_continuous_scores(self):
        records = []
        for subject, rest, task in (
            ("S1", 0.1, 0.9),
            ("S2", 0.2, 0.8),
            ("S3", 0.8, 0.7),
            ("S4", 0.6, 0.6),
        ):
            records.extend([
                {"subject_id": subject, "true_label": 0, "predicted_score": rest},
                {"subject_id": subject, "true_label": 1, "predicted_score": task},
            ])
        result = subject_cluster_score_metrics(records, n_bootstrap=200, seed=7)
        self.assertEqual(result["roc_auc"], 0.8125)
        self.assertEqual(result["within_subject_ranking_correct"], 2)
        self.assertEqual(result["within_subject_ranking_ties"], 1)
        self.assertEqual(result["within_subject_task_score_higher_fraction"], 0.5)
        auc_low, auc_high = result["roc_auc_ci_95_subject_bootstrap"]
        self.assertLessEqual(0.0, auc_low)
        self.assertLessEqual(auc_low, auc_high)
        self.assertLessEqual(auc_high, 1.0)

    def test_rejects_missing_condition_for_subject(self):
        with self.assertRaisesRegex(ValueError, "missing one or more conditions"):
            subject_cluster_score_metrics([
                {"subject_id": "S1", "true_label": 0, "predicted_score": 0.2},
                {"subject_id": "S2", "true_label": 0, "predicted_score": 0.3},
            ])

    def test_within_subject_auc_uses_one_positive_and_one_negative_score(self):
        records = [
            {"subject_id": "S1", "true_label": 0, "predicted_score": 0.2},
            {"subject_id": "S1", "true_label": 1, "predicted_score": 0.8},
            {"subject_id": "S2", "true_label": 0, "predicted_score": 0.4},
            {"subject_id": "S2", "true_label": 1, "predicted_score": 0.4},
            {"subject_id": "S3", "true_label": 0, "predicted_score": 0.9},
            {"subject_id": "S3", "true_label": 1, "predicted_score": 0.1},
        ]
        result = within_subject_auc(records, n_bootstrap=200, seed=17)
        self.assertEqual(
            [row["within_subject_auc"] for row in result["subjects"]],
            [1.0, 0.5, 0.0],
        )
        self.assertEqual(result["summary"]["mean_within_subject_auc"], 0.5)
        self.assertEqual(result["summary"]["task_score_higher"], 1)
        self.assertEqual(result["summary"]["tied_scores"], 1)
        self.assertEqual(result["summary"]["rest_score_higher"], 1)
        low, high = result["summary"]["within_subject_auc_ci_95_subject_bootstrap"]
        self.assertLessEqual(0.0, low)
        self.assertLessEqual(low, high)
        self.assertLessEqual(high, 1.0)


if __name__ == "__main__":
    unittest.main()
