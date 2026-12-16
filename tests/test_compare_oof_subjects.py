import unittest

from compare_oof_subjects import (
    exact_two_sided_binomial_p,
    holm_adjust,
    validate_model_records,
)


class CompareOofSubjectsTests(unittest.TestCase):
    def test_exact_two_sided_binomial_test(self):
        self.assertEqual(exact_two_sided_binomial_p(2, 4), 1.0)
        self.assertEqual(exact_two_sided_binomial_p(4, 4), 0.125)
        self.assertEqual(exact_two_sided_binomial_p(0, 0), 1.0)

    def test_holm_adjustment_preserves_original_order(self):
        self.assertEqual(holm_adjust([0.01, 0.04, 0.03, 0.002]), [0.03, 0.06, 0.06, 0.008])

    def test_rejects_duplicate_subject_condition_records(self):
        records = [
            {"subject_id": "S1", "true_label": 0, "predicted_label": 0},
            {"subject_id": "S1", "true_label": 0, "predicted_label": 1},
            {"subject_id": "S1", "true_label": 1, "predicted_label": 1},
        ]
        with self.assertRaisesRegex(ValueError, "duplicate record"):
            validate_model_records("demo", "model", records, expected_subjects=1)

    def test_rejects_missing_subject_condition(self):
        records = [
            {"subject_id": "S1", "true_label": 0, "predicted_label": 0},
        ]
        with self.assertRaisesRegex(ValueError, "missing a label condition"):
            validate_model_records("demo", "model", records, expected_subjects=1)


if __name__ == "__main__":
    unittest.main()
