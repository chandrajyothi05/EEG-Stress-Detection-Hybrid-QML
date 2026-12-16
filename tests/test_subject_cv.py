import numpy as np
import unittest

from preprocessing.subject_cv import (
    OuterFold,
    InnerSplit,
    assert_subject_partitions,
    build_windows,
    epoch_indices,
    fit_channel_statistics,
    make_inner_split,
    make_outer_folds,
)


class SubjectCVTests(unittest.TestCase):
    def test_outer_and_inner_subject_partitions_are_disjoint(self):
        train_subjects = [f"STEW{i:02d}" for i in range(1, 29)]
        fixed_val = [f"STEW{i:02d}" for i in range(29, 38)]
        fixed_test = [f"STEW{i:02d}" for i in range(38, 49)]

        folds = make_outer_folds(train_subjects, seed=42)
        self.assertEqual(len(folds), 5)
        seen_validation = []
        for fold in folds:
            inner = make_inner_split(fold.train_subjects, seed=42 + fold.fold)
            assert_subject_partitions(
                train_subjects, fixed_val, fixed_test, fold, inner
            )
            self.assertTrue(set(fold.train_subjects).isdisjoint(fold.validation_subjects))
            self.assertTrue(set(inner.train_subjects).isdisjoint(inner.validation_subjects))
            seen_validation.extend(fold.validation_subjects)
        self.assertEqual(sorted(seen_validation), sorted(train_subjects))

    def test_fixed_validation_and_test_subjects_never_enter_cv(self):
        fixed_train = ["A", "B", "C", "D", "E"]
        fixed_val = ["V1", "V2"]
        fixed_test = ["T1", "T2"]
        outer = OuterFold(1, ("A", "B", "C", "D"), ("E",))
        inner = InnerSplit(("A", "B", "C"), ("D",))

        assert_subject_partitions(fixed_train, fixed_val, fixed_test, outer, inner)
        invalid_outer = OuterFold(1, ("A", "B", "V1", "D"), ("E",))
        invalid_inner = InnerSplit(("A", "B", "V1"), ("D",))
        with self.assertRaisesRegex(AssertionError, "subset of fixed training"):
            assert_subject_partitions(
                fixed_train, fixed_val, fixed_test, invalid_outer, invalid_inner
            )

    def test_fold_specific_scaler_is_fit_on_inner_training_indices_only(self):
        subject_offsets = np.array([0.0, 1.0, 4.0, 10.0, 30.0], dtype=np.float32)
        features = np.empty((5, 2, 2, 3), dtype=np.float32)
        for subject_index, offset in enumerate(subject_offsets):
            features[subject_index, 0, :, :] = offset
            features[subject_index, 1, :, :] = offset * 2

        subject_ids = np.array(["S0", "S1", "S2", "S3", "S4"])
        first_train_indices = epoch_indices(subject_ids, ["S0", "S1", "S2"])
        second_train_indices = epoch_indices(subject_ids, ["S2", "S3", "S4"])
        means_a, stds_a = fit_channel_statistics(features, first_train_indices)
        means_b, stds_b = fit_channel_statistics(features, second_train_indices)

        self.assertTrue(np.allclose(
            means_a, features[first_train_indices].mean(axis=(0, 2, 3))
        ))
        self.assertTrue(np.allclose(
            stds_a, features[first_train_indices].std(axis=(0, 2, 3))
        ))
        self.assertTrue(np.allclose(
            means_b, features[second_train_indices].mean(axis=(0, 2, 3))
        ))
        self.assertTrue(np.allclose(
            stds_b, features[second_train_indices].std(axis=(0, 2, 3))
        ))
        self.assertFalse(np.allclose(means_a, means_b))
        self.assertFalse(np.allclose(stds_a, stds_b))

    def test_sequence_windows_never_cross_subject_or_label_boundary(self):
        subjects = np.array(["S1"] * 12 + ["S1"] * 12 + ["S2"] * 12)
        labels = np.array([0] * 12 + [1] * 12 + [0] * 12)
        features = np.arange(len(labels), dtype=np.float32).reshape(-1, 1)

        windows, window_labels, window_subjects = build_windows(
            (features,), labels, subjects, window_len=10, stride=5
        )
        self.assertEqual(windows[0].shape, (3, 10, 1))
        self.assertEqual(window_labels.tolist(), [0, 1, 0])
        self.assertEqual(window_subjects.tolist(), ["S1", "S1", "S2"])
        for window, label, subject in zip(windows[0], window_labels, window_subjects):
            original_indices = window[:, 0].astype(int)
            self.assertTrue(np.all(subjects[original_indices] == subject))
            self.assertTrue(np.all(labels[original_indices] == label))


if __name__ == "__main__":
    unittest.main()
