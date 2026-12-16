import unittest
import csv
import json
import tempfile
from pathlib import Path

import numpy as np

from preprocessing.welch_bandpower import (
    aggregate_subject_condition_predictions,
    extract_bandpower_features,
    subject_condition_sample_weights,
    welch_bandpower_features,
)
from run_welch_baselines import _fit_pipeline, _make_pipeline
from run_welch_label_swap_permutations import (
    empirical_one_sided_p,
    subject_label_swap,
    within_subject_auc,
)
from run_welch_label_swap_permutations_v2 import (
    FIELDS,
    PROTOCOL_VERSION,
    atomic_write_config,
    candidate_grids,
    model_seed,
    serialize_subject_ids,
    swap_sequence,
    validate_checkpoint_compatibility,
)


class WelchBandpowerTests(unittest.TestCase):
    def test_synthetic_tones_map_to_expected_band_per_channel(self):
        sample_rate = 128
        time = np.arange(2 * sample_rate) / sample_rate
        tone_frequencies = (2, 6, 10, 20, 35)
        epoch = np.stack([
            np.sin(2 * np.pi * frequency * time)
            for frequency in tone_frequencies
        ])

        features = welch_bandpower_features(epoch, sample_rate).reshape(5, 5)
        self.assertEqual(features.shape, (5, 5))
        self.assertEqual(np.argmax(features, axis=1).tolist(), [0, 1, 2, 3, 4])

    def test_extracts_only_requested_epochs_in_input_order(self):
        sample_rate = 128
        time = np.arange(2 * sample_rate) / sample_rate
        data = np.stack([
            np.stack([
                np.sin(2 * np.pi * (5 + epoch_index) * time)
                for _ in range(2)
            ])
            for epoch_index in range(3)
        ]).astype(np.float32)

        actual = extract_bandpower_features(
            data, np.array([2, 0]), sample_rate, batch_size=1
        )
        expected = np.stack([
            welch_bandpower_features(data[index], sample_rate)
            for index in (2, 0)
        ])
        self.assertEqual(actual.shape, (2, 10))
        self.assertTrue(np.allclose(actual, expected))

    def test_subject_condition_aggregation_uses_majority_and_mean_score(self):
        records = aggregate_subject_condition_predictions(
            ["S1", "S1", "S1", "S1"],
            [0, 0, 1, 1],
            [0, 1, 1, 1],
            [-0.5, 0.4, 0.7, 0.9],
        )
        self.assertEqual(records[0]["predicted_label"], 0)
        self.assertAlmostEqual(records[0]["decision_score"], -0.05)
        self.assertEqual(records[1]["predicted_label"], 1)
        self.assertAlmostEqual(records[1]["decision_score"], 0.8)
        self.assertEqual([row["n_epochs"] for row in records], [2, 2])

    def test_training_weights_equalize_each_subject_condition(self):
        subjects = ["S1", "S1", "S1", "S1", "S2", "S2", "S2"]
        labels = [0, 0, 0, 1, 0, 1, 1]
        weights = subject_condition_sample_weights(subjects, labels)
        group_totals = {}
        for subject, label, weight in zip(subjects, labels, weights):
            key = (subject, label)
            group_totals[key] = group_totals.get(key, 0.0) + weight
        self.assertEqual(set(group_totals), {
            ("S1", 0), ("S1", 1), ("S2", 0), ("S2", 1)
        })
        self.assertTrue(np.allclose(list(group_totals.values()), 1.0))

    def test_scaler_and_classifier_fit_with_training_subject_weights(self):
        features = np.array([[0.0], [0.0], [1.0], [10.0], [11.0], [11.0]])
        subjects = np.array(["S1", "S1", "S1", "S2", "S2", "S2"])
        labels = np.array([0, 0, 1, 0, 1, 1])
        estimator = _make_pipeline("logistic_regression", {"C": 1.0})

        weights = _fit_pipeline(estimator, features, labels, subjects)

        self.assertAlmostEqual(
            estimator.named_steps["scaler"].mean_[0],
            np.average(features[:, 0], weights=weights),
        )
        self.assertAlmostEqual(estimator.named_steps["scaler"].mean_[0], 5.5)

    def test_rejects_out_of_range_gamma_band_for_sample_rate(self):
        epoch = np.zeros((1, 128), dtype=np.float32)
        with self.assertRaisesRegex(ValueError, "Nyquist"):
            welch_bandpower_features(epoch, sample_rate=64)


class WelchLabelSwapPermutationTests(unittest.TestCase):
    def test_subject_swap_preserves_identity_and_exchange_both_labels(self):
        subjects = np.array(["S1"] * 4 + ["S2"] * 4)
        labels = np.array([0, 0, 1, 1, 0, 0, 1, 1])

        permuted, swapped = subject_label_swap(
            subjects,
            labels,
            np.random.default_rng(12345),
        )

        self.assertEqual(len(permuted), len(labels))
        np.testing.assert_array_equal(subjects, subjects)
        for subject in swapped:
            subject_mask = subjects == subject
            self.assertEqual(set(permuted[subject_mask].tolist()), {0, 1})
        for subject in set(subjects):
            subject_mask = subjects == subject
            if subject not in swapped:
                np.testing.assert_array_equal(
                    permuted[subject_mask],
                    labels[subject_mask],
                )

    def test_within_subject_auc_handles_greater_less_and_ties(self):
        records = [
            {"subject_id": "A", "true_label": 0, "decision_score": 0.2},
            {"subject_id": "A", "true_label": 1, "decision_score": 0.8},
            {"subject_id": "B", "true_label": 0, "decision_score": 0.8},
            {"subject_id": "B", "true_label": 1, "decision_score": 0.2},
            {"subject_id": "C", "true_label": 0, "decision_score": 0.5},
            {"subject_id": "C", "true_label": 1, "decision_score": 0.5},
        ]

        mean_auc, per_subject = within_subject_auc(records)

        self.assertEqual(per_subject, {"A": 1.0, "B": 0.0, "C": 0.5})
        self.assertAlmostEqual(mean_auc, 0.5)

    def test_empirical_p_uses_plus_one_denominator(self):
        null_values = np.array([0.4, 0.5, 0.6])

        self.assertAlmostEqual(
            empirical_one_sided_p(0.5, null_values),
            3 / 4,
        )
        self.assertAlmostEqual(
            empirical_one_sided_p(0.7, null_values),
            1 / 4,
        )

    def test_swapped_subject_ids_serialize_as_sorted_json(self):
        serialized = serialize_subject_ids(["S2", "S1", "S10"])

        self.assertEqual(serialized, '["S1","S10","S2"]')
        self.assertEqual(json.loads(serialized), ["S1", "S10", "S2"])
        self.assertIn("swapped_subject_ids", FIELDS)

    def test_atomic_config_write_replaces_sidecar_without_touching_csv(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory)
            config_path = (
                output_dir / "welch_label_swap_config_v2.json"
            )
            checkpoint_path = (
                output_dir / "stew_logistic_regression_permutations_v2.csv"
            )
            config_path.write_text(
                json.dumps({"permutations_requested": 10}),
                encoding="utf-8",
            )
            checkpoint_path.write_text(
                "permutation,swapped_subject_ids\n1,[\"S1\"]\n",
                encoding="utf-8",
            )
            old_checkpoint = checkpoint_path.read_bytes()

            atomic_write_config(
                config_path,
                {"permutations_requested": 1000},
            )

            self.assertEqual(
                json.loads(config_path.read_text(encoding="utf-8")),
                {"permutations_requested": 1000},
            )
            self.assertEqual(checkpoint_path.read_bytes(), old_checkpoint)
            self.assertEqual(
                list(output_dir.glob("welch_label_swap_config_v2.json.*.tmp")),
                [],
            )

    def test_swap_sequence_replays_deterministically(self):
        subjects = np.array(["S1"] * 4 + ["S2"] * 4)
        labels = np.array([0, 0, 1, 1, 0, 0, 1, 1])
        data = {
            "subjects": subjects,
            "labels": labels,
        }

        first = swap_sequence(data, 12345, 3)
        replayed = swap_sequence(data, 12345, 3)

        self.assertEqual(len(first), 3)
        for (first_labels, first_swapped), (
            replayed_labels,
            replayed_swapped,
        ) in zip(first, replayed):
            np.testing.assert_array_equal(first_labels, replayed_labels)
            self.assertEqual(first_swapped, replayed_swapped)

    def test_candidate_grids_are_exact_and_metadata_versioned(self):
        grids = candidate_grids()

        self.assertEqual(
            grids["logistic_regression"],
            [{"C": c} for c in (0.01, 0.1, 1.0, 10.0, 100.0)],
        )
        self.assertEqual(len(grids["svm"]), 15)
        self.assertEqual(
            sum(candidate["kernel"] == "linear" for candidate in grids["svm"]),
            5,
        )
        self.assertEqual(
            sum(candidate["kernel"] == "rbf" for candidate in grids["svm"]),
            10,
        )
        self.assertEqual(PROTOCOL_VERSION, "v2_metadata_v1")

    def test_checkpoint_config_must_exist_and_match_exactly(self):
        def compatible_config(count):
            return {
                "protocol": "welch_subject_label_swap_permutation",
                "protocol_version": "v2_metadata_v1",
                "script": "run_welch_label_swap_permutations_v2.py",
                "permutations_requested": count,
                "seed_base": 20261205,
                "swap_probability": 0.5,
                "rng": "numpy.random.default_rng",
                "rng_sequence": "v1_sequential_subject_label_swap",
                "datasets": ["stew"],
                "models": ["logistic_regression"],
                "lr_candidate_grid": [{"C": c} for c in (0.01, 0.1, 1.0, 10.0, 100.0)],
                "svm_candidate_grid": candidate_grids()["svm"],
                "svm_grid_definitions": {
                    "C_values": [0.01, 0.1, 1.0, 10.0, 100.0],
                    "rbf_gamma_values": ["scale", "auto"],
                },
                "fixed_holdout_evaluated": False,
                "source_code_sha256": {"v2": "abc", "v1": "def", "baseline": "ghi"},
            }

        requested = compatible_config(10)
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory)
            checkpoint = output_dir / "stew_logistic_regression_permutations_v2.csv"
            seed = model_seed("stew", "logistic_regression")
            with checkpoint.open("x", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=FIELDS)
                writer.writeheader()
                for permutation in range(1, 11):
                    writer.writerow({
                        "dataset": "stew",
                        "model": "logistic_regression",
                        "permutation": permutation,
                        "swap_seed": seed,
                        "n_swapped_subjects": 0,
                        "swapped_subject_ids": "[]",
                        "hard_accuracy": 0.5,
                        "within_subject_auc": 0.5,
                        "valid": "True",
                        "failure": "",
                        "seconds": 0.1,
                    })

            with self.assertRaisesRegex(RuntimeError, "no compatible"):
                validate_checkpoint_compatibility(output_dir, requested)

            config_path = output_dir / "welch_label_swap_config_v2.json"
            config_path.write_text(json.dumps(requested), encoding="utf-8")
            validate_checkpoint_compatibility(output_dir, requested)

            increased = compatible_config(1000)
            validate_checkpoint_compatibility(output_dir, increased)

            decreased = compatible_config(5)
            with self.assertRaisesRegex(RuntimeError, "below"):
                validate_checkpoint_compatibility(output_dir, decreased)

    def test_checkpoint_config_rejects_changed_grid_seed_and_source_hash(self):
        def compatible_config():
            return {
                "protocol": "welch_subject_label_swap_permutation",
                "protocol_version": "v2_metadata_v1",
                "script": "run_welch_label_swap_permutations_v2.py",
                "permutations_requested": 10,
                "seed_base": 20261205,
                "swap_probability": 0.5,
                "rng": "numpy.random.default_rng",
                "rng_sequence": "v1_sequential_subject_label_swap",
                "datasets": ["stew"],
                "models": ["svm"],
                "lr_candidate_grid": [{"C": c} for c in (0.01, 0.1, 1.0, 10.0, 100.0)],
                "svm_candidate_grid": candidate_grids()["svm"],
                "svm_grid_definitions": {
                    "C_values": [0.01, 0.1, 1.0, 10.0, 100.0],
                    "rbf_gamma_values": ["scale", "auto"],
                },
                "fixed_holdout_evaluated": False,
                "source_code_sha256": {"v2": "abc", "v1": "def", "baseline": "ghi"},
            }

        with tempfile.TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory)
            existing = compatible_config()
            (output_dir / "welch_label_swap_config_v2.json").write_text(
                json.dumps(existing),
                encoding="utf-8",
            )

            changed_grid = compatible_config()
            changed_grid["svm_candidate_grid"] = [
                {"kernel": "linear", "C": 1.0}
            ]
            with self.assertRaisesRegex(RuntimeError, "svm_candidate_grid"):
                validate_checkpoint_compatibility(output_dir, changed_grid)

            changed_seed = compatible_config()
            changed_seed["seed_base"] = 20261206
            with self.assertRaisesRegex(RuntimeError, "seed_base"):
                validate_checkpoint_compatibility(output_dir, changed_seed)

            changed_hash = compatible_config()
            changed_hash["source_code_sha256"] = {
                "v2": "changed",
                "v1": "def",
                "baseline": "ghi",
            }
            with self.assertRaisesRegex(RuntimeError, "source_code_sha256"):
                validate_checkpoint_compatibility(output_dir, changed_hash)

    def test_legacy_checkpoint_without_swapped_ids_is_rejected(self):
        requested = {
            "protocol_version": "v2_metadata_v1",
            "permutations_requested": 10,
        }
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory)
            checkpoint = output_dir / "stew_svm_permutations_v2.csv"
            checkpoint.write_text(
                "dataset,model,permutation,swap_seed,n_swapped_subjects,"
                "hard_accuracy,within_subject_auc,valid,failure,seconds\n",
                encoding="utf-8",
            )
            (output_dir / "welch_label_swap_config_v2.json").write_text(
                json.dumps(requested),
                encoding="utf-8",
            )

            with self.assertRaisesRegex(RuntimeError, "swapped_subject_ids"):
                validate_checkpoint_compatibility(output_dir, requested)


if __name__ == "__main__":
    unittest.main()
