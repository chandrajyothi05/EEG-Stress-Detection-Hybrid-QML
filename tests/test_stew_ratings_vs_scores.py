from __future__ import annotations

import unittest

import numpy as np

from demo.analyze_stew_ratings_vs_scores import (
    Rating,
    SubjectScore,
    bootstrap_spearman_ci,
    build_subject_pairs,
    normalize_subject_id,
)


class StewRatingsVsScoresTests(unittest.TestCase):
    def test_normalizes_common_score_subject_names(self) -> None:
        self.assertEqual(normalize_subject_id("STEW01"), 1)
        self.assertEqual(normalize_subject_id("sub12"), 12)
        self.assertEqual(normalize_subject_id("Subject12"), 12)
        with self.assertRaisesRegex(ValueError, "Cannot normalize"):
            normalize_subject_id("subject-x")

    def test_subject_pairs_compare_conditions_within_the_same_fold(self) -> None:
        scores = {
            1: {
                0: SubjectScore(2, 0.2, "STEW01"),
                1: SubjectScore(2, 0.8, "STEW01"),
            },
            2: {
                0: SubjectScore(1, -0.5, "Subject02"),
                1: SubjectScore(1, 0.25, "Subject02"),
            },
        }
        ratings = {
            1: Rating(1, "1", 2, 8),
        }

        pairs = build_subject_pairs(scores, ratings)

        self.assertEqual(len(pairs), 1)
        self.assertEqual(pairs[0]["subject_id"], 1)
        self.assertAlmostEqual(pairs[0]["score_diff"], 0.6)
        self.assertAlmostEqual(pairs[0]["task_score"], 0.8)
        self.assertEqual(pairs[0]["rating_diff"], 6)
        self.assertEqual(pairs[0]["test_rating"], 8)

    def test_bootstrap_spearman_ci_is_seed_reproducible(self) -> None:
        x = np.asarray([1.0, 3.0, 2.0, 5.0, 4.0])
        y = np.asarray([2.0, 6.0, 3.0, 9.0, 7.0])

        first = bootstrap_spearman_ci(
            x, y, np.random.default_rng(17), n_resamples=200
        )
        second = bootstrap_spearman_ci(
            x, y, np.random.default_rng(17), n_resamples=200
        )

        self.assertEqual(first, second)
        self.assertGreater(first[2], 0)
        self.assertLessEqual(first[2], 200)
        self.assertLessEqual(-1.0, first[0])
        self.assertLessEqual(first[0], first[1])
        self.assertLessEqual(first[1], 1.0)


if __name__ == "__main__":
    unittest.main()
