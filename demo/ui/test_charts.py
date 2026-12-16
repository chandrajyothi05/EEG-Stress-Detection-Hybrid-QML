"""Tests for pure result-data validation used by Plotly chart builders."""

from __future__ import annotations

import unittest

from demo.ui.charts import (
    band_power_values,
    class_probability_values,
    probability_values,
    quantum_values,
    topomap_values,
    vote_values,
)


class ChartDataTests(unittest.TestCase):
    def test_probabilities_require_finite_values_in_range(self) -> None:
        self.assertEqual(probability_values([0, 0.25, 1]), [0.0, 0.25, 1.0])
        self.assertIsNone(probability_values([]))
        self.assertIsNone(probability_values([1.1]))
        self.assertIsNone(probability_values([float("nan")]))

    def test_votes_require_non_negative_integer_counts(self) -> None:
        self.assertEqual(vote_values(5, 3), (5, 3))
        self.assertIsNone(vote_values(-1, 3))
        self.assertIsNone(vote_values(True, 3))
        self.assertIsNone(vote_values(2, 1.5))

    def test_class_probabilities_derive_rest_from_returned_task_probability(self) -> None:
        probabilities = class_probability_values(0.7)
        self.assertIsNotNone(probabilities)
        self.assertAlmostEqual(probabilities[0], 0.3)
        self.assertEqual(probabilities[1], 0.7)
        self.assertIsNone(class_probability_values(True))
        self.assertIsNone(class_probability_values(1.1))

    def test_quantum_values_must_be_finite_and_aligned(self) -> None:
        self.assertEqual(
            quantum_values([0.1, 0.2], [-0.1, -0.2]),
            ([0.1, 0.2], [-0.1, -0.2]),
        )
        self.assertIsNone(quantum_values([0.1], [0.1, 0.2]))
        self.assertIsNone(quantum_values([float("inf")], [0.1]))

    def test_band_power_is_read_only_and_normalized_for_grouped_chart(self) -> None:
        self.assertEqual(
            band_power_values(
                {
                    "F3": {"alpha": 2.0, "beta": 3.0},
                    "F4": {"alpha": 4.0},
                }
            ),
            (
                ["F3", "F4"],
                ["alpha", "beta"],
                {"alpha": [2.0, 4.0], "beta": [3.0, None]},
            ),
        )
        self.assertIsNone(band_power_values({"F3": {"alpha": float("nan")}}))

    def test_topomap_parser_accepts_only_finite_rectangular_grids(self) -> None:
        self.assertEqual(
            topomap_values(
                {
                    "theta": [[1, 2], [3, 4]],
                    "alpha": [[float("nan")]],
                    "other": [[9]],
                }
            ),
            {"theta": [[1.0, 2.0], [3.0, 4.0]]},
        )
        self.assertEqual(topomap_values(None), {})


if __name__ == "__main__":
    unittest.main()
