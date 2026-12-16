"""Tests for API-result parsing behavior migrated from the legacy dashboard."""

from __future__ import annotations

import unittest

from demo.ui.api_client import DemoApiError
from demo.ui.results import _number_list, _object_from_response, _result_details


class ResultParsingTests(unittest.TestCase):
    def test_object_from_response_copies_mappings(self) -> None:
        source = {"label": 1}
        result = _object_from_response(source, "result")
        self.assertEqual(result, source)
        self.assertIsNot(result, source)

    def test_object_from_response_rejects_non_mappings(self) -> None:
        with self.assertRaisesRegex(DemoApiError, "must be a JSON object"):
            _object_from_response([], "result")

    def test_result_details_accepts_direct_and_serialized_details(self) -> None:
        self.assertEqual(_result_details({"label": 1}), {"label": 1})
        self.assertEqual(
            _result_details({"details_json": '{"label": 0}'}),
            {"label": 0},
        )

    def test_result_details_rejects_invalid_json_and_non_object_details(self) -> None:
        with self.assertRaisesRegex(DemoApiError, "not valid JSON"):
            _result_details({"details_json": "{"})
        with self.assertRaisesRegex(DemoApiError, "must be a JSON object"):
            _result_details({"details_json": "[]"})

    def test_number_list_preserves_validation_behavior(self) -> None:
        self.assertEqual(_number_list((1, 2.5), "scores"), [1.0, 2.5])
        self.assertEqual(_number_list([], "scores"), [])
        self.assertIsNone(_number_list("12", "scores"))
        self.assertIsNone(_number_list([True], "scores"))
        self.assertIsNone(_number_list([float("inf")], "scores"))


if __name__ == "__main__":
    unittest.main()
