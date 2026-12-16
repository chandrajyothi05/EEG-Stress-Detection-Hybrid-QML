"""Parsing helpers for the API result payload, preserved from the legacy UI."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from typing import Any

from demo.ui.api_client import DemoApiError


def _object_from_response(value: Any, description: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise DemoApiError(f"{description} must be a JSON object")
    return dict(value)


def _result_details(response: Mapping[str, Any]) -> dict[str, Any]:
    details: Any = response.get("details_json", response)
    if isinstance(details, str):
        try:
            details = json.loads(details)
        except json.JSONDecodeError as exc:
            raise DemoApiError("Prediction details_json is not valid JSON") from exc
    return _object_from_response(details, "Prediction result")


def _number_list(value: Any, key: str) -> list[float] | None:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        return None
    values: list[float] = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            return None
        number = float(item)
        if not math.isfinite(number):
            return None
        values.append(number)
    return values
