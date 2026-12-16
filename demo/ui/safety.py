"""Small validation helpers shared by the dashboard and focused unit tests."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, MutableMapping, Sequence
from typing import Any

DEFAULT_MAX_UPLOAD_MB = 50
MAX_CONFIGURED_UPLOAD_MB = 512
MAX_WAVEFORM_SAMPLES = 20_000
MAX_WAVEFORM_CHANNELS = 32
_SAFE_ID = re.compile(r"[A-Za-z0-9_-]{1,128}\Z")
ACTIVE_RECORDING_STATE_KEYS = (
    "eeg_demo_recording_id",
    "eeg_demo_job_id",
    "eeg_demo_filename",
    "eeg_demo_dataset",
    "eeg_demo_job",
    "eeg_demo_result",
)


def parse_upload_limit_mb(raw_value: str | None) -> int:
    if raw_value is None:
        return DEFAULT_MAX_UPLOAD_MB
    try:
        limit = int(raw_value)
    except ValueError as exc:
        raise ValueError("EEG_DEMO_MAX_UPLOAD_MB must be a whole number") from exc
    if not 1 <= limit <= MAX_CONFIGURED_UPLOAD_MB:
        raise ValueError(
            f"EEG_DEMO_MAX_UPLOAD_MB must be between 1 and "
            f"{MAX_CONFIGURED_UPLOAD_MB}"
        )
    return limit


def upload_exceeds_limit(file_size_bytes: int, limit_mb: int) -> bool:
    if file_size_bytes < 0 or limit_mb < 1:
        raise ValueError("File size and upload limit must be positive")
    return file_size_bytes > limit_mb * 1024 * 1024


def clear_active_recording(state: MutableMapping[str, Any]) -> None:
    for key in ACTIVE_RECORDING_STATE_KEYS:
        state.pop(key, None)


def validate_api_path_id(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or _SAFE_ID.fullmatch(value) is None:
        raise ValueError(
            f"{field_name} must contain only letters, digits, underscores, or "
            "hyphens and be at most 128 characters"
        )
    return value


def _numeric_series(
    value: Any,
    field_name: str,
    max_items: int | None = None,
) -> list[float]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ValueError(f"{field_name} must be a numeric sequence")
    if max_items is not None and len(value) > max_items:
        raise ValueError(
            f"{field_name} has {len(value)} values; maximum is {max_items}"
        )
    values: list[float] = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise ValueError(f"{field_name} must contain only numeric values")
        try:
            number = float(item)
        except OverflowError as exc:
            raise ValueError(f"{field_name} contains an out-of-range value") from exc
        if not math.isfinite(number):
            raise ValueError(f"{field_name} must contain only finite values")
        values.append(number)
    return values


def validate_waveform(
    value: Any,
) -> tuple[list[float], dict[str, list[float]]]:
    if not isinstance(value, Mapping):
        raise ValueError("Waveform payload must be an object")

    time_s = _numeric_series(
        value.get("time_s"),
        "eeg_waveform.time_s",
        max_items=MAX_WAVEFORM_SAMPLES,
    )
    channels_value = value.get("channels")
    if not isinstance(channels_value, Mapping) or not channels_value:
        raise ValueError("Waveform payload must contain a non-empty channels object")
    if len(channels_value) > MAX_WAVEFORM_CHANNELS:
        raise ValueError(
            f"Waveform has {len(channels_value)} channels; maximum is "
            f"{MAX_WAVEFORM_CHANNELS}"
        )
    channels: dict[str, list[float]] = {}
    for name, raw_values in channels_value.items():
        if not isinstance(name, str) or not name:
            raise ValueError("Waveform channel names must be non-empty strings")
        values = _numeric_series(
            raw_values,
            f"eeg_waveform.channels.{name}",
            max_items=MAX_WAVEFORM_SAMPLES,
        )
        if len(values) != len(time_s):
            raise ValueError(f"Waveform channel {name!r} is not aligned with time_s")
        channels[name] = values
    return time_s, channels
