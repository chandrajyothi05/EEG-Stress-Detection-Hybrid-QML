"""Tests for frontend upload, state, path, and waveform guards."""

from __future__ import annotations

import unittest

from demo.ui.safety import (
    ACTIVE_RECORDING_STATE_KEYS,
    DEFAULT_MAX_UPLOAD_MB,
    MAX_CONFIGURED_UPLOAD_MB,
    MAX_WAVEFORM_CHANNELS,
    MAX_WAVEFORM_SAMPLES,
    clear_active_recording,
    parse_upload_limit_mb,
    upload_exceeds_limit,
    validate_waveform,
)


class FrontendSafetyTests(unittest.TestCase):
    def test_upload_limit_defaults_and_accepts_configuration(self) -> None:
        self.assertEqual(parse_upload_limit_mb(None), DEFAULT_MAX_UPLOAD_MB)
        self.assertEqual(parse_upload_limit_mb("64"), 64)

    def test_upload_limit_rejects_invalid_values(self) -> None:
        for value in ("0", "-1", "abc", str(MAX_CONFIGURED_UPLOAD_MB + 1)):
            with self.subTest(value=value), self.assertRaises(ValueError):
                parse_upload_limit_mb(value)

    def test_file_size_is_checked_against_configured_limit(self) -> None:
        limit_bytes = 50 * 1024 * 1024
        self.assertFalse(upload_exceeds_limit(limit_bytes, 50))
        self.assertTrue(upload_exceeds_limit(limit_bytes + 1, 50))
        with self.assertRaises(ValueError):
            upload_exceeds_limit(-1, 50)

    def test_selection_change_clears_previous_recording_and_result(self) -> None:
        state = {key: f"value-{key}" for key in ACTIVE_RECORDING_STATE_KEYS}
        state["unrelated"] = "preserved"
        clear_active_recording(state)
        self.assertEqual(state, {"unrelated": "preserved"})

    def test_waveform_payload_within_limits_is_validated(self) -> None:
        time_s, channels = validate_waveform(
            {
                "time_s": [0.0, 0.1],
                "channels": {"AF3": [1.0, 2.0], "F7": [3.0, 4.0]},
            }
        )
        self.assertEqual(time_s, [0.0, 0.1])
        self.assertEqual(channels, {"AF3": [1.0, 2.0], "F7": [3.0, 4.0]})

    def test_waveform_sample_and_channel_limits_are_enforced(self) -> None:
        too_many_samples = [0.0] * (MAX_WAVEFORM_SAMPLES + 1)
        with self.assertRaisesRegex(ValueError, "maximum"):
            validate_waveform(
                {"time_s": too_many_samples, "channels": {"AF3": []}}
            )

        too_many_channels = {
            f"ch{index}": [0.0] for index in range(MAX_WAVEFORM_CHANNELS + 1)
        }
        with self.assertRaisesRegex(ValueError, "channels"):
            validate_waveform({"time_s": [0.0], "channels": too_many_channels})

    def test_waveform_rejects_misaligned_and_non_finite_values(self) -> None:
        with self.assertRaisesRegex(ValueError, "not aligned"):
            validate_waveform(
                {"time_s": [0.0, 0.1], "channels": {"AF3": [1.0]}}
            )
        with self.assertRaisesRegex(ValueError, "finite"):
            validate_waveform(
                {"time_s": [float("nan")], "channels": {"AF3": [1.0]}}
            )


if __name__ == "__main__":
    unittest.main()
