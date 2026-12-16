"""Stage-by-stage STEW inference parity against fixed-validation artifacts."""

from __future__ import annotations

import os
import re
import struct
import unittest
import zipfile
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import numpy as np
import torch

from demo.inference.pipeline import REPOSITORY_ROOT, STEWInference
from models.quantum_head import QuantumStressHead

PROCESSED = REPOSITORY_ROOT / "data" / "processed"
ATOL = 1e-5
RTOL = 1e-4
EVALUATION_LINE = re.compile(
    r"^\s*(.+?) \(true=(\d+)\): majority_pred=(\d+)", re.MULTILINE
)


def _check_stage(
    name: str, actual: np.ndarray, expected: np.ndarray
) -> tuple[float, float]:
    actual = np.asarray(actual)
    expected = np.asarray(expected)
    if actual.shape != expected.shape:
        raise AssertionError(
            f"{name}: shape mismatch actual={actual.shape}, expected={expected.shape}"
        )
    difference = np.abs(actual.astype(np.float64) - expected.astype(np.float64))
    max_abs = float(difference.max(initial=0.0))
    max_rel = float(
        (difference / np.maximum(np.abs(expected.astype(np.float64)), 1e-12)).max(
            initial=0.0
        )
    )
    print(f"{name}: max_abs={max_abs:.9g}, max_rel={max_rel:.9g}")
    if not np.allclose(actual, expected, atol=ATOL, rtol=RTOL, equal_nan=False):
        mismatch = np.argwhere(
            ~np.isclose(actual, expected, atol=ATOL, rtol=RTOL, equal_nan=False)
        )[0]
        index = tuple(int(value) for value in mismatch)
        raise AssertionError(
            f"{name}: parity failed; max_abs={max_abs:.9g}, "
            f"max_rel={max_rel:.9g}, first_mismatch={index}, "
            f"actual={actual[index]!r}, expected={expected[index]!r}"
        )
    return max_abs, max_rel


def _load_reference_head(checkpoint: Path) -> QuantumStressHead:
    head = QuantumStressHead(in_dim=128).to(torch.device("cpu"))
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    head.load_state_dict(state, strict=True)
    head.eval()
    return head


def _direct_head_logits(
    head: QuantumStressHead, pooled: np.ndarray
) -> np.ndarray:
    logits_batches = []
    with torch.no_grad():
        for start in range(0, len(pooled), 16):
            batch = torch.from_numpy(
                np.ascontiguousarray(pooled[start : start + 16], dtype=np.float32)
            )
            logits, _, _ = head(batch)
            logits_batches.append(logits.cpu().numpy())
    return np.concatenate(logits_batches).astype(np.float32, copy=False)


class _PooledValidationSubset(torch.utils.data.Dataset):
    """Validation-only view accepted by the repository's existing evaluator."""

    def __init__(
        self, pooled: np.ndarray, labels: np.ndarray, subjects: np.ndarray
    ) -> None:
        self.pooled = np.asarray(pooled)
        self.labels = np.asarray(labels)
        self.subjects = np.asarray(subjects).astype(str)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int):
        features = torch.from_numpy(
            np.asarray(self.pooled[index], dtype=np.float32)
        )
        label = torch.tensor(int(self.labels[index]), dtype=torch.long)
        return features, label


def _open_npz_member_memmap(npz_path: Path, member_name: str) -> np.memmap:
    """Memory-map one uncompressed .npy member without loading the full archive."""
    with zipfile.ZipFile(npz_path) as archive:
        member = archive.getinfo(f"{member_name}.npy")
        if member.compress_type != zipfile.ZIP_STORED:
            raise ValueError(f"{member_name}.npy is compressed; selective mmap unavailable")
        with npz_path.open("rb") as stream:
            stream.seek(member.header_offset)
            local_header = stream.read(30)
            if local_header[:4] != b"PK\x03\x04":
                raise ValueError(f"Invalid ZIP local header for {member_name}.npy")
            name_length, extra_length = struct.unpack_from("<HH", local_header, 26)
            stream.seek(member.header_offset + 30 + name_length + extra_length)
            version = np.lib.format.read_magic(stream)
            if version == (1, 0):
                shape, fortran_order, dtype = np.lib.format.read_array_header_1_0(
                    stream
                )
            elif version == (2, 0):
                shape, fortran_order, dtype = np.lib.format.read_array_header_2_0(
                    stream
                )
            else:
                raise ValueError(
                    f"Unsupported NPY format {version} for {member_name}.npy"
                )
            payload_offset = stream.tell()
    return np.memmap(
        npz_path,
        mode="r",
        dtype=dtype,
        offset=payload_offset,
        shape=shape,
        order="F" if fortran_order else "C",
    )


class TestFromStoredDenoised(unittest.TestCase):
    def test_two_validation_subjects_stage_parity(self) -> None:
        split = np.load(PROCESSED / "stew_subject_split.npz", allow_pickle=True)
        validation_subjects = split["val"].astype(str)
        self.assertGreaterEqual(len(validation_subjects), 2)
        selected_subjects = validation_subjects[:2]

        with np.load(
            PROCESSED / "stew_eeg_denoised_metadata.npz", allow_pickle=True
        ) as metadata:
            all_subjects = metadata["subject_ids"].astype(str)

        denoised_store = np.load(PROCESSED / "stew_eeg_denoised.npy", mmap_mode="r")
        faslt_store = np.load(PROCESSED / "stew_faslt_features.npy", mmap_mode="r")
        logged_store = np.load(
            PROCESSED / "stew_faslt_features_log.npy", mmap_mode="r"
        )
        standardized_store = np.load(
            PROCESSED / "stew_faslt_features_standardized.npy", mmap_mode="r"
        )
        branch_dir = PROCESSED / "branch_features"
        sequence_dir = PROCESSED / "sequences"
        pooled_dir = PROCESSED / "pooled_features"
        val_global_indices = np.load(
            branch_dir / "stew_global_indices_val.npy", mmap_mode="r"
        )
        val_labels = np.load(branch_dir / "stew_labels_val.npy", mmap_mode="r")
        conv_feature_store = np.load(
            branch_dir / "stew_convmixer_features_val.npy", mmap_mode="r"
        )
        efficientnet_feature_store = np.load(
            branch_dir / "stew_efficientnet_features_val.npy", mmap_mode="r"
        )
        conv_sequence_store = np.load(
            sequence_dir / "stew_convmixer_seq_val.npy", mmap_mode="r"
        )
        efficientnet_sequence_store = np.load(
            sequence_dir / "stew_efficientnet_seq_val.npy", mmap_mode="r"
        )
        sequence_labels = np.load(
            sequence_dir / "stew_labels_seq_val.npy", mmap_mode="r"
        )
        sequence_subjects = np.load(
            sequence_dir / "stew_subjects_seq_val.npy", mmap_mode="r"
        ).astype(str)
        pooled_store = np.load(pooled_dir / "stew_pooled_val.npy", mmap_mode="r")
        pooled_labels = np.load(pooled_dir / "stew_labels_val.npy", mmap_mode="r")
        pooled_subjects = np.load(
            pooled_dir / "stew_subjects_val.npy", mmap_mode="r"
        ).astype(str)

        inference = STEWInference()
        reference_head = _load_reference_head(
            inference.release_dir / "quantum_head_stew_best.pt"
        )
        error_summary: dict[str, tuple[float, float]] = {}
        display_names = {
            "faslt_features": "FASLT",
            "faslt_log": "FASLT log1p",
            "faslt_standardized": "FASLT standardized",
            "convmixer_features": "ConvMixer features",
            "efficientnet_features": "EfficientNet features",
            "convmixer_sequences": "ConvMixer sequences",
            "efficientnet_sequences": "EfficientNet sequences",
            "pooled_features": "pooled 128-d",
            "vqc_logits": "VQC logits (derived reference)",
        }
        pipeline_labels: dict[tuple[str, int], int] = {}

        for subject_id in selected_subjects:
            subject_number = int(subject_id.removeprefix("STEW"))
            for phase, label in (("lo", 0), ("hi", 1)):
                val_subject_ids = all_subjects[val_global_indices]
                val_positions = np.flatnonzero(
                    (val_subject_ids == subject_id) & (val_labels == label)
                )
                global_indices = np.asarray(val_global_indices[val_positions])
                self.assertEqual(
                    len(global_indices),
                    149,
                    f"{subject_id}/{phase}: expected 149 stored denoised epochs",
                )

                sequence_mask = (
                    (sequence_subjects == subject_id) & (sequence_labels == label)
                )
                pooled_mask = (
                    (pooled_subjects == subject_id) & (pooled_labels == label)
                )
                expected_pooled = np.asarray(pooled_store[pooled_mask])
                expected_logits = _direct_head_logits(
                    reference_head, expected_pooled
                )

                def compare_stage(name: str, actual: np.ndarray) -> None:
                    absolute_error, relative_error = _check_stage(
                        f"{subject_id}/{phase}/{display_names[name]}",
                        actual,
                        expected_stages[name],
                    )
                    previous = error_summary.get(name, (0.0, 0.0))
                    error_summary[name] = (
                        max(previous[0], absolute_error),
                        max(previous[1], relative_error),
                    )

                denoised = np.asarray(denoised_store[global_indices])
                faslt = inference.extract_faslt(denoised)
                expected_stages = {
                    "faslt_features": faslt_store[global_indices],
                }
                compare_stage("faslt_features", faslt)

                logged, standardized = inference.transform_faslt(faslt)
                expected_stages["faslt_log"] = logged_store[global_indices]
                compare_stage("faslt_log", logged)
                expected_stages["faslt_standardized"] = standardized_store[
                    global_indices
                ]
                compare_stage("faslt_standardized", standardized)

                conv_features, efficientnet_features = (
                    inference.extract_branch_features(denoised, standardized)
                )
                expected_stages["convmixer_features"] = conv_feature_store[
                    val_positions
                ]
                compare_stage("convmixer_features", conv_features)
                expected_stages["efficientnet_features"] = (
                    efficientnet_feature_store[val_positions]
                )
                compare_stage("efficientnet_features", efficientnet_features)

                conv_sequences, efficientnet_sequences = inference.build_windows(
                    conv_features, efficientnet_features
                )
                expected_stages["convmixer_sequences"] = conv_sequence_store[
                    sequence_mask
                ]
                compare_stage("convmixer_sequences", conv_sequences)
                expected_stages["efficientnet_sequences"] = (
                    efficientnet_sequence_store[sequence_mask]
                )
                compare_stage("efficientnet_sequences", efficientnet_sequences)

                scores = inference.score_windows(
                    conv_sequences, efficientnet_sequences
                )
                expected_stages["pooled_features"] = expected_pooled
                compare_stage("pooled_features", scores.pooled_features)
                expected_stages["vqc_logits"] = expected_logits
                compare_stage("vqc_logits", scores.logits)
                pipeline_labels[(subject_id, label)] = scores.result.label

        from train_vqc_stew import subject_level_eval

        selected_pool_mask = np.isin(pooled_subjects, selected_subjects)
        validation_subset = _PooledValidationSubset(
            np.asarray(pooled_store[selected_pool_mask]),
            np.asarray(pooled_labels[selected_pool_mask]),
            pooled_subjects[selected_pool_mask],
        )
        evaluation_output = StringIO()
        with redirect_stdout(evaluation_output):
            subject_level_eval(reference_head, validation_subset)
        evaluation_text = evaluation_output.getvalue()
        reference_labels = {
            (subject, int(true_label)): int(predicted_label)
            for subject, true_label, predicted_label in EVALUATION_LINE.findall(
                evaluation_text
            )
        }
        self.assertEqual(
            len(reference_labels),
            len(pipeline_labels),
            "Existing evaluator did not report all four selected subject/label pairs",
        )
        print("Existing subject-level evaluator output:")
        print(evaluation_text.strip().encode("ascii", "backslashreplace").decode("ascii"))
        for key, actual_label in pipeline_labels.items():
            self.assertIn(key, reference_labels)
            self.assertEqual(
                actual_label,
                reference_labels[key],
                f"{key[0]}/label={key[1]} subject-level hard-label mismatch",
            )
            print(
                f"{key[0]}/label={key[1]}/subject-level hard label: "
                f"exact match ({actual_label})"
            )

        print("Aggregated parity errors across the four validation recordings:")
        print("stage\tmax_abs\tmax_rel")
        for name, (max_abs, max_rel) in error_summary.items():
            print(f"{display_names[name]}\t{max_abs:.9g}\t{max_rel:.9g}")


class TestFromRaw(unittest.TestCase):
    raw_skip_count = 0

    @classmethod
    def tearDownClass(cls) -> None:
        print(f"Raw-input test skip count: {cls.raw_skip_count}")

    def test_two_validation_subjects_from_raw(self) -> None:
        split = np.load(PROCESSED / "stew_subject_split.npz", allow_pickle=True)
        selected_subjects = split["val"].astype(str)[:2]
        with np.load(
            PROCESSED / "stew_eeg_denoised_metadata.npz", allow_pickle=True
        ) as metadata:
            all_subjects = metadata["subject_ids"].astype(str)
            all_labels = metadata["y"]

        inference = STEWInference()
        raw_dir = Path(os.environ.get("STEW_RAW_DIR", inference.default_raw_dir))
        first_subject_number = int(selected_subjects[0].removeprefix("STEW"))
        try:
            first_raw = inference.load_recording(
                first_subject_number, "lo", raw_dir=raw_dir
            )
        except OSError as exc:
            type(self).raw_skip_count += 1
            self.skipTest(
                f"STEW raw folder/file is unreadable at {raw_dir}: "
                f"{type(exc).__name__}: {exc}"
            )

        epochs_archive = PROCESSED / "stew_eeg_epochs.npz"
        with np.load(epochs_archive, allow_pickle=True) as stored:
            epoch_subjects = stored["subject_ids"].astype(str)
            epoch_labels = stored["y"]
        self.assertTrue(
            np.array_equal(epoch_subjects, all_subjects)
            and np.array_equal(epoch_labels, all_labels),
            "Raw-epoch archive metadata does not align with denoised metadata",
        )
        normalized_store = _open_npz_member_memmap(epochs_archive, "X")
        denoised_store = np.load(PROCESSED / "stew_eeg_denoised.npy", mmap_mode="r")

        for subject_id in selected_subjects:
            subject_number = int(subject_id.removeprefix("STEW"))
            for phase, label in (("lo", 0), ("hi", 1)):
                raw = (
                    first_raw
                    if subject_id == selected_subjects[0] and phase == "lo"
                    else inference.load_recording(
                        subject_number, phase, raw_dir=raw_dir
                    )
                )
                self.assertEqual(raw.info["sfreq"], 128.0)
                self.assertEqual(raw.ch_names, [
                    "AF3", "F7", "F3", "FC5", "T7", "P7", "O1",
                    "O2", "P8", "T8", "FC6", "F4", "F8", "AF4",
                ])

                global_indices = np.flatnonzero(
                    (all_subjects == subject_id) & (all_labels == label)
                )
                self.assertEqual(len(global_indices), 149)
                expected_epochs = np.asarray(normalized_store[global_indices])
                expected_denoised = np.asarray(denoised_store[global_indices])

                def report_raw_stage(name: str, values: np.ndarray) -> None:
                    if name in ("filtered_data", "epochs"):
                        self.assertTrue(
                            np.all(np.isfinite(values)),
                            f"{subject_id}/{phase}/{name}: non-finite values",
                        )
                        print(
                            f"{subject_id}/{phase}/{name}: "
                            f"shape={values.shape}, all finite (no saved intermediate)"
                        )
                    elif name == "normalized_epochs":
                        _check_stage(
                            f"{subject_id}/{phase}/normalized epochs",
                            values,
                            expected_epochs,
                        )
                    elif name == "denoised_epochs":
                        _check_stage(
                            f"{subject_id}/{phase}/SWT denoised epochs",
                            values,
                            expected_denoised,
                        )

                inference.prepare_recording(raw, stage_callback=report_raw_stage)
