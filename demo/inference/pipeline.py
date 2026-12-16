"""CPU inference wrapper for the frozen STEW Bi-LSTM + VQC pipeline."""

from __future__ import annotations

import hashlib
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from types import FunctionType
from typing import Any, Callable

import numpy as np
import torch
import torchvision.transforms as transforms

from build_sequences_stew import STRIDE, WINDOW_LEN, contiguous_blocks
from models.bilstm_attention import FusionBiLSTMAttention
from models.convmixer import ConvMixer
from models.efficientnet_branch import EfficientNetBranch
from models.quantum_head import QuantumStressHead
from preprocessing.azimuthal_stew import (
    STEW_CH_NAMES,
    epoch_to_image_stew,
    get_2d_electrode_positions,
)
from preprocessing.extract_faslt_full_stew import process_one_epoch
from preprocessing.swt_denoise import swt_denoise_epoch

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RELEASE_DIR = Path(__file__).resolve().parents[1] / "release"
ARTIFACT_NAMES = (
    "convmixer_stew_best.pt",
    "efficientnet_stew_partial_unfreeze_best.pt",
    "bilstm_attention_stew_best.pt",
    "quantum_head_stew_best.pt",
    "stew_faslt_standardize_stats.npz",
)


@dataclass(frozen=True)
class InferenceResult:
    label: int
    mean_prob_task: float
    votes_task: int
    votes_rest: int
    n_windows: int
    runtime_s: float
    window_probs: tuple[float, ...]
    window_z0: tuple[float, ...]
    window_z1: tuple[float, ...]


@dataclass(frozen=True)
class WindowScores:
    pooled_features: np.ndarray
    logits: np.ndarray
    probabilities: np.ndarray
    quantum_values: np.ndarray
    window_labels: np.ndarray
    result: InferenceResult


def _import_stew_preprocessing() -> tuple[Any, Any, Any, Any, Any, Any, Path]:
    """Load existing STEW helpers whose legacy imports expect this path."""
    preprocessing_path = str(REPOSITORY_ROOT / "preprocessing")
    added_path = preprocessing_path not in sys.path
    if added_path:
        sys.path.insert(0, preprocessing_path)
    try:
        from filtering import apply_filters
        from load_stew import STEW_FILTER_CONFIG, load_stew_file
        from load_stew import STEW_DIR
        from segmentation import EpochConfig, epoch_raw, normalize_epochs
        from swt_denoise_stew import STEW_DENOISE_CONFIG
    finally:
        if added_path:
            sys.path.remove(preprocessing_path)
    return (
        apply_filters,
        STEW_FILTER_CONFIG,
        load_stew_file,
        EpochConfig,
        (epoch_raw, normalize_epochs),
        STEW_DENOISE_CONFIG,
        Path(STEW_DIR),
    )


class STEWInference:
    """Load frozen release artifacts and score one STEW recording on CPU."""

    def __init__(self, release_dir: Path | str = DEFAULT_RELEASE_DIR):
        self.release_dir = Path(release_dir)
        self.device = torch.device("cpu")

        (
            self._apply_filters,
            self._filter_config,
            self._load_stew_file,
            self._epoch_config,
            epoch_helpers,
            self._denoise_config,
            self.default_raw_dir,
        ) = _import_stew_preprocessing()
        self._epoch_raw, self._normalize_epochs = epoch_helpers

        manifest_path = self.release_dir / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        artifacts = {entry["name"]: entry for entry in manifest["artifacts"]}
        self._verify_artifacts(artifacts)

        stats_path = self.release_dir / "stew_faslt_standardize_stats.npz"
        with np.load(stats_path, allow_pickle=False) as stats:
            self._mean = np.asarray(stats["mean"], dtype=np.float32)
            self._std = np.asarray(stats["std"], dtype=np.float32)
        if self._mean.shape != (1, 14, 1, 1) or self._std.shape != (1, 14, 1, 1):
            raise ValueError(
                "STEW FASLT standardization stats must have shape (1, 14, 1, 1)"
            )
        if np.any(self._std == 0):
            raise ValueError("STEW FASLT standardization stats contain zero standard deviations")

        self.convmixer = ConvMixer(in_channels=14).to(self.device)
        self.efficientnet = EfficientNetBranch(pretrained=False).to(self.device)
        self.sequence_model = FusionBiLSTMAttention().to(self.device)
        self.quantum_head = QuantumStressHead(in_dim=128).to(self.device)

        self._load_state(self.convmixer, "convmixer_stew_best.pt")
        self._load_state(self.efficientnet, "efficientnet_stew_partial_unfreeze_best.pt")
        self._load_state(self.sequence_model, "bilstm_attention_stew_best.pt")
        self._load_state(self.quantum_head, "quantum_head_stew_best.pt")

        self._positions = get_2d_electrode_positions(STEW_CH_NAMES)
        self._image_transform = transforms.Compose(
            [
                transforms.Resize((224, 224), antialias=True),
                transforms.Normalize(
                    mean=(0.485, 0.456, 0.406),
                    std=(0.229, 0.224, 0.225),
                ),
            ]
        )

    def _verify_artifacts(self, artifacts: dict[str, dict[str, str]]) -> None:
        for name in ARTIFACT_NAMES:
            if name not in artifacts:
                raise ValueError(f"Release manifest is missing artifact {name!r}")
            path = self.release_dir / artifacts[name]["release_path"]
            if not path.is_file():
                raise FileNotFoundError(f"Release artifact is missing: {path}")
            digest = hashlib.sha256(path.read_bytes()).hexdigest().upper()
            if digest != artifacts[name]["sha256"].upper():
                raise ValueError(f"SHA-256 mismatch for release artifact {path}")

    def _load_state(self, model: torch.nn.Module, name: str) -> None:
        path = self.release_dir / name
        state = torch.load(path, map_location=self.device, weights_only=True)
        model.load_state_dict(state, strict=True)
        model.eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)

    def load_recording(
        self,
        subject_number: int,
        phase: str,
        raw_dir: Path | str | None = None,
    ):
        """Load an existing STEW `lo` or `hi` recording using the project loader."""
        if raw_dir is None:
            return self._load_stew_file(subject_number, phase)
        globals_copy = self._load_stew_file.__globals__.copy()
        globals_copy["STEW_DIR"] = Path(raw_dir)
        loader = FunctionType(
            self._load_stew_file.__code__,
            globals_copy,
            self._load_stew_file.__name__,
            self._load_stew_file.__defaults__,
            self._load_stew_file.__closure__,
        )
        return loader(subject_number, phase)

    def prepare_recording(
        self,
        raw,
        stage_callback: Callable[[str, np.ndarray], None] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Apply the existing STEW filter, epoch, normalization, and SWT steps."""
        filtered = self._apply_filters(raw, self._filter_config)
        if stage_callback is not None:
            stage_callback("filtered_data", filtered.get_data())
        epochs = self._epoch_raw(filtered, self._epoch_config())
        if stage_callback is not None:
            stage_callback("epochs", epochs)
        epochs = self._normalize_epochs(epochs)
        if stage_callback is not None:
            stage_callback("normalized_epochs", epochs)
        denoised = np.stack(
            [swt_denoise_epoch(epoch, self._denoise_config) for epoch in epochs]
        ).astype(np.float32, copy=False)
        if stage_callback is not None:
            stage_callback("denoised_epochs", denoised)
        return epochs, denoised

    @staticmethod
    def extract_faslt(denoised_epochs: np.ndarray) -> np.ndarray:
        """Run the existing per-epoch FASLT function serially."""
        if denoised_epochs.ndim != 3 or denoised_epochs.shape[1] != 14:
            raise ValueError("Expected STEW epochs with shape (N, 14, samples)")
        return np.stack(
            [process_one_epoch(epoch) for epoch in denoised_epochs]
        ).astype(np.float32, copy=False)

    def transform_faslt(
        self, faslt_features: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Apply the batch scripts' log1p and saved train-only standardization."""
        if faslt_features.ndim != 4 or faslt_features.shape[1] != 14:
            raise ValueError("Expected FASLT features with shape (N, 14, frequencies, samples)")
        if np.any(faslt_features <= -1):
            raise ValueError("FASLT values must be greater than -1 for log1p")
        logged = np.log1p(faslt_features).astype(np.float32, copy=False)
        standardized = ((logged - self._mean) / self._std).astype(
            np.float32, copy=False
        )
        return logged, standardized

    def extract_branch_features(
        self, denoised_epochs: np.ndarray, standardized_faslt: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Extract ConvMixer and azimuthal/EfficientNet features in eval mode."""
        if len(denoised_epochs) != len(standardized_faslt):
            raise ValueError("Denoised epochs and standardized FASLT rows are misaligned")

        images = np.stack(
            [
                epoch_to_image_stew(epoch, self._positions)
                for epoch in denoised_epochs
            ]
        ).astype(np.float32, copy=False)

        conv_features: list[np.ndarray] = []
        efficientnet_features: list[np.ndarray] = []
        batch_size = 32
        self.convmixer.eval()
        self.efficientnet.eval()
        with torch.no_grad():
            for start in range(0, len(standardized_faslt), batch_size):
                end = min(start + batch_size, len(standardized_faslt))
                conv_batch = torch.from_numpy(
                    np.ascontiguousarray(standardized_faslt[start:end])
                ).to(self.device, dtype=torch.float32)
                _, conv_feature = self.convmixer(conv_batch)
                conv_features.append(conv_feature.cpu().numpy())

                image_batch = torch.stack(
                    [
                        self._image_transform(torch.from_numpy(image))
                        for image in images[start:end]
                    ]
                ).to(self.device, dtype=torch.float32)
                _, efficientnet_feature = self.efficientnet(image_batch)
                efficientnet_features.append(efficientnet_feature.cpu().numpy())

        return (
            np.concatenate(conv_features).astype(np.float32, copy=False),
            np.concatenate(efficientnet_features).astype(np.float32, copy=False),
        )

    @staticmethod
    def build_windows(
        conv_features: np.ndarray, efficientnet_features: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Build windows for one recording using the existing block/window rules."""
        if len(conv_features) != len(efficientnet_features):
            raise ValueError("Branch feature rows are misaligned")
        if len(conv_features) == 0:
            raise ValueError("Cannot build windows from an empty recording")
        subjects = np.zeros(len(conv_features), dtype=np.int8)
        labels = np.zeros(len(conv_features), dtype=np.int8)
        conv_windows: list[np.ndarray] = []
        efficientnet_windows: list[np.ndarray] = []
        for start, end, _, _ in contiguous_blocks(subjects, labels):
            if end - start < WINDOW_LEN:
                raise ValueError(
                    f"Recording has fewer than {WINDOW_LEN} epochs for one window"
                )
            for window_start in range(start, end - WINDOW_LEN + 1, STRIDE):
                window_end = window_start + WINDOW_LEN
                conv_windows.append(conv_features[window_start:window_end])
                efficientnet_windows.append(
                    efficientnet_features[window_start:window_end]
                )
        return (
            np.stack(conv_windows).astype(np.float32, copy=False),
            np.stack(efficientnet_windows).astype(np.float32, copy=False),
        )

    def score_windows(
        self, conv_sequences: np.ndarray, efficientnet_sequences: np.ndarray
    ) -> WindowScores:
        """Score windows and apply majority vote, assigning ties to rest."""
        if len(conv_sequences) != len(efficientnet_sequences):
            raise ValueError("Sequence modalities are misaligned")

        pooled_batches: list[np.ndarray] = []
        self.sequence_model.eval()
        with torch.no_grad():
            for start in range(0, len(conv_sequences), 32):
                end = min(start + 32, len(conv_sequences))
                conv = torch.from_numpy(
                    np.ascontiguousarray(conv_sequences[start:end])
                ).to(self.device, dtype=torch.float32)
                efficientnet = torch.from_numpy(
                    np.ascontiguousarray(efficientnet_sequences[start:end])
                ).to(self.device, dtype=torch.float32)
                _, pooled, _ = self.sequence_model(conv, efficientnet)
                pooled_batches.append(pooled.cpu().numpy())
        pooled_features = np.concatenate(pooled_batches).astype(
            np.float32, copy=False
        )

        logits_batches: list[np.ndarray] = []
        quantum_batches: list[np.ndarray] = []
        self.quantum_head.eval()
        with torch.no_grad():
            for start in range(0, len(pooled_features), 16):
                pooled = torch.from_numpy(
                    np.ascontiguousarray(pooled_features[start : start + 16])
                ).to(self.device, dtype=torch.float32)
                logits, quantum_values, _ = self.quantum_head(pooled)
                logits_batches.append(logits.cpu().numpy())
                quantum_batches.append(quantum_values.cpu().numpy())
        logits = np.concatenate(logits_batches).astype(np.float32, copy=False)
        quantum_values = np.concatenate(quantum_batches).astype(
            np.float32, copy=False
        )
        probabilities = torch.softmax(torch.from_numpy(logits), dim=1).numpy()
        window_labels = probabilities.argmax(axis=1).astype(np.int64)
        votes_task = int(np.count_nonzero(window_labels == 1))
        votes_rest = int(np.count_nonzero(window_labels == 0))
        result = InferenceResult(
            label=int(votes_task > votes_rest),
            mean_prob_task=float(probabilities[:, 1].mean()),
            votes_task=votes_task,
            votes_rest=votes_rest,
            n_windows=len(window_labels),
            runtime_s=0.0,
            window_probs=tuple(float(value) for value in probabilities[:, 1]),
            window_z0=tuple(float(value) for value in quantum_values[:, 0]),
            window_z1=tuple(float(value) for value in quantum_values[:, 1]),
        )
        return WindowScores(
            pooled_features=pooled_features,
            logits=logits,
            probabilities=probabilities,
            quantum_values=quantum_values,
            window_labels=window_labels,
            result=result,
        )

    def predict_raw(
        self,
        raw,
        stage_callback: Callable[[str, np.ndarray], None] | None = None,
    ) -> tuple[InferenceResult, dict[str, np.ndarray]]:
        """Run the complete frozen pipeline on one recording."""
        started = time.perf_counter()
        _, denoised = self.prepare_recording(raw)
        if stage_callback is not None:
            stage_callback("denoised_epochs", denoised)

        faslt_features = self.extract_faslt(denoised)
        if stage_callback is not None:
            stage_callback("faslt_features", faslt_features)

        logged, standardized = self.transform_faslt(faslt_features)
        if stage_callback is not None:
            stage_callback("faslt_log", logged)
            stage_callback("faslt_standardized", standardized)

        conv_features, efficientnet_features = self.extract_branch_features(
            denoised, standardized
        )
        if stage_callback is not None:
            stage_callback("convmixer_features", conv_features)
            stage_callback("efficientnet_features", efficientnet_features)

        conv_sequences, efficientnet_sequences = self.build_windows(
            conv_features, efficientnet_features
        )
        if stage_callback is not None:
            stage_callback("convmixer_sequences", conv_sequences)
            stage_callback("efficientnet_sequences", efficientnet_sequences)

        scores = self.score_windows(conv_sequences, efficientnet_sequences)
        if stage_callback is not None:
            stage_callback("pooled_features", scores.pooled_features)
            stage_callback("vqc_logits", scores.logits)
            stage_callback("vqc_probabilities", scores.probabilities)
            stage_callback("vqc_quantum_values", scores.quantum_values)
            stage_callback("window_labels", scores.window_labels)

        result = InferenceResult(
            label=scores.result.label,
            mean_prob_task=scores.result.mean_prob_task,
            votes_task=scores.result.votes_task,
            votes_rest=scores.result.votes_rest,
            n_windows=scores.result.n_windows,
            runtime_s=time.perf_counter() - started,
            window_probs=scores.result.window_probs,
            window_z0=scores.result.window_z0,
            window_z1=scores.result.window_z1,
        )
        stages = {
            "denoised_epochs": denoised,
            "faslt_features": faslt_features,
            "faslt_log": logged,
            "standardized_faslt": standardized,
            "convmixer_features": conv_features,
            "efficientnet_features": efficientnet_features,
            "convmixer_sequences": conv_sequences,
            "efficientnet_sequences": efficientnet_sequences,
            "pooled_features": scores.pooled_features,
            "vqc_logits": scores.logits,
            "vqc_probabilities": scores.probabilities,
            "vqc_quantum_values": scores.quantum_values,
            "window_labels": scores.window_labels,
        }
        return result, stages
