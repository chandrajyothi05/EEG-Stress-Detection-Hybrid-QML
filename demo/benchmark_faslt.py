"""Time the existing STEW FASLT implementation on 20 training epochs."""

from __future__ import annotations

import multiprocessing
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from preprocessing.extract_faslt_full_stew import process_one_epoch  # noqa: E402

DATA_PATH = ROOT / "data" / "processed" / "stew_eeg_denoised.npy"
META_PATH = ROOT / "data" / "processed" / "stew_eeg_denoised_metadata.npz"
SPLIT_PATH = ROOT / "data" / "processed" / "stew_subject_split.npz"
N_EPOCHS = 20


def load_training_epochs() -> np.ndarray:
    """Load the first 20 stored epochs belonging to training subjects only."""
    for path in (DATA_PATH, META_PATH, SPLIT_PATH):
        if not path.is_file():
            raise FileNotFoundError(f"Required STEW input is missing: {path}")

    metadata = np.load(META_PATH, allow_pickle=True)
    split = np.load(SPLIT_PATH, allow_pickle=True)
    train_subjects = split["train"]
    subject_ids = metadata["subject_ids"]
    train_indices = np.flatnonzero(np.isin(subject_ids, train_subjects))
    if train_indices.size < N_EPOCHS:
        raise ValueError(
            f"Expected at least {N_EPOCHS} training-subject epochs, "
            f"found {train_indices.size}"
        )

    epochs = np.load(DATA_PATH, mmap_mode="r")
    if epochs.ndim != 3:
        raise ValueError(f"Expected epoch array shape (N, C, T), got {epochs.shape}")
    selected = np.asarray(epochs[train_indices[:N_EPOCHS]])
    if selected.shape[0] != N_EPOCHS:
        raise ValueError(f"Expected {N_EPOCHS} selected epochs, got {selected.shape[0]}")
    return selected


def main() -> None:
    epochs = load_training_epochs()
    core_count = multiprocessing.cpu_count()
    workers = min(max(1, core_count - 1), N_EPOCHS)

    started = time.perf_counter()
    for epoch in epochs:
        process_one_epoch(epoch)
    serial_seconds = time.perf_counter() - started

    started = time.perf_counter()
    with multiprocessing.Pool(processes=workers) as pool:
        pool.map(process_one_epoch, epochs)
    parallel_seconds = time.perf_counter() - started

    print(f"Epochs: {N_EPOCHS} (training subjects only)")
    print(f"CPU cores reported: {core_count}")
    print(f"Multiprocessing workers: {workers}")
    print(f"Serial total: {serial_seconds:.3f} s")
    print(f"Serial per epoch: {serial_seconds / N_EPOCHS:.3f} s")
    print(f"Multiprocessing total (including pool startup): {parallel_seconds:.3f} s")
    print(f"Multiprocessing per epoch: {parallel_seconds / N_EPOCHS:.3f} s")


if __name__ == "__main__":
    main()
