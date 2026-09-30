"""
preprocessing/load_stew.py

Loads the STEW dataset (Lim, Sourina & Wang 2018), parallel to
segmentation.py's EEGMAT loader but adapted for STEW's actual file
format: one subXX_lo.txt (low workload / resting baseline) and one
subXX_hi.txt (high workload / SIMKAP task) per subject, each a plain
space-delimited text file with 14 columns (Emotiv EPOC channels) and
19200 rows (2.5 minutes at 128 Hz), no header row.

Label convention, mirroring segmentation.py's EEGMAT convention:
  lo (low workload / resting) -> 0
  hi (high workload / SIMKAP) -> 1
This is Option A (binary rest-vs-stress-analogous), NOT the paper's
original 3-class (lo/mid/hi) workload scheme -- confirm with your guide
if the 3-class version is specifically required instead.

Channel order: standard Emotiv EPOC 14-channel montage order, as used
in the STEW dataset's own documentation and across the EPOC literature:
AF3, F7, F3, FC5, T7, P7, O1, O2, P8, T8, FC6, F4, F8, AF4
VERIFY THIS against STEW's actual readme/documentation if available --
getting this order wrong would silently mislabel channels and corrupt
the azimuthal topomap step later without an obvious error.

Sampling rate: 128 Hz (confirmed: 19200 rows = 150s = 2.5 min at 128Hz).

Reuses filtering.py's apply_filters() and segmentation.py's
epoch_raw()/normalize_epochs() UNCHANGED, since both are expressed in
seconds/Hz rather than hardcoded sample counts -- only the FilterConfig
VALUES and swt_denoise.py's DenoiseConfig.level need re-tuning for STEW,
which should be done only after running check_stew_psd.py (see that
script) -- do not assume EEGMAT's tuned defaults transfer.
"""

from pathlib import Path
from dataclasses import dataclass

import numpy as np
import mne

from filtering import FilterConfig, apply_filters
from segmentation import EpochConfig, epoch_raw, normalize_epochs

STEW_DIR = Path(r"C:\Users\chand\STEW Dataset\STEW Dataset")
SFREQ = 128.0

# Standard Emotiv EPOC 14-channel order -- VERIFY against STEW's own docs if available.
EPOC_CHANNEL_NAMES = [
    "AF3", "F7", "F3", "FC5", "T7", "P7", "O1", "O2",
    "P8", "T8", "FC6", "F4", "F8", "AF4",
]

PHASE_LABELS = {"lo": 0, "hi": 1}  # lo (resting) -> 0, hi (SIMKAP task) -> 1


def load_stew_file(subject_num: int, phase: str) -> mne.io.RawArray:
    """Loads one subXX_{phase}.txt file into an MNE RawArray.

    Parameters
    ----------
    subject_num : int, e.g. 4 for "sub04"
    phase : "lo" or "hi"
    """
    filename = f"sub{subject_num:02d}_{phase}.txt"
    filepath = STEW_DIR / filename
    if not filepath.exists():
        raise FileNotFoundError(f"STEW file not found: {filepath}")

    data = np.loadtxt(filepath)  # (n_samples, n_channels) = (19200, 14)
    if data.shape[1] != len(EPOC_CHANNEL_NAMES):
        raise ValueError(
            f"{filename}: expected {len(EPOC_CHANNEL_NAMES)} channels, got {data.shape[1]} -- "
            f"check EPOC_CHANNEL_NAMES matches this file's actual column count/order"
        )

    data_t = data.T  # (n_channels, n_samples), matching MNE's expected orientation

    info = mne.create_info(ch_names=EPOC_CHANNEL_NAMES, sfreq=SFREQ, ch_types="eeg")
    raw = mne.io.RawArray(data_t, info, verbose="ERROR")
    return raw


# Finalized from check_stew_psd.py: STEW's "hi" (task) recordings show a
# genuine narrow 50Hz spike (real mains contamination, not pre-filtered
# at the source, unlike EEGMAT) -- apply_notch=True here, differing from
# EEGMAT's apply_notch=False default. h_freq stays None: no evidence of
# a hard low-pass artifact in the PSD (smooth decay throughout, no flat
# noise floor before 64Hz).
STEW_FILTER_CONFIG = FilterConfig(l_freq=0.5, h_freq=None, apply_notch=True, notch_freq=50.0)


def build_subject_dataset(
    subject_num: int,
    filter_config: FilterConfig = STEW_FILTER_CONFIG,
    epoch_config: EpochConfig = EpochConfig(),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Builds (X, y, subject_ids) for ONE STEW subject, combining both
    phases (_lo resting, _hi task) -- mirrors segmentation.py's
    build_subject_dataset() for EEGMAT."""
    X_parts, y_parts = [], []

    for phase, label in PHASE_LABELS.items():
        raw = load_stew_file(subject_num, phase)
        raw = apply_filters(raw, filter_config)  # reused unchanged from filtering.py

        epochs_array = epoch_raw(raw, epoch_config)      # reused unchanged from segmentation.py
        epochs_array = normalize_epochs(epochs_array)     # reused unchanged from segmentation.py

        X_parts.append(epochs_array)
        y_parts.append(np.full(epochs_array.shape[0], label, dtype=int))

    X = np.concatenate(X_parts, axis=0)
    y = np.concatenate(y_parts, axis=0)
    subject_ids = np.full(X.shape[0], f"STEW{subject_num:02d}")

    return X, y, subject_ids


def build_full_stew_dataset(
    subject_nums: list[int] | None = None,
    filter_config: FilterConfig = STEW_FILTER_CONFIG,
    epoch_config: EpochConfig = EpochConfig(),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Builds (X, y, subject_ids) across all STEW subjects found in
    STEW_DIR. Mirrors segmentation.py's build_full_dataset()."""
    if subject_nums is None:
        # Discover which subject numbers actually have BOTH _lo and _hi files present.
        lo_files = sorted(STEW_DIR.glob("sub*_lo.txt"))
        subject_nums = []
        for f in lo_files:
            num = int(f.stem.replace("sub", "").replace("_lo", ""))
            if (STEW_DIR / f"sub{num:02d}_hi.txt").exists():
                subject_nums.append(num)
        print(f"Discovered {len(subject_nums)} subjects with both lo/hi files: {subject_nums}")

    X_all, y_all, ids_all = [], [], []

    for subject_num in subject_nums:
        try:
            X, y, subject_ids = build_subject_dataset(
                subject_num, filter_config=filter_config, epoch_config=epoch_config,
            )
        except FileNotFoundError as e:
            print(f"Skipping subject {subject_num}: {e}")
            continue

        X_all.append(X)
        y_all.append(y)
        ids_all.append(subject_ids)
        print(f"STEW{subject_num:02d}: {X.shape[0]} epochs, labels {np.bincount(y)}")

    X_all = np.concatenate(X_all, axis=0)
    y_all = np.concatenate(y_all, axis=0)
    ids_all = np.concatenate(ids_all, axis=0)

    return X_all, y_all, ids_all


if __name__ == "__main__":
    OUT_PATH = Path("data/processed/stew_eeg_epochs.npz")
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    X, y, subject_ids = build_full_stew_dataset()

    print(f"\nFinal X shape: {X.shape}")
    print(f"Final y shape: {y.shape}, label counts: {np.bincount(y)}")
    print(f"Unique subjects: {len(np.unique(subject_ids))}")

    np.savez(OUT_PATH, X=X, y=y, subject_ids=subject_ids)
    print(f"Saved combined STEW dataset to {OUT_PATH}")