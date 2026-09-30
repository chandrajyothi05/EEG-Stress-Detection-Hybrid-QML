"""
azimuthal_stew.py

STEW-specific azimuthal projection, reusing azimuthal.py's
get_2d_electrode_positions() and interpolate_to_grid() COMPLETELY
UNCHANGED -- both are already parameterized by channel name / values +
positions, not hardcoded to EEGMAT's specific channels or sample rate.

get_2d_electrode_positions(STEW_CH_NAMES) works with zero modifications:
it looks up each name in MNE's standard_1020 (extended 10-10) montage,
and AF3/F7/F3/FC5/T7/P7/O1/O2/P8/T8/FC6/F4/F8/AF4 are all standard names
present in that montage -- confirmed no renaming/mapping needed (unlike
EEGMAT, which needed old->modern name remapping for T3/T4/T5/T6).

TWO real adaptations needed (everything else reused as-is):
  1. FS = 128.0 instead of 500.0 (just a parameter).
  2. Welch's nperseg: EEGMAT's azimuthal.py used nperseg=min(256, len(signal)).
     For EEGMAT's 1000-sample epochs this gives ~6 averaged overlapping
     windows -- a real Welch estimate. For STEW's 256-sample epochs,
     nperseg=min(256,256)=256 means the WHOLE epoch becomes a single
     window with NO averaging at all -- not really Welch's method
     anymore, just one noisy periodogram. Reduced nperseg=128 here to
     recover ~3 averaged windows, trading some frequency resolution
     (now ~1Hz bins instead of ~0.5Hz) for meaningfully lower per-epoch
     PSD variance -- both theta(4-7Hz)/alpha(8-12Hz)/beta(13-30Hz) bands
     are still comfortably resolved at 1Hz bins.

NOTE (not yet addressed, flagged for visual inspection once running):
STEW's 14 channels have sparser, less evenly-distributed scalp coverage
than EEGMAT's 19 (no Fz/Cz/Pz at all) -- griddata's cubic interpolation
may produce larger extrapolated/zero-filled regions at the grid edges.
Check a few output images visually before trusting them blindly.
"""

import numpy as np
from scipy.signal import welch

from preprocessing.azimuthal import get_2d_electrode_positions, interpolate_to_grid, BANDS, GRID_SIZE

STEW_CH_NAMES = [
    "AF3", "F7", "F3", "FC5", "T7", "P7", "O1", "O2",
    "P8", "T8", "FC6", "F4", "F8", "AF4",
]

FS = 128.0
NPERSEG = 128  # reduced from EEGMAT's 256 -- see module docstring


def band_power_stew(signal: np.ndarray, fs: float, band: tuple, nperseg: int = NPERSEG) -> float:
    freqs, psd = welch(signal, fs=fs, nperseg=min(nperseg, len(signal)))
    band_mask = (freqs >= band[0]) & (freqs <= band[1])
    return psd[band_mask].mean()


def epoch_band_powers_stew(epoch: np.ndarray, fs: float = FS) -> dict:
    n_channels = epoch.shape[0]
    powers = {band: np.zeros(n_channels) for band in BANDS}
    for ch in range(n_channels):
        for band_name, band_range in BANDS.items():
            powers[band_name][ch] = band_power_stew(epoch[ch], fs, band_range)
    return powers


def epoch_to_image_stew(epoch: np.ndarray, positions_2d: np.ndarray, fs: float = FS) -> np.ndarray:
    powers = epoch_band_powers_stew(epoch, fs)
    channels = [interpolate_to_grid(powers[band], positions_2d, GRID_SIZE) for band in ("theta", "alpha", "beta")]
    return np.stack(channels, axis=0)  # (3, GRID_SIZE, GRID_SIZE)


if __name__ == "__main__":
    positions_2d = get_2d_electrode_positions(STEW_CH_NAMES)
    print(f"Electrode 2D positions shape: {positions_2d.shape}")
    print(f"Positions:\n{positions_2d}")

    denoised = np.load("data/processed/stew_eeg_denoised.npy", mmap_mode="r")
    one_epoch = np.asarray(denoised[0])

    image = epoch_to_image_stew(one_epoch, positions_2d)
    print(f"\nSingle-epoch image shape: {image.shape} (expect (3, {GRID_SIZE}, {GRID_SIZE}))")
    print(f"Min: {image.min():.4f}, Max: {image.max():.4f}")
    print(f"Fraction of zero-filled pixels (interpolation gaps/extrapolation edges): "
          f"{(image == 0).mean():.3f}")