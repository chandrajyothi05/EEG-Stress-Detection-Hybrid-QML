"""
swt_denoise_stew.py

STEW-specific SWT denoising, reusing swt_denoise.py's core functions
(swt_denoise_channel, swt_denoise_epoch) completely unchanged -- only
the DenoiseConfig.level and file paths differ from EEGMAT's version.

WHY level=3 instead of EEGMAT's level=4: each SWT level halves the
frequency band it covers. At EEGMAT's 500Hz (Nyquist=250Hz), level=4
splits into detail bands landing around EEG's meaningful ~0-40Hz range.
At STEW's 128Hz (Nyquist=64Hz), keeping level=4 would over-split into
bands too fine to cover the same absolute Hz ranges -- level=3 instead
gives: Approx 0-8Hz, D3 8-16Hz, D2 16-32Hz, D1 32-64Hz, which better
matches check_stew_psd.py's observed power distribution (heavily
concentrated below ~13Hz, decaying smoothly to 64Hz) with the same
"catch high-frequency noise in the topmost detail band" logic EEGMAT's
level=4 relied on.
"""

from pathlib import Path
from dataclasses import dataclass

import numpy as np

from swt_denoise import swt_denoise_epoch, DenoiseConfig

IN_PATH = Path("data/processed/stew_eeg_epochs.npz")
OUT_PATH = Path("data/processed/stew_eeg_denoised.npy")
META_OUT_PATH = Path("data/processed/stew_eeg_denoised_metadata.npz")

STEW_DENOISE_CONFIG = DenoiseConfig(wavelet="db4", level=3, threshold_mode="soft")


if __name__ == "__main__":
    data = np.load(IN_PATH, allow_pickle=True)
    X, y, subject_ids = data["X"], data["y"], data["subject_ids"]
    print(f"Input X shape: {X.shape}")
    print(f"Using DenoiseConfig: {STEW_DENOISE_CONFIG}")

    n_epochs = X.shape[0]
    batch_size = 200

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    denoised_memmap = np.lib.format.open_memmap(
        OUT_PATH, mode="w+", dtype=np.float32, shape=X.shape
    )

    for start in range(0, n_epochs, batch_size):
        end = min(start + batch_size, n_epochs)
        for i in range(start, end):
            denoised_memmap[i] = swt_denoise_epoch(X[i], STEW_DENOISE_CONFIG)
        print(f"Denoised epochs {start}-{end-1} / {n_epochs}")

    denoised_memmap.flush()
    print(f"Saved denoised data to {OUT_PATH}")

    np.savez(META_OUT_PATH, y=y, subject_ids=subject_ids)
    print(f"Saved metadata to {META_OUT_PATH}")

    print(f"Final denoised shape: {denoised_memmap.shape}")