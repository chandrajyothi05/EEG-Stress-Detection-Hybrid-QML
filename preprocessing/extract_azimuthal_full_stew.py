"""
preprocessing/extract_azimuthal_full_stew.py

Runs the STEW azimuthal projection pipeline across all 14,304 epochs
(48 subjects x 298 epochs). Mirrors extract_azimuthal_full.py exactly,
swapped to azimuthal_stew.py's epoch_to_image_stew()/STEW_CH_NAMES/FS.

Output size: 14304 x 3 x 32 x 32 x float32 ~= 176MB -- still small
enough for a straightforward in-memory loop, no memmap needed.
"""

from pathlib import Path
import numpy as np

from preprocessing.azimuthal_stew import (
    get_2d_electrode_positions,
    epoch_to_image_stew,
    STEW_CH_NAMES,
)

IN_PATH = Path("data/processed/stew_eeg_denoised.npy")
META_PATH = Path("data/processed/stew_eeg_denoised_metadata.npz")
OUT_PATH = Path("data/processed/stew_azimuthal_images.npy")

if __name__ == "__main__":
    positions_2d = get_2d_electrode_positions(STEW_CH_NAMES)
    denoised = np.load(IN_PATH, mmap_mode="r")
    metadata = np.load(META_PATH, allow_pickle=True)

    n_epochs = denoised.shape[0]
    images = np.zeros((n_epochs, 3, 32, 32), dtype=np.float32)

    for i in range(n_epochs):
        epoch = np.asarray(denoised[i])
        images[i] = epoch_to_image_stew(epoch, positions_2d)
        if (i + 1) % 500 == 0 or i == n_epochs - 1:
            print(f"Processed {i + 1}/{n_epochs}")

    np.save(OUT_PATH, images)
    print(f"Saved {OUT_PATH}, shape {images.shape}")

    # NaN/Inf check
    print(f"NaN check: {'FAILED' if np.isnan(images).any() else 'PASSED'}")
    print(f"Inf check: {'FAILED' if np.isinf(images).any() else 'PASSED'}")
    print(f"Global min: {images.min():.4f}, max: {images.max():.4f}")

    # Also worth checking here, since your single-epoch test already flagged it:
    print(f"Global zero-filled fraction: {(images == 0).mean():.3f}")

    # y/subject_ids already in stew_eeg_denoised_metadata.npz -- reuse directly,
    # alignment guaranteed (same source, same order)