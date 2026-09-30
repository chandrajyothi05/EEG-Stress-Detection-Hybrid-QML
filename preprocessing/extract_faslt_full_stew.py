"""
extract_faslt_full_stew.py

STEW-specific FASLT extraction, reusing faslt.py's faslt_multichannel()
completely unchanged -- only fs=128 (vs EEGMAT's fs=500) and the
input/output paths differ. freqs=linspace(1,40,40), c1=3, order_min=1,
order_max=11 are kept identical to EEGMAT's config: faslt.py's duration
calculations are expressed in physical seconds before converting to
samples via fs, so this frequency range is equally valid at STEW's 64Hz
Nyquist (well within it) with no code changes needed -- see chat
discussion for the full reasoning.

Expected to run noticeably FASTER than EEGMAT's ~56 min extraction:
STEW's epochs are shorter (256 vs 1000 samples) and kernels need fewer
samples to represent the same real-world wavelet duration at 128Hz vs
500Hz, though STEW has more total epochs (14304 vs 8604) partially
offsetting that. Rough estimate: ~20-30 minutes, but this is an
estimate, not a guarantee -- keep an eye on the per-epoch progress log.
"""

from pathlib import Path
import time
import numpy as np
from multiprocessing import Pool, cpu_count

from faslt import faslt_multichannel

IN_PATH = Path("data/processed/stew_eeg_denoised.npy")
META_PATH = Path("data/processed/stew_eeg_denoised_metadata.npz")
OUT_PATH = Path("data/processed/stew_faslt_features.npy")

FS = 128.0
FREQS = np.linspace(1, 40, 40)
C1 = 3.0
ORDER_MIN = 1.0
ORDER_MAX = 11.0


def process_one_epoch(epoch_data: np.ndarray) -> np.ndarray:
    """epoch_data: (n_channels, n_samples) -> (n_channels, len(FREQS), n_samples)"""
    _, stack = faslt_multichannel(
        epoch_data, fs=FS, freqs=FREQS, c1=C1, order_min=ORDER_MIN, order_max=ORDER_MAX
    )
    return stack.astype(np.float32)


if __name__ == "__main__":
    X = np.load(IN_PATH, mmap_mode="r")  # (14304, 14, 256)
    meta = np.load(META_PATH, allow_pickle=True)
    y, subject_ids = meta["y"], meta["subject_ids"]

    n_epochs, n_channels, n_samples = X.shape
    out_shape = (n_epochs, n_channels, len(FREQS), n_samples)
    print(f"Input shape: {X.shape} -> output shape: {out_shape}")
    print(f"FS={FS}, FREQS={FREQS.min()}-{FREQS.max()}Hz ({len(FREQS)} bins), "
          f"c1={C1}, order_min={ORDER_MIN}, order_max={ORDER_MAX}")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    out_memmap = np.lib.format.open_memmap(OUT_PATH, mode="w+", dtype=np.float32, shape=out_shape)

    n_workers = max(1, cpu_count() - 1)
    print(f"Using {n_workers} worker processes")

    t0 = time.time()
    batch_size = 200
    with Pool(n_workers) as pool:
        for start in range(0, n_epochs, batch_size):
            end = min(start + batch_size, n_epochs)
            batch = [np.array(X[i]) for i in range(start, end)]  # materialize from memmap
            results = pool.map(process_one_epoch, batch)
            for i, res in zip(range(start, end), results):
                out_memmap[i] = res
            elapsed = time.time() - t0
            rate = (end) / elapsed
            eta_min = (n_epochs - end) / rate / 60 if rate > 0 else float("nan")
            print(f"Processed epochs {start}-{end-1} / {n_epochs} "
                  f"({elapsed:.0f}s elapsed, ETA {eta_min:.1f} min)")

    out_memmap.flush()
    print(f"\nSaved FASLT features to {OUT_PATH}")

    # Sanity checks, matching the project's established convention
    sample_check = np.array(out_memmap[:50])
    print(f"NaN check (first 50 epochs): {np.isnan(sample_check).any()}")
    print(f"Inf check (first 50 epochs): {np.isinf(sample_check).any()}")
    print(f"Value range (first 50 epochs): [{sample_check.min():.4f}, {sample_check.max():.4f}]")
    print(f"Final shape: {out_memmap.shape}")
    print(f"Aligned with y ({y.shape}) and subject_ids ({subject_ids.shape}): "
          f"{out_memmap.shape[0] == len(y) == len(subject_ids)}")