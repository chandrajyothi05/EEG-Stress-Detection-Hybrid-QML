"""
standardize_faslt_stew.py

STEW equivalent of standardize_faslt.py: computes per-channel mean/std
from the STEW TRAIN split only (stew_subject_split.npz -- must be built
first via make_stew_split.py), applies to all splits. Same convention
as EEGMAT's version: train-only statistics, applied uniformly, to avoid
any val/test leakage into normalization.
"""

from pathlib import Path
import numpy as np

IN_PATH = Path("data/processed/stew_faslt_features_log.npy")
META_PATH = Path("data/processed/stew_eeg_denoised_metadata.npz")
SPLIT_PATH = Path("data/processed/stew_subject_split.npz")
OUT_PATH = Path("data/processed/stew_faslt_features_standardized.npy")
STATS_OUT_PATH = Path("data/processed/stew_faslt_standardize_stats.npz")


if __name__ == "__main__":
    X = np.load(IN_PATH, mmap_mode="r")  # (n_epochs, n_channels, n_freqs, n_samples)
    meta = np.load(META_PATH, allow_pickle=True)
    split = np.load(SPLIT_PATH, allow_pickle=True)

    subject_ids = meta["subject_ids"]
    train_subjects = split["train"]
    train_mask = np.isin(subject_ids, train_subjects)
    train_idx = np.where(train_mask)[0]

    print(f"Input shape: {X.shape}")
    print(f"Computing stats from {len(train_idx)} train epochs ({len(train_subjects)} subjects)")

    # Per-channel mean/std, computed over (train_epochs, freqs, samples) -- same
    # axis convention as EEGMAT's standardize_faslt.py.
    train_data = np.array(X[train_idx])  # (n_train, n_channels, n_freqs, n_samples)
    mean = train_data.mean(axis=(0, 2, 3), keepdims=True)   # (1, n_channels, 1, 1)
    std = train_data.std(axis=(0, 2, 3), keepdims=True)
    std[std == 0] = 1.0

    print(f"Per-channel mean range: [{mean.min():.4f}, {mean.max():.4f}]")
    print(f"Per-channel std range: [{std.min():.4f}, {std.max():.4f}]")

    n = X.shape[0]
    out_memmap = np.lib.format.open_memmap(OUT_PATH, mode="w+", dtype=np.float32, shape=X.shape)
    batch_size = 500
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        out_memmap[start:end] = (np.array(X[start:end]) - mean) / std
        print(f"Standardized epochs {start}-{end-1} / {n}")

    out_memmap.flush()
    np.savez(STATS_OUT_PATH, mean=mean, std=std)

    # Sanity check on train subset specifically (should be ~0 mean, ~1 std)
    train_standardized = np.array(out_memmap[train_idx])
    print(f"\nSanity check (train split): mean={train_standardized.mean():.4f}, std={train_standardized.std():.4f}")
    print(f"Saved standardized features to {OUT_PATH}")
    print(f"Saved stats to {STATS_OUT_PATH}")