"""
log_normalize_faslt_stew.py

STEW equivalent of log_normalize_faslt.py: applies log1p to STEW's raw
FASLT features. No split dependency -- can run any time after
extraction. Same transform as EEGMAT's version, just different
input/output paths and (naturally) a different resulting value range,
since STEW's raw amplitude scale differs from EEGMAT's.
"""

from pathlib import Path
import numpy as np

IN_PATH = Path("data/processed/stew_faslt_features.npy")
OUT_PATH = Path("data/processed/stew_faslt_features_log.npy")


if __name__ == "__main__":
    X = np.load(IN_PATH, mmap_mode="r")
    print(f"Input shape: {X.shape}, range: [{X.min():.4f}, {X.max():.4f}]")

    out_memmap = np.lib.format.open_memmap(OUT_PATH, mode="w+", dtype=np.float32, shape=X.shape)

    batch_size = 500
    n = X.shape[0]
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        out_memmap[start:end] = np.log1p(np.array(X[start:end]))
        print(f"Log-normalized epochs {start}-{end-1} / {n}")

    out_memmap.flush()
    print(f"Output range: [{out_memmap.min():.4f}, {out_memmap.max():.4f}]")
    print(f"Saved to {OUT_PATH}")