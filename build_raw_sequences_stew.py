from pathlib import Path
import numpy as np

BF_DIR = Path("data/processed/branch_features")
SEQ_DIR = Path("data/processed/sequences")
OUT_DIR = Path("data/processed/raw_sequences")
OUT_DIR.mkdir(parents=True, exist_ok=True)

EEG_PATH = Path("data/processed/stew_eeg_denoised.npy")   # <-- verify name
META_PATH = Path("data/processed/stew_eeg_denoised_metadata.npz")

WINDOW_LEN, STRIDE = 10, 5
EXPECTED = {"train": 1568, "val": 504, "test": 616}


def contiguous_blocks(subject_ids, labels):
    n = len(subject_ids)
    start = 0
    for i in range(1, n + 1):
        if i == n or subject_ids[i] != subject_ids[start] or labels[i] != labels[start]:
            yield start, i, subject_ids[start], labels[start]
            start = i


def build_split(split, eeg, meta):
    labels = np.load(BF_DIR / f"stew_labels_{split}.npy")
    global_idx = np.load(BF_DIR / f"stew_global_indices_{split}.npy")
    subject_ids = meta["subject_ids"][global_idx]
    assert len(labels) == len(global_idx) == len(subject_ids)
    if "y" in meta.files:
        assert np.array_equal(meta["y"][global_idx], labels), f"[{split}] metadata y != stew_labels"

    epochs = eeg[global_idx]
    seqs, sl, ss = [], [], []
    for start, end, subj, label in contiguous_blocks(subject_ids, labels):
        assert end - start >= WINDOW_LEN
        for w in range(start, end - WINDOW_LEN + 1, STRIDE):
            seqs.append(epochs[w:w + WINDOW_LEN])
            sl.append(label)
            ss.append(subj)

    seqs = np.stack(seqs).astype(np.float32)
    sl, ss = np.array(sl), np.array(ss)

    # alignment with the existing STEW feature sequences
    ref_l = np.load(SEQ_DIR / f"stew_labels_seq_{split}.npy")
    ref_s = np.load(SEQ_DIR / f"stew_subjects_seq_{split}.npy", allow_pickle=True)
    assert len(sl) == EXPECTED[split], f"[{split}] got {len(sl)}, expected {EXPECTED[split]}"
    assert np.array_equal(sl, ref_l), f"[{split}] label mismatch vs feature sequences"
    assert np.array_equal(ss.astype(str), ref_s.astype(str)), f"[{split}] subject mismatch vs feature sequences"

    print(f"[{split}] {seqs.shape} | balance={np.bincount(sl)} | "
          f"mean={seqs.mean():.3f} std={seqs.std():.3f} min={seqs.min():.1f} max={seqs.max():.1f}")

    np.save(OUT_DIR / f"stew_raw_seq_{split}.npy", seqs)
    np.save(OUT_DIR / f"stew_raw_labels_seq_{split}.npy", sl)
    np.save(OUT_DIR / f"stew_raw_subjects_seq_{split}.npy", ss)


if __name__ == "__main__":
    eeg = np.load(EEG_PATH)
    meta = np.load(META_PATH, allow_pickle=True)
    print("eeg:", eeg.shape, eeg.dtype)
    assert eeg.shape[1:] == (14, 256), "expected (N,14,256)"
    assert eeg.shape[0] == len(meta["subject_ids"])
    for s in ("train", "val", "test"):
        build_split(s, eeg, meta)
    print("Done.")