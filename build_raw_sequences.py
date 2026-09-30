"""
build_raw_sequences.py

Builds MuLHiTA-raw's input sequences directly from the denoised raw EEG
epochs (eeg_denoised.npy / eeg_denoised_metadata.npz) -- the SAME source
array ConvMixer/EfficientNet consume, but taken BEFORE their feature
extraction. Reuses the exact same subject-contiguous windowing logic as
build_sequences.py (WINDOW_LEN=10, STRIDE=5, never crossing a subject or
rest/task boundary), so MuLHiTA-raw's sequences cover the identical
subjects/blocks as every other branch -- only the per-timestep content
differs (raw (channels, timepoints) epochs instead of engineered
features).

Output per split, under data/processed/raw_sequences/:
  raw_seq_{split}.npy      (num_seqs, WINDOW_LEN, n_channels, n_timepoints)
  labels_seq_{split}.npy   (num_seqs,)
  subjects_seq_{split}.npy (num_seqs,)

NOTE: adjust EEG_DENOISED_PATH / METADATA_PATH below if your actual
paths differ from data/processed/eeg_denoised.npy.
"""

from pathlib import Path
import numpy as np

EEG_DENOISED_PATH = Path("data/processed/eeg_denoised.npy")   # (8604, 19, 1000)
METADATA_PATH = Path("data/processed/eeg_denoised_metadata.npz")  # y, subject_ids
OUT_DIR = Path("data/processed/raw_sequences")
OUT_DIR.mkdir(parents=True, exist_ok=True)

WINDOW_LEN = 10   # must match build_sequences.py's WINDOW_LEN
STRIDE = 5        # must match build_sequences.py's STRIDE


def contiguous_blocks(subject_ids: np.ndarray, labels: np.ndarray):
    """Identical to build_sequences.py's helper: yields (start, end, subj,
    label) index ranges where subject_id and label are both constant."""
    n = len(subject_ids)
    start = 0
    for i in range(1, n + 1):
        if i == n or subject_ids[i] != subject_ids[start] or labels[i] != labels[start]:
            yield start, i, subject_ids[start], labels[start]
            start = i


def load_split_indices(split: str, metadata):
    """Loads the same subject_split.npz used elsewhere in the pipeline to
    know which global epoch indices belong to this split, then sorts them
    back into original (subject-contiguous) order -- since splitting.py
    splits by subject, not by shuffling epochs, this recovers the same
    ordering build_sequences.py relies on."""
    split_data = np.load("data/processed/subject_split.npz", allow_pickle=True)
    split_subjects = set(split_data[split].tolist())

    all_subject_ids = metadata["subject_ids"]
    mask = np.array([s in split_subjects for s in all_subject_ids])
    global_idx = np.nonzero(mask)[0]
    return global_idx


def build_split(split: str):
    metadata = np.load(METADATA_PATH, allow_pickle=True)
    denoised = np.load(EEG_DENOISED_PATH)  # (n_epochs, n_channels, n_timepoints)

    global_idx = load_split_indices(split, metadata)
    subject_ids = metadata["subject_ids"][global_idx]
    labels = metadata["y"][global_idx]
    raw_epochs = denoised[global_idx]  # (n_split_epochs, n_channels, n_timepoints)

    raw_seqs, seq_labels, seq_subjects = [], [], []
    n_blocks, n_skipped_short = 0, 0

    for start, end, subj, label in contiguous_blocks(subject_ids, labels):
        n_blocks += 1
        block_len = end - start
        print(f"  [{split}] {subj} label={label} block_len={block_len}")

        if block_len < WINDOW_LEN:
            n_skipped_short += 1
            continue

        for w_start in range(start, end - WINDOW_LEN + 1, STRIDE):
            w_end = w_start + WINDOW_LEN
            raw_seqs.append(raw_epochs[w_start:w_end])  # (WINDOW_LEN, n_channels, n_timepoints)
            seq_labels.append(label)
            seq_subjects.append(subj)

    raw_seqs = np.stack(raw_seqs)          # (num_seqs, WINDOW_LEN, n_channels, n_timepoints)
    seq_labels = np.array(seq_labels)
    seq_subjects = np.array(seq_subjects)

    print(f"[{split}] {n_blocks} blocks total, {n_skipped_short} skipped (shorter than WINDOW_LEN={WINDOW_LEN})")
    print(f"[{split}] built {len(seq_labels)} sequences | shape={raw_seqs.shape} | class balance = {np.bincount(seq_labels)}")

    np.save(OUT_DIR / f"raw_seq_{split}.npy", raw_seqs)
    np.save(OUT_DIR / f"labels_seq_{split}.npy", seq_labels)
    np.save(OUT_DIR / f"subjects_seq_{split}.npy", seq_subjects)


if __name__ == "__main__":
    for split in ("train", "val", "test"):
        build_split(split)
        print()

    print(f"Done. Saved to {OUT_DIR}/")