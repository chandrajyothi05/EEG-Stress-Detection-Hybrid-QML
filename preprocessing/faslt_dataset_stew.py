"""
preprocessing/faslt_dataset_stew.py

STEW equivalent of faslt_dataset.py's FASLTDataset -- identical logic,
only the three module-level path constants differ (STEW's standardized
FASLT features / metadata / subject split, all built earlier in this
pipeline: extract_faslt_full_stew.py -> log_normalize_faslt_stew.py ->
standardize_faslt_stew.py for the features; swt_denoise_stew.py for the
metadata [y, subject_ids]; make_stew_split.py for the subject split).

Exposes the same .indices and .subject_ids_all attributes the original
FASLTDataset does, so train_convmixer.py's evaluate_subject_level()
works completely unchanged against this class.
"""

from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset

FEATURES_PATH = Path("data/processed/stew_faslt_features_standardized.npy")
META_PATH = Path("data/processed/stew_eeg_denoised_metadata.npz")
SPLIT_PATH = Path("data/processed/stew_subject_split.npz")


class STEWFASLTDataset(Dataset):
    def __init__(self, split_name: str):
        if split_name not in ("train", "val", "test"):
            raise ValueError(f"split_name must be 'train'/'val'/'test', got {split_name!r}")

        self.features = np.load(FEATURES_PATH, mmap_mode="r")
        metadata = np.load(META_PATH, allow_pickle=True)
        split = np.load(SPLIT_PATH, allow_pickle=True)

        self.y_all = metadata["y"]
        subject_ids = metadata["subject_ids"]
        subjects_in_split = split[split_name]

        mask = np.isin(subject_ids, subjects_in_split)
        self.indices = np.where(mask)[0]
        self.subject_ids_all = subject_ids

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        real_idx = self.indices[idx]
        x = np.asarray(self.features[real_idx]).astype(np.float32)
        y = int(self.y_all[real_idx])
        return torch.from_numpy(x), torch.tensor(y, dtype=torch.long)