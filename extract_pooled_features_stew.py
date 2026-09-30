"""
extract_pooled_features_stew.py

STEW version of extract_pooled_features.py. Runs the trained, now-frozen
STEW FusionBiLSTMAttention (up through attention pooling) over
train/val/test sequences and saves the 128-dim pooled vectors, for the
STEW VQC stage to train on. Same staged-training pattern as ConvMixer/
EfficientNet: the classical fusion/reduction/LSTM/attention stack is
treated as a fixed feature extractor here.
"""

from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader

from models.bilstm_attention import FusionBiLSTMAttention
from train_bilstm_stew import SequenceDatasetStew  # reuse the same Dataset class

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
OUT_DIR = Path("data/processed/pooled_features")
OUT_DIR.mkdir(parents=True, exist_ok=True)

CHECKPOINT = "bilstm_attention_stew_best.pt"


@torch.no_grad()
def extract(model, loader):
    model.eval()
    pooled_all, y_all = [], []
    for cm, en, y in loader:
        cm, en = cm.to(DEVICE), en.to(DEVICE)
        _, pooled, _ = model(cm, en)
        pooled_all.append(pooled.cpu().numpy())
        y_all.append(y.numpy())
    return np.concatenate(pooled_all), np.concatenate(y_all)


def main():
    model = FusionBiLSTMAttention().to(DEVICE)
    model.load_state_dict(torch.load(CHECKPOINT, map_location=DEVICE))
    model.eval()
    for p in model.parameters():
        p.requires_grad = False

    for split in ("train", "val", "test"):
        ds = SequenceDatasetStew(split)
        loader = DataLoader(ds, batch_size=32, shuffle=False, num_workers=0)

        pooled, y = extract(model, loader)

        assert not np.isnan(pooled).any() and not np.isinf(pooled).any(), f"[{split}] NaN/Inf in pooled features"
        assert np.array_equal(y, ds.labels), f"[{split}] label order mismatch"

        print(f"[{split}] pooled features: {pooled.shape} | class balance = {np.bincount(y)}")

        np.save(OUT_DIR / f"stew_pooled_{split}.npy", pooled)
        np.save(OUT_DIR / f"stew_labels_{split}.npy", y)
        np.save(OUT_DIR / f"stew_subjects_{split}.npy", ds.subjects)

    print(f"\nDone. Saved to {OUT_DIR}/")


if __name__ == "__main__":
    main()