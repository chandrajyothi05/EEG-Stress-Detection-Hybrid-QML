"""
extract_mulhita_raw_features.py

Runs the trained, now-frozen MuLHiTARaw (up through its fc layer) over
train/val/test raw sequences and saves the 128-dim pooled vectors, so
the VQC stage can train on top of them -- same staged-training pattern
as ConvMixer/EfficientNet/Bi-LSTM: the classical feature extractor is
frozen and treated as fixed, not fine-tuned jointly with the quantum head.
"""

from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader

from models.mulhita_raw import MuLHiTARaw
from train_mulhita_raw import RawSequenceDataset  # reuse the same Dataset class

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
OUT_DIR = Path("data/processed/pooled_features")
OUT_DIR.mkdir(parents=True, exist_ok=True)

CHECKPOINT = "mulhita_raw_best.pt"


@torch.no_grad()
def extract(model, loader):
    model.eval()
    pooled_all, y_all = [], []
    for x, y in loader:
        x = x.to(DEVICE)
        _, pooled, _ = model(x)
        pooled_all.append(pooled.cpu().numpy())
        y_all.append(y.numpy())
    return np.concatenate(pooled_all), np.concatenate(y_all)


def main():
    model = MuLHiTARaw().to(DEVICE)
    model.load_state_dict(torch.load(CHECKPOINT, map_location=DEVICE))
    model.eval()
    for p in model.parameters():
        p.requires_grad = False

    for split in ("train", "val", "test"):
        ds = RawSequenceDataset(split)
        loader = DataLoader(ds, batch_size=16, shuffle=False, num_workers=0)

        pooled, y = extract(model, loader)

        assert not np.isnan(pooled).any() and not np.isinf(pooled).any(), f"[{split}] NaN/Inf in pooled features"
        assert np.array_equal(y, ds.labels), f"[{split}] label order mismatch"

        print(f"[{split}] pooled features: {pooled.shape} | class balance = {np.bincount(y)}")

        np.save(OUT_DIR / f"mulhita_raw_pooled_{split}.npy", pooled)
        np.save(OUT_DIR / f"mulhita_raw_labels_{split}.npy", y)
        np.save(OUT_DIR / f"mulhita_raw_subjects_{split}.npy", ds.subjects)

    print(f"\nDone. Saved to {OUT_DIR}/")


if __name__ == "__main__":
    main()