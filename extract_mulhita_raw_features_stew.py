from pathlib import Path
import sys
import numpy as np
import torch
from torch.utils.data import DataLoader

from models.mulhita_raw import MuLHiTARaw
from train_mulhita_raw_stew import RawSequenceDatasetStew

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
OUT_DIR = Path("data/processed/pooled_features")
CKPT = "mulhita_raw_stew_best.pt"


@torch.no_grad()
def extract(model, loader):
    pooled = []
    for x, _ in loader:
        pooled.append(model(x.to(DEVICE))[1].cpu().numpy())
    return np.concatenate(pooled)


if __name__ == "__main__":
    outs = [OUT_DIR / f"stew_mulhita_raw_{k}_{s}.npy"
            for s in ("train", "val", "test") for k in ("pooled", "labels", "subjects")]
    if any(o.exists() for o in outs):
        sys.exit("stew_mulhita_raw_* outputs already exist. Refusing to overwrite.")

    model = MuLHiTARaw(n_channels=14).to(DEVICE)
    model.load_state_dict(torch.load(CKPT, map_location=DEVICE))
    model.eval()

    for split in ("train", "val", "test"):
        ds = RawSequenceDatasetStew(split)
        pooled = extract(model, DataLoader(ds, batch_size=16, shuffle=False, num_workers=0))
        assert pooled.shape == (len(ds), 128)
        assert np.isfinite(pooled).all()
        print(f"[{split}] {pooled.shape} | balance={np.bincount(ds.labels)}")
        np.save(OUT_DIR / f"stew_mulhita_raw_pooled_{split}.npy", pooled)
        np.save(OUT_DIR / f"stew_mulhita_raw_labels_{split}.npy", ds.labels)
        np.save(OUT_DIR / f"stew_mulhita_raw_subjects_{split}.npy", ds.subjects)
    print("Done.")