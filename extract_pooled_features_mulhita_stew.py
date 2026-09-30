"""
extract_pooled_features_mulhita_stew.py

Copy of extract_pooled_features_mulhita.py, modified only to load STEW's
separate .npy files (stew_convmixer_seq_{split}.npy, stew_efficientnet_seq_{split}.npy,
stew_labels_seq_{split}.npy, stew_subjects_seq_{split}.npy) instead of a
single sequences_{split}.npz. Model, extraction logic, and output format
are unchanged from the original script.

Usage:
    python extract_pooled_features_mulhita_stew.py ^
        --checkpoint checkpoints/mulhita_stew_best.pt ^
        --sequences-dir data/processed/sequences_stew ^
        --out-dir data/processed/pooled_features_mulhita_v1_stew
"""

import argparse
import numpy as np
import torch
from pathlib import Path

from models.mulhita import MuLHiTA


def load_split(sequences_dir: Path, split: str):
    cm_seq = torch.tensor(
        np.load(sequences_dir / f"stew_convmixer_seq_{split}.npy"), dtype=torch.float32
    )
    en_seq = torch.tensor(
        np.load(sequences_dir / f"stew_efficientnet_seq_{split}.npy"), dtype=torch.float32
    )
    labels = np.load(sequences_dir / f"stew_labels_seq_{split}.npy")
    subject_ids = np.load(sequences_dir / f"stew_subjects_seq_{split}.npy")
    return cm_seq, en_seq, labels, subject_ids


def extract_split(model, cm_seq, en_seq, batch_size=32, device="cpu"):
    model.eval()
    pooled_all = []
    with torch.no_grad():
        for i in range(0, len(cm_seq), batch_size):
            cm_batch = cm_seq[i:i + batch_size].to(device)
            en_batch = en_seq[i:i + batch_size].to(device)
            _, pooled, _ = model(cm_batch, en_batch)  # matches (logits, pooled, attn_dict)
            pooled_all.append(pooled.cpu().numpy())
    return np.concatenate(pooled_all, axis=0)


def main(checkpoint_path, sequences_dir, out_dir, device="cpu"):
    sequences_dir = Path(sequences_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model = MuLHiTA().to(device)  # defaults match training config: window_len=10, pooled_dim=32
    state = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state)

    for split in ["train", "val", "test"]:
        cm_seq, en_seq, labels, subject_ids = load_split(sequences_dir, split)
        pooled = extract_split(model, cm_seq, en_seq, device=device)

        assert pooled.shape[0] == len(labels) == len(subject_ids), (
            f"[{split}] length mismatch: pooled={pooled.shape[0]} "
            f"labels={len(labels)} subjects={len(subject_ids)}"
        )
        assert pooled.shape[1] == 32, f"[{split}] expected 32-dim pooled features, got {pooled.shape[1]}"

        np.save(out_dir / f"pooled_{split}.npy", pooled)
        np.save(out_dir / f"labels_{split}.npy", labels)
        np.save(out_dir / f"subjects_{split}.npy", subject_ids)

        print(f"[{split}] pooled={pooled.shape} -> saved to {out_dir}")

    print(f"\nDone. Pooled MuLHiTA-v1 STEW features saved under {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default="checkpoints/mulhita_stew_best.pt")
    parser.add_argument("--sequences-dir", type=str, required=True)
    parser.add_argument("--out-dir", type=str, default="data/processed/pooled_features_mulhita_v1_stew")
    args = parser.parse_args()
    main(args.checkpoint, args.sequences_dir, args.out_dir)