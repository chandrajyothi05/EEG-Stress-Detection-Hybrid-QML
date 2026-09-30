"""
eval_vqc_pooled_subject_level.py

Subject-level majority-vote evaluation for any QuantumStressHead
checkpoint trained via train_vqc_pooled.py. Loads the pooled features +
labels + subjects for a given split, groups predictions by
(subject, true_label), majority-votes, and reports accuracy/precision/
recall/F1 at subject level -- separate from train_vqc_pooled.py's own
evaluate() (which is sequence-level and used only for early stopping).

Usage:
    python eval_vqc_pooled_subject_level.py ^
        --pooled-dir data/processed/pooled_features_mulhita_v1 ^
        --in-dim 32 ^
        --checkpoint checkpoints/mulhita_v1_quantum_head.pt ^
        --split val

    python eval_vqc_pooled_subject_level.py ^
        --pooled-dir data/processed/pooled_features_mulhita_v1 ^
        --in-dim 32 ^
        --checkpoint checkpoints/mulhita_v1_quantum_head.pt ^
        --split test
"""

import argparse
import numpy as np
import torch
from pathlib import Path

from models.quantum_head import QuantumStressHead


def main(pooled_dir, in_dim, checkpoint_path, split, device="cpu"):
    pooled_dir = Path(pooled_dir)

    pooled = np.load(pooled_dir / f"pooled_{split}.npy")
    labels = np.load(pooled_dir / f"labels_{split}.npy")
    subjects = np.load(pooled_dir / f"subjects_{split}.npy")

    model = QuantumStressHead(in_dim=in_dim).to(device)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval()

    with torch.no_grad():
        x = torch.tensor(pooled, dtype=torch.float32).to(device)
        logits, _, _ = model(x)
        preds = logits.argmax(dim=1).cpu().numpy()

    groups = {}
    for subj, true_y, pred in zip(subjects, labels, preds):
        key = (subj, int(true_y))
        groups.setdefault(key, []).append(pred)

    tp = fp = tn = fn = 0
    for (subj, true_y), group_preds in groups.items():
        majority_pred = np.bincount(group_preds).argmax()
        if true_y == 1 and majority_pred == 1:
            tp += 1
        elif true_y == 1 and majority_pred == 0:
            fn += 1
        elif true_y == 0 and majority_pred == 1:
            fp += 1
        else:
            tn += 1
        print(f"  {subj} (true={true_y}): majority_pred={majority_pred} "
              f"{'✓' if majority_pred == true_y else '✗'} ({len(group_preds)} sequences)")

    n = len(groups)
    accuracy = (tp + tn) / n
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    print(f"\n[{split}] Subject-level metrics: n={n}")
    print(f"  Accuracy:  {tp+tn}/{n} = {accuracy:.3f}")
    print(f"  Precision: {precision:.3f}")
    print(f"  Recall:    {recall:.3f}")
    print(f"  F1:        {f1:.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pooled-dir", type=str, required=True)
    parser.add_argument("--in-dim", type=int, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--split", type=str, default="val", choices=["train", "val", "test"])
    args = parser.parse_args()
    main(args.pooled_dir, args.in_dim, args.checkpoint, args.split)