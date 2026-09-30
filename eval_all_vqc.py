"""
eval_all_vqc.py

Unified subject-level evaluation of every (sequence model -> VQC) pipeline.
Read-only: loads checkpoints and pooled features, never writes them.

Usage (from the repo root):
    python eval_all_vqc.py                    # all pipelines, val + test
    python eval_all_vqc.py --only stew_bilstm # one pipeline
    python eval_all_vqc.py --splits test

Outputs a printed table plus eval_all_vqc_results.csv and eval_manifest.txt
(SHA-256 of every checkpoint and feature file used, so numbers stay traceable).

ASSUMPTIONS TO CHECK (I could not see eval_vqc_pooled_subject_level.py):
  - pooled files are named  <dir>/<pooled_prefix><split>.npy,
    <labels_prefix><split>.npy, <subjects_prefix><split>.npy
  - checkpoints are plain state_dicts for QuantumStressHead(in_dim)
  - forward() returns (logits, quantum_out, latent)
  - label 0 = Rest, 1 = Stress; subject-level unit = (subject, true_label),
    majority vote, ties -> class 0 (same as the existing script)
"""

import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from models.quantum_head import QuantumStressHead

P = "data/processed/"

# name: (pooled_dir, pooled_prefix, labels_prefix, subjects_prefix, in_dim, checkpoint)
CONFIGS = {
    "eegmat_bilstm": (P + "pooled_features", "pooled_", "labels_", "subjects_",
                      128, "quantum_head_best.pt"),
    "eegmat_mulhita_v1": (P + "pooled_features_mulhita_v1", "pooled_", "labels_", "subjects_",
                          32, "checkpoints/mulhita_v1_quantum_head.pt"),
    "eegmat_mulhita_raw": (P + "pooled_features", "mulhita_raw_pooled_", "mulhita_raw_labels_",
                           "mulhita_raw_subjects_", 128, "quantum_head_mulhita_raw_best.pt"),
    "stew_bilstm": (P + "pooled_features", "stew_pooled_", "stew_labels_", "stew_subjects_",
                    128, "quantum_head_stew_best.pt"),
    "stew_mulhita_v1": (P + "pooled_features_mulhita_v1_stew", "pooled_", "labels_", "subjects_",
                        32, "quantum_head_mulhita_v1_stew_best.pt"),
    "stew_mulhita_raw": (P + "pooled_features", "stew_mulhita_raw_pooled_", "stew_mulhita_raw_labels_",
                         "stew_mulhita_raw_subjects_", 128, "quantum_head_stew_mulhita_raw_best.pt"),
}


def sha(path, n=12):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:n]


def predict(head, X):
    head.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(X), 64):
            out = head(torch.from_numpy(X[i:i + 64]).float())
            logits = out[0] if isinstance(out, (tuple, list)) else out
            preds.append(logits.argmax(dim=1).numpy())
    return np.concatenate(preds)


def subject_level(subjects, y_true, y_pred):
    units_true, units_pred = [], []
    for key in sorted({(str(s), int(t)) for s, t in zip(subjects, y_true)}):
        m = (np.array([str(s) for s in subjects]) == key[0]) & (y_true == key[1])
        units_true.append(key[1])
        units_pred.append(int(np.bincount(y_pred[m], minlength=2).argmax()))
    return np.array(units_true), np.array(units_pred)


def metrics(yt, yp):
    cm = confusion_matrix(yt, yp, labels=[0, 1])
    p, r, f, _ = precision_recall_fscore_support(yt, yp, labels=[0, 1], zero_division=0)
    return {
        "n": len(yt), "correct": int((yt == yp).sum()), "acc": float((yt == yp).mean()),
        "stress_p": p[1], "stress_r": r[1], "stress_f1": f[1],
        "rest_p": p[0], "rest_r": r[0], "rest_f1": f[0],
        "tn": cm[0, 0], "fp": cm[0, 1], "fn": cm[1, 0], "tp": cm[1, 1],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--splits", nargs="*", default=["val", "test"])
    args = ap.parse_args()

    rows, manifest = [], []
    for name, (d, pp, lp, sp, in_dim, ckpt) in CONFIGS.items():
        if args.only and name not in args.only:
            continue
        if not Path(ckpt).exists():
            print(f"[SKIP] {name}: checkpoint not found: {ckpt}")
            continue
        head = QuantumStressHead(in_dim)
        head.load_state_dict(torch.load(ckpt, map_location="cpu"))
        manifest.append(f"{name}\tcheckpoint\t{ckpt}\t{sha(ckpt)}")

        for split in args.splits:
            files = [Path(d) / f"{pfx}{split}.npy" for pfx in (pp, lp, sp)]
            missing = [str(f) for f in files if not f.exists()]
            if missing:
                print(f"[SKIP] {name}/{split}: missing {missing}")
                continue
            X = np.load(files[0])
            y = np.load(files[1]).astype(int)
            subj = np.load(files[2], allow_pickle=True)
            if X.shape[1] != in_dim:
                print(f"[SKIP] {name}/{split}: feature dim {X.shape[1]} != in_dim {in_dim}")
                continue
            for f in files:
                manifest.append(f"{name}\t{split}\t{f}\t{sha(f)}")

            yt, yp = subject_level(subj, y, predict(head, X))
            m = metrics(yt, yp)
            rows.append({"pipeline": name, "split": split, **m})
            print(f"{name:20s} {split:5s} {m['correct']}/{m['n']} = {m['acc']:.3f} | "
                  f"stress P/R/F1 = {m['stress_p']:.3f}/{m['stress_r']:.3f}/{m['stress_f1']:.3f} | "
                  f"TN {m['tn']} FP {m['fp']} FN {m['fn']} TP {m['tp']}")

    if rows:
        with open("eval_all_vqc_results.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=rows[0].keys())
            w.writeheader()
            w.writerows(rows)
    Path("eval_manifest.txt").write_text("\n".join(manifest) + "\n")
    print("\nWrote eval_all_vqc_results.csv and eval_manifest.txt")


if __name__ == "__main__":
    main()