"""
evaluate_stew_test.py

Runs subject-level evaluation on the TEST split for all STEW branches
(ConvMixer, EfficientNet, Bi-LSTM+Attention, VQC, and rebuilt MuLHiTA-v1),
using their already-trained checkpoints.

Reuses existing classes wherever possible:
  - Bi-LSTM and MuLHiTA-v1: both cons`ume the same SequenceDatasetStew and
    both return (logits, pooled, weights) from forward(cm, en), so the
    same subject_level_eval imported from train_bilstm_stew.py works
    unchanged for either model -- just swap which checkpoint/model class
    gets loaded.
  - VQC: imports PooledDatasetStew + subject_level_eval from
    train_vqc_stew.py directly
  - ConvMixer / EfficientNet: local subject_level_eval_epochs (epoch-level
    grouping, not sequence-level), since neither had a test-eval function
    before this script.
"""

from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader

from models.convmixer import ConvMixer
from models.efficientnet_branch import EfficientNetBranch
from preprocessing.faslt_dataset_stew import STEWFASLTDataset
from preprocessing.azimuthal_dataset_stew import AzimuthalDatasetStew

from train_bilstm_stew import SequenceDatasetStew, subject_level_eval as sequence_subject_level_eval
from models.bilstm_attention import FusionBiLSTMAttention
from models.mulhita import MuLHiTA

from train_vqc_stew import PooledDatasetStew, subject_level_eval as vqc_subject_level_eval
from models.quantum_head import QuantumStressHead

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
STEW_META_PATH = Path("data/processed/stew_eeg_denoised_metadata.npz")


def subject_level_eval_epochs(model, dataset, get_subject_ids_and_labels, label="model"):
    """Generic epoch-level majority-vote eval, for ConvMixer/EfficientNet."""
    model.eval()
    loader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=0)

    subject_ids, true_labels = get_subject_ids_and_labels()

    all_preds = []
    with torch.no_grad():
        for X, y in loader:
            X = X.to(DEVICE)
            logits, _ = model(X)
            preds = logits.argmax(1).cpu().numpy()
            all_preds.append(preds)
    all_preds = np.concatenate(all_preds)

    groups = {}
    for subj, true_y, pred in zip(subject_ids, true_labels, all_preds):
        groups.setdefault((subj, true_y), []).append(pred)

    correct = 0
    for (subj, true_y), preds in groups.items():
        majority_pred = np.bincount(preds).argmax()
        is_correct = (majority_pred == true_y)
        correct += is_correct
        print(f"  {subj} (true={true_y}): majority_pred={majority_pred} "
              f"{'✓' if is_correct else '✗'} ({len(preds)} epochs)")

    print(f"[{label}] Subject-level test accuracy: {correct}/{len(groups)} = {correct/len(groups):.3f}")
    return correct, len(groups)


def evaluate_convmixer_test():
    print("=" * 60)
    print("ConvMixer — STEW test set")
    print("=" * 60)
    model = ConvMixer(in_channels=14).to(DEVICE)
    model.load_state_dict(torch.load("convmixer_stew_best.pt", map_location=DEVICE))

    ds = STEWFASLTDataset("test")

    def get_ids_and_labels():
        return ds.subject_ids_all[ds.indices], ds.y_all[ds.indices]

    return subject_level_eval_epochs(model, ds, get_ids_and_labels, label="ConvMixer")


def evaluate_efficientnet_test():
    print("=" * 60)
    print("EfficientNet — STEW test set")
    print("=" * 60)
    model = EfficientNetBranch().to(DEVICE)
    model.load_state_dict(torch.load("efficientnet_stew_partial_unfreeze_best.pt", map_location=DEVICE))

    ds = AzimuthalDatasetStew("test")
    metadata = np.load(STEW_META_PATH, allow_pickle=True)

    def get_ids_and_labels():
        return metadata["subject_ids"][ds.indices], metadata["y"][ds.indices]

    return subject_level_eval_epochs(model, ds, get_ids_and_labels, label="EfficientNet")


def evaluate_bilstm_test():
    print("=" * 60)
    print("Bi-LSTM+Attention — STEW test set")
    print("=" * 60)
    model = FusionBiLSTMAttention().to(DEVICE)
    model.load_state_dict(torch.load("bilstm_attention_stew_best.pt", map_location=DEVICE))

    ds = SequenceDatasetStew("test")
    return sequence_subject_level_eval(model, ds)


def evaluate_mulhita_test():
    print("=" * 60)
    print("MuLHiTA-v1 (rebuilt) — STEW test set")
    print("=" * 60)
    model = MuLHiTA().to(DEVICE)
    model.load_state_dict(torch.load("mulhita_stew_best.pt", map_location=DEVICE))

    ds = SequenceDatasetStew("test")
    return sequence_subject_level_eval(model, ds)


def evaluate_vqc_test():
    print("=" * 60)
    print("VQC — STEW test set")
    print("=" * 60)
    model = QuantumStressHead().to(DEVICE)
    model.load_state_dict(torch.load("quantum_head_stew_best.pt", map_location=DEVICE))

    ds = PooledDatasetStew("test")
    return vqc_subject_level_eval(model, ds)


if __name__ == "__main__":
    results = {}
    results["ConvMixer"] = evaluate_convmixer_test()
    print()
    results["EfficientNet"] = evaluate_efficientnet_test()
    print()
    results["Bi-LSTM+Attention"] = evaluate_bilstm_test()
    print()
    results["MuLHiTA-v1 (rebuilt)"] = evaluate_mulhita_test()
    print()
    results["VQC"] = evaluate_vqc_test()
    print()

    print("=" * 60)
    print("STEW TEST-SET SUMMARY")
    print("=" * 60)
    for name, (correct, total) in results.items():
        print(f"  {name}: {correct}/{total} = {correct/total:.3f}")