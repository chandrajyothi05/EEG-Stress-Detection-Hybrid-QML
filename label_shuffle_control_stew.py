"""
label_shuffle_control_stew.py

Sanity check against leakage/artifacts in the STEW Bi-LSTM+VQC pipeline
(prompted by VQC's suspicious 100% subject-level test result). Retrains
FusionBiLSTMAttention from scratch with TRAINING labels randomly
shuffled, then evaluates against the REAL (unshuffled) val labels.

Logic: if some feature genuinely, independently encodes the label
(a leakage artifact), the model can still separate real val labels well
even after "learning" from scrambled training labels. If there's no such
shortcut, training on shuffled labels destroys any real signal, and val
accuracy should hover near chance (~50%) throughout training.

IMPORTANT: deliberately does NOT use early stopping / best-checkpoint-
by-val-accuracy the way every other training script in this project
does. Selecting the best-val epoch while training on shuffled labels
would let you cherry-pick a lucky epoch and defeat the whole point of
the control. Instead this trains a fixed number of epochs and prints the
val accuracy EVERY epoch -- what matters is whether it hovers near
chance throughout, not any single final number.
"""

from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from models.bilstm_attention import FusionBiLSTMAttention
from train_bilstm_stew import SequenceDatasetStew

SEED = 123  # deliberately different from the main pipeline's SEED=42,
            # so this control isn't accidentally reusing the same shuffle
torch.manual_seed(SEED)
np.random.seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
N_EPOCHS = 15  # fixed, no early stopping -- see module docstring


def shuffle_labels(dataset: SequenceDatasetStew) -> SequenceDatasetStew:
    """Shuffles dataset.labels in place (a random permutation of the
    existing label array, so class balance is preserved but the
    feature<->label pairing is destroyed)."""
    rng = np.random.RandomState(SEED)
    shuffled = dataset.labels.copy()
    rng.shuffle(shuffled)
    dataset.labels = shuffled
    return dataset


def run_epoch(model, loader, criterion, optimizer=None):
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    total_loss, correct, total = 0.0, 0, 0
    with torch.set_grad_enabled(is_train):
        for cm, en, y in loader:
            cm, en, y = cm.to(DEVICE), en.to(DEVICE), y.to(DEVICE)
            logits, _, _ = model(cm, en)
            loss = criterion(logits, y)

            if is_train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * cm.size(0)
            correct += (logits.argmax(1) == y).sum().item()
            total += cm.size(0)

    return total_loss / total, correct / total


def subject_level_eval(model, dataset: SequenceDatasetStew):
    model.eval()
    loader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=0)

    all_preds = []
    with torch.no_grad():
        for cm, en, y in loader:
            cm, en = cm.to(DEVICE), en.to(DEVICE)
            logits, _, _ = model(cm, en)
            preds = logits.argmax(1).cpu().numpy()
            all_preds.append(preds)
    all_preds = np.concatenate(all_preds)

    groups = {}
    for subj, true_y, pred in zip(dataset.subjects, dataset.labels, all_preds):
        groups.setdefault((subj, true_y), []).append(pred)

    correct = 0
    for (subj, true_y), preds in groups.items():
        majority_pred = np.bincount(preds).argmax()
        is_correct = (majority_pred == true_y)
        correct += is_correct
        print(f"  {subj} (true={true_y}): majority_pred={majority_pred} "
              f"{'✓' if is_correct else '✗'} ({len(preds)} sequences)")

    print(f"Subject-level accuracy (vs REAL labels): {correct}/{len(groups)} = {correct/len(groups):.3f}")
    return correct, len(groups)


if __name__ == "__main__":
    train_ds = SequenceDatasetStew("train")
    val_ds = SequenceDatasetStew("val")  # NOT shuffled -- real labels throughout

    print(f"Original train class balance: {np.bincount(train_ds.labels)}")
    train_ds = shuffle_labels(train_ds)
    print(f"Shuffled train class balance (should be identical counts): {np.bincount(train_ds.labels)}")
    print("(Val labels are untouched -- real labels used for all evaluation.)\n")

    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=16, shuffle=False, num_workers=0)

    # No class weighting here -- shuffled labels are already balanced by
    # construction (same permutation of the same balanced label array),
    # and this control isn't trying to reproduce the real training recipe.
    criterion = nn.CrossEntropyLoss()

    model = FusionBiLSTMAttention().to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)

    print(f"Training for a FIXED {N_EPOCHS} epochs (no early stopping -- see module docstring).")
    print("Watch train_acc (expected to climb, since the model CAN memorize shuffled labels)")
    print("vs val_acc (expected to stay near chance ~0.5 throughout, if there's no leakage).\n")

    for epoch in range(1, N_EPOCHS + 1):
        train_loss, train_acc = run_epoch(model, train_loader, criterion, optimizer)
        val_loss, val_acc = run_epoch(model, val_loader, criterion)

        print(f"Epoch {epoch}/{N_EPOCHS} | "
              f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} (shuffled labels) | "
              f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} (REAL labels)")

    print("\nFinal subject-level evaluation on val (real labels), using the LAST epoch's weights")
    print("(no best-checkpoint selection here -- see module docstring for why):")
    subject_level_eval(model, val_ds)

    print("\nInterpretation:")
    print("  - val_acc hovering near 0.5 throughout -> no leakage detected, real result stands")
    print("  - val_acc rising meaningfully above 0.5 -> investigate for leakage before trusting")
    print("    the real (unshuffled) pipeline's val/test numbers")