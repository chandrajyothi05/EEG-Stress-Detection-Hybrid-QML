"""
train_mulhita_raw.py

Trains MuLHiTARaw (models/mulhita_raw.py) directly on raw denoised EEG
sequences built by build_raw_sequences.py. Mirrors train_bilstm.py's
FocalLoss / class-weighting / training-loop / subject-level-eval
conventions for a fair comparison, adapted for this branch's raw-signal
Dataset and (B, M, C, T) input shape.

COMPUTE COST WARNING: this runs two independent BLSTMs over 1000-
timepoint raw sequences x 10 slices x batch, on CPU -- substantially
heavier than every other branch trained so far. Run with --time-check
first to measure one epoch's wall-clock time on a small subset before
committing to a full run.
"""

from pathlib import Path
import time
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from models.mulhita_raw import MuLHiTARaw

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEQ_DIR = Path("data/processed/raw_sequences")


class FocalLoss(nn.Module):
    def __init__(self, alpha: torch.Tensor, gamma: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits, targets):
        ce_loss = nn.functional.cross_entropy(logits, targets, reduction="none")
        pt = torch.exp(-ce_loss)
        alpha_t = self.alpha[targets]
        focal_loss = alpha_t * (1 - pt) ** self.gamma * ce_loss
        return focal_loss.mean()


class RawSequenceDataset(Dataset):
    def __init__(self, split: str):
        self.raw_seq = np.load(SEQ_DIR / f"raw_seq_{split}.npy")        # (N, M, C, T)
        self.labels = np.load(SEQ_DIR / f"labels_seq_{split}.npy")
        self.subjects = np.load(SEQ_DIR / f"subjects_seq_{split}.npy")

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        x = torch.from_numpy(self.raw_seq[idx].astype(np.float32))  # (M, C, T)
        y = torch.tensor(int(self.labels[idx]), dtype=torch.long)
        return x, y


def compute_class_weights(dataset: RawSequenceDataset) -> torch.Tensor:
    counts = np.bincount(dataset.labels)
    weights = counts.sum() / (len(counts) * counts)
    return torch.tensor(weights, dtype=torch.float32)


def run_epoch(model, loader, criterion, optimizer=None):
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    total_loss, correct, total = 0.0, 0, 0
    with torch.set_grad_enabled(is_train):
        for x, y in loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            logits, _, _ = model(x)
            loss = criterion(logits, y)

            if is_train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * x.size(0)
            correct += (logits.argmax(1) == y).sum().item()
            total += x.size(0)

    return total_loss / total, correct / total


def subject_level_eval(model, dataset: RawSequenceDataset):
    model.eval()
    loader = DataLoader(dataset, batch_size=16, shuffle=False, num_workers=0)

    all_preds = []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(DEVICE)
            logits, _, _ = model(x)
            preds = logits.argmax(1).cpu().numpy()
            all_preds.append(preds)
    all_preds = np.concatenate(all_preds)

    from collections import defaultdict
    groups = defaultdict(list)
    for subj, true_y, pred in zip(dataset.subjects, dataset.labels, all_preds):
        groups[(subj, true_y)].append(pred)

    correct = 0
    for (subj, true_y), preds in sorted(groups.items()):
        majority_pred = int(round(np.mean(preds)))
        is_correct = (majority_pred == true_y)
        correct += is_correct
        print(f"  {subj} (true={true_y}): majority_pred={majority_pred} "
              f"{'OK' if is_correct else 'WRONG'} ({len(preds)} sequences)")

    print(f"Subject-level accuracy: {correct}/{len(groups)} = {correct/len(groups):.3f}")
    return correct, len(groups)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--time-check", action="store_true",
                         help="Run a single epoch on a small subset to measure timing before committing to a full run.")
    args = parser.parse_args()

    train_ds = RawSequenceDataset("train")
    val_ds = RawSequenceDataset("val")

    if args.time_check:
        print("Running timing check on a 32-sequence subset...")
        from torch.utils.data import Subset
        small_train = Subset(train_ds, list(range(min(32, len(train_ds)))))
        small_loader = DataLoader(small_train, batch_size=8, shuffle=True, num_workers=0)

        model = MuLHiTARaw().to(DEVICE)
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

        t0 = time.time()
        run_epoch(model, small_loader, criterion, optimizer)
        elapsed = time.time() - t0
        per_seq = elapsed / len(small_train)

        full_estimate_min = per_seq * len(train_ds) / 60
        print(f"\n{elapsed:.1f}s for {len(small_train)} sequences ({per_seq*1000:.1f}ms/sequence)")
        print(f"Estimated time per full training epoch ({len(train_ds)} sequences): {full_estimate_min:.1f} minutes")
        print("(Actual full-dataset epochs may differ somewhat due to batching efficiency at batch_size=16.)")
        exit()

    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=16, shuffle=False, num_workers=0)

    class_weights = compute_class_weights(train_ds).to(DEVICE)
    print(f"Class weights: {class_weights}")

    model = MuLHiTARaw().to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {n_params:,}")

    criterion = FocalLoss(alpha=class_weights, gamma=2.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", patience=3, factor=0.5)

    n_epochs = 30
    best_val_acc = 0.0
    patience_counter = 0
    early_stop_patience = 5

    for epoch in range(1, n_epochs + 1):
        t0 = time.time()
        train_loss, train_acc = run_epoch(model, train_loader, criterion, optimizer)
        val_loss, val_acc = run_epoch(model, val_loader, criterion)
        scheduler.step(val_acc)
        epoch_time = time.time() - t0

        print(f"Epoch {epoch}/{n_epochs} | "
              f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
              f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} | "
              f"time={epoch_time:.1f}s")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            torch.save(model.state_dict(), "mulhita_raw_best.pt")
            print(f"  -> saved new best model (val_acc={val_acc:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= early_stop_patience:
                print(f"Early stopping at epoch {epoch}")
                break

    print(f"\nTraining complete. Best val_acc: {best_val_acc:.4f}")
    print("\nRunning subject-level evaluation on best checkpoint (val split)...")
    model.load_state_dict(torch.load("mulhita_raw_best.pt"))
    subject_level_eval(model, val_ds)

    print("\nRunning subject-level evaluation on best checkpoint (test split)...")
    test_ds = RawSequenceDataset("test")
    subject_level_eval(model, test_ds)