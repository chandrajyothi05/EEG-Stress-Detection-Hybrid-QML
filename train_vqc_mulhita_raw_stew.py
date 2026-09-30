from pathlib import Path
import sys
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from models.quantum_head import QuantumStressHead

SEED = 42
torch.manual_seed(SEED); np.random.seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
POOLED_DIR = Path("data/processed/pooled_features")
CKPT = Path("quantum_head_stew_mulhita_raw_best.pt")


class FocalLoss(nn.Module):
    def __init__(self, alpha, gamma=2.0):
        super().__init__()
        self.alpha, self.gamma = alpha, gamma

    def forward(self, logits, targets):
        ce = nn.functional.cross_entropy(logits, targets, reduction="none")
        pt = torch.exp(-ce)
        return (self.alpha[targets] * (1 - pt) ** self.gamma * ce).mean()


class PooledDS(Dataset):
    def __init__(self, split):
        self.pooled = np.load(POOLED_DIR / f"stew_mulhita_raw_pooled_{split}.npy")
        self.labels = np.load(POOLED_DIR / f"stew_mulhita_raw_labels_{split}.npy")
        self.subjects = np.load(POOLED_DIR / f"stew_mulhita_raw_subjects_{split}.npy", allow_pickle=True)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return (torch.from_numpy(self.pooled[i].astype(np.float32)),
                torch.tensor(int(self.labels[i]), dtype=torch.long))


def run_epoch(model, loader, criterion, optimizer=None):
    train = optimizer is not None
    model.train() if train else model.eval()
    tl, correct, total = 0.0, 0, 0
    with torch.set_grad_enabled(train):
        for x, y in loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            logits, _, _ = model(x)
            loss = criterion(logits, y)
            if train:
                optimizer.zero_grad(); loss.backward(); optimizer.step()
            tl += loss.item() * x.size(0)
            correct += (logits.argmax(1) == y).sum().item()
            total += x.size(0)
    return tl / total, correct / total


def subject_level_eval(model, ds):
    model.eval()
    preds = []
    with torch.no_grad():
        for x, _ in DataLoader(ds, batch_size=32, shuffle=False, num_workers=0):
            preds.append(model(x.to(DEVICE))[0].argmax(1).cpu().numpy())
    preds = np.concatenate(preds)
    groups = {}
    for s, y, p in zip(ds.subjects, ds.labels, preds):
        groups.setdefault((s, int(y)), []).append(int(p))
    correct = 0
    for (s, y), ps in sorted(groups.items()):
        maj = int(np.bincount(ps).argmax())
        ok = maj == y
        correct += ok
        print(f"  {s} (true={y}): majority_pred={maj} {'OK' if ok else 'WRONG'} ({len(ps)} seqs)")
    print(f"Subject-level accuracy: {correct}/{len(groups)} = {correct/len(groups):.3f}")


if __name__ == "__main__":
    if CKPT.exists():
        sys.exit(f"{CKPT} already exists. Refusing to overwrite.")

    train_ds, val_ds = PooledDS("train"), PooledDS("val")
    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=16, shuffle=False, num_workers=0)

    counts = np.bincount(train_ds.labels)
    cw = torch.tensor(counts.sum() / (len(counts) * counts), dtype=torch.float32).to(DEVICE)

    model = QuantumStressHead().to(DEVICE)   # in_dim=128 default
    criterion = FocalLoss(alpha=cw, gamma=2.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", patience=3, factor=0.5)

    best, wait = 0.0, 0
    for epoch in range(1, 31):
        trl, tra = run_epoch(model, train_loader, criterion, optimizer)
        vl, va = run_epoch(model, val_loader, criterion)
        scheduler.step(va)
        print(f"Epoch {epoch}/30 | train_loss={trl:.4f} acc={tra:.4f} | val_loss={vl:.4f} acc={va:.4f}")
        if va > best:
            best, wait = va, 0
            torch.save(model.state_dict(), CKPT)
            print(f"  -> saved best (val_acc={va:.4f})")
        else:
            wait += 1
            if wait >= 5:
                print(f"Early stopping at epoch {epoch}")
                break

    model.load_state_dict(torch.load(CKPT))
    print("\nVAL:");  subject_level_eval(model, val_ds)
    print("\nTEST:"); subject_level_eval(model, PooledDS("test"))