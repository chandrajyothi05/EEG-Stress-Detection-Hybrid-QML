from pathlib import Path
from collections import defaultdict
import time, argparse, sys
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, Subset

from models.mulhita_raw import MuLHiTARaw

SEED = 42
torch.manual_seed(SEED); np.random.seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEQ_DIR = Path("data/processed/raw_sequences")
CKPT = Path("mulhita_raw_stew_best.pt")


class FocalLoss(nn.Module):
    def __init__(self, alpha, gamma=2.0):
        super().__init__()
        self.alpha, self.gamma = alpha, gamma

    def forward(self, logits, targets):
        ce = nn.functional.cross_entropy(logits, targets, reduction="none")
        pt = torch.exp(-ce)
        return (self.alpha[targets] * (1 - pt) ** self.gamma * ce).mean()


class RawSequenceDatasetStew(Dataset):
    def __init__(self, split):
        self.raw_seq = np.load(SEQ_DIR / f"stew_raw_seq_{split}.npy")
        self.labels = np.load(SEQ_DIR / f"stew_raw_labels_seq_{split}.npy")
        self.subjects = np.load(SEQ_DIR / f"stew_raw_subjects_seq_{split}.npy", allow_pickle=True)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return (torch.from_numpy(self.raw_seq[i].astype(np.float32)),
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
    loader = DataLoader(ds, batch_size=16, shuffle=False, num_workers=0)
    preds = []
    with torch.no_grad():
        for x, _ in loader:
            preds.append(model(x.to(DEVICE))[0].argmax(1).cpu().numpy())
    preds = np.concatenate(preds)
    groups = defaultdict(list)
    for s, y, p in zip(ds.subjects, ds.labels, preds):
        groups[(s, int(y))].append(int(p))
    correct = 0
    for (s, y), ps in sorted(groups.items()):
        maj = int(np.bincount(ps).argmax())
        ok = maj == y
        correct += ok
        print(f"  {s} (true={y}): majority_pred={maj} {'OK' if ok else 'WRONG'} ({len(ps)} seqs)")
    print(f"Subject-level accuracy: {correct}/{len(groups)} = {correct/len(groups):.3f}")
    return correct, len(groups)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--time-check", action="store_true")
    args = ap.parse_args()

    train_ds, val_ds = RawSequenceDatasetStew("train"), RawSequenceDatasetStew("val")

    if args.time_check:
        small = DataLoader(Subset(train_ds, range(32)), batch_size=8, shuffle=True, num_workers=0)
        m = MuLHiTARaw(n_channels=14).to(DEVICE)
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
        t0 = time.time()
        run_epoch(m, small, nn.CrossEntropyLoss(), opt)
        per = (time.time() - t0) / 32
        print(f"{per*1000:.1f} ms/seq -> ~{per*len(train_ds)/60:.1f} min per full epoch")
        sys.exit()

    if CKPT.exists():
        sys.exit(f"{CKPT} already exists. Refusing to overwrite; move or rename it first.")

    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=16, shuffle=False, num_workers=0)

    counts = np.bincount(train_ds.labels)
    cw = torch.tensor(counts.sum() / (len(counts) * counts), dtype=torch.float32).to(DEVICE)
    print("Class weights:", cw)

    model = MuLHiTARaw(n_channels=14).to(DEVICE)
    print(f"Params: {sum(p.numel() for p in model.parameters()):,}")

    criterion = FocalLoss(alpha=cw, gamma=2.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", patience=3, factor=0.5)

    best, wait = 0.0, 0
    for epoch in range(1, 31):
        t0 = time.time()
        trl, tra = run_epoch(model, train_loader, criterion, optimizer)
        vl, va = run_epoch(model, val_loader, criterion)
        scheduler.step(va)
        print(f"Epoch {epoch}/30 | train_loss={trl:.4f} acc={tra:.4f} | "
              f"val_loss={vl:.4f} acc={va:.4f} | {time.time()-t0:.1f}s")
        if va > best:
            best, wait = va, 0
            torch.save(model.state_dict(), CKPT)
            print(f"  -> saved best (val_acc={va:.4f})")
        else:
            wait += 1
            if wait >= 5:
                print(f"Early stopping at epoch {epoch}")
                break

    print(f"\nBest val_acc (sequence-level): {best:.4f}")
    model.load_state_dict(torch.load(CKPT))
    print("\nVAL:");  subject_level_eval(model, val_ds)
    print("\nTEST:"); subject_level_eval(model, RawSequenceDatasetStew("test"))