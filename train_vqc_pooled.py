"""
train_vqc_pooled.py

Generic VQC-head trainer for any pooled-feature source (Bi-LSTM,
MuLHiTA-v1, MuLHiTA-raw) x any dataset -- same architecture/loss/
training loop as train_quantum_v3.py (class-weighted Focal Loss
gamma=2, early stopping patience=4), just with paths and in_dim
promoted to CLI arguments.

Usage (MuLHiTA-v1 on EEGMAT):
    python train_vqc_pooled.py ^
        --pooled-dir data/processed/pooled_features_mulhita_v1 ^
        --in-dim 32 ^
        --checkpoint-out checkpoints/mulhita_v1_quantum_head.pt

Usage (MuLHiTA-v1 on STEW):
    python train_vqc_pooled.py ^
        --pooled-dir data/processed/pooled_features_mulhita_v1_stew ^
        --in-dim 32 ^
        --checkpoint-out checkpoints/mulhita_v1_quantum_head_stew.pt
"""

import argparse
import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path
from torch.utils.data import DataLoader

from models.quantum_head import QuantumStressHead
from test_quantum_real_data import PooledFeaturesDataset


class FocalLoss(torch.nn.Module):
    def __init__(self, class_weights: torch.Tensor, gamma: float = 2.0):
        super().__init__()
        self.register_buffer("class_weights", class_weights)
        self.gamma = gamma

    def forward(self, logits, targets):
        log_probs = F.log_softmax(logits, dim=1)
        probs = log_probs.exp()
        log_p_t = log_probs.gather(1, targets.unsqueeze(1)).squeeze(1)
        p_t = probs.gather(1, targets.unsqueeze(1)).squeeze(1)
        alpha_t = self.class_weights[targets]
        return (-alpha_t * (1 - p_t).pow(self.gamma) * log_p_t).mean()


def compute_class_weights(labels_path, n_classes=2):
    labels = np.load(labels_path)
    counts = np.bincount(labels, minlength=n_classes).astype(np.float64)
    inv_freq = 1.0 / counts
    return torch.tensor(inv_freq / inv_freq.sum() * n_classes, dtype=torch.float32)


def confusion_matrix(preds, labels, n_classes=2):
    cm = torch.zeros(n_classes, n_classes, dtype=torch.int64)
    for p, l in zip(preds, labels):
        cm[l.item(), p.item()] += 1
    return cm


def evaluate(model, loader, criterion, device, n_classes=2):
    model.eval()
    total_loss, total = 0.0, 0
    all_preds, all_labels = [], []
    with torch.no_grad():
        for features, labels in loader:
            features, labels = features.to(device), labels.to(device)
            logits, _, _ = model(features)
            loss = criterion(logits, labels)
            total_loss += loss.item() * features.size(0)
            total += features.size(0)
            all_preds.append(logits.argmax(dim=1))
            all_labels.append(labels)
    all_preds, all_labels = torch.cat(all_preds), torch.cat(all_labels)
    acc = (all_preds == all_labels).float().mean().item()
    return total_loss / total, acc, confusion_matrix(all_preds, all_labels, n_classes)


def main(pooled_dir, in_dim, checkpoint_path, seed=42, device="cpu"):
    torch.manual_seed(seed)
    np.random.seed(seed)
    generator = torch.Generator().manual_seed(seed)

    pooled_dir = Path(pooled_dir)
    class_weights = compute_class_weights(str(pooled_dir / "labels_train.npy"))
    print(f"Class weights (train only): {class_weights.tolist()}")

    train_ds = PooledFeaturesDataset(str(pooled_dir / "pooled_train.npy"), str(pooled_dir / "labels_train.npy"))
    val_ds = PooledFeaturesDataset(str(pooled_dir / "pooled_val.npy"), str(pooled_dir / "labels_val.npy"))
    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True, generator=generator)
    val_loader = DataLoader(val_ds, batch_size=16, shuffle=False)

    model = QuantumStressHead(in_dim=in_dim).to(device)
    criterion = FocalLoss(class_weights=class_weights, gamma=2.0)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)

    max_epochs, patience = 50, 4
    best_val_loss, best_epoch, no_improve = float("inf"), -1, 0

    for epoch in range(1, max_epochs + 1):
        model.train()
        running_loss, n_seen = 0.0, 0
        for features, labels in train_loader:
            features, labels = features.to(device), labels.to(device)
            optimizer.zero_grad()
            logits, _, _ = model(features)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * features.size(0)
            n_seen += features.size(0)

        train_loss = running_loss / n_seen
        val_loss, val_acc, cm = evaluate(model, val_loader, criterion, device)

        improved = val_loss < best_val_loss
        if improved:
            best_val_loss, best_epoch, no_improve = val_loss, epoch, 0
            torch.save(model.state_dict(), checkpoint_path)
        else:
            no_improve += 1

        print(f"Epoch {epoch}/{max_epochs} | train_loss={train_loss:.4f} | "
              f"val_loss={val_loss:.4f} | val_acc={val_acc:.4f}"
              f"{'  <-- best so far' if improved else ''} (no improvement: {no_improve}/{patience})")

        if no_improve >= patience:
            print(f"\nEarly stopping at epoch {epoch}.")
            break

    print(f"\nBest checkpoint: epoch {best_epoch} (val_loss={best_val_loss:.4f}), saved to {checkpoint_path}")

    ce_criterion = torch.nn.CrossEntropyLoss()
    best_model = QuantumStressHead(in_dim=in_dim).to(device)
    best_model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    _, final_val_acc, final_cm = evaluate(best_model, val_loader, ce_criterion, device)

    tn, fp, fn, tp = final_cm.ravel()
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    print(f"SUMMARY pooled_dir={pooled_dir} in_dim={in_dim} seed={seed} best_epoch={best_epoch} "
          f"val_acc={final_val_acc:.4f} stress_precision={precision:.4f} "
          f"stress_recall={recall:.4f} stress_f1={f1:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pooled-dir", type=str, required=True)
    parser.add_argument("--in-dim", type=int, required=True)
    parser.add_argument("--checkpoint-out", type=str, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    main(args.pooled_dir, args.in_dim, args.checkpoint_out, seed=args.seed)