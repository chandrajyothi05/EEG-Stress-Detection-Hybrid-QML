"""
models/mulhita_raw.py

Faithful(er) raw-EEG MuLHiTA, built directly from Table I and Fig. 1 of
Xia et al. 2022 (IEEE TNNLS), now that both have been confirmed:

  - Intra-LTAM and Inter-LTAM are two SEPARATE, independently-parameterized
    branches, each its own {BLSTM(L) -> BatchNorm -> Attention -> FC} stack
    (Table I lists the identical layer sequence twice, once per branch;
    Fig. 1 draws two distinct BLSTM Layer blocks, one per branch box).
  - Final fusion is CONCATENATION (Table I: "Concatenate" layer,
    output 1x[2*2*L*M]), not summation -- the paper abstract's "summed"
    is loose prose; the methodology equation V=Connect(vintra,vinter) is
    authoritative.
  - Both branches share the same first stage (their own BLSTM run
    independently per slice, producing a "Temporal Feature" hidden
    matrix per slice) and differ only in which axis their attention
    module pools over: Intra-LTAM attends over TIME WITHIN each slice;
    Inter-LTAM attends ACROSS the M slices.

ONE REMAINING INTERPRETIVE CHOICE (documented, not hidden): the paper's
equations (6)-(8) describing Inter-LTAM's cross-slice attention are
internally inconsistent in the extracted text (dimensions T and M are
used interchangeably in places, likely an artifact of PDF/OCR
extraction losing subscripts). To get from each slice's raw BLSTM
output -- a (T, 2L) matrix -- to something attention can weigh ACROSS
the M slices, each slice must first be summarized into a single vector.
This implementation uses mean-pooling over time (the simplest, most
defensible choice) to produce that per-slice summary before applying
the cross-slice softmax attention. This is a reasonable, clearly-flagged
reconstruction of the paper's intent, not a verified bit-for-bit match
-- worth stating plainly in the report.

Input format: (B, M, C, T) raw EEG slices -- M=WINDOW_LEN slices, each
C channels x T timepoints, matching build_raw_sequences.py's output
(after transposing to (B, M, T, C) for the BLSTM's expected input order).
"""

import torch
import torch.nn as nn


class DotProductAttention(nn.Module):
    """A = softmax(H . a), v = sum(A * H) -- matches the paper's
    Al = softmax(Hl^T . al) formulation (Eq. 4)."""

    def __init__(self, dim: int):
        super().__init__()
        self.context = nn.Parameter(torch.randn(dim) * 0.01)

    def forward(self, h_seq: torch.Tensor):
        # h_seq: (B, N, dim)
        scores = torch.matmul(h_seq, self.context)          # (B, N)
        weights = torch.softmax(scores, dim=1)               # (B, N)
        pooled = (h_seq * weights.unsqueeze(-1)).sum(dim=1)  # (B, dim)
        return pooled, weights


class PerSliceBLSTM(nn.Module):
    """Runs a BLSTM independently over each of the M slices (shared
    weights across slices -- M is folded into the batch dimension), the
    shared first stage both Intra-LTAM and Inter-LTAM branches use,
    matching Fig. 1's per-branch 'BLSTM Layer -> Temporal Feature' step."""

    def __init__(self, n_channels: int, hidden: int, dropout: float = 0.3):
        super().__init__()
        self.blstm = nn.LSTM(
            input_size=n_channels, hidden_size=hidden,
            num_layers=1, batch_first=True, bidirectional=True,
        )
        self.batch_norm = nn.BatchNorm1d(hidden * 2)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor):
        # x: (B, M, T, C)
        B, M, T, C = x.shape
        x_flat = x.reshape(B * M, T, C)               # fold M into batch
        h, _ = self.blstm(x_flat)                       # (B*M, T, 2*hidden)
        h = self.batch_norm(h.transpose(1, 2)).transpose(1, 2)  # BN over channel dim
        h = self.dropout(h)
        h = h.reshape(B, M, T, -1)                       # (B, M, T, 2*hidden)
        return h


class IntraLTAM(nn.Module):
    """Attention over TIME WITHIN each slice (Eq. 1-5): per-slice pooled
    vector, then concatenated across the M slices and FC'd."""

    def __init__(self, n_channels: int, hidden: int, window_len: int, dropout: float = 0.3):
        super().__init__()
        self.backbone = PerSliceBLSTM(n_channels, hidden, dropout)
        self.attention = DotProductAttention(dim=hidden * 2)  # attends over T
        self.fc = nn.Sequential(
            nn.Linear(window_len * hidden * 2, window_len * hidden * 2),
            nn.ReLU(), nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor):
        # x: (B, M, T, C)
        h = self.backbone(x)                              # (B, M, T, 2*hidden)
        B, M, T, C = h.shape
        h_flat = h.reshape(B * M, T, C)
        pooled, weights = self.attention(h_flat)           # (B*M, 2*hidden), (B*M, T)
        pooled = pooled.reshape(B, M, C)                    # (B, M, 2*hidden) -- one vector per slice
        concat = pooled.reshape(B, M * C)                   # concatenate across the M slices
        out = self.fc(concat)                                # (B, M * 2*hidden)
        return out, weights.reshape(B, M, T)


class InterLTAM(nn.Module):
    """Attention ACROSS the M slices (Eq. 6-8): each slice is first
    mean-pooled over time to a summary vector (the interpretive choice
    documented in the module docstring above), then attention weighs
    the M slices against each other."""

    def __init__(self, n_channels: int, hidden: int, window_len: int, dropout: float = 0.3):
        super().__init__()
        self.backbone = PerSliceBLSTM(n_channels, hidden, dropout)  # separate weights from IntraLTAM's
        self.attention = DotProductAttention(dim=hidden * 2)  # attends over M
        self.fc = nn.Sequential(
            nn.Linear(window_len * hidden * 2, window_len * hidden * 2),
            nn.ReLU(), nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor):
        # x: (B, M, T, C)
        h = self.backbone(x)                              # (B, M, T, 2*hidden)
        slice_summary = h.mean(dim=2)                       # (B, M, 2*hidden) -- mean-pool over time
        pooled, weights = self.attention(slice_summary)     # pooled: (B, 2*hidden), weights: (B, M)

        # Gate each slice's summary by its cross-slice attention weight
        # (keeps the M-slice structure, matching Table I's per-branch
        # output size 1x[2LM] rather than collapsing to a single 2L vector)
        gated = slice_summary * weights.unsqueeze(-1)        # (B, M, 2*hidden)
        flat = gated.reshape(gated.shape[0], -1)             # (B, M * 2*hidden)
        out = self.fc(flat)
        return out, weights


class MuLHiTARaw(nn.Module):
    def __init__(
        self,
        n_channels: int = 19,
        hidden: int = 16,       # paper uses 256; reduced for CPU feasibility -- see report note
        window_len: int = 10,
        fc_dim: int = 128,       # matches QuantumStressHead's in_dim, so it slots in unchanged
        n_classes: int = 2,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.intra = IntraLTAM(n_channels, hidden, window_len, dropout)
        self.inter = InterLTAM(n_channels, hidden, window_len, dropout)

        branch_dim = window_len * hidden * 2
        self.fc = nn.Sequential(
            nn.Linear(branch_dim * 2, fc_dim), nn.ReLU(), nn.Dropout(dropout)
        )
        self.classifier = nn.Linear(fc_dim, n_classes)

    def forward(self, x: torch.Tensor):
        # x: (B, M, C, T) as produced by build_raw_sequences.py -- transpose to (B, M, T, C)
        x = x.transpose(2, 3)

        v_intra, intra_weights = self.intra(x)
        v_inter, inter_weights = self.inter(x)

        v = torch.cat([v_intra, v_inter], dim=-1)   # CONCATENATE, per Table I
        pooled = self.fc(v)
        logits = self.classifier(pooled)

        return logits, pooled, {"intra_weights": intra_weights, "inter_weights": inter_weights}


if __name__ == "__main__":
    model = MuLHiTARaw()
    dummy = torch.randn(4, 10, 19, 1000)  # (B, M=10, C=19, T=1000)
    logits, pooled, attn = model(dummy)
    print(f"Logits shape: {logits.shape}")               # expect (4, 2)
    print(f"Pooled shape: {pooled.shape}")                # expect (4, 128)
    print(f"Intra attention weights shape: {attn['intra_weights'].shape}")  # expect (4, 10, 1000)
    print(f"Inter attention weights shape: {attn['inter_weights'].shape}")  # expect (4, 10)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {n_params:,}")