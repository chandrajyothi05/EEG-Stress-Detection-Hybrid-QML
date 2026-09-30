"""
models/mulhita.py

REBUILT feature-based MuLHiTA-v1. The original models/mulhita.py source
and mulhita_best.pt checkpoint were lost from the repo (confirmed via
exhaustive search -- neither exists anywhere). This is a fresh
implementation based on the documented design decisions from earlier
work on this project, NOT a recovered original. Exact prior numbers
(EEGMAT val 11/14=78.6%, test 9/16=56.2%) will NOT reproduce on
retraining -- expect the same general behavior (more overfitting than
Bi-LSTM, roughly comparable-or-worse accuracy, ~2x Bi-LSTM's params),
not identical figures. State this plainly in the report.

Consumes the SAME (cm_seq, en_seq) sequence pairs Bi-LSTM does, at the
same architectural position -- this is the whole point of the
comparison. FeatureFusion/Reduction (the same FusionReductionBlock used
everywhere else in this project) projects each timestep to 128-dim,
trained jointly here (not precomputed), exactly as FusionBiLSTMAttention
does it. Then:

  - InterLTAM: a BLSTM runs over the WINDOW_LEN fused timesteps, then
    dot-product attention pools ACROSS those timesteps. This is
    architecturally the same mechanism as Bi-LSTM+Attention's own
    pooling step -- kept separate here with its own weights, as the
    paper's "Inter" (cross-slice) branch.
  - IntraLTAM: the paper's Intra-LTAM attends over raw TIME WITHIN each
    slice (see models/mulhita_raw.py for that faithful version). Here,
    each timestep is already a single 128-dim engineered feature
    vector, not a raw multi-timepoint signal -- there is no "time
    within slice" left to attend over. Documented previously as an
    unavoidable adaptation: reimplemented as CHANNEL attention instead
    -- at each timestep, an attention mechanism weighs the 128 feature
    dimensions against each other, producing a channel-reweighted
    vector per timestep. The WINDOW_LEN per-timestep vectors are then
    concatenated (matching the raw version's "concatenate across
    slices" pattern in Table I) and FC'd.
  - Final fusion: concatenation of Inter+Intra pooled vectors (matching
    the paper's methodology equation, consistent with the raw version),
    FC'd down to a 32-dim pooled vector.

WINDOW_LEN is a required constructor argument, built eagerly in
__init__ -- NOT inferred lazily at first forward() call. This
specifically avoids the bug documented from the original v1: a module
built lazily on first forward pass was constructed AFTER the optimizer,
so its parameters were silently never registered/trained. Every layer
here is built at construction time.
"""

import torch
import torch.nn as nn

from models.feature_fusion import FusionReductionBlock


class ChannelAttention(nn.Module):
    """Attention over the FEATURE/CHANNEL axis (dim), not over time --
    IntraLTAM's adaptation for feature-based (non-raw) input. At each
    timestep, learns which of the `dim` feature channels matter most,
    producing a channel-reweighted vector of the same shape."""

    def __init__(self, dim: int):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(dim, dim // 2),
            nn.Tanh(),
            nn.Linear(dim // 2, dim),
        )

    def forward(self, x: torch.Tensor):
        # x: (B, dim) -- one timestep's feature vector
        weights = torch.softmax(self.attn(x), dim=-1)  # (B, dim)
        return x * weights, weights


class InterLTAM(nn.Module):
    """Attention ACROSS the WINDOW_LEN timesteps."""

    def __init__(self, in_dim: int, hidden: int, window_len: int, dropout: float = 0.3):
        super().__init__()
        self.blstm = nn.LSTM(
            input_size=in_dim, hidden_size=hidden,
            num_layers=1, batch_first=True, bidirectional=True,
        )
        lstm_out_dim = hidden * 2
        self.context = nn.Parameter(torch.randn(lstm_out_dim) * 0.01)
        self.fc = nn.Sequential(
            nn.Linear(lstm_out_dim, lstm_out_dim), nn.ReLU(), nn.Dropout(dropout),
        )
        self.window_len = window_len  # fixed at construction, not inferred lazily

    def forward(self, x: torch.Tensor):
        # x: (B, T, in_dim)
        h, _ = self.blstm(x)                                    # (B, T, 2*hidden)
        scores = torch.matmul(h, self.context)                   # (B, T)
        weights = torch.softmax(scores, dim=1)                    # (B, T)
        pooled = (h * weights.unsqueeze(-1)).sum(dim=1)            # (B, 2*hidden)
        out = self.fc(pooled)
        return out, weights


class IntraLTAM(nn.Module):
    """Channel attention applied independently at each timestep, then
    concatenated across the WINDOW_LEN timesteps."""

    def __init__(self, in_dim: int, window_len: int, dropout: float = 0.3):
        super().__init__()
        self.channel_attn = ChannelAttention(in_dim)
        self.fc = nn.Sequential(
            nn.Linear(window_len * in_dim, window_len * in_dim),
            nn.ReLU(), nn.Dropout(dropout),
        )
        self.window_len = window_len  # fixed at construction, not inferred lazily
        self.in_dim = in_dim

    def forward(self, x: torch.Tensor):
        # x: (B, T, in_dim)
        B, T, D = x.shape
        x_flat = x.reshape(B * T, D)
        reweighted, weights = self.channel_attn(x_flat)            # (B*T, D)
        reweighted = reweighted.reshape(B, T * D)                   # concatenate across T
        out = self.fc(reweighted)
        return out, weights.reshape(B, T, D)


class MuLHiTA(nn.Module):
    """Feature-based MuLHiTA-v1 (REBUILT -- see module docstring)."""

    def __init__(
        self,
        convmixer_dim: int = 64,
        efficientnet_dim: int = 1280,
        fusion_shared_dim: int = 128,
        fusion_reduced_dim: int = 128,
        window_len: int = 10,
        inter_hidden: int = 32,
        n_classes: int = 2,
        pooled_dim: int = 32,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.fusion_reduction = FusionReductionBlock(
            convmixer_dim=convmixer_dim,
            efficientnet_dim=efficientnet_dim,
            shared_dim=fusion_shared_dim,
            reduced_dim=fusion_reduced_dim,
            dropout=dropout,
        )

        self.inter = InterLTAM(fusion_reduced_dim, inter_hidden, window_len, dropout)
        self.intra = IntraLTAM(fusion_reduced_dim, window_len, dropout)

        inter_dim = inter_hidden * 2
        intra_dim = window_len * fusion_reduced_dim
        self.fc = nn.Sequential(
            nn.Linear(inter_dim + intra_dim, pooled_dim), nn.ReLU(), nn.Dropout(dropout),
        )
        self.classifier = nn.Linear(pooled_dim, n_classes)

    def forward(self, cm_seq: torch.Tensor, en_seq: torch.Tensor):
        # cm_seq: (B, T, 64), en_seq: (B, T, 1280)
        B, T, _ = cm_seq.shape
        cm_flat = cm_seq.reshape(B * T, -1)
        en_flat = en_seq.reshape(B * T, -1)
        fused_flat = self.fusion_reduction(cm_flat, en_flat)
        fused_seq = fused_flat.reshape(B, T, -1)                    # (B, T, 128)

        v_inter, inter_weights = self.inter(fused_seq)
        v_intra, intra_weights = self.intra(fused_seq)

        v = torch.cat([v_inter, v_intra], dim=-1)
        pooled = self.fc(v)
        logits = self.classifier(pooled)

        return logits, pooled, {"inter_weights": inter_weights, "intra_weights": intra_weights}


if __name__ == "__main__":
    model = MuLHiTA()
    dummy_cm = torch.randn(4, 10, 64)
    dummy_en = torch.randn(4, 10, 1280)
    logits, pooled, attn = model(dummy_cm, dummy_en)
    print(f"Logits shape: {logits.shape}")                # expect (4, 2)
    print(f"Pooled shape: {pooled.shape}")                 # expect (4, 32)
    print(f"Inter attention weights shape: {attn['inter_weights'].shape}")   # expect (4, 10)
    print(f"Intra attention weights shape: {attn['intra_weights'].shape}")  # expect (4, 10, 128)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {n_params:,}")