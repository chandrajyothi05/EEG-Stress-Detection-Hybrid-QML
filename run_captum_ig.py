"""
run_captum_ig.py

Integrated Gradients explainability for all three sequence-model branches,
wired to your ACTUAL project classes -- no stubs left.

  - Bi-LSTM+Attention -> VQC (STEW). Chained end-to-end: pooled output is
    128-dim, matching QuantumStressHead's in_dim=128 exactly. This is the
    real "Bi-LSTM+Attention -> VQC" pipeline from the architecture diagram.

  - MuLHiTA-v1, attributed through its OWN classifier only, NOT chained to
    VQC. pooled_dim=32 doesn't match QuantumStressHead's in_dim=128, and
    evaluate_stew_test.py never routes MuLHiTA-v1 through QuantumStressHead
    either -- it uses MuLHiTA's own classifier output directly. So this
    reflects the real eval pipeline, not a limitation of this script.
    Report these results as "what MuLHiTA-v1's own classifier weighs."

  - MuLHiTA-raw -> VQC (EEGMAT). Chained end-to-end, same as Bi-LSTM:
    fc_dim=128 was deliberately built to match QuantumStressHead's input,
    per the model file's own comment. Uses mulhita_raw_best.pt +
    quantum_head_mulhita_raw_best.pt (EEGMAT-trained, NOT the STEW VQC
    checkpoint -- these are two separately-trained VQC heads).

Baselines:
  - cm_seq / en_seq (ConvMixer / EfficientNet activations): zero baseline.
    These are post-CNN feature-map activations, not raw signal, so "zero
    activation" is a defensible neutral reference.
  - raw EEG (MuLHiTA-raw): mean-signal baseline computed from the TRAINING
    split, preserving (M, C, T) structure (mean per slice-position, per
    channel, per timepoint) -- NOT a zero baseline. Flat-zero EEG has no
    real physiological meaning, per the reasoning already in
    models/mulhita_raw.py's own docstring about faithful reconstruction.

DEVICE NOTE: forced to CPU throughout. QuantumStressHead's PennyLane
circuit runs on default.qubit (a CPU simulator) regardless of what device
the surrounding torch tensors sit on, and mixing devices is more likely to
break than help. Both VQC-chained branches will be slow, since
QuantumStressHead.forward already loops per-sample in Python and IG
multiplies that by n_steps. MuLHiTA-raw is the heaviest of the three by a
wide margin (10 slices x 19 channels x 1000 timepoints through two
independent BLSTMs, then VQC, times n_steps) -- see train_mulhita_raw.py's
own COMPUTE COST WARNING. A timing pre-check runs automatically before the
full raw-branch loop; watch its estimate before letting the full loop run.
"""

import time
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from captum.attr import IntegratedGradients

from train_bilstm_stew import SequenceDatasetStew
from train_mulhita_raw import RawSequenceDataset
from models.bilstm_attention import FusionBiLSTMAttention
from models.mulhita import MuLHiTA
from models.mulhita_raw import MuLHiTARaw
from models.quantum_head import QuantumStressHead

DEVICE = "cpu"  # see DEVICE NOTE above

# STEW branches (Bi-LSTM+VQC, MuLHiTA-v1)
N_STEPS = 20
MAX_SAMPLES_PER_CLASS = 15

# MuLHiTA-raw + VQC (EEGMAT) -- start small; the timing pre-check will tell
# you whether these are safe to raise.
N_STEPS_RAW = 10
MAX_SAMPLES_PER_CLASS_RAW = 5


# ---------------------------------------------------------------------------
# Wrappers: Captum needs a single forward(...) -> logits per branch
# ---------------------------------------------------------------------------
class BiLSTMPlusVQC(nn.Module):
    def __init__(self, bilstm: FusionBiLSTMAttention, vqc: QuantumStressHead):
        super().__init__()
        self.bilstm = bilstm
        self.vqc = vqc

    def forward(self, cm_seq, en_seq):
        _, pooled, _ = self.bilstm(cm_seq, en_seq)   # (B, 128)
        logits, _, _ = self.vqc(pooled)
        return logits


class MuLHiTAStandalone(nn.Module):
    """MuLHiTA-v1's own classifier output -- NOT chained to VQC (dim mismatch)."""

    def __init__(self, mulhita: MuLHiTA):
        super().__init__()
        self.mulhita = mulhita

    def forward(self, cm_seq, en_seq):
        logits, _, _ = self.mulhita(cm_seq, en_seq)
        return logits


class MuLHiTARawPlusVQC(nn.Module):
    def __init__(self, mulhita_raw: MuLHiTARaw, vqc: QuantumStressHead):
        super().__init__()
        self.mulhita_raw = mulhita_raw
        self.vqc = vqc

    def forward(self, x):
        _, pooled, _ = self.mulhita_raw(x)   # (B, 128)
        logits, _, _ = self.vqc(pooled)
        return logits


def load_bilstm_plus_vqc() -> nn.Module:
    bilstm = FusionBiLSTMAttention().to(DEVICE)
    bilstm.load_state_dict(torch.load("bilstm_attention_stew_best.pt", map_location=DEVICE))

    vqc = QuantumStressHead().to(DEVICE)
    vqc.load_state_dict(torch.load("quantum_head_stew_best.pt", map_location=DEVICE))

    model = BiLSTMPlusVQC(bilstm, vqc).to(DEVICE)
    model.eval()
    return model


def load_mulhita() -> nn.Module:
    mulhita = MuLHiTA().to(DEVICE)
    mulhita.load_state_dict(torch.load("mulhita_stew_best.pt", map_location=DEVICE))

    model = MuLHiTAStandalone(mulhita).to(DEVICE)
    model.eval()
    return model


def load_mulhita_raw_plus_vqc() -> nn.Module:
    mulhita_raw = MuLHiTARaw().to(DEVICE)
    mulhita_raw.load_state_dict(torch.load("mulhita_raw_best.pt", map_location=DEVICE))

    vqc = QuantumStressHead().to(DEVICE)
    vqc.load_state_dict(torch.load("quantum_head_mulhita_raw_best.pt", map_location=DEVICE))

    model = MuLHiTARawPlusVQC(mulhita_raw, vqc).to(DEVICE)
    model.eval()
    return model


# ---------------------------------------------------------------------------
# IG driver -- STEW branches (two-tensor input: cm_seq, en_seq)
# ---------------------------------------------------------------------------
def run_ig(model: nn.Module, branch_name: str):
    ds = SequenceDatasetStew("test")

    cm_all = torch.stack([ds[i][0] for i in range(len(ds))]).to(DEVICE)   # (N, T, 64)
    en_all = torch.stack([ds[i][1] for i in range(len(ds))]).to(DEVICE)   # (N, T, 1280)
    y_all = torch.stack([ds[i][2] for i in range(len(ds))]).to(DEVICE)    # (N,)

    with torch.no_grad():
        preds = model(cm_all, en_all).argmax(dim=1)
    correct_mask = preds == y_all
    print(f"[{branch_name}] {correct_mask.sum().item()}/{len(y_all)} sequences correctly classified.")

    cm_baseline = torch.zeros(1, *cm_all.shape[1:], device=DEVICE)
    en_baseline = torch.zeros(1, *en_all.shape[1:], device=DEVICE)

    ig = IntegratedGradients(model)

    per_class_cm_attrs = {0: [], 1: []}
    per_class_en_attrs = {0: [], 1: []}
    per_class_counts = {0: 0, 1: 0}

    idxs = correct_mask.nonzero(as_tuple=True)[0].tolist()
    for i in idxs:
        target = int(y_all[i].item())
        if MAX_SAMPLES_PER_CLASS is not None and per_class_counts[target] >= MAX_SAMPLES_PER_CLASS:
            continue
        per_class_counts[target] += 1

        cm_in = cm_all[i:i + 1]
        en_in = en_all[i:i + 1]

        attr_cm, attr_en = ig.attribute(
            inputs=(cm_in, en_in),
            baselines=(cm_baseline, en_baseline),
            target=target,
            n_steps=N_STEPS,
        )
        per_class_cm_attrs[target].append(attr_cm.detach().cpu().numpy().squeeze(0))  # (T, 64)
        per_class_en_attrs[target].append(attr_en.detach().cpu().numpy().squeeze(0))  # (T, 1280)

    results = {}
    for c in (0, 1):
        if per_class_counts[c] == 0:
            continue
        results[c] = {
            "cm": np.mean(np.stack(per_class_cm_attrs[c]), axis=0),  # (T, 64)
            "en": np.mean(np.stack(per_class_en_attrs[c]), axis=0),  # (T, 1280)
            "n": per_class_counts[c],
        }
    return results


def plot_results(results: dict, branch_name: str, class_names=("no_stress", "stress")):
    fig, axes = plt.subplots(1, 2, figsize=(14, 4))

    for c, r in results.items():
        temporal_cm = np.abs(r["cm"]).sum(axis=1)
        temporal_en = np.abs(r["en"]).sum(axis=1)
        axes[0].plot(temporal_cm, marker="o", label=f"{class_names[c]} ConvMixer (n={r['n']})")
        axes[0].plot(temporal_en, marker="s", label=f"{class_names[c]} EfficientNet (n={r['n']})")

    axes[0].set_title(f"{branch_name} -- temporal saliency")
    axes[0].set_xlabel("Timestep (within WINDOW_LEN=10 sequence)")
    axes[0].set_ylabel("Sum |attribution| across channels")
    axes[0].legend(fontsize=8)

    for c, r in results.items():
        channel_cm = np.abs(r["cm"]).sum(axis=0)
        axes[1].plot(channel_cm, label=f"{class_names[c]} (n={r['n']})")

    axes[1].set_title(f"{branch_name} -- ConvMixer channel saliency")
    axes[1].set_xlabel("ConvMixer channel index (0-63)")
    axes[1].set_ylabel("Sum |attribution| across timesteps")
    axes[1].legend(fontsize=8)

    fig.tight_layout()
    out_path = f"ig_{branch_name}.png"
    fig.savefig(out_path, dpi=150)
    print(f"Saved {out_path}")


# ---------------------------------------------------------------------------
# IG driver -- MuLHiTA-raw + VQC (single raw-EEG tensor input)
# ---------------------------------------------------------------------------
def run_ig_raw(model: nn.Module, branch_name: str = "mulhita_raw_plus_vqc"):
    train_ds = RawSequenceDataset("train")
    test_ds = RawSequenceDataset("test")

    # Mean-signal baseline from the TRAINING split, preserving (M, C, T)
    # structure -- NOT zero. See module docstring for why.
    baseline = torch.from_numpy(train_ds.raw_seq.astype(np.float32)).mean(
        dim=0, keepdim=True
    ).to(DEVICE)  # (1, M, C, T)

    x_all = torch.stack([test_ds[i][0] for i in range(len(test_ds))]).to(DEVICE)  # (N, M, C, T)
    y_all = torch.stack([test_ds[i][1] for i in range(len(test_ds))]).to(DEVICE)  # (N,)

    with torch.no_grad():
        preds = model(x_all).argmax(dim=1)
    correct_mask = preds == y_all
    print(f"[{branch_name}] {correct_mask.sum().item()}/{len(y_all)} sequences correctly classified.")

    ig = IntegratedGradients(model)

    idxs = correct_mask.nonzero(as_tuple=True)[0].tolist()
    if not idxs:
        print(f"[{branch_name}] No correctly-classified test sequences -- nothing to attribute.")
        return {}

    # --- Timing pre-check: mirrors train_mulhita_raw.py's own --time-check
    # habit. Time ONE attribution call before committing to the full loop.
    first_idx = idxs[0]
    first_target = int(y_all[first_idx].item())
    t0 = time.time()
    _ = ig.attribute(
        inputs=x_all[first_idx:first_idx + 1],
        baselines=baseline,
        target=first_target,
        n_steps=N_STEPS_RAW,
    )
    per_sample_time = time.time() - t0
    n_planned = min(len(idxs), MAX_SAMPLES_PER_CLASS_RAW * 2) if MAX_SAMPLES_PER_CLASS_RAW else len(idxs)
    est_total_min = per_sample_time * n_planned / 60
    print(f"[{branch_name}] One IG call took {per_sample_time:.1f}s at n_steps={N_STEPS_RAW}. "
          f"Estimated total for ~{n_planned} samples: {est_total_min:.1f} min. "
          f"(Lower N_STEPS_RAW or MAX_SAMPLES_PER_CLASS_RAW at the top of this file if that's too slow.)")

    per_class_attrs = {0: [], 1: []}
    per_class_counts = {0: 0, 1: 0}

    for i in idxs:
        target = int(y_all[i].item())
        if MAX_SAMPLES_PER_CLASS_RAW is not None and per_class_counts[target] >= MAX_SAMPLES_PER_CLASS_RAW:
            continue
        per_class_counts[target] += 1

        attr = ig.attribute(
            inputs=x_all[i:i + 1],
            baselines=baseline,
            target=target,
            n_steps=N_STEPS_RAW,
        )
        per_class_attrs[target].append(attr.detach().cpu().numpy().squeeze(0))  # (M, C, T)

    results = {}
    for c in (0, 1):
        if per_class_counts[c] == 0:
            continue
        results[c] = {
            "attr": np.mean(np.stack(per_class_attrs[c]), axis=0),  # (M, C, T)
            "n": per_class_counts[c],
        }
    return results


def plot_results_raw(results: dict, branch_name: str = "mulhita_raw_plus_vqc",
                      class_names=("no_stress", "stress")):
    fig, axes = plt.subplots(1, 2, figsize=(14, 4))

    for c, r in results.items():
        attr = r["attr"]  # (M, C, T)
        slice_saliency = np.abs(attr).sum(axis=(1, 2))  # (M,) -- sum over C, T
        axes[0].plot(slice_saliency, marker="o", label=f"{class_names[c]} (n={r['n']})")

    axes[0].set_title(f"{branch_name} -- slice (window-position) saliency")
    axes[0].set_xlabel("Slice index (within WINDOW_LEN=10 sequence)")
    axes[0].set_ylabel("Sum |attribution| across channels & time")
    axes[0].legend(fontsize=8)

    for c, r in results.items():
        attr = r["attr"]
        channel_saliency = np.abs(attr).sum(axis=(0, 2))  # (C,) -- sum over M, T
        axes[1].plot(channel_saliency, marker="s", label=f"{class_names[c]} (n={r['n']})")

    axes[1].set_title(f"{branch_name} -- EEG channel saliency")
    axes[1].set_xlabel("EEG channel index (0-18)")
    axes[1].set_ylabel("Sum |attribution| across slices & time")
    axes[1].legend(fontsize=8)

    fig.tight_layout()
    out_path = f"ig_{branch_name}.png"
    fig.savefig(out_path, dpi=150)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    print("=== Bi-LSTM+Attention -> VQC (STEW, chained, real architecture) ===")
    bilstm_vqc_model = load_bilstm_plus_vqc()
    bilstm_results = run_ig(bilstm_vqc_model, "bilstm_plus_vqc")
    plot_results(bilstm_results, "bilstm_plus_vqc")

    print("\n=== MuLHiTA-v1 (STEW, own classifier, not chained to VQC) ===")
    mulhita_model = load_mulhita()
    mulhita_results = run_ig(mulhita_model, "mulhita_v1")
    plot_results(mulhita_results, "mulhita_v1")

    print("\n=== MuLHiTA-raw -> VQC (EEGMAT, chained) ===")
    mulhita_raw_model = load_mulhita_raw_plus_vqc()
    mulhita_raw_results = run_ig_raw(mulhita_raw_model, "mulhita_raw_plus_vqc")
    if mulhita_raw_results:
        plot_results_raw(mulhita_raw_results, "mulhita_raw_plus_vqc")

    # Bi-LSTM vs MuLHiTA-v1: directly comparable, same cm_seq/en_seq input space.
    for c in (0, 1):
        if c in bilstm_results and c in mulhita_results:
            corr = np.corrcoef(
                np.abs(bilstm_results[c]["cm"]).sum(axis=0),
                np.abs(mulhita_results[c]["cm"]).sum(axis=0),
            )[0, 1]
            print(f"ConvMixer channel-saliency correlation (bilstm+vqc vs mulhita_v1, "
                  f"class={c}): {corr:.3f}")

    # Bi-LSTM (STEW) vs MuLHiTA-raw (EEGMAT): both use WINDOW_LEN=10, so their
    # "which of the 10 window positions mattered" axis lines up structurally --
    # but the underlying signal is different (post-CNN activations vs raw EEG)
    # AND the datasets are different (STEW vs EEGMAT), so treat any correlation
    # here as suggestive, not as strong evidence either way.
    if mulhita_raw_results:
        for c in (0, 1):
            if c in bilstm_results and c in mulhita_raw_results:
                bilstm_temporal = (
                    np.abs(bilstm_results[c]["cm"]).sum(axis=1)
                    + np.abs(bilstm_results[c]["en"]).sum(axis=1)
                )
                raw_slice_saliency = np.abs(mulhita_raw_results[c]["attr"]).sum(axis=(1, 2))
                corr = np.corrcoef(bilstm_temporal, raw_slice_saliency)[0, 1]
                print(f"Window-position saliency correlation (bilstm+vqc [STEW] vs "
                      f"mulhita_raw+vqc [EEGMAT], class={c}): {corr:.3f} "
                      f"(different datasets -- read as suggestive only)")