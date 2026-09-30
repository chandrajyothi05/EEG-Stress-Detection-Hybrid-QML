"""
check_stew_psd.py

STEW-specific PSD check, mirroring the role your original check_psd.py
played for EEGMAT: filtering.py's FilterConfig defaults (l_freq=0.5,
h_freq=None, apply_notch=False) were empirically tuned from EEGMAT's own
PSD shape and are NOT assumed to transfer to STEW -- different hardware
(Emotiv EPOC vs clinical EEG), different amplifier, possibly different
mains frequency. Run this BEFORE finalizing STEW's FilterConfig or
swt_denoise.py's DenoiseConfig.level.

What to look for in the printed/plotted PSD:
  - Is there a sharp low-pass rolloff already present (source data
    pre-filtered), or does content extend further up (needs your own
    low-pass)?
  - Is there a narrow notch dip at 50 Hz (Europe/Asia mains) or 60 Hz
    (Americas)? STEW was collected at Nanyang Technological University,
    Singapore -- 50 Hz mains is expected there, but verify rather than
    assume.
  - Is there significant low-frequency drift below ~1 Hz that needs a
    high-pass?

Run on a couple of different subjects/phases (not just one), since
filtering.py's own docstring notes its EEGMAT defaults were only
verified on Subject00 initially and should be spot-checked more broadly
-- same discipline applies here.
"""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import mne

from load_stew import load_stew_file, EPOC_CHANNEL_NAMES

OUT_DIR = Path(".")


def check_one_file(subject_num: int, phase: str):
    raw = load_stew_file(subject_num, phase)

    fig = raw.compute_psd(fmax=64.0, verbose="ERROR").plot(show=False)
    out_path = OUT_DIR / f"stew_sub{subject_num:02d}_{phase}_psd.png"
    fig.savefig(out_path, dpi=100)
    plt.close(fig)
    print(f"Saved {out_path}")

    # Also print a quick numeric summary: average power in a few bands,
    # so you don't have to eyeball the plot alone.
    psd, freqs = raw.compute_psd(fmax=64.0, verbose="ERROR").get_data(return_freqs=True)
    psd_mean = psd.mean(axis=0)  # average across channels

    bands = {
        "0-1 Hz (drift)": (0, 1),
        "1-4 Hz (delta)": (1, 4),
        "4-8 Hz (theta)": (4, 8),
        "8-13 Hz (alpha)": (8, 13),
        "13-30 Hz (beta)": (13, 30),
        "30-45 Hz (gamma)": (30, 45),
        "45-55 Hz (50Hz mains region)": (45, 55),
        "55-64 Hz (near Nyquist)": (55, 64),
    }
    print(f"  sub{subject_num:02d}_{phase} band-average power:")
    for name, (lo, hi) in bands.items():
        mask = (freqs >= lo) & (freqs < hi)
        if mask.any():
            print(f"    {name}: {psd_mean[mask].mean():.4e}")


if __name__ == "__main__":
    # Check a few different subjects/phases, not just one.
    for subject_num in [1, 4, 10]:
        for phase in ["lo", "hi"]:
            try:
                check_one_file(subject_num, phase)
            except FileNotFoundError as e:
                print(f"Skipping sub{subject_num:02d}_{phase}: {e}")
            print()