import numpy as np

def safe(label, fn):
    try:
        fn()
    except Exception as e:
        print(f"[{label}] FAILED: {type(e).__name__}: {e}")

def splits():
    for f in ["data/processed/subject_split.npz", "data/processed/stew_subject_split.npz"]:
        d = np.load(f, allow_pickle=True)
        print(f)
        for k in d.files:
            print(" ", k, d[k])

def metas():
    for f in ["data/processed/eeg_denoised_metadata.npz", "data/processed/stew_eeg_denoised_metadata.npz"]:
        m = np.load(f, allow_pickle=True)
        print(f, m.files)
        print("  y:", np.unique(m["y"], return_counts=True),
              "| unique subject ids:", len(np.unique(m["subject_ids"])))
        print("  first 5 subject_ids:", m["subject_ids"][:5])

def shapes():
    for f in ["data/processed/eeg_denoised.npy", "data/processed/stew_eeg_denoised.npy"]:
        print(f, np.load(f, mmap_mode="r").shape)

def align():
    for s in ["train", "val", "test"]:
        for n in ["subjects_seq", "labels_seq"]:
            a = np.load(f"data/processed/sequences/{n}_{s}.npy", allow_pickle=True)
            b = np.load(f"data/processed/raw_sequences/{n}_{s}.npy", allow_pickle=True)
            print(s, n, a.shape, b.shape, "identical:", np.array_equal(a, b))

for label, fn in [("splits", splits), ("metadata", metas), ("shapes", shapes), ("alignment", align)]:
    print("=" * 50, label)
    safe(label, fn)
