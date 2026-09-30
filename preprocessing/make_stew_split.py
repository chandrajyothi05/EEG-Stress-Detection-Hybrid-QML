"""
make_stew_split.py

Builds a subject-level train/val/test split for STEW's 48 subjects,
mirroring splitting.py's approach for EEGMAT (split by subject, never by
epoch). Uses the same proportions as the EEGMAT split (21/7/8 out of 36
subjects = 58.3%/19.4%/22.2%) scaled to STEW's 48 subjects: 28/9/11.

Unlike EEGMAT (imbalanced ~2.9:1 rest:stress overall, since block
lengths differ per subject), STEW's classes are already perfectly
balanced by construction (149 lo + 149 hi epochs per subject, identical
for every subject) -- so no class-imbalance-preservation check is needed
here the way splitting.py did for EEGMAT; a simple random subject
shuffle suffices.

Output: data/processed/stew_subject_split.npz with 'train'/'val'/'test'
keys (STEW01, STEW02, ... string ids, matching load_stew.py's
subject_ids convention), read the same way subject_split.npz already is
everywhere else in the pipeline.
"""

from pathlib import Path
import numpy as np

META_PATH = Path("data/processed/stew_eeg_denoised_metadata.npz")
OUT_PATH = Path("data/processed/stew_subject_split.npz")

SEED = 42
N_TRAIN, N_VAL, N_TEST = 28, 9, 11  # scaled from EEGMAT's 21/7/8 out of 36 -> 48


def main():
    meta = np.load(META_PATH, allow_pickle=True)
    subject_ids = meta["subject_ids"]
    unique_subjects = sorted(np.unique(subject_ids).tolist())

    print(f"Found {len(unique_subjects)} unique STEW subjects: {unique_subjects}")
    assert len(unique_subjects) == N_TRAIN + N_VAL + N_TEST, (
        f"Expected {N_TRAIN + N_VAL + N_TEST} subjects, found {len(unique_subjects)} -- "
        f"adjust N_TRAIN/N_VAL/N_TEST to match before proceeding"
    )

    rng = np.random.RandomState(SEED)
    shuffled = unique_subjects.copy()
    rng.shuffle(shuffled)

    train_subjects = shuffled[:N_TRAIN]
    val_subjects = shuffled[N_TRAIN:N_TRAIN + N_VAL]
    test_subjects = shuffled[N_TRAIN + N_VAL:]

    assert len(train_subjects) == N_TRAIN
    assert len(val_subjects) == N_VAL
    assert len(test_subjects) == N_TEST
    assert set(train_subjects).isdisjoint(val_subjects)
    assert set(train_subjects).isdisjoint(test_subjects)
    assert set(val_subjects).isdisjoint(test_subjects)

    print(f"\nTrain ({N_TRAIN}): {sorted(train_subjects)}")
    print(f"Val   ({N_VAL}): {sorted(val_subjects)}")
    print(f"Test  ({N_TEST}): {sorted(test_subjects)}")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        OUT_PATH,
        train=np.array(train_subjects, dtype=object),
        val=np.array(val_subjects, dtype=object),
        test=np.array(test_subjects, dtype=object),
    )
    print(f"\nSaved split to {OUT_PATH}")

    # Sanity check: since STEW is perfectly balanced per-subject (149/149),
    # every split will be exactly balanced too -- confirm this holds.
    y = meta["y"]
    for name, subjects in [("train", train_subjects), ("val", val_subjects), ("test", test_subjects)]:
        mask = np.isin(subject_ids, subjects)
        counts = np.bincount(y[mask])
        print(f"{name}: {mask.sum()} epochs, class balance {counts}")


if __name__ == "__main__":
    main()