"""Exploratory associations between STEW workload ratings and saved OOF scores."""

from __future__ import annotations

import argparse
import csv
import math
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
DEEP_SCORES = (
    ROOT / "data" / "processed" / "experiments" / "validation_v1"
    / "oof_subject_condition_scores.csv"
)
WELCH_SCORES = (
    ROOT / "data" / "processed" / "experiments" / "welch_bandpower_v1"
    / "welch_oof_subject_condition_predictions.csv"
)
OUTPUT_DIR = (
    ROOT / "data" / "processed" / "experiments" / "stew_ratings_validity_v1"
)
DEEP_MODELS = (
    "bilstm_mlp",
    "bilstm_vqc",
    "mulhita_raw_mlp",
    "mulhita_raw_vqc",
    "mulhita_v1_mlp",
    "mulhita_v1_vqc",
)
WELCH_MODELS = ("logistic_regression", "svm")
MODEL_ORDER = DEEP_MODELS + WELCH_MODELS
EXPECTED_TRAINING_SUBJECTS = 28
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED_BASE = 20261202


@dataclass(frozen=True)
class Rating:
    subject_id: int
    raw_subject_id: str
    rest: float
    test: float


@dataclass(frozen=True)
class SubjectScore:
    fold: int
    score: float
    raw_subject_id: str


def normalize_subject_id(value: str) -> int:
    """Normalize numeric, subNN, SubjectNN, or STEWNN IDs to an integer."""
    match = re.fullmatch(r"(?:stew|subject|sub)?[\s_-]*0*(\d+)", value.strip(), re.I)
    if match is None:
        raise ValueError(f"Cannot normalize subject ID: {value!r}")
    return int(match.group(1))


def read_ratings(path: Path) -> dict[int, Rating]:
    ratings: dict[int, Rating] = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for line_number, row in enumerate(csv.reader(stream), start=1):
            if not row or all(not cell.strip() for cell in row):
                continue
            if (
                len(row) == 3
                and row[0].strip().lower() in {"subject", "subject_id"}
                and row[1].strip().lower() == "rest"
                and row[2].strip().lower() == "test"
            ):
                continue
            if len(row) != 3:
                raise ValueError(
                    f"{path}:{line_number}: expected subject, rest, test"
                )
            subject_id = normalize_subject_id(row[0])
            if subject_id in ratings:
                raise ValueError(
                    f"{path}:{line_number}: duplicate normalized subject ID "
                    f"{subject_id}"
                )
            try:
                rest, test = float(row[1]), float(row[2])
            except ValueError as exc:
                raise ValueError(
                    f"{path}:{line_number}: ratings must be numeric"
                ) from exc
            if not math.isfinite(rest) or not math.isfinite(test):
                raise ValueError(f"{path}:{line_number}: ratings must be finite")
            ratings[subject_id] = Rating(subject_id, row[0].strip(), rest, test)
    if not ratings:
        raise ValueError(f"No ratings found in {path}")
    return ratings


def read_score_file(
    path: Path,
    expected_models: tuple[str, ...],
    score_column: str,
) -> dict[str, dict[int, dict[int, SubjectScore]]]:
    """Read only STEW OOF rows, indexed by model, subject, and condition."""
    scores: dict[str, dict[int, dict[int, SubjectScore]]] = {
        model: {} for model in expected_models
    }
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"dataset", "model", "fold", "subject_id", "true_label", score_column}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError(f"{path}: missing required columns {sorted(required)}")
        for line_number, row in enumerate(reader, start=2):
            if row["dataset"].strip().lower() != "stew":
                continue
            model = row["model"].strip()
            if model not in scores:
                raise ValueError(f"{path}:{line_number}: unexpected STEW model {model!r}")
            try:
                subject_id = normalize_subject_id(row["subject_id"])
                label = int(row["true_label"])
                fold = int(row["fold"])
                score = float(row[score_column])
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"{path}:{line_number}: invalid subject, label, fold, or score"
                ) from exc
            if label not in (0, 1):
                raise ValueError(f"{path}:{line_number}: expected label 0 or 1")
            if not math.isfinite(score):
                raise ValueError(f"{path}:{line_number}: score must be finite")
            conditions = scores[model].setdefault(subject_id, {})
            if label in conditions:
                raise ValueError(
                    f"{path}:{line_number}: duplicate model/subject/label "
                    f"{model}/{subject_id}/{label}"
                )
            conditions[label] = SubjectScore(
                fold, score, row["subject_id"].strip()
            )

    for model, subjects in scores.items():
        if not subjects:
            raise ValueError(f"{path}: no STEW OOF rows found for {model}")
        for subject_id, conditions in subjects.items():
            if set(conditions) != {0, 1}:
                raise ValueError(
                    f"{path}: {model}/{subject_id} must have rest and task scores"
                )
            if conditions[0].fold != conditions[1].fold:
                raise ValueError(
                    f"{path}: {model}/{subject_id} conditions use different folds"
                )
    return scores


def load_all_scores() -> tuple[dict[str, dict[int, dict[int, SubjectScore]]], dict[int, set[str]]]:
    deep = read_score_file(DEEP_SCORES, DEEP_MODELS, "predicted_score")
    welch = read_score_file(WELCH_SCORES, WELCH_MODELS, "decision_score")
    combined = {**deep, **welch}
    cohorts = {model: set(subjects) for model, subjects in combined.items()}
    reference = cohorts[MODEL_ORDER[0]]
    for model, cohort in cohorts.items():
        if cohort != reference:
            raise ValueError(f"STEW OOF subject coverage differs for {model}")
    if len(reference) != EXPECTED_TRAINING_SUBJECTS:
        raise ValueError(
            f"Expected {EXPECTED_TRAINING_SUBJECTS} STEW OOF training subjects; "
            f"found {len(reference)}"
        )

    raw_ids: dict[int, set[str]] = {}
    for subjects in combined.values():
        for subject_id, conditions in subjects.items():
            raw_ids.setdefault(subject_id, set()).update(
                score.raw_subject_id for score in conditions.values()
            )
    return combined, raw_ids


def build_subject_pairs(
    model_scores: dict[int, dict[int, SubjectScore]],
    ratings: dict[int, Rating],
) -> list[dict[str, float | int]]:
    pairs = []
    for subject_id in sorted(set(model_scores) & set(ratings)):
        conditions = model_scores[subject_id]
        rest_score, task_score = conditions[0], conditions[1]
        if rest_score.fold != task_score.fold:
            raise ValueError(
                f"Subject {subject_id} rest/task scores are not from the same fold"
            )
        rating = ratings[subject_id]
        pairs.append({
            "subject_id": subject_id,
            "score_diff": task_score.score - rest_score.score,
            "task_score": task_score.score,
            "rating_diff": rating.test - rating.rest,
            "test_rating": rating.test,
        })
    return pairs


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return float("nan")
    return float(spearmanr(x, y).statistic)


def bootstrap_spearman_ci(
    x: np.ndarray,
    y: np.ndarray,
    rng: np.random.Generator,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
) -> tuple[float, float, int]:
    if n_resamples < 1:
        raise ValueError("n_resamples must be positive")
    samples = np.empty(n_resamples, dtype=np.float64)
    n = len(x)
    for index in range(n_resamples):
        selected = rng.integers(0, n, size=n)
        samples[index] = _spearman(x[selected], y[selected])
    finite = samples[np.isfinite(samples)]
    if not len(finite):
        return float("nan"), float("nan"), 0
    low, high = np.quantile(finite, [0.025, 0.975])
    return float(low), float(high), int(len(finite))


def summarize_model(
    model: str,
    model_index: int,
    pairs: list[dict[str, float | int]],
    n_resamples: int = BOOTSTRAP_RESAMPLES,
) -> list[dict[str, object]]:
    if len(pairs) < 2:
        raise ValueError(f"{model}: need at least two rated training subjects")
    metrics = (
        ("score_diff_vs_rating_diff", "score_diff", "rating_diff"),
        ("task_score_vs_test_rating", "task_score", "test_rating"),
    )
    rng = np.random.default_rng(BOOTSTRAP_SEED_BASE + model_index)
    output = []
    for metric, x_key, y_key in metrics:
        x = np.asarray([float(pair[x_key]) for pair in pairs], dtype=np.float64)
        y = np.asarray([float(pair[y_key]) for pair in pairs], dtype=np.float64)
        rho = _spearman(x, y)
        ci_low, ci_high, valid_resamples = bootstrap_spearman_ci(
            x, y, rng, n_resamples
        )
        output.append({
            "model": model,
            "metric": metric,
            "n": len(pairs),
            "rho": rho,
            "ci_95_low": ci_low,
            "ci_95_high": ci_high,
            "bootstrap_resamples": n_resamples,
            "valid_bootstrap_resamples": valid_resamples,
            "bootstrap_seed": BOOTSTRAP_SEED_BASE + model_index,
            "interpretation": "exploratory",
        })
    return output


def print_mapping(
    raw_score_ids: dict[int, set[str]],
    ratings: dict[int, Rating],
) -> None:
    print("Normalized STEW OOF subject -> ratings mapping:")
    for subject_id in sorted(raw_score_ids):
        score_ids = ", ".join(sorted(raw_score_ids[subject_id]))
        rating = ratings.get(subject_id)
        if rating is None:
            print(f"  {score_ids} -> {subject_id:02d}: no rating")
        else:
            print(f"  {score_ids} -> {rating.raw_subject_id}: matched")


def write_results(
    output_dir: Path,
    rows: list[dict[str, object]],
    n_rated: int,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=False)
    csv_path = output_dir / "stew_ratings_vs_scores_v1.csv"
    with csv_path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    readme = output_dir / "README.md"
    with readme.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(
            "# STEW ratings versus saved OOF scores\n\n"
            "These analyses are exploratory and make no multiple-comparison "
            "claims. Ratings reflect perceived workload, not stress. Recording "
            "order is confounded with condition, and the rated training sample "
            f"is small (n={n_rated}). Results are associations, not evidence of "
            "causality or clinical validity.\n\n"
            "Each subject contributes one paired rest/task OOF score from the "
            "same saved fold. Confidence intervals use 10,000 subject-level "
            "bootstrap resamples.\n"
        )


def _print_table(rows: list[dict[str, object]]) -> None:
    print("\nExploratory Spearman results (no multiple-comparison claims):")
    print(f"{'Model':24} {'Metric':34} {'n':>3} {'rho':>8} {'95% CI':>19}")
    for row in rows:
        rho = float(row["rho"])
        low = float(row["ci_95_low"])
        high = float(row["ci_95_high"])
        rho_text = f"{rho:.3f}" if math.isfinite(rho) else "nan"
        ci_text = (
            f"[{low:.3f}, {high:.3f}]"
            if math.isfinite(low) and math.isfinite(high) else "[nan, nan]"
        )
        print(
            f"{str(row['model']):24} {str(row['metric']):34} "
            f"{int(row['n']):3d} {rho_text:>8} {ci_text:>19}"
        )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ratings",
        type=Path,
        required=True,
        help="ratings.txt path, or a folder containing ratings.txt",
    )
    args = parser.parse_args(argv)
    ratings_path = args.ratings / "ratings.txt" if args.ratings.is_dir() else args.ratings
    if OUTPUT_DIR.exists():
        raise FileExistsError(f"Refusing to overwrite: {OUTPUT_DIR}")

    started = time.perf_counter()
    ratings = read_ratings(ratings_path)
    scores, raw_score_ids = load_all_scores()
    print_mapping(raw_score_ids, ratings)
    cohort = set(scores[MODEL_ORDER[0]])
    n_rated = len(cohort & set(ratings))
    print(
        f"Rated training subjects: {n_rated} of "
        f"{EXPECTED_TRAINING_SUBJECTS}"
    )

    result_rows: list[dict[str, object]] = []
    for model_index, model in enumerate(MODEL_ORDER):
        pairs = build_subject_pairs(scores[model], ratings)
        result_rows.extend(summarize_model(model, model_index, pairs))

    _print_table(result_rows)
    write_results(OUTPUT_DIR, result_rows, n_rated)
    print(f"\nSaved CSV: {OUTPUT_DIR / 'stew_ratings_vs_scores_v1.csv'}")
    print(f"Saved README: {OUTPUT_DIR / 'README.md'}")
    print(f"[complete] analysis elapsed {time.perf_counter() - started:.2f} s")


if __name__ == "__main__":
    main()
