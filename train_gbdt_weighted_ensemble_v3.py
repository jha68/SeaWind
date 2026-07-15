from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from validation_gbdt_v3 import CAPACITY_KWH, TARGET_COLS, official_group_metrics


ROBUST_STD_PENALTY = 0.3
WORST_TARGET_PENALTY = 0.1
MAX_NONZERO = 5
MAX_CANDIDATE_WEIGHT = 0.70
MAX_FAMILY_WEIGHT = 0.85
WEIGHT_TOLERANCE = 1e-8
OOF_KEY_COLUMNS = ("target", "fold_id", "forecast_kst_dtm")
SUBMISSION_KEY_COLUMNS = ("forecast_id", "forecast_kst_dtm")
COARSE_STEP = 0.10
REFINEMENT_STEP = 0.05
SEARCH_TOP_K = 10
CONDITIONAL_SHIFTS = (0.05, 0.10, 0.15)
MIN_CONDITIONAL_ROBUST_GAIN = 0.0005
MIN_CONDITIONAL_IMPROVED_FOLDS = 2
MAX_CONDITIONAL_TARGET_DROP = 0.001
MAX_TEST_TOTAL_MOVEMENT = 0.05
DIAGNOSTIC_PREVIEW_LIMITS: dict[str, int | None] = {
    "condition_gate": 200,
    "pool_selection": None,
}
FINAL_DIAGNOSTIC_TABLE_NAMES = frozenset(
    {
        "top_errors",
        "ficr_segments",
        "pair_win_loss",
        "pair_diagnostics",
        "oracle_summary",
        "spread_diagnostics",
        "condition_gate",
        "pool_selection",
    }
)
DEPLOYED_ENSEMBLE_ARTIFACT_DIR = Path(
    "reports/artifacts/gbdt_weighted_ensemble_v3"
)


def _simplex_units(candidate_count: int, units: int) -> list[tuple[int, ...]]:
    rows: list[tuple[int, ...]] = []

    def visit(index: int, remaining: int, prefix: tuple[int, ...]) -> None:
        if index == candidate_count - 1:
            rows.append((*prefix, remaining))
            return
        for value in range(remaining + 1):
            visit(index + 1, remaining - value, (*prefix, value))

    visit(0, units, ())
    return rows


def enumerate_simplex(candidate_count: int, step: float) -> np.ndarray:
    """Enumerate a simplex on an exact reciprocal integer grid."""
    if isinstance(candidate_count, bool) or not isinstance(
        candidate_count, (int, np.integer)
    ):
        raise TypeError("candidate_count must be an integer")
    if candidate_count < 1:
        raise ValueError("candidate_count must be positive")
    if not np.isfinite(step) or step <= 0.0:
        raise ValueError("step must be finite and positive")
    units = int(round(1.0 / float(step)))
    if units < 1 or not np.isclose(units * float(step), 1.0, rtol=0.0, atol=1e-12):
        raise ValueError("step must divide one into an integer number of units")
    integer_rows = _simplex_units(int(candidate_count), units)
    return np.asarray(integer_rows, dtype=float) / units


def weight_passes_constraints(
    weight: Sequence[float] | np.ndarray,
    families: Sequence[str],
    *,
    tolerance: float = WEIGHT_TOLERANCE,
    max_nonzero: int = MAX_NONZERO,
    max_candidate_weight: float = MAX_CANDIDATE_WEIGHT,
    max_family_weight: float = MAX_FAMILY_WEIGHT,
) -> bool:
    values = np.asarray(weight, dtype=float)
    if values.ndim != 1 or len(values) != len(families) or len(values) == 0:
        return False
    if not np.isfinite(values).all() or (values < 0.0).any():
        return False
    if abs(float(values.sum()) - 1.0) > tolerance:
        return False
    support = int(np.count_nonzero(values > 0.0))
    if support == 0 or support > max_nonzero:
        return False
    if float(values.max()) > np.nextafter(float(max_candidate_weight), np.inf):
        return False
    family_values = np.asarray([str(family) for family in families], dtype=object)
    for family in sorted(set(family_values)):
        family_total = float(values[family_values == family].sum())
        if family_total > np.nextafter(float(max_family_weight), np.inf):
            return False
    return True


def _blend_single_weight(
    predictions: np.ndarray,
    weight: Sequence[float] | np.ndarray,
) -> np.ndarray:
    prediction_matrix = np.asarray(predictions, dtype=float)
    values = np.asarray(weight, dtype=float)
    if prediction_matrix.ndim != 2 or values.shape != (prediction_matrix.shape[1],):
        raise ValueError("Blend requires one weight per prediction column")
    anchor = prediction_matrix[:, 0]
    return anchor + (prediction_matrix - anchor[:, None]) @ values


def _blend_and_clip(
    target: str,
    predictions: np.ndarray,
    weight: Sequence[float] | np.ndarray,
) -> np.ndarray:
    blended = _blend_single_weight(predictions, weight)
    return np.clip(blended, 0.0, CAPACITY_KWH[target])


def _candidate_order(
    aligned: Mapping[str, pd.DataFrame],
    candidates: Sequence[str] | None,
) -> tuple[str, ...]:
    ordered = tuple(
        str(candidate)
        for candidate in (candidates if candidates is not None else aligned)
    )
    if not ordered:
        raise ValueError("At least one candidate is required")
    if len(ordered) != len(set(ordered)):
        raise ValueError("Candidate identities must be unique")
    missing = [candidate for candidate in ordered if candidate not in aligned]
    if missing:
        raise ValueError(f"Aligned OOF is missing candidates {missing}")
    return ordered


def _aligned_reference(
    aligned: Mapping[str, pd.DataFrame],
    candidates: Sequence[str],
) -> pd.DataFrame:
    required = [*OOF_KEY_COLUMNS, "actual", "prediction"]
    reference_name = candidates[0]
    reference = aligned[reference_name].reset_index(drop=True).copy()
    missing = [column for column in required if column not in reference]
    if missing:
        raise ValueError(f"{reference_name}: missing aligned OOF columns {missing}")
    if reference.duplicated(list(OOF_KEY_COLUMNS)).any():
        raise ValueError(f"{reference_name}: duplicate aligned OOF keys")
    reference_keys = reference.loc[:, list(OOF_KEY_COLUMNS)]
    reference_actual = reference["actual"].to_numpy(dtype=float)
    if not np.isfinite(reference_actual).all():
        raise ValueError("Aligned OOF actual values must be finite")
    for candidate in candidates:
        frame = aligned[candidate].reset_index(drop=True)
        candidate_missing = [column for column in required if column not in frame]
        if candidate_missing:
            raise ValueError(
                f"{candidate}: missing aligned OOF columns {candidate_missing}"
            )
        if not frame.loc[:, list(OOF_KEY_COLUMNS)].equals(reference_keys):
            raise ValueError(
                f"{candidate}: aligned OOF keys do not match {reference_name}"
            )
        if not np.array_equal(frame["actual"].to_numpy(dtype=float), reference_actual):
            raise ValueError(
                f"{candidate}: aligned OOF actual values do not match {reference_name}"
            )
        if not np.isfinite(frame["prediction"].to_numpy(dtype=float)).all():
            raise ValueError(f"{candidate}: aligned OOF predictions must be finite")
    return reference


def _candidate_families(
    aligned: Mapping[str, pd.DataFrame],
    candidates: Sequence[str],
) -> tuple[str, ...]:
    families: list[str] = []
    for candidate in candidates:
        frame = aligned[candidate]
        if "family" not in frame:
            raise ValueError(f"{candidate}: aligned OOF is missing family")
        values = frame["family"].drop_duplicates().astype(str).tolist()
        if len(values) != 1:
            raise ValueError(
                f"{candidate}: aligned OOF must contain exactly one family"
            )
        families.append(values[0])
    return tuple(families)


def _target_arrays(
    target: str,
    aligned: Mapping[str, pd.DataFrame],
    candidates: Sequence[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[str, ...]]:
    if target not in CAPACITY_KWH:
        raise ValueError(f"Unknown target {target}")
    reference = _aligned_reference(aligned, candidates)
    target_mask = reference["target"].astype(str).eq(target).to_numpy()
    if not target_mask.any():
        raise ValueError(f"Aligned OOF has no rows for {target}")
    actual = reference.loc[target_mask, "actual"].to_numpy(dtype=float)
    fold_values = reference.loc[target_mask, "fold_id"].astype(str).to_numpy()
    fold_ids = tuple(sorted(pd.unique(fold_values).tolist()))
    predictions = np.column_stack(
        [
            aligned[candidate]
            .reset_index(drop=True)
            .loc[target_mask, "prediction"]
            .to_numpy(dtype=float)
            for candidate in candidates
        ]
    )
    return actual, predictions, fold_values, fold_ids


def evaluate_target_weight(
    target: str,
    aligned: Mapping[str, pd.DataFrame],
    candidates: Sequence[str],
    weight: Sequence[float] | np.ndarray,
) -> dict[str, Any]:
    ordered = _candidate_order(aligned, candidates)
    values = np.asarray(weight, dtype=float)
    if values.shape != (len(ordered),) or not np.isfinite(values).all():
        raise ValueError("Weight must contain one finite value per candidate")
    actual, prediction_matrix, fold_values, fold_ids = _target_arrays(
        target, aligned, ordered
    )
    blended = _blend_and_clip(target, prediction_matrix, values)
    fold_scores: list[float] = []
    for fold_id in fold_ids:
        mask = fold_values == fold_id
        score = official_group_metrics(target, actual[mask], blended[mask])[
            "official_score"
        ]
        if score is None or not np.isfinite(score):
            raise ValueError(f"{target}/{fold_id}: official score is unavailable")
        fold_scores.append(float(score))
    scores = np.asarray(fold_scores, dtype=float)
    mean_score = float(scores.mean())
    score_std = float(scores.std(ddof=0))
    robust = mean_score - ROBUST_STD_PENALTY * score_std
    return {
        "target": target,
        "candidates": ordered,
        "weights": tuple(float(value) for value in values),
        "fold_ids": fold_ids,
        "fold_scores": tuple(float(score) for score in scores),
        "mean_score": mean_score,
        "score_std": score_std,
        "robust_score": robust,
        "objective": robust,
        "support": int(np.count_nonzero(values > 0.0)),
    }


def _evaluate_target_weights(
    target: str,
    aligned: Mapping[str, pd.DataFrame],
    candidates: Sequence[str],
    weights: np.ndarray,
    *,
    batch_size: int = 256,
) -> list[dict[str, Any]]:
    ordered = _candidate_order(aligned, candidates)
    weight_matrix = np.asarray(weights, dtype=float)
    if weight_matrix.ndim != 2 or weight_matrix.shape[1] != len(ordered):
        raise ValueError("Weight matrix must have one column per candidate")
    actual, prediction_matrix, fold_values, fold_ids = _target_arrays(
        target, aligned, ordered
    )
    all_scores: list[np.ndarray] = []
    for start in range(0, len(weight_matrix), batch_size):
        batch = weight_matrix[start : start + batch_size]
        blended = np.vstack(
            [_blend_and_clip(target, prediction_matrix, values) for values in batch]
        )
        fold_scores = np.empty((len(batch), len(fold_ids)), dtype=float)
        for row_index, prediction in enumerate(blended):
            for fold_index, fold_id in enumerate(fold_ids):
                mask = fold_values == fold_id
                score = official_group_metrics(
                    target,
                    actual[mask],
                    prediction[mask],
                )["official_score"]
                if score is None or not np.isfinite(score):
                    raise ValueError(
                        f"{target}/{fold_id}: official score is unavailable"
                    )
                fold_scores[row_index, fold_index] = float(score)
        all_scores.append(fold_scores)
    score_matrix = np.vstack(all_scores)
    means = score_matrix.mean(axis=1)
    standard_deviations = score_matrix.std(axis=1, ddof=0)
    records: list[dict[str, Any]] = []
    for index, values in enumerate(weight_matrix):
        robust = float(means[index] - ROBUST_STD_PENALTY * standard_deviations[index])
        records.append(
            {
                "target": target,
                "candidates": ordered,
                "weights": tuple(float(value) for value in values),
                "fold_ids": fold_ids,
                "fold_scores": tuple(float(score) for score in score_matrix[index]),
                "mean_score": float(means[index]),
                "score_std": float(standard_deviations[index]),
                "robust_score": robust,
                "objective": robust,
                "support": int(np.count_nonzero(values > 0.0)),
            }
        )
    return records


def _ranking_key(record: Mapping[str, Any]) -> tuple[Any, ...]:
    weights = record.get("_weight_key", record.get("weights"))
    if weights is None:
        raise ValueError("Ranked result is missing weights")
    return (
        -float(record["objective"]),
        -float(record["mean_score"]),
        float(record["score_std"]),
        int(record["support"]),
        tuple(float(value) for value in weights),
    )


def _rank_records(records: Sequence[Mapping[str, Any]], top_k: int) -> pd.DataFrame:
    if top_k < 1:
        raise ValueError("top_k must be positive")
    if not records:
        raise ValueError("Search generated no eligible weight rows")
    ranked_records = sorted((dict(record) for record in records), key=_ranking_key)
    ranked = pd.DataFrame(ranked_records[:top_k]).reset_index(drop=True)
    ranked.insert(0, "rank", np.arange(1, len(ranked) + 1, dtype=int))
    return ranked


def coarse_target_search(
    target: str,
    aligned: Mapping[str, pd.DataFrame],
    candidates: Sequence[str] | None = None,
    *,
    step: float = 0.10,
    top_k: int = 10,
) -> pd.DataFrame:
    if step != COARSE_STEP:
        raise ValueError("Coarse search uses the frozen 0.10 step")
    if top_k != SEARCH_TOP_K:
        raise ValueError("Coarse search uses the frozen top 10 retention")
    ordered = _candidate_order(aligned, candidates)
    families = _candidate_families(aligned, ordered)
    simplex = enumerate_simplex(len(ordered), step)
    accepted = np.asarray(
        [row for row in simplex if weight_passes_constraints(row, families)],
        dtype=float,
    )
    if accepted.size == 0:
        raise ValueError("Coarse search generated no constrained weight rows")
    records = _evaluate_target_weights(target, aligned, ordered, accepted)
    for record in records:
        record.update(
            {
                "source": "coarse",
                "parent_rank": None,
                "parent_weights": None,
                "improved_folds": 0,
                "eligible": True,
            }
        )
    return _rank_records(records, top_k)


def refine_target_search(
    target: str,
    aligned: Mapping[str, pd.DataFrame],
    coarse_results: pd.DataFrame,
    candidates: Sequence[str] | None = None,
    *,
    step: float = 0.05,
    top_k: int = 10,
) -> pd.DataFrame:
    if step != REFINEMENT_STEP:
        raise ValueError("Refinement search uses the frozen 0.05 step")
    if top_k != SEARCH_TOP_K:
        raise ValueError("Refinement search uses the frozen top 10 retention")
    if coarse_results.empty:
        raise ValueError("Refinement requires at least one coarse parent")
    required = {"rank", "weights", "fold_scores"}
    missing = sorted(required.difference(coarse_results.columns))
    if missing:
        raise ValueError(f"Coarse results are missing columns {missing}")
    inferred = candidates
    if inferred is None and "candidates" in coarse_results:
        inferred = tuple(coarse_results.iloc[0]["candidates"])
    ordered = _candidate_order(aligned, inferred)
    families = _candidate_families(aligned, ordered)
    units = int(round(1.0 / step))
    if not np.isclose(units * step, 1.0, rtol=0.0, atol=1e-12):
        raise ValueError("step must divide one into an integer number of units")

    parents = coarse_results.sort_values("rank", kind="mergesort").reset_index(
        drop=True
    )
    relations: list[tuple[int, tuple[float, ...], tuple[float, ...]]] = []
    unique_weights: dict[tuple[float, ...], np.ndarray] = {}
    for parent in parents.to_dict(orient="records"):
        parent_weights = tuple(float(value) for value in parent["weights"])
        if len(parent_weights) != len(ordered):
            raise ValueError("Coarse parent weight length does not match candidates")
        parent_units = np.rint(np.asarray(parent_weights) * units).astype(int)
        if parent_units.sum() != units or not np.allclose(
            parent_units / units,
            parent_weights,
            rtol=0.0,
            atol=1e-12,
        ):
            raise ValueError("Coarse parent is not on the refinement grid")
        for donor in range(len(ordered)):
            if parent_units[donor] == 0:
                continue
            for receiver in range(len(ordered)):
                if donor == receiver:
                    continue
                shifted = parent_units.copy()
                shifted[donor] -= 1
                shifted[receiver] += 1
                values = shifted.astype(float) / units
                if not weight_passes_constraints(values, families):
                    continue
                key = tuple(float(value) for value in values)
                unique_weights[key] = values
                relations.append((int(parent["rank"]), parent_weights, key))

    evaluation_by_weight: dict[tuple[float, ...], dict[str, Any]] = {}
    if unique_weights:
        evaluated = _evaluate_target_weights(
            target,
            aligned,
            ordered,
            np.vstack(list(unique_weights.values())),
        )
        evaluation_by_weight = {record["weights"]: record for record in evaluated}

    parent_by_rank = {
        int(row["rank"]): row for row in parents.to_dict(orient="records")
    }
    eligible_records: list[dict[str, Any]] = []
    for parent_rank, row in parent_by_rank.items():
        baseline = evaluate_target_weight(target, aligned, ordered, row["weights"])
        baseline.update(
            {
                "source": "coarse",
                "parent_rank": parent_rank,
                "parent_weights": baseline["weights"],
                "improved_folds": 0,
                "eligible": True,
            }
        )
        eligible_records.append(baseline)

    for parent_rank, parent_weights, key in relations:
        record = dict(evaluation_by_weight[key])
        parent_scores = np.asarray(
            parent_by_rank[parent_rank]["fold_scores"], dtype=float
        )
        scores = np.asarray(record["fold_scores"], dtype=float)
        if scores.shape != parent_scores.shape:
            raise ValueError("Refined and parent fold scores do not align")
        improved_folds = int(np.count_nonzero(scores - parent_scores > 0.0))
        if improved_folds < 2:
            continue
        record.update(
            {
                "source": "refined",
                "parent_rank": parent_rank,
                "parent_weights": parent_weights,
                "improved_folds": improved_folds,
                "eligible": True,
            }
        )
        eligible_records.append(record)

    def relation_key(record: Mapping[str, Any]) -> tuple[Any, ...]:
        return (
            0 if record["source"] == "coarse" else 1,
            -int(record["improved_folds"]),
            int(record["parent_rank"]),
            tuple(record["parent_weights"]),
        )

    deduplicated: dict[tuple[float, ...], dict[str, Any]] = {}
    for record in eligible_records:
        key = tuple(record["weights"])
        current = deduplicated.get(key)
        if current is None or relation_key(record) < relation_key(current):
            deduplicated[key] = record
    return _rank_records(list(deduplicated.values()), top_k)


def _atomic_target_robust_scores(
    aligned: Mapping[str, pd.DataFrame],
    candidates: Sequence[str],
) -> dict[str, float]:
    best: dict[str, float] = {}
    for target in TARGET_COLS:
        values: list[float] = []
        for index in range(len(candidates)):
            weight = np.zeros(len(candidates), dtype=float)
            weight[index] = 1.0
            values.append(
                float(
                    evaluate_target_weight(target, aligned, candidates, weight)[
                        "robust_score"
                    ]
                )
            )
        best[target] = max(values)
    return best


def _canonical_global_candidates(
    target_results: Mapping[str, pd.DataFrame],
    aligned: Mapping[str, pd.DataFrame],
    candidates: Sequence[str] | None,
) -> tuple[str, ...]:
    if candidates is not None:
        return _candidate_order(aligned, candidates)
    first_target = TARGET_COLS[0]
    if first_target not in target_results or target_results[first_target].empty:
        raise ValueError(f"{first_target}: cannot infer global candidate order")
    first_row = target_results[first_target].iloc[0]
    if "candidates" not in first_row or not isinstance(
        first_row["candidates"], Sequence
    ):
        raise ValueError(f"{first_target}: result row is missing candidate order")
    return _candidate_order(aligned, tuple(first_row["candidates"]))


def _validated_target_choices(
    target: str,
    frame: pd.DataFrame,
    aligned: Mapping[str, pd.DataFrame],
    candidates: Sequence[str],
    families: Sequence[str],
) -> list[dict[str, Any]]:
    required = {
        "rank",
        "target",
        "candidates",
        "weights",
        "fold_ids",
        "fold_scores",
        "mean_score",
        "score_std",
        "robust_score",
        "objective",
        "support",
    }
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"{target}: result rows are missing columns {missing}")
    expected_fold_ids = _target_arrays(target, aligned, candidates)[3]
    if len(expected_fold_ids) != 3:
        raise ValueError(f"{target}: global selection requires exact aligned fold IDs")

    validated: list[dict[str, Any]] = []
    for row_number, raw_row in enumerate(frame.to_dict(orient="records"), start=1):
        label = f"{target} result row {row_number}"
        if str(raw_row["target"]) != target:
            raise ValueError(f"{label}: target identity mismatch")
        if tuple(raw_row["candidates"]) != tuple(candidates):
            raise ValueError(f"{label}: candidate order mismatch")
        weights = np.asarray(raw_row["weights"], dtype=float)
        if weights.shape != (len(candidates),):
            raise ValueError(f"{label}: weight length does not match candidate order")
        if not weight_passes_constraints(weights, families):
            raise ValueError(f"{label}: weights violate constraints")
        if tuple(raw_row["fold_ids"]) != expected_fold_ids:
            raise ValueError(f"{label}: result does not use exact aligned fold IDs")
        fold_scores = np.asarray(raw_row["fold_scores"], dtype=float)
        if fold_scores.shape != (3,):
            raise ValueError(f"{label}: result does not use exact aligned fold IDs")
        summary_values = np.asarray(
            [
                raw_row["mean_score"],
                raw_row["score_std"],
                raw_row["robust_score"],
                raw_row["objective"],
            ],
            dtype=float,
        )
        if not np.isfinite(fold_scores).all() or not np.isfinite(summary_values).all():
            raise ValueError(f"{label}: scores must be finite")

        recomputed = evaluate_target_weight(target, aligned, candidates, weights)
        if not np.array_equal(
            fold_scores,
            np.asarray(recomputed["fold_scores"], dtype=float),
        ):
            raise ValueError(f"{label}: fold scores do not match recomputed scores")
        for field in ("mean_score", "score_std", "robust_score", "objective"):
            if float(raw_row[field]) != float(recomputed[field]):
                raise ValueError(
                    f"{label}: score summary does not match recomputed scores"
                )
        expected_support = int(np.count_nonzero(weights > 0.0))
        if int(raw_row["support"]) != expected_support:
            raise ValueError(f"{label}: score summary support does not match weights")
        validated.append(raw_row)

    eligible = [row for row in validated if bool(row.get("eligible", True))]
    if not eligible:
        raise ValueError(f"{target}: no eligible target weight rows")
    return sorted(eligible, key=lambda row: int(row["rank"]))


def choose_global_target_weights(
    target_results: Mapping[str, pd.DataFrame],
    aligned: Mapping[str, pd.DataFrame],
    candidates: Sequence[str] | None = None,
) -> dict[str, Any]:
    missing_targets = [target for target in TARGET_COLS if target not in target_results]
    if missing_targets:
        raise ValueError(f"Target search results are missing {missing_targets}")
    ordered = _canonical_global_candidates(target_results, aligned, candidates)
    families = _candidate_families(aligned, ordered)
    choices: list[list[dict[str, Any]]] = []
    for target in TARGET_COLS:
        choices.append(
            _validated_target_choices(
                target,
                target_results[target],
                aligned,
                ordered,
                families,
            )
        )
    atomic_best = _atomic_target_robust_scores(aligned, ordered)

    global_records: list[dict[str, Any]] = []
    for selected in product(*choices):
        fold_scores = tuple(
            float(score) for row in selected for score in tuple(row["fold_scores"])
        )
        if len(fold_scores) != 9:
            raise ValueError(
                "Global selection requires exactly three folds for every target"
            )
        score_values = np.asarray(fold_scores, dtype=float)
        mean_score = float(score_values.mean())
        score_std = float(score_values.std(ddof=0))
        robust = mean_score - ROBUST_STD_PENALTY * score_std
        target_robust = {
            target: float(row["robust_score"])
            for target, row in zip(TARGET_COLS, selected, strict=True)
        }
        worst_drop = max(
            atomic_best[target] - target_robust[target] for target in TARGET_COLS
        )
        objective = robust - WORST_TARGET_PENALTY * max(0.0, worst_drop)
        weights_by_target = {
            target: tuple(float(value) for value in row["weights"])
            for target, row in zip(TARGET_COLS, selected, strict=True)
        }
        global_records.append(
            {
                "candidates": ordered,
                "target_weights": weights_by_target,
                "target_rows": {
                    target: dict(row)
                    for target, row in zip(TARGET_COLS, selected, strict=True)
                },
                "fold_scores": fold_scores,
                "mean_score": mean_score,
                "score_std": score_std,
                "robust_score": robust,
                "target_robust_scores": target_robust,
                "best_atomic_robust_scores": atomic_best,
                "worst_target_drop": float(worst_drop),
                "objective": float(objective),
                "support": sum(int(row["support"]) for row in selected),
                "_weight_key": tuple(
                    value
                    for target in TARGET_COLS
                    for value in weights_by_target[target]
                ),
            }
        )
    winner = sorted(global_records, key=_ranking_key)[0]
    winner.pop("_weight_key")
    return winner


def _target_weight_array(
    target: str,
    target_weights: Mapping[str, Mapping[str, float] | Sequence[float]],
    candidates: Sequence[str],
) -> np.ndarray:
    if target not in target_weights:
        raise ValueError(f"Missing ensemble weights for {target}")
    configured = target_weights[target]
    if isinstance(configured, Mapping):
        unknown = sorted(set(str(key) for key in configured).difference(candidates))
        if unknown:
            raise ValueError(f"{target}: weights contain unknown candidates {unknown}")
        values = np.asarray(
            [configured.get(candidate, 0.0) for candidate in candidates], dtype=float
        )
    else:
        values = np.asarray(configured, dtype=float)
    if values.shape != (len(candidates),):
        raise ValueError(f"{target}: weight length does not match candidates")
    return values


def build_ensemble_oof(
    aligned: Mapping[str, pd.DataFrame],
    target_weights: Mapping[str, Mapping[str, float] | Sequence[float]],
    candidates: Sequence[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    ordered = _candidate_order(aligned, candidates)
    reference = _aligned_reference(aligned, ordered)
    families = _candidate_families(aligned, ordered)
    prediction_matrix = np.column_stack(
        [
            aligned[candidate]
            .reset_index(drop=True)["prediction"]
            .to_numpy(dtype=float)
            for candidate in ordered
        ]
    )
    predictions = np.empty(len(reference), dtype=float)
    target_values = reference["target"].astype(str)
    for target in pd.unique(target_values):
        values = _target_weight_array(target, target_weights, ordered)
        if not weight_passes_constraints(values, families):
            raise ValueError(f"{target}: ensemble weights violate constraints")
        mask = target_values.eq(target).to_numpy()
        predictions[mask] = _blend_and_clip(target, prediction_matrix[mask], values)
    if not np.isfinite(predictions).all():
        raise ValueError("Ensemble OOF predictions must be finite")

    oof = reference.loc[:, [*OOF_KEY_COLUMNS, "actual"]].copy()
    oof["prediction"] = predictions
    capacities = oof["target"].map(CAPACITY_KWH).to_numpy(dtype=float)
    oof["residual"] = oof["prediction"] - oof["actual"]
    oof["abs_error"] = oof["residual"].abs()
    oof["error_rate"] = oof["abs_error"].to_numpy(dtype=float) / capacities
    oof["is_official_eval"] = oof["actual"].to_numpy(dtype=float) >= capacities * 0.10

    fold_rows: list[dict[str, Any]] = []
    for (target, fold_id), part in oof.groupby(["target", "fold_id"], sort=True):
        fold_rows.append(
            {
                "target": str(target),
                "fold_id": str(fold_id),
                **official_group_metrics(
                    str(target),
                    part["actual"].to_numpy(dtype=float),
                    part["prediction"].to_numpy(dtype=float),
                ),
            }
        )
    fold_metrics = pd.DataFrame(fold_rows)

    validation_rows: list[dict[str, Any]] = []
    for target in TARGET_COLS:
        part = oof[oof["target"].eq(target)]
        if part.empty:
            continue
        target_folds = fold_metrics[fold_metrics["target"].eq(target)][
            "official_score"
        ].to_numpy(dtype=float)
        validation_rows.append(
            {
                "target": target,
                "fold_score_mean": float(target_folds.mean()),
                "fold_score_std": float(target_folds.std(ddof=0)),
                "fold_score_robust": float(
                    target_folds.mean() - ROBUST_STD_PENALTY * target_folds.std(ddof=0)
                ),
                **official_group_metrics(
                    target,
                    part["actual"].to_numpy(dtype=float),
                    part["prediction"].to_numpy(dtype=float),
                ),
            }
        )
    return oof, fold_metrics, pd.DataFrame(validation_rows)


def build_submission(
    submissions: Mapping[str, pd.DataFrame],
    target_weights: Mapping[str, Mapping[str, float] | Sequence[float]],
    sample_submission: pd.DataFrame,
    candidate_families: Mapping[str, str],
    candidates: Sequence[str] | None = None,
) -> pd.DataFrame:
    ordered = tuple(
        str(candidate)
        for candidate in (candidates if candidates is not None else submissions)
    )
    if not ordered or len(ordered) != len(set(ordered)):
        raise ValueError("Submission candidates must be non-empty and unique")
    missing_candidates = [
        candidate for candidate in ordered if candidate not in submissions
    ]
    if missing_candidates:
        raise ValueError(f"Submissions are missing candidates {missing_candidates}")
    if set(candidate_families) != set(ordered):
        raise ValueError(
            "candidate_families keys must exactly match submission candidates"
        )
    families: list[str] = []
    for candidate in ordered:
        family = candidate_families[candidate]
        if not isinstance(family, str) or not family.strip():
            raise ValueError("candidate_families values must be non-empty strings")
        families.append(family)
    missing_sample_columns = [
        column
        for column in (*SUBMISSION_KEY_COLUMNS, *TARGET_COLS)
        if column not in sample_submission
    ]
    if missing_sample_columns:
        raise ValueError(
            f"Sample submission is missing columns {missing_sample_columns}"
        )
    keys = list(SUBMISSION_KEY_COLUMNS)
    if sample_submission.duplicated(keys).any():
        raise ValueError("Sample submission contains duplicate keys")

    aligned_predictions: dict[str, np.ndarray] = {}
    sample_keys = sample_submission.loc[:, keys]
    for candidate in ordered:
        frame = submissions[candidate]
        missing = [
            column
            for column in (*SUBMISSION_KEY_COLUMNS, *TARGET_COLS)
            if column not in frame
        ]
        if missing:
            raise ValueError(f"{candidate}: submission is missing columns {missing}")
        if frame.duplicated(keys).any():
            raise ValueError(f"{candidate}: submission contains duplicate keys")
        extra_check = sample_keys.merge(
            frame.loc[:, keys], on=keys, how="outer", indicator=True
        )
        if not extra_check["_merge"].eq("both").all() or len(extra_check) != len(
            sample_keys
        ):
            raise ValueError(
                f"{candidate}: submission keys do not match sample submission"
            )
        aligned = sample_keys.merge(
            frame.loc[:, [*keys, *TARGET_COLS]],
            on=keys,
            how="left",
            sort=False,
            validate="one_to_one",
        )
        values = aligned.loc[:, TARGET_COLS].to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"{candidate}: submission predictions must be finite")
        aligned_predictions[candidate] = values

    output = sample_submission.copy()
    for target_index, target in enumerate(TARGET_COLS):
        values = _target_weight_array(target, target_weights, ordered)
        if not weight_passes_constraints(values, families):
            raise ValueError(f"{target}: ensemble family weights violate constraints")
        prediction_matrix = np.column_stack(
            [aligned_predictions[candidate][:, target_index] for candidate in ordered]
        )
        output[target] = _blend_and_clip(target, prediction_matrix, values)
    return output


def _metrics_from_oof(oof: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    fold_rows: list[dict[str, Any]] = []
    for (target, fold_id), part in oof.groupby(["target", "fold_id"], sort=True):
        metrics = official_group_metrics(
            str(target),
            part["actual"].to_numpy(dtype=float),
            part["prediction"].to_numpy(dtype=float),
        )
        score = metrics["official_score"]
        if score is None or not np.isfinite(score):
            raise ValueError(f"{target}/{fold_id}: official score is unavailable")
        fold_rows.append(
            {"target": str(target), "fold_id": str(fold_id), **metrics}
        )
    folds = pd.DataFrame(fold_rows)
    scores = folds["official_score"].to_numpy(dtype=float)
    robust = float(scores.mean() - ROBUST_STD_PENALTY * scores.std(ddof=0))
    target_robust: dict[str, float] = {}
    for target, part in folds.groupby("target", sort=True):
        target_scores = part["official_score"].to_numpy(dtype=float)
        target_robust[str(target)] = float(
            target_scores.mean()
            - ROBUST_STD_PENALTY * target_scores.std(ddof=0)
        )
    return folds, {
        "mean_score": float(scores.mean()),
        "score_std": float(scores.std(ddof=0)),
        "robust_score": robust,
        "target_robust_scores": target_robust,
    }


def _condition_mask(
    name: str,
    masks: Mapping[str, pd.Series | Sequence[bool] | np.ndarray],
    reference: pd.DataFrame,
) -> np.ndarray:
    if name not in masks:
        raise ValueError(f"Eligible condition {name} has no OOF mask")
    raw = masks[name]
    if len(raw) != len(reference):
        raise ValueError(f"Condition {name} does not align to OOF rows")
    if isinstance(raw, pd.Series) and not raw.index.equals(reference.index):
        raise ValueError(f"Condition {name} does not align to OOF rows")
    return pd.Series(np.asarray(raw), index=reference.index).fillna(False).to_numpy(
        dtype=bool
    )


def evaluate_conditional_shifts(
    aligned: Mapping[str, pd.DataFrame],
    base_target_weights: Mapping[
        str, Mapping[str, float] | Sequence[float]
    ],
    expert_gate: pd.DataFrame,
    condition_masks: Mapping[str, pd.Series | Sequence[bool] | np.ndarray],
    *,
    candidate_submissions: Mapping[str, pd.DataFrame] | None = None,
    sample_submission: pd.DataFrame | None = None,
    test_condition_masks: Mapping[
        str,
        pd.Series
        | Sequence[bool]
        | np.ndarray
        | Mapping[str, pd.Series | Sequence[bool] | np.ndarray],
    ]
    | None = None,
) -> dict[str, Any]:
    """Evaluate frozen condition-local expert shifts against the base ensemble."""
    ordered = _candidate_order(aligned, None)
    families = _candidate_families(aligned, ordered)
    reference = _aligned_reference(aligned, ordered)
    base_oof, _base_folds_from_builder, base_validation = build_ensemble_oof(
        aligned,
        base_target_weights,
        ordered,
    )
    base_folds, base_metrics = _metrics_from_oof(base_oof)
    test_inputs = (
        candidate_submissions,
        sample_submission,
        test_condition_masks,
    )
    if any(value is None for value in test_inputs) and not all(
        value is None for value in test_inputs
    ):
        raise ValueError(
            "candidate_submissions, sample_submission, and test_condition_masks "
            "must be provided together"
        )
    candidate_family_map = dict(zip(ordered, families, strict=True))
    base_submission = (
        None
        if candidate_submissions is None or sample_submission is None
        else build_submission(
            candidate_submissions,
            base_target_weights,
            sample_submission,
            candidate_family_map,
            ordered,
        )
    )
    required_gate = {"condition", "winner", "loser", "eligible", "reason"}
    missing_gate = sorted(required_gate.difference(expert_gate.columns))
    if missing_gate:
        raise ValueError(f"Conditional expert gate is missing columns {missing_gate}")

    prediction_matrix = np.column_stack(
        [
            aligned[candidate]
            .reset_index(drop=True)["prediction"]
            .to_numpy(dtype=float)
            for candidate in ordered
        ]
    )
    candidate_index = {candidate: index for index, candidate in enumerate(ordered)}
    target_values = reference["target"].astype(str)
    evaluations: list[dict[str, Any]] = []
    gate_rejections: list[str] = []
    eligible_rows = expert_gate[expert_gate["eligible"].astype(bool)]
    if not eligible_rows.empty and base_submission is None:
        raise ValueError(
            "eligible conditional directions require measured test movement inputs"
        )
    for row in expert_gate[~expert_gate["eligible"].astype(bool)].to_dict(
        orient="records"
    ):
        gate_rejections.append(
            f"{row['condition']}/{row['winner']}>{row['loser']}: {row['reason']}"
        )

    for direction in eligible_rows.to_dict(orient="records"):
        condition = str(direction["condition"])
        winner = str(direction["winner"])
        loser = str(direction["loser"])
        if winner == loser or winner not in candidate_index or loser not in candidate_index:
            raise ValueError("Eligible conditional direction has invalid candidates")
        mask = _condition_mask(condition, condition_masks, reference)
        affected_targets = tuple(
            target
            for target in TARGET_COLS
            if (mask & target_values.eq(target).to_numpy(dtype=bool)).any()
        )
        test_masks_by_target: dict[str, np.ndarray] | None = None
        if test_condition_masks is not None and sample_submission is not None:
            if condition not in test_condition_masks:
                raise ValueError(f"Eligible condition {condition} has no test mask")
            raw_test_mask = test_condition_masks[condition]
            raw_masks = (
                raw_test_mask
                if isinstance(raw_test_mask, Mapping)
                else {target: raw_test_mask for target in TARGET_COLS}
            )
            if set(raw_masks) != set(TARGET_COLS):
                raise ValueError(
                    f"Test condition {condition} requires exact target masks"
                )
            test_masks_by_target = {}
            for target, target_raw_mask in raw_masks.items():
                if len(target_raw_mask) != len(sample_submission):
                    raise ValueError(
                        f"Test condition {condition}/{target} does not align to rows"
                    )
                if isinstance(
                    target_raw_mask, pd.Series
                ) and not target_raw_mask.index.equals(sample_submission.index):
                    raise ValueError(
                        f"Test condition {condition}/{target} does not align to rows"
                    )
                test_masks_by_target[target] = (
                    pd.Series(
                        np.asarray(target_raw_mask), index=sample_submission.index
                    )
                    .fillna(False)
                    .to_numpy(dtype=bool)
                )
        for shift in CONDITIONAL_SHIFTS:
            shifted_oof = base_oof.copy(deep=True)
            rejection_reasons: list[str] = []
            affected_rows = 0
            for target in TARGET_COLS:
                target_mask = mask & target_values.eq(target).to_numpy(dtype=bool)
                if not target_mask.any():
                    continue
                base_weight = _target_weight_array(
                    target, base_target_weights, ordered
                )
                shifted_weight = base_weight.copy()
                shifted_weight[candidate_index[loser]] -= shift
                shifted_weight[candidate_index[winner]] += shift
                if not weight_passes_constraints(shifted_weight, families):
                    rejection_reasons.append(
                        f"{target}: shifted weights violate constraints"
                    )
                    continue
                shifted_oof.loc[target_mask, "prediction"] = _blend_and_clip(
                    target,
                    prediction_matrix[target_mask],
                    shifted_weight,
                )
                affected_rows += int(target_mask.sum())
            if affected_rows == 0:
                rejection_reasons.append("condition has no applicable OOF rows")

            shifted_capacities = shifted_oof["target"].map(CAPACITY_KWH).to_numpy(
                dtype=float
            )
            shifted_oof["residual"] = (
                shifted_oof["prediction"] - shifted_oof["actual"]
            )
            shifted_oof["abs_error"] = shifted_oof["residual"].abs()
            shifted_oof["error_rate"] = (
                shifted_oof["abs_error"].to_numpy(dtype=float)
                / shifted_capacities
            )

            folds, metrics = _metrics_from_oof(shifted_oof)
            base_scores = base_folds["official_score"].to_numpy(dtype=float)
            shifted_scores = folds["official_score"].to_numpy(dtype=float)
            if not folds[["target", "fold_id"]].equals(
                base_folds[["target", "fold_id"]]
            ):
                raise ValueError("Conditional fold metrics do not align to base folds")
            improved_folds = int(np.count_nonzero(shifted_scores > base_scores))
            robust_gain = float(
                metrics["robust_score"] - base_metrics["robust_score"]
            )
            worst_target_drop = max(
                0.0,
                max(
                    base_metrics["target_robust_scores"][target]
                    - metrics["target_robust_scores"][target]
                    for target in base_metrics["target_robust_scores"]
                ),
            )
            if robust_gain < MIN_CONDITIONAL_ROBUST_GAIN:
                rejection_reasons.append("robust gain below 0.0005")
            if improved_folds < MIN_CONDITIONAL_IMPROVED_FOLDS:
                rejection_reasons.append("fewer than two folds improved")
            if worst_target_drop > MAX_CONDITIONAL_TARGET_DROP:
                rejection_reasons.append("worst target drop exceeds 0.001")
            shifted_submission = base_submission
            test_total_movement = 0.0
            if (
                base_submission is not None
                and candidate_submissions is not None
                and sample_submission is not None
                and test_masks_by_target is not None
                and not any(
                    "shifted weights violate constraints" in reason
                    for reason in rejection_reasons
                )
            ):
                shifted_test_weights: dict[str, np.ndarray] = {}
                for target in TARGET_COLS:
                    values = _target_weight_array(
                        target, base_target_weights, ordered
                    ).copy()
                    if target in affected_targets:
                        values[candidate_index[loser]] -= shift
                        values[candidate_index[winner]] += shift
                    shifted_test_weights[target] = values
                full_shifted = build_submission(
                    candidate_submissions,
                    shifted_test_weights,
                    sample_submission,
                    candidate_family_map,
                    ordered,
                )
                shifted_submission = base_submission.copy(deep=True)
                for target in affected_targets:
                    target_test_mask = test_masks_by_target[target]
                    shifted_submission.loc[target_test_mask, target] = full_shifted.loc[
                        target_test_mask, target
                    ]
                base_values = base_submission[TARGET_COLS].to_numpy(dtype=float)
                shifted_values = shifted_submission[TARGET_COLS].to_numpy(dtype=float)
                denominator = float(np.abs(base_values).sum())
                numerator = float(np.abs(shifted_values - base_values).sum())
                test_total_movement = (
                    numerator / denominator
                    if denominator > 0.0
                    else (0.0 if numerator == 0.0 else float("inf"))
                )
                if test_total_movement > MAX_TEST_TOTAL_MOVEMENT:
                    rejection_reasons.append("test total movement exceeds 5%")
            evaluations.append(
                {
                    "condition": condition,
                    "winner": winner,
                    "loser": loser,
                    "shift": shift,
                    "affected_oof_rows": affected_rows,
                    "robust_score": metrics["robust_score"],
                    "robust_gain": robust_gain,
                    "improved_folds": improved_folds,
                    "worst_target_drop": worst_target_drop,
                    "test_total_movement": test_total_movement,
                    "passed": not rejection_reasons,
                    "rejection_reasons": rejection_reasons,
                    "oof_predictions": shifted_oof,
                    "fold_metrics": folds,
                    "submission": shifted_submission,
                }
            )

    passing = [row for row in evaluations if row["passed"]]
    if not passing:
        rejection_reasons = gate_rejections + [
            f"{row['condition']}/{row['winner']}>{row['loser']}@{row['shift']:.2f}: {reason}"
            for row in evaluations
            for reason in row["rejection_reasons"]
        ]
        return {
            "status": "VERIFIED_NOT_APPLIED",
            "decision": "NOT_APPLIED",
            "selected_shift": None,
            "selected_condition": None,
            "selected_winner": None,
            "selected_loser": None,
            "robust_gain": 0.0,
            "improved_folds": 0,
            "worst_target_drop": 0.0,
            "test_total_movement": 0.0,
            "rejection_reasons": rejection_reasons,
            "evaluations": [
                {
                    key: value
                    for key, value in row.items()
                    if key
                    not in {"oof_predictions", "fold_metrics", "submission"}
                }
                for row in evaluations
            ],
            "oof_predictions": base_oof,
            "fold_metrics": base_folds,
            "validation_metrics": base_validation,
            "submission": base_submission,
        }

    selected = sorted(
        passing,
        key=lambda row: (
            -float(row["robust_score"]),
            -int(row["improved_folds"]),
            float(row["worst_target_drop"]),
            str(row["condition"]),
            str(row["winner"]),
            str(row["loser"]),
            -float(row["shift"]),
        ),
    )[0]
    selected_validation_rows: list[dict[str, Any]] = []
    for target, part in selected["fold_metrics"].groupby("target", sort=True):
        values = part["official_score"].to_numpy(dtype=float)
        selected_validation_rows.append(
            {
                "target": target,
                "fold_score_mean": float(values.mean()),
                "fold_score_std": float(values.std(ddof=0)),
                "fold_score_robust": float(
                    values.mean() - ROBUST_STD_PENALTY * values.std(ddof=0)
                ),
            }
        )
    return {
        "status": "APPLIED",
        "decision": "APPLIED",
        "selected_shift": selected["shift"],
        "selected_condition": selected["condition"],
        "selected_winner": selected["winner"],
        "selected_loser": selected["loser"],
        "robust_gain": selected["robust_gain"],
        "improved_folds": selected["improved_folds"],
        "worst_target_drop": selected["worst_target_drop"],
        "test_total_movement": selected["test_total_movement"],
        "rejection_reasons": gate_rejections,
        "evaluations": [
            {
                key: value
                for key, value in row.items()
                if key not in {"oof_predictions", "fold_metrics", "submission"}
            }
            for row in evaluations
        ],
        "oof_predictions": selected["oof_predictions"],
        "fold_metrics": selected["fold_metrics"],
        "validation_metrics": pd.DataFrame(selected_validation_rows),
        "submission": selected["submission"],
    }


def validate_submission(
    submission: pd.DataFrame,
    sample_submission: pd.DataFrame,
) -> dict[str, Any]:
    """Validate the exact competition submission contract."""
    columns = [*SUBMISSION_KEY_COLUMNS, *TARGET_COLS]
    expected_shape = (8760, 5)
    if tuple(sample_submission.shape) != expected_shape:
        raise ValueError(
            f"sample shape must be {expected_shape}, found {sample_submission.shape}"
        )
    if tuple(submission.shape) != expected_shape:
        raise ValueError(
            f"submission shape must be {expected_shape}, found {submission.shape}"
        )
    if list(sample_submission.columns) != columns:
        raise ValueError("sample columns must exactly match the frozen submission schema")
    if list(submission.columns) != columns:
        raise ValueError("submission columns must exactly match the sample order")
    if submission["forecast_id"].tolist() != sample_submission["forecast_id"].tolist():
        raise ValueError("submission keys do not match sample forecast_id order")

    try:
        sample_dates = pd.to_datetime(
            sample_submission["forecast_kst_dtm"], errors="raise"
        )
        submission_dates = pd.to_datetime(
            submission["forecast_kst_dtm"], errors="raise"
        )
    except (TypeError, ValueError) as exc:
        raise ValueError("submission dates are invalid") from exc
    if not submission_dates.equals(sample_dates):
        raise ValueError("submission dates do not exactly match the sample order")
    expected_dates = pd.date_range("2025-01-01 01:00:00", periods=8760, freq="h")
    if not pd.DatetimeIndex(sample_dates).equals(expected_dates):
        raise ValueError("sample dates do not match the frozen hourly horizon")
    if submission[list(SUBMISSION_KEY_COLUMNS)].duplicated().any():
        raise ValueError("submission keys must be unique")

    try:
        predictions = submission.loc[:, TARGET_COLS].to_numpy(dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("submission targets must be finite numeric values") from exc
    if not np.isfinite(predictions).all():
        raise ValueError("submission targets must be finite")
    if (predictions < 0.0).any():
        raise ValueError("submission targets must be non-negative")
    for index, target in enumerate(TARGET_COLS):
        if (predictions[:, index] > CAPACITY_KWH[target]).any():
            raise ValueError(f"submission capacity exceeded for {target}")
    return {
        "shape": list(expected_shape),
        "keys_exact": True,
        "date_start": submission_dates.iloc[0].strftime("%Y-%m-%d %H:%M:%S"),
        "date_end": submission_dates.iloc[-1].strftime("%Y-%m-%d %H:%M:%S"),
        "finite": True,
        "non_negative": True,
        "within_capacity": True,
        "target_totals": {
            target: float(predictions[:, index].sum())
            for index, target in enumerate(TARGET_COLS)
        },
    }


def _json_ready(value: Any, path: str = "$") -> Any:
    if isinstance(value, pd.DataFrame):
        return _json_ready(value.to_dict(orient="records"), path)
    if isinstance(value, pd.Series):
        return _json_ready(value.tolist(), path)
    if isinstance(value, Mapping):
        return {
            str(key): _json_ready(item, f"{path}.{key}")
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [
            _json_ready(item, f"{path}[{index}]")
            for index, item in enumerate(value)
        ]
    if isinstance(value, (pd.Timestamp, np.datetime64)):
        return pd.Timestamp(value).isoformat()
    if isinstance(value, np.generic):
        value = value.item()
    if value is None:
        return None
    if value is pd.NA:
        return None
    if isinstance(value, float) and not np.isfinite(value):
        raise ValueError(f"non-finite JSON value at {path}")
    return value


def _write_strict_json(path: Path, payload: Any) -> dict[str, Any]:
    ready = _json_ready(payload)
    if not isinstance(ready, dict):
        raise TypeError("Top-level artifact JSON must be an object")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(ready, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    return ready


def _created_at_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def _safe_table_name(name: str) -> str:
    cleaned = "".join(character if character.isalnum() else "_" for character in name)
    return cleaned.strip("_").lower() or "table"


def _normalized_table_records(table: pd.DataFrame) -> list[dict[str, Any]]:
    normalized = table.astype(object).where(pd.notna(table), None)
    records = _json_ready(normalized)
    if not isinstance(records, list):
        raise TypeError("normalized diagnostic table must contain record rows")
    return records


def write_diagnostics_run(
    diagnostics: Mapping[str, Any],
    *,
    output_root: str | Path = Path("."),
) -> dict[str, Any]:
    """Write the diagnostics dashboard run plus one CSV per diagnostic table."""
    root = Path(output_root)
    analysis_dir = root / "reports" / "analysis_runs"
    analysis_dir.mkdir(parents=True, exist_ok=True)
    artifact_paths: dict[str, str] = {}
    diagnostic_tables: dict[str, dict[str, Any]] = {}
    normalized: dict[str, Any] = {}
    for name, raw in diagnostics.items():
        if isinstance(raw, pd.DataFrame):
            table = raw.copy()
        elif isinstance(raw, list) and (not raw or isinstance(raw[0], Mapping)):
            table = pd.DataFrame(raw)
        else:
            normalized[str(name)] = _json_ready(raw)
            continue
        table_name = _safe_table_name(str(name))
        path = analysis_dir / f"gbdt_v3_ensemble_diagnostics_{table_name}.csv"
        if len(table.columns) == 0:
            raise ValueError(f"diagnostics table {table_name} requires columns")
        table.to_csv(path, index=False, encoding="utf-8-sig")
        authoritative = pd.read_csv(path, encoding="utf-8-sig")
        relative = path.relative_to(root).as_posix()
        artifact_paths[table_name] = relative
        csv_bytes = path.read_bytes()
        diagnostic_tables[table_name] = {
            "artifact_path": relative,
            "row_count": int(len(authoritative)),
            "columns": [str(column) for column in authoritative.columns],
            "sha256": hashlib.sha256(csv_bytes).hexdigest(),
        }
        if table_name in DIAGNOSTIC_PREVIEW_LIMITS:
            limit = DIAGNOSTIC_PREVIEW_LIMITS[table_name]
            preview = authoritative if limit is None else authoritative.head(limit)
            normalized[table_name] = _normalized_table_records(preview)

    run = {
        "run_id": "gbdt_v3_ensemble_diagnostics",
        "run_name": "GBDT V3 Final Ensemble OOF 진단",
        "run_type": "analysis",
        "analysis_type": "gbdt_v3_ensemble_diagnostics",
        "created_at_utc": _created_at_utc(),
        "description": "Frozen rolling OOF diagnostics and conditional expert evidence gate.",
        "summary": {
            "table_count": len(artifact_paths),
            "conditional_directions": diagnostic_tables.get(
                "condition_gate", {}
            ).get("row_count", 0),
        },
        "summary_cards": [
            {
                "label": "진단 표",
                "value": len(artifact_paths),
                "detail": "frozen OOF 기반",
            }
        ],
        "diagnostics": normalized,
        "diagnostic_tables": diagnostic_tables,
        "artifacts": artifact_paths,
    }
    path = analysis_dir / "gbdt_v3_ensemble_diagnostics.json"
    written = _write_strict_json(path, run)
    written["run_json_path"] = path.relative_to(root).as_posix()
    return written


def _prediction_summary(submission: pd.DataFrame) -> dict[str, Any]:
    dates = pd.to_datetime(submission["forecast_kst_dtm"], errors="raise")
    totals = submission[TARGET_COLS].sum(axis=1)
    groups: dict[str, Any] = {}
    for target in TARGET_COLS:
        values = submission[target].to_numpy(dtype=float)
        groups[target] = {
            "capacity_kwh": CAPACITY_KWH[target],
            "min": float(values.min()),
            "p10": float(np.quantile(values, 0.10)),
            "mean": float(values.mean()),
            "median": float(np.median(values)),
            "p90": float(np.quantile(values, 0.90)),
            "max": float(values.max()),
            "total_mwh": float(values.sum() / 1000.0),
            "mean_capacity_factor": float(values.mean() / CAPACITY_KWH[target]),
            "zero_hours": int(np.count_nonzero(values <= 1e-9)),
            "above_capacity_hours": int(
                np.count_nonzero(values > CAPACITY_KWH[target])
            ),
        }
    peak_index = int(np.argmax(totals.to_numpy(dtype=float)))
    return {
        "row_count": len(submission),
        "date_start": dates.iloc[0].strftime("%Y-%m-%d %H:%M:%S"),
        "date_end": dates.iloc[-1].strftime("%Y-%m-%d %H:%M:%S"),
        "groups": groups,
        "portfolio": {
            "total_mwh": float(totals.sum() / 1000.0),
            "mean_hourly_kwh": float(totals.mean()),
            "max_hourly_kwh": float(totals.max()),
            "peak_time": dates.iloc[peak_index].strftime("%Y-%m-%d %H:%M:%S"),
            "peak_value_kwh": float(totals.iloc[peak_index]),
        },
        "quality_checks": {
            "nan_cells": 0,
            "negative_values": 0,
            "above_capacity_values": 0,
        },
    }


def _model_description(
    target_weights: Mapping[str, Mapping[str, float] | Sequence[float]],
    candidate_families: Mapping[str, str],
    manifest: Mapping[str, Any],
    final_metrics: Mapping[str, Any],
) -> str:
    candidates = tuple(candidate_families)
    weight_lines = []
    for target in TARGET_COLS:
        values = _target_weight_array(target, target_weights, candidates)
        rendered = ", ".join(
            f"{candidate}={value:.2f}"
            for candidate, value in zip(candidates, values, strict=True)
            if value > 0.0
        )
        weight_lines.append(f"- {target}: {rendered}")
    family_policy = ", ".join(
        f"{candidate}={family}" for candidate, family in candidate_families.items()
    )
    fold_schema = manifest.get("fold_schema", manifest.get("fold_schema_version"))
    fingerprint = manifest.get(
        "oof_key_fingerprint", manifest.get("full_oof_key_fingerprint")
    )
    policy_lines: list[str] = []
    candidate_policies = manifest.get("candidate_policies")
    if isinstance(candidate_policies, Mapping):
        for candidate, policy in candidate_policies.items():
            if not isinstance(policy, Mapping):
                continue
            objectives = sorted(set(policy.get("objectives", {}).values()))
            features = sorted(set(policy.get("feature_families", {}).values()))
            weights = sorted(
                {
                    json.dumps(value, ensure_ascii=False, sort_keys=True)
                    for value in policy.get("weight_policies", {}).values()
                }
            )
            sources = policy.get("target_source_runs", {})
            policy_lines.append(
                f"- candidate policy {candidate}: family={policy.get('family')}; "
                f"objectives={','.join(objectives)}; "
                f"features={','.join(features)}; weights={' | '.join(weights)}; "
                f"sources={json.dumps(sources, ensure_ascii=False, sort_keys=True)}"
            )
    return "\n".join(
        [
            "Target별 weight:",
            *weight_lines,
            f"- family policy: {family_policy}",
            *policy_lines,
            f"- objective policy: {final_metrics.get('objective_policy')}",
            f"- ensemble objective: {final_metrics.get('objective')}",
            f"- feature policy: {final_metrics.get('feature_policy')}",
            f"- weight policy: {final_metrics.get('weight_policy')}",
            f"- fold schema: {fold_schema}",
            f"- OOF key fingerprint: {fingerprint}",
            f"- V2 score delta: {final_metrics.get('v2_score_delta')}",
            f"- V2 test total delta: {final_metrics.get('v2_test_total_delta')}",
            f"- p_stopped 제외 사유: {final_metrics.get('stopped_reason')}",
            "- p_cutout 제외 사유: zero valid audit folds",
            (
                "- conditional decision: "
                f"{final_metrics.get('conditional_status')} / "
                f"{final_metrics.get('conditional_reason')}"
            ),
        ]
    )


def write_final_outputs(
    submission: pd.DataFrame,
    sample_submission: pd.DataFrame,
    target_weights: Mapping[str, Mapping[str, float] | Sequence[float]],
    candidate_families: Mapping[str, str],
    oof_predictions: pd.DataFrame,
    fold_metrics: pd.DataFrame,
    candidate_manifest: Mapping[str, Any],
    final_metrics: Mapping[str, Any],
    *,
    output_root: str | Path = Path("."),
) -> dict[str, Any]:
    """Publish the validated V3 ensemble outputs and prediction dashboard run."""
    checks = validate_submission(submission, sample_submission)
    root = Path(output_root)
    model_dir = root / "open" / "gbdt_weighted_ensemble_v3_models"
    report_dir = root / "reports"
    run_dir = report_dir / "runs"
    deployed_dir = root / DEPLOYED_ENSEMBLE_ARTIFACT_DIR
    model_dir.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir(parents=True, exist_ok=True)
    deployed_dir.mkdir(parents=True, exist_ok=True)

    submission_path = root / "open" / "gbdt_weighted_ensemble_v3_submit.csv"
    submission_path.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(submission_path, index=False, encoding="utf-8-sig")
    candidates = tuple(candidate_families)
    weight_rows: list[dict[str, Any]] = []
    for target in TARGET_COLS:
        values = _target_weight_array(target, target_weights, candidates)
        if not weight_passes_constraints(
            values, tuple(candidate_families[candidate] for candidate in candidates)
        ):
            raise ValueError(f"{target}: final weights violate constraints")
        weight_rows.extend(
            {
                "target": target,
                "candidate": candidate,
                "family": candidate_families[candidate],
                "weight": float(value),
            }
            for candidate, value in zip(candidates, values, strict=True)
        )
    pd.DataFrame(weight_rows).to_csv(
        model_dir / "ensemble_weights.csv", index=False, encoding="utf-8-sig"
    )
    oof_predictions.to_csv(
        model_dir / "oof_predictions.csv", index=False, encoding="utf-8-sig"
    )
    fold_metrics.to_csv(
        model_dir / "fold_metrics.csv", index=False, encoding="utf-8-sig"
    )
    manifest_payload = {
        **dict(candidate_manifest),
        "run_id": "gbdt_weighted_ensemble_v3",
        "candidate_families": dict(candidate_families),
        "target_weights": {
            target: {
                candidate: float(value)
                for candidate, value in zip(
                    candidates,
                    _target_weight_array(target, target_weights, candidates),
                    strict=True,
                )
            }
            for target in TARGET_COLS
        },
        "final_metrics": dict(final_metrics),
    }
    _write_strict_json(model_dir / "candidate_manifest.json", manifest_payload)
    for filename in (
        "ensemble_weights.csv",
        "oof_predictions.csv",
        "fold_metrics.csv",
        "candidate_manifest.json",
    ):
        shutil.copyfile(model_dir / filename, deployed_dir / filename)

    model_description = _model_description(
        target_weights, candidate_families, candidate_manifest, final_metrics
    )
    validation_targets: list[dict[str, Any]] = []
    for target in TARGET_COLS:
        part = oof_predictions[oof_predictions["target"].astype(str).eq(target)]
        metrics = official_group_metrics(
            target,
            part["actual"].to_numpy(dtype=float),
            part["prediction"].to_numpy(dtype=float),
        )
        validation_targets.append(
            {
                "target": target,
                "train_rows": 0,
                "valid_rows": metrics["rows"],
                "official_eval_rows": metrics["official_eval_rows"],
                "best_iteration": 0,
                **metrics,
                "one_minus_nmae": metrics["official_one_minus_nmae"],
                "ficr": metrics["official_ficr"],
                "score": metrics["official_score"],
            }
        )
    validation_one_minus = float(
        np.mean([row["official_one_minus_nmae"] for row in validation_targets])
    )
    validation_ficr = float(
        np.mean([row["official_ficr"] for row in validation_targets])
    )
    from report_results import (
        json_safe,
        load_validation_deviation,
        read_prediction,
        render_markdown_report_ko,
        summarize_predictions,
    )

    dashboard_summary, _, dashboard_monthly, dashboard_hourly = (
        summarize_predictions(read_prediction(submission_path))
    )
    validation_deviation = json_safe(
        load_validation_deviation(deployed_dir / "oof_predictions.csv")
    )
    run = {
        "run_id": "gbdt_weighted_ensemble_v3",
        "run_name": "GBDT Weighted Ensemble V3 Final",
        "run_type": "prediction",
        "model_name": "GBDT Weighted Ensemble V3",
        "model_info": {
            "model_name": "GBDT Weighted Ensemble V3",
            "model_version": "gbdt_weighted_ensemble_v3",
            "description": model_description,
        },
        "created_at_utc": _created_at_utc(),
        "prediction_path": submission_path.relative_to(root).as_posix(),
        "validation_metrics_path": (
            deployed_dir / "fold_metrics.csv"
        ).relative_to(root).as_posix(),
        "validation_predictions_path": (
            deployed_dir / "oof_predictions.csv"
        ).relative_to(root).as_posix(),
        "prediction_summary": dashboard_summary,
        "validation": {
            "available": True,
            "targets": validation_targets,
            "local_validation_one_minus_nmae": validation_one_minus,
            "local_validation_ficr": validation_ficr,
            "local_validation_score": float(
                0.5 * validation_one_minus + 0.5 * validation_ficr
            ),
        },
        "validation_deviation": validation_deviation,
        "actual_metrics": {"available": False, "groups": []},
        "official": {
            "available": False,
            "one_minus_nmae": None,
            "ficr": None,
            "score": None,
        },
        "monthly": dashboard_monthly.to_dict(orient="records"),
        "hourly": dashboard_hourly.to_dict(orient="records"),
        "submission_checks": checks,
        "ensemble": _json_ready(
            {
                **dict(final_metrics),
                "candidates": list(candidates),
                "candidate_families": dict(candidate_families),
                "candidate_policies": manifest_payload.get("candidate_policies"),
                "target_weights": manifest_payload["target_weights"],
            }
        ),
        "run_json_path": "reports/runs/gbdt_weighted_ensemble_v3.json",
        "report_path": "reports/gbdt_weighted_ensemble_v3_report_ko.md",
        "report_ko_path": "reports/gbdt_weighted_ensemble_v3_report_ko.md",
        "candidate_policies": manifest_payload.get("candidate_policies"),
        "artifacts": {
            "ensemble_weights": f"{DEPLOYED_ENSEMBLE_ARTIFACT_DIR}/ensemble_weights.csv",
            "oof_predictions": f"{DEPLOYED_ENSEMBLE_ARTIFACT_DIR}/oof_predictions.csv",
            "fold_metrics": f"{DEPLOYED_ENSEMBLE_ARTIFACT_DIR}/fold_metrics.csv",
            "candidate_manifest": f"{DEPLOYED_ENSEMBLE_ARTIFACT_DIR}/candidate_manifest.json",
            "report_ko_path": "reports/gbdt_weighted_ensemble_v3_report_ko.md",
        },
    }
    report_path = report_dir / "gbdt_weighted_ensemble_v3_report_ko.md"
    english_report_path = report_dir / "gbdt_weighted_ensemble_v3_report_en.md"
    if english_report_path.exists():
        english_report_path.unlink()
    report_path.write_text(render_markdown_report_ko(run), encoding="utf-8")
    written = _write_strict_json(
        run_dir / "gbdt_weighted_ensemble_v3.json", run
    )
    return written


def refresh_v3_prediction_dashboard_run(
    *, output_root: str | Path = Path(".")
) -> dict[str, Any]:
    """Refresh V3 dashboard chart profiles from already-published artifacts."""
    from report_results import (
        json_safe,
        load_validation_deviation,
        read_prediction,
        render_markdown_report_ko,
        summarize_predictions,
    )

    root = Path(output_root)
    run_path = root / "reports" / "runs" / "gbdt_weighted_ensemble_v3.json"
    run = _read_strict_json(run_path)
    prediction_path = root / str(run["prediction_path"])
    validation_path = root / str(run["validation_predictions_path"])
    summary, _, monthly, hourly = summarize_predictions(
        read_prediction(prediction_path)
    )
    run["prediction_summary"] = summary
    run["monthly"] = monthly.to_dict(orient="records")
    run["hourly"] = hourly.to_dict(orient="records")
    run["validation_deviation"] = json_safe(
        load_validation_deviation(validation_path)
    )

    report_path = root / str(run["report_ko_path"])
    report_path.write_text(render_markdown_report_ko(run), encoding="utf-8")
    return _write_strict_json(run_path, run)


def _read_strict_json(path: Path) -> dict[str, Any]:
    def reject(value: str) -> None:
        raise ValueError(f"non-finite JSON constant {value} in {path}")

    try:
        payload = json.loads(path.read_text(encoding="utf-8"), parse_constant=reject)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON artifact {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"JSON artifact must contain an object: {path}")
    return payload


def _expected_target_fold_pairs() -> set[tuple[str, str]]:
    from validation_gbdt_v3 import rolling_fold_definitions

    return {(fold.target, fold.fold_id) for fold in rolling_fold_definitions()}


def _validate_fold_metrics_against_oof(
    folds: pd.DataFrame,
    oof: pd.DataFrame,
    *,
    label: str,
) -> None:
    metric_columns = (
        "rows",
        "official_eval_rows",
        "mae",
        "rmse",
        "normalized_mae",
        "official_nmae",
        "official_one_minus_nmae",
        "official_ficr",
        "official_score",
    )
    required = ("target", "fold_id", *metric_columns)
    missing = [column for column in required if column not in folds]
    if missing:
        raise ValueError(f"{label} fold metrics schema is missing {missing}")
    if len(folds) != 9 or folds.duplicated(["target", "fold_id"]).any():
        raise ValueError(f"{label} fold metrics require exact 9 target/fold rows")
    actual_pairs = set(
        folds[["target", "fold_id"]].astype(str).itertuples(index=False, name=None)
    )
    if actual_pairs != _expected_target_fold_pairs():
        raise ValueError(f"{label} fold metrics target/fold identities are invalid")
    indexed = folds.assign(
        target=folds["target"].astype(str),
        fold_id=folds["fold_id"].astype(str),
    ).set_index(["target", "fold_id"])
    for (target, fold_id), part in oof.groupby(["target", "fold_id"], sort=True):
        recomputed = official_group_metrics(
            str(target),
            part["actual"].to_numpy(dtype=float),
            part["prediction"].to_numpy(dtype=float),
        )
        stored = indexed.loc[(str(target), str(fold_id))]
        for column in metric_columns:
            expected = recomputed[column]
            observed = stored[column]
            if column in {"rows", "official_eval_rows"}:
                matches = int(observed) == int(expected)
            else:
                matches = bool(
                    np.isclose(
                        float(observed),
                        float(expected),
                        rtol=1e-12,
                        atol=1e-12,
                    )
                )
            if not matches:
                raise ValueError(
                    f"{label} {column} does not match recomputed OOF metric "
                    f"for {target}/{fold_id}"
                )


def _target_weight_payload(
    weights: pd.DataFrame,
) -> tuple[tuple[str, ...], dict[str, str], dict[str, dict[str, float]]]:
    first_target = TARGET_COLS[0]
    candidates = tuple(
        weights.loc[weights["target"].astype(str).eq(first_target), "candidate"]
        .astype(str)
        .tolist()
    )
    if not candidates or len(candidates) != len(set(candidates)):
        raise ValueError("ensemble weights candidate identities are invalid")
    families: dict[str, str] = {}
    target_weights: dict[str, dict[str, float]] = {}
    for target in TARGET_COLS:
        part = weights[weights["target"].astype(str).eq(target)].reset_index(drop=True)
        if tuple(part["candidate"].astype(str)) != candidates:
            raise ValueError("ensemble weights candidates differ across targets")
        family_values = tuple(part["family"].astype(str))
        for candidate, family in zip(candidates, family_values, strict=True):
            if candidate in families and families[candidate] != family:
                raise ValueError("ensemble weights candidate families are inconsistent")
            families[candidate] = family
        target_weights[target] = dict(
            zip(candidates, part["weight"].astype(float), strict=True)
        )
    return candidates, families, target_weights


def validate_final_artifacts(
    output_root: str | Path,
    sample_submission: pd.DataFrame,
) -> dict[str, Any]:
    """Validate every required publication file without executing the pipeline."""
    root = Path(output_root)
    required = {
        "submission": root / "open" / "gbdt_weighted_ensemble_v3_submit.csv",
        "weights": root
        / "open"
        / "gbdt_weighted_ensemble_v3_models"
        / "ensemble_weights.csv",
        "oof": root
        / "open"
        / "gbdt_weighted_ensemble_v3_models"
        / "oof_predictions.csv",
        "folds": root
        / "open"
        / "gbdt_weighted_ensemble_v3_models"
        / "fold_metrics.csv",
        "manifest": root
        / "open"
        / "gbdt_weighted_ensemble_v3_models"
        / "candidate_manifest.json",
        "deployed_weights": root
        / DEPLOYED_ENSEMBLE_ARTIFACT_DIR
        / "ensemble_weights.csv",
        "deployed_oof": root
        / DEPLOYED_ENSEMBLE_ARTIFACT_DIR
        / "oof_predictions.csv",
        "deployed_folds": root
        / DEPLOYED_ENSEMBLE_ARTIFACT_DIR
        / "fold_metrics.csv",
        "deployed_manifest": root
        / DEPLOYED_ENSEMBLE_ARTIFACT_DIR
        / "candidate_manifest.json",
        "report": root / "reports" / "gbdt_weighted_ensemble_v3_report_ko.md",
        "diagnostics_run": root
        / "reports"
        / "analysis_runs"
        / "gbdt_v3_ensemble_diagnostics.json",
        "prediction_run": root
        / "reports"
        / "runs"
        / "gbdt_weighted_ensemble_v3.json",
    }
    missing = [name for name, path in required.items() if not path.is_file()]
    if missing:
        raise ValueError(f"required final artifacts are missing: {missing}")
    diagnostic_csvs = sorted(
        (root / "reports" / "analysis_runs").glob(
            "gbdt_v3_ensemble_diagnostics_*.csv"
        )
    )
    if not diagnostic_csvs:
        raise ValueError("required diagnostics CSV artifacts are missing")
    english_reports = list(
        (root / "reports").glob("gbdt_weighted_ensemble_v3_report_en.md")
    )
    if english_reports:
        raise ValueError("English final report must not be generated")
    for local_name, deployed_name in (
        ("weights", "deployed_weights"),
        ("oof", "deployed_oof"),
        ("folds", "deployed_folds"),
        ("manifest", "deployed_manifest"),
    ):
        if required[local_name].read_bytes() != required[deployed_name].read_bytes():
            raise ValueError(
                f"deployed {deployed_name} differs from local {local_name}"
            )

    submission = pd.read_csv(required["submission"], encoding="utf-8-sig")
    submission_checks = validate_submission(submission, sample_submission)
    weights = pd.read_csv(required["weights"], encoding="utf-8-sig")
    if list(weights.columns) != ["target", "candidate", "family", "weight"]:
        raise ValueError("ensemble weights schema is invalid")
    if not np.isfinite(weights["weight"].to_numpy(dtype=float)).all():
        raise ValueError("ensemble weights must be finite")
    if set(weights["target"].astype(str)) != set(TARGET_COLS):
        raise ValueError("ensemble weights targets are incomplete")
    for target, part in weights.groupby("target", sort=True):
        if not weight_passes_constraints(
            part["weight"].to_numpy(dtype=float),
            part["family"].astype(str).tolist(),
        ):
            raise ValueError(f"{target}: ensemble weights violate constraints")

    oof = pd.read_csv(required["oof"], encoding="utf-8-sig")
    required_oof = [*OOF_KEY_COLUMNS, "actual", "prediction"]
    if any(column not in oof for column in required_oof):
        raise ValueError("OOF predictions schema is invalid")
    if oof.duplicated(list(OOF_KEY_COLUMNS)).any():
        raise ValueError("OOF predictions contain duplicate keys")
    if len(oof) != 48_265:
        raise ValueError(f"OOF predictions require exactly 48,265 rows, found {len(oof)}")
    if not np.isfinite(oof[["actual", "prediction"]].to_numpy(dtype=float)).all():
        raise ValueError("OOF predictions must be finite")
    oof_capacities = oof["target"].map(CAPACITY_KWH).to_numpy(dtype=float)
    oof_values = oof["prediction"].to_numpy(dtype=float)
    if not np.isfinite(oof_capacities).all() or (
        (oof_values < 0.0) | (oof_values > oof_capacities)
    ).any():
        raise ValueError("OOF predictions must remain within target capacities")
    from analyze_gbdt_oof_v3 import FROZEN_OOF_KEY_FINGERPRINT
    from validation_gbdt_v3 import oof_key_fingerprint

    if oof_key_fingerprint(oof) != FROZEN_OOF_KEY_FINGERPRINT:
        raise ValueError("OOF key fingerprint does not match the frozen value")
    oof_pairs = set(
        oof[["target", "fold_id"]].astype(str).itertuples(index=False, name=None)
    )
    if oof_pairs != _expected_target_fold_pairs():
        raise ValueError("OOF target/fold identities are invalid")

    folds = pd.read_csv(required["folds"], encoding="utf-8-sig")
    _validate_fold_metrics_against_oof(folds, oof, label="final")

    json_payloads = {
        name: _read_strict_json(path)
        for name, path in required.items()
        if path.suffix == ".json"
    }
    if json_payloads["diagnostics_run"].get("run_id") != "gbdt_v3_ensemble_diagnostics":
        raise ValueError("diagnostics dashboard run id is invalid")
    if json_payloads["prediction_run"].get("run_id") != "gbdt_weighted_ensemble_v3":
        raise ValueError("prediction dashboard run id is invalid")
    manifest = json_payloads["manifest"]
    if manifest.get("fold_schema", manifest.get("fold_schema_version")) != "rolling_3fold_v3_frozen":
        raise ValueError("candidate manifest fold schema is invalid")
    if manifest.get(
        "oof_key_fingerprint", manifest.get("full_oof_key_fingerprint")
    ) != "25382f80b81c835dbfedf4713ce8375014cc9598d4cc74159db2d42c18dce100":
        raise ValueError("candidate manifest OOF fingerprint is invalid")
    candidates, families, target_weights = _target_weight_payload(weights)
    if manifest.get("candidates") != list(candidates):
        raise ValueError("candidate identities differ across artifacts")
    if manifest.get("candidate_families") != families:
        raise ValueError("candidate families differ across artifacts")
    manifest_weights = manifest.get("target_weights")
    if not isinstance(manifest_weights, dict) or set(manifest_weights) != set(
        TARGET_COLS
    ):
        raise ValueError("target weights differ across artifacts")
    for target in TARGET_COLS:
        if set(manifest_weights[target]) != set(candidates):
            raise ValueError("target weight candidates differ across artifacts")
        for candidate in candidates:
            if not np.isclose(
                float(manifest_weights[target][candidate]),
                target_weights[target][candidate],
                rtol=0.0,
                atol=1e-12,
            ):
                raise ValueError("target weights differ across artifacts")

    prediction_run = json_payloads["prediction_run"]
    expected_paths = {
        "prediction_path": "open/gbdt_weighted_ensemble_v3_submit.csv",
        "validation_metrics_path": "reports/artifacts/gbdt_weighted_ensemble_v3/fold_metrics.csv",
        "validation_predictions_path": "reports/artifacts/gbdt_weighted_ensemble_v3/oof_predictions.csv",
        "run_json_path": "reports/runs/gbdt_weighted_ensemble_v3.json",
        "report_path": "reports/gbdt_weighted_ensemble_v3_report_ko.md",
        "report_ko_path": "reports/gbdt_weighted_ensemble_v3_report_ko.md",
    }
    for key, expected_path in expected_paths.items():
        if prediction_run.get(key) != expected_path:
            raise ValueError(f"prediction run {key} differs across artifacts")
    expected_artifacts = {
        "ensemble_weights": "reports/artifacts/gbdt_weighted_ensemble_v3/ensemble_weights.csv",
        "oof_predictions": "reports/artifacts/gbdt_weighted_ensemble_v3/oof_predictions.csv",
        "fold_metrics": "reports/artifacts/gbdt_weighted_ensemble_v3/fold_metrics.csv",
        "candidate_manifest": "reports/artifacts/gbdt_weighted_ensemble_v3/candidate_manifest.json",
        "report_ko_path": "reports/gbdt_weighted_ensemble_v3_report_ko.md",
    }
    if prediction_run.get("artifacts") != expected_artifacts:
        raise ValueError("prediction run artifact paths differ across artifacts")
    ensemble = prediction_run.get("ensemble")
    if not isinstance(ensemble, dict):
        raise ValueError("prediction run ensemble metadata is missing")
    if ensemble.get("candidates") != list(candidates):
        raise ValueError("prediction run candidates differ across artifacts")
    if ensemble.get("candidate_families") != families:
        raise ValueError("prediction run candidate families differ across artifacts")
    if ensemble.get("target_weights") != manifest_weights:
        raise ValueError("prediction run target weights differ across artifacts")
    if prediction_run.get("candidate_policies") != manifest.get(
        "candidate_policies"
    ) or ensemble.get("candidate_policies") != manifest.get("candidate_policies"):
        raise ValueError("candidate policies differ across artifacts")
    report_references: set[str] = set()

    def collect_report_references(value: Any) -> None:
        if isinstance(value, Mapping):
            for item in value.values():
                collect_report_references(item)
        elif isinstance(value, list):
            for item in value:
                collect_report_references(item)
        elif isinstance(value, str) and value.startswith("reports/"):
            report_references.add(value)

    collect_report_references(prediction_run)
    missing_report_references = sorted(
        reference
        for reference in report_references
        if not (root / reference).is_file()
    )
    if missing_report_references:
        raise ValueError(
            f"prediction run has missing reports references: {missing_report_references}"
        )

    diagnostics_run = json_payloads["diagnostics_run"]
    diagnostics_artifacts = diagnostics_run.get("artifacts")
    diagnostics_metadata = diagnostics_run.get("diagnostic_tables")
    if not isinstance(diagnostics_artifacts, dict) or not isinstance(
        diagnostics_metadata, dict
    ):
        raise ValueError("diagnostics run artifact metadata is missing")
    if (
        set(diagnostics_artifacts) != FINAL_DIAGNOSTIC_TABLE_NAMES
        or set(diagnostics_metadata) != FINAL_DIAGNOSTIC_TABLE_NAMES
    ):
        raise ValueError("diagnostics run requires the exact final table set")
    expected_csv_paths = set()
    diagnostics_csv_tables: dict[str, pd.DataFrame] = {}
    for table_name in sorted(FINAL_DIAGNOSTIC_TABLE_NAMES):
        expected_path = (
            "reports/analysis_runs/"
            f"gbdt_v3_ensemble_diagnostics_{table_name}.csv"
        )
        artifact_path = diagnostics_artifacts.get(table_name)
        metadata = diagnostics_metadata.get(table_name)
        if artifact_path != expected_path or not isinstance(metadata, dict):
            raise ValueError("diagnostics artifact paths differ from expected paths")
        if set(metadata) != {"artifact_path", "row_count", "columns", "sha256"}:
            raise ValueError("diagnostics table metadata schema is invalid")
        if metadata.get("artifact_path") != expected_path:
            raise ValueError("diagnostics metadata artifact paths are inconsistent")
        expected_csv_paths.add(expected_path)
        csv_path = root / expected_path
        if not csv_path.is_file():
            raise ValueError("diagnostics run artifact paths are invalid")
        csv_bytes = csv_path.read_bytes()
        if hashlib.sha256(csv_bytes).hexdigest() != metadata.get("sha256"):
            raise ValueError(f"diagnostics {table_name} CSV SHA-256 mismatch")
        table = pd.read_csv(csv_path, encoding="utf-8-sig")
        diagnostics_csv_tables[table_name] = table
        if len(table) != metadata.get("row_count"):
            raise ValueError(f"diagnostics {table_name} CSV row count mismatch")
        if list(table.columns) != metadata.get("columns"):
            raise ValueError(f"diagnostics {table_name} CSV columns mismatch")
    actual_csv_paths = {
        path.relative_to(root).as_posix() for path in diagnostic_csvs
    }
    if actual_csv_paths != expected_csv_paths:
        raise ValueError("diagnostics CSV files differ from declared artifacts")
    diagnostics_preview = diagnostics_run.get("diagnostics")
    if not isinstance(diagnostics_preview, dict):
        raise ValueError("diagnostics preview payload is invalid")
    if set(diagnostics_preview) != set(DIAGNOSTIC_PREVIEW_LIMITS):
        raise ValueError("diagnostics preview table keys are invalid")
    for table_name, limit in DIAGNOSTIC_PREVIEW_LIMITS.items():
        table = diagnostics_csv_tables[table_name]
        if len(table) == 0:
            raise ValueError(f"diagnostics {table_name} preview cannot be empty")
        expected_rows = len(table) if limit is None else min(limit, len(table))
        preview = diagnostics_preview.get(table_name)
        if not isinstance(preview, list) or len(preview) != expected_rows:
            raise ValueError(f"diagnostics {table_name} preview row count is invalid")
        columns = list(table.columns)
        if any(not isinstance(row, dict) or list(row) != columns for row in preview):
            raise ValueError(f"diagnostics {table_name} preview columns are invalid")
        expected_preview = _normalized_table_records(table.head(expected_rows))
        if preview != expected_preview:
            raise ValueError(f"diagnostics {table_name} preview values are invalid")
    if diagnostics_run.get("summary", {}).get("conditional_directions") != int(
        diagnostics_metadata["condition_gate"]["row_count"]
    ):
        raise ValueError("diagnostics conditional direction count is invalid")
    report = required["report"].read_text(encoding="utf-8")
    if "## 모델 Run 설명" not in report or "## 요약" not in report:
        raise ValueError("Korean final report structure is invalid")
    return {
        "submission": submission_checks,
        "diagnostics_csv_files": len(diagnostic_csvs),
        "json_files": len(json_payloads),
        "report_ko_only": True,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build frozen GBDT V3 diagnostics and final ensemble artifacts."
    )
    parser.add_argument(
        "--mode",
        choices=("diagnostics", "ensemble", "all"),
        default="all",
    )
    parser.add_argument("--data-dir", type=Path, default=Path("open"))
    return parser.parse_args(argv)


def _load_candidate_submissions(
    data_dir: Path,
    candidates: Sequence[str],
) -> dict[str, pd.DataFrame]:
    submissions: dict[str, pd.DataFrame] = {}
    for candidate in candidates:
        path = data_dir / f"{candidate}_submit.csv"
        try:
            frame = pd.read_csv(path, encoding="utf-8-sig")
        except FileNotFoundError as exc:
            raise FileNotFoundError(
                f"Missing selected candidate submission: {path}"
            ) from exc
        if "forecast_kst_dtm" in frame:
            frame["forecast_kst_dtm"] = pd.to_datetime(
                frame["forecast_kst_dtm"], errors="raise"
            )
        submissions[candidate] = frame
    return submissions


def _policy_value(
    config: Mapping[str, Any],
    target: str,
    field: str,
) -> Any:
    per_target = config.get(field)
    if isinstance(per_target, Mapping) and target in per_target:
        return per_target[target]
    candidate = config.get("candidate")
    if isinstance(candidate, Mapping):
        return candidate.get(field.removesuffix("s"))
    return None


def _weight_policy_from_config(config: Mapping[str, Any]) -> dict[str, Any]:
    candidate = config.get("candidate")
    candidate = candidate if isinstance(candidate, Mapping) else {}
    policy = candidate.get("policy")
    if isinstance(policy, Mapping):
        return {str(key): value for key, value in policy.items() if value is not None}
    alpha = candidate.get("alpha")
    beta = candidate.get("beta")
    if alpha is not None and beta is not None:
        return {"kind": "mixed", "alpha": alpha, "beta": beta}
    if alpha is not None:
        return {"kind": "generation", "alpha": alpha}
    return {"kind": "unweighted"}


def _candidate_policies_from_configs(
    data_dir: str | Path,
    candidates: Sequence[str],
) -> dict[str, dict[str, Any]]:
    root = Path(data_dir)
    policies: dict[str, dict[str, Any]] = {}
    for candidate_name in candidates:
        config = _read_strict_json(
            root / f"{candidate_name}_models" / "candidate_config.json"
        )
        if config.get("run_id") != candidate_name:
            raise ValueError(f"{candidate_name}: candidate policy run identity mismatch")
        selected_sources = config.get("selected_source_runs")
        source_artifacts = config.get("source_artifacts")
        if selected_sources is not None and (
            not isinstance(selected_sources, Mapping)
            or set(selected_sources) != set(TARGET_COLS)
        ):
            raise ValueError(
                f"{candidate_name}: composed policy requires exact target sources"
            )
        family = config.get("family")
        objectives: dict[str, str] = {}
        feature_families: dict[str, str] = {}
        feature_schema_hashes: dict[str, str] = {}
        weight_policies: dict[str, dict[str, Any]] = {}
        target_source_runs: dict[str, str] = {}
        for target in TARGET_COLS:
            source_run = (
                str(selected_sources[target])
                if isinstance(selected_sources, Mapping)
                else candidate_name
            )
            source_config = (
                config
                if source_run == candidate_name
                else _read_strict_json(
                    root / f"{source_run}_models" / "candidate_config.json"
                )
            )
            if source_config.get("run_id") != source_run:
                raise ValueError(
                    f"{candidate_name}/{target}: source policy run identity mismatch"
                )
            source_candidate = source_config.get("candidate")
            source_candidate = (
                source_candidate if isinstance(source_candidate, Mapping) else {}
            )
            source_family = source_config.get("family", source_candidate.get("family"))
            if family is None:
                family = source_family
            if source_family is not None and source_family != family:
                raise ValueError(
                    f"{candidate_name}/{target}: source policy family mismatch"
                )
            objective = _policy_value(
                source_config, target, "actual_model_objectives"
            ) or source_candidate.get("objective")
            feature_family = source_candidate.get("feature_family")
            schema_hash = _policy_value(
                source_config, target, "feature_schema_hashes"
            )
            if isinstance(source_artifacts, Mapping):
                artifact = source_artifacts.get(target)
                if isinstance(artifact, Mapping):
                    schema_hash = artifact.get("feature_schema_hash", schema_hash)
            if not all(
                isinstance(value, str) and value
                for value in (objective, feature_family, schema_hash)
            ):
                raise ValueError(
                    f"{candidate_name}/{target}: incomplete config-derived policy"
                )
            objectives[target] = str(objective)
            feature_families[target] = str(feature_family)
            feature_schema_hashes[target] = str(schema_hash)
            weight_policies[target] = _weight_policy_from_config(source_config)
            target_source_runs[target] = source_run
        if not isinstance(family, str) or not family:
            raise ValueError(f"{candidate_name}: policy family is unavailable")
        policies[candidate_name] = {
            "family": family,
            "objectives": objectives,
            "feature_families": feature_families,
            "feature_schema_hashes": feature_schema_hashes,
            "weight_policies": weight_policies,
            "target_source_runs": target_source_runs,
        }
    return policies


def _test_condition_masks(
    sample_submission: pd.DataFrame,
    test_weather: pd.DataFrame,
    submissions: Mapping[str, pd.DataFrame],
) -> dict[str, pd.Series | dict[str, pd.Series]]:
    required_weather = [
        "forecast_kst_dtm",
        "gfs_ws100_mean",
        "ldaps_ws50_mean",
        "forecast_disagreement_index",
    ]
    missing = [column for column in required_weather if column not in test_weather]
    if missing:
        raise ValueError(f"Test weather is missing conditional columns {missing}")
    weather = test_weather.loc[:, required_weather].copy()
    weather["forecast_kst_dtm"] = pd.to_datetime(
        weather["forecast_kst_dtm"], errors="raise"
    )
    if weather["forecast_kst_dtm"].duplicated().any():
        raise ValueError("Test weather must have one row per timestamp")
    keys = sample_submission.loc[:, list(SUBMISSION_KEY_COLUMNS)].copy()
    keys["forecast_kst_dtm"] = pd.to_datetime(
        keys["forecast_kst_dtm"], errors="raise"
    )
    if keys["forecast_kst_dtm"].duplicated().any():
        raise ValueError("Sample submission timestamps must be unique")
    timestamp_check = keys[["forecast_kst_dtm"]].merge(
        weather[["forecast_kst_dtm"]],
        on="forecast_kst_dtm",
        how="outer",
        indicator=True,
        validate="one_to_one",
    )
    if len(timestamp_check) != len(keys) or not timestamp_check["_merge"].eq(
        "both"
    ).all():
        raise ValueError("Test weather timestamps do not exactly match submission keys")
    aligned_weather = keys[["forecast_kst_dtm"]].merge(
        weather,
        on="forecast_kst_dtm",
        how="left",
        sort=False,
        validate="one_to_one",
    )
    for column in required_weather[1:]:
        aligned_weather[column] = pd.to_numeric(
            aligned_weather[column], errors="coerce"
        )
    if not np.isfinite(
        aligned_weather["gfs_ws100_mean"].to_numpy(dtype=float)
    ).all():
        raise ValueError("Test weather requires finite GFS wind for every row")
    for column in ("ldaps_ws50_mean", "forecast_disagreement_index"):
        values = aligned_weather[column].to_numpy(dtype=float)
        aligned_weather[column] = np.where(np.isfinite(values), values, np.nan)
    disagreement = aligned_weather["forecast_disagreement_index"]
    disagreement_top = disagreement.rank(method="first", pct=True).gt(0.90)

    spread_top: dict[str, pd.Series] = {}
    ordered = tuple(submissions)
    for target in TARGET_COLS:
        target_predictions: list[np.ndarray] = []
        for candidate in ordered:
            frame = submissions[candidate]
            aligned = keys.merge(
                frame.loc[:, [*SUBMISSION_KEY_COLUMNS, target]].assign(
                    forecast_kst_dtm=lambda value: pd.to_datetime(
                        value["forecast_kst_dtm"], errors="raise"
                    )
                ),
                on=list(SUBMISSION_KEY_COLUMNS),
                how="left",
                sort=False,
                validate="one_to_one",
            )
            target_predictions.append(aligned[target].to_numpy(dtype=float))
        matrix = np.column_stack(target_predictions) / CAPACITY_KWH[target]
        spread = pd.Series(matrix.max(axis=1) - matrix.min(axis=1))
        spread_top[target] = spread.rank(method="first", pct=True).gt(0.90)
    return {
        "group3_disagreement_top_decile": disagreement_top.reset_index(drop=True),
        "group3_low_wind_5": (
            aligned_weather["gfs_ws100_mean"].le(5.0)
            & aligned_weather["ldaps_ws50_mean"].le(5.0)
        ).reset_index(drop=True),
        "high_wind_risk_18": (
            aligned_weather["gfs_ws100_mean"].ge(18.0)
            | aligned_weather["ldaps_ws50_mean"].ge(18.0)
        ).reset_index(drop=True),
        "prediction_spread_top_decile": {
            target: mask.reset_index(drop=True)
            for target, mask in spread_top.items()
        },
    }


def _v2_comparison(
    data_dir: Path,
    final_oof: pd.DataFrame,
    final_folds: pd.DataFrame,
    final_submission: pd.DataFrame,
    sample_submission: pd.DataFrame,
) -> dict[str, Any]:
    from analyze_gbdt_oof_v3 import FROZEN_OOF_KEY_FINGERPRINT
    from validation_gbdt_v3 import oof_key_fingerprint

    v2_oof_path = (
        data_dir
        / "gbdt_weighted_ensemble_v2_insight_models"
        / "oof_predictions.csv"
    )
    v2_fold_path = (
        data_dir / "gbdt_weighted_ensemble_v2_insight_models" / "fold_metrics.csv"
    )
    v2_submission_path = data_dir / "gbdt_weighted_ensemble_v2_insight_submit.csv"
    v2_oof = pd.read_csv(v2_oof_path, encoding="utf-8-sig")
    required_oof = [*OOF_KEY_COLUMNS, "actual", "prediction"]
    for label, frame in (("V2", v2_oof), ("V3", final_oof)):
        missing = [column for column in required_oof if column not in frame]
        if missing:
            raise ValueError(f"{label} OOF schema is missing {missing}")
        if len(frame) != 48_265:
            raise ValueError(f"{label} OOF requires exactly 48,265 rows")
        if frame.duplicated(list(OOF_KEY_COLUMNS)).any():
            raise ValueError(f"{label} OOF contains duplicate keys")
        if not np.isfinite(
            frame[["actual", "prediction"]].to_numpy(dtype=float)
        ).all():
            raise ValueError(f"{label} OOF values must be finite")
        if oof_key_fingerprint(frame) != FROZEN_OOF_KEY_FINGERPRINT:
            raise ValueError(f"{label} OOF fingerprint does not match frozen keys")
        pairs = set(
            frame[["target", "fold_id"]]
            .astype(str)
            .itertuples(index=False, name=None)
        )
        if pairs != _expected_target_fold_pairs():
            raise ValueError(f"{label} OOF target/fold identities are invalid")

    v2_reference = v2_oof.loc[:, [*OOF_KEY_COLUMNS, "actual"]].copy()
    final_reference = final_oof.loc[:, [*OOF_KEY_COLUMNS, "actual"]].copy()
    for frame in (v2_reference, final_reference):
        frame["forecast_kst_dtm"] = pd.to_datetime(
            frame["forecast_kst_dtm"], errors="raise"
        )
        frame.sort_values(list(OOF_KEY_COLUMNS), inplace=True)
        frame.reset_index(drop=True, inplace=True)
    if not v2_reference.loc[:, list(OOF_KEY_COLUMNS)].equals(
        final_reference.loc[:, list(OOF_KEY_COLUMNS)]
    ):
        raise ValueError("V2 OOF keys do not exactly match final OOF reference")
    if not np.array_equal(
        v2_reference["actual"].to_numpy(dtype=float),
        final_reference["actual"].to_numpy(dtype=float),
    ):
        raise ValueError("V2 OOF actual values do not match final OOF reference")

    v2_folds = pd.read_csv(v2_fold_path, encoding="utf-8-sig")
    _validate_fold_metrics_against_oof(v2_folds, v2_oof, label="V2")
    _validate_fold_metrics_against_oof(final_folds, final_oof, label="V3")
    v2_folds = v2_folds.sort_values(["target", "fold_id"], kind="mergesort").reset_index(
        drop=True
    )
    final_folds = final_folds.sort_values(
        ["target", "fold_id"], kind="mergesort"
    ).reset_index(drop=True)
    v2_scores = v2_folds["official_score"].to_numpy(dtype=float)
    final_scores = final_folds["official_score"].to_numpy(dtype=float)
    if len(v2_scores) != len(final_scores):
        raise ValueError("V2 and V3 benchmark fold metrics do not align")
    v2_keys = v2_folds.loc[:, ["target", "fold_id"]].astype(str).reset_index(drop=True)
    final_keys = (
        final_folds.loc[:, ["target", "fold_id"]]
        .astype(str)
        .reset_index(drop=True)
    )
    if not v2_keys.equals(final_keys):
        raise ValueError("V2 and V3 benchmark fold keys do not align")
    v2_robust = float(
        v2_scores.mean() - ROBUST_STD_PENALTY * v2_scores.std(ddof=0)
    )
    final_robust = float(
        final_scores.mean() - ROBUST_STD_PENALTY * final_scores.std(ddof=0)
    )
    v2_target_robust: dict[str, float] = {}
    final_target_robust: dict[str, float] = {}
    for target in TARGET_COLS:
        v2_values = v2_folds.loc[
            v2_folds["target"].astype(str).eq(target), "official_score"
        ].to_numpy(dtype=float)
        final_values = final_folds.loc[
            final_folds["target"].astype(str).eq(target), "official_score"
        ].to_numpy(dtype=float)
        v2_target_robust[target] = float(
            v2_values.mean() - ROBUST_STD_PENALTY * v2_values.std(ddof=0)
        )
        final_target_robust[target] = float(
            final_values.mean()
            - ROBUST_STD_PENALTY * final_values.std(ddof=0)
        )
    worst_target_drop = max(
        v2_target_robust[target] - final_target_robust[target]
        for target in TARGET_COLS
    )
    robust_gain = final_robust - v2_robust
    mean_gain = float(final_scores.mean() - v2_scores.mean())
    promoted = bool(
        robust_gain >= 0.001
        or (mean_gain >= 0.0015 and worst_target_drop <= 0.001)
    )

    v2_submission = pd.read_csv(v2_submission_path, encoding="utf-8-sig")
    validate_submission(v2_submission, sample_submission)
    validate_submission(final_submission, sample_submission)
    final_total = float(final_submission[TARGET_COLS].to_numpy(dtype=float).sum())
    v2_total = float(v2_submission[TARGET_COLS].to_numpy(dtype=float).sum())
    if v2_total <= 0.0:
        raise ValueError("V2 submission total must be positive")
    return {
        "robust_score": final_robust,
        "mean_score": float(final_scores.mean()),
        "v2_robust_score": v2_robust,
        "v2_mean_score": float(v2_scores.mean()),
        "v2_score_delta": robust_gain,
        "v2_mean_score_delta": mean_gain,
        "v2_test_total_delta": (final_total - v2_total) / v2_total,
        "v2_worst_target_drop": worst_target_drop,
        "promotion_decision": "PROMOTE_V3" if promoted else "KEEP_V2",
    }


def _run_pipeline(mode: str, data_dir: Path) -> dict[str, Any]:
    from analyze_gbdt_oof_v3 import (
        FROZEN_OOF_KEY_FINGERPRINT,
        build_diagnostics_payload,
        candidate_registry,
        condition_masks,
        load_aligned_oof,
    )
    from features_gbdt_v2 import build_weather_frames, load_raw_data
    from validation_gbdt_v3 import FOLD_SCHEMA_VERSION

    registry = candidate_registry()
    aligned = load_aligned_oof(registry, data_dir)
    raw = load_raw_data(data_dir)
    train_weather, test_weather = build_weather_frames(raw)
    diagnostics = build_diagnostics_payload(
        aligned,
        train_weather,
        registry=registry,
    )
    result: dict[str, Any] = {"mode": mode}
    if mode in {"diagnostics", "all"}:
        result["diagnostics_run"] = write_diagnostics_run(diagnostics)
    if mode == "diagnostics":
        return result

    pool = pd.DataFrame(diagnostics["pool_selection"])
    selected_candidates = tuple(
        pool.loc[pool["selected"].astype(bool), "candidate"].astype(str)
    )
    if len(selected_candidates) < 2:
        raise ValueError("Final ensemble pool must retain at least two candidates")
    selected_aligned = {
        candidate: aligned[candidate] for candidate in selected_candidates
    }
    target_results: dict[str, pd.DataFrame] = {}
    for target in TARGET_COLS:
        coarse = coarse_target_search(target, selected_aligned, selected_candidates)
        target_results[target] = refine_target_search(
            target,
            selected_aligned,
            coarse,
            selected_candidates,
        )
    selected = choose_global_target_weights(
        target_results,
        selected_aligned,
        selected_candidates,
    )
    target_weights = {
        target: dict(
            zip(
                selected_candidates,
                selected["target_weights"][target],
                strict=True,
            )
        )
        for target in TARGET_COLS
    }
    candidate_families = {
        candidate: str(selected_aligned[candidate]["family"].iloc[0])
        for candidate in selected_candidates
    }
    candidate_policies = _candidate_policies_from_configs(
        data_dir, selected_candidates
    )
    if {
        candidate: policy["family"]
        for candidate, policy in candidate_policies.items()
    } != candidate_families:
        raise ValueError("config-derived candidate policy families do not match OOF")
    sample_submission = raw.sample_submission.copy()
    candidate_submissions = _load_candidate_submissions(
        data_dir, selected_candidates
    )
    oof_masks = condition_masks(aligned, train_weather)
    condition_submissions = _load_candidate_submissions(
        data_dir, tuple(aligned)
    )
    test_masks = _test_condition_masks(
        sample_submission,
        test_weather,
        condition_submissions,
    )
    gate = pd.DataFrame(diagnostics["condition_gate"])
    gate = gate[
        gate["winner"].astype(str).isin(selected_candidates)
        & gate["loser"].astype(str).isin(selected_candidates)
    ].reset_index(drop=True)
    conditional = evaluate_conditional_shifts(
        selected_aligned,
        target_weights,
        gate,
        oof_masks,
        candidate_submissions=candidate_submissions,
        sample_submission=sample_submission,
        test_condition_masks=test_masks,
    )
    final_submission = conditional["submission"]
    if final_submission is None:
        final_submission = build_submission(
            candidate_submissions,
            target_weights,
            sample_submission,
            candidate_families,
            selected_candidates,
        )
    comparison = _v2_comparison(
        data_dir,
        conditional["oof_predictions"],
        conditional["fold_metrics"],
        final_submission,
        sample_submission,
    )
    conditional_evaluations = conditional["evaluations"]
    passing_conditional = sum(
        bool(evaluation["passed"]) for evaluation in conditional_evaluations
    )
    best_conditional_gain = max(
        (
            float(evaluation["robust_gain"])
            for evaluation in conditional_evaluations
        ),
        default=0.0,
    )
    objective_names = sorted(
        {
            objective
            for policy in candidate_policies.values()
            for objective in policy["objectives"].values()
        }
    )
    final_metrics = {
        **comparison,
        "objective": selected["objective"],
        "objective_policy": (
            f"candidate objectives={','.join(objective_names)}; ensemble objective="
            "mean(9 fold official scores)-0.3*std-0.1*max(0,worst target drop)"
        ),
        "feature_policy": "config-derived frozen feature families/schema hashes",
        "weight_policy": "target-wise constrained 0.10 coarse / 0.05 refinement",
        "stopped_reason": "Phase 2 power gate failed",
        "cutout_reason": "zero valid audit folds",
        "conditional_status": conditional["status"],
        "conditional_reason": (
            f"{conditional['selected_condition']} {conditional['selected_winner']}"
            f">{conditional['selected_loser']} @ {conditional['selected_shift']:.2f}"
            if conditional["decision"] == "APPLIED"
            else (
                f"{len(conditional_evaluations)} shifts evaluated; "
                f"{passing_conditional} passed; best robust gain "
                f"{best_conditional_gain:+.10f} vs required +0.0005000000"
            )
        ),
        "conditional_robust_gain": conditional["robust_gain"],
        "conditional_improved_folds": conditional["improved_folds"],
        "conditional_worst_target_drop": conditional["worst_target_drop"],
        "conditional_test_total_movement": conditional["test_total_movement"],
    }
    manifest = {
        "candidates": list(selected_candidates),
        "pool_selection": diagnostics["pool_selection"],
        "fold_schema": FOLD_SCHEMA_VERSION,
        "oof_key_fingerprint": FROZEN_OOF_KEY_FINGERPRINT,
        "conditional_decision": conditional["decision"],
        "conditional_evaluations": conditional["evaluations"],
        "candidate_policies": candidate_policies,
    }
    final_run = write_final_outputs(
        final_submission,
        sample_submission,
        target_weights,
        candidate_families,
        conditional["oof_predictions"],
        conditional["fold_metrics"],
        manifest,
        final_metrics,
    )
    result["final_run"] = final_run
    if mode == "all":
        result["validation"] = validate_final_artifacts(
            Path("."), sample_submission
        )
        from report_results import build_dashboard

        build_dashboard()
    return result


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    result = _run_pipeline(args.mode, args.data_dir)
    print(json.dumps(_json_ready(result), ensure_ascii=False, allow_nan=False))


__all__ = [
    "build_ensemble_oof",
    "build_submission",
    "choose_global_target_weights",
    "coarse_target_search",
    "enumerate_simplex",
    "evaluate_conditional_shifts",
    "evaluate_target_weight",
    "main",
    "parse_args",
    "refine_target_search",
    "validate_final_artifacts",
    "validate_submission",
    "weight_passes_constraints",
    "write_diagnostics_run",
    "write_final_outputs",
]


if __name__ == "__main__":
    main()
