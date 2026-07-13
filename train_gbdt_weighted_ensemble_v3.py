from __future__ import annotations

from collections.abc import Mapping, Sequence
from itertools import product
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


__all__ = [
    "build_ensemble_oof",
    "build_submission",
    "choose_global_target_weights",
    "coarse_target_search",
    "enumerate_simplex",
    "evaluate_target_weight",
    "refine_target_search",
    "weight_passes_constraints",
]
