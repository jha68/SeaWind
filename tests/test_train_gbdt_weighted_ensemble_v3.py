from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import train_gbdt_weighted_ensemble_v3 as optimizer
from train_gbdt_weighted_ensemble_v3 import (
    build_ensemble_oof,
    build_submission,
    choose_global_target_weights,
    coarse_target_search,
    enumerate_simplex,
    evaluate_conditional_shifts,
    evaluate_target_weight,
    refine_target_search,
    validate_final_artifacts,
    validate_submission,
    weight_passes_constraints,
    write_diagnostics_run,
    write_final_outputs,
)
from validation_gbdt_v3 import CAPACITY_KWH, TARGET_COLS, official_group_metrics


ROOT = Path(__file__).resolve().parents[1]
FROZEN_FINGERPRINT = "25382f80b81c835dbfedf4713ce8375014cc9598d4cc74159db2d42c18dce100"

def synthetic_aligned(
    predictions: dict[str, list[float] | np.ndarray],
    *,
    actual: list[float] | np.ndarray,
    targets: list[str] | np.ndarray,
    folds: list[str] | np.ndarray,
    families: dict[str, str] | None = None,
) -> dict[str, pd.DataFrame]:
    actual_values = np.asarray(actual, dtype=float)
    target_values = np.asarray(targets, dtype=object)
    fold_values = np.asarray(folds, dtype=object)
    timestamps = pd.date_range("2024-01-01", periods=len(actual_values), freq="h")
    families = families or {}
    aligned: dict[str, pd.DataFrame] = {}
    for candidate, values in predictions.items():
        prediction_values = np.asarray(values, dtype=float)
        aligned[candidate] = pd.DataFrame(
            {
                "target": target_values,
                "fold_id": fold_values,
                "forecast_kst_dtm": timestamps,
                "actual": actual_values,
                "prediction": prediction_values,
                "candidate": candidate,
                "family": families.get(candidate, candidate),
            }
        )
    return aligned


def three_target_aligned(
    *,
    candidate_order: tuple[str, ...] = ("a", "b"),
    identical: bool = False,
    include_perfect_extra: bool = False,
) -> dict[str, pd.DataFrame]:
    actual: list[float] = []
    targets: list[str] = []
    folds: list[str] = []
    for target in TARGET_COLS:
        for fold_index in range(3):
            actual.append(CAPACITY_KWH[target] * 0.50)
            targets.append(target)
            folds.append(f"F{fold_index + 1}")
    actual_values = np.asarray(actual, dtype=float)
    all_predictions = {
        "a": actual_values + 100.0,
        "b": actual_values + (100.0 if identical else 200.0),
        "perfect_extra": actual_values,
    }
    predictions = {
        candidate: all_predictions[candidate] for candidate in candidate_order
    }
    families = {"a": "lgb", "b": "xgb", "perfect_extra": "cat"}
    aligned = synthetic_aligned(
        predictions,
        actual=actual_values,
        targets=targets,
        folds=folds,
        families=families,
    )
    if include_perfect_extra and "perfect_extra" not in aligned:
        aligned["perfect_extra"] = synthetic_aligned(
            {"perfect_extra": all_predictions["perfect_extra"]},
            actual=actual_values,
            targets=targets,
            folds=folds,
            families=families,
        )["perfect_extra"]
    return aligned


def valid_target_results(
    aligned: dict[str, pd.DataFrame],
    candidates: tuple[str, ...] = ("a", "b"),
    weights: tuple[float, ...] = (0.60, 0.40),
) -> dict[str, pd.DataFrame]:
    results: dict[str, pd.DataFrame] = {}
    for target in TARGET_COLS:
        evaluated = evaluate_target_weight(target, aligned, candidates, weights)
        results[target] = pd.DataFrame(
            [{**evaluated, "rank": 1, "eligible": True, "source": "coarse"}]
        )
    return results


def minimal_submission_frames() -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    sample = pd.DataFrame(
        {
            "forecast_id": [1],
            "forecast_kst_dtm": ["2025-01-01 01:00:00"],
            **{target: [0.0] for target in TARGET_COLS},
        }
    )
    submissions = {
        "a": sample.assign(**{target: 1_000.0 for target in TARGET_COLS}),
        "b": sample.assign(**{target: 2_000.0 for target in TARGET_COLS}),
    }
    return sample, submissions


def boundary_aligned(boundary: float) -> tuple[dict[str, pd.DataFrame], np.ndarray]:
    actual: list[float] = []
    expected: list[float] = []
    targets: list[str] = []
    folds: list[str] = []
    predictions: dict[str, list[float]] = {"a": [], "b": []}
    for target in TARGET_COLS:
        capacity = CAPACITY_KWH[target]
        target_actual = capacity * 0.50
        target_prediction = target_actual + capacity * boundary
        delta = 3e-5 if capacity == 21_600.0 else 3e-11
        for fold_index in range(3):
            actual.append(target_actual)
            expected.append(target_prediction)
            targets.append(target)
            folds.append(f"F{fold_index + 1}")
            predictions["a"].append(target_prediction - delta)
            predictions["b"].append(target_prediction + 1.5 * delta)
    return (
        synthetic_aligned(
            predictions,
            actual=actual,
            targets=targets,
            folds=folds,
            families={"a": "lgb", "b": "xgb"},
        ),
        np.asarray(expected, dtype=float),
    )


def capacity_edge_aligned() -> dict[str, pd.DataFrame]:
    actual: list[float] = []
    targets: list[str] = []
    folds: list[str] = []
    predictions: dict[str, list[float]] = {"a": [], "b": [], "c": []}
    for target in TARGET_COLS:
        capacity = CAPACITY_KWH[target]
        for fold_index in range(3):
            actual.append(capacity * 0.94)
            targets.append(target)
            folds.append(f"F{fold_index + 1}")
            predictions["a"].append(0.0)
            predictions["b"].append(capacity)
            predictions["c"].append(capacity)
    return synthetic_aligned(
        predictions,
        actual=actual,
        targets=targets,
        folds=folds,
        families={"a": "lgb", "b": "xgb", "c": "cat"},
    )


def test_enumerate_simplex_uses_exact_integer_units_for_point_10_and_point_05() -> None:
    coarse = enumerate_simplex(2, step=0.10)
    refined = enumerate_simplex(2, step=0.05)

    assert coarse.shape == (11, 2)
    assert refined.shape == (21, 2)
    assert [tuple(row) for row in coarse] == [
        (unit / 10, (10 - unit) / 10) for unit in range(11)
    ]
    assert [tuple(row) for row in refined] == [
        (unit / 20, (20 - unit) / 20) for unit in range(21)
    ]
    np.testing.assert_array_equal(coarse.sum(axis=1), np.ones(len(coarse)))
    np.testing.assert_array_equal(refined.sum(axis=1), np.ones(len(refined)))


@pytest.mark.parametrize(
    ("weight", "families", "expected"),
    [
        ([0.70, 0.30], ["lgb", "xgb"], True),
        ([0.70 + 4e-9, 0.30 - 4e-9], ["lgb", "xgb"], False),
        ([0.60, 0.25, 0.15], ["lgb", "lgb", "xgb"], True),
        ([0.20, 0.65, 0.15], ["lgb", "lgb", "xgb"], True),
        ([0.20, 0.650000004, 0.149999996], ["lgb", "lgb", "xgb"], False),
        ([0.60, 0.30, 0.10], ["lgb", "lgb", "xgb"], False),
        ([0.20] * 5, ["a", "b", "c", "d", "e"], True),
        ([1 / 6] * 6, ["a", "b", "c", "d", "e", "f"], False),
        (
            [0.20, 0.20, 0.20, 0.20, 0.20 - 1e-12, 1e-12],
            ["a", "b", "c", "d", "e", "f"],
            False,
        ),
        ([0.60, 0.39], ["a", "b"], False),
        ([0.60, 0.400000004], ["a", "b"], True),
        ([-0.01, 0.31, 0.70], ["a", "b", "c"], False),
    ],
)
def test_weight_passes_constraints_enforces_sum_candidate_family_and_support_caps(
    weight: list[float],
    families: list[str],
    expected: bool,
) -> None:
    assert weight_passes_constraints(weight, families) is expected


def test_evaluate_target_weight_uses_official_fold_scores() -> None:
    target = "kpx_group_3"
    actual = np.full(6, 10_500.0)
    aligned = synthetic_aligned(
        {
            "a": actual + np.array([100, 300, 200, 400, 300, 500]),
            "b": actual + np.array([500, 300, 400, 200, 100, 300]),
        },
        actual=actual,
        targets=[target] * 6,
        folds=["F1", "F1", "F2", "F2", "F3", "F3"],
        families={"a": "lgb", "b": "xgb"},
    )

    result = evaluate_target_weight(target, aligned, ["a", "b"], [0.60, 0.40])

    prediction = 0.60 * aligned["a"]["prediction"] + 0.40 * aligned["b"]["prediction"]
    expected_scores = []
    for fold in ["F1", "F2", "F3"]:
        mask = aligned["a"]["fold_id"].eq(fold)
        expected_scores.append(
            official_group_metrics(target, actual[mask], prediction[mask].to_numpy())[
                "official_score"
            ]
        )
    np.testing.assert_allclose(result["fold_scores"], expected_scores)
    assert result["mean_score"] == pytest.approx(np.mean(expected_scores))
    assert result["score_std"] == pytest.approx(np.std(expected_scores))
    assert result["robust_score"] == pytest.approx(
        np.mean(expected_scores) - 0.3 * np.std(expected_scores)
    )
    assert result["objective"] == result["robust_score"]
    assert result["support"] == 2


@pytest.mark.parametrize("boundary", [0.06, 0.08])
def test_coarse_and_refine_search_call_the_shared_official_metric_at_boundaries(
    monkeypatch: pytest.MonkeyPatch,
    boundary: float,
) -> None:
    target = "kpx_group_1"
    capacity = CAPACITY_KWH[target]
    actual = np.full(6, capacity * 0.50)
    aligned = synthetic_aligned(
        {
            "a": actual + capacity * boundary,
            "b": actual + capacity * boundary,
        },
        actual=actual,
        targets=[target] * 6,
        folds=["F1", "F1", "F2", "F2", "F3", "F3"],
        families={"a": "lgb", "b": "xgb"},
    )
    calls: list[tuple[str, np.ndarray, np.ndarray]] = []
    shared_metric = official_group_metrics

    def spy(target_name: str, actual_values: np.ndarray, forecast: np.ndarray) -> dict:
        calls.append((target_name, actual_values.copy(), forecast.copy()))
        return shared_metric(target_name, actual_values, forecast)

    monkeypatch.setattr(optimizer, "official_group_metrics", spy)

    coarse = coarse_target_search(target, aligned, ["a", "b"])

    assert len(calls) == len(coarse) * 3
    for row in coarse.to_dict(orient="records"):
        expected = []
        for fold_id in row["fold_ids"]:
            mask = aligned["a"]["fold_id"].eq(fold_id)
            metrics = shared_metric(
                target,
                aligned["a"].loc[mask, "actual"].to_numpy(dtype=float),
                aligned["a"].loc[mask, "prediction"].to_numpy(dtype=float),
            )
            assert metrics["official_ficr"] == (1.0 if boundary == 0.06 else 0.75)
            expected.append(metrics["official_score"])
        assert row["fold_scores"] == tuple(expected)

    calls.clear()
    refine_target_search(target, aligned, coarse, ["a", "b"])
    assert calls
    assert all(call[0] == target for call in calls)


def test_search_rules_reject_non_frozen_grid_or_retention_values() -> None:
    target = "kpx_group_1"
    actual = np.full(6, 10_800.0)
    aligned = synthetic_aligned(
        {"a": actual + 100.0, "b": actual + 200.0},
        actual=actual,
        targets=[target] * 6,
        folds=["F1", "F1", "F2", "F2", "F3", "F3"],
        families={"a": "lgb", "b": "xgb"},
    )
    coarse = coarse_target_search(target, aligned, ["a", "b"])

    with pytest.raises(ValueError, match="frozen.*0.10"):
        coarse_target_search(target, aligned, ["a", "b"], step=0.20)
    with pytest.raises(ValueError, match="frozen.*10"):
        coarse_target_search(target, aligned, ["a", "b"], top_k=5)
    with pytest.raises(ValueError, match="frozen.*0.05"):
        refine_target_search(target, aligned, coarse, ["a", "b"], step=0.10)
    with pytest.raises(ValueError, match="frozen.*10"):
        refine_target_search(target, aligned, coarse, ["a", "b"], top_k=5)


def test_coarse_target_search_keeps_deterministic_top_10_with_lexicographic_ties() -> (
    None
):
    target = "kpx_group_1"
    actual = np.full(6, 10_800.0)
    common_prediction = actual + 400.0
    aligned = synthetic_aligned(
        {"a": common_prediction, "b": common_prediction, "c": common_prediction},
        actual=actual,
        targets=[target] * 6,
        folds=["F1", "F1", "F2", "F2", "F3", "F3"],
        families={"a": "lgb", "b": "cat", "c": "xgb"},
    )

    first = coarse_target_search(target, aligned, ["a", "b", "c"])
    second = coarse_target_search(target, aligned, ["a", "b", "c"])

    pd.testing.assert_frame_equal(first, second)
    assert len(first) == 10
    assert first["rank"].tolist() == list(range(1, 11))
    assert first["support"].eq(2).all()
    expected = sorted(
        tuple(row)
        for row in enumerate_simplex(3, step=0.10)
        if weight_passes_constraints(row, ["lgb", "cat", "xgb"])
        and np.count_nonzero(row) == 2
    )[:10]
    assert first["weights"].tolist() == expected


def test_refine_target_search_tracks_parent_and_adopts_only_two_fold_improvements() -> (
    None
):
    target = "kpx_group_1"
    actual = np.full(6, 10_800.0)
    a_residual = np.array([400, 400, 400, 400, 1_000, 1_000], dtype=float)
    b_residual = np.array([1_000, 1_000, 1_000, 1_000, 400, 400], dtype=float)
    aligned = synthetic_aligned(
        {"a": actual + a_residual, "b": actual + b_residual},
        actual=actual,
        targets=[target] * 6,
        folds=["F1", "F1", "F2", "F2", "F3", "F3"],
        families={"a": "lgb", "b": "xgb"},
    )
    parent = evaluate_target_weight(target, aligned, ["a", "b"], [0.50, 0.50])
    coarse = pd.DataFrame([{**parent, "rank": 1, "source": "coarse"}])

    refined = refine_target_search(target, aligned, coarse, ["a", "b"])

    improved = refined[
        refined["weights"].map(lambda value: value == (0.55, 0.45))
    ].iloc[0]
    assert improved["source"] == "refined"
    assert improved["parent_rank"] == 1
    assert improved["parent_weights"] == (0.50, 0.50)
    assert improved["improved_folds"] == 2
    assert bool(improved["eligible"])
    assert (0.45, 0.55) not in refined["weights"].tolist()
    assert (0.50, 0.50) in refined["weights"].tolist()


def test_refine_counts_tiny_strict_positive_deltas_without_tolerance() -> None:
    target = "kpx_group_1"
    actual = np.full(6, 10_800.0)
    tiny_candidate_gap = 4e-7
    a_residual = np.full(6, 400.0)
    b_residual = np.asarray(
        [400.0 + tiny_candidate_gap] * 4 + [400.0, 400.0], dtype=float
    )
    aligned = synthetic_aligned(
        {"a": actual + a_residual, "b": actual + b_residual},
        actual=actual,
        targets=[target] * 6,
        folds=["F1", "F1", "F2", "F2", "F3", "F3"],
        families={"a": "lgb", "b": "xgb"},
    )
    parent = evaluate_target_weight(target, aligned, ["a", "b"], [0.50, 0.50])
    shifted = evaluate_target_weight(target, aligned, ["a", "b"], [0.55, 0.45])
    deltas = np.asarray(shifted["fold_scores"]) - np.asarray(parent["fold_scores"])
    assert 0.0 < deltas[0] < 1e-12
    assert 0.0 < deltas[1] < 1e-12
    assert deltas[2] == 0.0
    reversed_shift = evaluate_target_weight(target, aligned, ["a", "b"], [0.45, 0.55])
    reversed_deltas = np.asarray(reversed_shift["fold_scores"]) - np.asarray(
        parent["fold_scores"]
    )
    assert -1e-12 < reversed_deltas[0] < 0.0
    assert -1e-12 < reversed_deltas[1] < 0.0
    assert reversed_deltas[2] == 0.0
    coarse = pd.DataFrame([{**parent, "rank": 1, "source": "coarse"}])

    refined = refine_target_search(target, aligned, coarse, ["a", "b"])

    tiny_improvement = refined[
        refined["weights"].map(lambda value: value == (0.55, 0.45))
    ].iloc[0]
    assert tiny_improvement["improved_folds"] == 2
    assert (0.45, 0.55) not in refined["weights"].tolist()


def test_ranking_preserves_a_real_four_e_minus_13_objective_difference() -> None:
    target = "kpx_group_1"
    actual = np.full(6, 10_800.0)
    aligned = synthetic_aligned(
        {
            "a": actual + 400.0,
            "b": actual + 400.0 + 2e-7,
        },
        actual=actual,
        targets=[target] * 6,
        folds=["F1", "F1", "F2", "F2", "F3", "F3"],
        families={"a": "lgb", "b": "xgb"},
    )

    coarse = coarse_target_search(target, aligned, ["a", "b"])

    best = coarse.iloc[0]
    next_best = coarse.iloc[1]
    difference = float(best["objective"] - next_best["objective"])
    assert best["weights"] == (0.70, 0.30)
    assert 4e-13 < difference < 5e-13


def test_choose_global_target_weights_applies_exact_nine_fold_objective_and_worst_penalty() -> (
    None
):
    candidates = ("a", "b")
    aligned = three_target_aligned()
    target_results = valid_target_results(aligned, candidates)

    result = choose_global_target_weights(target_results, aligned, candidates)

    nine_scores = np.asarray(
        [
            score
            for target in TARGET_COLS
            for score in target_results[target].iloc[0]["fold_scores"]
        ]
    )
    target_robust = {
        target: float(target_results[target].iloc[0]["robust_score"])
        for target in TARGET_COLS
    }
    atomic_best = {
        target: max(
            evaluate_target_weight(target, aligned, candidates, weight)["robust_score"]
            for weight in ((1.0, 0.0), (0.0, 1.0))
        )
        for target in TARGET_COLS
    }
    worst_drop = max(
        atomic_best[target] - target_robust[target] for target in TARGET_COLS
    )
    expected_robust = float(nine_scores.mean() - 0.3 * nine_scores.std())
    assert result["fold_scores"] == tuple(nine_scores)
    assert result["robust_score"] == pytest.approx(expected_robust)
    assert result["worst_target_drop"] == pytest.approx(worst_drop)
    assert result["objective"] == pytest.approx(expected_robust - 0.1 * worst_drop)
    assert result["target_weights"] == {target: (0.60, 0.40) for target in TARGET_COLS}


def test_global_selection_infers_result_candidate_order_ignores_non_pool_atomic_and_builds() -> (
    None
):
    base = three_target_aligned(candidate_order=("b", "a"), include_perfect_extra=True)
    target_results = valid_target_results(base, ("a", "b"))

    selected = choose_global_target_weights(target_results, base)
    oof, fold_metrics, validation_metrics = build_ensemble_oof(
        base,
        selected["target_weights"],
        selected["candidates"],
    )

    assert selected["candidates"] == ("a", "b")
    assert all(value < 1.0 for value in selected["best_atomic_robust_scores"].values())
    assert len(oof) == len(base["a"])
    assert len(fold_metrics) == 9
    assert validation_metrics["target"].tolist() == TARGET_COLS


@pytest.mark.parametrize(
    "fold_ids",
    [
        ("F1", "F2"),
        ("wrong-1", "wrong-2", "wrong-3"),
        ("F1", "F2", "F3", "F4"),
    ],
)
def test_global_selection_rejects_non_exact_three_aligned_folds(
    fold_ids: tuple[str, ...],
) -> None:
    aligned = three_target_aligned()
    target_results = valid_target_results(aligned)
    row = target_results[TARGET_COLS[0]].iloc[0].copy()
    row["fold_ids"] = fold_ids
    row["fold_scores"] = tuple([row["fold_scores"][0]] * len(fold_ids))
    target_results[TARGET_COLS[0]] = pd.DataFrame([row])

    with pytest.raises(ValueError, match="exact aligned fold IDs"):
        choose_global_target_weights(target_results, aligned)


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ("target", "target identity"),
        ("candidates", "candidate order"),
        ("weight_length", "weight length"),
        ("constraints", "constraints"),
        ("scores", "fold scores"),
        ("summary", "score summary"),
        ("non_finite", "finite"),
    ],
)
def test_global_selection_rejects_incompatible_result_rows(
    mutation: str,
    message: str,
) -> None:
    aligned = three_target_aligned()
    target_results = valid_target_results(aligned)
    target = TARGET_COLS[0]
    row = target_results[target].iloc[0].copy()
    if mutation == "target":
        row["target"] = TARGET_COLS[1]
    elif mutation == "candidates":
        row["candidates"] = ("b", "a")
    elif mutation == "weight_length":
        row["weights"] = (1.0,)
    elif mutation == "constraints":
        row["weights"] = (0.80, 0.20)
    elif mutation == "scores":
        row["fold_scores"] = tuple(score + 1e-6 for score in row["fold_scores"])
    elif mutation == "summary":
        row["robust_score"] += 1e-6
    else:
        row["mean_score"] = np.nan
    target_results[target] = pd.DataFrame([row])

    with pytest.raises(ValueError, match=message):
        choose_global_target_weights(
            target_results,
            aligned,
            ("a", "b") if mutation == "candidates" else None,
        )


def test_global_and_local_exact_ties_use_the_same_lexicographic_weight_order() -> None:
    aligned = three_target_aligned(identical=True)
    target_results: dict[str, pd.DataFrame] = {}
    for target in TARGET_COLS:
        rows = []
        for rank, weights in enumerate(((0.70, 0.30), (0.30, 0.70)), start=1):
            evaluated = evaluate_target_weight(target, aligned, ("a", "b"), weights)
            rows.append({**evaluated, "rank": rank, "eligible": True})
        target_results[target] = pd.DataFrame(rows)

    local = coarse_target_search(TARGET_COLS[0], aligned, ("a", "b"))
    global_result = choose_global_target_weights(target_results, aligned)

    assert local.iloc[0]["weights"] == (0.30, 0.70)
    assert global_result["target_weights"] == {
        target: (0.30, 0.70) for target in TARGET_COLS
    }


def test_build_ensemble_oof_preserves_exact_aligned_keys_and_builds_metric_frames() -> (
    None
):
    actual = [5_000.0, 6_000.0, 7_000.0, 8_000.0, 9_000.0, 10_500.0]
    targets = [
        "kpx_group_1",
        "kpx_group_1",
        "kpx_group_2",
        "kpx_group_2",
        "kpx_group_3",
        "kpx_group_3",
    ]
    folds = ["F1", "F2", "F1", "F2", "F1", "F2"]
    aligned = synthetic_aligned(
        {
            "a": np.asarray(actual) + 100.0,
            "b": np.asarray(actual) + 300.0,
        },
        actual=actual,
        targets=targets,
        folds=folds,
        families={"a": "lgb", "b": "xgb"},
    )
    target_weights = {
        "kpx_group_1": {"a": 0.70, "b": 0.30},
        "kpx_group_2": {"a": 0.60, "b": 0.40},
        "kpx_group_3": {"a": 0.50, "b": 0.50},
    }

    oof, fold_metrics, validation_metrics = build_ensemble_oof(aligned, target_weights)

    expected_keys = aligned["a"].loc[:, ["target", "fold_id", "forecast_kst_dtm"]]
    pd.testing.assert_frame_equal(oof.loc[:, expected_keys.columns], expected_keys)
    np.testing.assert_array_equal(oof["actual"], aligned["a"]["actual"])
    expected_offsets = np.array([160, 160, 180, 180, 200, 200], dtype=float)
    np.testing.assert_allclose(oof["prediction"], np.asarray(actual) + expected_offsets)
    assert len(fold_metrics) == 6
    assert set(["target", "fold_id", "official_score"]).issubset(fold_metrics.columns)
    assert validation_metrics["target"].tolist() == TARGET_COLS
    assert set(["fold_score_mean", "fold_score_std", "fold_score_robust"]).issubset(
        validation_metrics.columns
    )


@pytest.mark.parametrize("boundary", [0.06, 0.08])
def test_boundary_evaluation_global_selection_and_oof_use_identical_blending(
    boundary: float,
) -> None:
    aligned, expected_prediction = boundary_aligned(boundary)
    target_results: dict[str, pd.DataFrame] = {}
    evaluated_by_target: dict[str, dict] = {}
    for target in TARGET_COLS:
        evaluated = evaluate_target_weight(target, aligned, ("a", "b"), (0.60, 0.40))
        evaluated_by_target[target] = evaluated
        expected_ficr = 1.0 if boundary == 0.06 else 0.75
        for fold_score in evaluated["fold_scores"]:
            expected_score = 0.5 * (1.0 - boundary) + 0.5 * expected_ficr
            assert fold_score == expected_score
        target_results[target] = pd.DataFrame(
            [{**evaluated, "rank": 1, "eligible": True}]
        )

    selected = choose_global_target_weights(target_results, aligned)
    oof, fold_metrics, _ = build_ensemble_oof(
        aligned,
        selected["target_weights"],
        selected["candidates"],
    )

    np.testing.assert_array_equal(oof["prediction"], expected_prediction)
    for target in TARGET_COLS:
        selected_scores = selected["target_rows"][target]["fold_scores"]
        assert selected_scores == evaluated_by_target[target]["fold_scores"]
        built_scores = tuple(
            fold_metrics.loc[
                fold_metrics["target"].eq(target), "official_score"
            ].to_numpy(dtype=float)
        )
        assert built_scores == evaluated_by_target[target]["fold_scores"]


def test_capacity_edge_clips_after_blending_in_evaluation_batch_global_and_builders() -> (
    None
):
    aligned = capacity_edge_aligned()
    candidates = ("a", "b", "c")
    weights = (0.0, 0.55, 0.45)
    expected_score = official_group_metrics(
        "kpx_group_1",
        np.asarray([CAPACITY_KWH["kpx_group_1"] * 0.94]),
        np.asarray([CAPACITY_KWH["kpx_group_1"]]),
    )["official_score"]

    evaluated = evaluate_target_weight("kpx_group_1", aligned, candidates, weights)
    batch_row = optimizer._evaluate_target_weights(
        "kpx_group_1",
        aligned,
        candidates,
        np.asarray([weights]),
    )[0]

    assert evaluated["fold_scores"] == (expected_score,) * 3
    assert batch_row["fold_scores"] == evaluated["fold_scores"]

    target_results: dict[str, pd.DataFrame] = {}
    for target in TARGET_COLS:
        row = evaluate_target_weight(target, aligned, candidates, weights)
        target_results[target] = pd.DataFrame([{**row, "rank": 1, "eligible": True}])
    selected = choose_global_target_weights(target_results, aligned)
    oof, fold_metrics, _ = build_ensemble_oof(
        aligned,
        selected["target_weights"],
        selected["candidates"],
    )

    for target in TARGET_COLS:
        target_oof = oof[oof["target"].eq(target)]
        assert target_oof["prediction"].eq(CAPACITY_KWH[target]).all()
        built_scores = tuple(
            fold_metrics.loc[
                fold_metrics["target"].eq(target), "official_score"
            ].to_numpy(dtype=float)
        )
        assert built_scores == target_results[target].iloc[0]["fold_scores"]

    sample, submissions = minimal_submission_frames()
    submissions["c"] = sample.copy()
    for target in TARGET_COLS:
        submissions["a"][target] = 0.0
        submissions["b"][target] = CAPACITY_KWH[target]
        submissions["c"][target] = CAPACITY_KWH[target]
    submission = build_submission(
        submissions,
        {target: dict(zip(candidates, weights, strict=True)) for target in TARGET_COLS},
        sample,
        {"a": "lgb", "b": "xgb", "c": "cat"},
    )
    for target in TARGET_COLS:
        assert submission.loc[0, target] == CAPACITY_KWH[target]


@pytest.mark.parametrize("boundary", [0.06, 0.08])
def test_submission_uses_the_same_exact_boundary_blend(
    boundary: float,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sample, submissions = minimal_submission_frames()
    shared_blend = optimizer._blend_single_weight
    blend_calls: list[tuple[np.ndarray, np.ndarray]] = []

    def spy(predictions: np.ndarray, weight: np.ndarray) -> np.ndarray:
        blend_calls.append((predictions.copy(), weight.copy()))
        return shared_blend(predictions, weight)

    monkeypatch.setattr(optimizer, "_blend_single_weight", spy)
    delta = 5_404.720967743412
    expected: dict[str, float] = {}
    for target in TARGET_COLS:
        capacity = CAPACITY_KWH[target]
        wanted = capacity * 0.50 + capacity * boundary
        expected[target] = wanted
        submissions["a"][target] = wanted - delta
        submissions["b"][target] = wanted + 1.5 * delta
    weights = {target: {"a": 0.60, "b": 0.40} for target in TARGET_COLS}

    built = build_submission(
        submissions,
        weights,
        sample,
        {"a": "lgb", "b": "xgb"},
    )

    assert len(blend_calls) == len(TARGET_COLS)
    for target in TARGET_COLS:
        assert built.loc[0, target] == expected[target]


def test_build_submission_preserves_sample_keys_aligns_candidates_and_clips_capacities(
    tmp_path: Path,
) -> None:
    del tmp_path  # The builder is deliberately pure and performs no artifact writes.
    sample = pd.DataFrame(
        {
            "forecast_id": [101, 102, 103],
            "forecast_kst_dtm": [
                "2025-01-01 01:00:00",
                "2025-01-01 02:00:00",
                "2025-01-01 03:00:00",
            ],
            "kpx_group_1": [0.0, 0.0, 0.0],
            "kpx_group_2": [0.0, 0.0, 0.0],
            "kpx_group_3": [0.0, 0.0, 0.0],
        }
    )
    a = sample.copy()
    b = sample.iloc[::-1].reset_index(drop=True).copy()
    a.loc[:, TARGET_COLS] = [
        [-100.0, 22_000.0, 20_000.0],
        [10_000.0, 12_000.0, 22_000.0],
        [30_000.0, -50.0, 10_000.0],
    ]
    b.loc[:, TARGET_COLS] = [
        [20_000.0, 24_000.0, 24_000.0],
        [14_000.0, 16_000.0, 18_000.0],
        [1_000.0, 2_000.0, 3_000.0],
    ]
    weights = {
        "kpx_group_1": {"a": 0.70, "b": 0.30},
        "kpx_group_2": {"a": 0.40, "b": 0.60},
        "kpx_group_3": {"a": 0.50, "b": 0.50},
    }

    submission = build_submission(
        {"a": a, "b": b},
        weights,
        sample,
        {"a": "lgb", "b": "xgb"},
    )

    pd.testing.assert_frame_equal(
        submission.loc[:, ["forecast_id", "forecast_kst_dtm"]],
        sample.loc[:, ["forecast_id", "forecast_kst_dtm"]],
    )
    expected = pd.DataFrame(
        {
            "kpx_group_1": [230.0, 11_200.0, 27_000.0],
            "kpx_group_2": [10_000.0, 14_400.0, 14_380.0],
            "kpx_group_3": [11_500.0, 20_000.0, 17_000.0],
        }
    )
    for target in TARGET_COLS:
        expected[target] = expected[target].clip(0.0, CAPACITY_KWH[target])
    pd.testing.assert_frame_equal(submission.loc[:, TARGET_COLS], expected)
    assert np.isfinite(submission[TARGET_COLS].to_numpy(dtype=float)).all()


def test_build_submission_uses_authoritative_families_for_family_cap() -> None:
    sample, submissions = minimal_submission_frames()
    weights = {target: {"a": 0.50, "b": 0.50} for target in TARGET_COLS}

    with pytest.raises(ValueError, match="family.*constraints"):
        build_submission(
            submissions,
            weights,
            sample,
            {"a": "lightgbm", "b": "lightgbm"},
        )

    built = build_submission(
        submissions,
        weights,
        sample,
        {"a": "lightgbm", "b": "xgboost"},
    )
    assert built[TARGET_COLS].iloc[0].tolist() == [1_500.0, 1_500.0, 1_500.0]


@pytest.mark.parametrize(
    "candidate_families",
    [
        {"a": "lgb"},
        {"a": "lgb", "b": "xgb", "extra": "cat"},
        {"a": "lgb", "b": ""},
    ],
)
def test_build_submission_rejects_non_authoritative_family_mapping(
    candidate_families: dict[str, str],
) -> None:
    sample, submissions = minimal_submission_frames()
    weights = {target: {"a": 0.50, "b": 0.50} for target in TARGET_COLS}

    with pytest.raises(ValueError, match="candidate_families"):
        build_submission(submissions, weights, sample, candidate_families)


def conditional_aligned(
    *,
    tiny_gain: bool = False,
    one_fold_only: bool = False,
) -> dict[str, pd.DataFrame]:
    actual: list[float] = []
    targets: list[str] = []
    folds: list[str] = []
    a_predictions: list[float] = []
    b_predictions: list[float] = []
    for target in TARGET_COLS:
        capacity = CAPACITY_KWH[target]
        for fold_index in range(3):
            value = capacity * 0.50
            actual.append(value)
            targets.append(target)
            folds.append(f"F{fold_index + 1}")
            a_predictions.append(value + (1.0 if tiny_gain else 600.0))
            b_predictions.append(
                value
                if not one_fold_only or fold_index == 0
                else value + (1.0 if tiny_gain else 900.0)
            )
    return synthetic_aligned(
        {"a": a_predictions, "b": b_predictions},
        actual=actual,
        targets=targets,
        folds=folds,
        families={"a": "lgb", "b": "xgb"},
    )


def eligible_direction() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "condition": "expert_zone",
                "winner": "b",
                "loser": "a",
                "eligible": True,
                "reason": "eligible conditional expert direction",
            }
        ]
    )


def base_conditional_weights() -> dict[str, dict[str, float]]:
    return {target: {"a": 0.60, "b": 0.40} for target in TARGET_COLS}


def conditional_test_inputs() -> dict[str, object]:
    sample, submissions = minimal_submission_frames()
    for target in TARGET_COLS:
        submissions["a"][target] = 1_000.0
        submissions["b"][target] = 1_010.0
    return {
        "candidate_submissions": submissions,
        "sample_submission": sample,
        "test_condition_masks": {"expert_zone": pd.Series([True])},
    }


def test_conditional_gate_failure_is_verified_not_applied_and_byte_exact() -> None:
    aligned = conditional_aligned()
    masks = {"expert_zone": pd.Series(True, index=aligned["a"].index)}
    gate = eligible_direction().assign(eligible=False, reason="oracle gain below 0.005")
    base_oof = build_ensemble_oof(aligned, base_conditional_weights(), ("a", "b"))[0]

    result = evaluate_conditional_shifts(
        aligned,
        base_conditional_weights(),
        gate,
        masks,
    )

    assert result["status"] == "VERIFIED_NOT_APPLIED"
    assert result["decision"] == "NOT_APPLIED"
    assert result["selected_shift"] is None
    assert result["oof_predictions"].to_csv(index=False) == base_oof.to_csv(index=False)
    assert any(
        "oracle gain below 0.005" in item for item in result["rejection_reasons"]
    )


def test_conditional_evaluates_only_frozen_shifts_and_adopts_robust_direction() -> None:
    aligned = conditional_aligned()
    masks = {"expert_zone": pd.Series(True, index=aligned["a"].index)}

    result = evaluate_conditional_shifts(
        aligned,
        base_conditional_weights(),
        eligible_direction(),
        masks,
        **conditional_test_inputs(),
    )

    assert {row["shift"] for row in result["evaluations"]} == {0.05, 0.10, 0.15}
    assert max(row["shift"] for row in result["evaluations"]) == 0.15
    assert result["decision"] == "APPLIED"
    assert result["status"] == "APPLIED"
    assert result["selected_shift"] == 0.15
    assert result["robust_gain"] >= 0.0005
    assert result["improved_folds"] >= 2
    assert result["worst_target_drop"] <= 0.001
    shifted_oof = result["oof_predictions"]
    expected_residual = shifted_oof["prediction"] - shifted_oof["actual"]
    np.testing.assert_array_equal(shifted_oof["residual"], expected_residual)
    np.testing.assert_array_equal(shifted_oof["abs_error"], expected_residual.abs())


def test_conditional_rejects_non_robust_shift() -> None:
    aligned = conditional_aligned(tiny_gain=True)
    masks = {"expert_zone": pd.Series(True, index=aligned["a"].index)}

    result = evaluate_conditional_shifts(
        aligned,
        base_conditional_weights(),
        eligible_direction(),
        masks,
        **conditional_test_inputs(),
    )

    assert result["status"] == "VERIFIED_NOT_APPLIED"
    assert any(
        "robust gain below 0.0005" in item for item in result["rejection_reasons"]
    )


def test_conditional_rejects_shift_that_improves_only_one_fold() -> None:
    aligned = conditional_aligned(one_fold_only=True)
    masks = {
        "expert_zone": aligned["a"]["target"].eq("kpx_group_1").reset_index(drop=True)
    }

    result = evaluate_conditional_shifts(
        aligned,
        base_conditional_weights(),
        eligible_direction(),
        masks,
        **conditional_test_inputs(),
    )

    assert result["status"] == "VERIFIED_NOT_APPLIED"
    assert any(
        "fewer than two folds improved" in item
        for item in result["rejection_reasons"]
    )


def test_conditional_rejects_worst_target_drop_above_point_001() -> None:
    actual: list[float] = []
    targets: list[str] = []
    folds: list[str] = []
    a_predictions: list[float] = []
    b_predictions: list[float] = []
    for target in TARGET_COLS:
        capacity = CAPACITY_KWH[target]
        for fold_index in range(3):
            value = capacity * 0.50
            actual.append(value)
            targets.append(target)
            folds.append(f"F{fold_index + 1}")
            if target == "kpx_group_3":
                a_predictions.append(value)
                b_predictions.append(value + 1_000.0)
            else:
                a_predictions.append(value + 2_000.0)
                b_predictions.append(value)
    aligned = synthetic_aligned(
        {"a": a_predictions, "b": b_predictions},
        actual=actual,
        targets=targets,
        folds=folds,
        families={"a": "lgb", "b": "xgb"},
    )
    masks = {"expert_zone": pd.Series(True, index=aligned["a"].index)}

    result = evaluate_conditional_shifts(
        aligned,
        base_conditional_weights(),
        eligible_direction(),
        masks,
        **conditional_test_inputs(),
    )

    assert result["status"] == "VERIFIED_NOT_APPLIED"
    assert any(
        "worst target drop exceeds 0.001" in item
        for item in result["rejection_reasons"]
    )


def test_conditional_rejects_test_distribution_movement_above_five_percent() -> None:
    aligned = conditional_aligned()
    masks = {"expert_zone": pd.Series(True, index=aligned["a"].index)}
    sample, submissions = minimal_submission_frames()
    for target in TARGET_COLS:
        submissions["a"][target] = 0.0
        submissions["b"][target] = 20_000.0
    test_masks = {"expert_zone": pd.Series([True])}

    result = evaluate_conditional_shifts(
        aligned,
        base_conditional_weights(),
        eligible_direction(),
        masks,
        candidate_submissions=submissions,
        sample_submission=sample,
        test_condition_masks=test_masks,
    )

    assert result["status"] == "VERIFIED_NOT_APPLIED"
    assert result["decision"] == "NOT_APPLIED"
    assert any(
        "test total movement exceeds 5%" in item
        for item in result["rejection_reasons"]
    )


def test_conditional_eligible_direction_cannot_bypass_measured_test_movement() -> None:
    aligned = conditional_aligned()
    masks = {"expert_zone": pd.Series(True, index=aligned["a"].index)}

    with pytest.raises(ValueError, match="eligible.*measured test movement"):
        evaluate_conditional_shifts(
            aligned,
            base_conditional_weights(),
            eligible_direction(),
            masks,
        )


def test_test_condition_masks_allow_optional_nan_weather_values() -> None:
    sample = pd.DataFrame(
        {
            "forecast_id": [1, 2, 3],
            "forecast_kst_dtm": pd.date_range("2025-01-01 01:00:00", periods=3, freq="h"),
            **{target: [0.0, 0.0, 0.0] for target in TARGET_COLS},
        }
    )
    weather = pd.DataFrame(
        {
            "forecast_kst_dtm": sample["forecast_kst_dtm"],
            "gfs_ws100_mean": [4.0, 20.0, 7.0],
            "ldaps_ws50_mean": [np.nan, 19.0, np.nan],
            "forecast_disagreement_index": [np.nan, 0.2, 0.9],
        }
    )
    submissions = {
        candidate: sample.assign(
            **{target: [1_000.0, 1_000.0, 1_000.0] for target in TARGET_COLS}
        )
        for candidate in ("a", "b")
    }

    masks = optimizer._test_condition_masks(sample, weather, submissions)

    assert masks["group3_disagreement_top_decile"].tolist() == [False, False, True]
    assert masks["group3_low_wind_5"].tolist() == [False, False, False]
    assert masks["high_wind_risk_18"].tolist() == [False, True, False]


def test_prediction_spread_masks_are_target_specific_disjoint_top_deciles() -> None:
    rows = 100
    sample = pd.DataFrame(
        {
            "forecast_id": np.arange(rows),
            "forecast_kst_dtm": pd.date_range("2025-01-01", periods=rows, freq="h"),
            **{target: np.zeros(rows) for target in TARGET_COLS},
        }
    )
    weather = pd.DataFrame(
        {
            "forecast_kst_dtm": sample["forecast_kst_dtm"],
            "gfs_ws100_mean": np.full(rows, 10.0),
            "ldaps_ws50_mean": np.full(rows, 10.0),
            "forecast_disagreement_index": np.linspace(0.0, 1.0, rows),
        }
    )
    a = sample.copy()
    b = sample.copy()
    for target_index, target in enumerate(TARGET_COLS):
        a[target] = 1_000.0
        b[target] = 1_000.0
        start = target_index * 10
        b.loc[start : start + 9, target] = 5_000.0

    masks = optimizer._test_condition_masks(sample, weather, {"a": a, "b": b})
    spread = masks["prediction_spread_top_decile"]

    assert set(spread) == set(TARGET_COLS)
    assert all(int(mask.sum()) == 10 for mask in spread.values())
    assert int(pd.concat(spread, axis=1).any(axis=1).sum()) == 30
    assert not pd.concat(spread, axis=1).sum(axis=1).gt(1).any()


def test_conditional_target_masks_do_not_bleed_across_submission_columns() -> None:
    aligned = conditional_aligned()
    oof_masks = {"expert_zone": pd.Series(True, index=aligned["a"].index)}
    sample = pd.DataFrame(
        {
            "forecast_id": [1, 2, 3],
            "forecast_kst_dtm": pd.date_range("2025-01-01", periods=3, freq="h"),
            **{target: [0.0, 0.0, 0.0] for target in TARGET_COLS},
        }
    )
    submissions = {
        "a": sample.assign(**{target: 1_000.0 for target in TARGET_COLS}),
        "b": sample.assign(**{target: 1_010.0 for target in TARGET_COLS}),
    }
    target_masks = {
        target: pd.Series([index == target_index for index in range(3)])
        for target_index, target in enumerate(TARGET_COLS)
    }
    base = build_submission(
        submissions,
        base_conditional_weights(),
        sample,
        {"a": "lgb", "b": "xgb"},
        ("a", "b"),
    )

    result = evaluate_conditional_shifts(
        aligned,
        base_conditional_weights(),
        eligible_direction(),
        oof_masks,
        candidate_submissions=submissions,
        sample_submission=sample,
        test_condition_masks={"expert_zone": target_masks},
    )
    changed = result["submission"][TARGET_COLS].ne(base[TARGET_COLS])

    assert result["decision"] == "APPLIED"
    for target_index, target in enumerate(TARGET_COLS):
        assert changed[target].tolist() == [
            index == target_index for index in range(3)
        ]


def test_strict_json_rejects_nested_nonfinite_with_value_path(tmp_path: Path) -> None:
    payload = {"kept": None, "outer": [{"ok": 1.0}, {"bad": np.float64(np.nan)}]}

    with pytest.raises(ValueError, match=r"\$\.outer\[1\]\.bad"):
        optimizer._write_strict_json(tmp_path / "strict.json", payload)

    assert payload["kept"] is None


def test_candidate_policies_are_derived_from_composed_source_configs(
    tmp_path: Path,
) -> None:
    composed_dir = tmp_path / "composed_models"
    source_dir = tmp_path / "source_g1_models"
    composed_dir.mkdir()
    source_dir.mkdir()
    (composed_dir / "candidate_config.json").write_text(
        json.dumps(
            {
                "run_id": "composed",
                "family": "catboost",
                "selected_source_runs": {target: "source_g1" for target in TARGET_COLS},
                "source_artifacts": {
                    target: {"feature_schema_hash": f"schema-{target}"}
                    for target in TARGET_COLS
                },
            }
        ),
        encoding="utf-8",
    )
    (source_dir / "candidate_config.json").write_text(
        json.dumps(
            {
                "run_id": "source_g1",
                "candidate": {
                    "run_id": "source_g1",
                    "family": "catboost",
                    "objective": "MAE",
                    "feature_family": "spatial_full_hardened",
                    "policy": {"kind": "generation", "alpha": 2.25},
                },
            }
        ),
        encoding="utf-8",
    )

    policies = optimizer._candidate_policies_from_configs(
        tmp_path,
        ("composed",),
    )

    assert policies["composed"]["family"] == "catboost"
    assert policies["composed"]["objectives"] == {
        target: "MAE" for target in TARGET_COLS
    }
    assert policies["composed"]["feature_families"] == {
        target: "spatial_full_hardened" for target in TARGET_COLS
    }
    assert policies["composed"]["weight_policies"] == {
        target: {"kind": "generation", "alpha": 2.25}
        for target in TARGET_COLS
    }
    assert policies["composed"]["target_source_runs"] == {
        target: "source_g1" for target in TARGET_COLS
    }


def test_diagnostics_run_encodes_unavailable_table_cells_as_null(tmp_path: Path) -> None:
    run = write_diagnostics_run(
        {"residuals": pd.DataFrame([{"residual_pearson": np.nan}])},
        output_root=tmp_path,
    )

    artifact = tmp_path / run["artifacts"]["residuals"]
    metadata = run["diagnostic_tables"]["residuals"]
    assert "residuals" not in run["diagnostics"]
    assert metadata == {
        "artifact_path": "reports/analysis_runs/gbdt_v3_ensemble_diagnostics_residuals.csv",
        "row_count": 1,
        "columns": ["residual_pearson"],
        "sha256": hashlib.sha256(artifact.read_bytes()).hexdigest(),
    }
    assert pd.isna(pd.read_csv(artifact).loc[0, "residual_pearson"])
    saved = json.loads(
        (tmp_path / "reports/analysis_runs/gbdt_v3_ensemble_diagnostics.json").read_text(
            encoding="utf-8"
        )
    )
    assert "residuals" not in saved["diagnostics"]
    assert saved["diagnostic_tables"]["residuals"] == metadata


def test_diagnostics_run_keeps_full_csvs_but_only_small_json_previews(
    tmp_path: Path,
) -> None:
    condition_gate = pd.DataFrame(
        {
            "condition": [f"condition-{index}" for index in range(5_000)],
            "eligible": [index % 2 == 0 for index in range(5_000)],
            "fold_win_rates": [
                {"F1": 0.60} if index == 0 else np.nan for index in range(5_000)
            ],
        }
    )
    pair_win_loss = pd.DataFrame(
        {
            "candidate_a": ["a"] * 20_000,
            "candidate_b": ["b"] * 20_000,
            "delta": np.arange(20_000, dtype=float),
        }
    )
    pool_selection = pd.DataFrame(
        [{"candidate": "a", "family": "catboost", "selected": True}]
    )

    run = write_diagnostics_run(
        {
            "condition_gate": condition_gate,
            "pair_win_loss": pair_win_loss,
            "pool_selection": pool_selection,
        },
        output_root=tmp_path,
    )
    json_path = (
        tmp_path / "reports/analysis_runs/gbdt_v3_ensemble_diagnostics.json"
    )
    full_pair = pd.read_csv(tmp_path / run["artifacts"]["pair_win_loss"])

    assert len(full_pair) == 20_000
    assert len(run["diagnostics"]["condition_gate"]) == 200
    assert run["diagnostics"]["condition_gate"][0]["fold_win_rates"] == (
        "{'F1': 0.6}"
    )
    assert run["diagnostics"]["condition_gate"][1]["fold_win_rates"] is None
    assert run["diagnostics"]["pool_selection"] == [
        {"candidate": "a", "family": "catboost", "selected": True}
    ]
    assert "pair_win_loss" not in run["diagnostics"]
    assert run["summary"]["conditional_directions"] == 5_000
    assert run["diagnostic_tables"]["pair_win_loss"]["row_count"] == 20_000
    assert run["diagnostic_tables"]["pair_win_loss"]["columns"] == [
        "candidate_a",
        "candidate_b",
        "delta",
    ]
    assert json_path.stat().st_size < 100_000


def test_diagnostics_only_run_references_only_existing_artifacts(tmp_path: Path) -> None:
    run = write_diagnostics_run(
        {"condition_gate": eligible_direction()},
        output_root=tmp_path,
    )

    def report_paths(value: object):
        if isinstance(value, dict):
            for item in value.values():
                yield from report_paths(item)
        elif isinstance(value, list):
            for item in value:
                yield from report_paths(item)
        elif isinstance(value, str) and value.startswith("reports/"):
            yield value

    assert all((tmp_path / path).exists() for path in report_paths(run))


def strict_sample_submission() -> pd.DataFrame:
    timestamps = pd.date_range("2025-01-01 01:00:00", periods=8760, freq="h")
    return pd.DataFrame(
        {
            "forecast_id": np.arange(1, 8761),
            "forecast_kst_dtm": timestamps.strftime("%Y-%m-%d %H:%M:%S"),
            **{target: np.zeros(8760) for target in TARGET_COLS},
        }
    )


def test_validate_submission_enforces_exact_shape_keys_dates_finite_and_caps() -> None:
    sample = strict_sample_submission()
    submission = sample.copy()
    for target in TARGET_COLS:
        submission[target] = CAPACITY_KWH[target] * 0.50

    checks = validate_submission(submission, sample)
    assert checks["shape"] == [8760, 5]
    assert checks["date_start"] == "2025-01-01 01:00:00"
    assert checks["date_end"] == "2026-01-01 00:00:00"

    invalid_cases = {
        "keys": submission.iloc[::-1].reset_index(drop=True),
        "dates": submission.assign(forecast_kst_dtm="2025-01-01 01:00:00"),
        "finite": submission.assign(kpx_group_1=np.inf),
        "capacity": submission.assign(kpx_group_3=21_001.0),
    }
    for label, invalid in invalid_cases.items():
        with pytest.raises(ValueError, match=label):
            validate_submission(invalid, sample)


def frozen_oof_and_fold_metrics() -> tuple[pd.DataFrame, pd.DataFrame]:
    oof = pd.read_csv(
        ROOT / "open/gbdt_weighted_ensemble_v2_insight_models/oof_predictions.csv",
        encoding="utf-8-sig",
    )
    fold_rows = []
    for (target, fold_id), part in oof.groupby(["target", "fold_id"], sort=True):
        fold_rows.append(
            {
                "target": target,
                "fold_id": fold_id,
                **official_group_metrics(
                    target,
                    part["actual"].to_numpy(dtype=float),
                    part["prediction"].to_numpy(dtype=float),
                ),
            }
        )
    return oof, pd.DataFrame(fold_rows)


def publication_frames() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    sample = strict_sample_submission()
    submission = sample.copy()
    for target in TARGET_COLS:
        submission[target] = CAPACITY_KWH[target] * 0.50
    oof, folds = frozen_oof_and_fold_metrics()
    return sample, submission, oof, folds


def publish_valid_artifacts(tmp_path: Path) -> pd.DataFrame:
    sample, submission, oof, fold_metrics = publication_frames()
    diagnostics = {
        "condition_gate": eligible_direction(),
        "pool_selection": pd.DataFrame(
            [{"candidate": "p_stopped", "selected": False, "reason": "power gate failed"}]
        ),
        "top_errors": pd.DataFrame({"value": [1]}),
        "ficr_segments": pd.DataFrame({"value": [1]}),
        "pair_win_loss": pd.DataFrame({"value": [1]}),
        "pair_diagnostics": pd.DataFrame({"value": [1]}),
        "oracle_summary": pd.DataFrame({"value": [1]}),
        "spread_diagnostics": pd.DataFrame({"value": [1]}),
    }
    write_diagnostics_run(diagnostics, output_root=tmp_path)
    write_final_outputs(
        submission,
        sample,
        base_conditional_weights(),
        {"a": "lgb", "b": "xgb"},
        oof,
        fold_metrics,
        {
            "candidates": ["a", "b"],
            "fold_schema": "rolling_3fold_v3_frozen",
            "oof_key_fingerprint": FROZEN_FINGERPRINT,
            "candidate_policies": {
                "a": {
                    "family": "lgb",
                    "objectives": {target: "regression_l1" for target in TARGET_COLS},
                    "feature_families": {target: "spatial_full" for target in TARGET_COLS},
                    "feature_schema_hashes": {target: f"hash-{target}" for target in TARGET_COLS},
                    "weight_policies": {target: {"kind": "generation", "alpha": 2.25} for target in TARGET_COLS},
                    "target_source_runs": {target: "a" for target in TARGET_COLS},
                },
                "b": {
                    "family": "xgb",
                    "objectives": {target: "reg:absoluteerror" for target in TARGET_COLS},
                    "feature_families": {target: "spatial_full" for target in TARGET_COLS},
                    "feature_schema_hashes": {target: f"hash-{target}" for target in TARGET_COLS},
                    "weight_policies": {target: {"kind": "generation", "alpha": 2.25} for target in TARGET_COLS},
                    "target_source_runs": {target: "b" for target in TARGET_COLS},
                },
            },
        },
        {
            "objective": 0.91,
            "objective_policy": "mean(fold official score) - 0.3*std - 0.1*worst-target penalty",
            "robust_score": 0.92,
            "v2_score_delta": 0.0012,
            "v2_test_total_delta": 0.02,
            "feature_policy": "frozen V3 candidate features",
            "weight_policy": "target-wise constrained 0.10/0.05 simplex",
            "stopped_reason": "Phase 2 power gate failed",
            "conditional_status": "VERIFIED_NOT_APPLIED",
            "conditional_reason": "robust gain below 0.0005",
        },
        output_root=tmp_path,
    )
    return sample


def test_publish_writes_strict_required_artifacts_and_korean_only_report(
    tmp_path: Path,
) -> None:
    sample = publish_valid_artifacts(tmp_path)
    diagnostics_run = json.loads(
        (tmp_path / "reports/analysis_runs/gbdt_v3_ensemble_diagnostics.json").read_text()
    )
    final_run = json.loads(
        (tmp_path / "reports/runs/gbdt_weighted_ensemble_v3.json").read_text()
    )

    assert diagnostics_run["run_id"] == "gbdt_v3_ensemble_diagnostics"
    assert final_run["run_id"] == "gbdt_weighted_ensemble_v3"
    assert len(final_run["monthly"]) >= 12
    assert len(final_run["hourly"]) == 24
    assert final_run["validation_deviation"]["available"] is True
    assert final_run["validation_deviation"]["monthly"]
    assert len(final_run["validation_deviation"]["hourly"]) == 24
    required = [
        "open/gbdt_weighted_ensemble_v3_submit.csv",
        "open/gbdt_weighted_ensemble_v3_models/ensemble_weights.csv",
        "open/gbdt_weighted_ensemble_v3_models/oof_predictions.csv",
        "open/gbdt_weighted_ensemble_v3_models/fold_metrics.csv",
        "open/gbdt_weighted_ensemble_v3_models/candidate_manifest.json",
        "reports/artifacts/gbdt_weighted_ensemble_v3/ensemble_weights.csv",
        "reports/artifacts/gbdt_weighted_ensemble_v3/oof_predictions.csv",
        "reports/artifacts/gbdt_weighted_ensemble_v3/fold_metrics.csv",
        "reports/artifacts/gbdt_weighted_ensemble_v3/candidate_manifest.json",
        "reports/gbdt_weighted_ensemble_v3_report_ko.md",
        "reports/analysis_runs/gbdt_v3_ensemble_diagnostics.json",
        "reports/runs/gbdt_weighted_ensemble_v3.json",
    ]
    assert all((tmp_path / path).exists() for path in required)
    assert list((tmp_path / "reports/analysis_runs").glob("gbdt_v3_ensemble_diagnostics_*.csv"))
    assert not (tmp_path / "reports/gbdt_weighted_ensemble_v3_report_en.md").exists()

    for path in tmp_path.rglob("*.json"):
        json.loads(
            path.read_text(encoding="utf-8"),
            parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)),
        )
    report = (tmp_path / "reports/gbdt_weighted_ensemble_v3_report_ko.md").read_text()
    assert report.index("Target별 weight") < report.index("## 요약")
    for phrase in (
        "family policy",
        "objective policy",
        "ensemble objective",
        "candidate policy a",
        "feature policy",
        "weight policy",
        "rolling_3fold_v3_frozen",
        "25382f80",
        "V2 score delta",
        "V2 test total delta",
        "p_stopped",
        "VERIFIED_NOT_APPLIED",
    ):
        assert phrase in report

    checks = validate_final_artifacts(tmp_path, sample)
    assert checks["submission"]["shape"] == [8760, 5]
    assert checks["json_files"] >= 3
    assert final_run["validation_metrics_path"].startswith("reports/artifacts/")
    assert final_run["validation_predictions_path"].startswith("reports/artifacts/")

    oof, _ = frozen_oof_and_fold_metrics()
    validation = {row["target"]: row for row in final_run["validation"]["targets"]}
    for target in TARGET_COLS:
        part = oof[oof["target"].astype(str).eq(target)]
        expected = official_group_metrics(
            target,
            part["actual"].to_numpy(dtype=float),
            part["prediction"].to_numpy(dtype=float),
        )
        observed = validation[target]
        assert observed["valid_rows"] == expected["rows"]
        for key in (
            "official_eval_rows", "mae", "rmse", "normalized_mae",
            "official_nmae", "official_one_minus_nmae", "official_ficr",
            "official_score",
        ):
            assert observed[key] == expected[key]


def test_validate_final_artifacts_rejects_deployed_artifact_drift(tmp_path: Path) -> None:
    sample = publish_valid_artifacts(tmp_path)
    deployed = (
        tmp_path
        / "reports/artifacts/gbdt_weighted_ensemble_v3/ensemble_weights.csv"
    )
    deployed.write_bytes(deployed.read_bytes() + b"\n")

    with pytest.raises(ValueError, match="deployed.*local"):
        validate_final_artifacts(tmp_path, sample)


def test_validate_final_artifacts_rejects_truncated_oof(tmp_path: Path) -> None:
    sample = publish_valid_artifacts(tmp_path)
    path = tmp_path / "open/gbdt_weighted_ensemble_v3_models/oof_predictions.csv"
    pd.read_csv(path, encoding="utf-8-sig").iloc[:-1].to_csv(
        path, index=False, encoding="utf-8-sig"
    )
    deployed = tmp_path / "reports/artifacts/gbdt_weighted_ensemble_v3/oof_predictions.csv"
    deployed.write_bytes(path.read_bytes())

    with pytest.raises(ValueError, match="48,265"):
        validate_final_artifacts(tmp_path, sample)


def test_validate_final_artifacts_rejects_oof_key_corruption(tmp_path: Path) -> None:
    sample = publish_valid_artifacts(tmp_path)
    path = tmp_path / "open/gbdt_weighted_ensemble_v3_models/oof_predictions.csv"
    oof = pd.read_csv(path, encoding="utf-8-sig")
    oof.loc[0, "forecast_kst_dtm"] = "2022-01-01 00:00:00"
    oof.to_csv(path, index=False, encoding="utf-8-sig")
    deployed = tmp_path / "reports/artifacts/gbdt_weighted_ensemble_v3/oof_predictions.csv"
    deployed.write_bytes(path.read_bytes())

    with pytest.raises(ValueError, match="fingerprint"):
        validate_final_artifacts(tmp_path, sample)


def test_validate_final_artifacts_rejects_fold_metric_corruption(tmp_path: Path) -> None:
    sample = publish_valid_artifacts(tmp_path)
    path = tmp_path / "open/gbdt_weighted_ensemble_v3_models/fold_metrics.csv"
    folds = pd.read_csv(path, encoding="utf-8-sig")
    folds.loc[0, "official_score"] += 0.01
    folds.to_csv(path, index=False, encoding="utf-8-sig")
    deployed = tmp_path / "reports/artifacts/gbdt_weighted_ensemble_v3/fold_metrics.csv"
    deployed.write_bytes(path.read_bytes())

    with pytest.raises(ValueError, match="official_score.*recomputed"):
        validate_final_artifacts(tmp_path, sample)


def test_validate_final_artifacts_rejects_cross_artifact_candidate_drift(
    tmp_path: Path,
) -> None:
    sample = publish_valid_artifacts(tmp_path)
    path = tmp_path / "open/gbdt_weighted_ensemble_v3_models/candidate_manifest.json"
    manifest = json.loads(path.read_text())
    manifest["candidate_families"]["a"] = "cat"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    deployed = tmp_path / "reports/artifacts/gbdt_weighted_ensemble_v3/candidate_manifest.json"
    deployed.write_bytes(path.read_bytes())

    with pytest.raises(ValueError, match="candidate families.*artifacts"):
        validate_final_artifacts(tmp_path, sample)


def test_validate_final_artifacts_rejects_diagnostics_csv_sha_mismatch(
    tmp_path: Path,
) -> None:
    sample = publish_valid_artifacts(tmp_path)
    path = (
        tmp_path
        / "reports/analysis_runs/gbdt_v3_ensemble_diagnostics_pair_win_loss.csv"
    )
    path.write_bytes(path.read_bytes() + b"\n")

    with pytest.raises(ValueError, match="diagnostics.*SHA-256"):
        validate_final_artifacts(tmp_path, sample)


@pytest.mark.parametrize(
    "mutation",
    (
        "empty_condition",
        "tampered_condition",
        "tampered_pool",
        "unexpected_preview",
    ),
)
def test_validate_final_artifacts_rejects_diagnostics_preview_drift(
    tmp_path: Path,
    mutation: str,
) -> None:
    sample = publish_valid_artifacts(tmp_path)
    path = tmp_path / "reports/analysis_runs/gbdt_v3_ensemble_diagnostics.json"
    run = json.loads(path.read_text(encoding="utf-8"))
    if mutation == "empty_condition":
        run["diagnostics"]["condition_gate"] = []
    elif mutation == "tampered_condition":
        run["diagnostics"]["condition_gate"][0]["winner"] = "tampered"
    elif mutation == "tampered_pool":
        run["diagnostics"]["pool_selection"][0]["candidate"] = "tampered"
    else:
        run["diagnostics"]["pair_win_loss"] = []
    path.write_text(json.dumps(run, ensure_ascii=False), encoding="utf-8")

    with pytest.raises(ValueError, match="diagnostics.*preview"):
        validate_final_artifacts(tmp_path, sample)


def v2_comparison_fixture(
    tmp_path: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    oof, folds = frozen_oof_and_fold_metrics()
    model_dir = tmp_path / "gbdt_weighted_ensemble_v2_insight_models"
    model_dir.mkdir(parents=True)
    oof.to_csv(model_dir / "oof_predictions.csv", index=False, encoding="utf-8-sig")
    folds.to_csv(model_dir / "fold_metrics.csv", index=False, encoding="utf-8-sig")
    sample = strict_sample_submission()
    submission = sample.copy()
    for target in TARGET_COLS:
        submission[target] = CAPACITY_KWH[target] * 0.50
    submission.to_csv(
        tmp_path / "gbdt_weighted_ensemble_v2_insight_submit.csv",
        index=False,
        encoding="utf-8-sig",
    )
    return oof, folds, submission, sample


def test_v2_comparison_revalidates_frozen_oof_folds_and_submission(
    tmp_path: Path,
) -> None:
    oof, folds, submission, sample = v2_comparison_fixture(tmp_path)

    result = optimizer._v2_comparison(
        tmp_path,
        oof,
        folds,
        submission,
        sample,
    )

    assert result["v2_score_delta"] == pytest.approx(0.0)
    assert result["v2_mean_score_delta"] == pytest.approx(0.0)
    assert result["v2_test_total_delta"] == pytest.approx(0.0)


@pytest.mark.parametrize(
    ("corruption", "message"),
    [
        ("truncate_oof", "48,265"),
        ("actual_mismatch", "actual values"),
        ("fold_score", "official_score.*recomputed"),
        ("submission_capacity", "capacity"),
    ],
)
def test_v2_comparison_rejects_corrupt_benchmark_artifacts(
    tmp_path: Path,
    corruption: str,
    message: str,
) -> None:
    final_oof, final_folds, final_submission, sample = v2_comparison_fixture(tmp_path)
    model_dir = tmp_path / "gbdt_weighted_ensemble_v2_insight_models"
    if corruption in {"truncate_oof", "actual_mismatch"}:
        path = model_dir / "oof_predictions.csv"
        v2_oof = pd.read_csv(path, encoding="utf-8-sig")
        if corruption == "truncate_oof":
            v2_oof = v2_oof.iloc[:-1]
        else:
            v2_oof.loc[0, "actual"] += 1.0
        v2_oof.to_csv(path, index=False, encoding="utf-8-sig")
    elif corruption == "fold_score":
        path = model_dir / "fold_metrics.csv"
        folds = pd.read_csv(path, encoding="utf-8-sig")
        folds.loc[0, "official_score"] += 0.01
        folds.to_csv(path, index=False, encoding="utf-8-sig")
    else:
        path = tmp_path / "gbdt_weighted_ensemble_v2_insight_submit.csv"
        submission = pd.read_csv(path, encoding="utf-8-sig")
        submission.loc[0, "kpx_group_1"] = CAPACITY_KWH["kpx_group_1"] + 1.0
        submission.to_csv(path, index=False, encoding="utf-8-sig")

    with pytest.raises(ValueError, match=message):
        optimizer._v2_comparison(
            tmp_path,
            final_oof,
            final_folds,
            final_submission,
            sample,
        )


def test_cli_accepts_only_diagnostics_ensemble_and_all() -> None:
    for mode in ("diagnostics", "ensemble", "all"):
        assert optimizer.parse_args(["--mode", mode]).mode == mode
    with pytest.raises(SystemExit):
        optimizer.parse_args(["--mode", "train"])
