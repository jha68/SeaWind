from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from train_gbdt_weighted_ensemble_v3 import (
    build_ensemble_oof,
    build_submission,
    choose_global_target_weights,
    coarse_target_search,
    enumerate_simplex,
    evaluate_target_weight,
    refine_target_search,
    weight_passes_constraints,
)
from validation_gbdt_v3 import CAPACITY_KWH, TARGET_COLS, official_group_metrics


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
        ([0.60, 0.30, 0.10], ["lgb", "lgb", "xgb"], False),
        ([0.20] * 5, ["a", "b", "c", "d", "e"], True),
        ([1 / 6] * 6, ["a", "b", "c", "d", "e", "f"], False),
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


def test_choose_global_target_weights_applies_exact_nine_fold_objective_and_worst_penalty() -> (
    None
):
    candidates = ["a", "b"]
    families = {"a": "lgb", "b": "xgb"}
    actual: list[float] = []
    targets: list[str] = []
    folds: list[str] = []
    predictions = {"a": [], "b": []}
    target_results: dict[str, pd.DataFrame] = {}
    selected_scores = {
        "kpx_group_1": (0.91, 0.89, 0.90),
        "kpx_group_2": (0.88, 0.90, 0.89),
        "kpx_group_3": (0.87, 0.86, 0.88),
    }
    for target_index, target in enumerate(TARGET_COLS):
        target_actual = CAPACITY_KWH[target] * 0.50
        for fold_index in range(3):
            actual.append(target_actual)
            targets.append(target)
            folds.append(f"F{fold_index + 1}")
            predictions["a"].append(target_actual)
            predictions["b"].append(target_actual + 100.0)
        scores = selected_scores[target]
        target_results[target] = pd.DataFrame(
            [
                {
                    "rank": 1,
                    "weights": (0.60, 0.40),
                    "fold_scores": scores,
                    "mean_score": float(np.mean(scores)),
                    "score_std": float(np.std(scores)),
                    "robust_score": float(np.mean(scores) - 0.3 * np.std(scores)),
                    "objective": float(np.mean(scores) - 0.3 * np.std(scores)),
                    "support": 2,
                    "eligible": True,
                }
            ]
        )
    aligned = synthetic_aligned(
        predictions,
        actual=actual,
        targets=targets,
        folds=folds,
        families=families,
    )

    result = choose_global_target_weights(target_results, aligned, candidates)

    nine_scores = np.asarray(
        [score for target in TARGET_COLS for score in selected_scores[target]]
    )
    target_robust = {
        target: np.mean(scores) - 0.3 * np.std(scores)
        for target, scores in selected_scores.items()
    }
    worst_drop = max(1.0 - value for value in target_robust.values())
    expected_robust = float(nine_scores.mean() - 0.3 * nine_scores.std())
    assert result["fold_scores"] == tuple(nine_scores)
    assert result["robust_score"] == pytest.approx(expected_robust)
    assert result["worst_target_drop"] == pytest.approx(worst_drop)
    assert result["objective"] == pytest.approx(expected_robust - 0.1 * worst_drop)
    assert result["target_weights"] == {target: (0.60, 0.40) for target in TARGET_COLS}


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

    submission = build_submission({"a": a, "b": b}, weights, sample)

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
