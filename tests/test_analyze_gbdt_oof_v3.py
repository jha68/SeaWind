from __future__ import annotations

import json
from dataclasses import FrozenInstanceError
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import analyze_gbdt_oof_v3 as oof_analysis
from analyze_gbdt_oof_v3 import (
    FROZEN_FOLD_SCHEMA_FINGERPRINT,
    FROZEN_OOF_KEY_FINGERPRINT,
    FROZEN_OOF_ROWS,
    CandidateArtifact,
    build_diagnostics_payload,
    candidate_fold_scores,
    candidate_registry,
    condition_masks,
    conditional_expert_gate,
    ficr_segment_summary,
    load_aligned_oof,
    official_top_errors,
    oracle_summary,
    pair_diagnostics,
    pair_win_loss,
    robust_score,
    select_ensemble_pool,
    spread_diagnostics,
)
from validation_gbdt_v3 import CAPACITY_KWH, FOLD_SCHEMA_VERSION, official_group_metrics, oof_key_fingerprint


EXPECTED_REGISTRY = [
    ("cat_group3_target_composed_v3", "catboost", "base"),
    ("xgb_group3_target_composed_v3", "xgboost", "base"),
    ("lgb_group3_target_composed_v3", "lightgbm", "base"),
    ("lgb_spatial_l1_mixed_a225_b025_v3", "lightgbm", "base"),
    ("lgb_highwind_l1_v2", "lightgbm", "diagnostic"),
    ("lgb_disagreement_l1_v2", "lightgbm", "diagnostic"),
    ("xgb_highwind_abs_v2", "xgboost", "diagnostic"),
    ("xgb_disagreement_abs_v2", "xgboost", "diagnostic"),
]


def frozen_oof() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "target": [
                "kpx_group_3",
                "kpx_group_1",
                "kpx_group_2",
                "kpx_group_1",
                "kpx_group_3",
                "kpx_group_2",
            ],
            "fold_id": ["G3-F1", "G12-F1", "G12-F1", "G12-F1", "G3-F1", "G12-F1"],
            "forecast_kst_dtm": [
                "2023-07-01 01:00:00",
                "2023-01-01 01:00:00",
                "2023-01-01 00:00:00",
                "2023-01-01 00:00:00",
                "2023-07-01 00:00:00",
                "2023-01-01 01:00:00",
            ],
            "actual": [3_000.0, 4_000.0, 5_000.0, 3_000.0, 2_500.0, 4_500.0],
            "prediction": [3_100.0, 3_900.0, 5_200.0, 3_200.0, 2_400.0, 4_400.0],
        }
    )


def synthetic_registry(frame: pd.DataFrame) -> tuple[CandidateArtifact, CandidateArtifact]:
    fingerprint = oof_key_fingerprint(frame)
    common = {
        "expected_oof_rows": len(frame),
        "expected_oof_key_fingerprint": fingerprint,
    }
    return (
        CandidateArtifact("z_candidate", "xgboost", "base", **common),
        CandidateArtifact("a_candidate", "lightgbm", "diagnostic", **common),
    )


def write_candidate(
    data_dir: Path,
    artifact: CandidateArtifact,
    frame: pd.DataFrame,
    *,
    config_updates: dict[str, object] | None = None,
) -> None:
    model_dir = data_dir / artifact.model_dir
    model_dir.mkdir(parents=True)
    config: dict[str, object] = {
        "run_id": artifact.candidate,
        "family": artifact.family,
        "fold_schema_version": FOLD_SCHEMA_VERSION,
        "fold_schema_fingerprint": FROZEN_FOLD_SCHEMA_FINGERPRINT,
        "oof_key_fingerprint": artifact.expected_oof_key_fingerprint,
    }
    config.update(config_updates or {})
    (model_dir / artifact.config_file).write_text(json.dumps(config), encoding="utf-8")
    frame.to_csv(model_dir / artifact.oof_file, index=False, encoding="utf-8-sig")


def write_artifacts(
    data_dir: Path,
    frames: tuple[pd.DataFrame, pd.DataFrame] | None = None,
) -> tuple[CandidateArtifact, CandidateArtifact]:
    base = frozen_oof()
    registry = synthetic_registry(base)
    frames = frames or (base, base.assign(prediction=base["prediction"] + 50.0))
    for artifact, frame in zip(registry, frames, strict=True):
        write_candidate(data_dir, artifact, frame)
    return registry


def diagnostic_aligned(
    *,
    actual: list[float] | np.ndarray,
    predictions: dict[str, list[float] | np.ndarray],
    folds: list[str] | np.ndarray | None = None,
    timestamps: pd.DatetimeIndex | list[pd.Timestamp] | None = None,
    targets: list[str] | np.ndarray | None = None,
    families: dict[str, str] | None = None,
) -> dict[str, pd.DataFrame]:
    actual_values = np.asarray(actual, dtype=float)
    row_count = len(actual_values)
    folds = np.asarray(folds if folds is not None else ["G3-F1"] * row_count, dtype=object)
    targets = np.asarray(targets if targets is not None else ["kpx_group_3"] * row_count, dtype=object)
    timestamps = pd.DatetimeIndex(
        timestamps if timestamps is not None else pd.date_range("2024-01-01", periods=row_count, freq="h")
    )
    families = families or {}

    aligned: dict[str, pd.DataFrame] = {}
    for candidate, prediction in predictions.items():
        prediction_values = np.asarray(prediction, dtype=float)
        capacities = pd.Series(targets).map(CAPACITY_KWH).to_numpy(dtype=float)
        residual = prediction_values - actual_values
        aligned[candidate] = pd.DataFrame(
            {
                "target": targets,
                "fold_id": folds,
                "forecast_kst_dtm": timestamps,
                "actual": actual_values,
                "prediction": prediction_values,
                "candidate": candidate,
                "family": families.get(candidate, candidate.split("_")[0]),
                "residual": residual,
                "abs_error": np.abs(residual),
                "error_rate": np.abs(residual) / capacities,
                "is_official_eval": actual_values >= capacities * 0.10,
            }
        )
    return aligned


def diagnostic_weather(aligned: dict[str, pd.DataFrame]) -> pd.DataFrame:
    timestamps = next(iter(aligned.values()))["forecast_kst_dtm"].reset_index(drop=True)
    rows = len(timestamps)
    return pd.DataFrame(
        {
            "forecast_kst_dtm": timestamps,
            "gfs_ws100_mean": np.linspace(2.0, 20.0, rows),
            "ldaps_ws50_mean": np.linspace(3.0, 19.0, rows),
            "forecast_disagreement_index": np.arange(rows, dtype=float),
        }
    )


def test_candidate_registry_is_deterministic_and_exactly_frozen() -> None:
    first = candidate_registry()
    second = candidate_registry()

    assert first == second
    assert [(item.candidate, item.family, item.role) for item in first] == EXPECTED_REGISTRY
    assert all(item.expected_oof_rows == FROZEN_OOF_ROWS == 48_265 for item in first)
    assert all(
        item.expected_oof_key_fingerprint
        == FROZEN_OOF_KEY_FINGERPRINT
        == "25382f80b81c835dbfedf4713ce8375014cc9598d4cc74159db2d42c18dce100"
        for item in first
    )
    with pytest.raises(FrozenInstanceError):
        first[0].family = "changed"  # type: ignore[misc]


def test_load_aligned_oof_accepts_exact_frozen_schema_and_registry_order(tmp_path: Path) -> None:
    registry = write_artifacts(tmp_path)

    aligned = load_aligned_oof(registry, tmp_path)

    assert list(aligned) == ["z_candidate", "a_candidate"]
    expected_columns = {
        "candidate",
        "family",
        "target",
        "fold_id",
        "forecast_kst_dtm",
        "prediction",
        "actual",
        "residual",
        "abs_error",
        "error_rate",
        "is_official_eval",
    }
    expected_keys = frozen_oof().loc[:, ["target", "fold_id", "forecast_kst_dtm"]].copy()
    expected_keys["forecast_kst_dtm"] = pd.to_datetime(expected_keys["forecast_kst_dtm"])
    expected_keys = expected_keys.sort_values(["target", "fold_id", "forecast_kst_dtm"]).reset_index(drop=True)
    for artifact in registry:
        frame = aligned[artifact.candidate]
        assert expected_columns.issubset(frame.columns)
        pd.testing.assert_frame_equal(
            frame.loc[:, ["target", "fold_id", "forecast_kst_dtm"]],
            expected_keys,
        )
        assert frame["candidate"].eq(artifact.candidate).all()
        assert frame["family"].eq(artifact.family).all()
        np.testing.assert_allclose(frame["residual"], frame["prediction"] - frame["actual"])
        np.testing.assert_allclose(frame["abs_error"], frame["residual"].abs())
        assert frame["is_official_eval"].all()


@pytest.mark.parametrize("mutation", ["missing", "duplicate"])
def test_load_aligned_oof_rejects_missing_or_duplicate_keys(tmp_path: Path, mutation: str) -> None:
    base = frozen_oof()
    registry = synthetic_registry(base)
    bad = base.iloc[:-1].copy() if mutation == "missing" else pd.concat([base, base.iloc[[0]]], ignore_index=True)
    write_candidate(tmp_path, registry[0], bad)
    write_candidate(tmp_path, registry[1], base)

    match = "OOF key fingerprint mismatch" if mutation == "missing" else "duplicate OOF keys"
    with pytest.raises(ValueError, match=match):
        load_aligned_oof(registry, tmp_path)


def test_load_aligned_oof_rejects_actual_mismatch(tmp_path: Path) -> None:
    base = frozen_oof()
    changed = base.copy()
    changed.loc[0, "actual"] += 1.0
    registry = write_artifacts(tmp_path, (base, changed))

    with pytest.raises(ValueError, match="actual values do not match"):
        load_aligned_oof(registry, tmp_path)


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_load_aligned_oof_rejects_non_finite_predictions(tmp_path: Path, value: float) -> None:
    base = frozen_oof()
    bad = base.copy()
    bad.loc[0, "prediction"] = value
    registry = write_artifacts(tmp_path, (base, bad))

    with pytest.raises(ValueError, match="finite predictions"):
        load_aligned_oof(registry, tmp_path)


@pytest.mark.parametrize(
    ("updates", "message"),
    [
        ({"run_id": "wrong"}, "run identity mismatch"),
        ({"family": "wrong"}, "family identity mismatch"),
        ({"fold_schema_version": "wrong"}, "fold schema version mismatch"),
        ({"fold_schema_fingerprint": "wrong"}, "fold schema fingerprint mismatch"),
        ({"oof_key_fingerprint": "wrong"}, "configured OOF fingerprint mismatch"),
    ],
)
def test_load_aligned_oof_rejects_wrong_fingerprint_or_config_identity(
    tmp_path: Path,
    updates: dict[str, object],
    message: str,
) -> None:
    base = frozen_oof()
    registry = synthetic_registry(base)
    write_candidate(tmp_path, registry[0], base, config_updates=updates)
    write_candidate(tmp_path, registry[1], base)

    with pytest.raises(ValueError, match=message):
        load_aligned_oof(registry, tmp_path)


def test_load_aligned_oof_rejects_non_finite_json_constants(tmp_path: Path) -> None:
    base = frozen_oof()
    registry = synthetic_registry(base)
    write_candidate(tmp_path, registry[0], base)
    config_path = tmp_path / registry[0].model_dir / registry[0].config_file
    config_path.write_text(config_path.read_text(encoding="utf-8")[:-1] + ', "bad": NaN}', encoding="utf-8")
    write_candidate(tmp_path, registry[1], base)

    with pytest.raises(ValueError, match="non-finite JSON constant"):
        load_aligned_oof(registry, tmp_path)


@pytest.mark.parametrize(
    ("target", "prediction", "message"),
    [
        ("kpx_group_1", -0.01, "outside capacity bounds"),
        ("kpx_group_3", 21_000.01, "outside capacity bounds"),
    ],
)
def test_load_aligned_oof_rejects_predictions_outside_capacity(
    tmp_path: Path,
    target: str,
    prediction: float,
    message: str,
) -> None:
    base = frozen_oof()
    bad = base.copy()
    bad.loc[bad["target"].eq(target).idxmax(), "prediction"] = prediction
    registry = write_artifacts(tmp_path, (base, bad))

    with pytest.raises(ValueError, match=message):
        load_aligned_oof(registry, tmp_path)


def test_candidate_fold_scores_use_official_metrics_and_robust_score(tmp_path: Path) -> None:
    registry = write_artifacts(tmp_path)
    aligned = load_aligned_oof(registry, tmp_path)

    scores = candidate_fold_scores(aligned)

    assert list(scores[["candidate", "target", "fold_id"]].itertuples(index=False, name=None)) == [
        (candidate, target, fold_id)
        for candidate in ("a_candidate", "z_candidate")
        for target, fold_id in (
            ("kpx_group_1", "G12-F1"),
            ("kpx_group_2", "G12-F1"),
            ("kpx_group_3", "G3-F1"),
        )
    ]
    assert {
        "rows",
        "official_eval_rows",
        "mae",
        "rmse",
        "normalized_mae",
        "official_nmae",
        "official_one_minus_nmae",
        "official_ficr",
        "official_score",
    }.issubset(scores.columns)
    assert robust_score([0.5, 0.6, 0.7]) == pytest.approx(0.6 - 0.3 * np.std([0.5, 0.6, 0.7]))
    with pytest.raises(ValueError, match="finite fold scores"):
        robust_score([0.5, np.nan])


def test_load_aligned_oof_accepts_and_validates_only_full_fingerprint_config(tmp_path: Path) -> None:
    base = frozen_oof()
    fingerprint = oof_key_fingerprint(base)
    artifact = CandidateArtifact(
        "candidate",
        "catboost",
        "base",
        expected_oof_rows=len(base),
        expected_oof_key_fingerprint=fingerprint,
        config_fingerprint_field="full_oof_key_fingerprint",
    )
    write_candidate(tmp_path, artifact, base)
    config_path = tmp_path / artifact.model_dir / artifact.config_file
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config.pop("oof_key_fingerprint")
    config["full_oof_key_fingerprint"] = fingerprint
    config_path.write_text(json.dumps(config), encoding="utf-8")

    aligned = load_aligned_oof((artifact,), tmp_path)

    assert list(aligned) == ["candidate"]
    config["full_oof_key_fingerprint"] = "wrong"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError, match="configured OOF fingerprint mismatch"):
        load_aligned_oof((artifact,), tmp_path)


def test_official_top_errors_separates_scored_and_all_rows() -> None:
    aligned = diagnostic_aligned(
        actual=[1_000.0, 5_000.0, 6_000.0],
        predictions={"a_candidate": [4_000.0, 7_000.0, 6_500.0]},
    )

    top_errors = official_top_errors(aligned, top_n=2)

    assert set(top_errors["scope"]) == {"official", "all"}
    official = top_errors[top_errors["scope"].eq("official")].sort_values("rank")
    all_rows = top_errors[top_errors["scope"].eq("all")].sort_values("rank")
    assert official["is_official_eval"].all()
    assert official.iloc[0]["actual"] == 5_000.0
    assert all_rows.iloc[0]["actual"] == 1_000.0
    assert list(official["rank"]) == [1, 2]
    assert list(all_rows["rank"]) == [1, 2]


def test_ficr_segment_summary_honors_six_and_eight_percent_boundaries() -> None:
    capacity = CAPACITY_KWH["kpx_group_3"]
    aligned = diagnostic_aligned(
        actual=[2_000.0, 5_000.0, 5_000.0, 5_000.0],
        predictions={
            "a_candidate": [2_000.0, 5_000.0 + 0.06 * capacity, 5_000.0 + 0.08 * capacity, 6_680.01]
        },
    )

    summary = ficr_segment_summary(aligned)

    counts = summary.set_index("ficr_class")["rows"].to_dict()
    assert counts == {"failure": 1, "not_scored": 1, "success_3": 1, "success_4": 1}
    assert summary["rows"].sum() == 4


def test_pair_win_loss_reports_signed_deltas_for_every_required_dimension() -> None:
    timestamps = pd.to_datetime(
        ["2024-01-01 01:00", "2024-01-01 12:00", "2024-02-01 01:00", "2024-02-01 12:00"]
    )
    actual = np.asarray([10_000.0, 10_000.0, 10_000.0, 10_000.0])
    aligned = diagnostic_aligned(
        actual=actual,
        predictions={
            "a_candidate": actual + np.asarray([100.0, 300.0, 200.0, 400.0]),
            "b_candidate": actual + np.asarray([200.0, 100.0, 300.0, 200.0]),
        },
        timestamps=timestamps,
    )
    weather = pd.DataFrame(
        {
            "forecast_kst_dtm": timestamps,
            "gfs_ws100_mean": [2.0, 4.0, 8.0, 20.0],
            "ldaps_ws50_mean": [2.0, 4.0, 8.0, 20.0],
            "forecast_disagreement_index": [1.0, 1.0, 4.0, 9.0],
        }
    )

    table = pair_win_loss(aligned, weather)

    assert set(table["dimension"]) == {
        "target",
        "month",
        "hour",
        "actual_cf_bin",
        "gfs_wind_bin",
        "disagreement_quintile",
    }
    target_row = table[(table["dimension"].eq("target")) & (table["fold_id"].eq("__all__"))].iloc[0]
    assert target_row["mean_delta_abs_error"] == pytest.approx(50.0)
    assert target_row["candidate_a_win_rate"] == pytest.approx(0.5)
    assert target_row["candidate_b_win_rate"] == pytest.approx(0.5)
    assert table[table["dimension"].eq("disagreement_quintile")]["segment"].nunique() == 4


def test_pair_win_loss_disambiguates_shared_fold_ids_by_target() -> None:
    actual = np.full(4, 10_000.0)
    aligned = diagnostic_aligned(
        actual=actual,
        predictions={
            "a_candidate": actual + np.asarray([100.0, 200.0, 300.0, 400.0]),
            "b_candidate": actual + np.asarray([200.0, 100.0, 400.0, 300.0]),
        },
        folds=["G12-F1"] * 4,
        targets=["kpx_group_1", "kpx_group_1", "kpx_group_2", "kpx_group_2"],
    )
    weather = diagnostic_weather(aligned)

    table = pair_win_loss(aligned, weather)

    fold_rows = table[(table["dimension"].eq("target")) & table["fold_id"].ne("__all__")]
    assert set(fold_rows["fold_id"]) == {"kpx_group_1/G12-F1", "kpx_group_2/G12-F1"}
    assert fold_rows.set_index("fold_id")["rows"].to_dict() == {
        "kpx_group_1/G12-F1": 2,
        "kpx_group_2/G12-F1": 2,
    }


def test_pair_evidence_bins_use_left_closed_exact_boundaries() -> None:
    actual_cf = np.asarray([0.0, 0.1, 0.2, 0.4, 0.6, 0.8, 1.01])
    actual = actual_cf * CAPACITY_KWH["kpx_group_3"]
    aligned = diagnostic_aligned(
        actual=actual,
        predictions={"a_candidate": np.zeros(len(actual)), "b_candidate": np.ones(len(actual))},
    )
    weather = diagnostic_weather(aligned)
    weather["gfs_ws100_mean"] = [2.0, 3.0, 5.0, 10.0, 18.0, 20.0, 21.0]

    evidence = oof_analysis._pair_evidence_frame(aligned, weather)

    assert evidence["actual_cf_bin"].tolist()[:6] == [
        "<0.1",
        "0.1-0.2",
        "0.2-0.4",
        "0.4-0.6",
        "0.6-0.8",
        "0.8-1.01",
    ]
    assert pd.isna(evidence["actual_cf_bin"].iloc[-1])
    assert evidence["gfs_wind_bin"].tolist()[:5] == ["<3", "3-5", "5-10", "10-18", ">=18"]


def test_pair_diagnostics_reports_correlations_and_best_point_zero_five_blend_gain() -> None:
    per_fold = np.asarray([1_000.0, 800.0, 600.0, 400.0])
    residual_a = np.tile(-per_fold, 3)
    residual_b = -residual_a
    actual = np.full(12, 10_000.0)
    folds = np.repeat(["G3-F1", "G3-F2", "G3-F3"], 4)
    aligned = diagnostic_aligned(
        actual=actual,
        predictions={"a_candidate": actual + residual_a, "b_candidate": actual + residual_b},
        folds=folds,
    )

    diagnostics = pair_diagnostics(aligned, grid_step=0.05)

    row = diagnostics[diagnostics["target"].eq("kpx_group_3")].iloc[0]
    atomic_fold_scores = [
        official_group_metrics("kpx_group_3", np.full(4, 10_000.0), np.full(4, 10_000.0) - per_fold)[
            "official_score"
        ]
        for _ in range(3)
    ]
    assert row["prediction_pearson"] == pytest.approx(-1.0)
    assert row["residual_pearson"] == pytest.approx(-1.0)
    assert row["residual_spearman"] == pytest.approx(-1.0)
    assert row["best_weight_a"] == pytest.approx(0.5)
    assert row["pair_gain"] == pytest.approx(1.0 - robust_score(atomic_fold_scores))


def test_oracle_summary_reports_family_target_month_and_overall_gains() -> None:
    actual = np.full(6, 10_000.0)
    aligned = diagnostic_aligned(
        actual=actual,
        predictions={
            "a_candidate": actual + np.asarray([0.0, 1_000.0, 0.0, 1_000.0, 0.0, 1_000.0]),
            "b_candidate": actual + np.asarray([1_000.0, 0.0, 1_000.0, 0.0, 1_000.0, 0.0]),
            "c_candidate": actual + 500.0,
        },
        timestamps=pd.to_datetime(
            ["2024-01-01", "2024-01-02", "2024-02-01", "2024-02-02", "2024-03-01", "2024-03-02"]
        ),
        families={"a_candidate": "tree_a", "b_candidate": "tree_b", "c_candidate": "tree_a"},
    )

    summary = oracle_summary(aligned)

    assert {"overall", "target", "month", "family"}.issubset(set(summary["scope"]))
    overall = summary[summary["scope"].eq("overall")].iloc[0]
    assert overall["oracle_score"] == pytest.approx(1.0)
    assert overall["oracle_gain"] > 0.0
    assert set(summary.loc[summary["scope"].eq("family"), "family"]) == {"tree_a", "tree_b"}


def test_spread_diagnostics_reports_spearman_and_top_decile_error_lift() -> None:
    actual = np.full(30, 10_000.0)
    magnitude = np.linspace(100.0, 3_000.0, 30)
    aligned = diagnostic_aligned(
        actual=actual,
        predictions={"a_candidate": actual + 2.0 * magnitude, "b_candidate": actual},
        families={"a_candidate": "tree_a", "b_candidate": "tree_b"},
    )

    diagnostics = spread_diagnostics(aligned)

    row = diagnostics[
        diagnostics["target"].eq("__overall__") & diagnostics["spread_metric"].eq("pred_range")
    ].iloc[0]
    assert row["abs_error_spearman"] == pytest.approx(1.0)
    assert row["top_decile_error_lift"] > 1.0
    assert row["top_decile_rows"] == 3


def test_condition_masks_use_only_prediction_and_weather_evidence() -> None:
    rows = 30
    actual = np.linspace(3_000.0, 15_000.0, rows)
    aligned = diagnostic_aligned(
        actual=actual,
        predictions={
            "a_candidate": np.linspace(4_000.0, 16_000.0, rows),
            "b_candidate": np.linspace(4_100.0, 18_900.0, rows),
        },
    )
    weather = diagnostic_weather(aligned)

    masks = condition_masks(aligned, weather)
    changed_actual = {
        candidate: frame.assign(actual=frame["actual"].iloc[::-1].to_numpy()) for candidate, frame in aligned.items()
    }
    changed_masks = condition_masks(changed_actual, weather)

    assert list(masks) == [
        "group3_disagreement_top_decile",
        "group3_low_wind_5",
        "high_wind_risk_18",
        "prediction_spread_top_decile",
    ]
    assert int(masks["group3_disagreement_top_decile"].sum()) == 3
    assert masks["group3_low_wind_5"].equals(
        weather["gfs_ws100_mean"].le(5.0) & weather["ldaps_ws50_mean"].le(5.0)
    )
    assert masks["high_wind_risk_18"].equals(
        weather["gfs_ws100_mean"].ge(18.0) | weather["ldaps_ws50_mean"].ge(18.0)
    )
    for condition in masks:
        assert masks[condition].equals(changed_masks[condition])


def test_conditional_expert_gate_requires_two_independent_200_row_folds() -> None:
    rows_per_fold = 210
    folds = np.repeat(["G3-F1", "G3-F2", "G3-F3"], rows_per_fold)
    actual = np.full(len(folds), 10_000.0)
    residual_a: list[float] = []
    residual_b: list[float] = []
    for fold_index in range(3):
        a_wins = 126 if fold_index < 2 else 84
        residual_a.extend([100.0] * a_wins + [300.0] * (rows_per_fold - a_wins))
        residual_b.extend([200.0] * a_wins + [100.0] * (rows_per_fold - a_wins))
    aligned = diagnostic_aligned(
        actual=actual,
        predictions={"a_candidate": actual + residual_a, "b_candidate": actual + residual_b},
        folds=folds,
    )
    all_rows = pd.Series(True, index=next(iter(aligned.values())).index)

    gate = conditional_expert_gate(aligned, {"high_wind_risk_18": all_rows}, oracle_gain=0.006)

    direction = gate[(gate["winner"].eq("a_candidate")) & (gate["loser"].eq("b_candidate"))].iloc[0]
    assert bool(direction["eligible"])
    assert direction["qualifying_folds"] == 2
    assert direction["min_qualifying_rows"] == rows_per_fold
    assert direction["fold_win_rates"] == {"G3-F1": 0.6, "G3-F2": 0.6, "G3-F3": 0.4}

    independent_199 = next(iter(aligned.values())).groupby("fold_id").cumcount().lt(199)
    rejected = conditional_expert_gate(
        aligned,
        {"high_wind_risk_18": independent_199},
        oracle_gain=0.006,
    )
    rejected_direction = rejected[
        rejected["winner"].eq("a_candidate") & rejected["loser"].eq("b_candidate")
    ].iloc[0]
    assert not bool(rejected_direction["eligible"])
    assert "200" in rejected_direction["reason"]
    assert rejected_direction["min_qualifying_rows"] == 0


@pytest.mark.parametrize(
    "mask",
    [
        pd.Series([True, True, True], index=pd.RangeIndex(3)),
        pd.Series([True, True, True, True], index=pd.RangeIndex(1, 5)),
    ],
    ids=["wrong_length", "wrong_index"],
)
def test_conditional_expert_gate_rejects_misaligned_condition_masks(mask: pd.Series) -> None:
    actual = np.full(4, 10_000.0)
    aligned = diagnostic_aligned(
        actual=actual,
        predictions={"a_candidate": actual + 100.0, "b_candidate": actual + 200.0},
    )

    with pytest.raises(ValueError, match="does not align"):
        conditional_expert_gate(aligned, {"bad_condition": mask}, oracle_gain=0.006)


def test_select_ensemble_pool_prunes_redundant_base_and_requires_both_diagnostic_gates() -> None:
    registry = candidate_registry()
    score_levels = {
        "cat_group3_target_composed_v3": 0.60,
        "xgb_group3_target_composed_v3": 0.58,
        "lgb_group3_target_composed_v3": 0.57,
        "lgb_spatial_l1_mixed_a225_b025_v3": 0.56,
        "lgb_highwind_l1_v2": 0.55,
        "lgb_disagreement_l1_v2": 0.54,
        "xgb_highwind_abs_v2": 0.53,
        "xgb_disagreement_abs_v2": 0.52,
    }
    fold_scores = pd.DataFrame(
        [
            {"candidate": candidate, "official_score": score + offset}
            for candidate, score in score_levels.items()
            for offset in (-0.001, 0.0, 0.001)
        ]
    )
    pair_table = pd.DataFrame(
        [
            {
                "target": "__overall__",
                "candidate_a": "cat_group3_target_composed_v3",
                "candidate_b": "xgb_group3_target_composed_v3",
                "residual_pearson": 0.99,
                "pair_gain": 0.0001,
            },
            {
                "target": "__overall__",
                "candidate_a": "cat_group3_target_composed_v3",
                "candidate_b": "lgb_highwind_l1_v2",
                "residual_pearson": 0.97,
                "pair_gain": 0.0008,
            },
            {
                "target": "__overall__",
                "candidate_a": "cat_group3_target_composed_v3",
                "candidate_b": "lgb_disagreement_l1_v2",
                "residual_pearson": 0.96,
                "pair_gain": 0.0006,
            },
            {
                "target": "__overall__",
                "candidate_a": "cat_group3_target_composed_v3",
                "candidate_b": "xgb_highwind_abs_v2",
                "residual_pearson": 0.99,
                "pair_gain": 0.0020,
            },
            {
                "target": "__overall__",
                "candidate_a": "cat_group3_target_composed_v3",
                "candidate_b": "xgb_disagreement_abs_v2",
                "residual_pearson": 0.90,
                "pair_gain": 0.0004,
            },
        ]
    )

    decisions = select_ensemble_pool(registry, fold_scores, pair_table)

    selected = decisions.loc[decisions["selected"], "candidate"].tolist()
    assert selected == [
        "cat_group3_target_composed_v3",
        "lgb_group3_target_composed_v3",
        "lgb_spatial_l1_mixed_a225_b025_v3",
        "lgb_highwind_l1_v2",
    ]
    xgb_base = decisions[decisions["candidate"].eq("xgb_group3_target_composed_v3")].iloc[0]
    assert "redundant" in xgb_base["reason"]
    high_gain_high_corr = decisions[decisions["candidate"].eq("xgb_highwind_abs_v2")].iloc[0]
    low_gain_diverse = decisions[decisions["candidate"].eq("xgb_disagreement_abs_v2")].iloc[0]
    assert not bool(high_gain_high_corr["selected"])
    assert not bool(low_gain_diverse["selected"])
    reasons = " ".join(decisions["reason"])
    assert "objective diversity unavailable" in reasons
    assert "stopped" in reasons
    assert "cutout" in reasons


def test_select_ensemble_pool_uses_best_pair_that_passes_both_diagnostic_gates() -> None:
    registry = (
        CandidateArtifact("base_a", "tree_a", "base"),
        CandidateArtifact("base_b", "tree_b", "base"),
        CandidateArtifact("diagnostic", "tree_c", "diagnostic"),
    )
    fold_scores = pd.DataFrame(
        [
            {"candidate": candidate, "official_score": score}
            for candidate, score in (("base_a", 0.60), ("base_b", 0.59), ("diagnostic", 0.58))
            for _ in range(3)
        ]
    )
    pair_table = pd.DataFrame(
        [
            {
                "target": "__overall__",
                "candidate_a": "base_a",
                "candidate_b": "diagnostic",
                "residual_pearson": 0.99,
                "pair_gain": 0.0020,
            },
            {
                "target": "__overall__",
                "candidate_a": "base_b",
                "candidate_b": "diagnostic",
                "residual_pearson": 0.90,
                "pair_gain": 0.0015,
            },
        ]
    )

    decisions = select_ensemble_pool(registry, fold_scores, pair_table)

    diagnostic = decisions[decisions["candidate"].eq("diagnostic")].iloc[0]
    assert bool(diagnostic["selected"])
    assert diagnostic["pair_gain"] == pytest.approx(0.0015)
    assert diagnostic["residual_pearson"] == pytest.approx(0.90)


def test_build_diagnostics_payload_is_deterministic_and_strict_json_safe() -> None:
    actual = np.full(12, 10_000.0)
    aligned = diagnostic_aligned(
        actual=actual,
        predictions={
            "a_candidate": actual + np.tile([-500.0, -250.0, 250.0, 500.0], 3),
            "b_candidate": actual + np.tile([500.0, 250.0, -250.0, -500.0], 3),
        },
        folds=np.repeat(["G3-F1", "G3-F2", "G3-F3"], 4),
        families={"a_candidate": "tree_a", "b_candidate": "tree_b"},
    )
    weather = diagnostic_weather(aligned)
    registry = (
        CandidateArtifact("a_candidate", "tree_a", "base"),
        CandidateArtifact("b_candidate", "tree_b", "base"),
    )

    first = build_diagnostics_payload(aligned, weather, registry=registry)
    second = build_diagnostics_payload(aligned, weather, registry=registry)

    assert first == second
    assert set(first) == {
        "top_errors",
        "ficr_segments",
        "pair_win_loss",
        "pair_diagnostics",
        "oracle_summary",
        "spread_diagnostics",
        "condition_gate",
        "pool_selection",
    }
    json.dumps(first, allow_nan=False)


def test_build_diagnostics_payload_default_registry_preserves_canonical_roles() -> None:
    registry = candidate_registry()
    rows = 12
    actual = np.full(rows, 10_000.0)
    residual_pattern = np.tile([-400.0, -200.0, 200.0, 400.0], 3)
    aligned = diagnostic_aligned(
        actual=actual,
        predictions={
            artifact.candidate: actual + residual_pattern * (1.0 + index * 0.05)
            for index, artifact in enumerate(registry)
        },
        folds=np.repeat(["G3-F1", "G3-F2", "G3-F3"], 4),
        families={artifact.candidate: artifact.family for artifact in registry},
    )

    payload = build_diagnostics_payload(aligned, diagnostic_weather(aligned))

    pool_by_candidate = {row["candidate"]: row for row in payload["pool_selection"]}
    for artifact in registry:
        assert pool_by_candidate[artifact.candidate]["role"] == artifact.role
    assert all(
        not pool_by_candidate[artifact.candidate]["reason"].startswith("fixed base")
        for artifact in registry
        if artifact.role == "diagnostic"
    )
