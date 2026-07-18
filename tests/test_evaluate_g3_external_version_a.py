from __future__ import annotations

import json

import pandas as pd
import pytest

from evaluate_g3_external_version_a import (
    compare_replay_and_actual,
    component_gate,
    component_metrics,
    evaluate_atomic_phase,
    hard_cohort_metrics,
    main,
    pooled_metrics_on_folds,
    replay_actual_gate,
    select_forward_ecmwf,
)


def _oof_rows(
    fold_predictions: dict[str, tuple[list[float], list[float]]],
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    timestamp = pd.Timestamp("2023-11-01 00:00:00")
    for fold_id, (actuals, predictions) in fold_predictions.items():
        for actual, prediction in zip(actuals, predictions, strict=True):
            rows.append(
                {
                    "target": "kpx_group_3",
                    "fold_id": fold_id,
                    "forecast_kst_dtm": timestamp,
                    "actual": actual,
                    "prediction": prediction,
                    "capacity": 100.0,
                }
            )
            timestamp += pd.Timedelta(hours=1)
    return pd.DataFrame(rows)


def test_metric_keys_must_match_exactly() -> None:
    anchor = _oof_rows({"F1": ([100.0, 100.0], [80.0, 80.0])})
    candidate = anchor.copy()
    candidate["prediction"] = 100.0

    with pytest.raises(ValueError, match="keys"):
        component_metrics(candidate.iloc[1:].copy(), anchor)


def test_pooled_metric_recomputes_from_rows_instead_of_averaging_fold_deltas() -> None:
    anchor = _oof_rows(
        {
            "F1": ([100.0], [80.0]),
            "F2": ([100.0, 100.0, 100.0], [100.0, 100.0, 100.0]),
        }
    )
    candidate = anchor.copy()
    candidate["prediction"] = [100.0, 90.0, 90.0, 90.0]

    pooled = pooled_metrics_on_folds(candidate, anchor, ("F1", "F2"))
    fold_rows = component_metrics(candidate, anchor)

    assert pooled["official_score_delta"] != pytest.approx(
        fold_rows["official_score_delta"].mean()
    )
    assert pooled["official_score_delta"] == pytest.approx(-0.2625)
    assert pooled["ficr_delta"] == pytest.approx(-0.5)


def test_hard_cohorts_include_frozen_months_and_anchor_high_output() -> None:
    anchor = _oof_rows(
        {
            "F1": ([100.0], [80.0]),
            "F2": ([100.0, 100.0, 100.0], [80.0, 60.0, 75.0]),
            "F3": ([100.0], [80.0]),
        }
    )
    anchor["forecast_kst_dtm"] = pd.to_datetime(
        [
            "2023-11-01",
            "2024-01-01",
            "2024-05-01",
            "2024-06-01",
            "2024-12-01",
        ]
    )
    anchor["gfs_ldaps_physical_gap"] = [1.0, 2.0, 3.0, 4.0, 5.0]
    candidate = anchor.copy()
    candidate["prediction"] = [80.0, 100.0, 100.0, 100.0, 80.0]

    result = hard_cohort_metrics(
        candidate,
        anchor,
        history_folds=("F1",),
        evaluation_folds=("F2", "F3"),
    ).set_index("cohort_id")

    assert {"g3_2023_11", "g3_2024_01", "g3_2024_12"}.issubset(result.index)
    assert result.loc["g3_2023_11", "row_count"] == 1
    assert result.loc["g3_anchor_high_output", "lower"] == pytest.approx(0.70)
    assert result.loc["g3_anchor_high_output", "row_count"] == 3


def test_native_gap_q90_is_fit_on_history_only() -> None:
    anchor = _oof_rows(
        {
            "F1": ([100.0] * 10, [80.0] * 10),
            "F2": ([100.0, 100.0], [80.0, 80.0]),
        }
    )
    anchor["gfs_ldaps_physical_gap"] = [*map(float, range(10)), 20.0, 100.0]
    candidate = anchor.copy()
    candidate["prediction"] = 100.0

    before = hard_cohort_metrics(
        candidate,
        anchor,
        history_folds=("F1",),
        evaluation_folds=("F2",),
    )
    poisoned = anchor.copy()
    poisoned.loc[poisoned["fold_id"].eq("F2"), "gfs_ldaps_physical_gap"] = [
        10000.0,
        20000.0,
    ]
    after = hard_cohort_metrics(
        candidate.assign(
            gfs_ldaps_physical_gap=poisoned["gfs_ldaps_physical_gap"]
        ),
        poisoned,
        history_folds=("F1",),
        evaluation_folds=("F2",),
    )

    before_gap = before.set_index("cohort_id").loc["g3_native_gap_q90"]
    after_gap = after.set_index("cohort_id").loc["g3_native_gap_q90"]
    assert before_gap["threshold"] == pytest.approx(8.1)
    assert after_gap["threshold"] == pytest.approx(before_gap["threshold"])


def _ecmwf_candidates(anchor: pd.DataFrame) -> dict[str, pd.DataFrame]:
    predictions = {
        "det": [100.0, 100.0, 100.0],
        "enfo": [95.0, 100.0, 100.0],
        "thermo": [90.0, 100.0, 100.0],
    }
    result: dict[str, pd.DataFrame] = {}
    for candidate_id, values in predictions.items():
        frame = anchor.copy()
        frame["prediction"] = values
        result[candidate_id] = frame
    return result


def test_forward_selection_never_reads_evaluation_fold() -> None:
    anchor = _oof_rows(
        {
            "F1": ([100.0], [80.0]),
            "F2": ([100.0], [80.0]),
            "F3": ([100.0], [80.0]),
        }
    )
    candidates = _ecmwf_candidates(anchor)
    metadata = {
        "det": {"feature_count": 16, "catalog_order": 0},
        "enfo": {"feature_count": 13, "catalog_order": 1},
        "thermo": {"feature_count": 5, "catalog_order": 2},
    }

    assert (
        select_forward_ecmwf(candidates, anchor, "F2", metadata) == "det"
    )
    candidates["det"].loc[
        candidates["det"]["fold_id"].isin(["F2", "F3"]), "prediction"
    ] = 0.0
    candidates["enfo"].loc[
        candidates["enfo"]["fold_id"].isin(["F2", "F3"]), "prediction"
    ] = 100.0

    assert (
        select_forward_ecmwf(candidates, anchor, "F2", metadata) == "det"
    )


def test_forward_selection_uses_fewer_features_then_catalog_order_for_ties() -> None:
    anchor = _oof_rows({"F1": ([100.0, 100.0], [80.0, 80.0])})
    candidates = {
        candidate_id: anchor.assign(prediction=100.0)
        for candidate_id in ("det", "enfo", "thermo")
    }
    metadata = {
        "det": {"feature_count": 16, "catalog_order": 0},
        "enfo": {"feature_count": 5, "catalog_order": 2},
        "thermo": {"feature_count": 5, "catalog_order": 1},
    }

    assert select_forward_ecmwf(candidates, anchor, "F2", metadata) == "thermo"


def test_component_gate_requires_every_frozen_guard() -> None:
    passing = {
        "pooled_score_delta": 0.001,
        "pooled_ficr_delta": 0.000001,
        "f2_score_delta": 0.0,
        "f3_score_delta": 0.0,
        "worst_hard_cohort_delta": -0.002,
        "volume_shift": -0.05,
    }

    assert component_gate(passing) == "PASS"
    assert (
        component_gate({**passing, "f3_score_delta": -0.0001})
        == "FAIL_CONFIRMATORY_DIRECTION"
    )
    assert (
        component_gate({**passing, "pooled_ficr_delta": 0.0})
        == "FAIL_POOLED_FICR"
    )
    assert (
        component_gate({**passing, "worst_hard_cohort_delta": -0.0021})
        == "FAIL_HARD_COHORT"
    )
    assert (
        component_gate({**passing, "volume_shift": 0.0501})
        == "FAIL_VOLUME_SHIFT"
    )


def test_replay_and_actual_comparison_uses_the_same_pooled_rows() -> None:
    actual_anchor = _oof_rows(
        {"F2": ([100.0], [80.0]), "F3": ([100.0], [80.0])}
    )
    replay = actual_anchor.assign(prediction=90.0)
    candidate = actual_anchor.assign(prediction=100.0)

    result = compare_replay_and_actual(
        candidate, replay, actual_anchor, folds=("F2", "F3")
    )

    assert result["vs_actual_official_score_delta"] > 0.0
    assert result["vs_replay_official_score_delta"] > 0.0
    with pytest.raises(ValueError, match="keys"):
        compare_replay_and_actual(
            candidate.iloc[1:], replay, actual_anchor, folds=("F2", "F3")
        )


def test_pooled_diagnostics_reconcile_settlement_and_volume() -> None:
    anchor = _oof_rows({"F2": ([100.0, 100.0], [93.0, 85.0])})
    candidate = anchor.copy()
    candidate["prediction"] = [95.0, 93.0]

    result = pooled_metrics_on_folds(candidate, anchor, ("F2",))

    assert result["ficr_migration_delta"] == pytest.approx(
        result["ficr_delta"], abs=1e-12
    )
    assert result["prediction_volume_shift"] == pytest.approx(188.0 / 178.0 - 1.0)
    assert -1.0 <= result["official_residual_correlation"] <= 1.0


def test_metrics_reject_predictions_outside_the_frozen_clipping_range() -> None:
    anchor = _oof_rows({"F2": ([100.0], [90.0])})
    candidate = anchor.assign(prediction=100.0001)

    with pytest.raises(ValueError, match="clipping"):
        pooled_metrics_on_folds(candidate, anchor, ("F2",))


def test_metrics_accept_trainer_oof_kwh_column_contract() -> None:
    anchor = _oof_rows({"F2": ([10000.0], [9000.0])}).drop(columns="capacity")
    anchor = anchor.rename(
        columns={"actual": "actual_kwh", "prediction": "prediction_kwh"}
    )
    candidate = anchor.copy()
    candidate["prediction_kwh"] = 10000.0

    result = pooled_metrics_on_folds(candidate, anchor, ("F2",))

    assert result["official_score_delta"] > 0.0


def test_compatibility_replay_requires_candidate_to_beat_both_baselines() -> None:
    comparison = {
        "vs_actual_official_score_delta": 0.002,
        "vs_replay_official_score_delta": -0.0001,
    }

    assert (
        replay_actual_gate(comparison, "COMPATIBILITY_REPLAY")
        == "FAIL_REPLAY_COMPARISON"
    )
    assert replay_actual_gate(comparison, "EXACT_REPLAY") == "PASS_EXACT_REPLAY"
    assert replay_actual_gate(comparison, "REPLAY_FAILED") == "BLOCKED_REPLAY"


def test_atomic_phase_writes_metrics_and_forward_selection_only(tmp_path) -> None:
    anchor = _oof_rows(
        {
            "F1": ([100.0, 100.0], [93.0, 93.0]),
            "F2": ([100.0, 100.0], [93.0, 93.0]),
            "F3": ([100.0, 100.0], [93.0, 93.0]),
        }
    )
    anchor["forecast_kst_dtm"] = pd.to_datetime(
        [
            "2023-10-01",
            "2023-11-01",
            "2024-01-01",
            "2024-05-01",
            "2024-07-01",
            "2024-12-01",
        ]
    )
    anchor["gfs_ldaps_physical_gap"] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    replay = anchor.assign(prediction=94.0)
    blocks = {
        "g3a_lgb_both_gefs_mean": "gefs_mean",
        "g3a_lgb_both_gefs_spread": "gefs_spread",
        "g3a_lgb_both_kma_safe": "kma_safe",
        "g3a_lgb_both_ecmwf_det": "ecmwf_det_g3",
        "g3a_lgb_both_ecmwf_enfo": "ecmwf_enfo_g3",
        "g3a_lgb_both_ecmwf_thermo": "ecmwf_thermo_g3",
    }
    candidates = {
        run_id: anchor.assign(prediction=95.0) for run_id in blocks
    }
    candidates["g3a_lgb_both_gefs_mean"].loc[
        candidates["g3a_lgb_both_gefs_mean"]["forecast_kst_dtm"].eq(
            pd.Timestamp("2023-11-01")
        ),
        "prediction",
    ] = 0.0

    paths = evaluate_atomic_phase(
        candidates,
        replay,
        anchor,
        candidate_blocks=blocks,
        candidate_schema_hashes={run_id: run_id + "-schema" for run_id in blocks},
        replay_state="EXACT_REPLAY",
        output_root=tmp_path,
    )

    atomic = pd.read_csv(paths["atomic_metrics"])
    selection = pd.read_csv(paths["forward_selection"])
    assert len(atomic) == 6
    assert set(atomic["component_gate"]) == {"PASS"}
    descriptive = atomic.set_index("run_id").loc["g3a_lgb_both_gefs_mean"]
    assert descriptive["hard_g3_2023_11_delta"] < -0.002
    assert set(atomic["replay_comparison"]) == {"PASS_EXACT_REPLAY"}
    assert selection["evaluation_fold"].tolist() == ["F2", "F3", "FINAL"]
    assert set(selection["selected_block"]) == {"ecmwf_thermo_g3"}
    assert set(selection["selected_schema_hash"]) == {
        "g3a_lgb_both_ecmwf_thermo-schema"
    }
    assert not list(tmp_path.rglob("*family*catalog*"))


def test_atomic_cli_reads_frozen_artifacts_and_writes_required_csvs(tmp_path) -> None:
    anchor = _oof_rows(
        {
            "F1": ([100.0, 100.0], [93.0, 93.0]),
            "F2": ([100.0, 100.0], [93.0, 93.0]),
            "F3": ([100.0, 100.0], [93.0, 93.0]),
        }
    )
    anchor["forecast_kst_dtm"] = pd.to_datetime(
        [
            "2023-09-01",
            "2023-10-01",
            "2023-11-01",
            "2024-01-01",
            "2024-12-01",
            "2025-01-01",
        ]
    )
    anchor["actual"] = 10000.0
    anchor["prediction"] = 8530.0
    anchor_path = tmp_path / "anchor.csv"
    anchor.drop(columns="capacity").to_csv(anchor_path, index=False)
    gap_path = tmp_path / "native_gap.csv"
    anchor.loc[:, ["target", "fold_id", "forecast_kst_dtm"]].assign(
        gfs_ldaps_physical_gap=[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    ).to_csv(gap_path, index=False)

    artifact_root = tmp_path / "artifacts"
    run_ids = [
        "g3a_lgb_both_gefs_mean",
        "g3a_lgb_both_gefs_spread",
        "g3a_lgb_both_kma_safe",
        "g3a_lgb_both_ecmwf_det",
        "g3a_lgb_both_ecmwf_enfo",
        "g3a_lgb_both_ecmwf_thermo",
    ]
    for run_id in ["g3a_lgb_native_replay", *run_ids]:
        run_root = artifact_root / run_id
        run_root.mkdir(parents=True)
        prediction = 8740.0 if run_id == "g3a_lgb_native_replay" else 8950.0
        stored = anchor.assign(prediction=prediction).drop(columns="capacity")
        stored.rename(
            columns={"actual": "actual_kwh", "prediction": "prediction_kwh"}
        ).to_parquet(run_root / "oof_predictions.parquet", index=False)
        (run_root / "candidate_config.json").write_text(
            json.dumps({"source_feature_schema_hash": "a" * 64}),
            encoding="utf-8",
        )

    assert (
        main(
            [
                "--phase",
                "atomic",
                "--catalog",
                "configs/gbdt_g3_version_a_catalog.json",
                "--artifact-root",
                str(artifact_root),
                "--anchor-oof",
                str(anchor_path),
                "--native-gap",
                str(gap_path),
                "--replay-state",
                "EXACT_REPLAY",
                "--output-root",
                str(tmp_path),
            ]
        )
        == 0
    )
    assert (
        tmp_path
        / "reports/analysis_runs/gbdt_g3_version_a_atomic_metrics.csv"
    ).is_file()
    assert (
        tmp_path
        / "reports/analysis_runs/gbdt_g3_version_a_forward_selection.csv"
    ).is_file()
