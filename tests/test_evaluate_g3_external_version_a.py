from __future__ import annotations

import json
import hashlib

import pandas as pd
import pytest

import evaluate_g3_external_version_a as evaluator
from evaluate_g3_external_version_a import (
    compare_replay_and_actual,
    component_gate,
    component_metrics,
    evaluate_atomic_phase,
    evaluate_family_transfer_phase,
    family_replay_diagnostics,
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


def test_package_phase_uses_confirmatory_rows_and_compares_enfo(tmp_path) -> None:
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
    enfo = anchor.assign(prediction=94.5)
    blocks = {
        "g3a_lgb_both_common_external_package_control": (
            "gefs_mean",
            "gefs_spread",
            "kma_safe",
        ),
        "g3a_lgb_both_ecmwf_det_enfo": (
            "ecmwf_det_g3",
            "ecmwf_enfo_g3",
        ),
        "g3a_lgb_both_full_ext": (
            "gefs_mean",
            "gefs_spread",
            "kma_safe",
            "ecmwf_det_g3",
            "ecmwf_enfo_g3",
            "ecmwf_thermo_g3",
        ),
    }
    candidates = {
        run_id: anchor.assign(prediction=95.0) for run_id in blocks
    }
    discovery_only = "g3a_lgb_both_common_external_package_control"
    candidates[discovery_only].loc[
        candidates[discovery_only]["forecast_kst_dtm"].eq(
            pd.Timestamp("2023-11-01")
        ),
        "prediction",
    ] = 0.0

    paths = evaluator.evaluate_package_phase(
        candidates,
        replay,
        anchor,
        enfo,
        package_blocks=blocks,
        package_schema_hashes={run_id: run_id + "-schema" for run_id in blocks},
        replay_state="EXACT_REPLAY",
        output_root=tmp_path,
    )

    package = pd.read_csv(paths["package_metrics"])
    expected = pooled_metrics_on_folds(
        candidates[discovery_only], anchor, ("F2", "F3")
    )
    assert len(package) == 3
    assert set(package["package_gate"]) == {"PASS"}
    assert set(package["replay_comparison"]) == {"PASS_EXACT_REPLAY"}
    assert package.set_index("run_id").loc[
        discovery_only, "pooled_score_delta"
    ] == pytest.approx(expected["official_score_delta"])
    assert package.set_index("run_id").loc[
        discovery_only, "hard_g3_2023_11_delta"
    ] < -0.002
    assert package["vs_enfo_score_delta"].gt(0.0).all()
    assert package["hard_cohort_evidence_complete"].all()
    assert paths["package_metrics"].name == (
        "gbdt_g3_version_a_package_metrics.csv"
    )


def test_packages_cli_loads_only_package_replay_and_enfo_artifacts(tmp_path) -> None:
    anchor = _oof_rows(
        {
            "F1": ([10000.0, 10000.0], [8530.0, 8530.0]),
            "F2": ([10000.0, 10000.0], [8530.0, 8530.0]),
            "F3": ([10000.0, 10000.0], [8530.0, 8530.0]),
        }
    ).drop(columns="capacity")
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
    anchor_path = tmp_path / "anchor.csv"
    anchor.to_csv(anchor_path, index=False)
    gap_path = tmp_path / "native_gap.csv"
    anchor.loc[:, ["target", "fold_id", "forecast_kst_dtm"]].assign(
        gfs_ldaps_physical_gap=[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    ).to_csv(gap_path, index=False)

    artifact_root = tmp_path / "artifacts"
    predictions = {
        "g3a_lgb_native_replay": 8740.0,
        "g3a_lgb_both_ecmwf_enfo": 8900.0,
        "g3a_lgb_both_common_external_package_control": 8950.0,
        "g3a_lgb_both_ecmwf_det_enfo": 8950.0,
        "g3a_lgb_both_full_ext": 8950.0,
    }
    for run_id, prediction in predictions.items():
        run_root = artifact_root / run_id
        run_root.mkdir(parents=True)
        anchor.assign(prediction=prediction).rename(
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
                "packages",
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
        / "reports/analysis_runs/gbdt_g3_version_a_package_metrics.csv"
    ).is_file()


def _interaction_frames() -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
]:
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
    candidate = anchor.loc[anchor["fold_id"].isin(["F2", "F3"])].copy()
    candidate["prediction"] = 95.0
    replay = anchor.assign(prediction=94.0)
    enfo = anchor.assign(prediction=94.5)
    nested = pd.DataFrame(
        [
            {
                "evaluation_fold": "F2",
                "history_folds": "F1",
                "selected_block": "ecmwf_det_g3",
                "selected_schema_hash": "d" * 64,
            },
            {
                "evaluation_fold": "F3",
                "history_folds": "F1|F2",
                "selected_block": "ecmwf_enfo_g3",
                "selected_schema_hash": "e" * 64,
            },
            {
                "evaluation_fold": "FINAL",
                "history_folds": "F1|F2|F3",
                "selected_block": "ecmwf_enfo_g3",
                "selected_schema_hash": "e" * 64,
            },
        ]
    )
    return candidate, replay, anchor, enfo, nested


def test_package_hard_cohort_recomputes_on_pooled_f2_f3_rows(tmp_path) -> None:
    _, replay, anchor, enfo, _ = _interaction_frames()
    candidate = anchor.copy()
    candidate.loc[candidate["fold_id"].eq("F1"), "prediction"] = 95.0
    candidate.loc[candidate["fold_id"].eq("F2"), "prediction"] = 90.0
    candidate.loc[candidate["fold_id"].eq("F3"), "prediction"] = 100.0
    blocks = {
        "package_common": ("gefs_mean", "gefs_spread", "kma_safe"),
        "package_ecmwf": ("ecmwf_det_g3", "ecmwf_enfo_g3"),
        "package_full": (
            "gefs_mean",
            "gefs_spread",
            "kma_safe",
            "ecmwf_det_g3",
            "ecmwf_enfo_g3",
            "ecmwf_thermo_g3",
        ),
    }

    paths = evaluator.evaluate_package_phase(
        {run_id: candidate for run_id in blocks},
        replay,
        anchor,
        enfo,
        package_blocks=blocks,
        package_schema_hashes={run_id: run_id + "-schema" for run_id in blocks},
        replay_state="EXACT_REPLAY",
        output_root=tmp_path,
    )

    package = pd.read_csv(paths["package_metrics"])
    expected = pooled_metrics_on_folds(candidate, anchor, ("F2", "F3"))
    assert package.loc[0, "hard_g3_anchor_high_output_delta"] == pytest.approx(
        expected["official_score_delta"]
    )


def test_interaction_phase_accepts_exact_f2_f3_nested_artifact(tmp_path) -> None:
    candidate, replay, anchor, enfo, nested = _interaction_frames()

    paths = evaluator.evaluate_interaction_phase(
        candidate,
        replay,
        anchor,
        enfo,
        run_id="g3a_lgb_both_common_plus_selected_ecmwf",
        schema_hash="a" * 64,
        nested_evidence=nested,
        replay_state="EXACT_REPLAY",
        output_root=tmp_path,
    )

    interaction = pd.read_csv(paths["interaction_metrics"])
    assert len(interaction) == 1
    assert interaction.loc[0, "interaction_gate"] == "PASS"
    assert interaction.loc[0, "replay_comparison"] == "PASS_EXACT_REPLAY"
    assert interaction.loc[0, "f2_selected_block"] == "ecmwf_det_g3"
    assert interaction.loc[0, "f3_selected_block"] == "ecmwf_enfo_g3"
    assert interaction.loc[0, "f2_history_folds"] == "F1"
    assert interaction.loc[0, "f3_history_folds"] == "F1|F2"
    assert interaction.loc[0, "vs_enfo_score_delta"] > 0.0
    assert bool(interaction.loc[0, "hard_cohort_evidence_complete"])
    assert pd.isna(interaction.loc[0, "hard_g3_2023_11_delta"])
    assert paths["interaction_metrics"].name == (
        "gbdt_g3_version_a_interaction_metrics.csv"
    )


def test_interaction_phase_rejects_leaky_nested_history(tmp_path) -> None:
    candidate, replay, anchor, enfo, nested = _interaction_frames()
    nested.loc[nested["evaluation_fold"].eq("F2"), "history_folds"] = (
        "F1|F2"
    )

    with pytest.raises(ValueError, match="F2.*F1 only"):
        evaluator.evaluate_interaction_phase(
            candidate,
            replay,
            anchor,
            enfo,
            run_id="g3a_lgb_both_common_plus_selected_ecmwf",
            schema_hash="a" * 64,
            nested_evidence=nested,
            replay_state="EXACT_REPLAY",
            output_root=tmp_path,
        )


def test_interaction_phase_rejects_discovery_fold_rows(tmp_path) -> None:
    candidate, replay, anchor, enfo, nested = _interaction_frames()
    candidate = pd.concat(
        [candidate, anchor.loc[anchor["fold_id"].eq("F1")]],
        ignore_index=True,
    )

    with pytest.raises(ValueError, match="F2/F3-only"):
        evaluator.evaluate_interaction_phase(
            candidate,
            replay,
            anchor,
            enfo,
            run_id="g3a_lgb_both_common_plus_selected_ecmwf",
            schema_hash="a" * 64,
            nested_evidence=nested,
            replay_state="EXACT_REPLAY",
            output_root=tmp_path,
        )


def test_interaction_cli_loads_frozen_nested_evidence(tmp_path) -> None:
    candidate, replay, anchor, enfo, nested = _interaction_frames()
    anchor["actual"] = 10000.0
    anchor["prediction"] = 8530.0
    replay["actual"] = 10000.0
    replay["prediction"] = 8740.0
    enfo["actual"] = 10000.0
    enfo["prediction"] = 8900.0
    candidate["actual"] = 10000.0
    candidate["prediction"] = 8950.0
    anchor_path = tmp_path / "anchor.csv"
    anchor.drop(columns="capacity").to_csv(anchor_path, index=False)
    gap_path = tmp_path / "native_gap.csv"
    anchor.loc[:, ["target", "fold_id", "forecast_kst_dtm"]].assign(
        gfs_ldaps_physical_gap=[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    ).to_csv(gap_path, index=False)
    nested_path = tmp_path / "forward.csv"
    nested.to_csv(nested_path, index=False)

    artifact_root = tmp_path / "artifacts"
    artifacts = {
        "g3a_lgb_native_replay": replay,
        "g3a_lgb_both_ecmwf_enfo": enfo,
        "g3a_lgb_both_common_plus_selected_ecmwf": candidate,
    }
    for run_id, frame in artifacts.items():
        run_root = artifact_root / run_id
        run_root.mkdir(parents=True)
        frame.drop(columns="capacity").rename(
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
                "interaction",
                "--catalog",
                "configs/gbdt_g3_version_a_catalog.json",
                "--artifact-root",
                str(artifact_root),
                "--anchor-oof",
                str(anchor_path),
                "--native-gap",
                str(gap_path),
                "--forward-selection",
                str(nested_path),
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
        / "reports/analysis_runs/gbdt_g3_version_a_interaction_metrics.csv"
    ).is_file()


def _family_transfer_frames() -> tuple[
    dict[str, pd.DataFrame],
    dict[str, pd.DataFrame],
    dict[str, pd.DataFrame],
]:
    anchor = _oof_rows(
        {
            "F1": ([100.0] * 10, [80.0] * 10),
            "F2": ([100.0, 100.0], [80.0, 80.0]),
            "F3": ([100.0, 100.0], [80.0, 80.0]),
        }
    )
    anchor["forecast_kst_dtm"] = pd.to_datetime(
        [
            *pd.date_range("2023-10-01", periods=9, freq="h"),
            pd.Timestamp("2023-11-01"),
            pd.Timestamp("2024-01-01"),
            pd.Timestamp("2024-06-01"),
            pd.Timestamp("2024-12-01"),
            pd.Timestamp("2025-01-01"),
        ]
    )
    anchor["gfs_ldaps_physical_gap"] = [*map(float, range(10)), 20.0, 1.0, 30.0, 1.0]
    actual_anchors = {
        family: anchor.assign(prediction=prediction)
        for family, prediction in {
            "catboost": 95.0,
            "xgboost": 96.0,
            "lightgbm": 97.0,
        }.items()
    }
    replays = {
        family: actual_anchors[family].copy()
        for family in ("catboost", "xgboost")
    }
    candidates = {
        "g3a_cat_direct": actual_anchors["catboost"].assign(prediction=99.0),
        "g3a_xgb_direct": actual_anchors["xgboost"].assign(prediction=99.0),
    }
    return candidates, replays, actual_anchors


def _exact_replay_flags() -> dict[str, bool]:
    return {
        "same_feature_schema_hash": True,
        "same_training_row_fingerprint": True,
        "same_software_versions": True,
        "same_objective_policy": True,
        "same_seed_thread_contract": True,
        "same_feature_dtype_contract": True,
        "same_feature_order": True,
        "same_weight_policy": True,
    }


def _family_transfer_catalog() -> dict[str, object]:
    selection_sha = "b" * 64
    schemas = {
        "F2": "2" * 63 + "a",
        "F3": "3" * 63 + "b",
        "FINAL": "f" * 64,
    }
    candidates = []
    for family, prefix, weight, anchor in (
        ("catboost", "cat", 0.60, "cat_g3_genw_a275_v3"),
        ("xgboost", "xgb", 0.35, "xgb_g3_genw_a275_v3"),
    ):
        candidates.extend(
            [
                {
                    "run_id": f"g3a_{prefix}_native_replay",
                    "family": family,
                    "target": "kpx_group_3",
                    "survivor_role": "native",
                    "anchor_run_id": anchor,
                    "slot_weight": weight,
                    "blocks_by_stage": {"F2": [], "F3": [], "FINAL": []},
                    "expected_schema_hashes_by_stage": schemas,
                    "selection_history_folds": {
                        "F2": "F1",
                        "F3": "F1|F2",
                        "FINAL": "F1|F2|F3",
                    },
                    "source_atomic_evidence": {},
                    "selection_sha256": selection_sha,
                },
                {
                    "run_id": f"g3a_{prefix}_direct",
                    "family": family,
                    "target": "kpx_group_3",
                    "survivor_role": "direct",
                    "anchor_run_id": anchor,
                    "slot_weight": weight,
                    "blocks_by_stage": {
                        "F2": ["ecmwf_enfo_g3"],
                        "F3": ["ecmwf_enfo_g3"],
                        "FINAL": ["ecmwf_enfo_g3"],
                    },
                    "expected_schema_hashes_by_stage": schemas,
                    "selection_history_folds": {
                        "F2": "F1",
                        "F3": "F1|F2",
                        "FINAL": "F1|F2|F3",
                    },
                    "source_atomic_evidence": {"atomic_run_id": "g3a_lgb_source"},
                    "selection_sha256": selection_sha,
                },
            ]
        )
    return {
        "version": "gbdt_g3_version_a_family_transfer_catalog_v1",
        "target": "kpx_group_3",
        "parent_catalog_sha256": "a" * 64,
        "catalog_sha256": "c" * 64,
        "selection_sha256": selection_sha,
        "selection_history": {
            "F2": ["F1"],
            "F3": ["F1", "F2"],
            "FINAL": ["F1", "F2", "F3"],
        },
        "direct_block_map": {
            "F2": ["ecmwf_enfo_g3"],
            "F3": ["ecmwf_enfo_g3"],
            "FINAL": ["ecmwf_enfo_g3"],
        },
        "diversity_block_map": None,
        "candidates": candidates,
    }


def test_family_replay_diagnostics_compare_to_actual_family_anchor() -> None:
    _, replays, anchors = _family_transfer_frames()

    exact = family_replay_diagnostics(
        replays["catboost"],
        anchors["catboost"],
        metadata_flags=_exact_replay_flags(),
    )

    assert exact["replay_state"] == "EXACT_REPLAY"
    assert exact["official_score_abs_delta"] == pytest.approx(0.0)
    degraded = replays["catboost"].copy()
    degraded["prediction"] = [0.0, 100.0] * (len(degraded) // 2)
    failed = family_replay_diagnostics(
        degraded,
        anchors["catboost"],
        metadata_flags=_exact_replay_flags(),
    )
    assert failed["replay_state"] == "REPLAY_FAILED"


def test_family_transfer_records_actual_replay_slot_and_provenance(tmp_path) -> None:
    candidates, replays, anchors = _family_transfer_frames()
    catalog = _family_transfer_catalog()
    configs = {}
    for row in catalog["candidates"]:
        if row["survivor_role"] == "native":
            continue
        configs[row["run_id"]] = {
            "catalog_sha256": catalog["catalog_sha256"],
            "selection_sha256": catalog["selection_sha256"],
            "blocks_by_stage": row["blocks_by_stage"],
            "selection_history_folds": catalog["selection_history"],
            "feature_schema_hashes_by_stage": row[
                "expected_schema_hashes_by_stage"
            ],
        }

    paths = evaluate_family_transfer_phase(
        candidates,
        replays,
        anchors,
        family_transfer_catalog=catalog,
        candidate_configs=configs,
        replay_metadata_flags={
            "catboost": _exact_replay_flags(),
            "xgboost": _exact_replay_flags(),
        },
        output_root=tmp_path,
    )

    metrics = pd.read_csv(paths["family_metrics"])
    transfers = metrics.loc[metrics["row_type"].eq("family_transfer")]
    native = metrics.loc[metrics["row_type"].eq("native_replay")]
    assert len(transfers) == 2
    assert len(native) == 2
    assert (native["component_delta_vs_actual"] == 0.0).all()
    assert (native["fixed_slot_delta_vs_actual"] == 0.0).all()
    assert set(native["f2_schema_hash"]) == {"2" * 63 + "a"}
    assert set(transfers["family_gate"]) == {"PASS"}
    assert (transfers["component_delta_vs_actual"] >= 0.001).all()
    assert (transfers["component_delta_vs_replay"] > 0.0).all()
    assert (transfers["fixed_slot_delta_vs_actual"] >= 0.0003).all()
    assert (transfers["fixed_slot_delta_vs_replay"] > 0.0).all()
    assert (transfers[["f2_fixed_slot_delta", "f3_fixed_slot_delta"]] >= 0).all().all()
    assert (
        transfers[
            [
                "f2_component_delta_vs_actual",
                "f3_component_delta_vs_actual",
                "f2_component_delta_vs_replay",
                "f3_component_delta_vs_replay",
            ]
        ]
        > 0
    ).all().all()
    assert (transfers["worst_hard_cohort_delta"] >= -0.002).all()
    assert set(transfers["selection_sha256"]) == {catalog["selection_sha256"]}
    assert set(transfers["f2_schema_hash"]) == {"2" * 63 + "a"}
    assert set(transfers["f2_history_folds"]) == {"F1"}
    assert set(transfers["f3_history_folds"]) == {"F1|F2"}
    assert (transfers["volume_shift_vs_replay"].abs() <= 0.05).all()


def test_family_transfer_blocks_external_candidate_when_replay_fails(tmp_path) -> None:
    candidates, replays, anchors = _family_transfer_frames()
    catalog = _family_transfer_catalog()
    configs = {
        row["run_id"]: {
            "catalog_sha256": catalog["catalog_sha256"],
            "selection_sha256": catalog["selection_sha256"],
            "blocks_by_stage": row["blocks_by_stage"],
            "selection_history_folds": catalog["selection_history"],
            "feature_schema_hashes_by_stage": row[
                "expected_schema_hashes_by_stage"
            ],
        }
        for row in catalog["candidates"]
        if row["survivor_role"] != "native"
    }
    flags = _exact_replay_flags()
    flags["same_training_row_fingerprint"] = False

    paths = evaluate_family_transfer_phase(
        candidates,
        replays,
        anchors,
        family_transfer_catalog=catalog,
        candidate_configs=configs,
        replay_metadata_flags={"catboost": flags, "xgboost": flags},
        output_root=tmp_path,
    )

    metrics = pd.read_csv(paths["family_metrics"])
    transfers = metrics.loc[metrics["row_type"].eq("family_transfer")]
    assert set(transfers["family_gate"]) == {"BLOCKED_REPLAY"}


def test_family_transfer_records_missing_failed_family_as_blocked(tmp_path) -> None:
    candidates, replays, anchors = _family_transfer_frames()
    catalog = _family_transfer_catalog()
    candidates = {
        run_id: frame
        for run_id, frame in candidates.items()
        if not run_id.startswith("g3a_xgb_")
    }
    configs = {
        row["run_id"]: {
            "catalog_sha256": catalog["catalog_sha256"],
            "selection_sha256": catalog["selection_sha256"],
            "blocks_by_stage": row["blocks_by_stage"],
            "selection_history_folds": catalog["selection_history"],
            "feature_schema_hashes_by_stage": row[
                "expected_schema_hashes_by_stage"
            ],
        }
        for row in catalog["candidates"]
        if row["survivor_role"] != "native"
        and row["family"] == "catboost"
    }
    xgb_flags = _exact_replay_flags()
    xgb_flags["same_training_row_fingerprint"] = False

    paths = evaluate_family_transfer_phase(
        candidates,
        replays,
        anchors,
        family_transfer_catalog=catalog,
        candidate_configs=configs,
        replay_metadata_flags={
            "catboost": _exact_replay_flags(),
            "xgboost": xgb_flags,
        },
        output_root=tmp_path,
    )

    metrics = pd.read_csv(paths["family_metrics"])
    blocked = metrics.loc[
        metrics["row_type"].eq("family_transfer")
        & metrics["family"].eq("xgboost")
    ]
    assert len(blocked) == 1
    assert set(blocked["family_gate"]) == {"BLOCKED_REPLAY"}
    assert blocked["component_delta_vs_actual"].isna().all()
    assert set(blocked["f2_blocks"]) == {"ecmwf_enfo_g3"}
    assert set(blocked["selection_sha256"]) == {catalog["selection_sha256"]}


def test_family_transfer_rejects_missing_candidate_when_replay_passes(
    tmp_path,
) -> None:
    candidates, replays, anchors = _family_transfer_frames()
    catalog = _family_transfer_catalog()
    candidates.pop("g3a_xgb_direct")
    configs = {
        row["run_id"]: {
            "catalog_sha256": catalog["catalog_sha256"],
            "selection_sha256": catalog["selection_sha256"],
            "blocks_by_stage": row["blocks_by_stage"],
            "selection_history_folds": catalog["selection_history"],
            "feature_schema_hashes_by_stage": row[
                "expected_schema_hashes_by_stage"
            ],
        }
        for row in catalog["candidates"]
        if row["survivor_role"] != "native"
        and row["run_id"] != "g3a_xgb_direct"
    }

    with pytest.raises(ValueError, match="replay-passing.*g3a_xgb_direct"):
        evaluate_family_transfer_phase(
            candidates,
            replays,
            anchors,
            family_transfer_catalog=catalog,
            candidate_configs=configs,
            replay_metadata_flags={
                "catboost": _exact_replay_flags(),
                "xgboost": _exact_replay_flags(),
            },
            output_root=tmp_path,
        )


def test_family_transfer_empty_stage_must_reuse_native_replay_rows(tmp_path) -> None:
    candidates, replays, anchors = _family_transfer_frames()
    catalog = _family_transfer_catalog()
    cat_row = next(
        row
        for row in catalog["candidates"]
        if row["run_id"] == "g3a_cat_direct"
    )
    cat_row["survivor_role"] = "diversity"
    cat_row["blocks_by_stage"]["F2"] = []
    catalog["diversity_block_map"] = cat_row["blocks_by_stage"]
    bad = candidates["g3a_cat_direct"].copy()
    bad.loc[bad["fold_id"].eq("F2"), "prediction"] = 98.0
    candidates["g3a_cat_direct"] = bad
    configs = {
        row["run_id"]: {
            "catalog_sha256": catalog["catalog_sha256"],
            "selection_sha256": catalog["selection_sha256"],
            "blocks_by_stage": row["blocks_by_stage"],
            "selection_history_folds": catalog["selection_history"],
            "feature_schema_hashes_by_stage": row[
                "expected_schema_hashes_by_stage"
            ],
        }
        for row in catalog["candidates"]
        if row["survivor_role"] != "native"
    }

    with pytest.raises(ValueError, match="F2.*native replay"):
        evaluate_family_transfer_phase(
            candidates,
            replays,
            anchors,
            family_transfer_catalog=catalog,
            candidate_configs=configs,
            replay_metadata_flags={
                "catboost": _exact_replay_flags(),
                "xgboost": _exact_replay_flags(),
            },
            output_root=tmp_path,
        )


def test_family_transfer_allows_replay_only_catalog(tmp_path) -> None:
    _, replays, anchors = _family_transfer_frames()
    catalog = _family_transfer_catalog()
    catalog["candidates"] = [
        row for row in catalog["candidates"] if row["survivor_role"] == "native"
    ]
    catalog["direct_block_map"] = None

    paths = evaluate_family_transfer_phase(
        {},
        replays,
        anchors,
        family_transfer_catalog=catalog,
        candidate_configs={},
        replay_metadata_flags={
            "catboost": _exact_replay_flags(),
            "xgboost": _exact_replay_flags(),
        },
        output_root=tmp_path,
    )

    metrics = pd.read_csv(paths["family_metrics"])
    assert len(metrics) == 2
    assert set(metrics["row_type"]) == {"native_replay"}


def test_family_transfer_cli_loads_frozen_catalog_and_family_anchors(tmp_path) -> None:
    candidates, replays, anchors = _family_transfer_frames()
    catalog = _family_transfer_catalog()
    catalog["catalog_sha256"] = ""
    canonical = json.dumps(
        {key: value for key, value in catalog.items() if key != "catalog_sha256"},
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    catalog["catalog_sha256"] = hashlib.sha256(canonical).hexdigest()
    catalog_path = tmp_path / "family_catalog.json"
    catalog_path.write_text(json.dumps(catalog), encoding="utf-8")
    gap_path = tmp_path / "native_gap.csv"
    anchors["catboost"].loc[
        :, ["target", "fold_id", "forecast_kst_dtm", "gfs_ldaps_physical_gap"]
    ].to_csv(gap_path, index=False)
    anchor_paths = {}
    for family, frame in anchors.items():
        path = tmp_path / f"{family}_anchor.csv"
        frame.drop(columns="gfs_ldaps_physical_gap").to_csv(path, index=False)
        anchor_paths[family] = path
    artifact_root = tmp_path / "artifacts"
    for family, replay in replays.items():
        prefix = "cat" if family == "catboost" else "xgb"
        run_root = artifact_root / f"g3a_{prefix}_native_replay"
        run_root.mkdir(parents=True)
        replay.drop(columns="gfs_ldaps_physical_gap").to_parquet(
            run_root / "oof_predictions.parquet", index=False
        )
        (run_root / "candidate_config.json").write_text(
            json.dumps(
                {
                    "catalog_sha256": catalog["catalog_sha256"],
                    "selection_sha256": catalog["selection_sha256"],
                    "blocks_by_stage": next(
                        row["blocks_by_stage"]
                        for row in catalog["candidates"]
                        if row["run_id"] == f"g3a_{prefix}_native_replay"
                    ),
                    "selection_history_folds": catalog["selection_history"],
                    "feature_schema_hashes_by_stage": next(
                        row["expected_schema_hashes_by_stage"]
                        for row in catalog["candidates"]
                        if row["run_id"] == f"g3a_{prefix}_native_replay"
                    ),
                    "replay_diagnostics": _exact_replay_flags(),
                }
            ),
            encoding="utf-8",
        )
    for row in catalog["candidates"]:
        if row["survivor_role"] == "native":
            continue
        run_root = artifact_root / row["run_id"]
        run_root.mkdir(parents=True)
        candidates[row["run_id"]].drop(
            columns="gfs_ldaps_physical_gap"
        ).to_parquet(run_root / "oof_predictions.parquet", index=False)
        (run_root / "candidate_config.json").write_text(
            json.dumps(
                {
                    "catalog_sha256": catalog["catalog_sha256"],
                    "selection_sha256": catalog["selection_sha256"],
                    "blocks_by_stage": row["blocks_by_stage"],
                    "selection_history_folds": catalog["selection_history"],
                    "feature_schema_hashes_by_stage": row[
                        "expected_schema_hashes_by_stage"
                    ],
                }
            ),
            encoding="utf-8",
        )

    assert main(
        [
            "--phase",
            "family-transfer",
            "--catalog",
            str(catalog_path),
            "--artifact-root",
            str(artifact_root),
            "--cat-anchor-oof",
            str(anchor_paths["catboost"]),
            "--xgb-anchor-oof",
            str(anchor_paths["xgboost"]),
            "--lgb-anchor-oof",
            str(anchor_paths["lightgbm"]),
            "--native-gap",
            str(gap_path),
            "--output-root",
            str(tmp_path),
        ]
    ) == 0
    assert (
        tmp_path
        / "reports/analysis_runs/gbdt_g3_version_a_family_metrics.csv"
    ).is_file()

    xgb_replay_config = (
        artifact_root / "g3a_xgb_native_replay" / "candidate_config.json"
    )
    replay_payload = json.loads(xgb_replay_config.read_text(encoding="utf-8"))
    replay_payload["replay_diagnostics"]["same_training_row_fingerprint"] = False
    xgb_replay_config.write_text(json.dumps(replay_payload), encoding="utf-8")
    for filename in ("candidate_config.json", "oof_predictions.parquet"):
        (artifact_root / "g3a_xgb_direct" / filename).unlink()
    blocked_root = tmp_path / "blocked"

    assert main(
        [
            "--phase",
            "family-transfer",
            "--catalog",
            str(catalog_path),
            "--artifact-root",
            str(artifact_root),
            "--cat-anchor-oof",
            str(anchor_paths["catboost"]),
            "--xgb-anchor-oof",
            str(anchor_paths["xgboost"]),
            "--lgb-anchor-oof",
            str(anchor_paths["lightgbm"]),
            "--native-gap",
            str(gap_path),
            "--output-root",
            str(blocked_root),
        ]
    ) == 0
    blocked = pd.read_csv(
        blocked_root
        / "reports/analysis_runs/gbdt_g3_version_a_family_metrics.csv"
    )
    xgb_transfer = blocked.loc[
        blocked["run_id"].eq("g3a_xgb_direct")
    ].iloc[0]
    assert xgb_transfer["family_gate"] == "BLOCKED_REPLAY"
    assert pd.isna(xgb_transfer["component_delta_vs_actual"])
