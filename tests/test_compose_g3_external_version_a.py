from __future__ import annotations

import pandas as pd
import pytest

from compose_g3_external_version_a import (
    CONFIRMATION_BOOTSTRAP_REPLICATES,
    CONFIRMATION_BOOTSTRAP_SEED,
    FAMILY_SLOT_WEIGHTS,
    assert_nested_anchor_parity,
    branch_open_decision,
    composition_gate,
    evaluate_composition_phase,
    evaluate_confirmation_phase,
    fixed_slot_gate,
    forward_nested_weights,
    historical_fold_month_distribution_guard,
    main,
    replace_family_slots,
    replace_test_family_slots,
    paired_day_block_bootstrap,
)


def _g3_oof(predictions: list[float]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "target": ["kpx_group_3"] * len(predictions),
            "fold_id": [f"G3-F{index + 1}" for index in range(len(predictions))],
            "forecast_kst_dtm": pd.date_range(
                "2023-07-01", periods=len(predictions), freq="h"
            ),
            "actual": [50.0] * len(predictions),
            "prediction": predictions,
            "capacity": [100.0] * len(predictions),
        }
    )


def test_single_slot_replacement_uses_frozen_weight() -> None:
    ensemble = _g3_oof([40.0, 50.0, 60.0])
    cat_anchor = _g3_oof([30.0, 40.0, 50.0])
    cat_candidate = _g3_oof([40.0, 30.0, 70.0])

    result = replace_family_slots(
        ensemble,
        anchors={"catboost": cat_anchor},
        candidates={"catboost": cat_candidate},
        weights=FAMILY_SLOT_WEIGHTS,
    )

    assert result["prediction"].tolist() == pytest.approx([46.0, 44.0, 72.0])
    assert ensemble["prediction"].tolist() == [40.0, 50.0, 60.0]


def test_lgb_and_cat_replacements_are_additive_before_clipping() -> None:
    ensemble = _g3_oof([90.0, 5.0])
    cat_anchor = _g3_oof([50.0, 50.0])
    cat_candidate = _g3_oof([70.0, 30.0])
    lgb_anchor = _g3_oof([30.0, 30.0])
    lgb_candidate = _g3_oof([70.0, 0.0])

    result = replace_family_slots(
        ensemble,
        anchors={"catboost": cat_anchor, "lightgbm": lgb_anchor},
        candidates={"catboost": cat_candidate, "lightgbm": lgb_candidate},
        weights=FAMILY_SLOT_WEIGHTS,
    )

    assert result["prediction"].tolist() == pytest.approx([100.0, 0.0])


def test_full_oof_keeps_g1_and_g2_rows_byte_equivalent() -> None:
    g3 = _g3_oof([40.0])
    other = pd.DataFrame(
        {
            "target": ["kpx_group_1", "kpx_group_2"],
            "fold_id": ["G12-F1", "G12-F1"],
            "forecast_kst_dtm": pd.to_datetime(
                ["2023-01-01 00:00:00", "2023-01-01 00:00:00"]
            ),
            "actual": [10.0, 20.0],
            "prediction": [11.123456789, 19.987654321],
            "capacity": [100.0, 100.0],
        }
    )
    ensemble = pd.concat([other, g3], ignore_index=True)
    anchor = _g3_oof([30.0])
    candidate = _g3_oof([50.0])

    result = replace_family_slots(
        ensemble,
        anchors={"lightgbm": anchor},
        candidates={"lightgbm": candidate},
        weights=FAMILY_SLOT_WEIGHTS,
    )

    for target in ("kpx_group_1", "kpx_group_2"):
        before = ensemble.loc[ensemble["target"].eq(target), "prediction"].map(str)
        after = result.loc[result["target"].eq(target), "prediction"].map(str)
        assert before.reset_index(drop=True).equals(after.reset_index(drop=True))


def test_nested_candidate_and_anchor_require_identical_f2_f3_keys() -> None:
    anchor = _g3_oof([40.0, 50.0, 60.0])
    candidate = anchor.assign(prediction=[45.0, 55.0, 65.0])

    assert_nested_anchor_parity(candidate, anchor, folds=("F2", "F3"))
    with pytest.raises(ValueError, match="keys"):
        assert_nested_anchor_parity(
            candidate.iloc[:-1], anchor, folds=("F2", "F3")
        )


def test_f2_branch_opening_uses_f1_history_only() -> None:
    history = pd.DataFrame(
        {
            "family": ["catboost", "catboost", "lightgbm", "lightgbm"],
            "fold_id": ["F1", "F2", "F1", "F2"],
            "official_score_delta": [0.001, -1.0, 0.002, -1.0],
        }
    )
    poisoned = history.copy()
    poisoned.loc[poisoned["fold_id"].eq("F2"), "official_score_delta"] = 1.0

    assert branch_open_decision(history, evaluation_fold="F2")
    assert branch_open_decision(poisoned, evaluation_fold="F2")


def test_branch_requires_every_requested_single_slot_to_be_nonnegative() -> None:
    history = pd.DataFrame(
        {
            "family": ["catboost", "lightgbm"],
            "fold_id": ["F1", "F1"],
            "official_score_delta": [0.001, -0.00001],
        }
    )

    assert not branch_open_decision(history, evaluation_fold="F2")


def test_family_specific_slot_thresholds() -> None:
    assert fixed_slot_gate("lightgbm", 0.00011)
    assert not fixed_slot_gate("xgboost", 0.00011)
    assert not fixed_slot_gate("catboost", 0.00011)


def test_final_composition_gate_requires_score_ficr_and_both_folds() -> None:
    passing = {
        "portfolio_score_delta": 0.0003,
        "portfolio_ficr_delta": 0.000001,
        "f2_portfolio_score_delta": 0.0,
        "f3_portfolio_score_delta": 0.0001,
        "worst_hard_cohort_delta": -0.002,
        "prediction_volume_shift": 0.05,
    }

    assert composition_gate(passing) == "PASS"
    assert (
        composition_gate({**passing, "portfolio_ficr_delta": -0.000001})
        == "FAIL_POOLED_FICR"
    )
    assert (
        composition_gate({**passing, "f2_portfolio_score_delta": -0.000001})
        == "FAIL_CONFIRMATORY_DIRECTION"
    )


def test_composition_phase_writes_lgb_cat_and_nested_combination(tmp_path) -> None:
    ensemble = _g3_oof([80.0, 80.0, 80.0])
    ensemble["actual"] = 100.0
    ensemble["gfs_ldaps_physical_gap"] = [1.0, 2.0, 3.0]
    anchors = {
        "lightgbm": _g3_oof([60.0, 60.0, 60.0]),
        "catboost": _g3_oof([60.0, 60.0, 60.0]),
        "xgboost": _g3_oof([60.0, 60.0, 60.0]),
    }
    candidates = {
        "lightgbm": _g3_oof([100.0, 100.0, 100.0]),
        "catboost": _g3_oof([60.0, 60.0, 100.0]),
    }
    for frame in [*anchors.values(), *candidates.values()]:
        frame["actual"] = 100.0
    test_ensemble = pd.DataFrame(
        {
            "forecast_id": ["forecast_0001", "forecast_0002"],
            "forecast_kst_dtm": pd.to_datetime(
                ["2025-01-01 01:00:00", "2025-01-01 02:00:00"]
            ),
            "target": ["kpx_group_3", "kpx_group_3"],
            "prediction": [80.0, 80.0],
        }
    )
    test_anchors = {
        family: test_ensemble.assign(prediction=60.0) for family in anchors
    }
    test_candidates = {
        "lightgbm": test_ensemble.assign(prediction=100.0),
        "catboost": test_ensemble.assign(prediction=100.0),
    }

    paths = evaluate_composition_phase(
        ensemble,
        anchors,
        candidates,
        output_root=tmp_path,
        ensemble_test=test_ensemble,
        family_anchor_test=test_anchors,
        family_candidate_test=test_candidates,
    )

    metrics = pd.read_csv(paths["composition_metrics"])
    distribution = pd.read_csv(paths["distribution_audit"])
    decision = pd.read_json(paths["decision"], typ="series")
    assert {"lgb_only", "cat_only", "cat_lgb"}.issubset(
        set(metrics["composition"])
    )
    assert "cat_lgb_weighted" in set(metrics["composition"])
    combined = metrics.set_index("composition").loc["cat_lgb"]
    assert bool(combined["f2_branch_open"])
    assert bool(combined["f3_branch_open"])
    assert decision["submission_authorized"] == False  # noqa: E712
    assert set(decision["weight_search"]) == {"F2", "F3", "FINAL"}
    assert "test" in set(distribution["split"])
    assert "test_distribution" in decision
    assert not list(tmp_path.rglob("*_submit.csv"))


def test_paired_day_block_bootstrap_is_frozen_deterministic_and_paired() -> None:
    anchor = _g3_oof([80.0, 80.0, 80.0])
    candidate = anchor.assign(prediction=[79.0, 78.0, 77.0])
    first = paired_day_block_bootstrap(candidate, anchor)
    second = paired_day_block_bootstrap(candidate, anchor)

    assert CONFIRMATION_BOOTSTRAP_REPLICATES == 1000
    assert CONFIRMATION_BOOTSTRAP_SEED == 20260718
    assert first == second
    assert first["replicates"] == 1000
    assert first["paired_rows"] == 2
    assert first["score_delta_positive_rate"] >= 0.0


def test_a5_confirmation_keeps_g1_g2_exact_and_never_writes_submit(tmp_path) -> None:
    g3 = _g3_oof([80.0, 80.0, 80.0])
    g3["actual"] = 100.0
    g3["gfs_ldaps_physical_gap"] = [1.0, 2.0, 3.0]
    other = pd.DataFrame(
        {
            "target": ["kpx_group_1", "kpx_group_2"],
            "fold_id": ["G12-F2", "G12-F3"],
            "forecast_kst_dtm": pd.to_datetime(
                ["2023-07-01 00:00:00", "2023-07-01 01:00:00"]
            ),
            "actual": [50.0, 50.0],
            "prediction": [49.123456789, 50.987654321],
            "capacity": [100.0, 100.0],
            "gfs_ldaps_physical_gap": [float("nan"), float("nan")],
        }
    )
    ensemble = pd.concat([other, g3], ignore_index=True)
    cat_anchor = _g3_oof([60.0, 60.0, 60.0]).assign(actual=100.0)
    confirmations = {
        "g3a_cat_diversity_confirm_control_seed_42_current_env": _g3_oof(
            [60.0, 60.0, 100.0]
        ).assign(actual=100.0),
        "g3a_cat_diversity_confirm_seed_20260718": _g3_oof(
            [60.0, 60.0, 99.0]
        ).assign(actual=100.0),
    }

    paths = evaluate_confirmation_phase(
        ensemble,
        cat_anchor,
        confirmations,
        output_root=tmp_path,
    )

    metrics = pd.read_csv(paths["confirmation_metrics"])
    decision = pd.read_json(paths["confirmation_decision"], typ="series")
    assert set(metrics["run_id"]) == set(confirmations)
    assert decision["status"] == "A5_COMPLETE"
    assert decision["forecast_run_count"] == 2
    assert decision["bootstrap_replicates"] == 1000
    assert decision["submission_authorized"] == False  # noqa: E712
    assert not list(tmp_path.rglob("*_submit.csv"))


def test_fold_month_guard_blocks_single_month_even_when_global_shift_is_small() -> None:
    historical = pd.DataFrame(
        {
            "split": ["oof"] * 6,
            "prediction_volume_shift": [-0.01, 0.00, 0.01, -0.02, 0.02, 0.00],
            "upper_tail_frequency_shift": [0.00, 0.01, -0.01, 0.00, 0.01, 0.00],
        }
    )
    test = pd.DataFrame(
        {
            "split": ["test", "test"],
            "year_month": ["2025-01", "2025-02"],
            "prediction_volume_shift": [0.02, -0.06],
            "upper_tail_frequency_shift": [0.01, 0.00],
        }
    )

    result = historical_fold_month_distribution_guard(historical, test)

    assert result["guard"] == "FAIL_TEST_FOLD_MONTH_DISTRIBUTION"
    assert result["failed_months"] == ["2025-02"]
    assert result["volume_abs_limit"] == pytest.approx(0.045)


def test_composition_cli_loads_frozen_a1_a3_artifacts(tmp_path) -> None:
    ensemble = _g3_oof([80.0, 80.0, 80.0])
    ensemble["actual"] = 100.0
    ensemble_path = tmp_path / "ensemble.csv"
    ensemble.drop(columns="capacity").to_csv(ensemble_path, index=False)
    artifact_root = tmp_path / "artifacts"
    artifact_root.mkdir()
    paths: dict[str, object] = {}
    for name, predictions in {
        "lgb_anchor": [60.0, 60.0, 60.0],
        "cat_anchor": [60.0, 60.0, 60.0],
        "xgb_anchor": [60.0, 60.0, 60.0],
        "lgb_candidate": [100.0, 100.0, 100.0],
        "cat_candidate": [60.0, 60.0, 100.0],
    }.items():
        frame = _g3_oof(predictions)
        frame["actual"] = 100.0
        path = artifact_root / f"{name}.parquet"
        frame.drop(columns="capacity").to_parquet(path, index=False)
        paths[name] = path
    native_gap = ensemble.loc[
        :, ["target", "fold_id", "forecast_kst_dtm"]
    ].assign(uv_gap=[1.0, 2.0, 3.0])
    native_gap_path = tmp_path / "native_gap.csv"
    native_gap.to_csv(native_gap_path, index=False)

    assert (
        main(
            [
                "--ensemble-oof",
                str(ensemble_path),
                "--lgb-anchor-oof",
                str(paths["lgb_anchor"]),
                "--cat-anchor-oof",
                str(paths["cat_anchor"]),
                "--xgb-anchor-oof",
                str(paths["xgb_anchor"]),
                "--lgb-candidate-oof",
                str(paths["lgb_candidate"]),
                "--cat-candidate-oof",
                str(paths["cat_candidate"]),
                "--native-gap",
                str(native_gap_path),
                "--output-root",
                str(tmp_path),
                "--skip-test-audit",
            ]
        )
        == 0
    )
    assert (
        tmp_path
        / "reports/analysis_runs/gbdt_g3_version_a_composition_metrics.csv"
    ).is_file()


def test_forward_weight_selection_does_not_read_evaluation_fold() -> None:
    ensemble = _g3_oof([80.0, 80.0, 80.0])
    ensemble["actual"] = 100.0
    anchors = {
        "lightgbm": _g3_oof([60.0, 60.0, 60.0]),
        "catboost": _g3_oof([60.0, 60.0, 60.0]),
        "xgboost": _g3_oof([60.0, 60.0, 60.0]),
    }
    candidates = {
        "lightgbm": _g3_oof([100.0, 100.0, 100.0]),
        "catboost": _g3_oof([100.0, 100.0, 100.0]),
    }
    for frame in [*anchors.values(), *candidates.values()]:
        frame["actual"] = 100.0

    before = forward_nested_weights(
        ensemble, anchors, candidates, evaluation_stage="F2", material_floor=0.0
    )
    candidates["catboost"].loc[
        candidates["catboost"]["fold_id"].eq("G3-F2"), "prediction"
    ] = 0.0
    candidates["lightgbm"].loc[
        candidates["lightgbm"]["fold_id"].eq("G3-F2"), "prediction"
    ] = 0.0
    after = forward_nested_weights(
        ensemble, anchors, candidates, evaluation_stage="F2", material_floor=0.0
    )

    assert before == after
    assert before is not None
    assert sum(before.values()) == pytest.approx(1.0)


def test_test_slot_replacement_uses_same_clipping_contract() -> None:
    ensemble = pd.DataFrame(
        {
            "forecast_id": ["forecast_0001", "forecast_0002"],
            "forecast_kst_dtm": pd.to_datetime(
                ["2025-01-01 01:00:00", "2025-01-01 02:00:00"]
            ),
            "target": ["kpx_group_3", "kpx_group_3"],
            "prediction": [90.0, 5.0],
            "kpx_group_1": [11.0, 12.0],
            "kpx_group_2": [21.0, 22.0],
            "kpx_group_3": [90.0, 5.0],
        }
    )
    anchors = {
        "catboost": ensemble.assign(prediction=[50.0, 50.0]),
        "lightgbm": ensemble.assign(prediction=[30.0, 30.0]),
    }
    candidates = {
        "catboost": ensemble.assign(prediction=[70.0, 30.0]),
        "lightgbm": ensemble.assign(prediction=[70.0, 0.0]),
    }

    result = replace_test_family_slots(
        ensemble,
        anchors=anchors,
        candidates=candidates,
        capacity=100.0,
    )

    assert result["prediction"].tolist() == pytest.approx([100.0, 0.0])
    assert result["kpx_group_3"].tolist() == pytest.approx([100.0, 0.0])
    assert result["kpx_group_1"].tolist() == [11.0, 12.0]
    assert result["kpx_group_2"].tolist() == [21.0, 22.0]
