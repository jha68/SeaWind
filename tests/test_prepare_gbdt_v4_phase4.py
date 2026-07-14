from __future__ import annotations

import pandas as pd
import pytest

from prepare_gbdt_v4_phase4 import (
    CONFIRMATORY_RUNS,
    build_pending_registry_record,
    compose_confirmatory_frames,
    error_class_migration,
    rank_submit_queue,
    submit_ready_decision,
    validate_one_factor_replacement,
    write_confirmatory_submission,
)


def test_phase4_catalog_has_three_complete_single_factor_specs() -> None:
    assert [spec.run_id for spec in CONFIRMATORY_RUNS] == [
        "gbdt_v4_confirm_g3_xgb_a250",
        "gbdt_v4_confirm_g2_cat_a185",
        "gbdt_v4_confirm_g1_lgb_b010",
    ]
    assert len({spec.target for spec in CONFIRMATORY_RUNS}) == 3
    for spec in CONFIRMATORY_RUNS:
        assert spec.information_role == "confirmatory"
        assert spec.hypothesis_id
        assert spec.contrast_run_id
        assert spec.changed_factor
        assert spec.question
        assert len(spec.possible_outcomes) == 3
        assert spec.decision_unlocked
        assert spec.next_if_positive
        assert spec.next_if_neutral
        assert spec.next_if_negative


def test_one_factor_guard_accepts_same_family_same_weight_replacement() -> None:
    removed, added = validate_one_factor_replacement(
        {"cat_anchor": 0.7, "xgb_anchor": 0.1, "lgb_old": 0.2},
        {"cat_anchor": 0.7, "xgb_anchor": 0.1, "lgb_new": 0.2},
        {"cat_anchor": "catboost", "xgb_anchor": "xgboost", "lgb_old": "lightgbm", "lgb_new": "lightgbm"},
    )

    assert removed == "lgb_old"
    assert added == "lgb_new"


def test_one_factor_guard_rejects_weight_and_source_change_together() -> None:
    with pytest.raises(ValueError, match="same weight"):
        validate_one_factor_replacement(
            {"cat_anchor": 0.7, "lgb_old": 0.3},
            {"cat_anchor": 0.6, "lgb_new": 0.4},
            {"cat_anchor": "catboost", "lgb_old": "lightgbm", "lgb_new": "lightgbm"},
        )


def test_submit_ready_requires_core_gate_and_information_value() -> None:
    assert submit_ready_decision(
        core_gate="PASS",
        parent_hash="a" * 64,
        candidate_hash="b" * 64,
        decisions_unlocked=2,
    ) == ("READY", [])

    decision, reasons = submit_ready_decision(
        core_gate="FAIL",
        parent_hash="a" * 64,
        candidate_hash="a" * 64,
        decisions_unlocked=0,
    )
    assert decision == "HOLD"
    assert reasons == ["core_gate", "submission_hash", "decision_value"]


def test_error_class_migration_counts_rows_moving_toward_ficr_boundaries() -> None:
    frame = pd.DataFrame(
        {
            "actual": [100.0, 100.0, 100.0, 5.0],
            "parent_prediction": [91.0, 93.0, 96.0, 5.0],
            "candidate_prediction": [93.0, 95.0, 97.0, 5.0],
        }
    )

    migration = error_class_migration(frame, capacity=100.0)

    assert migration["official_rows"] == 3
    assert migration["to_within_8"] == 1
    assert migration["to_within_6"] == 1
    assert migration["away_from_within_8"] == 0
    assert migration["away_from_within_6"] == 0


def test_pending_registry_record_contains_information_first_fields() -> None:
    spec = CONFIRMATORY_RUNS[0]

    record = build_pending_registry_record(spec, "c" * 64)

    assert record["submission_id"] == "pending"
    assert record["run_id"] == spec.run_id
    assert record["parent_run_id"] == "gbdt_weighted_ensemble_v3"
    assert record["changed_target"] == spec.target
    assert record["actual_total_score"] is None
    assert record["actual_one_minus_nmae"] is None
    assert record["actual_ficr"] is None
    for field in (
        "question",
        "possible_outcomes",
        "decision_unlocked",
        "next_if_positive",
        "next_if_neutral",
        "next_if_negative",
    ):
        assert record[field]


def _toy_oof(offset: float) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "target": target,
                "fold_id": f"{target}-F1",
                "forecast_kst_dtm": "2024-01-01 00:00:00",
                "actual": 100.0,
                "prediction": 10.0 + offset,
            }
            for target in ("kpx_group_1", "kpx_group_2", "kpx_group_3")
        ]
    )


def _toy_submission(offset: float) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "forecast_id": [1],
            "forecast_kst_dtm": ["2025-01-01 01:00:00"],
            "kpx_group_1": [10.0 + offset],
            "kpx_group_2": [20.0 + offset],
            "kpx_group_3": [30.0 + offset],
        }
    )


def test_confirmatory_composition_preserves_non_target_parent_predictions() -> None:
    spec = CONFIRMATORY_RUNS[2]
    source_oof = {
        run_id: _toy_oof(float(index * 10))
        for index, run_id in enumerate(spec.source_weights, start=1)
    }
    source_submit = {
        run_id: _toy_submission(float(index * 10))
        for index, run_id in enumerate(spec.source_weights, start=1)
    }

    candidate_oof, candidate_submit = compose_confirmatory_frames(
        spec,
        _toy_oof(0.0),
        _toy_submission(0.0),
        source_oof,
        source_submit,
    )

    untouched = candidate_oof[~candidate_oof["target"].eq(spec.target)]
    assert untouched["prediction"].tolist() == [10.0, 10.0]
    assert candidate_submit["kpx_group_2"].tolist() == [20.0]
    assert candidate_submit["kpx_group_3"].tolist() == [30.0]
    expected = sum(
        source_oof[run_id].loc[source_oof[run_id]["target"].eq(spec.target), "prediction"].iloc[0] * weight
        for run_id, weight in spec.source_weights.items()
    )
    assert candidate_oof.loc[candidate_oof["target"].eq(spec.target), "prediction"].iloc[0] == pytest.approx(expected)


def test_submit_queue_contains_only_ready_runs_in_meta_gain_order() -> None:
    rows = [
        {"run_id": "hold", "submit_readiness": "HOLD", "meta_target_balanced_robust_delta": 0.9},
        {"run_id": "ready-low", "submit_readiness": "READY", "meta_target_balanced_robust_delta": 0.001},
        {"run_id": "ready-high", "submit_readiness": "READY", "meta_target_balanced_robust_delta": 0.002},
    ]

    queue = rank_submit_queue(rows)

    assert queue["run_id"].tolist() == ["ready-high", "ready-low"]
    assert queue["submission_priority"].tolist() == [1, 2]


def test_submission_writer_preserves_non_target_parent_tokens(tmp_path) -> None:
    parent_path = tmp_path / "parent.csv"
    output_path = tmp_path / "candidate.csv"
    parent = pd.DataFrame(
        {
            "forecast_id": ["forecast_0001"],
            "forecast_kst_dtm": ["2025-01-01 01:00:00"],
            "kpx_group_1": ["0.12345678901234567"],
            "kpx_group_2": ["0.23456789012345678"],
            "kpx_group_3": ["0.34567890123456789"],
        }
    )
    parent.to_csv(parent_path, index=False, encoding="utf-8-sig")
    candidate = parent.copy()
    candidate["kpx_group_2"] = [99.5]

    written = write_confirmatory_submission(
        parent_path,
        candidate,
        target="kpx_group_2",
        output_path=output_path,
    )

    raw_parent = pd.read_csv(parent_path, dtype=str, encoding="utf-8-sig")
    raw_output = pd.read_csv(output_path, dtype=str, encoding="utf-8-sig")
    assert raw_output["kpx_group_1"].tolist() == raw_parent["kpx_group_1"].tolist()
    assert raw_output["kpx_group_3"].tolist() == raw_parent["kpx_group_3"].tolist()
    assert written["kpx_group_2"].tolist() == [99.5]
