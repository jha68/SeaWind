from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from seawind_portfolio.contracts import (
    CycleRecord,
    EvaluationBatchRecord,
    PolicyStatus,
)
from seawind_portfolio.parents import ParentLineageType
from initialize_portfolio_cycle import initialize_cycle


def test_initialize_cycle_builds_reconstructed_parent_and_batch_skeletons(
    tmp_path: Path,
) -> None:
    expected = pd.DataFrame(
        {
            "target": ["kpx_group_1"],
            "fold_id": ["G12-F1"],
            "forecast_kst_dtm": pd.to_datetime(["2023-01-01 01:00"]),
        }
    )
    expected_path = tmp_path / "expected.parquet"
    expected.to_parquet(expected_path, index=False)
    oof_path = tmp_path / "oof.parquet"
    expected.assign(prediction=10.0).to_parquet(oof_path, index=False)
    test_path = tmp_path / "test.parquet"
    pd.DataFrame(
        {
            "target": ["kpx_group_1"],
            "forecast_kst_dtm": pd.to_datetime(["2025-01-01 01:00"]),
            "prediction": [20.0],
        }
    ).to_parquet(test_path, index=False)
    blueprint = {
        "cycle_id": "cycle_001",
        "immutable_benchmark_id": "gbdt_v93_public",
        "immutable_public_total": 0.6322882665,
        "exact_parent_package": None,
        "reconstructed_oof_path": str(oof_path),
        "reconstructed_test_path": str(test_path),
        "expected_oof_keys_path": str(expected_path),
        "exact_policy_reconstructible": False,
        "eligible_hypothesis_ids": ["T1_PHASE", "T1_G3_ADAPTER", "T1_G1_GRAFT"],
        "max_independent_hypotheses": 3,
        "fold_schema_version": "rolling_3fold_v3_frozen",
        "scorer_version": "PORTFOLIO_METRIC_SCHEMA_V1",
        "metric_schema_version": "PORTFOLIO_METRIC_SCHEMA_V1",
        "cohort_schema_version": "PORTFOLIO_COHORT_SCHEMA_V1",
        "operational_day_schema_version": "KST_0100_TO_NEXT_0000_V1",
        "pre_f3_selection_rule": {"metric": "nested_mean"},
        "parent_selection_rule": {"axis_priority": ["G3", "PHASE", "G1"]},
        "combination_policy": {"module_subset": ["G3", "PHASE", "G1"]},
        "code_commit": "abc123",
        "environment_lock_hash": "env",
        "feature_schema_hash": "features",
        "stage1_screen": {"score_source": "F1_ONLY"},
        "construction_candidate": {
            "candidate_policy_id": "P1_TABM_CANDIDATE",
            "protocol_id": "NESTED",
            "fold_ids": {
                "F1": "G12-F1",
                "F2": "G12-F2",
                "F3": "G12-F3",
            },
            "target_scope": ["kpx_group_1"],
            "seed_or_aggregate": "seed_42",
        },
    }
    blueprint_path = tmp_path / "blueprint.json"
    blueprint_path.write_text(json.dumps(blueprint), encoding="utf-8")
    gates_path = tmp_path / "gates.json"
    gates_path.write_text(
        json.dumps({"calibration_id": "gates-v1", "sealed": True}),
        encoding="utf-8",
    )
    output = tmp_path / "cycle"

    initialized = initialize_cycle(blueprint_path, gates_path, output_root=output)

    assert isinstance(initialized.cycle, CycleRecord)
    assert (
        initialized.parent.lineage_type
        is ParentLineageType.RECONSTRUCTED_APPROXIMATION
    )
    assert initialized.parent.policy.status is PolicyStatus.SEALED
    assert set(initialized.batch_records) == {"F1", "F2", "F3"}
    assert all(
        isinstance(record, EvaluationBatchRecord)
        for record in initialized.batch_records.values()
    )
    assert all(
        len(record.expected_prediction_slots) == 2
        for record in initialized.batch_records.values()
    )
    assert (
        initialized.batch_records["F2"]
        .expected_prediction_slots[1]
        .fold_id
        == "G12-F2"
    )
    assert (output / "inference_context" / "authorized").is_dir()
    assert (output / "evaluation_labels" / "restricted").is_dir()
    assert (output / "cycle_root_manifest.json").is_file()
