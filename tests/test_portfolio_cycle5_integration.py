from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from seawind_portfolio.tabm_base_sealing import seal_tabm_stage_batch


def _key(target: str, fold_id: str) -> dict[str, object]:
    return {
        "protocol_id": "nested",
        "target": target,
        "fold_id": fold_id,
        "forecast_kst_dtm": pd.to_datetime(
            ["2023-01-01 01:00"]
        ).tz_localize("Asia/Seoul"),
    }


def _cycle_fixture(root: Path) -> Path:
    (root / "parent_package").mkdir(parents=True)
    parent = pd.concat(
        [
            pd.DataFrame({**_key("kpx_group_1", "G12-F1"), "prediction": 40.0}),
            pd.DataFrame({**_key("kpx_group_2", "G12-F1"), "prediction": 50.0}),
        ],
        ignore_index=True,
    )
    parent.to_parquet(root / "parent_package" / "oof_predictions.parquet")
    batch_root = root / "registries" / "evaluation_batches"
    batch_root.mkdir(parents=True)
    batch = {
        "evaluation_batch_id": "cycle_005_f1",
        "cycle_id": "cycle_005",
        "stage_id": "F1",
        "expected_prediction_slots": [
            {
                "candidate_policy_id": "P0",
                "protocol_id": "nested",
                "fold_id": "F1",
                "target_scope": ["kpx_group_1", "kpx_group_2"],
                "seed_or_aggregate": "frozen_parent",
            },
            {
                "candidate_policy_id": "P1",
                "protocol_id": "NESTED",
                "fold_id": "G12-F1",
                "target_scope": ["kpx_group_1"],
                "seed_or_aggregate": "seed_42",
            },
        ],
        "produced_artifact_ids": [],
        "terminal_slot_statuses": {},
        "unavailable_policy_ids": [],
        "not_eligible_policy_ids": [],
        "batch_status": "CONTRACT_FROZEN",
        "batch_sealed_at": None,
        "metrics_released_at": None,
    }
    (batch_root / "cycle_005_f1.json").write_text(json.dumps(batch))
    candidate = pd.DataFrame(
        {
            **_key("kpx_group_1", "G12-F1"),
            "model_raw_prediction": 41.0,
            "preclip_prediction": 41.0,
            "final_prediction": 41.0,
            "clipping_delta": 0.0,
            "fallback_reason": "NONE",
        }
    )
    candidate_path = root / "candidate.parquet"
    candidate.to_parquet(candidate_path)
    return candidate_path


def test_f1_batch_seals_parent_and_candidate_before_metrics(tmp_path: Path) -> None:
    candidate = _cycle_fixture(tmp_path)

    result = seal_tabm_stage_batch(
        cycle_root=tmp_path,
        stage_id="F1",
        candidate_source=candidate,
        source_run_id="remote_run_002",
    )

    assert result.batch_record.batch_status.value == "BATCH_SEALED"
    assert result.batch_record.metrics_released_at is None
    assert len(result.batch_record.produced_artifact_ids) == 2
    assert result.candidate_sealed_path.is_file()
    assert result.parent_sealed_path.is_file()


def test_individual_candidate_file_cannot_release_incomplete_batch(
    tmp_path: Path,
) -> None:
    candidate = _cycle_fixture(tmp_path)
    candidate.unlink()

    with pytest.raises(FileNotFoundError):
        seal_tabm_stage_batch(
            cycle_root=tmp_path,
            stage_id="F1",
            candidate_source=candidate,
            source_run_id="remote_run_002",
        )
    assert not (
        tmp_path
        / "registries"
        / "evaluation_batches"
        / "cycle_005_f1_sealed.json"
    ).exists()
