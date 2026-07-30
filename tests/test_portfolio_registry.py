from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from seawind_portfolio.contracts import (
    AttemptOutputRecord,
    AttemptOutputRole,
    AttemptRecord,
    CycleRecord,
    ExecutionRunRecord,
    ExecutionStatus,
    PredictionArtifactRecord,
)
from seawind_portfolio.registry import RegistryStore


def cycle() -> CycleRecord:
    return CycleRecord(
        cycle_id="cycle_001",
        cycle_contract_hash="cycle-contract",
        frozen_parent_policy_id="parent",
        eligible_hypothesis_ids=("T1_G3",),
        fold_schema_version="fold-v1",
        scorer_version="score-v1",
        gate_calibration_hash="gate-hash",
        metric_schema_version="metric-v1",
        cohort_schema_version="cohort-v1",
        operational_day_schema_version="day-v1",
        pre_f3_selection_rule_hash="selection-hash",
        parent_selection_rule_hash="parent-rule",
        combination_policy_hash="combination-hash",
        label_access_manifest_hash="label-access",
        status=ExecutionStatus.CONTRACT_FROZEN,
    )


def run() -> ExecutionRunRecord:
    return ExecutionRunRecord(
        run_id="run_001",
        hypothesis_id="T1_G3",
        model_family="G3_BAYESIAN",
        code_commit="abc123",
        config_hash="config",
        environment_lock_hash="environment",
        feature_schema_hash="features",
        input_data_manifest_hash="data",
        inference_context_manifest_hash="context",
        feature_cutoff="2024-01-01T00:00:00Z",
        seed_contract="MEAN_17_42_73",
        replay_mode="EXACT",
        label_access_manifest_hash="label-access",
        execution_status=ExecutionStatus.DRAFT,
    )


def artifact(artifact_id: str, fold_id: str, seed: str) -> PredictionArtifactRecord:
    return PredictionArtifactRecord(
        artifact_id=artifact_id,
        run_id="run_001",
        protocol_id="nested",
        fold_id=fold_id,
        target_scope=("G3",),
        seed_or_aggregate=seed,
        row_key_hash=f"keys-{fold_id}",
        canonical_content_hash=f"content-{artifact_id}",
        file_sha256=f"file-{artifact_id}",
        parent_prediction_hash="parent-prediction",
        identity_mode="EXACT",
        identity_max_abs_delta=0.0,
        identity_row_count=100,
        identity_content_parity=True,
        sealed_at="2026-07-30T01:00:00Z",
    )


def test_normalized_records_keep_many_artifacts_outside_run(tmp_path: Path) -> None:
    store = RegistryStore(tmp_path)
    store.create(cycle())
    store.create(run())
    artifacts = (
        artifact("artifact_f1_17", "F1", "17"),
        artifact("artifact_f2_42", "F2", "42"),
        artifact("artifact_f3_aggregate", "F3", "aggregate"),
    )
    for item in artifacts:
        store.create(item)

    loaded_run = store.get("runs", "run_001")
    assert isinstance(loaded_run, ExecutionRunRecord)
    assert loaded_run.run_id == "run_001"
    assert [
        store.get("prediction_artifacts", item.artifact_id)
        for item in artifacts
    ] == list(artifacts)


def test_attempt_has_multiple_separate_output_records(tmp_path: Path) -> None:
    store = RegistryStore(tmp_path)
    attempt = AttemptRecord(
        attempt_id="attempt_001",
        run_id="run_001",
        started_at="2026-07-30T00:00:00Z",
        ended_at="2026-07-30T01:00:00Z",
        device_contract="cuda-a100",
        environment_hash="environment",
        exit_code=0,
        failure_category=None,
        log_hash="logs",
    )
    store.create(attempt)
    outputs = (
        AttemptOutputRecord(
            attempt_id=attempt.attempt_id,
            artifact_id="prediction",
            output_role=AttemptOutputRole.PREDICTION,
        ),
        AttemptOutputRecord(
            attempt_id=attempt.attempt_id,
            artifact_id="checkpoint",
            output_role=AttemptOutputRole.CHECKPOINT,
        ),
        AttemptOutputRecord(
            attempt_id=attempt.attempt_id,
            artifact_id="diagnostic",
            output_role=AttemptOutputRole.DIAGNOSTIC,
        ),
    )
    for output in outputs:
        store.create(output)

    assert len(list((tmp_path / "registries" / "attempt_outputs").glob("*.json"))) == 3


def test_run_transitions_are_append_only_revisions(tmp_path: Path) -> None:
    store = RegistryStore(tmp_path)
    store.create(run())

    frozen = store.transition_run("run_001", ExecutionStatus.CONTRACT_FROZEN)
    running = store.transition_run("run_001", ExecutionStatus.RUNNING)

    assert frozen.execution_status is ExecutionStatus.CONTRACT_FROZEN
    assert running.execution_status is ExecutionStatus.RUNNING
    revisions = sorted((tmp_path / "registries" / "runs" / "run_001").glob("*.json"))
    assert len(revisions) == 3
    assert store.get("runs", "run_001") == running


def test_cycle_root_hash_detects_record_tampering(tmp_path: Path) -> None:
    store = RegistryStore(tmp_path)
    store.create(cycle())
    store.create(run())
    expected = store.seal_root_manifest("cycle_001")
    assert store.validate_root_manifest("cycle_001")

    run_path = sorted(
        (tmp_path / "registries" / "runs" / "run_001").glob("*.json")
    )[-1]
    payload = json.loads(run_path.read_text(encoding="utf-8"))
    payload["config_hash"] = "tampered"
    run_path.write_text(json.dumps(payload), encoding="utf-8")

    assert store.root_hash("cycle_001") != expected
    with pytest.raises(ValueError, match="root manifest"):
        store.validate_root_manifest("cycle_001")


def test_duplicate_immutable_record_is_rejected(tmp_path: Path) -> None:
    store = RegistryStore(tmp_path)
    store.create(cycle())
    with pytest.raises(FileExistsError, match="immutable"):
        store.create(replace(cycle(), scorer_version="changed"))

