from __future__ import annotations

from dataclasses import replace

import pytest

from seawind_portfolio.contracts import AttemptRecord, ExecutionRunRecord, ExecutionStatus
from seawind_portfolio.state import assert_transition, retry_attempt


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


def attempt(attempt_id: str = "attempt_001") -> AttemptRecord:
    return AttemptRecord(
        attempt_id=attempt_id,
        run_id="run_001",
        started_at="2026-07-30T00:00:00Z",
        ended_at="2026-07-30T00:01:00Z",
        device_contract="cuda-a100",
        environment_hash="environment",
        exit_code=1,
        failure_category="GPU_OOM",
        log_hash="logs",
    )


def test_happy_path_and_runtime_failure_transitions() -> None:
    assert_transition(ExecutionStatus.DRAFT, ExecutionStatus.CONTRACT_FROZEN)
    assert_transition(ExecutionStatus.CONTRACT_FROZEN, ExecutionStatus.RUNNING)
    assert_transition(ExecutionStatus.RUNNING, ExecutionStatus.PREDICTIONS_SEALED)
    assert_transition(ExecutionStatus.RUNNING, ExecutionStatus.TECHNICAL_FAILED)
    assert_transition(ExecutionStatus.TECHNICAL_FAILED, ExecutionStatus.RUNNING)


def test_decided_and_skipped_states_are_terminal() -> None:
    with pytest.raises(ValueError, match="transition"):
        assert_transition(ExecutionStatus.DECIDED, ExecutionStatus.RUNNING)
    with pytest.raises(ValueError, match="transition"):
        assert_transition(ExecutionStatus.UNAVAILABLE, ExecutionStatus.RUNNING)


def test_runtime_retry_keeps_run_only_under_same_execution_contract() -> None:
    previous = attempt()
    retry = attempt("attempt_002")

    assert retry_attempt(run(), retry, previous) == retry

    with pytest.raises(ValueError, match="environment"):
        retry_attempt(
            run(),
            replace(retry, environment_hash="changed"),
            previous,
        )
    with pytest.raises(ValueError, match="device"):
        retry_attempt(
            run(),
            replace(retry, device_contract="cpu"),
            previous,
        )


def test_changed_config_seed_or_feature_requires_new_run() -> None:
    previous_run = run()
    previous = attempt()
    retry = attempt("attempt_002")
    for changed in (
        replace(previous_run, config_hash="changed"),
        replace(previous_run, seed_contract="17"),
        replace(previous_run, feature_schema_hash="changed"),
    ):
        with pytest.raises(ValueError, match="new run_id"):
            retry_attempt(changed, retry, previous, original_run=previous_run)
