"""Execution and retry state contracts."""

from __future__ import annotations

from .contracts import AttemptRecord, ExecutionRunRecord, ExecutionStatus

ALLOWED_EXECUTION_TRANSITIONS: dict[ExecutionStatus, frozenset[ExecutionStatus]] = {
    ExecutionStatus.DRAFT: frozenset(
        {
            ExecutionStatus.CONTRACT_FROZEN,
            ExecutionStatus.CANCELLED,
            ExecutionStatus.UNAVAILABLE,
        }
    ),
    ExecutionStatus.CONTRACT_FROZEN: frozenset(
        {
            ExecutionStatus.RUNNING,
            ExecutionStatus.CANCELLED,
            ExecutionStatus.UNAVAILABLE,
        }
    ),
    ExecutionStatus.RUNNING: frozenset(
        {
            ExecutionStatus.PREDICTIONS_SEALED,
            ExecutionStatus.TECHNICAL_FAILED,
            ExecutionStatus.CANCELLED,
            ExecutionStatus.UNAVAILABLE,
        }
    ),
    ExecutionStatus.PREDICTIONS_SEALED: frozenset(
        {ExecutionStatus.SCORED, ExecutionStatus.TECHNICAL_FAILED}
    ),
    ExecutionStatus.SCORED: frozenset(
        {ExecutionStatus.AUDITED, ExecutionStatus.TECHNICAL_FAILED}
    ),
    ExecutionStatus.AUDITED: frozenset({ExecutionStatus.DECIDED}),
    ExecutionStatus.TECHNICAL_FAILED: frozenset(
        {
            ExecutionStatus.RUNNING,
            ExecutionStatus.CANCELLED,
            ExecutionStatus.UNAVAILABLE,
        }
    ),
    ExecutionStatus.DECIDED: frozenset(),
    ExecutionStatus.CANCELLED: frozenset(),
    ExecutionStatus.UNAVAILABLE: frozenset(),
}


def assert_transition(
    current: ExecutionStatus,
    target: ExecutionStatus,
) -> None:
    if target not in ALLOWED_EXECUTION_TRANSITIONS[current]:
        raise ValueError(f"execution transition is not allowed: {current} -> {target}")


def retry_attempt(
    run: ExecutionRunRecord,
    attempt: AttemptRecord,
    previous_attempt: AttemptRecord | None = None,
    *,
    original_run: ExecutionRunRecord | None = None,
) -> AttemptRecord:
    """Validate a runtime-only retry under an unchanged frozen run contract."""

    if original_run is not None:
        frozen_fields = (
            "run_id",
            "config_hash",
            "seed_contract",
            "feature_schema_hash",
            "environment_lock_hash",
            "code_commit",
            "input_data_manifest_hash",
            "inference_context_manifest_hash",
        )
        changed = [
            field
            for field in frozen_fields
            if getattr(run, field) != getattr(original_run, field)
        ]
        if changed:
            raise ValueError(
                f"changed frozen contract requires a new run_id: {changed}"
            )
    if attempt.run_id != run.run_id:
        raise ValueError("attempt run_id does not match execution run")
    if attempt.environment_hash != run.environment_lock_hash:
        raise ValueError("attempt environment does not match environment lock")
    if previous_attempt is not None:
        if previous_attempt.run_id != run.run_id:
            raise ValueError("previous attempt belongs to another run")
        if attempt.attempt_id == previous_attempt.attempt_id:
            raise ValueError("retry requires a new attempt_id")
        if attempt.environment_hash != previous_attempt.environment_hash:
            raise ValueError("retry environment changed; create a new run_id")
        if attempt.device_contract != previous_attempt.device_contract:
            raise ValueError("retry device contract changed; create a new run_id")
    return attempt

