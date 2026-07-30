"""Execution-contract based independent replay audit."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ExecutionContract:
    data_hash: str
    code_hash: str
    config_hash: str
    environment_lock_hash: str
    device_class: str
    deterministic_execution: bool
    algorithm_nondeterministic: bool


@dataclass(frozen=True)
class ReplayObservation:
    source_prediction_hash: str
    replay_prediction_hash: str
    source_score_hash: str
    replay_score_hash: str
    prediction_max_abs_delta: float
    score_delta: float
    prediction_correlation: float


@dataclass(frozen=True)
class ReplayTolerance:
    tolerance_id: str
    prediction_max_abs_limit: float
    score_delta_limit: float
    minimum_correlation: float


@dataclass(frozen=True)
class ReplayAuditResult:
    mode: str
    passed: bool
    tolerance_id: str | None
    reason: str


def _exact_contract(
    source: ExecutionContract,
    replay: ExecutionContract,
) -> bool:
    identical_fields = (
        "data_hash",
        "code_hash",
        "config_hash",
        "environment_lock_hash",
        "device_class",
    )
    return (
        all(
            getattr(source, field) == getattr(replay, field)
            for field in identical_fields
        )
        and source.deterministic_execution
        and replay.deterministic_execution
        and not source.algorithm_nondeterministic
        and not replay.algorithm_nondeterministic
    )


def audit_replay(
    source_contract: ExecutionContract,
    replay_contract: ExecutionContract,
    observation: ReplayObservation,
    tolerance: ReplayTolerance | None,
) -> ReplayAuditResult:
    if _exact_contract(source_contract, replay_contract):
        passed = (
            observation.source_prediction_hash
            == observation.replay_prediction_hash
            and observation.source_score_hash == observation.replay_score_hash
        )
        return ReplayAuditResult(
            mode="EXACT",
            passed=passed,
            tolerance_id=None,
            reason="exact execution contract hash parity"
            if passed
            else "exact execution contract prediction/score hash mismatch",
        )
    if tolerance is None:
        raise ValueError(
            "tolerance replay requires a predeclared family replay tolerance"
        )
    passed = (
        observation.prediction_max_abs_delta
        <= tolerance.prediction_max_abs_limit
        and abs(observation.score_delta) <= tolerance.score_delta_limit
        and observation.prediction_correlation >= tolerance.minimum_correlation
    )
    return ReplayAuditResult(
        mode="TOLERANCE",
        passed=passed,
        tolerance_id=tolerance.tolerance_id,
        reason="frozen tolerance checks passed"
        if passed
        else "one or more frozen tolerance checks failed",
    )

