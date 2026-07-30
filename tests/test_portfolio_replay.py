from __future__ import annotations

from dataclasses import replace

import pytest

from seawind_portfolio.replay import (
    ExecutionContract,
    ReplayObservation,
    ReplayTolerance,
    audit_replay,
)


def contract() -> ExecutionContract:
    return ExecutionContract(
        data_hash="data",
        code_hash="code",
        config_hash="config",
        environment_lock_hash="environment",
        device_class="cuda-a100",
        deterministic_execution=True,
        algorithm_nondeterministic=False,
    )


def test_exact_replay_is_execution_contract_not_model_family() -> None:
    source = contract()
    observation = ReplayObservation(
        source_prediction_hash="prediction",
        replay_prediction_hash="prediction",
        source_score_hash="score",
        replay_score_hash="score",
        prediction_max_abs_delta=0.0,
        score_delta=0.0,
        prediction_correlation=1.0,
    )
    result = audit_replay(source, source, observation, None)
    assert result.mode == "EXACT"
    assert result.passed


def test_environment_or_device_change_uses_frozen_family_tolerance() -> None:
    source = contract()
    current = replace(source, device_class="cpu")
    tolerance = ReplayTolerance(
        tolerance_id="g3-v1",
        prediction_max_abs_limit=1e-8,
        score_delta_limit=1e-10,
        minimum_correlation=0.999999,
    )
    observation = ReplayObservation(
        source_prediction_hash="a",
        replay_prediction_hash="b",
        source_score_hash="c",
        replay_score_hash="d",
        prediction_max_abs_delta=1e-9,
        score_delta=1e-11,
        prediction_correlation=0.9999999,
    )
    result = audit_replay(source, current, observation, tolerance)
    assert result.mode == "TOLERANCE"
    assert result.passed


def test_exact_mode_hash_mismatch_fails_even_when_numeric_delta_is_small() -> None:
    source = contract()
    observation = ReplayObservation(
        source_prediction_hash="a",
        replay_prediction_hash="b",
        source_score_hash="score",
        replay_score_hash="score",
        prediction_max_abs_delta=0.0,
        score_delta=0.0,
        prediction_correlation=1.0,
    )
    result = audit_replay(source, source, observation, None)
    assert not result.passed


def test_tolerance_mode_requires_predeclared_family_tolerance() -> None:
    source = contract()
    with pytest.raises(ValueError, match="tolerance"):
        audit_replay(
            source,
            replace(source, environment_lock_hash="changed"),
            ReplayObservation("a", "b", "c", "d", 0.0, 0.0, 1.0),
            None,
        )

