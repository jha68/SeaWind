from __future__ import annotations

import json
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from seawind_portfolio.contracts import (
    AttemptOutputRecord,
    AttemptOutputRole,
    BatchStatus,
    CandidatePolicyRecord,
    CycleRecord,
    DecisionOutcome,
    DecisionRecord,
    ExecutionStatus,
    ExpectedPredictionSlot,
    PolicyStatus,
)
from seawind_portfolio.jsonio import (
    atomic_write_json,
    canonical_json_bytes,
    load_strict_dataclass,
)


def valid_cycle(**overrides: object) -> dict[str, object]:
    value: dict[str, object] = {
        "cycle_id": "cycle_001",
        "cycle_contract_hash": "cycle-contract",
        "frozen_parent_policy_id": "parent_001",
        "eligible_hypothesis_ids": ["T1_PHASE", "T1_G3", "T1_G1"],
        "fold_schema_version": "fold-v1",
        "scorer_version": "score-v1",
        "gate_calibration_hash": "gates-v1",
        "metric_schema_version": "metrics-v1",
        "cohort_schema_version": "cohorts-v1",
        "operational_day_schema_version": "days-v1",
        "pre_f3_selection_rule_hash": "pre-f3-rule",
        "parent_selection_rule_hash": "parent-rule",
        "combination_policy_hash": "combination-rule",
        "label_access_manifest_hash": "labels-v1",
        "status": "CONTRACT_FROZEN",
    }
    value.update(overrides)
    return value


def valid_decision(**overrides: object) -> dict[str, object]:
    value: dict[str, object] = {
        "decision_id": "decision_001",
        "cycle_id": "cycle_001",
        "candidate_policy_ids": ["policy_001"],
        "gate_id": "gate-v1",
        "gate_calibration_hash": "gates-v1",
        "decision_input_hash": "input-hash",
        "gate_result_hash": "result-hash",
        "decision_outcome": "BOUNDED_UPSIDE",
        "decision_reason": "one scalar performance gate missed within margin",
        "decided_at": "2026-07-30T00:00:00Z",
    }
    value.update(overrides)
    return value


def write_json(path: Path, value: object) -> Path:
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


def test_execution_and_decision_are_separate(tmp_path: Path) -> None:
    decision = load_strict_dataclass(
        write_json(tmp_path / "decision.json", valid_decision()),
        DecisionRecord,
    )

    assert decision.decision_outcome is DecisionOutcome.BOUNDED_UPSIDE
    assert not isinstance(decision.decision_outcome, ExecutionStatus)


def test_contract_enums_have_frozen_values() -> None:
    assert {item.value for item in ExecutionStatus} == {
        "DRAFT",
        "CONTRACT_FROZEN",
        "RUNNING",
        "PREDICTIONS_SEALED",
        "SCORED",
        "AUDITED",
        "DECIDED",
        "TECHNICAL_FAILED",
        "CANCELLED",
        "UNAVAILABLE",
    }
    assert {item.value for item in DecisionOutcome} == {
        "CYCLE_APPROVED",
        "BOUNDED_UPSIDE",
        "ORTHOGONAL_DIVERSITY",
        "HOLD",
        "REJECT",
        "INTEGRITY_FAILED",
        "REPLAY_FAILED",
        "UNAVAILABLE_FOR_COMPARISON",
    }
    assert {item.value for item in PolicyStatus} == {
        "CONSTRUCTION_CANDIDATE",
        "NOT_ELIGIBLE",
        "SEALED",
        "EVALUATED",
        "DECIDED",
    }
    assert {item.value for item in BatchStatus} == {
        "DRAFT",
        "CONTRACT_FROZEN",
        "COLLECTING",
        "BATCH_SEALED",
        "METRICS_RELEASED",
    }


def test_unknown_contract_key_fails(tmp_path: Path) -> None:
    path = write_json(tmp_path / "cycle.json", valid_cycle(extra="leak"))

    with pytest.raises(ValueError, match="extra"):
        load_strict_dataclass(path, CycleRecord)


def test_missing_contract_key_fails(tmp_path: Path) -> None:
    value = valid_cycle()
    del value["scorer_version"]
    path = write_json(tmp_path / "cycle.json", value)

    with pytest.raises(ValueError, match="missing"):
        load_strict_dataclass(path, CycleRecord)


def test_invalid_enum_and_empty_identifier_fail(tmp_path: Path) -> None:
    bad_enum = write_json(
        tmp_path / "bad-enum.json",
        valid_cycle(status="CYCLE_APPROVED"),
    )
    with pytest.raises(ValueError, match="status"):
        load_strict_dataclass(bad_enum, CycleRecord)

    empty_id = write_json(tmp_path / "empty-id.json", valid_cycle(cycle_id=" "))
    with pytest.raises(ValueError, match="cycle_id"):
        load_strict_dataclass(empty_id, CycleRecord)


def test_duplicate_identifier_list_fails(tmp_path: Path) -> None:
    path = write_json(
        tmp_path / "duplicate.json",
        valid_cycle(eligible_hypothesis_ids=["T1_PHASE", "T1_PHASE"]),
    )

    with pytest.raises(ValueError, match="duplicate"):
        load_strict_dataclass(path, CycleRecord)


def test_nested_slots_load_strictly_and_records_are_frozen(tmp_path: Path) -> None:
    policy = CandidatePolicyRecord(
        candidate_policy_id="policy_001",
        candidate_policy_hash="policy-hash",
        cycle_id="cycle_001",
        hypothesis_id="T1_G3",
        parent_policy_id="parent_001",
        role="SPECIALIST",
        target_scope=("G3",),
        component_artifact_ids=("artifact_001",),
        nested_artifact_ids=("artifact_f2", "artifact_f3"),
        dual_protocol_artifact_ids=("artifact_canonical", "artifact_recent"),
        diagnostic_artifact_ids=("artifact_diagnostic",),
        seed_aggregation_contract="MEAN_17_42_73",
        required_artifact_roles_hash="roles-hash",
        frozen_policy_hash="frozen-policy",
        comparison_policy_id="parent_001",
        status=PolicyStatus.CONSTRUCTION_CANDIDATE,
    )
    with pytest.raises(FrozenInstanceError):
        policy.status = PolicyStatus.SEALED  # type: ignore[misc]

    payload = valid_cycle()
    payload["eligible_hypothesis_ids"] = ["T1_G3"]
    record = load_strict_dataclass(
        write_json(tmp_path / "cycle.json", payload),
        CycleRecord,
    )
    assert record.eligible_hypothesis_ids == ("T1_G3",)

    slot = ExpectedPredictionSlot(
        candidate_policy_id="policy_001",
        protocol_id="nested",
        fold_id="F2",
        target_scope=("G3",),
        seed_or_aggregate="aggregate",
    )
    assert slot.fold_id == "F2"


def test_attempt_output_is_a_separate_many_side_record() -> None:
    outputs = (
        AttemptOutputRecord(
            attempt_id="attempt_001",
            artifact_id="prediction_001",
            output_role=AttemptOutputRole.PREDICTION,
        ),
        AttemptOutputRecord(
            attempt_id="attempt_001",
            artifact_id="checkpoint_001",
            output_role=AttemptOutputRole.CHECKPOINT,
        ),
    )
    assert {output.output_role for output in outputs} == {
        AttemptOutputRole.PREDICTION,
        AttemptOutputRole.CHECKPOINT,
    }


def test_canonical_json_is_order_independent_and_normalizes_enums() -> None:
    left = {
        "status": ExecutionStatus.DRAFT,
        "nested": {"b": 2, "a": 1},
    }
    right = {
        "nested": {"a": 1, "b": 2},
        "status": "DRAFT",
    }

    assert canonical_json_bytes(left) == canonical_json_bytes(right)
    assert canonical_json_bytes(left).endswith(b"\n")


def test_atomic_write_refuses_to_overwrite_immutable_record(tmp_path: Path) -> None:
    path = tmp_path / "record.json"
    atomic_write_json(path, {"record_id": "first"})
    original = path.read_bytes()

    with pytest.raises(FileExistsError, match="immutable"):
        atomic_write_json(path, {"record_id": "second"})

    assert path.read_bytes() == original
