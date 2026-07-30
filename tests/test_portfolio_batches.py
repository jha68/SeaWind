from __future__ import annotations

import pytest

from seawind_portfolio.batches import (
    EvaluationBatch,
    issue_label_access_manifest,
)
from seawind_portfolio.contracts import (
    BatchStatus,
    ExecutionStatus,
    ExpectedPredictionSlot,
)


def slot(policy_id: str, fold_id: str = "F3") -> ExpectedPredictionSlot:
    return ExpectedPredictionSlot(
        candidate_policy_id=policy_id,
        protocol_id="nested",
        fold_id=fold_id,
        target_scope=("G3",),
        seed_or_aggregate="aggregate",
    )


def test_individual_artifact_seal_does_not_release_incomplete_batch() -> None:
    batch = EvaluationBatch("batch_f3", "cycle_001", "F3")
    parent = slot("P0")
    candidate = slot("P2")
    batch.register_expected((parent, candidate))
    batch.bind_artifact(parent, "artifact_parent")

    with pytest.raises(RuntimeError, match="incomplete"):
        batch.seal()
    with pytest.raises(RuntimeError, match="batch"):
        batch.release_metrics()


def test_batch_closes_after_every_expected_slot_is_terminal() -> None:
    batch = EvaluationBatch("batch_f3", "cycle_001", "F3")
    parent = slot("P0")
    candidate = slot("P2")
    batch.register_expected((parent, candidate))
    batch.bind_artifact(parent, "artifact_parent")
    batch.bind_artifact(
        candidate,
        None,
        terminal_status=ExecutionStatus.TECHNICAL_FAILED,
        reason="GPU OOM after frozen retry budget",
    )

    batch.seal()
    batch.release_metrics()

    assert batch.status is BatchStatus.METRICS_RELEASED
    assert batch.produced_artifact_ids == ("artifact_parent",)


def test_not_eligible_is_distinct_from_unavailable() -> None:
    batch = EvaluationBatch("batch_f2", "cycle_001", "F2")
    parent = slot("P0", "F2")
    batch.register_expected((parent,))
    batch.mark_not_eligible("P1", "no F1 survivor")
    batch.mark_unavailable("P3", "GEFS source absent")
    batch.bind_artifact(parent, "artifact_parent")
    batch.seal()

    record = batch.to_record()
    assert record.not_eligible_policy_ids == ("P1",)
    assert record.unavailable_policy_ids == ("P3",)
    assert "P1" not in record.terminal_slot_statuses


def test_expected_slots_are_registered_without_preallocated_artifact_ids() -> None:
    batch = EvaluationBatch("batch_f3", "cycle_001", "F3")
    expected = slot("P4")
    batch.register_expected((expected,))

    assert batch.expected_slots == (expected,)
    assert batch.produced_artifact_ids == ()


def test_f2_label_access_requires_release_and_frozen_f3_contract() -> None:
    batch = EvaluationBatch("batch_f2", "cycle_001", "F2")
    expected = slot("P0", "F2")
    batch.register_expected((expected,))
    batch.bind_artifact(expected, "artifact_parent")
    batch.seal()

    with pytest.raises(RuntimeError, match="released"):
        issue_label_access_manifest(batch, "f3-contract")

    batch.release_metrics()
    with pytest.raises(ValueError, match="contract"):
        issue_label_access_manifest(batch, "")

    manifest = issue_label_access_manifest(batch, "f3-contract")
    assert manifest.training_stage_id == "F3"
    assert manifest.granted_stage_ids == ("F1", "F2")
    assert manifest.verify()


def test_contract_cannot_change_after_collection_starts() -> None:
    batch = EvaluationBatch("batch_f3", "cycle_001", "F3")
    expected = slot("P0")
    batch.register_expected((expected,))
    batch.bind_artifact(expected, "artifact_parent")

    with pytest.raises(RuntimeError, match="frozen"):
        batch.register_expected((slot("P4"),))
