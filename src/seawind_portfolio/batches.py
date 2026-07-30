"""Stage-level prediction barriers and signed training-label grants."""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from datetime import datetime, timezone

from .contracts import (
    BatchStatus,
    EvaluationBatchRecord,
    ExecutionStatus,
    ExpectedPredictionSlot,
)
from .jsonio import canonical_json_bytes

TERMINAL_SLOT_STATUSES = frozenset(
    {
        ExecutionStatus.PREDICTIONS_SEALED,
        ExecutionStatus.TECHNICAL_FAILED,
        ExecutionStatus.CANCELLED,
        ExecutionStatus.UNAVAILABLE,
    }
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _slot_key(slot: ExpectedPredictionSlot) -> str:
    target = ",".join(slot.target_scope)
    return "|".join(
        (
            slot.candidate_policy_id,
            slot.protocol_id,
            slot.fold_id,
            target,
            slot.seed_or_aggregate,
        )
    )


@dataclass(frozen=True)
class LabelAccessManifest:
    manifest_id: str
    training_stage_id: str
    granted_stage_ids: tuple[str, ...]
    source_batch_id: str
    source_batch_hash: str
    target_contract_hash: str
    signature_hash: str

    @classmethod
    def create(
        cls,
        *,
        manifest_id: str,
        training_stage_id: str,
        granted_stage_ids: tuple[str, ...],
        source_batch_id: str,
        source_batch_hash: str,
        target_contract_hash: str,
    ) -> "LabelAccessManifest":
        unsigned = {
            "manifest_id": manifest_id,
            "training_stage_id": training_stage_id,
            "granted_stage_ids": granted_stage_ids,
            "source_batch_id": source_batch_id,
            "source_batch_hash": source_batch_hash,
            "target_contract_hash": target_contract_hash,
        }
        signature_hash = hashlib.sha256(canonical_json_bytes(unsigned)).hexdigest()
        return cls(**unsigned, signature_hash=signature_hash)

    def verify(self) -> bool:
        unsigned = asdict(self)
        signature = str(unsigned.pop("signature_hash"))
        expected = hashlib.sha256(canonical_json_bytes(unsigned)).hexdigest()
        return signature == expected


class EvaluationBatch:
    """Collect every frozen stage prediction before releasing any metric."""

    def __init__(self, batch_id: str, cycle_id: str, stage_id: str) -> None:
        self.batch_id = batch_id
        self.cycle_id = cycle_id
        self.stage_id = stage_id
        self.status = BatchStatus.DRAFT
        self._expected: dict[str, ExpectedPredictionSlot] = {}
        self._bindings: dict[str, str | None] = {}
        self._terminal: dict[str, str] = {}
        self._terminal_reasons: dict[str, str] = {}
        self._unavailable: dict[str, str] = {}
        self._not_eligible: dict[str, str] = {}
        self._batch_sealed_at: str | None = None
        self._metrics_released_at: str | None = None

    @property
    def expected_slots(self) -> tuple[ExpectedPredictionSlot, ...]:
        return tuple(self._expected.values())

    @property
    def produced_artifact_ids(self) -> tuple[str, ...]:
        return tuple(
            artifact_id
            for artifact_id in self._bindings.values()
            if artifact_id is not None
        )

    def register_expected(
        self,
        slots: tuple[ExpectedPredictionSlot, ...],
    ) -> None:
        if self.status is not BatchStatus.DRAFT:
            raise RuntimeError("evaluation batch contract is already frozen")
        if not slots:
            raise ValueError("evaluation batch requires at least one expected slot")
        indexed = {_slot_key(slot): slot for slot in slots}
        if len(indexed) != len(slots):
            raise ValueError("duplicate expected prediction slot")
        self._expected = indexed
        self.status = BatchStatus.CONTRACT_FROZEN

    def bind_artifact(
        self,
        slot: ExpectedPredictionSlot,
        artifact_id: str | None,
        *,
        terminal_status: ExecutionStatus = ExecutionStatus.PREDICTIONS_SEALED,
        reason: str = "",
    ) -> None:
        if self.status not in {
            BatchStatus.CONTRACT_FROZEN,
            BatchStatus.COLLECTING,
        }:
            raise RuntimeError("evaluation batch is not collecting predictions")
        key = _slot_key(slot)
        if key not in self._expected or self._expected[key] != slot:
            raise ValueError("prediction slot is not in the frozen batch contract")
        if key in self._terminal:
            raise ValueError("prediction slot already has a terminal result")
        if terminal_status not in TERMINAL_SLOT_STATUSES:
            raise ValueError(f"non-terminal slot status: {terminal_status}")
        if terminal_status is ExecutionStatus.PREDICTIONS_SEALED and not artifact_id:
            raise ValueError("sealed prediction slot requires an artifact_id")
        if terminal_status is not ExecutionStatus.PREDICTIONS_SEALED and artifact_id:
            raise ValueError("failed terminal slot cannot bind a prediction artifact")
        if terminal_status is not ExecutionStatus.PREDICTIONS_SEALED and not reason:
            raise ValueError("failed terminal slot requires a reason")
        self._bindings[key] = artifact_id
        self._terminal[key] = terminal_status.value
        self._terminal_reasons[key] = reason
        self.status = BatchStatus.COLLECTING

    def mark_not_eligible(self, policy_id: str, reason: str) -> None:
        if not policy_id or not reason:
            raise ValueError("NOT_ELIGIBLE policy requires id and reason")
        self._not_eligible[policy_id] = reason

    def mark_unavailable(self, policy_id: str, reason: str) -> None:
        if not policy_id or not reason:
            raise ValueError("UNAVAILABLE policy requires id and reason")
        self._unavailable[policy_id] = reason

    def seal(self) -> None:
        missing = sorted(set(self._expected) - set(self._terminal))
        if missing:
            raise RuntimeError(f"evaluation batch is incomplete: {missing}")
        if self.status not in {
            BatchStatus.CONTRACT_FROZEN,
            BatchStatus.COLLECTING,
        }:
            raise RuntimeError(f"cannot seal evaluation batch in {self.status}")
        self.status = BatchStatus.BATCH_SEALED
        self._batch_sealed_at = _utc_now()

    def release_metrics(self) -> None:
        if self.status is not BatchStatus.BATCH_SEALED:
            raise RuntimeError("metrics cannot be released before batch sealing")
        self.status = BatchStatus.METRICS_RELEASED
        self._metrics_released_at = _utc_now()

    def to_record(self) -> EvaluationBatchRecord:
        return EvaluationBatchRecord(
            evaluation_batch_id=self.batch_id,
            cycle_id=self.cycle_id,
            stage_id=self.stage_id,
            expected_prediction_slots=self.expected_slots,
            produced_artifact_ids=self.produced_artifact_ids,
            terminal_slot_statuses=dict(sorted(self._terminal.items())),
            unavailable_policy_ids=tuple(sorted(self._unavailable)),
            not_eligible_policy_ids=tuple(sorted(self._not_eligible)),
            batch_status=self.status,
            batch_sealed_at=self._batch_sealed_at,
            metrics_released_at=self._metrics_released_at,
        )


def issue_label_access_manifest(
    f2_batch: EvaluationBatch,
    f3_contract_hash: str,
) -> LabelAccessManifest:
    if f2_batch.stage_id != "F2":
        raise ValueError("label promotion source must be the F2 batch")
    if f2_batch.status is not BatchStatus.METRICS_RELEASED:
        raise RuntimeError("F2 metrics must be released before label promotion")
    if not f3_contract_hash:
        raise ValueError("frozen F3 contract hash is required")
    record = f2_batch.to_record()
    source_hash = hashlib.sha256(canonical_json_bytes(asdict(record))).hexdigest()
    return LabelAccessManifest.create(
        manifest_id=f"label_access_{f2_batch.batch_id}_to_F3",
        training_stage_id="F3",
        granted_stage_ids=("F1", "F2"),
        source_batch_id=f2_batch.batch_id,
        source_batch_hash=source_hash,
        target_contract_hash=f3_contract_hash,
    )

