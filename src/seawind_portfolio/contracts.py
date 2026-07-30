"""Immutable registry contracts for governed portfolio experiments."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class ExecutionStatus(str, Enum):
    DRAFT = "DRAFT"
    CONTRACT_FROZEN = "CONTRACT_FROZEN"
    RUNNING = "RUNNING"
    PREDICTIONS_SEALED = "PREDICTIONS_SEALED"
    SCORED = "SCORED"
    AUDITED = "AUDITED"
    DECIDED = "DECIDED"
    TECHNICAL_FAILED = "TECHNICAL_FAILED"
    CANCELLED = "CANCELLED"
    UNAVAILABLE = "UNAVAILABLE"


class DecisionOutcome(str, Enum):
    CYCLE_APPROVED = "CYCLE_APPROVED"
    BOUNDED_UPSIDE = "BOUNDED_UPSIDE"
    ORTHOGONAL_DIVERSITY = "ORTHOGONAL_DIVERSITY"
    HOLD = "HOLD"
    REJECT = "REJECT"
    INTEGRITY_FAILED = "INTEGRITY_FAILED"
    REPLAY_FAILED = "REPLAY_FAILED"
    UNAVAILABLE_FOR_COMPARISON = "UNAVAILABLE_FOR_COMPARISON"


class PolicyStatus(str, Enum):
    CONSTRUCTION_CANDIDATE = "CONSTRUCTION_CANDIDATE"
    NOT_ELIGIBLE = "NOT_ELIGIBLE"
    SEALED = "SEALED"
    EVALUATED = "EVALUATED"
    DECIDED = "DECIDED"


class BatchStatus(str, Enum):
    DRAFT = "DRAFT"
    CONTRACT_FROZEN = "CONTRACT_FROZEN"
    COLLECTING = "COLLECTING"
    BATCH_SEALED = "BATCH_SEALED"
    METRICS_RELEASED = "METRICS_RELEASED"


class AttemptOutputRole(str, Enum):
    PREDICTION = "PREDICTION"
    CHECKPOINT = "CHECKPOINT"
    DIAGNOSTIC = "DIAGNOSTIC"
    SEED_AGGREGATE = "SEED_AGGREGATE"
    LOG_BUNDLE = "LOG_BUNDLE"


@dataclass(frozen=True)
class CycleRecord:
    cycle_id: str
    cycle_contract_hash: str
    frozen_parent_policy_id: str
    eligible_hypothesis_ids: tuple[str, ...]
    fold_schema_version: str
    scorer_version: str
    gate_calibration_hash: str
    metric_schema_version: str
    cohort_schema_version: str
    operational_day_schema_version: str
    pre_f3_selection_rule_hash: str
    parent_selection_rule_hash: str
    combination_policy_hash: str
    label_access_manifest_hash: str
    status: ExecutionStatus


@dataclass(frozen=True)
class HypothesisRecord:
    hypothesis_id: str
    cycle_id: str
    tier: str
    role: str
    target_scope: tuple[str, ...]
    lineage_type: str
    parent_hypothesis_id: str | None
    primary_or_shadow: str
    gate_id: str
    hypothesis_contract_hash: str
    source_run_ids: tuple[str, ...]
    seed_aggregation_contract: str
    required_artifact_roles_hash: str


@dataclass(frozen=True)
class ExecutionRunRecord:
    run_id: str
    hypothesis_id: str
    model_family: str
    code_commit: str
    config_hash: str
    environment_lock_hash: str
    feature_schema_hash: str
    input_data_manifest_hash: str
    inference_context_manifest_hash: str
    feature_cutoff: str
    seed_contract: str
    replay_mode: str
    label_access_manifest_hash: str
    execution_status: ExecutionStatus


@dataclass(frozen=True)
class AttemptRecord:
    attempt_id: str
    run_id: str
    started_at: str
    ended_at: str | None
    device_contract: str
    environment_hash: str
    exit_code: int | None
    failure_category: str | None
    log_hash: str


@dataclass(frozen=True)
class AttemptOutputRecord:
    attempt_id: str
    artifact_id: str
    output_role: AttemptOutputRole


@dataclass(frozen=True)
class ExpectedPredictionSlot:
    candidate_policy_id: str
    protocol_id: str
    fold_id: str
    target_scope: tuple[str, ...]
    seed_or_aggregate: str


@dataclass(frozen=True)
class PredictionArtifactRecord:
    artifact_id: str
    run_id: str
    protocol_id: str
    fold_id: str
    target_scope: tuple[str, ...]
    seed_or_aggregate: str
    row_key_hash: str
    canonical_content_hash: str
    file_sha256: str
    parent_prediction_hash: str
    identity_mode: str
    identity_max_abs_delta: float
    identity_row_count: int
    identity_content_parity: bool
    sealed_at: str


@dataclass(frozen=True)
class EvaluationBatchRecord:
    evaluation_batch_id: str
    cycle_id: str
    stage_id: str
    expected_prediction_slots: tuple[ExpectedPredictionSlot, ...]
    produced_artifact_ids: tuple[str, ...]
    terminal_slot_statuses: dict[str, str]
    unavailable_policy_ids: tuple[str, ...]
    not_eligible_policy_ids: tuple[str, ...]
    batch_status: BatchStatus
    batch_sealed_at: str | None
    metrics_released_at: str | None


@dataclass(frozen=True)
class EvaluationRecord:
    evaluation_id: str
    artifact_id: str
    evaluation_batch_id: str
    scorer_version: str
    label_artifact_hash: str
    metric_schema_version: str
    cohort_schema_version: str
    operational_day_schema_version: str
    metrics_hash: str
    audit_report_hash: str
    identity_score_delta: float
    identity_audit_result: str
    identity_evidence_hash: str


@dataclass(frozen=True)
class CandidatePolicyRecord:
    candidate_policy_id: str
    candidate_policy_hash: str
    cycle_id: str
    hypothesis_id: str
    parent_policy_id: str
    role: str
    target_scope: tuple[str, ...]
    component_artifact_ids: tuple[str, ...]
    nested_artifact_ids: tuple[str, ...]
    dual_protocol_artifact_ids: tuple[str, ...]
    diagnostic_artifact_ids: tuple[str, ...]
    seed_aggregation_contract: str
    required_artifact_roles_hash: str
    frozen_policy_hash: str
    comparison_policy_id: str
    status: PolicyStatus


@dataclass(frozen=True)
class DecisionRecord:
    decision_id: str
    cycle_id: str
    candidate_policy_ids: tuple[str, ...]
    gate_id: str
    gate_calibration_hash: str
    decision_input_hash: str
    gate_result_hash: str
    decision_outcome: DecisionOutcome
    decision_reason: str
    decided_at: str


RegistryRecord = (
    CycleRecord
    | HypothesisRecord
    | ExecutionRunRecord
    | AttemptRecord
    | AttemptOutputRecord
    | PredictionArtifactRecord
    | EvaluationBatchRecord
    | EvaluationRecord
    | CandidatePolicyRecord
    | DecisionRecord
)

