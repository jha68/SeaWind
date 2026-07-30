"""Candidate policy manifests and nested evidence calculations."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

from .contracts import CandidatePolicyRecord, PolicyStatus
from .jsonio import canonical_json_bytes


@dataclass(frozen=True)
class PolicyArtifactPart:
    artifact_id: str
    artifact_role: str
    protocol_id: str
    fold_id: str
    frozen_policy_hash: str


@dataclass(frozen=True)
class PolicyParts:
    candidate_policy_id: str
    cycle_id: str
    hypothesis_id: str
    parent_policy_id: str
    role: str
    target_scope: tuple[str, ...]
    artifacts: tuple[PolicyArtifactPart, ...]
    seed_aggregation_contract: str
    required_artifact_roles: tuple[str, ...]
    frozen_policy_hash: str
    comparison_policy_id: str


@dataclass(frozen=True)
class ScoredEvaluation:
    evaluation_id: str
    stage_id: str
    total_delta: float
    official_row_count: int


@dataclass(frozen=True)
class NestedEvidence:
    f2_delta: float
    f3_delta: float
    nested_mean_delta: float
    pooled_row_delta: None
    f2_evaluation_id: str
    f3_evaluation_id: str


@dataclass(frozen=True)
class NestedCombinationEvidence:
    f2_combination_gain: float
    f3_combination_gain: float
    nested_combination_gain: float
    f2_reference_evaluation_id: str
    f3_reference_evaluation_id: str


def seal_candidate_policy(parts: PolicyParts) -> CandidatePolicyRecord:
    if not parts.artifacts:
        raise ValueError("candidate policy has no artifacts")
    artifact_ids = [part.artifact_id for part in parts.artifacts]
    if len(artifact_ids) != len(set(artifact_ids)):
        raise ValueError("candidate policy contains duplicate artifact IDs")
    hashes = {part.frozen_policy_hash for part in parts.artifacts}
    if hashes != {parts.frozen_policy_hash}:
        raise ValueError(
            "candidate artifacts do not share the frozen policy hash"
        )
    available_roles = {part.artifact_role for part in parts.artifacts}
    missing_roles = sorted(set(parts.required_artifact_roles) - available_roles)
    if missing_roles:
        raise ValueError(f"candidate policy missing required roles: {missing_roles}")
    if (
        parts.seed_aggregation_contract == "MEAN_17_42_73"
        and "SEED_AGGREGATE" not in available_roles
    ):
        raise ValueError("MEAN_17_42_73 policy requires SEED_AGGREGATE")
    if (
        parts.seed_aggregation_contract == "NONE"
        and "SEED_AGGREGATE" in set(parts.required_artifact_roles)
    ):
        raise ValueError("NONE seed contract cannot require SEED_AGGREGATE")

    nested = tuple(
        part.artifact_id
        for part in parts.artifacts
        if part.artifact_role in {"F2", "F3"}
    )
    dual = tuple(
        part.artifact_id
        for part in parts.artifacts
        if part.artifact_role in {"CANONICAL", "RECENT"}
    )
    diagnostics = tuple(
        part.artifact_id
        for part in parts.artifacts
        if part.artifact_role
        not in {"F2", "F3", "CANONICAL", "RECENT", "COMPONENT"}
    )
    required_hash = hashlib.sha256(
        canonical_json_bytes(sorted(parts.required_artifact_roles))
    ).hexdigest()
    policy_payload = {
        "candidate_policy_id": parts.candidate_policy_id,
        "cycle_id": parts.cycle_id,
        "hypothesis_id": parts.hypothesis_id,
        "parent_policy_id": parts.parent_policy_id,
        "role": parts.role,
        "target_scope": parts.target_scope,
        "artifact_ids": artifact_ids,
        "seed_aggregation_contract": parts.seed_aggregation_contract,
        "required_artifact_roles_hash": required_hash,
        "frozen_policy_hash": parts.frozen_policy_hash,
        "comparison_policy_id": parts.comparison_policy_id,
    }
    policy_hash = hashlib.sha256(canonical_json_bytes(policy_payload)).hexdigest()
    return CandidatePolicyRecord(
        candidate_policy_id=parts.candidate_policy_id,
        candidate_policy_hash=policy_hash,
        cycle_id=parts.cycle_id,
        hypothesis_id=parts.hypothesis_id,
        parent_policy_id=parts.parent_policy_id,
        role=parts.role,
        target_scope=parts.target_scope,
        component_artifact_ids=tuple(artifact_ids),
        nested_artifact_ids=nested,
        dual_protocol_artifact_ids=dual,
        diagnostic_artifact_ids=diagnostics,
        seed_aggregation_contract=parts.seed_aggregation_contract,
        required_artifact_roles_hash=required_hash,
        frozen_policy_hash=parts.frozen_policy_hash,
        comparison_policy_id=parts.comparison_policy_id,
        status=PolicyStatus.SEALED,
    )


def calculate_nested_evidence(
    f2: ScoredEvaluation,
    f3: ScoredEvaluation,
) -> NestedEvidence:
    if f2.stage_id != "F2" or f3.stage_id != "F3":
        raise ValueError("nested evidence requires F2 and F3 evaluations")
    return NestedEvidence(
        f2_delta=f2.total_delta,
        f3_delta=f3.total_delta,
        nested_mean_delta=0.5 * f2.total_delta + 0.5 * f3.total_delta,
        pooled_row_delta=None,
        f2_evaluation_id=f2.evaluation_id,
        f3_evaluation_id=f3.evaluation_id,
    )


def calculate_nested_combination_gain(
    p4_f2: ScoredEvaluation,
    p4_f3: ScoredEvaluation,
    f2_reference: ScoredEvaluation,
    f3_reference: ScoredEvaluation,
) -> NestedCombinationEvidence:
    if {
        p4_f2.stage_id,
        f2_reference.stage_id,
    } != {"F2"} or {p4_f3.stage_id, f3_reference.stage_id} != {"F3"}:
        raise ValueError("combination references must be stage-specific")
    f2_gain = p4_f2.total_delta - f2_reference.total_delta
    f3_gain = p4_f3.total_delta - f3_reference.total_delta
    return NestedCombinationEvidence(
        f2_combination_gain=f2_gain,
        f3_combination_gain=f3_gain,
        nested_combination_gain=0.5 * f2_gain + 0.5 * f3_gain,
        f2_reference_evaluation_id=f2_reference.evaluation_id,
        f3_reference_evaluation_id=f3_reference.evaluation_id,
    )

