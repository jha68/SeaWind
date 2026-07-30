"""Locked full-refit parity contracts."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PolicyExecutionContract:
    component_ids: tuple[str, ...]
    target_scope: tuple[str, ...]
    correction_cap: float | None
    seed_aggregation_contract: str
    preprocessing_hash: str
    feature_schema_hash: str
    router_level: str
    phase_ordering: tuple[str, ...]
    training_procedure_hash: str
    hyperparameter_hash: str


@dataclass(frozen=True)
class FrozenPolicyManifest:
    candidate_policy_id: str
    frozen_policy_hash: str
    execution_contract: PolicyExecutionContract


@dataclass(frozen=True)
class FullRefitManifest:
    full_refit_run_id: str
    source_candidate_policy_id: str
    source_decision_id: str
    frozen_policy_hash: str
    full_refit_of_lineage_id: str
    training_data_manifest_hash: str
    test_prediction_artifact_id: str
    test_prediction_hash: str
    execution_contract: PolicyExecutionContract


def assert_full_refit_parity(
    policy: FrozenPolicyManifest,
    refit: FullRefitManifest,
) -> None:
    if refit.source_candidate_policy_id != policy.candidate_policy_id:
        raise ValueError("source_candidate_policy_id parity failed")
    if refit.frozen_policy_hash != policy.frozen_policy_hash:
        raise ValueError("frozen_policy_hash parity failed")
    fields = PolicyExecutionContract.__dataclass_fields__
    for field in fields:
        if getattr(policy.execution_contract, field) != getattr(
            refit.execution_contract, field
        ):
            raise ValueError(f"full-refit contract parity failed: {field}")

