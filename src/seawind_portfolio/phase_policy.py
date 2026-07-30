"""Nested chronology and Candidate Policy seal for the phase axis."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .batches import LabelAccessManifest
from .contracts import CandidatePolicyRecord
from .policies import (
    PolicyArtifactPart,
    PolicyParts,
    seal_candidate_policy,
)


@dataclass(frozen=True)
class PhaseStageContract:
    stage_id: str
    candidate_policy_id: str
    target_scope: tuple[str, ...]
    config_hash: str
    feature_schema_hash: str
    phase_weight: float
    action_rule_hash: str
    frozen_policy_hash: str
    training_cutoff: str
    label_access_manifest_hash: str


@dataclass(frozen=True)
class PhasePolicyParts:
    cycle_id: str
    hypothesis_id: str
    parent_policy_id: str
    contracts: tuple[PhaseStageContract, ...]
    artifacts: tuple[PolicyArtifactPart, ...]


def assert_phase_stage_chronology(
    stage_id: str,
    training_days: pd.DatetimeIndex,
    validation_start: pd.Timestamp,
    label_access_manifest: LabelAccessManifest | None,
) -> None:
    if stage_id not in {"F2", "F3"}:
        raise ValueError("nested phase chronology audit supports F2/F3")
    days = pd.DatetimeIndex(training_days)
    cutoff = pd.Timestamp(validation_start)
    if days.tz is not None and cutoff.tzinfo is None:
        cutoff = cutoff.tz_localize(days.tz)
    elif days.tz is None and cutoff.tzinfo is not None:
        cutoff = cutoff.tz_localize(None)
    if len(days) and bool((days >= cutoff).any()):
        raise ValueError("phase training labels are not strictly-prior")
    if stage_id == "F3":
        if (
            label_access_manifest is None
            or not label_access_manifest.verify()
            or label_access_manifest.training_stage_id != "F3"
            or "F2" not in label_access_manifest.granted_stage_ids
        ):
            raise ValueError(
                "F3 phase training requires a signed F2 label-access manifest"
            )


def seal_phase_policy(parts: PhasePolicyParts) -> CandidatePolicyRecord:
    if not parts.contracts:
        raise ValueError("phase policy requires stage contracts")
    stages = [contract.stage_id for contract in parts.contracts]
    required_stages = {"F2", "F3", "CANONICAL", "RECENT"}
    if set(stages) != required_stages or len(stages) != len(required_stages):
        raise ValueError(
            "phase policy requires one F2, F3, CANONICAL, and RECENT contract"
        )
    reference = parts.contracts[0]
    parity_fields = (
        "candidate_policy_id",
        "target_scope",
        "config_hash",
        "feature_schema_hash",
        "phase_weight",
        "action_rule_hash",
        "frozen_policy_hash",
    )
    for contract in parts.contracts[1:]:
        for field in parity_fields:
            if getattr(contract, field) != getattr(reference, field):
                raise ValueError(f"phase stage policy parity failed: {field}")
    return seal_candidate_policy(
        PolicyParts(
            candidate_policy_id=reference.candidate_policy_id,
            cycle_id=parts.cycle_id,
            hypothesis_id=parts.hypothesis_id,
            parent_policy_id=parts.parent_policy_id,
            role="BOUNDED_SPECIALIST",
            target_scope=reference.target_scope,
            artifacts=parts.artifacts,
            seed_aggregation_contract="NONE",
            required_artifact_roles=(
                "F2",
                "F3",
                "CANONICAL",
                "RECENT",
                "DIAGNOSTIC",
                "IDENTITY",
                "REPLAY",
            ),
            frozen_policy_hash=reference.frozen_policy_hash,
            comparison_policy_id=parts.parent_policy_id,
        )
    )

