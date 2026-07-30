"""Nested chronology and Candidate Policy seal for the phase axis."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Mapping

import numpy as np
import pandas as pd

from .batches import LabelAccessManifest
from .contracts import CandidatePolicyRecord
from .jsonio import canonical_json_bytes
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


@dataclass(frozen=True)
class PhaseF1SelectionContract:
    candidate_policy_id: str
    cycle_id: str
    hypothesis_id: str
    parent_policy_id: str
    parent_policy_hash: str
    target_scope: tuple[str, ...]
    minimum_target_gain: float
    config_hash: str
    feature_schema_hash: str
    source_metrics_hash: str
    frozen_policy_hash: str
    status: str


def verify_phase_f3_training_grant(
    manifest: LabelAccessManifest,
    frozen_f3_contract_hash: str,
) -> None:
    if not manifest.verify():
        raise ValueError("F3 label-access manifest signature is invalid")
    if (
        manifest.training_stage_id != "F3"
        or manifest.granted_stage_ids != ("F1", "F2")
    ):
        raise ValueError("F3 label-access stage grant is invalid")
    if manifest.target_contract_hash != frozen_f3_contract_hash:
        raise ValueError("F3 label-access manifest targets a different contract")


def build_phase_f1_selection_contract(
    metrics: Mapping[str, object],
    *,
    cycle_id: str,
    parent_policy_id: str,
    parent_policy_hash: str,
    config_hash: str,
    feature_schema_hash: str,
    source_metrics_hash: str,
) -> PhaseF1SelectionContract:
    selection = metrics.get("target_scope_selection")
    target_metrics = metrics.get("target_discovery")
    if not isinstance(selection, Mapping) or not isinstance(
        target_metrics, Mapping
    ):
        raise ValueError("F1 metrics lack target-scope selection evidence")
    threshold = float(selection["minimum_target_gain"])
    selected = tuple(str(target) for target in selection["target_scope"])
    expected: list[str] = []
    for target, evidence in target_metrics.items():
        if not isinstance(evidence, Mapping):
            raise ValueError(f"invalid target discovery evidence: {target}")
        delta = float(evidence["total_delta"])
        if not np.isfinite(delta):
            raise ValueError(f"non-finite target discovery delta: {target}")
        if delta >= threshold:
            expected.append(str(target))
    if selected != tuple(expected):
        raise ValueError(
            "F1 target scope does not match the frozen material-gain rule"
        )
    status = str(selection["status"])
    if bool(selected) != (status == "CONSTRUCTION_CANDIDATE"):
        raise ValueError("F1 target scope/status contract is inconsistent")
    policy_payload = {
        "cycle_id": cycle_id,
        "hypothesis_id": "T1_PHASE",
        "parent_policy_id": parent_policy_id,
        "parent_policy_hash": parent_policy_hash,
        "target_scope": selected,
        "minimum_target_gain": threshold,
        "config_hash": config_hash,
        "feature_schema_hash": feature_schema_hash,
        "source_metrics_hash": source_metrics_hash,
        "phase_weight": 0.5,
        "seed_aggregation_contract": "NONE",
        "status": status,
    }
    frozen_hash = hashlib.sha256(
        canonical_json_bytes(policy_payload)
    ).hexdigest()
    return PhaseF1SelectionContract(
        candidate_policy_id=f"P3_candidate_{frozen_hash[:12]}",
        cycle_id=cycle_id,
        hypothesis_id="T1_PHASE",
        parent_policy_id=parent_policy_id,
        parent_policy_hash=parent_policy_hash,
        target_scope=selected,
        minimum_target_gain=threshold,
        config_hash=config_hash,
        feature_schema_hash=feature_schema_hash,
        source_metrics_hash=source_metrics_hash,
        frozen_policy_hash=frozen_hash,
        status=status,
    )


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
