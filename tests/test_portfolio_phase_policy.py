from __future__ import annotations

from dataclasses import replace

import pandas as pd
import pytest

from seawind_portfolio.batches import EvaluationBatch, LabelAccessManifest
from seawind_portfolio.contracts import ExpectedPredictionSlot, PolicyStatus
from seawind_portfolio.phase_policy import (
    PhasePolicyParts,
    PhaseStageContract,
    assert_phase_stage_chronology,
    seal_phase_policy,
)
from seawind_portfolio.policies import PolicyArtifactPart


def manifest() -> LabelAccessManifest:
    return LabelAccessManifest.create(
        manifest_id="f3-labels",
        training_stage_id="F3",
        granted_stage_ids=("F1", "F2"),
        source_batch_id="batch_f2",
        source_batch_hash="batch-hash",
        target_contract_hash="f3-contract",
    )


def stage_contract(stage: str) -> PhaseStageContract:
    return PhaseStageContract(
        stage_id=stage,
        candidate_policy_id="P3_candidate",
        target_scope=("G1", "G3"),
        config_hash="config",
        feature_schema_hash="features",
        phase_weight=0.5,
        action_rule_hash="actions",
        frozen_policy_hash="policy-hash",
        training_cutoff=f"{stage}-cutoff",
        label_access_manifest_hash="f3-labels" if stage == "F3" else "f1-only",
    )


def artifact(role: str) -> PolicyArtifactPart:
    return PolicyArtifactPart(
        artifact_id=f"phase_{role.lower()}",
        artifact_role=role,
        protocol_id=role.lower(),
        fold_id=role,
        frozen_policy_hash="policy-hash",
    )


def test_f2_and_f3_training_labels_are_strictly_prior() -> None:
    history = pd.to_datetime(["2023-01-01", "2023-12-31"])
    assert_phase_stage_chronology(
        "F2",
        history,
        pd.Timestamp("2024-01-01"),
        None,
    )
    with pytest.raises(ValueError, match="strictly-prior"):
        assert_phase_stage_chronology(
            "F2",
            pd.to_datetime(["2024-01-01"]),
            pd.Timestamp("2024-01-01"),
            None,
        )
    assert_phase_stage_chronology(
        "F3",
        pd.to_datetime(["2024-06-30"]),
        pd.Timestamp("2024-07-01"),
        manifest(),
    )
    with pytest.raises(ValueError, match="manifest"):
        assert_phase_stage_chronology(
            "F3",
            pd.to_datetime(["2024-06-30"]),
            pd.Timestamp("2024-07-01"),
            None,
        )


def test_phase_metric_stays_behind_shared_batch_barrier() -> None:
    phase = ExpectedPredictionSlot(
        "P3_candidate", "nested", "F3", ("G1", "G3"), "single"
    )
    parent = ExpectedPredictionSlot("P0", "nested", "F3", ("G1", "G3"), "parent")
    batch = EvaluationBatch("batch_f3", "cycle_001", "F3")
    batch.register_expected((phase, parent))
    batch.bind_artifact(phase, "phase_f3")

    with pytest.raises(RuntimeError, match="incomplete"):
        batch.seal()
    with pytest.raises(RuntimeError, match="batch"):
        batch.release_metrics()


def test_dual_protocol_must_share_exact_nested_policy_contract() -> None:
    contracts = (
        stage_contract("F2"),
        stage_contract("F3"),
        stage_contract("CANONICAL"),
        replace(stage_contract("RECENT"), phase_weight=0.4),
    )
    with pytest.raises(ValueError, match="phase_weight"):
        seal_phase_policy(
            PhasePolicyParts(
                cycle_id="cycle_001",
                hypothesis_id="T1_PHASE",
                parent_policy_id="P0",
                contracts=contracts,
                artifacts=tuple(
                    artifact(role)
                    for role in (
                        "F2",
                        "F3",
                        "CANONICAL",
                        "RECENT",
                        "DIAGNOSTIC",
                        "IDENTITY",
                        "REPLAY",
                    )
                ),
            )
        )


def test_phase_policy_seals_without_seed_aggregate() -> None:
    policy = seal_phase_policy(
        PhasePolicyParts(
            cycle_id="cycle_001",
            hypothesis_id="T1_PHASE",
            parent_policy_id="P0",
            contracts=tuple(
                stage_contract(stage)
                for stage in ("F2", "F3", "CANONICAL", "RECENT")
            ),
            artifacts=tuple(
                artifact(role)
                for role in (
                    "F2",
                    "F3",
                    "CANONICAL",
                    "RECENT",
                    "DIAGNOSTIC",
                    "IDENTITY",
                    "REPLAY",
                )
            ),
        )
    )
    assert policy.status is PolicyStatus.SEALED
    assert policy.seed_aggregation_contract == "NONE"
