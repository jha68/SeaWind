from __future__ import annotations

from dataclasses import replace

import pandas as pd
import pytest

from seawind_portfolio.batches import EvaluationBatch, LabelAccessManifest
from seawind_portfolio.contracts import ExpectedPredictionSlot, PolicyStatus
from seawind_portfolio.phase_policy import (
    PhaseF1SelectionContract,
    PhasePolicyParts,
    PhaseStageContract,
    assert_phase_stage_chronology,
    build_phase_f1_selection_contract,
    seal_phase_policy,
    verify_phase_f3_training_grant,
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


def test_f3_training_grant_must_match_frozen_contract_hash() -> None:
    access = manifest()
    verify_phase_f3_training_grant(access, "f3-contract")

    with pytest.raises(ValueError, match="contract"):
        verify_phase_f3_training_grant(access, "different-contract")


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


def test_f1_selection_contract_freezes_only_materially_positive_targets() -> None:
    metrics = {
        "target_discovery": {
            "kpx_group_1": {"total_delta": -0.001},
            "kpx_group_2": {"total_delta": 0.0021},
            "kpx_group_3": {"total_delta": -0.0015},
        },
        "target_scope_selection": {
            "target_scope": ["kpx_group_2"],
            "status": "CONSTRUCTION_CANDIDATE",
            "minimum_target_gain": 0.0007,
        },
    }

    contract = build_phase_f1_selection_contract(
        metrics,
        cycle_id="cycle_001",
        parent_policy_id="P0",
        parent_policy_hash="parent-hash",
        config_hash="config-hash",
        feature_schema_hash="feature-hash",
        source_metrics_hash="metrics-hash",
    )

    assert isinstance(contract, PhaseF1SelectionContract)
    assert contract.target_scope == ("kpx_group_2",)
    assert contract.status == "CONSTRUCTION_CANDIDATE"
    assert contract.frozen_policy_hash
