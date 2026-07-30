from __future__ import annotations

import pytest

from seawind_portfolio.contracts import PolicyStatus
from seawind_portfolio.policies import (
    PolicyArtifactPart,
    PolicyParts,
    ScoredEvaluation,
    calculate_nested_combination_gain,
    calculate_nested_evidence,
    seal_candidate_policy,
)


def artifact(role: str, *, policy_hash: str = "frozen") -> PolicyArtifactPart:
    return PolicyArtifactPart(
        artifact_id=f"artifact_{role.lower()}",
        artifact_role=role,
        protocol_id={
            "F2": "nested",
            "F3": "nested",
            "CANONICAL": "canonical",
            "RECENT": "recent",
        }.get(role, "audit"),
        fold_id=role,
        frozen_policy_hash=policy_hash,
    )


def policy_parts(
    *,
    seed_contract: str,
    required: tuple[str, ...],
    parts: tuple[PolicyArtifactPart, ...],
) -> PolicyParts:
    return PolicyParts(
        candidate_policy_id="policy_g3",
        cycle_id="cycle_001",
        hypothesis_id="T1_G3",
        parent_policy_id="P0",
        role="BOUNDED_SPECIALIST",
        target_scope=("G3",),
        artifacts=parts,
        seed_aggregation_contract=seed_contract,
        required_artifact_roles=required,
        frozen_policy_hash="frozen",
        comparison_policy_id="P0",
    )


def test_g3_policy_requires_seed_aggregate_but_phase_does_not() -> None:
    common = tuple(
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
    )
    with pytest.raises(ValueError, match="SEED_AGGREGATE"):
        seal_candidate_policy(
            policy_parts(
                seed_contract="MEAN_17_42_73",
                required=(
                    "F2",
                    "F3",
                    "CANONICAL",
                    "RECENT",
                    "DIAGNOSTIC",
                    "IDENTITY",
                    "REPLAY",
                    "SEED_AGGREGATE",
                ),
                parts=common,
            )
        )

    phase = seal_candidate_policy(
        policy_parts(
            seed_contract="NONE",
            required=(
                "F2",
                "F3",
                "CANONICAL",
                "RECENT",
                "DIAGNOSTIC",
                "IDENTITY",
                "REPLAY",
            ),
            parts=common,
        )
    )
    assert phase.status is PolicyStatus.SEALED


def test_policy_rejects_mixed_frozen_policy_hashes() -> None:
    with pytest.raises(ValueError, match="frozen policy hash"):
        seal_candidate_policy(
            policy_parts(
                seed_contract="NONE",
                required=("F2", "F3"),
                parts=(artifact("F2"), artifact("F3", policy_hash="changed")),
            )
        )


def test_nested_mean_is_equal_weighted_fold_delta_not_pooled_rows() -> None:
    evidence = calculate_nested_evidence(
        ScoredEvaluation("eval_f2", "F2", 0.001, 100),
        ScoredEvaluation("eval_f3", "F3", -0.0002, 1000),
    )
    assert evidence.nested_mean_delta == pytest.approx(0.0004)
    assert evidence.pooled_row_delta is None


def test_combination_gain_uses_stage_specific_frozen_references() -> None:
    evidence = calculate_nested_combination_gain(
        ScoredEvaluation("p4_f2", "F2", 0.0008, 100),
        ScoredEvaluation("p4_f3", "F3", 0.0007, 100),
        ScoredEvaluation("bs_f2", "F2", 0.0003, 100),
        ScoredEvaluation("bs_f3", "F3", 0.0005, 100),
    )
    assert evidence.f2_combination_gain == pytest.approx(0.0005)
    assert evidence.f3_combination_gain == pytest.approx(0.0002)
    assert evidence.nested_combination_gain == pytest.approx(0.00035)

