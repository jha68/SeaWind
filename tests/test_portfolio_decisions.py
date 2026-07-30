from __future__ import annotations

import pytest

from seawind_portfolio.contracts import DecisionOutcome
from seawind_portfolio.decisions import (
    DecisionAuthorization,
    ParentSelectionRule,
    PolicyDecision,
    apply_manual_override,
    assert_stage4_authorized,
    assign_submission_roles,
    choose_next_parent,
)


def decision(
    policy_id: str,
    *,
    outcome: DecisionOutcome = DecisionOutcome.CYCLE_APPROVED,
    nested: float = 0.001,
    dual: float = 0.0005,
    worst: float = -0.0002,
    complexity: int = 1,
    correction: float = 0.01,
    axis: str = "G3",
    combined: bool = False,
    combination_pass: bool = False,
) -> PolicyDecision:
    return PolicyDecision(
        candidate_policy_id=policy_id,
        outcome=outcome,
        nested_promotion_metric=nested,
        dual_selection_delta=dual,
        worst_target_delta=worst,
        complexity_rank=complexity,
        mean_absolute_correction=correction,
        axis=axis,
        is_combined=combined,
        combination_gate_pass=combination_pass,
        lineage_id=f"lineage_{axis}",
    )


def test_full_refit_and_submission_require_pre_leaderboard_stage4_hash() -> None:
    authorization = DecisionAuthorization(
        decision_id="decision_001",
        decision_hash="decision-hash",
        decision_input_keys=("nested", "dual", "worst_target"),
        manual_override=False,
    )
    assert_stage4_authorized(authorization, action="FULL_REFIT")

    with pytest.raises(ValueError, match="leaderboard"):
        assert_stage4_authorized(
            DecisionAuthorization(
                decision_id="decision_002",
                decision_hash="decision-hash",
                decision_input_keys=("nested", "public_total"),
                manual_override=False,
            ),
            action="SUBMISSION",
        )
    with pytest.raises(ValueError, match="decision hash"):
        assert_stage4_authorized(
            DecisionAuthorization(
                decision_id="decision_003",
                decision_hash="",
                decision_input_keys=("nested",),
                manual_override=False,
            ),
            action="FULL_REFIT",
        )


def test_combined_policy_wins_only_after_both_promotion_and_combination_gate() -> None:
    rule = ParentSelectionRule(axis_priority=("G3", "PHASE", "G1"))
    individual = decision("P2")
    combined = decision(
        "P4",
        nested=0.0009,
        combined=True,
        combination_pass=True,
        axis="COMBINED",
    )
    assert choose_next_parent((individual, combined), rule) == "P4"

    failed_combination = decision(
        "P4_failed",
        combined=True,
        combination_pass=False,
        axis="COMBINED",
    )
    assert choose_next_parent((individual, failed_combination), rule) == "P2"


def test_parent_tie_break_is_frozen_metric_then_simplicity_correction_axis() -> None:
    rule = ParentSelectionRule(axis_priority=("G3", "PHASE", "G1"))
    g1 = decision("P1", complexity=2, correction=0.005, axis="G1")
    phase = decision("P3", complexity=1, correction=0.02, axis="PHASE")
    g3 = decision("P2", complexity=1, correction=0.02, axis="G3")

    assert choose_next_parent((g1, phase, g3), rule) == "P2"


def test_submission_roles_are_distinct_and_one_per_lineage() -> None:
    portfolio = assign_submission_roles(
        (
            decision("approved"),
            decision(
                "bounded",
                outcome=DecisionOutcome.BOUNDED_UPSIDE,
                axis="PHASE",
            ),
            decision(
                "diversity",
                outcome=DecisionOutcome.ORTHOGONAL_DIVERSITY,
                axis="G1",
            ),
            decision(
                "bounded_duplicate",
                outcome=DecisionOutcome.BOUNDED_UPSIDE,
                axis="PHASE",
                nested=0.0009,
            ),
        )
    )
    assert portfolio.cycle_approved_policy_id == "approved"
    assert portfolio.bounded_upside_policy_id == "bounded"
    assert portfolio.orthogonal_diversity_policy_id == "diversity"


def test_manual_override_can_only_be_more_conservative() -> None:
    assert (
        apply_manual_override(DecisionOutcome.CYCLE_APPROVED, DecisionOutcome.HOLD)
        is DecisionOutcome.HOLD
    )
    with pytest.raises(ValueError, match="conservative"):
        apply_manual_override(DecisionOutcome.REJECT, DecisionOutcome.CYCLE_APPROVED)

