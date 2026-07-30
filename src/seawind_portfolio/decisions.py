"""Side-effect-free Stage-4 decision and portfolio selection rules."""

from __future__ import annotations

from dataclasses import dataclass

from .contracts import DecisionOutcome


@dataclass(frozen=True)
class DecisionAuthorization:
    decision_id: str
    decision_hash: str
    decision_input_keys: tuple[str, ...]
    manual_override: bool


@dataclass(frozen=True)
class PolicyDecision:
    candidate_policy_id: str
    outcome: DecisionOutcome
    nested_promotion_metric: float
    dual_selection_delta: float
    worst_target_delta: float
    complexity_rank: int
    mean_absolute_correction: float
    axis: str
    is_combined: bool
    combination_gate_pass: bool
    lineage_id: str


@dataclass(frozen=True)
class ParentSelectionRule:
    axis_priority: tuple[str, ...]
    current_parent_policy_id: str = "P0"


@dataclass(frozen=True)
class SubmissionPortfolio:
    cycle_approved_policy_id: str | None
    bounded_upside_policy_id: str | None
    orthogonal_diversity_policy_id: str | None


def assert_stage4_authorized(
    authorization: DecisionAuthorization,
    *,
    action: str,
) -> None:
    if action not in {"FULL_REFIT", "SUBMISSION", "LEADERBOARD_PROBE"}:
        raise ValueError(f"unsupported governed action: {action}")
    if not authorization.decision_hash:
        raise ValueError(f"{action} requires a sealed Stage 4 decision hash")
    forbidden = [
        key
        for key in authorization.decision_input_keys
        if "public" in key.lower() or "leaderboard" in key.lower()
    ]
    if forbidden:
        raise ValueError(
            f"leaderboard evidence is forbidden in Stage 4 decision input: {forbidden}"
        )


def _axis_rank(axis: str, rule: ParentSelectionRule) -> int:
    try:
        return rule.axis_priority.index(axis)
    except ValueError:
        return len(rule.axis_priority)


def _decision_sort_key(
    decision: PolicyDecision,
    rule: ParentSelectionRule,
) -> tuple[float, float, float, int, float, int, str]:
    return (
        -decision.nested_promotion_metric,
        -decision.dual_selection_delta,
        -decision.worst_target_delta,
        decision.complexity_rank,
        decision.mean_absolute_correction,
        _axis_rank(decision.axis, rule),
        decision.candidate_policy_id,
    )


def choose_next_parent(
    decisions: tuple[PolicyDecision, ...],
    rule: ParentSelectionRule,
) -> str:
    approved = [
        decision
        for decision in decisions
        if decision.outcome is DecisionOutcome.CYCLE_APPROVED
    ]
    combined = [
        decision
        for decision in approved
        if decision.is_combined and decision.combination_gate_pass
    ]
    if combined:
        return sorted(combined, key=lambda item: _decision_sort_key(item, rule))[0].candidate_policy_id
    individuals = [decision for decision in approved if not decision.is_combined]
    if not individuals:
        return rule.current_parent_policy_id
    return sorted(
        individuals,
        key=lambda item: _decision_sort_key(item, rule),
    )[0].candidate_policy_id


def _best_for_outcome(
    decisions: tuple[PolicyDecision, ...],
    outcome: DecisionOutcome,
) -> str | None:
    eligible = [decision for decision in decisions if decision.outcome is outcome]
    if not eligible:
        return None
    by_lineage: dict[str, PolicyDecision] = {}
    for decision in eligible:
        current = by_lineage.get(decision.lineage_id)
        if current is None or decision.nested_promotion_metric > current.nested_promotion_metric:
            by_lineage[decision.lineage_id] = decision
    return max(
        by_lineage.values(),
        key=lambda item: (
            item.nested_promotion_metric,
            item.dual_selection_delta,
            item.worst_target_delta,
        ),
    ).candidate_policy_id


def assign_submission_roles(
    decisions: tuple[PolicyDecision, ...],
) -> SubmissionPortfolio:
    return SubmissionPortfolio(
        cycle_approved_policy_id=_best_for_outcome(
            decisions, DecisionOutcome.CYCLE_APPROVED
        ),
        bounded_upside_policy_id=_best_for_outcome(
            decisions, DecisionOutcome.BOUNDED_UPSIDE
        ),
        orthogonal_diversity_policy_id=_best_for_outcome(
            decisions, DecisionOutcome.ORTHOGONAL_DIVERSITY
        ),
    )


def apply_manual_override(
    automatic: DecisionOutcome,
    requested: DecisionOutcome,
) -> DecisionOutcome:
    conservatism = {
        DecisionOutcome.CYCLE_APPROVED: 4,
        DecisionOutcome.ORTHOGONAL_DIVERSITY: 3,
        DecisionOutcome.BOUNDED_UPSIDE: 3,
        DecisionOutcome.HOLD: 2,
        DecisionOutcome.REJECT: 1,
        DecisionOutcome.UNAVAILABLE_FOR_COMPARISON: 1,
        DecisionOutcome.INTEGRITY_FAILED: 0,
        DecisionOutcome.REPLAY_FAILED: 0,
    }
    if conservatism[requested] > conservatism[automatic]:
        raise ValueError("manual override must be equally or more conservative")
    return requested

