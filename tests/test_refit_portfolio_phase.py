from __future__ import annotations

from dataclasses import replace

import pytest

from refit_portfolio_phase import (
    PhaseRefitContract,
    assert_phase_refit_contract,
    authorize_phase_refit,
)
from seawind_portfolio.contracts import DecisionOutcome


def contract() -> PhaseRefitContract:
    return PhaseRefitContract(
        candidate_policy_id="P3",
        shifts=(-2, -1, 0, 1, 2),
        logistic_c=0.25,
        phase_weight=0.5,
        target_scope=("G1", "G3"),
        edge_policy="ANCHOR_IDENTITY_FILL",
        feature_schema_hash="43-features",
        action_rule_hash="actions",
    )


@pytest.mark.parametrize(
    "outcome",
    (
        DecisionOutcome.CYCLE_APPROVED,
        DecisionOutcome.BOUNDED_UPSIDE,
        DecisionOutcome.ORTHOGONAL_DIVERSITY,
    ),
)
def test_refit_requires_stage4_eligible_outcome_and_submission_role(
    outcome: DecisionOutcome,
) -> None:
    authorize_phase_refit(
        outcome=outcome,
        assigned_submission_role="A",
        policy_id="P3",
        authorized_policy_id="P3",
        decision_hash="decision-hash",
    )


def test_refit_rejects_hold_wrong_policy_or_missing_role() -> None:
    with pytest.raises(ValueError, match="outcome"):
        authorize_phase_refit(
            outcome=DecisionOutcome.HOLD,
            assigned_submission_role="B",
            policy_id="P3",
            authorized_policy_id="P3",
            decision_hash="decision-hash",
        )
    with pytest.raises(ValueError, match="policy"):
        authorize_phase_refit(
            outcome=DecisionOutcome.CYCLE_APPROVED,
            assigned_submission_role="A",
            policy_id="P3",
            authorized_policy_id="P2",
            decision_hash="decision-hash",
        )
    with pytest.raises(ValueError, match="role"):
        authorize_phase_refit(
            outcome=DecisionOutcome.CYCLE_APPROVED,
            assigned_submission_role=None,
            policy_id="P3",
            authorized_policy_id="P3",
            decision_hash="decision-hash",
        )


@pytest.mark.parametrize(
    ("field", "value"),
    (
        ("shifts", (-1, 0, 1)),
        ("logistic_c", 1.0),
        ("phase_weight", 0.4),
        ("target_scope", ("G3",)),
        ("edge_policy", "WRAP"),
        ("feature_schema_hash", "changed"),
        ("action_rule_hash", "changed"),
    ),
)
def test_full_history_refit_cannot_change_phase_policy(
    field: str,
    value: object,
) -> None:
    frozen = contract()
    changed = replace(frozen, **{field: value})
    with pytest.raises(ValueError, match=field):
        assert_phase_refit_contract(frozen, changed)
