from __future__ import annotations

import hashlib

import pytest

from seawind_portfolio.governed_close import build_cycle_close_record
from seawind_portfolio.jsonio import canonical_json_bytes


def _decision() -> dict[str, object]:
    unsigned = {
        "decision_id": "cycle_003_stage4",
        "cycle_id": "cycle_003",
        "decision_outcome": "REJECT",
        "next_parent_policy_id": "P0",
        "submission_roles": {
            "cycle_approved_policy_id": None,
            "bounded_upside_policy_id": None,
            "orthogonal_diversity_policy_id": None,
        },
        "promotion_sealed_before_leaderboard": True,
        "leaderboard_evidence_used": False,
    }
    return {
        **unsigned,
        "decision_hash": hashlib.sha256(
            canonical_json_bytes(unsigned)
        ).hexdigest(),
    }


def test_rejected_cycle_close_keeps_parent_and_forbids_refit() -> None:
    result = build_cycle_close_record(
        _decision(),
        cycle_id="cycle_003",
        frozen_parent_policy_id="P0",
        immutable_benchmark_id="V9.3",
        immutable_public_total=0.63,
        next_cycle_backlog=(),
        closed_at="2026-07-30T00:00:00Z",
    )

    assert result["parent_changed"] is False
    assert result["full_refit_status"] == "NOT_AUTHORIZED"
    assert result["submission_status"] == "NOT_CREATED"


def test_rejected_cycle_close_cannot_retain_submission_role() -> None:
    decision = _decision()
    decision["submission_roles"]["bounded_upside_policy_id"] = "P1"
    unsigned = {
        key: value for key, value in decision.items() if key != "decision_hash"
    }
    decision["decision_hash"] = hashlib.sha256(
        canonical_json_bytes(unsigned)
    ).hexdigest()

    with pytest.raises(ValueError, match="retained a submission role"):
        build_cycle_close_record(
            decision,
            cycle_id="cycle_003",
            frozen_parent_policy_id="P0",
            immutable_benchmark_id="V9.3",
            immutable_public_total=0.63,
            next_cycle_backlog=(),
            closed_at="2026-07-30T00:00:00Z",
        )
