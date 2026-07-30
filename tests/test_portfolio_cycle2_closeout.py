from __future__ import annotations

import hashlib

import pytest

from close_portfolio_cycle2 import build_cycle2_close_record
from seawind_portfolio.jsonio import canonical_json_bytes


def _decision() -> dict[str, object]:
    unsigned = {
        "decision_id": "cycle_002_stage4",
        "cycle_id": "cycle_002",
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


def test_rejected_cycle_applies_sealed_parent_and_creates_no_submission() -> None:
    close = build_cycle2_close_record(
        _decision(),
        frozen_parent_policy_id="P0",
        immutable_benchmark_id="V9.3",
        immutable_public_total=0.6341,
        closed_at="2026-07-30T00:00:00Z",
    )

    assert close["decision_outcome"] == "REJECT"
    assert close["applied_next_parent_policy_id"] == "P0"
    assert close["parent_changed"] is False
    assert close["full_refit_status"] == "NOT_AUTHORIZED"
    assert close["submission_status"] == "NOT_CREATED"
    assert close["leaderboard_probe_status"] == "NOT_RUN"


def test_closeout_rejects_tampered_or_post_leaderboard_decision() -> None:
    decision = _decision()
    decision["next_parent_policy_id"] = "tampered"
    with pytest.raises(ValueError, match="hash"):
        build_cycle2_close_record(
            decision,
            frozen_parent_policy_id="P0",
            immutable_benchmark_id="V9.3",
            immutable_public_total=0.6341,
            closed_at="2026-07-30T00:00:00Z",
        )

    decision = _decision()
    unsigned = {
        key: value for key, value in decision.items() if key != "decision_hash"
    }
    unsigned["leaderboard_evidence_used"] = True
    unsigned["decision_hash"] = hashlib.sha256(
        canonical_json_bytes(
            {key: value for key, value in unsigned.items() if key != "decision_hash"}
        )
    ).hexdigest()
    with pytest.raises(ValueError, match="leaderboard"):
        build_cycle2_close_record(
            unsigned,
            frozen_parent_policy_id="P0",
            immutable_benchmark_id="V9.3",
            immutable_public_total=0.6341,
            closed_at="2026-07-30T00:00:00Z",
        )
