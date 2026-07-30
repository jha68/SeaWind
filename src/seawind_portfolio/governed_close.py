"""Reusable pre-leaderboard cycle-close validation."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence

from .jsonio import canonical_json_bytes


_NON_AUTHORIZED_OUTCOMES = {
    "REJECT",
    "HOLD",
    "INTEGRITY_FAILED",
    "REPLAY_FAILED",
    "UNAVAILABLE_FOR_COMPARISON",
}


def verify_stage4_decision(decision: Mapping[str, object]) -> None:
    supplied = str(decision.get("decision_hash", ""))
    unsigned = {
        key: value for key, value in decision.items() if key != "decision_hash"
    }
    expected = hashlib.sha256(canonical_json_bytes(unsigned)).hexdigest()
    if supplied != expected:
        raise ValueError("Stage 4 decision hash is invalid")
    if (
        decision.get("promotion_sealed_before_leaderboard") is not True
        or decision.get("leaderboard_evidence_used") is not False
    ):
        raise ValueError("cycle close requires a sealed pre-leaderboard decision")


def build_cycle_close_record(
    decision: Mapping[str, object],
    *,
    cycle_id: str,
    frozen_parent_policy_id: str,
    immutable_benchmark_id: str,
    immutable_public_total: float,
    next_cycle_backlog: Sequence[Mapping[str, object]],
    closed_at: str,
) -> dict[str, object]:
    verify_stage4_decision(decision)
    if decision.get("cycle_id") != cycle_id:
        raise ValueError("cycle close received the wrong decision")
    roles = decision.get("submission_roles")
    if not isinstance(roles, Mapping):
        raise ValueError("cycle decision has no submission roles")
    has_role = any(value is not None for value in roles.values())
    outcome = str(decision["decision_outcome"])
    if outcome in _NON_AUTHORIZED_OUTCOMES:
        if has_role:
            raise ValueError("non-promoted policy retained a submission role")
        if decision["next_parent_policy_id"] != frozen_parent_policy_id:
            raise ValueError("non-promoted policy changed the frozen parent")
    current_parent = str(decision["next_parent_policy_id"])
    return {
        "cycle_id": cycle_id,
        "status": "CLOSED",
        "source_stage4_decision_id": decision["decision_id"],
        "source_stage4_decision_hash": decision["decision_hash"],
        "decision_outcome": outcome,
        "applied_next_parent_policy_id": current_parent,
        "parent_changed": current_parent != frozen_parent_policy_id,
        "full_refit_status": (
            "AUTHORIZED_BY_STAGE4" if has_role else "NOT_AUTHORIZED"
        ),
        "submission_status": (
            "PENDING_AUTHORIZED_BUILD" if has_role else "NOT_CREATED"
        ),
        "leaderboard_probe_status": (
            "PENDING_LIMITED_PROBE" if has_role else "NOT_RUN"
        ),
        "submission_champion_update": "NO_NEW_SUBMISSION",
        "immutable_benchmark": {
            "benchmark_id": immutable_benchmark_id,
            "public_total": immutable_public_total,
            "role": "IMMUTABLE_BENCHMARK_ONLY",
        },
        "next_cycle_backlog": [dict(item) for item in next_cycle_backlog],
        "next_cycle_max_independent_hypotheses": 3,
        "leaderboard_evidence_used_for_close": False,
        "closed_at": closed_at,
    }
