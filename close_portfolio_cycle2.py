from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from seawind_portfolio.hashing import file_sha256
from seawind_portfolio.jsonio import atomic_write_json, canonical_json_bytes


def _verify_decision(decision: dict[str, object]) -> None:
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
        raise ValueError(
            "cycle close requires a sealed pre-leaderboard decision"
        )


def build_cycle2_close_record(
    decision: dict[str, object],
    *,
    frozen_parent_policy_id: str,
    immutable_benchmark_id: str,
    immutable_public_total: float,
    closed_at: str,
) -> dict[str, object]:
    _verify_decision(decision)
    if decision.get("cycle_id") != "cycle_002":
        raise ValueError("Cycle 2 close received the wrong decision")
    roles = decision.get("submission_roles")
    if not isinstance(roles, dict):
        raise ValueError("Cycle 2 decision has no submission roles")
    has_role = any(value is not None for value in roles.values())
    outcome = str(decision["decision_outcome"])
    if outcome in {"REJECT", "HOLD", "INTEGRITY_FAILED", "REPLAY_FAILED"}:
        if has_role:
            raise ValueError("non-promoted Cycle 2 policy retained a role")
        if decision["next_parent_policy_id"] != frozen_parent_policy_id:
            raise ValueError("non-promoted Cycle 2 changed the frozen parent")
    current_parent = str(decision["next_parent_policy_id"])
    return {
        "cycle_id": "cycle_002",
        "status": "CLOSED",
        "source_stage4_decision_id": decision["decision_id"],
        "source_stage4_decision_hash": decision["decision_hash"],
        "decision_outcome": outcome,
        "applied_next_parent_policy_id": current_parent,
        "parent_changed": current_parent != frozen_parent_policy_id,
        "full_refit_status": (
            "NOT_AUTHORIZED" if not has_role else "AUTHORIZED_BY_STAGE4"
        ),
        "submission_status": (
            "NOT_CREATED" if not has_role else "PENDING_AUTHORIZED_BUILD"
        ),
        "leaderboard_probe_status": (
            "NOT_RUN" if not has_role else "PENDING_LIMITED_PROBE"
        ),
        "submission_champion_update": "NO_NEW_SUBMISSION",
        "immutable_benchmark": {
            "benchmark_id": immutable_benchmark_id,
            "public_total": immutable_public_total,
            "role": "IMMUTABLE_BENCHMARK_ONLY",
        },
        "next_cycle_backlog": [
            {
                "hypothesis_id": (
                    "T2_E_G1_SEASONAL_RELIABILITY_SHRINKAGE"
                ),
                "tier": "TIER_2",
                "eligibility": "ELIGIBLE_NEW_LINEAGE",
                "scope": "G1_ONLY",
                "reason": (
                    "RESIDUAL_SIGNAL_STRONG_BUT_JUNE_COHORT_AND_VOLUME_GUARDS_FAILED"
                ),
                "contract_note": (
                    "freeze one inference-available reliability policy before "
                    "F1; same-lineage cap or weight grid is forbidden"
                ),
            },
            {
                "hypothesis_id": "T2_A_G3_FAMILY_DISAGREEMENT_STATE",
                "tier": "TIER_2",
                "eligibility": "NOT_ELIGIBLE",
                "reason": "T1_G3_NOT_CYCLE_APPROVED",
            },
            {
                "hypothesis_id": "T2_C_PHASE_CONFIDENCE_SHRINKAGE",
                "tier": "TIER_2",
                "eligibility": "NOT_ELIGIBLE",
                "reason": "PHASE_NOT_CYCLE_APPROVED",
            },
            {
                "hypothesis_id": "T2_D_G1_SEASONAL_ROUTER",
                "tier": "TIER_2",
                "eligibility": "NOT_ELIGIBLE",
                "reason": "STATIC_GRAFT_NOT_CYCLE_APPROVED",
            },
        ],
        "next_cycle_max_independent_hypotheses": 3,
        "leaderboard_evidence_used_for_close": False,
        "closed_at": closed_at,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Apply the sealed Stage 4 result and close Cycle 2."
    )
    parser.add_argument("--cycle-root", type=Path, required=True)
    parser.add_argument("--stage4-decision", type=Path, required=True)
    parser.add_argument("--blueprint", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    decision = json.loads(
        args.stage4_decision.read_text(encoding="utf-8")
    )
    blueprint = json.loads(args.blueprint.read_text(encoding="utf-8"))
    cycle_registry = json.loads(
        (
            args.cycle_root
            / "registries"
            / "cycles"
            / "cycle_002.json"
        ).read_text(encoding="utf-8")
    )
    close_unsigned = build_cycle2_close_record(
        decision,
        frozen_parent_policy_id=str(
            cycle_registry["frozen_parent_policy_id"]
        ),
        immutable_benchmark_id=str(blueprint["immutable_benchmark_id"]),
        immutable_public_total=float(blueprint["immutable_public_total"]),
        closed_at=datetime.now(timezone.utc)
        .isoformat()
        .replace("+00:00", "Z"),
    )
    close_hash = hashlib.sha256(
        canonical_json_bytes(close_unsigned)
    ).hexdigest()
    close_record = {**close_unsigned, "cycle_close_hash": close_hash}
    close_path = args.cycle_root / "cycle_close_record.json"
    atomic_write_json(close_path, close_record)
    atomic_write_json(
        args.cycle_root
        / "registries"
        / "cycles"
        / "cycle_002_closed.json",
        {
            "cycle_id": "cycle_002",
            "status": "CLOSED",
            "source_cycle_contract_hash": cycle_registry[
                "cycle_contract_hash"
            ],
            "source_decision_id": decision["decision_id"],
            "source_decision_hash": decision["decision_hash"],
            "applied_next_parent_policy_id": close_record[
                "applied_next_parent_policy_id"
            ],
            "cycle_close_hash": close_hash,
        },
    )
    key_paths = [
        args.stage4_decision,
        close_path,
        args.cycle_root
        / "decisions"
        / "residual_stage4_gate_matrix.json",
        args.cycle_root
        / "residual"
        / "audits"
        / "residual_independent_audit.json",
        args.cycle_root
        / "residual"
        / "audits"
        / "hard_cohort_gate_matrix.parquet",
        args.cycle_root
        / "metrics"
        / "released"
        / "residual_f2_confirmation.json",
        args.cycle_root
        / "metrics"
        / "released"
        / "residual_f3_confirmation.json",
        args.cycle_root
        / "metrics"
        / "released"
        / "residual_dual_stability.json",
    ]
    root_unsigned = {
        "cycle_id": "cycle_002",
        "cycle_close_hash": close_hash,
        "stage4_decision_hash": decision["decision_hash"],
        "key_artifact_hashes": {
            str(path.relative_to(args.cycle_root)): file_sha256(path)
            for path in key_paths
        },
        "decision_immutable": True,
    }
    root_manifest = {
        **root_unsigned,
        "cycle_root_manifest_hash": hashlib.sha256(
            canonical_json_bytes(root_unsigned)
        ).hexdigest(),
    }
    atomic_write_json(
        args.cycle_root / "cycle_close_root_manifest.json",
        root_manifest,
    )
    print(
        json.dumps(
            {
                "status": close_record["status"],
                "decision_outcome": close_record["decision_outcome"],
                "applied_next_parent_policy_id": close_record[
                    "applied_next_parent_policy_id"
                ],
                "parent_changed": close_record["parent_changed"],
                "full_refit_status": close_record["full_refit_status"],
                "submission_status": close_record["submission_status"],
                "eligible_next_cycle_hypotheses": [
                    item["hypothesis_id"]
                    for item in close_record["next_cycle_backlog"]
                    if str(item["eligibility"]).startswith("ELIGIBLE")
                ],
                "cycle_close_hash": close_hash,
                "cycle_root_manifest_hash": root_manifest[
                    "cycle_root_manifest_hash"
                ],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
