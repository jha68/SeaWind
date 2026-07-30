from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from seawind_portfolio.hashing import file_sha256
from seawind_portfolio.jsonio import atomic_write_json, canonical_json_bytes


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Apply the sealed Stage 4 result and close Cycle 1."
    )
    parser.add_argument("--cycle-root", type=Path, required=True)
    parser.add_argument("--stage4-decision", type=Path, required=True)
    parser.add_argument("--blueprint", type=Path, required=True)
    return parser.parse_args()


def _verify_decision(decision: dict[str, object]) -> None:
    supplied = str(decision["decision_hash"])
    unsigned = {
        key: value
        for key, value in decision.items()
        if key != "decision_hash"
    }
    expected = hashlib.sha256(canonical_json_bytes(unsigned)).hexdigest()
    if supplied != expected:
        raise ValueError("Stage 4 decision hash is invalid")
    if (
        decision.get("promotion_sealed_before_leaderboard") is not True
        or decision.get("leaderboard_evidence_used") is not False
    ):
        raise ValueError("cycle close requires a pre-leaderboard decision")


def main() -> None:
    args = parse_args()
    decision = json.loads(
        args.stage4_decision.read_text(encoding="utf-8")
    )
    blueprint = json.loads(args.blueprint.read_text(encoding="utf-8"))
    _verify_decision(decision)
    roles = decision["submission_roles"]
    has_submission_role = any(value is not None for value in roles.values())
    if decision["decision_outcome"] == "REJECT" and has_submission_role:
        raise ValueError("rejected cycle cannot retain a submission role")
    current_parent = str(decision["next_parent_policy_id"])
    close_unsigned = {
        "cycle_id": "cycle_001",
        "status": "CLOSED",
        "source_stage4_decision_id": decision["decision_id"],
        "source_stage4_decision_hash": decision["decision_hash"],
        "decision_outcome": decision["decision_outcome"],
        "applied_next_parent_policy_id": current_parent,
        "parent_changed": current_parent
        != "parent_cycle_001_reconstructed_approximation_5b0b1ab9811f",
        "full_refit_status": (
            "NOT_AUTHORIZED_NO_SUBMISSION_ROLE"
            if not has_submission_role
            else "AUTHORIZED_EXTERNALLY"
        ),
        "submission_status": (
            "NOT_CREATED_NO_SUBMISSION_ROLE"
            if not has_submission_role
            else "PENDING_AUTHORIZED_BUILD"
        ),
        "leaderboard_probe_status": (
            "NOT_RUN_NO_SUBMISSION_ROLE"
            if not has_submission_role
            else "PENDING_LIMITED_PROBE"
        ),
        "submission_champion_update": "NO_NEW_SUBMISSION",
        "immutable_benchmark": {
            "benchmark_id": blueprint["immutable_benchmark_id"],
            "public_total": blueprint["immutable_public_total"],
            "role": "IMMUTABLE_BENCHMARK_ONLY",
        },
        "next_cycle_backlog": [
            {
                "hypothesis_id": "T2_B_G1_SMALL_RESIDUAL_ADAPTER",
                "tier": "TIER_2",
                "eligibility": "ELIGIBLE",
                "scope": "G1_PRIMARY_G2_CONDITIONAL_SHADOW",
                "reason": "INDEPENDENT_BASE_TIER2_HYPOTHESIS",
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
                "reason": "PHASE_FAILED_WORST_COHORT_GATE",
                "diagnostic_note": "F3 month 11 requires independent error-axis investigation",
            },
            {
                "hypothesis_id": "T2_D_G1_SEASONAL_ROUTER",
                "tier": "TIER_2",
                "eligibility": "NOT_ELIGIBLE",
                "reason": "T1_G1_STATIC_GRAFT_NOT_CYCLE_APPROVED",
            },
        ],
        "next_cycle_max_independent_hypotheses": 3,
        "closed_at": (
            datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        ),
    }
    close_hash = hashlib.sha256(
        canonical_json_bytes(close_unsigned)
    ).hexdigest()
    close_record = {**close_unsigned, "cycle_close_hash": close_hash}
    close_path = args.cycle_root / "cycle_close_record.json"
    atomic_write_json(close_path, close_record)

    key_paths = [
        args.stage4_decision,
        close_path,
        args.cycle_root
        / "decisions"
        / "phase_stage4_gate_matrix.json",
        args.cycle_root
        / "phase"
        / "audits"
        / "hard_cohort_gate_matrix.parquet",
        args.cycle_root
        / "metrics"
        / "released"
        / "portfolio_f2_confirmation.json",
        args.cycle_root
        / "metrics"
        / "released"
        / "portfolio_f3_confirmation.json",
        args.cycle_root
        / "metrics"
        / "released"
        / "phase_dual_stability.json",
    ]
    artifact_hashes = {
        str(path.relative_to(args.cycle_root)): file_sha256(path)
        for path in key_paths
    }
    root_unsigned = {
        "cycle_id": "cycle_001",
        "cycle_close_hash": close_hash,
        "stage4_decision_hash": decision["decision_hash"],
        "key_artifact_hashes": artifact_hashes,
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
                "applied_next_parent_policy_id": current_parent,
                "parent_changed": close_record["parent_changed"],
                "full_refit_status": close_record["full_refit_status"],
                "submission_status": close_record["submission_status"],
                "eligible_next_cycle_hypotheses": [
                    item["hypothesis_id"]
                    for item in close_record["next_cycle_backlog"]
                    if item["eligibility"] == "ELIGIBLE"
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
