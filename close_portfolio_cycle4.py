from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from seawind_portfolio.governed_close import build_cycle_close_record
from seawind_portfolio.hashing import file_sha256
from seawind_portfolio.jsonio import atomic_write_json, canonical_json_bytes


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Apply the sealed Cycle 4 decision and close the cycle."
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
    cycle_path = (
        args.cycle_root
        / "registries"
        / "cycles"
        / "cycle_004.json"
    )
    cycle = json.loads(cycle_path.read_text(encoding="utf-8"))
    refit_manifest_path = (
        args.cycle_root / "full_refit" / "full_refit_manifest.json"
    )
    refit_audit_path = (
        args.cycle_root / "full_refit" / "full_refit_independent_audit.json"
    )
    submission_manifest_path = (
        args.cycle_root / "submissions" / "cycle_approved_manifest.json"
    )
    submission_path = (
        args.cycle_root
        / "submissions"
        / "cycle_004_cycle_approved.csv"
    )
    refit = json.loads(refit_manifest_path.read_text(encoding="utf-8"))
    audit = json.loads(refit_audit_path.read_text(encoding="utf-8"))
    submission = json.loads(
        submission_manifest_path.read_text(encoding="utf-8")
    )
    approved = decision["submission_roles"]["cycle_approved_policy_id"]
    if (
        decision["decision_outcome"] != "CYCLE_APPROVED"
        or approved is None
        or refit["source_candidate_policy_id"] != approved
        or audit.get("passed") is not True
        or submission["candidate_policy_id"] != approved
        or submission["submission_csv_sha256"] != file_sha256(submission_path)
    ):
        raise ValueError("Cycle 4 approved delivery lineage is incomplete")
    backlog = (
        {
            "hypothesis_id": "T3_A_LOCAL_TABM_STANDALONE_BASE",
            "tier": "TIER_3",
            "eligibility": "ELIGIBLE_NEW_LINEAGE",
            "scope": "G1_PRIMARY",
            "reason": (
                "CYCLE_004_PROMOTED_STATE_RELIABILITY; NEXT_SCORE_MAXIMIZATION "
                "TRACK_TESTS_AN_ORTHOGONAL_LOCALLY_TRAINED_BASE_FAMILY"
            ),
            "artifact_dependency": "TEAM_ARTIFACT_FORBIDDEN_RETRAIN_LOCALLY",
        },
        {
            "hypothesis_id": "T2_A_G3_FAMILY_DISAGREEMENT_STATE",
            "tier": "TIER_2",
            "eligibility": "NOT_ELIGIBLE",
            "reason": "T1_G3_ADAPTER_NOT_CYCLE_APPROVED",
        },
        {
            "hypothesis_id": "T2_C_PHASE_CONFIDENCE_SHRINKAGE",
            "tier": "TIER_2",
            "eligibility": "NOT_ELIGIBLE",
            "reason": "PHASE_MODULE_NOT_CYCLE_APPROVED",
        },
        {
            "hypothesis_id": "T3_C_NONLINEAR_G3_ADAPTER",
            "tier": "TIER_3",
            "eligibility": "NOT_ELIGIBLE",
            "reason": "LINEAR_G3_ADAPTER_DID_NOT_PASS",
        },
    )
    close = build_cycle_close_record(
        decision,
        cycle_id="cycle_004",
        frozen_parent_policy_id=str(cycle["frozen_parent_policy_id"]),
        immutable_benchmark_id=str(blueprint["immutable_benchmark_id"]),
        immutable_public_total=float(blueprint["immutable_public_total"]),
        next_cycle_backlog=backlog,
        closed_at=datetime.now(timezone.utc)
        .isoformat()
        .replace("+00:00", "Z"),
    )
    close["full_refit_status"] = "COMPLETED_PARITY_AND_REPLAY_PASS"
    close["submission_status"] = "CREATED_PARITY_PASS_NOT_SUBMITTED"
    close["leaderboard_probe_status"] = "NOT_RUN_SEALED_CANDIDATE_READY"
    close["full_refit_run_id"] = refit["full_refit_run_id"]
    close["test_prediction_hash"] = refit["test_prediction_hash"]
    close["submission_csv_sha256"] = submission["submission_csv_sha256"]
    close_hash = hashlib.sha256(canonical_json_bytes(close)).hexdigest()
    close_record = {**close, "cycle_close_hash": close_hash}
    close_path = args.cycle_root / "cycle_close_record.json"
    atomic_write_json(close_path, close_record)
    atomic_write_json(
        args.cycle_root
        / "registries"
        / "cycles"
        / "cycle_004_closed.json",
        {
            "cycle_id": "cycle_004",
            "status": "CLOSED",
            "source_cycle_contract_hash": cycle["cycle_contract_hash"],
            "source_decision_id": decision["decision_id"],
            "source_decision_hash": decision["decision_hash"],
            "applied_next_parent_policy_id": close_record[
                "applied_next_parent_policy_id"
            ],
            "cycle_close_hash": close_hash,
        },
    )
    key_paths = (
        args.stage4_decision,
        close_path,
        args.cycle_root
        / "decisions"
        / "state_reliability_stage4_gate_matrix.json",
        args.cycle_root
        / "state_reliability"
        / "audits"
        / "state_reliability_independent_audit.json",
        args.cycle_root
        / "state_reliability"
        / "audits"
        / "hard_cohort_gate_matrix.parquet",
        args.cycle_root
        / "metrics"
        / "released"
        / "state_reliability_f2_confirmation.json",
        args.cycle_root
        / "metrics"
        / "released"
        / "state_reliability_f3_confirmation.json",
        args.cycle_root
        / "metrics"
        / "released"
        / "state_reliability_dual_stability.json",
        refit_manifest_path,
        refit_audit_path,
        submission_manifest_path,
        submission_path,
    )
    root_unsigned = {
        "cycle_id": "cycle_004",
        "cycle_close_hash": close_hash,
        "stage4_decision_hash": decision["decision_hash"],
        "key_artifact_hashes": {
            str(path.relative_to(args.cycle_root)): file_sha256(path)
            for path in key_paths
        },
        "decision_immutable": True,
        "promotion_applied_not_redecided": True,
        "leaderboard_evidence_used": False,
    }
    root = {
        **root_unsigned,
        "cycle_root_manifest_hash": hashlib.sha256(
            canonical_json_bytes(root_unsigned)
        ).hexdigest(),
    }
    atomic_write_json(
        args.cycle_root / "cycle_close_root_manifest.json",
        root,
    )
    print(
        json.dumps(
            {
                "status": close_record["status"],
                "decision_outcome": close_record["decision_outcome"],
                "applied_next_parent_policy_id": close_record[
                    "applied_next_parent_policy_id"
                ],
                "full_refit_status": close_record["full_refit_status"],
                "submission_status": close_record["submission_status"],
                "leaderboard_probe_status": close_record[
                    "leaderboard_probe_status"
                ],
                "cycle_close_hash": close_hash,
                "cycle_root_manifest_hash": root[
                    "cycle_root_manifest_hash"
                ],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
