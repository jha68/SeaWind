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
        description="Apply the sealed Stage 4 result and close Cycle 3."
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
        / "cycle_003.json"
    )
    cycle = json.loads(cycle_path.read_text(encoding="utf-8"))
    backlog = (
        {
            "hypothesis_id": "T2_E_G1_SEASONAL_RELIABILITY_SHRINKAGE",
            "tier": "TIER_2",
            "eligibility": "CLOSED_REJECTED",
            "scope": "G1_ONLY",
            "reason": "JUNE_HARD_COHORT_AND_VOLUME_GUARDS_FAILED",
        },
        {
            "hypothesis_id": "T2_F_G1_STATE_RELIABILITY",
            "tier": "TIER_2",
            "eligibility": "ELIGIBLE_NEW_LINEAGE",
            "scope": "G1_ONLY",
            "reason": (
                "NESTED_AND_DUAL_AGGREGATES_STRONG_BUT_SEASON_ONLY "
                "RELIABILITY_DID_NOT_ISOLATE_JUNE_FAILURE"
            ),
            "contract_note": (
                "fit one predeclared inference-state reliability function; "
                "no month/cap/weight grid and no Cycle 3 metric reuse"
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
    )
    close_unsigned = build_cycle_close_record(
        decision,
        cycle_id="cycle_003",
        frozen_parent_policy_id=str(cycle["frozen_parent_policy_id"]),
        immutable_benchmark_id=str(blueprint["immutable_benchmark_id"]),
        immutable_public_total=float(blueprint["immutable_public_total"]),
        next_cycle_backlog=backlog,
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
        / "cycle_003_closed.json",
        {
            "cycle_id": "cycle_003",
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
    key_paths = [
        args.stage4_decision,
        close_path,
        args.cycle_root
        / "decisions"
        / "reliability_stage4_gate_matrix.json",
        args.cycle_root
        / "reliability"
        / "audits"
        / "reliability_independent_audit.json",
        args.cycle_root
        / "reliability"
        / "audits"
        / "hard_cohort_gate_matrix.parquet",
        args.cycle_root
        / "metrics"
        / "released"
        / "reliability_f2_confirmation.json",
        args.cycle_root
        / "metrics"
        / "released"
        / "reliability_f3_confirmation.json",
        args.cycle_root
        / "metrics"
        / "released"
        / "reliability_dual_stability.json",
    ]
    root_unsigned = {
        "cycle_id": "cycle_003",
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
