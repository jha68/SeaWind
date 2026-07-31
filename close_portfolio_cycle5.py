from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from seawind_portfolio.governed_close import build_cycle_close_record
from seawind_portfolio.hashing import file_sha256
from seawind_portfolio.jsonio import atomic_write_json, canonical_json_bytes


def close_cycle5(
    *,
    cycle_root: Path,
    stage4_decision_path: Path,
    blueprint_path: Path,
) -> dict[str, object]:
    cycle_root = Path(cycle_root)
    decision = json.loads(
        stage4_decision_path.read_text(encoding="utf-8")
    )
    blueprint = json.loads(blueprint_path.read_text(encoding="utf-8"))
    cycle_path = (
        cycle_root / "registries" / "cycles" / "cycle_005.json"
    )
    cycle = json.loads(cycle_path.read_text(encoding="utf-8"))
    backlog = (
        {
            "hypothesis_id": "T3_A_LOCAL_TABM_STANDALONE_BASE",
            "tier": "TIER_3",
            "eligibility": "CLOSED_REJECTED",
            "scope": "G1_ONLY",
            "reason": (
                "F2_AND_DUAL_DIRECTION_FAILED; "
                "NESTED_MEAN_AND_DUAL_MEAN_NEGATIVE"
            ),
        },
        {
            "hypothesis_id": "T3_C_RAW_FLAT_TCN_LOCAL_BASE",
            "tier": "TIER_3",
            "eligibility": "ELIGIBLE_NEW_LINEAGE_PILOT",
            "scope": "G1_PRIMARY",
            "artifact_dependency": (
                "TEAM_ARTIFACT_FORBIDDEN_RETRAIN_LOCALLY"
            ),
            "reason": (
                "NEXT_PREDECLARED_ORTHOGONAL_TEMPORAL_FAMILY; "
                "TABM_SHOWED_PERIOD_SENSITIVE_FICR_SIGNAL_BUT_FAILED_GUARDS"
            ),
        },
        {
            "hypothesis_id": "T3_D_COORDINATE_TRANSFORMER_LOCAL_BASE",
            "tier": "TIER_3",
            "eligibility": "CONDITIONAL_BACKLOG",
            "scope": "G1_PRIMARY",
            "reason": (
                "RUN_ONLY_AFTER_RAW_TCN_PILOT_OR_INDEPENDENT_SMALL_PILOT_GAIN"
            ),
        },
        {
            "hypothesis_id": "T3_B_LIMITED_NONLINEAR_G3_ADAPTER",
            "tier": "TIER_3",
            "eligibility": "NOT_ELIGIBLE",
            "reason": "LINEAR_G3_ADAPTER_DID_NOT_PASS",
        },
        {
            "hypothesis_id": "T3_A_MONTHLY_ROUTER",
            "tier": "TIER_3",
            "eligibility": "NOT_ELIGIBLE",
            "reason": (
                "SEASONAL_ROUTER_DID_NOT_BEAT_GLOBAL_ROUTER_IN_UNTOUCHED_CONFIRMATION"
            ),
        },
    )
    close_unsigned = build_cycle_close_record(
        decision,
        cycle_id="cycle_005",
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
    close_path = cycle_root / "cycle_close_record.json"
    atomic_write_json(close_path, close_record)
    atomic_write_json(
        cycle_root
        / "registries"
        / "cycles"
        / "cycle_005_closed.json",
        {
            "cycle_id": "cycle_005",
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
        stage4_decision_path,
        close_path,
        cycle_root / "decisions" / "tabm_stage4_gate_matrix.json",
        cycle_root / "audits" / "tabm_independent_audit.json",
        cycle_root / "audits" / "tabm_hard_cohort_gate_matrix.parquet",
        cycle_root / "metrics" / "released" / "tabm_f1_discovery.json",
        cycle_root / "metrics" / "released" / "tabm_f2_confirmation.json",
        cycle_root / "metrics" / "released" / "tabm_f3_confirmation.json",
        cycle_root / "metrics" / "released" / "tabm_dual_stability.json",
    )
    root_unsigned = {
        "cycle_id": "cycle_005",
        "cycle_close_hash": close_hash,
        "stage4_decision_hash": decision["decision_hash"],
        "key_artifact_hashes": {
            str(path.relative_to(cycle_root)): file_sha256(path)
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
        cycle_root / "cycle_close_root_manifest.json",
        root_manifest,
    )
    return {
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
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Apply the sealed Stage 4 result and close Cycle 5."
    )
    parser.add_argument("--cycle-root", type=Path, required=True)
    parser.add_argument("--stage4-decision", type=Path, required=True)
    parser.add_argument("--blueprint", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print(
        json.dumps(
            close_cycle5(
                cycle_root=args.cycle_root,
                stage4_decision_path=args.stage4_decision,
                blueprint_path=args.blueprint,
            ),
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
