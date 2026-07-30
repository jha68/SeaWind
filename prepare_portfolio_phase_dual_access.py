from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from seawind_portfolio.batches import LabelAccessManifest
from seawind_portfolio.hashing import file_sha256
from seawind_portfolio.jsonio import atomic_write_json, canonical_json_bytes
from seawind_portfolio.phase_contract import load_phase_config
from seawind_portfolio.phase_discovery import build_phase_action_labels
from seawind_portfolio.protocols import dual_protocol_windows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluator-only F3-label promotion for dual stability."
    )
    parser.add_argument("--cycle-root", type=Path, required=True)
    parser.add_argument("--phase-config", type=Path, required=True)
    parser.add_argument("--gate-calibration", type=Path, required=True)
    parser.add_argument("--f3-metrics", type=Path, required=True)
    parser.add_argument("--f3-batch-release", type=Path, required=True)
    parser.add_argument("--frozen-policy-hash", required=True)
    parser.add_argument("--profiles", type=Path, required=True)
    parser.add_argument("--restricted-f3-labels", type=Path, required=True)
    parser.add_argument("--authorized-f1-f2-actions", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    f3_metrics = json.loads(args.f3_metrics.read_text(encoding="utf-8"))
    f3_release = json.loads(
        args.f3_batch_release.read_text(encoding="utf-8")
    )
    if (
        f3_metrics.get("metrics_released") is not True
        or f3_metrics.get("frozen_policy_hash") != args.frozen_policy_hash
        or f3_release["batch_record"]["batch_status"] != "METRICS_RELEASED"
    ):
        raise ValueError("F3 labels cannot be promoted before F3 batch release")
    target_scope = tuple(str(value) for value in f3_metrics["target_scope"])
    windows = [
        {
            "protocol_id": window.protocol_id,
            "fold_id": window.fold_id,
            "valid_start": window.valid_start.isoformat(),
            "valid_end": window.valid_end.isoformat(),
            "train_end": window.train_end.isoformat(),
            "gap_hours": window.train_validation_gap_hours,
        }
        for window in dual_protocol_windows()
    ]
    contract_unsigned = {
        "contract_id": "cycle_001_phase_dual_stability",
        "cycle_id": "cycle_001",
        "stage_id": "DUAL_STABILITY",
        "candidate_policy_id": f3_metrics["candidate_policy_id"],
        "frozen_policy_hash": args.frozen_policy_hash,
        "target_scope": list(target_scope),
        "protocol_windows": windows,
        "parent_source": "NESTED_STRICTLY_PRIOR_OOF_CONSERVATIVE_SLICE",
        "parent_refit_at_each_dual_boundary": False,
        "phase_policy_changed": False,
        "independent_confirmation_count": 0,
        "role": "STABILITY_GUARD_ONLY",
    }
    contract_hash = hashlib.sha256(
        canonical_json_bytes(contract_unsigned)
    ).hexdigest()
    contract = {
        **contract_unsigned,
        "dual_contract_hash": contract_hash,
        "sealed": True,
    }
    contract_path = (
        args.cycle_root
        / "phase"
        / "contracts"
        / "dual_stability_contract.json"
    )
    atomic_write_json(contract_path, contract)

    config = load_phase_config(
        args.phase_config,
        args.gate_calibration,
    )
    profiles = pd.read_parquet(args.profiles)
    f3_profiles = profiles.loc[
        profiles["fold_id"].astype(str).str.endswith("-F3")
        & profiles["target"].isin(target_scope)
    ].copy()
    f3_actions = build_phase_action_labels(
        f3_profiles,
        pd.read_parquet(args.restricted_f3_labels),
        config,
    )
    restricted_action_path = (
        args.cycle_root
        / "evaluation_labels"
        / "restricted"
        / "phase_f3_action_labels.parquet"
    )
    f3_actions.to_parquet(restricted_action_path, index=False)
    access = LabelAccessManifest.create(
        manifest_id="cycle_001_f3_to_dual_stability_label_access",
        training_stage_id="DUAL_STABILITY",
        granted_stage_ids=("F1", "F2", "F3"),
        source_batch_id=str(
            f3_release["batch_record"]["evaluation_batch_id"]
        ),
        source_batch_hash=hashlib.sha256(
            canonical_json_bytes(f3_release["batch_record"])
        ).hexdigest(),
        target_contract_hash=contract_hash,
    )
    access_path = (
        args.cycle_root
        / "training_labels"
        / "authorized"
        / "dual_stability_label_access_manifest.json"
    )
    atomic_write_json(access_path, asdict(access))

    f1_f2 = pd.read_parquet(args.authorized_f1_f2_actions)
    combined = pd.concat(
        [f1_f2.loc[f1_f2["target"].isin(target_scope)], f3_actions],
        ignore_index=True,
    ).sort_values(
        ["protocol_id", "target", "fold_id", "operational_day_id"],
        kind="mergesort",
        ignore_index=True,
    )
    day_key = ["protocol_id", "target", "fold_id", "operational_day_id"]
    if combined.duplicated(day_key).any():
        raise ValueError("dual stability action labels contain duplicate keys")
    combined_path = (
        args.cycle_root
        / "training_labels"
        / "authorized"
        / "phase_f1_f2_f3_actions_for_dual.parquet"
    )
    combined.to_parquet(combined_path, index=False)
    training_unsigned = {
        "manifest_id": "PHASE_DUAL_STABILITY_TRAINING_ACTIONS_V1",
        "dual_contract_hash": contract_hash,
        "label_access_manifest_sha256": file_sha256(access_path),
        "authorized_action_sha256": file_sha256(combined_path),
        "authorized_folds": ["F1", "F2", "F3"],
        "target_scope": list(target_scope),
    }
    training_manifest = {
        **training_unsigned,
        "signature_hash": hashlib.sha256(
            canonical_json_bytes(training_unsigned)
        ).hexdigest(),
    }
    training_manifest_path = (
        args.cycle_root
        / "training_labels"
        / "authorized"
        / "phase_dual_training_manifest.json"
    )
    atomic_write_json(training_manifest_path, training_manifest)
    print(
        json.dumps(
            {
                "dual_contract_sha256": file_sha256(contract_path),
                "label_access_manifest_sha256": file_sha256(access_path),
                "authorized_action_sha256": file_sha256(combined_path),
                "training_manifest_sha256": file_sha256(
                    training_manifest_path
                ),
                "f3_action_days": len(f3_actions),
                "combined_action_days": len(combined),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
