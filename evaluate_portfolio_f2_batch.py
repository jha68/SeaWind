from __future__ import annotations

import argparse
import copy
import hashlib
import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from seawind_portfolio.batches import LabelAccessManifest
from seawind_portfolio.context import join_for_evaluation
from seawind_portfolio.hashing import file_sha256
from seawind_portfolio.jsonio import atomic_write_json, canonical_json_bytes
from seawind_portfolio.migration import (
    direct_ficr_delta,
    ficr_transition_matrix,
    reconstructed_ficr_delta,
    target_volume_delta,
)
from seawind_portfolio.phase_contract import load_phase_config
from seawind_portfolio.phase_discovery import (
    build_phase_action_labels,
    build_restricted_phase_labels,
)
from seawind_portfolio.scoring import score_by_target, score_official


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Release the shared F2 batch and freeze F3 label access."
    )
    parser.add_argument("--cycle-root", type=Path, required=True)
    parser.add_argument("--batch-contract", type=Path, required=True)
    parser.add_argument("--phase-config", type=Path, required=True)
    parser.add_argument("--gate-calibration", type=Path, required=True)
    parser.add_argument("--aligned-rows", type=Path, required=True)
    parser.add_argument("--profiles", type=Path, required=True)
    parser.add_argument("--train-labels", type=Path, required=True)
    parser.add_argument("--authorized-context", type=Path, required=True)
    parser.add_argument("--authorized-f1-actions", type=Path, required=True)
    return parser.parse_args()


def _metrics(candidate: pd.DataFrame, parent: pd.DataFrame) -> dict[str, object]:
    candidate_score = score_official(candidate)
    parent_score = score_official(parent)
    return {
        "candidate": asdict(candidate_score),
        "parent": asdict(parent_score),
        "total_delta": candidate_score.official_total
        - parent_score.official_total,
        "one_minus_nmae_delta": (
            candidate_score.official_one_minus_nmae
            - parent_score.official_one_minus_nmae
        ),
        "ficr_delta": candidate_score.official_ficr
        - parent_score.official_ficr,
    }


def _released_record(batch: dict[str, object]) -> dict[str, object]:
    if batch.get("batch_status") != "BATCH_SEALED":
        raise ValueError("F2 metrics require a sealed evaluation batch")
    released = copy.deepcopy(batch)
    released["batch_status"] = "METRICS_RELEASED"
    released["metrics_released_at"] = (
        datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    )
    return released


def main() -> None:
    args = parse_args()
    contract = json.loads(args.batch_contract.read_text(encoding="utf-8"))
    batch = contract["batch_record"]
    if (
        batch["batch_status"] != "BATCH_SEALED"
        or contract.get("contains_labels") is not False
        or len(batch["produced_artifact_ids"]) != 2
    ):
        raise RuntimeError("F2 batch barrier is incomplete")
    for role, digest in contract["artifact_hashes"].items():
        if file_sha256(Path(contract["artifact_paths"][role])) != digest:
            raise ValueError(f"sealed F2 artifact hash changed: {role}")

    aligned = pd.read_parquet(args.aligned_rows)
    f2_aligned = aligned.loc[
        aligned["fold_id"].astype(str).str.endswith("-F2")
    ].copy()
    restricted = build_restricted_phase_labels(
        f2_aligned,
        pd.read_csv(args.train_labels),
    )
    restricted_path = (
        args.cycle_root
        / "evaluation_labels"
        / "restricted"
        / "portfolio_f2_labels.parquet"
    )
    restricted.to_parquet(restricted_path, index=False)
    context = pd.read_parquet(args.authorized_context)
    parent = join_for_evaluation(
        pd.read_parquet(contract["artifact_paths"]["P0"]),
        context,
        restricted,
    )
    candidate = join_for_evaluation(
        pd.read_parquet(contract["artifact_paths"]["P3_candidate"]),
        context,
        restricted,
    )
    portfolio_metrics = _metrics(candidate, parent)
    candidate_by_target = score_by_target(candidate)
    parent_by_target = score_by_target(parent)
    target_metrics = {
        target: {
            "candidate": asdict(candidate_by_target[target]),
            "parent": asdict(parent_by_target[target]),
            "total_delta": (
                candidate_by_target[target].official_total
                - parent_by_target[target].official_total
            ),
            "one_minus_nmae_delta": (
                candidate_by_target[target].official_one_minus_nmae
                - parent_by_target[target].official_one_minus_nmae
            ),
            "ficr_delta": (
                candidate_by_target[target].official_ficr
                - parent_by_target[target].official_ficr
            ),
        }
        for target in sorted(candidate_by_target)
    }
    target_scope = tuple(str(value) for value in contract["target_scope"])
    out_of_scope = ~candidate["target"].isin(target_scope)
    identity_max_abs = float(
        np.max(
            np.abs(
                candidate.loc[out_of_scope, "final_prediction"].to_numpy(float)
                - parent.loc[out_of_scope, "final_prediction"].to_numpy(float)
            ),
            initial=0.0,
        )
    )
    if identity_max_abs != 0.0:
        raise ValueError("F2 out-of-scope identity parity failed")
    transitions = ficr_transition_matrix(parent, candidate)
    reconstructed = reconstructed_ficr_delta(transitions)
    direct = direct_ficr_delta(parent, candidate)
    calibration = json.loads(
        args.gate_calibration.read_text(encoding="utf-8")
    )
    if abs(reconstructed - direct) > float(
        calibration["numeric_score_tolerance"]
    ):
        raise ValueError("F2 FiCR transition reconstruction parity failed")
    volume = target_volume_delta(candidate, parent)

    released_record = _released_record(batch)
    released_batch_path = (
        args.cycle_root
        / "nested"
        / "contracts"
        / "f2_batch_released.json"
    )
    atomic_write_json(
        released_batch_path,
        {
            "batch_record": released_record,
            "sealed_batch_contract_sha256": file_sha256(
                args.batch_contract
            ),
        },
    )
    metric_report = {
        "stage_id": "F2",
        "comparison_policy": "FROZEN_CYCLE_PARENT",
        "candidate_policy_id": contract["candidate_policy_id"],
        "frozen_policy_hash": contract["frozen_policy_hash"],
        "target_scope": list(target_scope),
        "portfolio": portfolio_metrics,
        "targets": target_metrics,
        "identity": {
            "mode": "EXACT",
            "out_of_scope_row_count": int(out_of_scope.sum()),
            "max_abs_delta": identity_max_abs,
            "pass": True,
        },
        "ficr_migration_parity": {
            "reconstructed_delta": reconstructed,
            "direct_delta": direct,
            "numeric_score_tolerance": float(
                calibration["numeric_score_tolerance"]
            ),
        },
        "artifact_hashes": contract["artifact_hashes"],
        "restricted_labels_sha256": file_sha256(restricted_path),
        "authorized_context_sha256": file_sha256(args.authorized_context),
        "batch_contract_sha256": file_sha256(args.batch_contract),
        "released_batch_record_sha256": file_sha256(released_batch_path),
        "metrics_released": True,
    }
    metric_path = (
        args.cycle_root
        / "metrics"
        / "released"
        / "portfolio_f2_confirmation.json"
    )
    atomic_write_json(metric_path, metric_report)
    diagnostic_root = args.cycle_root / "nested" / "diagnostics"
    diagnostic_root.mkdir(parents=True, exist_ok=True)
    transition_path = diagnostic_root / "f2_ficr_transition_matrix.parquet"
    volume_path = diagnostic_root / "f2_volume_audit.parquet"
    transitions.to_parquet(transition_path, index=False)
    volume.to_parquet(volume_path, index=False)

    phase_config = load_phase_config(
        args.phase_config,
        args.gate_calibration,
    )
    profiles = pd.read_parquet(args.profiles)
    f2_profiles = profiles.loc[
        profiles["fold_id"].astype(str).str.endswith("-F2")
        & profiles["target"].isin(target_scope)
    ].copy()
    f2_actions = build_phase_action_labels(
        f2_profiles,
        restricted,
        phase_config,
    )
    restricted_actions_path = (
        args.cycle_root
        / "evaluation_labels"
        / "restricted"
        / "phase_f2_action_labels.parquet"
    )
    f2_actions.to_parquet(restricted_actions_path, index=False)

    f3_contract_unsigned = {
        "contract_id": "cycle_001_phase_f3",
        "cycle_id": "cycle_001",
        "stage_id": "F3",
        "candidate_policy_id": contract["candidate_policy_id"],
        "frozen_policy_hash": contract["frozen_policy_hash"],
        "target_scope": list(target_scope),
        "component_subset": ["P3_candidate"],
        "module_order": ["PHASE"],
        "p4_status": "NOT_ELIGIBLE",
        "f3_best_single_reference_policy_id": contract[
            "candidate_policy_id"
        ],
        "expected_policy_ids": [
            contract["candidate_policy_id"],
            contract["frozen_parent_policy_id"],
        ],
        "not_eligible_policy_ids": [
            "P1_candidate",
            "P2_candidate",
            "P4_candidate",
        ],
        "f2_metric_artifact_sha256": file_sha256(metric_path),
        "f2_restricted_action_sha256": file_sha256(
            restricted_actions_path
        ),
        "update_rule": (
            "REFIT_SAME_PHASE_POLICY_ON_SIGNED_STRICTLY_PRIOR_F1_F2_ACTIONS"
        ),
        "weight_cap_scope_subset_order_changed": False,
    }
    f3_contract_hash = hashlib.sha256(
        canonical_json_bytes(f3_contract_unsigned)
    ).hexdigest()
    f3_contract = {
        **f3_contract_unsigned,
        "f3_contract_hash": f3_contract_hash,
        "sealed": True,
    }
    f3_contract_path = (
        args.cycle_root
        / "nested"
        / "contracts"
        / "f3_contract_frozen.json"
    )
    atomic_write_json(f3_contract_path, f3_contract)

    source_batch_hash = hashlib.sha256(
        canonical_json_bytes(released_record)
    ).hexdigest()
    access = LabelAccessManifest.create(
        manifest_id="cycle_001_f2_to_f3_label_access",
        training_stage_id="F3",
        granted_stage_ids=("F1", "F2"),
        source_batch_id=str(batch["evaluation_batch_id"]),
        source_batch_hash=source_batch_hash,
        target_contract_hash=f3_contract_hash,
    )
    access_path = (
        args.cycle_root
        / "training_labels"
        / "authorized"
        / "f3_label_access_manifest.json"
    )
    atomic_write_json(access_path, asdict(access))

    f1_actions = pd.read_parquet(args.authorized_f1_actions)
    combined_actions = pd.concat(
        [f1_actions.loc[f1_actions["target"].isin(target_scope)], f2_actions],
        ignore_index=True,
    ).sort_values(
        ["protocol_id", "target", "fold_id", "operational_day_id"],
        kind="mergesort",
        ignore_index=True,
    )
    if combined_actions.duplicated(
        ["protocol_id", "target", "fold_id", "operational_day_id"]
    ).any():
        raise ValueError("combined F1/F2 phase actions contain duplicate keys")
    combined_path = (
        args.cycle_root
        / "training_labels"
        / "authorized"
        / "phase_f1_f2_actions_for_f3.parquet"
    )
    combined_actions.to_parquet(combined_path, index=False)
    training_unsigned = {
        "manifest_id": "PHASE_F3_TRAINING_ACTIONS_V1",
        "f3_contract_hash": f3_contract_hash,
        "label_access_manifest_sha256": file_sha256(access_path),
        "authorized_action_sha256": file_sha256(combined_path),
        "authorized_folds": ["F1", "F2"],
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
        / "phase_f3_training_manifest.json"
    )
    atomic_write_json(training_manifest_path, training_manifest)
    print(
        json.dumps(
            {
                **metric_report,
                "f3_contract_sha256": file_sha256(f3_contract_path),
                "f3_label_access_manifest_sha256": file_sha256(
                    access_path
                ),
                "phase_f3_training_manifest_sha256": file_sha256(
                    training_manifest_path
                ),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
