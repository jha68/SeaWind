from __future__ import annotations

import argparse
import copy
import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from seawind_portfolio.context import join_for_evaluation
from seawind_portfolio.hashing import file_sha256
from seawind_portfolio.jsonio import atomic_write_json
from seawind_portfolio.migration import (
    direct_ficr_delta,
    ficr_transition_matrix,
    reconstructed_ficr_delta,
    target_volume_delta,
)
from seawind_portfolio.phase_discovery import build_restricted_phase_labels
from seawind_portfolio.scoring import score_by_target, score_official


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Release the complete F3 batch and nested confirmation metrics."
    )
    parser.add_argument("--cycle-root", type=Path, required=True)
    parser.add_argument("--batch-contract", type=Path, required=True)
    parser.add_argument("--f2-metrics", type=Path, required=True)
    parser.add_argument("--gate-calibration", type=Path, required=True)
    parser.add_argument("--aligned-rows", type=Path, required=True)
    parser.add_argument("--train-labels", type=Path, required=True)
    parser.add_argument("--authorized-context", type=Path, required=True)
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
        raise ValueError("F3 metrics require a sealed evaluation batch")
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
        raise RuntimeError("F3 batch barrier is incomplete")
    for role, digest in contract["artifact_hashes"].items():
        if file_sha256(Path(contract["artifact_paths"][role])) != digest:
            raise ValueError(f"sealed F3 artifact hash changed: {role}")

    aligned = pd.read_parquet(args.aligned_rows)
    f3_aligned = aligned.loc[
        aligned["fold_id"].astype(str).str.endswith("-F3")
    ].copy()
    restricted = build_restricted_phase_labels(
        f3_aligned,
        pd.read_csv(args.train_labels),
    )
    restricted_path = (
        args.cycle_root
        / "evaluation_labels"
        / "restricted"
        / "portfolio_f3_labels.parquet"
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
        raise ValueError("F3 out-of-scope identity parity failed")
    transitions = ficr_transition_matrix(parent, candidate)
    reconstructed = reconstructed_ficr_delta(transitions)
    direct = direct_ficr_delta(parent, candidate)
    calibration = json.loads(
        args.gate_calibration.read_text(encoding="utf-8")
    )
    if abs(reconstructed - direct) > float(
        calibration["numeric_score_tolerance"]
    ):
        raise ValueError("F3 FiCR transition reconstruction parity failed")
    volume = target_volume_delta(candidate, parent)

    f2 = json.loads(args.f2_metrics.read_text(encoding="utf-8"))
    if (
        f2["stage_id"] != "F2"
        or f2["candidate_policy_id"] != contract["candidate_policy_id"]
        or f2["frozen_policy_hash"] != contract["frozen_policy_hash"]
    ):
        raise ValueError("F2/F3 policy lineage parity failed")
    primary_target = target_scope[0]
    nested = {
        "formula": "0.5 * F2_delta + 0.5 * F3_delta",
        "row_pooling": False,
        "portfolio_f2_delta": float(f2["portfolio"]["total_delta"]),
        "portfolio_f3_delta": float(portfolio_metrics["total_delta"]),
        "portfolio_nested_mean_delta": 0.5
        * float(f2["portfolio"]["total_delta"])
        + 0.5 * float(portfolio_metrics["total_delta"]),
        "target": primary_target,
        "target_f2_delta": float(
            f2["targets"][primary_target]["total_delta"]
        ),
        "target_f3_delta": float(target_metrics[primary_target]["total_delta"]),
        "target_nested_mean_delta": 0.5
        * float(f2["targets"][primary_target]["total_delta"])
        + 0.5 * float(target_metrics[primary_target]["total_delta"]),
        "f2_non_degradation_pass": (
            float(f2["targets"][primary_target]["total_delta"])
            >= -float(calibration["non_degradation_tolerance"])
        ),
        "f3_non_degradation_pass": (
            float(target_metrics[primary_target]["total_delta"])
            >= -float(calibration["non_degradation_tolerance"])
        ),
        "target_material_gain_pass": (
            0.5 * float(f2["targets"][primary_target]["total_delta"])
            + 0.5 * float(target_metrics[primary_target]["total_delta"])
            >= float(calibration["minimum_material_gain"])
        ),
    }
    released_record = _released_record(batch)
    released_batch_path = (
        args.cycle_root
        / "nested"
        / "contracts"
        / "f3_batch_released.json"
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
    report = {
        "stage_id": "F3",
        "comparison_policy": "FROZEN_CYCLE_PARENT",
        "candidate_policy_id": contract["candidate_policy_id"],
        "frozen_policy_hash": contract["frozen_policy_hash"],
        "target_scope": list(target_scope),
        "portfolio": portfolio_metrics,
        "targets": target_metrics,
        "nested_confirmation": nested,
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
        "dual_protocol_status": (
            "PENDING_ARTIFACT_INDEPENDENT_STABILITY_RECONSTRUCTION"
        ),
        "stage4_decision_status": "NOT_RUN_BEFORE_DUAL_PROTOCOL_AUDIT",
        "artifact_hashes": contract["artifact_hashes"],
        "restricted_labels_sha256": file_sha256(restricted_path),
        "authorized_context_sha256": file_sha256(args.authorized_context),
        "f2_metrics_sha256": file_sha256(args.f2_metrics),
        "batch_contract_sha256": file_sha256(args.batch_contract),
        "released_batch_record_sha256": file_sha256(released_batch_path),
        "metrics_released": True,
    }
    output = (
        args.cycle_root
        / "metrics"
        / "released"
        / "portfolio_f3_confirmation.json"
    )
    atomic_write_json(output, report)
    diagnostic_root = args.cycle_root / "nested" / "diagnostics"
    transition_path = diagnostic_root / "f3_ficr_transition_matrix.parquet"
    volume_path = diagnostic_root / "f3_volume_audit.parquet"
    transitions.to_parquet(transition_path, index=False)
    volume.to_parquet(volume_path, index=False)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
