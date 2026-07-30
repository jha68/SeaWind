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
        description="Release Canonical and Recent phase stability metrics."
    )
    parser.add_argument("--cycle-root", type=Path, required=True)
    parser.add_argument("--batch-contract", type=Path, required=True)
    parser.add_argument("--gate-calibration", type=Path, required=True)
    parser.add_argument("--train-labels", type=Path, required=True)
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
        raise ValueError("dual metrics require a sealed evaluation batch")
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
        or len(batch["produced_artifact_ids"]) != 4
    ):
        raise RuntimeError("dual stability batch barrier is incomplete")
    for role, digest in contract["artifact_hashes"].items():
        if file_sha256(Path(contract["artifact_paths"][role])) != digest:
            raise ValueError(f"sealed dual artifact hash changed: {role}")
    calibration = json.loads(
        args.gate_calibration.read_text(encoding="utf-8")
    )
    raw_labels = pd.read_csv(args.train_labels)
    protocol_metrics: dict[str, object] = {}
    transition_paths: dict[str, str] = {}
    volume_paths: dict[str, str] = {}
    label_hashes: dict[str, str] = {}
    primary_target = str(contract["target_scope"][0])
    for protocol_id in ("canonical", "recent"):
        context_path = Path(contract["context_paths"][protocol_id])
        context = pd.read_parquet(context_path)
        restricted = build_restricted_phase_labels(context, raw_labels)
        restricted_path = (
            args.cycle_root
            / "evaluation_labels"
            / "restricted"
            / f"phase_{protocol_id}_labels.parquet"
        )
        restricted.to_parquet(restricted_path, index=False)
        label_hashes[protocol_id] = file_sha256(restricted_path)
        parent = join_for_evaluation(
            pd.read_parquet(contract["artifact_paths"][f"P0_{protocol_id}"]),
            context,
            restricted,
        )
        candidate = join_for_evaluation(
            pd.read_parquet(contract["artifact_paths"][f"P3_{protocol_id}"]),
            context,
            restricted,
        )
        portfolio = _metrics(candidate, parent)
        candidate_by_target = score_by_target(candidate)
        parent_by_target = score_by_target(parent)
        targets = {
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
        folds: dict[str, object] = {}
        for fold_id in sorted(candidate["fold_id"].astype(str).unique()):
            candidate_fold = candidate.loc[candidate["fold_id"].eq(fold_id)]
            parent_fold = parent.loc[parent["fold_id"].eq(fold_id)]
            folds[fold_id] = {
                "portfolio": _metrics(candidate_fold, parent_fold),
                "target": _metrics(
                    candidate_fold.loc[
                        candidate_fold["target"].eq(primary_target)
                    ],
                    parent_fold.loc[
                        parent_fold["target"].eq(primary_target)
                    ],
                ),
            }
        out_of_scope = ~candidate["target"].eq(primary_target)
        identity_max_abs = float(
            np.max(
                np.abs(
                    candidate.loc[
                        out_of_scope, "final_prediction"
                    ].to_numpy(float)
                    - parent.loc[
                        out_of_scope, "final_prediction"
                    ].to_numpy(float)
                ),
                initial=0.0,
            )
        )
        if identity_max_abs != 0.0:
            raise ValueError(
                f"{protocol_id} out-of-scope identity parity failed"
            )
        transitions = ficr_transition_matrix(parent, candidate)
        reconstructed = reconstructed_ficr_delta(transitions)
        direct = direct_ficr_delta(parent, candidate)
        if abs(reconstructed - direct) > float(
            calibration["numeric_score_tolerance"]
        ):
            raise ValueError(
                f"{protocol_id} FiCR transition reconstruction parity failed"
            )
        volume = target_volume_delta(candidate, parent)
        diagnostic_root = args.cycle_root / "phase" / "diagnostics"
        transition_path = (
            diagnostic_root
            / f"{protocol_id}_ficr_transition_matrix.parquet"
        )
        volume_path = diagnostic_root / f"{protocol_id}_volume_audit.parquet"
        transitions.to_parquet(transition_path, index=False)
        volume.to_parquet(volume_path, index=False)
        transition_paths[protocol_id] = str(transition_path)
        volume_paths[protocol_id] = str(volume_path)
        target_delta = float(targets[primary_target]["total_delta"])
        protocol_metrics[protocol_id] = {
            "portfolio": portfolio,
            "targets": targets,
            "folds": folds,
            "target_direction_pass": target_delta
            >= -float(calibration["non_degradation_tolerance"]),
            "identity": {
                "mode": "EXACT",
                "row_count": int(out_of_scope.sum()),
                "max_abs_delta": identity_max_abs,
                "pass": True,
            },
            "ficr_migration_parity": {
                "reconstructed_delta": reconstructed,
                "direct_delta": direct,
            },
        }

    canonical_target = float(
        protocol_metrics["canonical"]["targets"][primary_target]["total_delta"]
    )
    recent_target = float(
        protocol_metrics["recent"]["targets"][primary_target]["total_delta"]
    )
    dual_target = 0.5 * canonical_target + 0.5 * recent_target
    canonical_portfolio = float(
        protocol_metrics["canonical"]["portfolio"]["total_delta"]
    )
    recent_portfolio = float(
        protocol_metrics["recent"]["portfolio"]["total_delta"]
    )
    dual_portfolio = 0.5 * canonical_portfolio + 0.5 * recent_portfolio
    released_path = (
        args.cycle_root
        / "phase"
        / "contracts"
        / "dual_stability_batch_released.json"
    )
    atomic_write_json(
        released_path,
        {
            "batch_record": _released_record(batch),
            "sealed_batch_contract_sha256": file_sha256(
                args.batch_contract
            ),
        },
    )
    report = {
        "stage_id": "DUAL_STABILITY",
        "role": "STABILITY_GUARD_ONLY",
        "independent_confirmation_count": 0,
        "candidate_policy_id": contract["candidate_policy_id"],
        "frozen_policy_hash": contract["frozen_policy_hash"],
        "target_scope": contract["target_scope"],
        "protocols": protocol_metrics,
        "dual_selection": {
            "formula": "0.5 * canonical_delta + 0.5 * recent_delta",
            "target": primary_target,
            "canonical_target_delta": canonical_target,
            "recent_target_delta": recent_target,
            "target_dual_selection_delta": dual_target,
            "canonical_portfolio_delta": canonical_portfolio,
            "recent_portfolio_delta": recent_portfolio,
            "portfolio_dual_selection_delta": dual_portfolio,
            "direction_pass": (
                canonical_target
                >= -float(calibration["non_degradation_tolerance"])
                and recent_target
                >= -float(calibration["non_degradation_tolerance"])
            ),
            "material_gain_pass": dual_target
            >= float(calibration["minimum_material_gain"]),
        },
        "artifact_hashes": contract["artifact_hashes"],
        "label_hashes": label_hashes,
        "transition_paths": transition_paths,
        "volume_paths": volume_paths,
        "batch_contract_sha256": file_sha256(args.batch_contract),
        "released_batch_record_sha256": file_sha256(released_path),
        "metrics_released": True,
    }
    output = (
        args.cycle_root
        / "metrics"
        / "released"
        / "phase_dual_stability.json"
    )
    atomic_write_json(output, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
