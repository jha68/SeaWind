from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from seawind_portfolio.access import PredictionWriterAccess, RuntimeRoots
from seawind_portfolio.batches import EvaluationBatch
from seawind_portfolio.contracts import ExpectedPredictionSlot
from seawind_portfolio.hashing import file_sha256
from seawind_portfolio.jsonio import atomic_write_json
from seawind_portfolio.predictions import build_base_prediction


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Seal the shared Cycle 1 F2 prediction batch."
    )
    parser.add_argument("--cycle-root", type=Path, required=True)
    parser.add_argument("--parent-rows", type=Path, required=True)
    parser.add_argument("--authorized-context", type=Path, required=True)
    parser.add_argument("--phase-artifact", type=Path, required=True)
    parser.add_argument("--phase-artifact-contract", type=Path, required=True)
    parser.add_argument("--phase-selection-contract", type=Path, required=True)
    parser.add_argument("--g1-f1-metrics", type=Path, required=True)
    parser.add_argument("--g3-f1-metrics", type=Path, required=True)
    parser.add_argument("--parent-policy-id", required=True)
    return parser.parse_args()


def _parent_prediction(rows: pd.DataFrame) -> pd.DataFrame:
    request = rows.rename(columns={"anchor_prediction": "model_raw_prediction"})
    return build_base_prediction(
        request.loc[
            :,
            [
                "protocol_id",
                "target",
                "fold_id",
                "forecast_kst_dtm",
                "model_raw_prediction",
                "capacity",
            ],
        ]
    ).sort_values(
        ["protocol_id", "target", "fold_id", "forecast_kst_dtm"],
        kind="mergesort",
        ignore_index=True,
    )


def main() -> None:
    args = parse_args()
    contract_path = (
        args.cycle_root
        / "nested"
        / "contracts"
        / "f2_batch_sealed.json"
    )
    actual_registry_path = (
        args.cycle_root
        / "registries"
        / "evaluation_batches"
        / "cycle_001_f2_actual.json"
    )
    if contract_path.exists():
        payload = json.loads(contract_path.read_text(encoding="utf-8"))
        if payload["batch_record"]["batch_status"] != "BATCH_SEALED":
            raise ValueError("existing F2 batch contract is not sealed")
        for role, digest in payload["artifact_hashes"].items():
            path = Path(payload["artifact_paths"][role])
            if file_sha256(path) != digest:
                raise ValueError(
                    f"existing sealed F2 artifact hash changed: {role}"
                )
        atomic_write_json(
            actual_registry_path,
            payload["batch_record"],
        )
        print(
            json.dumps(
                {
                    "resumed_from_sealed_contract": True,
                    "contract_path": str(contract_path),
                    "actual_registry_path": str(actual_registry_path),
                },
                indent=2,
            )
        )
        return
    selection = json.loads(
        args.phase_selection_contract.read_text(encoding="utf-8")
    )
    phase_artifact = json.loads(
        args.phase_artifact_contract.read_text(encoding="utf-8")
    )
    if selection.get("status") != "CONSTRUCTION_CANDIDATE":
        raise ValueError("F2 phase slot requires an F1 construction candidate")
    if (
        phase_artifact.get("sealed") is not True
        or phase_artifact.get("metrics_released") is not False
        or phase_artifact.get("candidate_policy_id")
        != selection["candidate_policy_id"]
        or phase_artifact.get("frozen_policy_hash")
        != selection["frozen_policy_hash"]
        or file_sha256(args.phase_artifact)
        != phase_artifact["file_sha256"]
    ):
        raise ValueError("F2 phase artifact contract or hash is invalid")
    for metrics_path, axis in (
        (args.g1_f1_metrics, "G1"),
        (args.g3_f1_metrics, "G3"),
    ):
        report = json.loads(metrics_path.read_text(encoding="utf-8"))
        if report["selection"]["status"] != "NOT_ELIGIBLE":
            raise ValueError(f"{axis} unexpectedly has an F2-eligible survivor")

    phase_slot = ExpectedPredictionSlot(
        candidate_policy_id=str(selection["candidate_policy_id"]),
        protocol_id="nested",
        fold_id="F2",
        target_scope=tuple(selection["target_scope"]),
        seed_or_aggregate="NONE",
    )
    parent_slot = ExpectedPredictionSlot(
        candidate_policy_id=args.parent_policy_id,
        protocol_id="nested",
        fold_id="F2",
        target_scope=(
            "kpx_group_1",
            "kpx_group_2",
            "kpx_group_3",
        ),
        seed_or_aggregate="frozen_parent",
    )
    batch = EvaluationBatch("cycle_001_f2", "cycle_001", "F2")
    batch.register_expected((phase_slot, parent_slot))
    batch.mark_not_eligible("P1_candidate", "NO_G1_F1_SURVIVOR")
    batch.mark_not_eligible("P2_candidate", "NO_G3_F1_SURVIVOR")
    batch.mark_not_eligible(
        "P4_candidate",
        "ONLY_ONE_ELIGIBLE_AXIS_REQUIRES_NO_COMBINATION",
    )
    phase_hash = file_sha256(args.phase_artifact)
    batch.bind_artifact(
        phase_slot,
        f"phase_f2_{phase_hash[:12]}",
    )

    parent_rows = pd.read_parquet(args.parent_rows)
    parent_f2 = parent_rows.loc[
        parent_rows["fold_id"].astype(str).str.endswith("-F2")
    ].copy()
    parent_prediction = _parent_prediction(parent_f2)
    context = pd.read_parquet(args.authorized_context)
    if len(context) != len(parent_prediction):
        raise ValueError("F2 parent/context row count differs")
    writer = PredictionWriterAccess(RuntimeRoots.under(args.cycle_root))
    parent_path = (
        args.cycle_root
        / "predictions"
        / "sealed"
        / "portfolio_f2_parent_control.parquet"
    )
    writer.seal(parent_prediction, parent_path)
    parent_hash = file_sha256(parent_path)
    batch.bind_artifact(
        parent_slot,
        f"portfolio_f2_parent_{parent_hash[:12]}",
    )
    batch.seal()
    payload = {
        "batch_record": asdict(batch.to_record()),
        "artifact_paths": {
            "P3_candidate": str(args.phase_artifact),
            "P0": str(parent_path),
        },
        "artifact_hashes": {
            "P3_candidate": phase_hash,
            "P0": parent_hash,
        },
        "candidate_policy_id": selection["candidate_policy_id"],
        "frozen_policy_hash": selection["frozen_policy_hash"],
        "target_scope": selection["target_scope"],
        "frozen_parent_policy_id": args.parent_policy_id,
        "phase_selection_contract_sha256": file_sha256(
            args.phase_selection_contract
        ),
        "phase_artifact_contract_sha256": file_sha256(
            args.phase_artifact_contract
        ),
        "g1_f1_metrics_sha256": file_sha256(args.g1_f1_metrics),
        "g3_f1_metrics_sha256": file_sha256(args.g3_f1_metrics),
        "authorized_context_sha256": file_sha256(args.authorized_context),
        "contains_labels": False,
        "metrics_released": False,
    }
    atomic_write_json(contract_path, payload)
    atomic_write_json(
        actual_registry_path,
        asdict(batch.to_record()),
    )
    print(json.dumps(payload, indent=2, default=str))


if __name__ == "__main__":
    main()
