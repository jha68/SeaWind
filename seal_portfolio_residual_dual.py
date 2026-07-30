from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from seawind_portfolio.access import PredictionWriterAccess, RuntimeRoots
from seawind_portfolio.batches import EvaluationBatch
from seawind_portfolio.contracts import ExpectedPredictionSlot
from seawind_portfolio.hashing import file_sha256
from seawind_portfolio.jsonio import atomic_write_json, canonical_json_bytes
from seawind_portfolio.predictions import build_additive_prediction
from seawind_portfolio.residual_contract import load_cycle_parent_policy_id


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Seal all residual dual-stability prediction slots."
    )
    parser.add_argument("--cycle-root", type=Path, required=True)
    parser.add_argument("--selection-contract", type=Path, required=True)
    parser.add_argument("--prediction", type=Path, required=True)
    return parser.parse_args()


def _slot(policy_id: str, protocol_id: str) -> ExpectedPredictionSlot:
    return ExpectedPredictionSlot(
        candidate_policy_id=policy_id,
        protocol_id=protocol_id,
        fold_id="AGGREGATE",
        target_scope=("kpx_group_1", "kpx_group_2", "kpx_group_3"),
        seed_or_aggregate="DETERMINISTIC_SINGLE_FIT",
    )


def main() -> None:
    args = parse_args()
    selection = json.loads(
        args.selection_contract.read_text(encoding="utf-8")
    )
    parent_policy_id = load_cycle_parent_policy_id(
        args.cycle_root / "registries" / "cycles" / "cycle_002.json",
        expected_cycle_id="cycle_002",
    )
    prediction = pd.read_parquet(args.prediction)
    roots = RuntimeRoots.under(args.cycle_root)
    writer = PredictionWriterAccess(roots)
    batch = EvaluationBatch(
        "cycle_002_dual_stability",
        "cycle_002",
        "DUAL_STABILITY",
    )
    slots: list[ExpectedPredictionSlot] = []
    artifacts: dict[str, object] = {}
    for protocol_id in ("canonical", "recent"):
        slots.extend(
            (
                _slot(str(selection["candidate_policy_id"]), protocol_id),
                _slot(parent_policy_id, protocol_id),
            )
        )
    batch.register_expected(tuple(slots))
    for protocol_index, protocol_id in enumerate(("canonical", "recent")):
        candidate = prediction.loc[
            prediction["protocol_id"].astype(str).eq(protocol_id)
        ].copy()
        request = candidate.loc[
            :,
            [
                "protocol_id",
                "target",
                "fold_id",
                "forecast_kst_dtm",
                "capacity",
                "anchor_prediction",
            ],
        ].copy()
        request["raw_correction"] = 0.0
        request["bounded_correction"] = 0.0
        parent = build_additive_prediction(request)
        candidate_path = (
            roots.predictions_sealed
            / f"residual_{protocol_id}_stability.parquet"
        )
        parent_path = (
            roots.predictions_sealed
            / f"residual_{protocol_id}_parent_control.parquet"
        )
        writer.seal(candidate, candidate_path)
        writer.seal(parent, parent_path)
        candidate_id = (
            f"residual_{protocol_id}_candidate_"
            f"{file_sha256(candidate_path)[:16]}"
        )
        parent_id = (
            f"residual_{protocol_id}_parent_"
            f"{file_sha256(parent_path)[:16]}"
        )
        batch.bind_artifact(slots[2 * protocol_index], candidate_id)
        batch.bind_artifact(slots[2 * protocol_index + 1], parent_id)
        artifacts[protocol_id] = {
            "candidate_path": str(candidate_path),
            "candidate_sha256": file_sha256(candidate_path),
            "parent_path": str(parent_path),
            "parent_sha256": file_sha256(parent_path),
        }
    batch.seal()
    record = asdict(batch.to_record())
    record["batch_contract_hash"] = hashlib.sha256(
        canonical_json_bytes(record)
    ).hexdigest()
    batch_path = (
        args.cycle_root
        / "registries"
        / "evaluation_batches"
        / "cycle_002_dual_actual.json"
    )
    atomic_write_json(batch_path, record)
    atomic_write_json(
        args.cycle_root
        / "residual"
        / "contracts"
        / "dual_sealed_artifacts.json",
        {
            "stage_id": "DUAL_STABILITY",
            "batch_sha256": file_sha256(batch_path),
            "candidate_policy_id": selection["candidate_policy_id"],
            "frozen_policy_hash": selection["frozen_policy_hash"],
            "artifacts": artifacts,
            "metrics_released": False,
        },
    )
    print(json.dumps(record, indent=2, default=str))


if __name__ == "__main__":
    main()
