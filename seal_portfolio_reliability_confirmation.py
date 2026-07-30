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
from seawind_portfolio.residual_contract import load_cycle_parent_policy_id
from seawind_portfolio.residual_stability import build_residual_parent_control


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Seal one Cycle 3 P0/P1 nested reliability batch."
    )
    parser.add_argument("--cycle-root", type=Path, required=True)
    parser.add_argument("--selection-contract", type=Path, required=True)
    parser.add_argument("--prediction", type=Path, required=True)
    parser.add_argument("--stage", choices=("F2", "F3"), required=True)
    return parser.parse_args()


def _slot(policy_id: str, stage: str) -> ExpectedPredictionSlot:
    return ExpectedPredictionSlot(
        candidate_policy_id=policy_id,
        protocol_id="nested",
        fold_id=stage,
        target_scope=("kpx_group_1", "kpx_group_2", "kpx_group_3"),
        seed_or_aggregate="DETERMINISTIC_CLOSED_FORM",
    )


def main() -> None:
    args = parse_args()
    selection = json.loads(
        args.selection_contract.read_text(encoding="utf-8")
    )
    candidate = pd.read_parquet(args.prediction)
    parent = build_residual_parent_control(candidate)
    parent_policy_id = load_cycle_parent_policy_id(
        args.cycle_root / "registries" / "cycles" / "cycle_003.json",
        expected_cycle_id="cycle_003",
    )
    candidate_slot = _slot(selection["candidate_policy_id"], args.stage)
    parent_slot = _slot(parent_policy_id, args.stage)
    batch = EvaluationBatch(
        f"cycle_003_{args.stage.lower()}",
        "cycle_003",
        args.stage,
    )
    batch.register_expected((candidate_slot, parent_slot))
    roots = RuntimeRoots.under(args.cycle_root)
    writer = PredictionWriterAccess(roots)
    slug = args.stage.lower()
    candidate_path = (
        roots.predictions_sealed
        / f"reliability_{slug}_seasonal_shrinkage.parquet"
    )
    parent_path = (
        roots.predictions_sealed
        / f"reliability_{slug}_parent_control.parquet"
    )
    writer.seal(candidate, candidate_path)
    writer.seal(parent, parent_path)
    batch.bind_artifact(
        candidate_slot,
        f"reliability_{slug}_candidate_{file_sha256(candidate_path)[:16]}",
    )
    batch.bind_artifact(
        parent_slot,
        f"reliability_{slug}_parent_{file_sha256(parent_path)[:16]}",
    )
    batch.seal()
    record = asdict(batch.to_record())
    record["batch_contract_hash"] = hashlib.sha256(
        canonical_json_bytes(record)
    ).hexdigest()
    batch_path = (
        args.cycle_root
        / "registries"
        / "evaluation_batches"
        / f"cycle_003_{slug}_actual.json"
    )
    atomic_write_json(batch_path, record)
    atomic_write_json(
        args.cycle_root
        / "reliability"
        / "contracts"
        / f"{slug}_sealed_artifacts.json",
        {
            "stage_id": args.stage,
            "batch_sha256": file_sha256(batch_path),
            "candidate_path": str(candidate_path),
            "candidate_sha256": file_sha256(candidate_path),
            "parent_path": str(parent_path),
            "parent_sha256": file_sha256(parent_path),
            "metrics_released": False,
        },
    )
    print(json.dumps(record, indent=2, default=str))


if __name__ == "__main__":
    main()
