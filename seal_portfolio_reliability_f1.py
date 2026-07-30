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
        description="Seal the complete Cycle 3 reliability F1 batch."
    )
    parser.add_argument("--cycle-root", type=Path, required=True)
    parser.add_argument("--prediction", type=Path, required=True)
    return parser.parse_args()


def _slot(policy_id: str) -> ExpectedPredictionSlot:
    return ExpectedPredictionSlot(
        candidate_policy_id=policy_id,
        protocol_id="nested",
        fold_id="F1",
        target_scope=("kpx_group_1", "kpx_group_2", "kpx_group_3"),
        seed_or_aggregate="DETERMINISTIC_CLOSED_FORM",
    )


def main() -> None:
    args = parse_args()
    candidate = pd.read_parquet(args.prediction)
    parent = build_residual_parent_control(candidate)
    parent_policy_id = load_cycle_parent_policy_id(
        args.cycle_root / "registries" / "cycles" / "cycle_003.json",
        expected_cycle_id="cycle_003",
    )
    candidate_policy_id = "P1_candidate_cycle_003_reliability"
    candidate_slot = _slot(candidate_policy_id)
    parent_slot = _slot(parent_policy_id)
    batch = EvaluationBatch("cycle_003_f1_actual", "cycle_003", "F1")
    batch.register_expected((candidate_slot, parent_slot))
    roots = RuntimeRoots.under(args.cycle_root)
    writer = PredictionWriterAccess(roots)
    candidate_path = (
        roots.predictions_sealed
        / "reliability_f1_seasonal_shrinkage.parquet"
    )
    parent_path = (
        roots.predictions_sealed / "reliability_f1_parent_control.parquet"
    )
    writer.seal(candidate, candidate_path)
    writer.seal(parent, parent_path)
    candidate_id = "reliability_f1_candidate_" + file_sha256(
        candidate_path
    )[:16]
    parent_id = "reliability_f1_parent_" + file_sha256(parent_path)[:16]
    batch.bind_artifact(candidate_slot, candidate_id)
    batch.bind_artifact(parent_slot, parent_id)
    batch.seal()
    record = asdict(batch.to_record())
    record["batch_contract_hash"] = hashlib.sha256(
        canonical_json_bytes(record)
    ).hexdigest()
    batch_path = (
        args.cycle_root
        / "registries"
        / "evaluation_batches"
        / "cycle_003_f1_actual.json"
    )
    atomic_write_json(batch_path, record)
    atomic_write_json(
        args.cycle_root
        / "reliability"
        / "contracts"
        / "f1_sealed_artifacts.json",
        {
            "stage_id": "F1",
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
