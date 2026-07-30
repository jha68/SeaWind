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
        description="Seal the complete Cycle 3 dual-stability batch."
    )
    parser.add_argument("--cycle-root", type=Path, required=True)
    parser.add_argument("--selection-contract", type=Path, required=True)
    parser.add_argument("--prediction", type=Path, required=True)
    parser.add_argument("--cycle-id", default="cycle_003")
    parser.add_argument("--artifact-prefix", default="reliability")
    parser.add_argument("--module-dir", default="reliability")
    parser.add_argument(
        "--seed-contract",
        default="DETERMINISTIC_CLOSED_FORM",
    )
    return parser.parse_args()


def _slot(
    policy_id: str,
    protocol_id: str,
    seed_contract: str,
) -> ExpectedPredictionSlot:
    return ExpectedPredictionSlot(
        candidate_policy_id=policy_id,
        protocol_id=protocol_id,
        fold_id="AGGREGATE",
        target_scope=("kpx_group_1", "kpx_group_2", "kpx_group_3"),
        seed_or_aggregate=seed_contract,
    )


def main() -> None:
    args = parse_args()
    selection = json.loads(
        args.selection_contract.read_text(encoding="utf-8")
    )
    cycle_id = str(args.cycle_id)
    artifact_prefix = str(args.artifact_prefix)
    parent_policy_id = load_cycle_parent_policy_id(
        args.cycle_root / "registries" / "cycles" / f"{cycle_id}.json",
        expected_cycle_id=cycle_id,
    )
    prediction = pd.read_parquet(args.prediction)
    roots = RuntimeRoots.under(args.cycle_root)
    writer = PredictionWriterAccess(roots)
    batch = EvaluationBatch(
        f"{cycle_id}_dual_stability",
        cycle_id,
        "DUAL_STABILITY",
    )
    slots: list[ExpectedPredictionSlot] = []
    for protocol_id in ("canonical", "recent"):
        slots.extend(
            (
                _slot(
                    str(selection["candidate_policy_id"]),
                    protocol_id,
                    args.seed_contract,
                ),
                _slot(parent_policy_id, protocol_id, args.seed_contract),
            )
        )
    batch.register_expected(tuple(slots))
    artifacts: dict[str, object] = {}
    for index, protocol_id in enumerate(("canonical", "recent")):
        candidate = prediction.loc[
            prediction["protocol_id"].astype(str).eq(protocol_id)
        ].copy()
        parent = build_residual_parent_control(candidate)
        candidate_path = (
            roots.predictions_sealed
            / f"{artifact_prefix}_{protocol_id}_stability.parquet"
        )
        parent_path = (
            roots.predictions_sealed
            / f"{artifact_prefix}_{protocol_id}_parent_control.parquet"
        )
        writer.seal(candidate, candidate_path)
        writer.seal(parent, parent_path)
        candidate_id = (
            f"{artifact_prefix}_{protocol_id}_candidate_"
            f"{file_sha256(candidate_path)[:16]}"
        )
        parent_id = (
            f"{artifact_prefix}_{protocol_id}_parent_"
            f"{file_sha256(parent_path)[:16]}"
        )
        batch.bind_artifact(slots[2 * index], candidate_id)
        batch.bind_artifact(slots[2 * index + 1], parent_id)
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
        / f"{cycle_id}_dual_actual.json"
    )
    atomic_write_json(batch_path, record)
    atomic_write_json(
        args.cycle_root
        / str(args.module_dir)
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
