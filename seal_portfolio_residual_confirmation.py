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
from seawind_portfolio.predictions import (
    PREDICTION_KEY,
    build_additive_prediction,
    reconcile_additive_specialist,
)
from seawind_portfolio.residual_contract import load_cycle_parent_policy_id
from seal_portfolio_phase_f1 import _write_parquet_once


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Seal the P0/P1 residual confirmation batch."
    )
    parser.add_argument("--cycle-root", type=Path, required=True)
    parser.add_argument("--selection-contract", type=Path, required=True)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--stage", choices=("F2", "F3"), required=True)
    return parser.parse_args()


def _slot(
    policy_id: str,
    stage_id: str,
    targets: tuple[str, ...],
) -> ExpectedPredictionSlot:
    return ExpectedPredictionSlot(
        candidate_policy_id=policy_id,
        protocol_id="nested",
        fold_id=stage_id,
        target_scope=targets,
        seed_or_aggregate="DETERMINISTIC_SINGLE_FIT",
    )


def main() -> None:
    args = parse_args()
    selection = json.loads(
        args.selection_contract.read_text(encoding="utf-8")
    )
    if selection.get("status") != "SURVIVOR_FROZEN":
        raise ValueError("confirmation sealing requires a frozen survivor")
    state = pd.read_parquet(args.state)
    suffix = state["fold_id"].astype(str).str.rsplit("-", n=1).str[-1]
    state = state.loc[suffix.eq(args.stage)].copy()
    targets = tuple(sorted(state["target"].astype(str).unique()))
    parent_policy_id = load_cycle_parent_policy_id(
        args.cycle_root / "registries" / "cycles" / "cycle_002.json",
        expected_cycle_id="cycle_002",
    )
    roots = RuntimeRoots.under(args.cycle_root)
    context = state.loc[:, [*PREDICTION_KEY, "capacity"]]
    context_path = (
        roots.inference_context_authorized
        / f"residual_{args.stage.lower()}_context.parquet"
    )
    _write_parquet_once(context, context_path)
    candidate_source = (
        args.cycle_root
        / "residual"
        / "predictions"
        / "unsealed"
        / f"{args.stage.lower()}_survivor.parquet"
    )
    candidate = pd.read_parquet(candidate_source)
    reconcile_additive_specialist(candidate)
    request = state.loc[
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
    writer = PredictionWriterAccess(roots)
    candidate_path = (
        roots.predictions_sealed
        / f"residual_{args.stage.lower()}_survivor.parquet"
    )
    parent_path = (
        roots.predictions_sealed
        / f"residual_{args.stage.lower()}_parent_control.parquet"
    )
    writer.seal(candidate, candidate_path)
    writer.seal(parent, parent_path)
    candidate_slot = _slot(
        str(selection["candidate_policy_id"]),
        args.stage,
        targets,
    )
    parent_slot = _slot(parent_policy_id, args.stage, targets)
    batch = EvaluationBatch(
        f"cycle_002_{args.stage.lower()}",
        "cycle_002",
        args.stage,
    )
    batch.register_expected((candidate_slot, parent_slot))
    candidate_id = (
        f"residual_{args.stage.lower()}_candidate_"
        f"{file_sha256(candidate_path)[:16]}"
    )
    parent_id = (
        f"residual_{args.stage.lower()}_parent_"
        f"{file_sha256(parent_path)[:16]}"
    )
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
        / f"cycle_002_{args.stage.lower()}_actual.json"
    )
    atomic_write_json(batch_path, record)
    manifest = {
        "stage_id": args.stage,
        "batch_sha256": file_sha256(batch_path),
        "candidate_policy_id": selection["candidate_policy_id"],
        "frozen_policy_hash": selection["frozen_policy_hash"],
        "context_path": str(context_path),
        "context_sha256": file_sha256(context_path),
        "candidate_path": str(candidate_path),
        "candidate_sha256": file_sha256(candidate_path),
        "parent_path": str(parent_path),
        "parent_sha256": file_sha256(parent_path),
        "metrics_released": False,
    }
    atomic_write_json(
        args.cycle_root
        / "residual"
        / "contracts"
        / f"{args.stage.lower()}_sealed_artifacts.json",
        manifest,
    )
    print(json.dumps(record, indent=2, default=str))


if __name__ == "__main__":
    main()
