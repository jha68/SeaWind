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
from seawind_portfolio.residual_contract import (
    load_cycle_parent_policy_id,
    load_residual_adapter_config,
)
from seal_portfolio_phase_f1 import _write_parquet_once


def candidate_slot_id(variant: str) -> str:
    return f"P1_candidate_cycle_002_{variant.lower()}"


def _slot(policy_id: str, targets: tuple[str, ...]) -> ExpectedPredictionSlot:
    return ExpectedPredictionSlot(
        candidate_policy_id=policy_id,
        protocol_id="nested",
        fold_id="F1",
        target_scope=targets,
        seed_or_aggregate="DETERMINISTIC_SINGLE_FIT",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Seal the complete Cycle 2 residual F1 batch."
    )
    parser.add_argument("--cycle-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--state", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_residual_adapter_config(args.config)
    state = pd.read_parquet(args.state)
    state = state.loc[
        state["fold_id"].astype(str).str.endswith("-F1")
    ].copy()
    targets = tuple(sorted(state["target"].astype(str).unique()))
    roots = RuntimeRoots.under(args.cycle_root)
    parent_slot_id = load_cycle_parent_policy_id(
        args.cycle_root / "registries" / "cycles" / "cycle_002.json",
        expected_cycle_id="cycle_002",
    )
    context = state.loc[:, [*PREDICTION_KEY, "capacity"]]
    context_path = roots.inference_context_authorized / "residual_f1_context.parquet"
    _write_parquet_once(context, context_path)
    writer = PredictionWriterAccess(roots)
    batch = EvaluationBatch("cycle_002_f1_actual", "cycle_002", "F1")
    expected = (_slot(parent_slot_id, targets),) + tuple(
        _slot(candidate_slot_id(variant), targets)
        for variant in config.variants
    )
    batch.register_expected(expected)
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
    parent_path = roots.predictions_sealed / "residual_f1_parent_control.parquet"
    writer.seal(parent, parent_path)
    parent_artifact_id = f"residual_f1_parent_{file_sha256(parent_path)[:16]}"
    batch.bind_artifact(expected[0], parent_artifact_id)
    artifacts: dict[str, object] = {
        parent_slot_id: {
            "artifact_id": parent_artifact_id,
            "path": str(parent_path),
            "file_sha256": file_sha256(parent_path),
        }
    }
    for slot, variant in zip(expected[1:], config.variants):
        source = (
            args.cycle_root
            / "residual"
            / "predictions"
            / "unsealed"
            / f"f1_{variant.lower()}.parquet"
        )
        prediction = pd.read_parquet(source)
        reconcile_additive_specialist(prediction)
        sealed = roots.predictions_sealed / f"residual_f1_{variant.lower()}.parquet"
        writer.seal(prediction, sealed)
        artifact_id = f"residual_f1_{variant.lower()}_{file_sha256(sealed)[:16]}"
        batch.bind_artifact(slot, artifact_id)
        artifacts[variant] = {
            "artifact_id": artifact_id,
            "path": str(sealed),
            "file_sha256": file_sha256(sealed),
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
        / "cycle_002_f1_actual.json"
    )
    atomic_write_json(batch_path, record)
    atomic_write_json(
        args.cycle_root
        / "residual"
        / "contracts"
        / "f1_sealed_artifacts.json",
        {
            "stage_id": "F1",
            "batch_id": batch.batch_id,
            "batch_sha256": file_sha256(batch_path),
            "context_sha256": file_sha256(context_path),
            "artifacts": artifacts,
            "metrics_released": False,
        },
    )
    print(json.dumps(record, default=str, indent=2))


if __name__ == "__main__":
    main()
