from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from seawind_portfolio.access import PredictionWriterAccess, RuntimeRoots
from seawind_portfolio.batches import EvaluationBatch
from seawind_portfolio.contracts import ExpectedPredictionSlot
from seawind_portfolio.graft_contract import load_g1_graft_contract
from seawind_portfolio.grafting import graft_prediction
from seawind_portfolio.hashing import file_sha256
from seawind_portfolio.jsonio import atomic_write_json
from seawind_portfolio.predictions import build_base_prediction


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate and batch-seal the frozen G1 F1 graft grid."
    )
    parser.add_argument("--cycle-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--materialization-report", type=Path, required=True)
    parser.add_argument("--parent-rows", type=Path, required=True)
    parser.add_argument("--authorized-context", type=Path, required=True)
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


def _policy_id(provider_id: str, weight: float) -> str:
    return f"P1_{provider_id}_w{int(round(weight * 100)):02d}_candidate"


def main() -> None:
    args = parse_args()
    contract = load_g1_graft_contract(args.config)
    materialization = json.loads(
        args.materialization_report.read_text(encoding="utf-8")
    )
    if (
        materialization.get("stage_id") != "F1"
        or materialization.get("future_stage_artifacts_created") is not False
        or materialization.get("artifact_independent_contract") is not True
        or materialization.get("team_artifact_used") is not False
    ):
        raise ValueError("G1 F1 provider materialization contract is invalid")

    rows = pd.read_parquet(args.parent_rows)
    parent_rows = rows.loc[
        rows["fold_id"].astype(str).str.endswith("-F1")
    ].copy()
    parent_prediction = _parent_prediction(parent_rows)
    context = pd.read_parquet(args.authorized_context)

    available: list[tuple[str, Path]] = []
    unavailable: dict[str, str] = {}
    for provider_id in contract.provider_priority:
        result = materialization["results"][provider_id]
        if result["status"] == "PREDICTIONS_SEALED":
            path = Path(result["artifact_path"])
            if file_sha256(path) != result["artifact_sha256"]:
                raise ValueError(
                    f"sealed G1 provider hash changed: {provider_id}"
                )
            available.append((provider_id, path))
        else:
            unavailable[provider_id] = str(result["reason"])
    if not available:
        raise RuntimeError("no G1 provider is available for F1 discovery")

    slots = tuple(
        ExpectedPredictionSlot(
            candidate_policy_id=_policy_id(provider_id, weight),
            protocol_id="nested",
            fold_id="F1",
            target_scope=("kpx_group_1",),
            seed_or_aggregate="provider_frozen",
        )
        for provider_id, _ in available
        for weight in contract.weights
    ) + (
        ExpectedPredictionSlot(
            candidate_policy_id=args.parent_policy_id,
            protocol_id="nested",
            fold_id="F1",
            target_scope=(
                "kpx_group_1",
                "kpx_group_2",
                "kpx_group_3",
            ),
            seed_or_aggregate="frozen_parent",
        ),
    )
    batch = EvaluationBatch(
        "cycle_001_g1_graft_f1",
        "cycle_001",
        "F1",
    )
    batch.register_expected(slots)
    for provider_id, reason in unavailable.items():
        batch.mark_unavailable(provider_id, reason)

    roots = RuntimeRoots.under(args.cycle_root)
    writer = PredictionWriterAccess(roots)
    artifact_paths: dict[str, str] = {}
    artifact_hashes: dict[str, str] = {}
    slot_index = 0
    for provider_id, provider_path in available:
        alternative = pd.read_parquet(provider_path)
        for weight in contract.weights:
            policy_id = _policy_id(provider_id, weight)
            prediction = graft_prediction(
                parent_prediction,
                alternative,
                weight,
                context,
            )
            output = (
                roots.predictions_sealed
                / f"g1_graft_f1_{provider_id}_w{int(round(weight * 100)):02d}.parquet"
            )
            writer.seal(prediction, output)
            digest = file_sha256(output)
            batch.bind_artifact(
                slots[slot_index],
                f"g1_graft_f1_{provider_id}_w{int(round(weight * 100)):02d}_{digest[:12]}",
            )
            artifact_paths[policy_id] = str(output)
            artifact_hashes[policy_id] = digest
            slot_index += 1

    parent_output = roots.predictions_sealed / "g1_graft_f1_parent_control.parquet"
    writer.seal(parent_prediction, parent_output)
    parent_hash = file_sha256(parent_output)
    batch.bind_artifact(
        slots[-1],
        f"g1_graft_f1_parent_{parent_hash[:12]}",
    )
    artifact_paths["P0"] = str(parent_output)
    artifact_hashes["P0"] = parent_hash
    batch.seal()

    payload = {
        "batch_record": asdict(batch.to_record()),
        "artifact_paths": artifact_paths,
        "artifact_hashes": artifact_hashes,
        "frozen_parent_policy_id": args.parent_policy_id,
        "provider_priority": list(contract.provider_priority),
        "weights": list(contract.weights),
        "unavailable_providers": unavailable,
        "config_sha256": file_sha256(args.config),
        "materialization_report_sha256": file_sha256(
            args.materialization_report
        ),
        "parent_rows_sha256": file_sha256(args.parent_rows),
        "authorized_context_sha256": file_sha256(args.authorized_context),
        "contains_labels": False,
        "metrics_released": False,
    }
    output_contract = (
        args.cycle_root
        / "g1_graft"
        / "contracts"
        / "f1_batch_sealed.json"
    )
    atomic_write_json(output_contract, payload)
    print(json.dumps(payload, indent=2, default=str))


if __name__ == "__main__":
    main()
