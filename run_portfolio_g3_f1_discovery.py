from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from seawind_portfolio.access import (
    PredictionWriterAccess,
    RuntimeRoots,
    TrainerAccess,
)
from seawind_portfolio.batches import EvaluationBatch, LabelAccessManifest
from seawind_portfolio.contracts import ExpectedPredictionSlot
from seawind_portfolio.g3_contract import load_g3_adapter_config
from seawind_portfolio.g3_discovery import run_g3_f1_walk_forward
from seawind_portfolio.hashing import file_sha256
from seawind_portfolio.jsonio import (
    atomic_write_json,
    load_strict_dataclass,
)
from seawind_portfolio.predictions import build_base_prediction


VARIANTS = ("B1", "B2", "B3", "B4")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate and batch-seal G3 F1 B1-B4 predictions."
    )
    parser.add_argument("--cycle-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--parent-rows", type=Path, required=True)
    parser.add_argument("--encoded-g3", type=Path, required=True)
    parser.add_argument("--authorized-adapter-labels", type=Path, required=True)
    parser.add_argument("--label-access-manifest", type=Path, required=True)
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
    )


def main() -> None:
    args = parse_args()
    config = load_g3_adapter_config(args.config)
    roots = RuntimeRoots.under(args.cycle_root)
    trainer = TrainerAccess(roots)
    trainer.open(args.authorized_adapter_labels)
    trainer.open(args.label_access_manifest)
    access = load_strict_dataclass(
        args.label_access_manifest,
        LabelAccessManifest,
    )
    if not access.verify() or "F1" not in access.granted_stage_ids:
        raise PermissionError("G3 F1 adapter label-access manifest is invalid")

    parent = pd.read_parquet(args.parent_rows)
    parent_f1 = parent.loc[
        parent["fold_id"].astype(str).str.endswith("-F1")
    ].copy()
    adapter_labels = pd.read_parquet(args.authorized_adapter_labels)
    g3_parent = parent_f1.loc[
        parent_f1["target"].eq("kpx_group_3"),
        [
            "target",
            "fold_id",
            "forecast_kst_dtm",
            "anchor_prediction",
            "capacity",
        ],
    ].merge(
        adapter_labels.loc[
            :,
            [
                "target",
                "fold_id",
                "forecast_kst_dtm",
                "actual_cf",
            ],
        ],
        on=["target", "fold_id", "forecast_kst_dtm"],
        how="inner",
        validate="one_to_one",
    )
    if len(g3_parent) != len(adapter_labels):
        raise ValueError("G3 parent and authorized adapter label key parity failed")
    g3_parent["parent_cf"] = (
        g3_parent["anchor_prediction"] / g3_parent["capacity"]
    )
    g3_state = g3_parent.loc[
        :,
        [
            "target",
            "fold_id",
            "forecast_kst_dtm",
            "parent_cf",
            "actual_cf",
        ],
    ]
    predictions, diagnostics = run_g3_f1_walk_forward(
        g3_state,
        pd.read_parquet(args.encoded_g3),
        config,
        variants=VARIANTS,
        capacity=21_000.0,
    )

    writer = PredictionWriterAccess(roots)
    parent_prediction = _parent_prediction(parent_f1)
    non_g3_parent = parent_prediction.loc[
        ~parent_prediction["target"].eq("kpx_group_3")
    ].copy()
    batch = EvaluationBatch(
        "cycle_001_g3_f1_ablation",
        "cycle_001",
        "F1",
    )
    slots = tuple(
        ExpectedPredictionSlot(
            candidate_policy_id=f"P2_{variant}_candidate",
            protocol_id="nested",
            fold_id="F1",
            target_scope=("kpx_group_3",),
            seed_or_aggregate="seed_42",
        )
        for variant in VARIANTS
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
    batch.register_expected(slots)
    artifact_paths: dict[str, str] = {}
    artifact_hashes: dict[str, str] = {}
    diagnostic_hashes: dict[str, str] = {}
    diagnostic_root = args.cycle_root / "g3" / "diagnostics"
    diagnostic_root.mkdir(parents=True, exist_ok=True)
    for slot, variant in zip(slots[:4], VARIANTS, strict=True):
        full_prediction = pd.concat(
            [non_g3_parent, predictions[variant]],
            ignore_index=True,
        ).sort_values(
            [
                "protocol_id",
                "target",
                "fold_id",
                "forecast_kst_dtm",
            ],
            kind="mergesort",
            ignore_index=True,
        )
        output = roots.predictions_sealed / f"g3_f1_{variant.lower()}.parquet"
        writer.seal(full_prediction, output)
        diagnostic_path = (
            diagnostic_root / f"g3_f1_{variant.lower()}_walk_forward.parquet"
        )
        diagnostics[variant].to_parquet(diagnostic_path, index=False)
        artifact_id = f"g3_f1_{variant.lower()}_{file_sha256(output)[:12]}"
        batch.bind_artifact(slot, artifact_id)
        artifact_paths[variant] = str(output)
        artifact_hashes[variant] = file_sha256(output)
        diagnostic_hashes[variant] = file_sha256(diagnostic_path)
    parent_output = roots.predictions_sealed / "g3_f1_parent_control.parquet"
    writer.seal(parent_prediction, parent_output)
    parent_artifact_id = (
        f"g3_f1_parent_{file_sha256(parent_output)[:12]}"
    )
    batch.bind_artifact(slots[-1], parent_artifact_id)
    artifact_paths["P0"] = str(parent_output)
    artifact_hashes["P0"] = file_sha256(parent_output)
    batch.seal()
    record = asdict(batch.to_record())
    contract = {
        "batch_record": record,
        "artifact_paths": artifact_paths,
        "artifact_hashes": artifact_hashes,
        "diagnostic_hashes": diagnostic_hashes,
        "config_sha256": file_sha256(args.config),
        "frozen_parent_policy_id": args.parent_policy_id,
        "encoded_g3_sha256": file_sha256(args.encoded_g3),
        "authorized_adapter_labels_sha256": file_sha256(
            args.authorized_adapter_labels
        ),
        "label_access_manifest_sha256": file_sha256(
            args.label_access_manifest
        ),
        "contains_labels": False,
        "metrics_released": False,
    }
    output_contract = (
        args.cycle_root / "g3" / "contracts" / "f1_batch_sealed.json"
    )
    atomic_write_json(output_contract, contract)
    print(json.dumps(contract, indent=2, default=str))


if __name__ == "__main__":
    main()
