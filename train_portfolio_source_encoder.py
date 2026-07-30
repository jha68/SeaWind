from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from seawind_portfolio.access import RuntimeRoots, TrainerAccess
from seawind_portfolio.batches import LabelAccessManifest
from seawind_portfolio.g3_contract import load_g3_adapter_config
from seawind_portfolio.hashing import file_sha256
from seawind_portfolio.jsonio import (
    atomic_write_json,
    canonical_json_bytes,
    load_strict_dataclass,
)
from seawind_portfolio.source_encoder import (
    SourcePreprocessor,
    SourceTrainingRequest,
    encode_rows,
    save_source_checkpoint,
    train_source_seed,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train one deterministic G1/G2 semantic source encoder."
    )
    parser.add_argument("--cycle-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--semantic-source", type=Path, required=True)
    parser.add_argument("--authorized-labels", type=Path, required=True)
    parser.add_argument("--label-access-manifest", type=Path, required=True)
    parser.add_argument("--validation-start", required=True)
    parser.add_argument("--validation-end", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--environment-lock", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    return parser.parse_args()


def _complete_day_counts(rows: pd.DataFrame) -> dict[str, int]:
    shifted = rows["forecast_kst_dtm"] - pd.Timedelta(hours=1)
    audit = rows.assign(operational_day_id=shifted.dt.strftime("%Y-%m-%d"))
    sizes = audit.groupby(["target", "operational_day_id"]).size()
    complete = sizes.loc[sizes.eq(24)]
    return {
        target: int(
            (complete.index.get_level_values("target") == target).sum()
        )
        for target in ("kpx_group_1", "kpx_group_2")
    }


def _environment_hash(lock: Path, device: str) -> str:
    contract = {
        "environment_lock_sha256": file_sha256(lock),
        "torch_version": torch.__version__,
        "device_class": device,
        "deterministic_algorithms": True,
        "num_workers": 0,
        "tf32": False,
        "mixed_precision": False,
    }
    return hashlib.sha256(canonical_json_bytes(contract)).hexdigest()


def main() -> None:
    args = parse_args()
    config = load_g3_adapter_config(args.config)
    roots = RuntimeRoots.under(args.cycle_root)
    trainer_access = TrainerAccess(roots)
    trainer_access.open(args.authorized_labels)
    trainer_access.open(args.label_access_manifest)
    access = load_strict_dataclass(
        args.label_access_manifest,
        LabelAccessManifest,
    )
    if not access.verify() or "F1" not in access.granted_stage_ids:
        raise PermissionError("source F1 label-access manifest is invalid")
    if file_sha256(args.semantic_source) != access.target_contract_hash:
        raise ValueError("semantic source does not match label-access contract")

    source = pd.read_parquet(args.semantic_source)
    labels = pd.read_parquet(args.authorized_labels)
    if "kpx_group_3" in set(labels["target"].astype(str)):
        raise PermissionError("authorized source labels contain G3 actual")
    source_train = source.loc[
        source["split"].eq("train")
        & source["target"].isin(("kpx_group_1", "kpx_group_2"))
    ].copy()
    training = source_train.merge(
        labels.loc[
            :,
            ["forecast_kst_dtm", "target", "actual_cf"],
        ],
        on=["forecast_kst_dtm", "target"],
        how="inner",
        validate="one_to_one",
    )
    validation_start = pd.Timestamp(args.validation_start)
    validation_end = pd.Timestamp(args.validation_end)
    if validation_start.tzinfo is None or validation_end.tzinfo is None:
        raise ValueError("validation boundaries must be timezone-aware")
    source_cutoff = validation_start - pd.Timedelta(nanoseconds=1)
    training = training.loc[
        training["forecast_kst_dtm"] <= source_cutoff
    ].copy()

    preprocessor = SourcePreprocessor.fit(training, config)
    eligible = preprocessor.transform(training).eligible
    support = training.loc[eligible].groupby("target").size().to_dict()
    complete_days = _complete_day_counts(training.loc[eligible])
    insufficient = {
        target: {
            "rows": int(support.get(target, 0)),
            "complete_days": int(complete_days.get(target, 0)),
        }
        for target in ("kpx_group_1", "kpx_group_2")
        if (
            int(support.get(target, 0)) < config.minimum_source_rows_per_group
            or int(complete_days.get(target, 0))
            < config.minimum_source_complete_days_per_group
        )
    }
    args.output_root.mkdir(parents=True, exist_ok=True)
    if insufficient:
        evidence = {
            "status": "INSUFFICIENT_SOURCE_SUPPORT",
            "fallback": "B0_EXACT_IDENTITY",
            "fold_included": True,
            "support": insufficient,
        }
        atomic_write_json(
            args.output_root / "source_support_identity_evidence.json",
            evidence,
        )
        print(json.dumps(evidence, indent=2))
        return

    training_config = config.raw["source_training"]
    environment_hash = _environment_hash(
        args.environment_lock,
        args.device,
    )
    checkpoint = train_source_seed(
        SourceTrainingRequest(
            rows=training,
            config=config,
            validation_start=validation_start,
            source_cutoff=source_cutoff,
            semantic_schema_hash=access.target_contract_hash,
            label_access_manifest_hash=file_sha256(
                args.label_access_manifest
            ),
            environment_hash=environment_hash,
            seed=args.seed,
            epochs=int(training_config["epochs"]),
            batch_size=int(training_config["batch_size"]),
            device=args.device,
        )
    )
    checkpoint_path = args.output_root / f"source_seed_{args.seed}.pt"
    save_source_checkpoint(checkpoint, checkpoint_path)

    validation = source.loc[
        source["split"].eq("train")
        & source["target"].eq("kpx_group_3")
        & (source["forecast_kst_dtm"] >= validation_start)
        & (source["forecast_kst_dtm"] < validation_end)
    ].copy()
    encoded = encode_rows(checkpoint, validation)
    embedding_columns = [f"embedding_{index:02d}" for index in range(64)]
    encoded_frame = pd.DataFrame(
        encoded.embedding,
        columns=embedding_columns,
    )
    encoded_frame.insert(0, "source_head_cf", encoded.source_head_cf)
    encoded_frame.insert(0, "source_eligible", encoded.eligible)
    encoded_frame.insert(0, "target", validation["target"].to_numpy())
    encoded_frame.insert(
        0,
        "forecast_kst_dtm",
        validation["forecast_kst_dtm"].to_numpy(),
    )
    if not np.isfinite(
        encoded_frame.loc[
            :,
            ["source_head_cf", *embedding_columns],
        ].to_numpy(dtype=np.float64)
    ).all():
        raise RuntimeError("encoded G3 validation artifact is non-finite")
    encoded_path = (
        args.output_root / f"encoded_g3_f1_seed_{args.seed}.parquet"
    )
    if encoded_path.exists():
        raise FileExistsError(f"immutable encoded artifact exists: {encoded_path}")
    encoded_frame.to_parquet(encoded_path, index=False)

    manifest = {
        "status": "TRAINED",
        "lineage_id": config.lineage_id,
        "input_schema_version": config.input_schema_version,
        "checkpoint_id": checkpoint.checkpoint_id,
        "seed": checkpoint.seed,
        "epoch_count": checkpoint.epoch_count,
        "training_row_count": checkpoint.training_row_count,
        "training_target_row_count": {
            str(key): int(value) for key, value in support.items()
        },
        "training_complete_day_count": complete_days,
        "training_end": checkpoint.training_end.isoformat(),
        "validation_start": validation_start.isoformat(),
        "validation_end": validation_end.isoformat(),
        "validation_row_count": int(len(encoded_frame)),
        "final_training_loss": checkpoint.final_training_loss,
        "checkpoint_sha256": file_sha256(checkpoint_path),
        "encoded_file_sha256": file_sha256(encoded_path),
        "semantic_source_sha256": file_sha256(args.semantic_source),
        "authorized_labels_sha256": file_sha256(args.authorized_labels),
        "label_access_manifest_sha256": file_sha256(
            args.label_access_manifest
        ),
        "environment_hash": environment_hash,
        "contains_labels": False,
        "deterministic_execution_contract": {
            "device": args.device,
            "num_workers": 0,
            "shuffle_generator_seed": args.seed,
            "torch_deterministic_algorithms": True,
            "tf32": False,
            "mixed_precision": False,
        },
        "zero_scale_weather": list(
            checkpoint.preprocessor.zero_scale_weather
        ),
    }
    atomic_write_json(
        args.output_root / f"source_seed_{args.seed}_manifest.json",
        manifest,
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
