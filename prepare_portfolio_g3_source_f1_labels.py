from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from seawind_portfolio.batches import LabelAccessManifest
from seawind_portfolio.hashing import file_sha256
from seawind_portfolio.jsonio import atomic_write_json
from seawind_portfolio.source_encoder import build_authorized_source_labels


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluator-only creation of strictly-prior G1/G2 source labels "
            "for the experimental G3 adapter."
        )
    )
    parser.add_argument("--cycle-root", type=Path, required=True)
    parser.add_argument("--semantic-source", type=Path, required=True)
    parser.add_argument("--train-labels", type=Path, required=True)
    parser.add_argument("--capacity-config", type=Path, required=True)
    parser.add_argument("--validation-start", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    capacity_payload = json.loads(
        args.capacity_config.read_text(encoding="utf-8")
    )
    authorized = build_authorized_source_labels(
        pd.read_parquet(args.semantic_source),
        pd.read_csv(args.train_labels),
        validation_start=pd.Timestamp(args.validation_start),
        capacity_by_target=capacity_payload["target_capacity"],
    )
    root = args.cycle_root / "training_labels" / "authorized"
    root.mkdir(parents=True, exist_ok=True)
    label_path = root / "g3_source_f1.parquet"
    if label_path.exists():
        raise FileExistsError(f"immutable authorized labels exist: {label_path}")
    authorized.to_parquet(label_path, index=False)

    access = LabelAccessManifest.create(
        manifest_id="G3_SOURCE_F1_LABEL_ACCESS_V1",
        training_stage_id="F1",
        granted_stage_ids=("F1",),
        source_batch_id="RAW_TRAIN_LABELS_PRE_G3_F1",
        source_batch_hash=file_sha256(args.train_labels),
        target_contract_hash=file_sha256(args.semantic_source),
    )
    access_path = root / "g3_source_f1_label_access_manifest.json"
    atomic_write_json(access_path, asdict(access))
    metadata = {
        "artifact_role": "AUTHORIZED_TRAINING_LABEL",
        "stage_id": "F1",
        "target_scope": ["kpx_group_1", "kpx_group_2"],
        "validation_start": pd.Timestamp(args.validation_start).isoformat(),
        "row_count": int(len(authorized)),
        "target_row_count": {
            str(key): int(value)
            for key, value in authorized.groupby("target").size().items()
        },
        "training_end": pd.Timestamp(
            authorized["forecast_kst_dtm"].max()
        ).isoformat(),
        "label_artifact_sha256": file_sha256(label_path),
        "label_access_manifest_sha256": file_sha256(access_path),
        "source_semantic_sha256": file_sha256(args.semantic_source),
        "source_train_label_sha256": file_sha256(args.train_labels),
        "capacity_schema_sha256": file_sha256(args.capacity_config),
        "contains_g3_label": False,
        "strictly_prior": True,
    }
    metadata_path = root / "g3_source_f1_labels_manifest.json"
    atomic_write_json(metadata_path, metadata)
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
