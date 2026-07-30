from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from seawind_portfolio.batches import LabelAccessManifest
from seawind_portfolio.g3_discovery import (
    build_authorized_g3_adapter_labels,
)
from seawind_portfolio.hashing import file_sha256
from seawind_portfolio.jsonio import atomic_write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluator-only promotion of F1 G3 labels for strictly-prior "
            "walk-forward adapter training."
        )
    )
    parser.add_argument("--cycle-root", type=Path, required=True)
    parser.add_argument("--restricted-labels", type=Path, required=True)
    parser.add_argument("--authorized-context", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    authorized = build_authorized_g3_adapter_labels(
        pd.read_parquet(args.restricted_labels),
        pd.read_parquet(args.authorized_context),
    )
    root = args.cycle_root / "training_labels" / "authorized"
    label_path = root / "g3_adapter_f1.parquet"
    if label_path.exists():
        raise FileExistsError(f"immutable G3 adapter labels exist: {label_path}")
    authorized.to_parquet(label_path, index=False)
    access = LabelAccessManifest.create(
        manifest_id="G3_ADAPTER_F1_WALK_FORWARD_LABEL_ACCESS_V1",
        training_stage_id="F1",
        granted_stage_ids=("F1",),
        source_batch_id="G3_F1_DISCOVERY_LABELS",
        source_batch_hash=file_sha256(args.restricted_labels),
        target_contract_hash=file_sha256(args.authorized_context),
    )
    access_path = root / "g3_adapter_f1_label_access_manifest.json"
    atomic_write_json(access_path, asdict(access))
    manifest = {
        "artifact_role": "AUTHORIZED_WALK_FORWARD_TRAINING_LABEL",
        "stage_id": "F1",
        "target_scope": ["kpx_group_3"],
        "row_count": int(len(authorized)),
        "training_rule": "CURRENT_VALIDATION_DAY_EXCLUDED",
        "strictly_prior_enforced_by": "forecast_kst_dtm < validation_day_start",
        "label_artifact_sha256": file_sha256(label_path),
        "label_access_manifest_sha256": file_sha256(access_path),
        "restricted_source_sha256": file_sha256(args.restricted_labels),
        "authorized_context_sha256": file_sha256(args.authorized_context),
    }
    atomic_write_json(root / "g3_adapter_f1_labels_manifest.json", manifest)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
