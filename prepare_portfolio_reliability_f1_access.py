from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from seawind_portfolio.hashing import file_sha256
from seawind_portfolio.jsonio import atomic_write_json, canonical_json_bytes
from seawind_portfolio.predictions import PREDICTION_KEY


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare Cycle 3 F1 reliability context and labels."
    )
    parser.add_argument("--cycle-root", type=Path, required=True)
    parser.add_argument("--parent-oof", type=Path, required=True)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--base-prediction", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--blueprint", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    blueprint = json.loads(args.blueprint.read_text(encoding="utf-8"))
    expected_base = blueprint["local_component_contract"][
        "f1_prediction_sha256"
    ]
    if file_sha256(args.base_prediction) != expected_base:
        raise ValueError("Cycle 3 F1 base component hash differs")
    state = pd.read_parquet(args.state)
    state = state.loc[
        state["fold_id"].astype(str).str.endswith("-F1")
    ].copy()
    component_context = state.loc[
        :,
        [
            *PREDICTION_KEY,
            "capacity",
            "operational_day_id",
            "parent_cf",
        ],
    ]
    evaluation_context = component_context.loc[
        :, [*PREDICTION_KEY, "capacity"]
    ]
    parent = pd.read_csv(
        args.parent_oof,
        usecols=["target", "fold_id", "forecast_kst_dtm", "actual"],
    )
    parent = parent.loc[
        parent["fold_id"].astype(str).str.endswith("-F1")
    ].copy()
    parent["forecast_kst_dtm"] = pd.to_datetime(
        parent["forecast_kst_dtm"],
        errors="raise",
    ).dt.tz_localize("Asia/Seoul")
    capacity = component_context.loc[
        :, [*PREDICTION_KEY, "capacity"]
    ]
    restricted = parent.copy()
    restricted.insert(0, "protocol_id", "nested")
    restricted = restricted.merge(
        capacity,
        on=list(PREDICTION_KEY),
        how="inner",
        validate="one_to_one",
    )
    if len(restricted) != len(parent):
        raise ValueError("Cycle 3 F1 label/context coverage differs")
    restricted["is_official"] = (
        restricted["actual"].to_numpy(dtype=float)
        >= 0.10 * restricted["capacity"].to_numpy(dtype=float)
    )
    training = restricted.loc[
        restricted["target"].eq("kpx_group_1"),
        [*PREDICTION_KEY, "actual", "capacity", "is_official"],
    ].copy()
    training["actual_cf"] = (
        training["actual"].to_numpy(dtype=float)
        / training["capacity"].to_numpy(dtype=float)
    )
    training = training.loc[
        :, [*PREDICTION_KEY, "actual_cf", "is_official"]
    ]
    restricted = restricted.loc[
        :, [*PREDICTION_KEY, "actual", "is_official"]
    ]
    context_root = args.cycle_root / "inference_context" / "authorized"
    label_root = args.cycle_root / "training_labels" / "authorized"
    restricted_root = args.cycle_root / "evaluation_labels" / "restricted"
    component_path = context_root / "reliability_f1_component_context.parquet"
    evaluation_path = context_root / "reliability_f1_context.parquet"
    training_path = label_root / "reliability_f1.parquet"
    restricted_path = restricted_root / "reliability_f1_labels.parquet"
    component_context.to_parquet(component_path, index=False)
    evaluation_context.to_parquet(evaluation_path, index=False)
    training.to_parquet(training_path, index=False)
    restricted.to_parquet(restricted_path, index=False)
    unsigned = {
        "manifest_id": "CYCLE_003_RELIABILITY_F1_LABEL_ACCESS_V1",
        "cycle_id": "cycle_003",
        "training_stage_id": "F1",
        "granted_stage_ids": ["F1"],
        "authorized_training_sha256": file_sha256(training_path),
        "restricted_label_sha256": file_sha256(restricted_path),
        "component_context_sha256": file_sha256(component_path),
        "evaluation_context_sha256": file_sha256(evaluation_path),
        "base_prediction_sha256": file_sha256(args.base_prediction),
        "config_sha256": file_sha256(args.config),
        "blueprint_sha256": file_sha256(args.blueprint),
        "chronology_contract": "CURRENT_DAY_USES_STRICTLY_PRIOR_COMPLETE_DAYS",
    }
    manifest = {
        **unsigned,
        "signature_hash": hashlib.sha256(
            canonical_json_bytes(unsigned)
        ).hexdigest(),
    }
    manifest_path = label_root / "reliability_f1_label_access_manifest.json"
    atomic_write_json(manifest_path, manifest)
    print(
        json.dumps(
            {
                "component_context_rows": int(len(component_context)),
                "restricted_rows": int(len(restricted)),
                "authorized_primary_rows": int(len(training)),
                "manifest_path": str(manifest_path),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
