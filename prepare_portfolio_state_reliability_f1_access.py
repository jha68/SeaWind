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
        description="Prepare Cycle 4 F1 state reliability artifacts."
    )
    parser.add_argument("--cycle-root", type=Path, required=True)
    parser.add_argument("--parent-oof", type=Path, required=True)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--base-prediction", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--blueprint", type=Path, required=True)
    return parser.parse_args()


def _write_parquet_immutable(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        pd.testing.assert_frame_equal(
            pd.read_parquet(path),
            frame,
            check_dtype=True,
            check_like=False,
        )
        return
    frame.to_parquet(path, index=False)


def main() -> None:
    args = parse_args()
    blueprint = json.loads(args.blueprint.read_text(encoding="utf-8"))
    expected = blueprint["local_component_contract"][
        "f1_prediction_sha256"
    ]
    if file_sha256(args.base_prediction) != expected:
        raise ValueError("Cycle 4 F1 base component hash differs")
    state = pd.read_parquet(args.state)
    state = state.loc[
        state["fold_id"].astype(str).str.endswith("-F1")
    ].copy()
    component_context = state.copy()
    evaluation_context = state.loc[
        :, [*PREDICTION_KEY, "capacity"]
    ].copy()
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
    restricted = parent.copy()
    restricted.insert(0, "protocol_id", "nested")
    restricted = restricted.merge(
        evaluation_context,
        on=list(PREDICTION_KEY),
        how="inner",
        validate="one_to_one",
    )
    if len(restricted) != len(parent):
        raise ValueError("Cycle 4 F1 label/context coverage differs")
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
    training_root = args.cycle_root / "training_labels" / "authorized"
    restricted_root = args.cycle_root / "evaluation_labels" / "restricted"
    paths = {
        "component_context": context_root
        / "state_reliability_f1_component_context.parquet",
        "evaluation_context": context_root
        / "state_reliability_f1_context.parquet",
        "training": training_root / "state_reliability_f1.parquet",
        "restricted": restricted_root
        / "state_reliability_f1_labels.parquet",
    }
    frames = {
        "component_context": component_context,
        "evaluation_context": evaluation_context,
        "training": training,
        "restricted": restricted,
    }
    for role, path in paths.items():
        _write_parquet_immutable(frames[role], path)
    unsigned = {
        "manifest_id": "CYCLE_004_STATE_RELIABILITY_F1_ACCESS_V1",
        "cycle_id": "cycle_004",
        "training_stage_id": "F1",
        "granted_stage_ids": ["F1"],
        "artifact_hashes": {
            role: file_sha256(path) for role, path in paths.items()
        },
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
    manifest_path = (
        training_root / "state_reliability_f1_label_access_manifest.json"
    )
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
