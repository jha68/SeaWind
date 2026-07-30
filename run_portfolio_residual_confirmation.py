from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from seawind_portfolio.hashing import file_sha256
from seawind_portfolio.jsonio import atomic_write_json, canonical_json_bytes
from seawind_portfolio.residual_confirmation import (
    authorized_history_folds,
    run_residual_confirmation_stage,
)
from seawind_portfolio.residual_contract import load_residual_adapter_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate one frozen residual nested confirmation stage."
    )
    parser.add_argument("--cycle-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--selection-contract", type=Path, required=True)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--authorized-labels", type=Path, required=True)
    parser.add_argument("--label-access-manifest", type=Path, required=True)
    parser.add_argument("--stage", choices=("F2", "F3"), required=True)
    return parser.parse_args()


def _verify_access(
    manifest_path: Path,
    labels_path: Path,
    config_path: Path,
    selection_path: Path,
    stage_id: str,
) -> None:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    signature = str(manifest.pop("signature_hash", ""))
    if signature != hashlib.sha256(
        canonical_json_bytes(manifest)
    ).hexdigest():
        raise PermissionError("residual label-access signature is invalid")
    if (
        manifest.get("training_stage_id") != stage_id
        or tuple(manifest.get("granted_stage_ids", ()))
        != authorized_history_folds(stage_id)
    ):
        raise PermissionError("residual label grant has the wrong stage")
    if manifest.get("authorized_label_sha256") != file_sha256(labels_path):
        raise PermissionError("authorized residual label hash differs")
    if manifest.get("config_sha256") != file_sha256(config_path):
        raise PermissionError("residual config hash differs")
    if manifest.get("selection_contract_sha256") != file_sha256(
        selection_path
    ):
        raise PermissionError("residual selection contract hash differs")


def main() -> None:
    args = parse_args()
    _verify_access(
        args.label_access_manifest,
        args.authorized_labels,
        args.config,
        args.selection_contract,
        args.stage,
    )
    config = load_residual_adapter_config(args.config)
    selection = json.loads(
        args.selection_contract.read_text(encoding="utf-8")
    )
    prediction, diagnostic = run_residual_confirmation_stage(
        pd.read_parquet(args.state),
        pd.read_parquet(args.authorized_labels),
        config,
        selection,
        stage_id=args.stage,
    )
    slug = args.stage.lower()
    prediction_path = (
        args.cycle_root
        / "residual"
        / "predictions"
        / "unsealed"
        / f"{slug}_survivor.parquet"
    )
    diagnostic_path = (
        args.cycle_root
        / "residual"
        / "diagnostics"
        / f"{slug}_fit.json"
    )
    prediction_path.parent.mkdir(parents=True, exist_ok=True)
    prediction.to_parquet(prediction_path, index=False)
    atomic_write_json(diagnostic_path, diagnostic)
    manifest = {
        "stage_id": args.stage,
        "candidate_policy_id": selection["candidate_policy_id"],
        "frozen_policy_hash": selection["frozen_policy_hash"],
        "variant": selection["variant"],
        "prediction_path": str(prediction_path),
        "prediction_sha256": file_sha256(prediction_path),
        "diagnostic_path": str(diagnostic_path),
        "diagnostic_sha256": file_sha256(diagnostic_path),
        "label_access_manifest_sha256": file_sha256(
            args.label_access_manifest
        ),
        "prediction_rows": int(len(prediction)),
        "contains_labels": False,
        "metrics_read": False,
    }
    atomic_write_json(
        args.cycle_root
        / "residual"
        / "contracts"
        / f"{slug}_execution_manifest.json",
        manifest,
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
