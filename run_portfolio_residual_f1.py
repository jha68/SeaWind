from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from seawind_portfolio.hashing import file_sha256
from seawind_portfolio.jsonio import atomic_write_json, canonical_json_bytes
from seawind_portfolio.residual_contract import load_residual_adapter_config
from seawind_portfolio.residual_discovery import (
    expand_primary_prediction_to_portfolio,
    run_residual_f1_walk_forward,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run strictly-prior Cycle 2 residual F1 discovery."
    )
    parser.add_argument("--cycle-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--authorized-labels", type=Path, required=True)
    parser.add_argument("--label-access-manifest", type=Path, required=True)
    return parser.parse_args()


def _verify_access(manifest_path: Path, label_path: Path, config_path: Path) -> None:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    signature = str(manifest.pop("signature_hash", ""))
    expected = hashlib.sha256(canonical_json_bytes(manifest)).hexdigest()
    if signature != expected:
        raise PermissionError("residual F1 label-access signature is invalid")
    if (
        manifest.get("training_stage_id") != "F1"
        or manifest.get("granted_stage_ids") != ["F1"]
    ):
        raise PermissionError("residual F1 label grant has the wrong stage")
    if manifest.get("authorized_label_sha256") != file_sha256(label_path):
        raise PermissionError("authorized residual F1 label hash differs")
    if manifest.get("config_sha256") != file_sha256(config_path):
        raise PermissionError("residual F1 config hash differs")


def main() -> None:
    args = parse_args()
    _verify_access(
        args.label_access_manifest,
        args.authorized_labels,
        args.config,
    )
    config = load_residual_adapter_config(args.config)
    state = pd.read_parquet(args.state)
    f1_state = state.loc[
        state["fold_id"].astype(str).str.endswith("-F1")
    ].copy()
    primary_predictions, diagnostics = run_residual_f1_walk_forward(
        f1_state,
        pd.read_parquet(args.authorized_labels),
        config,
        screen_days=30,
    )
    prediction_root = (
        args.cycle_root / "residual" / "predictions" / "unsealed"
    )
    diagnostic_root = args.cycle_root / "residual" / "diagnostics"
    prediction_root.mkdir(parents=True, exist_ok=True)
    diagnostic_root.mkdir(parents=True, exist_ok=True)
    artifacts: dict[str, object] = {}
    for variant in config.variants:
        prediction = expand_primary_prediction_to_portfolio(
            primary_predictions[variant],
            f1_state,
            primary_target=config.primary_target,
        )
        slug = variant.lower()
        prediction_path = prediction_root / f"f1_{slug}.parquet"
        diagnostic_path = diagnostic_root / f"f1_{slug}.parquet"
        prediction.to_parquet(prediction_path, index=False)
        diagnostics[variant].to_parquet(diagnostic_path, index=False)
        artifacts[variant] = {
            "prediction_path": str(prediction_path),
            "prediction_sha256": file_sha256(prediction_path),
            "diagnostic_path": str(diagnostic_path),
            "diagnostic_sha256": file_sha256(diagnostic_path),
            "prediction_rows": int(len(prediction)),
            "diagnostic_days": int(len(diagnostics[variant])),
        }
    manifest = {
        "stage_id": "F1",
        "lineage_id": config.lineage_id,
        "label_access_manifest_sha256": file_sha256(
            args.label_access_manifest
        ),
        "state_sha256": file_sha256(args.state),
        "artifacts": artifacts,
        "contains_labels": False,
        "metrics_read": False,
    }
    atomic_write_json(
        args.cycle_root
        / "residual"
        / "contracts"
        / "f1_execution_manifest.json",
        manifest,
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
