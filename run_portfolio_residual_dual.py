from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from seawind_portfolio.hashing import file_sha256
from seawind_portfolio.jsonio import atomic_write_json, canonical_json_bytes
from seawind_portfolio.residual_contract import load_residual_adapter_config
from seawind_portfolio.residual_stability import run_residual_dual_stability


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the post-F3 frozen residual stability track."
    )
    parser.add_argument("--cycle-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--selection-contract", type=Path, required=True)
    parser.add_argument("--protocol-schema", type=Path, required=True)
    parser.add_argument("--dual-contract", type=Path, required=True)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--authorized-training", type=Path, required=True)
    parser.add_argument("--label-access-manifest", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = json.loads(
        args.label_access_manifest.read_text(encoding="utf-8")
    )
    signature = str(manifest.pop("signature_hash", ""))
    if signature != hashlib.sha256(
        canonical_json_bytes(manifest)
    ).hexdigest():
        raise PermissionError("dual label-access signature is invalid")
    checks = {
        "authorized_training_sha256": file_sha256(args.authorized_training),
        "selection_contract_sha256": file_sha256(args.selection_contract),
        "config_sha256": file_sha256(args.config),
        "dual_contract_sha256": file_sha256(args.dual_contract),
    }
    if any(manifest.get(key) != value for key, value in checks.items()):
        raise PermissionError("dual label-access artifact hash differs")
    selection = json.loads(
        args.selection_contract.read_text(encoding="utf-8")
    )
    prediction, diagnostics = run_residual_dual_stability(
        pd.read_parquet(args.state),
        pd.read_parquet(args.authorized_training),
        load_residual_adapter_config(args.config),
        selection,
        json.loads(args.protocol_schema.read_text(encoding="utf-8")),
    )
    prediction_path = (
        args.cycle_root
        / "residual"
        / "predictions"
        / "unsealed"
        / "dual_stability.parquet"
    )
    diagnostic_path = (
        args.cycle_root
        / "residual"
        / "diagnostics"
        / "dual_fit.parquet"
    )
    prediction.to_parquet(prediction_path, index=False)
    diagnostics.to_parquet(diagnostic_path, index=False)
    output = {
        "stage_id": "DUAL_STABILITY",
        "candidate_policy_id": selection["candidate_policy_id"],
        "frozen_policy_hash": selection["frozen_policy_hash"],
        "prediction_path": str(prediction_path),
        "prediction_sha256": file_sha256(prediction_path),
        "diagnostic_path": str(diagnostic_path),
        "diagnostic_sha256": file_sha256(diagnostic_path),
        "prediction_rows": int(len(prediction)),
        "contains_labels": False,
        "metrics_read": False,
    }
    atomic_write_json(
        args.cycle_root
        / "residual"
        / "contracts"
        / "dual_execution_manifest.json",
        output,
    )
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
