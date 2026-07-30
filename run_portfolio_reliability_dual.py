from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from seawind_portfolio.hashing import file_sha256
from seawind_portfolio.jsonio import atomic_write_json, canonical_json_bytes
from seawind_portfolio.reliability_contract import load_reliability_config
from seawind_portfolio.reliability_stability import (
    run_reliability_dual_stability,
)


ROLES = (
    "history_component",
    "history_context",
    "current_component",
    "current_context",
    "training",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run frozen Cycle 3 dual stability."
    )
    parser.add_argument("--cycle-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--selection-contract", type=Path, required=True)
    parser.add_argument("--protocol-schema", type=Path, required=True)
    parser.add_argument("--dual-contract", type=Path, required=True)
    parser.add_argument("--label-access-manifest", type=Path, required=True)
    for role in ROLES:
        parser.add_argument(f"--{role.replace('_', '-')}", type=Path, required=True)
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
        raise PermissionError("Cycle 3 dual access signature is invalid")
    supplied = {role: getattr(args, role) for role in ROLES}
    if any(
        manifest["artifact_hashes"].get(role) != file_sha256(path)
        for role, path in supplied.items()
    ):
        raise PermissionError("Cycle 3 dual authorized artifact hash differs")
    checks = {
        "config_sha256": file_sha256(args.config),
        "selection_contract_sha256": file_sha256(args.selection_contract),
        "dual_contract_sha256": file_sha256(args.dual_contract),
    }
    if any(manifest.get(key) != value for key, value in checks.items()):
        raise PermissionError("Cycle 3 dual frozen contract hash differs")
    selection = json.loads(
        args.selection_contract.read_text(encoding="utf-8")
    )
    prediction, diagnostics = run_reliability_dual_stability(
        pd.read_parquet(args.history_component),
        pd.read_parquet(args.history_context),
        pd.read_parquet(args.training),
        pd.read_parquet(args.current_component),
        pd.read_parquet(args.current_context),
        load_reliability_config(args.config),
        selection,
        json.loads(args.protocol_schema.read_text(encoding="utf-8")),
    )
    prediction_path = (
        args.cycle_root
        / "reliability"
        / "predictions"
        / "unsealed"
        / "dual_stability.parquet"
    )
    diagnostic_path = (
        args.cycle_root
        / "reliability"
        / "diagnostics"
        / "dual_fit.parquet"
    )
    prediction_path.parent.mkdir(parents=True, exist_ok=True)
    diagnostic_path.parent.mkdir(parents=True, exist_ok=True)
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
        / "reliability"
        / "contracts"
        / "dual_execution_manifest.json",
        output,
    )
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
