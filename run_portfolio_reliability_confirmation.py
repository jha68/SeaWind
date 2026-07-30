from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from seawind_portfolio.hashing import file_sha256
from seawind_portfolio.jsonio import atomic_write_json, canonical_json_bytes
from seawind_portfolio.reliability_confirmation import (
    run_reliability_confirmation_stage,
)
from seawind_portfolio.reliability_contract import load_reliability_config


ROLES = (
    "history_component",
    "current_component",
    "history_context",
    "current_context",
    "training",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run one frozen Cycle 3 reliability confirmation stage."
    )
    parser.add_argument("--cycle-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--selection-contract", type=Path, required=True)
    parser.add_argument("--label-access-manifest", type=Path, required=True)
    parser.add_argument("--history-component", type=Path, required=True)
    parser.add_argument("--current-component", type=Path, required=True)
    parser.add_argument("--history-context", type=Path, required=True)
    parser.add_argument("--current-context", type=Path, required=True)
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--stage", choices=("F2", "F3"), required=True)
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
        raise PermissionError("Cycle 3 label-access signature is invalid")
    supplied = {
        role: getattr(args, role.replace("-", "_")) for role in ROLES
    }
    if any(
        manifest["artifact_hashes"].get(role) != file_sha256(path)
        for role, path in supplied.items()
    ):
        raise PermissionError("Cycle 3 authorized stage artifact hash differs")
    if manifest.get("selection_contract_sha256") != file_sha256(
        args.selection_contract
    ):
        raise PermissionError("Cycle 3 selection contract hash differs")
    selection = json.loads(
        args.selection_contract.read_text(encoding="utf-8")
    )
    prediction, diagnostic = run_reliability_confirmation_stage(
        pd.read_parquet(args.history_component),
        pd.read_parquet(args.history_context),
        pd.read_parquet(args.training),
        pd.read_parquet(args.current_component),
        pd.read_parquet(args.current_context),
        load_reliability_config(args.config),
        selection,
        stage_id=args.stage,
    )
    slug = args.stage.lower()
    prediction_path = (
        args.cycle_root
        / "reliability"
        / "predictions"
        / "unsealed"
        / f"{slug}_seasonal_reliability.parquet"
    )
    diagnostic_path = (
        args.cycle_root
        / "reliability"
        / "diagnostics"
        / f"{slug}_fit.json"
    )
    prediction.to_parquet(prediction_path, index=False)
    atomic_write_json(diagnostic_path, diagnostic)
    output = {
        "stage_id": args.stage,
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
        / f"{slug}_execution_manifest.json",
        output,
    )
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
