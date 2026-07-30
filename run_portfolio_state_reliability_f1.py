from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from seawind_portfolio.hashing import file_sha256
from seawind_portfolio.jsonio import atomic_write_json, canonical_json_bytes
from seawind_portfolio.state_reliability_contract import (
    load_state_reliability_config,
)
from seawind_portfolio.state_reliability_discovery import (
    run_state_reliability_f1_walk_forward,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run strictly-prior Cycle 4 F1 state reliability."
    )
    parser.add_argument("--cycle-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--base-prediction", type=Path, required=True)
    parser.add_argument("--component-context", type=Path, required=True)
    parser.add_argument("--authorized-labels", type=Path, required=True)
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
        raise PermissionError("Cycle 4 F1 label-access signature is invalid")
    supplied = {
        "component_context": args.component_context,
        "training": args.authorized_labels,
    }
    if any(
        manifest["artifact_hashes"].get(role) != file_sha256(path)
        for role, path in supplied.items()
    ):
        raise PermissionError("Cycle 4 F1 authorized artifact hash differs")
    if (
        manifest.get("base_prediction_sha256")
        != file_sha256(args.base_prediction)
        or manifest.get("config_sha256") != file_sha256(args.config)
    ):
        raise PermissionError("Cycle 4 F1 frozen input hash differs")
    prediction, diagnostics = run_state_reliability_f1_walk_forward(
        pd.read_parquet(args.base_prediction),
        pd.read_parquet(args.component_context),
        pd.read_parquet(args.authorized_labels),
        load_state_reliability_config(args.config),
    )
    prediction_path = (
        args.cycle_root
        / "state_reliability"
        / "predictions"
        / "unsealed"
        / "f1_state_reliability.parquet"
    )
    diagnostic_path = (
        args.cycle_root
        / "state_reliability"
        / "diagnostics"
        / "f1_walk_forward.parquet"
    )
    prediction_path.parent.mkdir(parents=True, exist_ok=True)
    diagnostic_path.parent.mkdir(parents=True, exist_ok=True)
    prediction.to_parquet(prediction_path, index=False)
    diagnostics.to_parquet(diagnostic_path, index=False)
    output = {
        "stage_id": "F1",
        "candidate_catalog": ["STATE_RELIABILITY_LOGISTIC_V1"],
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
        / "state_reliability"
        / "contracts"
        / "f1_execution_manifest.json",
        output,
    )
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
