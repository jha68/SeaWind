from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from seawind_portfolio.hashing import file_sha256
from seawind_portfolio.jsonio import atomic_write_json, canonical_json_bytes
from seawind_portfolio.residual_confirmation import (
    evaluate_residual_confirmation_stage,
)
from seawind_portfolio.residual_contract import load_residual_adapter_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate one completely sealed residual nested batch."
    )
    parser.add_argument("--cycle-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--batch-record", type=Path, required=True)
    parser.add_argument("--authorized-context", type=Path, required=True)
    parser.add_argument("--restricted-labels", type=Path, required=True)
    parser.add_argument("--stage", choices=("F2", "F3"), required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    batch = json.loads(args.batch_record.read_text(encoding="utf-8"))
    if (
        batch.get("stage_id") != args.stage
        or batch.get("batch_status") != "BATCH_SEALED"
        or len(batch.get("produced_artifact_ids", ())) != 2
    ):
        raise RuntimeError("residual confirmation batch is not completely sealed")
    sealed = (
        args.cycle_root
        / "predictions"
        / "sealed"
        / f"residual_{args.stage.lower()}_survivor.parquet"
    )
    report, transitions, volume = evaluate_residual_confirmation_stage(
        pd.read_parquet(sealed),
        pd.read_parquet(args.authorized_context),
        pd.read_parquet(args.restricted_labels),
        load_residual_adapter_config(args.config),
        stage_id=args.stage,
    )
    report["artifact_hashes"] = {
        "batch_record": file_sha256(args.batch_record),
        "sealed_prediction": file_sha256(sealed),
        "authorized_context": file_sha256(args.authorized_context),
        "restricted_labels": file_sha256(args.restricted_labels),
    }
    metric_path = (
        args.cycle_root
        / "metrics"
        / "released"
        / f"residual_{args.stage.lower()}_confirmation.json"
    )
    diagnostic_root = args.cycle_root / "residual" / "diagnostics"
    transition_path = (
        diagnostic_root
        / f"{args.stage.lower()}_ficr_transition_matrix.parquet"
    )
    volume_path = (
        diagnostic_root / f"{args.stage.lower()}_volume_audit.parquet"
    )
    transitions.to_parquet(transition_path, index=False)
    volume.to_parquet(volume_path, index=False)
    report["artifact_hashes"]["transition"] = file_sha256(transition_path)
    report["artifact_hashes"]["volume"] = file_sha256(volume_path)
    atomic_write_json(metric_path, report)
    released = {
        **batch,
        "batch_status": "METRICS_RELEASED",
        "metrics_released_at": datetime.now(timezone.utc)
        .isoformat()
        .replace("+00:00", "Z"),
        "metrics_hash": file_sha256(metric_path),
    }
    released.pop("batch_contract_hash", None)
    released["batch_release_hash"] = hashlib.sha256(
        canonical_json_bytes(released)
    ).hexdigest()
    release_path = (
        args.cycle_root
        / "registries"
        / "evaluation_batches"
        / f"cycle_002_{args.stage.lower()}_released.json"
    )
    atomic_write_json(release_path, released)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
