from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from seawind_portfolio.hashing import file_sha256
from seawind_portfolio.jsonio import atomic_write_json, canonical_json_bytes
from seawind_portfolio.reliability_contract import load_reliability_config
from seawind_portfolio.reliability_stability import (
    evaluate_reliability_dual_stability,
)
from seawind_portfolio.state_reliability_contract import (
    load_state_reliability_config,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate the sealed Cycle 3 dual-stability batch."
    )
    parser.add_argument("--cycle-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--batch-record", type=Path, required=True)
    parser.add_argument("--authorized-context", type=Path, required=True)
    parser.add_argument("--restricted-labels", type=Path, required=True)
    parser.add_argument("--cycle-id", default="cycle_003")
    parser.add_argument("--artifact-prefix", default="reliability")
    parser.add_argument("--module-dir", default="reliability")
    parser.add_argument(
        "--config-kind",
        choices=("seasonal", "state"),
        default="seasonal",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    batch = json.loads(args.batch_record.read_text(encoding="utf-8"))
    if (
        batch.get("stage_id") != "DUAL_STABILITY"
        or batch.get("batch_status") != "BATCH_SEALED"
        or len(batch.get("produced_artifact_ids", ())) != 4
    ):
        raise RuntimeError("Cycle 3 dual batch is not completely sealed")
    predictions = pd.concat(
        [
            pd.read_parquet(
                args.cycle_root
                / "predictions"
                / "sealed"
                / f"{args.artifact_prefix}_{protocol}_stability.parquet"
            )
            for protocol in ("canonical", "recent")
        ],
        ignore_index=True,
    )
    config = (
        load_reliability_config(args.config)
        if args.config_kind == "seasonal"
        else load_state_reliability_config(args.config)
    )
    report, transitions, volume = evaluate_reliability_dual_stability(
        predictions,
        pd.read_parquet(args.authorized_context),
        pd.read_parquet(args.restricted_labels),
        config,
    )
    metric_path = (
        args.cycle_root
        / "metrics"
        / "released"
        / f"{args.artifact_prefix}_dual_stability.json"
    )
    diagnostic_root = (
        args.cycle_root / str(args.module_dir) / "diagnostics"
    )
    transition_path = diagnostic_root / "dual_ficr_transition_matrix.parquet"
    volume_path = diagnostic_root / "dual_volume_audit.parquet"
    transitions.to_parquet(transition_path, index=False)
    volume.to_parquet(volume_path, index=False)
    report["artifact_hashes"] = {
        "batch_record": file_sha256(args.batch_record),
        "authorized_context": file_sha256(args.authorized_context),
        "restricted_labels": file_sha256(args.restricted_labels),
        "transition": file_sha256(transition_path),
        "volume": file_sha256(volume_path),
    }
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
    atomic_write_json(
        args.cycle_root
        / "registries"
        / "evaluation_batches"
        / f"{args.cycle_id}_dual_released.json",
        released,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
