from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from seawind_portfolio.hashing import file_sha256
from seawind_portfolio.jsonio import atomic_write_json, canonical_json_bytes
from seawind_portfolio.residual_contract import (
    load_cycle_parent_policy_id,
    load_residual_adapter_config,
)
from seawind_portfolio.residual_evaluation import evaluate_residual_f1


def require_f1_batch_sealed(path: Path) -> dict[str, object]:
    record = json.loads(Path(path).read_text(encoding="utf-8"))
    if record.get("stage_id") != "F1":
        raise RuntimeError("residual evaluator received the wrong batch stage")
    if record.get("batch_status") != "BATCH_SEALED":
        raise RuntimeError("residual F1 batch is not completely sealed")
    expected_count = len(record.get("expected_prediction_slots", ()))
    produced_count = len(record.get("produced_artifact_ids", ()))
    if not expected_count or produced_count != expected_count:
        raise RuntimeError("residual F1 batch artifact count is incomplete")
    return record


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate the sealed Cycle 2 residual F1 batch."
    )
    parser.add_argument("--cycle-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--gate-calibration", type=Path, required=True)
    parser.add_argument("--batch-record", type=Path, required=True)
    parser.add_argument("--authorized-context", type=Path, required=True)
    parser.add_argument("--restricted-labels", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    batch = require_f1_batch_sealed(args.batch_record)
    config = load_residual_adapter_config(args.config)
    calibration_payload = json.loads(
        args.gate_calibration.read_text(encoding="utf-8")
    )
    if not calibration_payload.get("sealed", False):
        raise ValueError("residual evaluator requires sealed calibration")
    sealed_root = (args.cycle_root / "predictions" / "sealed").resolve()
    predictions: dict[str, pd.DataFrame] = {}
    diagnostics: dict[str, pd.DataFrame] = {}
    for variant in config.variants:
        prediction_path = (
            args.cycle_root
            / "predictions"
            / "sealed"
            / f"residual_f1_{variant.lower()}.parquet"
        )
        if sealed_root not in prediction_path.resolve().parents:
            raise PermissionError("residual evaluator prediction is not sealed")
        predictions[variant] = pd.read_parquet(prediction_path)
        diagnostics[variant] = pd.read_parquet(
            args.cycle_root
            / "residual"
            / "diagnostics"
            / f"f1_{variant.lower()}.parquet"
        )
    report, transitions, volume = evaluate_residual_f1(
        predictions,
        pd.read_parquet(args.authorized_context),
        pd.read_parquet(args.restricted_labels),
        diagnostics,
        SimpleNamespace(**calibration_payload),
        config,
    )
    diagnostic_root = args.cycle_root / "residual" / "diagnostics"
    metric_root = args.cycle_root / "metrics" / "released"
    diagnostic_root.mkdir(parents=True, exist_ok=True)
    metric_root.mkdir(parents=True, exist_ok=True)
    transition_path = diagnostic_root / "f1_ficr_transition_matrix.parquet"
    volume_path = diagnostic_root / "f1_volume_audit.parquet"
    transitions.to_parquet(transition_path, index=False)
    volume.to_parquet(volume_path, index=False)
    selection = report["selection"]
    frozen_payload = {
        "cycle_id": "cycle_002",
        "hypothesis_id": "T2_B_G1_SMALL_RESIDUAL_ADAPTER",
        "parent_policy_id": load_cycle_parent_policy_id(
            args.cycle_root
            / "registries"
            / "cycles"
            / "cycle_002.json",
            expected_cycle_id="cycle_002",
        ),
        "status": selection["status"],
        "variant": selection["variant"],
        "target_scope": (
            [config.primary_target]
            if selection["variant"] is not None
            else []
        ),
        "correction_cap_cf": config.correction_cap_cf,
        "feature_order": list(config.feature_order),
        "seed_aggregation_contract": config.seed_aggregation_contract,
        "shadow_authority": config.shadow_authority,
        "f1_batch_sha256": file_sha256(args.batch_record),
    }
    frozen_policy_hash = hashlib.sha256(
        canonical_json_bytes(frozen_payload)
    ).hexdigest()
    frozen_payload["frozen_policy_hash"] = frozen_policy_hash
    frozen_payload["candidate_policy_id"] = (
        None
        if selection["variant"] is None
        else f"P1_candidate_{frozen_policy_hash[:12]}"
    )
    selection_path = (
        args.cycle_root
        / "residual"
        / "contracts"
        / "f1_selection_contract.json"
    )
    atomic_write_json(selection_path, frozen_payload)
    report["artifact_hashes"] = {
        "batch_record": file_sha256(args.batch_record),
        "authorized_context": file_sha256(args.authorized_context),
        "restricted_labels": file_sha256(args.restricted_labels),
        "transition": file_sha256(transition_path),
        "volume": file_sha256(volume_path),
        "selection_contract": file_sha256(selection_path),
    }
    report_path = metric_root / "residual_f1_discovery.json"
    atomic_write_json(report_path, report)
    released = {
        **batch,
        "batch_status": "METRICS_RELEASED",
        "metrics_released_at": datetime.now(timezone.utc)
        .isoformat()
        .replace("+00:00", "Z"),
        "metrics_hash": file_sha256(report_path),
    }
    released.pop("batch_contract_hash", None)
    released["batch_release_hash"] = hashlib.sha256(
        canonical_json_bytes(released)
    ).hexdigest()
    atomic_write_json(
        args.cycle_root
        / "registries"
        / "evaluation_batches"
        / "cycle_002_f1_released.json",
        released,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
