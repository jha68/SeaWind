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
from seawind_portfolio.reliability_evaluation import evaluate_reliability_f1
from seawind_portfolio.residual_contract import load_cycle_parent_policy_id
from seawind_portfolio.state_reliability_contract import (
    load_state_reliability_config,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate the sealed Cycle 4 F1 state reliability batch."
    )
    parser.add_argument("--cycle-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--gate-calibration", type=Path, required=True)
    parser.add_argument("--batch-record", type=Path, required=True)
    parser.add_argument("--authorized-context", type=Path, required=True)
    parser.add_argument("--restricted-labels", type=Path, required=True)
    parser.add_argument("--base-prediction", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    batch = json.loads(args.batch_record.read_text(encoding="utf-8"))
    if (
        batch.get("stage_id") != "F1"
        or batch.get("batch_status") != "BATCH_SEALED"
        or len(batch.get("produced_artifact_ids", ())) != 2
    ):
        raise RuntimeError("Cycle 4 F1 state reliability batch is incomplete")
    calibration = json.loads(
        args.gate_calibration.read_text(encoding="utf-8")
    )
    if calibration.get("sealed") is not True:
        raise ValueError("Cycle 4 evaluator requires sealed calibration")
    config = load_state_reliability_config(args.config)
    sealed = (
        args.cycle_root
        / "predictions"
        / "sealed"
        / "state_reliability_f1_logistic.parquet"
    )
    diagnostic_path = (
        args.cycle_root
        / "state_reliability"
        / "diagnostics"
        / "f1_walk_forward.parquet"
    )
    report, transition, volume = evaluate_reliability_f1(
        pd.read_parquet(sealed),
        pd.read_parquet(args.authorized_context),
        pd.read_parquet(args.restricted_labels),
        pd.read_parquet(diagnostic_path),
        SimpleNamespace(**calibration),
        config,
    )
    parent_policy_id = load_cycle_parent_policy_id(
        args.cycle_root / "registries" / "cycles" / "cycle_004.json",
        expected_cycle_id="cycle_004",
    )
    selection_unsigned = {
        "cycle_id": "cycle_004",
        "hypothesis_id": config.hypothesis_id,
        "lineage_id": config.lineage_id,
        "parent_policy_id": parent_policy_id,
        "status": report["selection"]["status"],
        "target_scope": (
            [config.primary_target]
            if report["selection"]["status"] == "SURVIVOR_FROZEN"
            else []
        ),
        "base_component_variant": config.base_component_variant,
        "base_component_prediction_sha256": file_sha256(
            args.base_prediction
        ),
        "input_schema_version": config.input_schema_version,
        "feature_order": list(config.feature_order),
        "benefit_label_tolerance": config.benefit_label_tolerance,
        "reliability_formula": config.raw["reliability_formula"],
        "model_family": config.model_family,
        "logistic_c": config.logistic_c,
        "minimum_history_rows": config.minimum_history_rows,
        "minimum_history_operational_days": (
            config.minimum_history_operational_days
        ),
        "correction_cap_cf": config.base_correction_cap_cf,
        "f1_batch_sha256": file_sha256(args.batch_record),
        "config_sha256": file_sha256(args.config),
    }
    frozen_hash = hashlib.sha256(
        canonical_json_bytes(selection_unsigned)
    ).hexdigest()
    selection = {
        **selection_unsigned,
        "frozen_policy_hash": frozen_hash,
        "candidate_policy_id": (
            f"P1_candidate_{frozen_hash[:12]}"
            if selection_unsigned["status"] == "SURVIVOR_FROZEN"
            else None
        ),
    }
    selection_path = (
        args.cycle_root
        / "state_reliability"
        / "contracts"
        / "f1_selection_contract.json"
    )
    atomic_write_json(selection_path, selection)
    report["selection"]["candidate_policy_id"] = selection[
        "candidate_policy_id"
    ]
    diagnostic_root = (
        args.cycle_root / "state_reliability" / "diagnostics"
    )
    transition_path = diagnostic_root / "f1_ficr_transition_matrix.parquet"
    volume_path = diagnostic_root / "f1_volume_audit.parquet"
    transition.to_parquet(transition_path, index=False)
    volume.to_parquet(volume_path, index=False)
    report["artifact_hashes"] = {
        "batch_record": file_sha256(args.batch_record),
        "sealed_prediction": file_sha256(sealed),
        "authorized_context": file_sha256(args.authorized_context),
        "restricted_labels": file_sha256(args.restricted_labels),
        "diagnostics": file_sha256(diagnostic_path),
        "transition": file_sha256(transition_path),
        "volume": file_sha256(volume_path),
        "selection_contract": file_sha256(selection_path),
    }
    metric_path = (
        args.cycle_root
        / "metrics"
        / "released"
        / "state_reliability_f1_discovery.json"
    )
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
        / "cycle_004_f1_released.json",
        released,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
