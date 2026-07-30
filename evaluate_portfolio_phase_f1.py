from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from seawind_portfolio.hashing import file_sha256
from seawind_portfolio.jsonio import atomic_write_json
from seawind_portfolio.phase_evaluation import evaluate_phase_f1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate the sealed F1 phase discovery artifact."
    )
    parser.add_argument("--cycle-root", type=Path, required=True)
    parser.add_argument("--gate-calibration", type=Path, required=True)
    parser.add_argument("--sealed-prediction", type=Path, required=True)
    parser.add_argument("--authorized-context", type=Path, required=True)
    parser.add_argument("--restricted-labels", type=Path, required=True)
    parser.add_argument("--diagnostics", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    expected_root = (
        args.cycle_root / "predictions" / "sealed"
    ).resolve()
    if expected_root not in args.sealed_prediction.resolve().parents:
        raise PermissionError("F1 evaluator requires a sealed prediction artifact")
    calibration_payload = json.loads(
        args.gate_calibration.read_text(encoding="utf-8")
    )
    if not calibration_payload.get("sealed", False):
        raise ValueError("F1 evaluator requires sealed gate calibration")
    report, transition, volume = evaluate_phase_f1(
        pd.read_parquet(args.sealed_prediction),
        pd.read_parquet(args.authorized_context),
        pd.read_parquet(args.restricted_labels),
        pd.read_parquet(args.diagnostics),
        SimpleNamespace(**calibration_payload),
    )
    metric_root = args.cycle_root / "metrics" / "released"
    diagnostic_root = args.cycle_root / "phase" / "diagnostics"
    metric_root.mkdir(parents=True, exist_ok=True)
    diagnostic_root.mkdir(parents=True, exist_ok=True)
    transition_path = diagnostic_root / "f1_ficr_transition_matrix.parquet"
    volume_path = diagnostic_root / "f1_volume_audit.parquet"
    transition.to_parquet(transition_path, index=False)
    volume.to_parquet(volume_path, index=False)
    report["artifact_hashes"] = {
        "sealed_prediction": file_sha256(args.sealed_prediction),
        "authorized_context": file_sha256(args.authorized_context),
        "restricted_labels": file_sha256(args.restricted_labels),
        "diagnostics": file_sha256(args.diagnostics),
        "ficr_transition_matrix": file_sha256(transition_path),
        "volume_audit": file_sha256(volume_path),
    }
    output = metric_root / "phase_f1_discovery.json"
    atomic_write_json(output, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
