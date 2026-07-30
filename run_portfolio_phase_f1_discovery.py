from __future__ import annotations

import argparse
import hashlib
import json
import warnings
from pathlib import Path

import pandas as pd
from scipy.optimize import OptimizeWarning

from seawind_portfolio.hashing import file_sha256
from seawind_portfolio.jsonio import atomic_write_json, canonical_json_bytes
from seawind_portfolio.phase_contract import load_phase_config
from seawind_portfolio.phase_discovery import (
    fill_phase_identity_rows,
    run_phase_f1_walk_forward,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run label-free walk-forward F1 GEFS phase discovery."
    )
    parser.add_argument("--cycle-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--gate-calibration", type=Path, required=True)
    parser.add_argument("--profiles", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--aligned-rows", type=Path, required=True)
    parser.add_argument("--authorized-action-labels", type=Path, required=True)
    parser.add_argument("--label-access-manifest", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    warnings.filterwarnings(
        "ignore",
        message="Unknown solver options: iprint",
        category=OptimizeWarning,
    )
    config = load_phase_config(args.config, args.gate_calibration)
    access = json.loads(args.label_access_manifest.read_text(encoding="utf-8"))
    signature = str(access.pop("signature_hash", ""))
    expected_signature = hashlib.sha256(
        canonical_json_bytes(access)
    ).hexdigest()
    if signature != expected_signature:
        raise ValueError("F1 label-access manifest signature is invalid")
    if access.get("training_stage_id") != "F1":
        raise ValueError("F1 runner requires an F1 label-access manifest")
    if access.get("action_label_sha256") != file_sha256(
        args.authorized_action_labels
    ):
        raise ValueError("authorized F1 action-label hash does not match manifest")
    predictions, diagnostics = run_phase_f1_walk_forward(
        pd.read_parquet(args.profiles),
        pd.read_parquet(args.features),
        pd.read_parquet(args.authorized_action_labels),
        config,
        screen_days=30,
    )
    f1_aligned = pd.read_parquet(args.aligned_rows)
    f1_aligned = f1_aligned.loc[
        f1_aligned["fold_id"].astype(str).str.endswith("-F1")
    ]
    predictions, identity_evidence = fill_phase_identity_rows(
        predictions,
        f1_aligned,
        config,
    )
    prediction_path = (
        args.cycle_root
        / "phase"
        / "predictions"
        / "unsealed"
        / "f1_walk_forward_predictions.parquet"
    )
    diagnostic_path = (
        args.cycle_root
        / "phase"
        / "diagnostics"
        / "f1_walk_forward_diagnostics.parquet"
    )
    prediction_path.parent.mkdir(parents=True, exist_ok=True)
    diagnostic_path.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_parquet(prediction_path, index=False)
    diagnostics.to_parquet(diagnostic_path, index=False)
    identity_path = (
        args.cycle_root
        / "phase"
        / "diagnostics"
        / "f1_identity_evidence.parquet"
    )
    identity_evidence.to_parquet(identity_path, index=False)
    manifest = {
        "stage_id": "F1",
        "prediction_rows": int(len(predictions)),
        "prediction_days": int(len(diagnostics)),
        "identity_fallback_rows": int(len(identity_evidence)),
        "prediction_sha256": file_sha256(prediction_path),
        "diagnostic_sha256": file_sha256(diagnostic_path),
        "identity_evidence_sha256": file_sha256(identity_path),
        "label_access_manifest_sha256": file_sha256(
            args.label_access_manifest
        ),
        "contains_labels": False,
        "metrics_read": False,
    }
    atomic_write_json(
        args.cycle_root
        / "phase"
        / "contracts"
        / "f1_walk_forward_manifest.json",
        manifest,
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
