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
    run_phase_confirmation_stage,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate sealed-policy F2 phase predictions without F2 labels."
    )
    parser.add_argument("--cycle-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--gate-calibration", type=Path, required=True)
    parser.add_argument("--selection-contract", type=Path, required=True)
    parser.add_argument("--profiles", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--aligned-rows", type=Path, required=True)
    parser.add_argument("--authorized-f1-actions", type=Path, required=True)
    parser.add_argument("--f1-label-access-manifest", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    warnings.filterwarnings(
        "ignore",
        message="Unknown solver options: iprint",
        category=OptimizeWarning,
    )
    config = load_phase_config(args.config, args.gate_calibration)
    selection = json.loads(
        args.selection_contract.read_text(encoding="utf-8")
    )
    if selection.get("status") != "CONSTRUCTION_CANDIDATE":
        raise ValueError("F2 phase requires an F1 construction candidate")
    target_scope = tuple(str(value) for value in selection["target_scope"])
    access = json.loads(
        args.f1_label_access_manifest.read_text(encoding="utf-8")
    )
    signature = str(access.pop("signature_hash", ""))
    if signature != hashlib.sha256(canonical_json_bytes(access)).hexdigest():
        raise ValueError("F1 action-label access signature is invalid")
    if access.get("action_label_sha256") != file_sha256(
        args.authorized_f1_actions
    ):
        raise ValueError("F1 action labels do not match the signed manifest")
    predictions, diagnostics = run_phase_confirmation_stage(
        pd.read_parquet(args.profiles),
        pd.read_parquet(args.features),
        pd.read_parquet(args.authorized_f1_actions),
        config,
        stage_id="F2",
        target_scope=target_scope,
    )
    aligned = pd.read_parquet(args.aligned_rows)
    f2_aligned = aligned.loc[
        aligned["fold_id"].astype(str).str.endswith("-F2")
    ]
    predictions, identity = fill_phase_identity_rows(
        predictions,
        f2_aligned,
        config,
        active_target_scope=target_scope,
    )
    prediction_path = (
        args.cycle_root
        / "phase"
        / "predictions"
        / "unsealed"
        / "f2_predictions.parquet"
    )
    diagnostic_path = (
        args.cycle_root / "phase" / "diagnostics" / "f2_diagnostics.parquet"
    )
    identity_path = (
        args.cycle_root
        / "phase"
        / "diagnostics"
        / "f2_identity_evidence.parquet"
    )
    prediction_path.parent.mkdir(parents=True, exist_ok=True)
    diagnostic_path.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_parquet(prediction_path, index=False)
    diagnostics.to_parquet(diagnostic_path, index=False)
    identity.to_parquet(identity_path, index=False)
    manifest = {
        "stage_id": "F2",
        "candidate_policy_id": selection["candidate_policy_id"],
        "frozen_policy_hash": selection["frozen_policy_hash"],
        "correction_target_scope": list(target_scope),
        "prediction_rows": int(len(predictions)),
        "prediction_days": int(len(diagnostics)),
        "identity_rows": int(len(identity)),
        "out_of_scope_identity_rows": int(
            identity["fallback_reason"].eq("OUT_OF_SCOPE_IDENTITY").sum()
        ),
        "prediction_sha256": file_sha256(prediction_path),
        "diagnostic_sha256": file_sha256(diagnostic_path),
        "identity_sha256": file_sha256(identity_path),
        "contains_labels": False,
        "f2_metrics_read": False,
    }
    atomic_write_json(
        args.cycle_root
        / "phase"
        / "contracts"
        / "f2_prediction_manifest.json",
        manifest,
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
