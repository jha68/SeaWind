from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from seawind_portfolio.hashing import file_sha256
from seawind_portfolio.jsonio import atomic_write_json, canonical_json_bytes
from seawind_portfolio.phase_contract import load_phase_config
from seawind_portfolio.phase_discovery import (
    build_phase_action_labels,
    build_restricted_phase_labels,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluator-only preparation of F1 restricted and action labels."
    )
    parser.add_argument("--cycle-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--gate-calibration", type=Path, required=True)
    parser.add_argument("--aligned-rows", type=Path, required=True)
    parser.add_argument("--profiles", type=Path, required=True)
    parser.add_argument("--train-labels", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_phase_config(args.config, args.gate_calibration)
    aligned = pd.read_parquet(args.aligned_rows)
    f1_aligned = aligned.loc[
        aligned["fold_id"].astype(str).str.endswith("-F1")
    ].copy()
    profiles = pd.read_parquet(args.profiles)
    f1_profiles = profiles.loc[
        profiles["fold_id"].astype(str).str.endswith("-F1")
    ].copy()
    restricted = build_restricted_phase_labels(
        f1_aligned,
        pd.read_csv(args.train_labels),
    )
    actions = build_phase_action_labels(f1_profiles, restricted, config)
    restricted_path = (
        args.cycle_root
        / "evaluation_labels"
        / "restricted"
        / "phase_f1_labels.parquet"
    )
    action_path = (
        args.cycle_root
        / "training_labels"
        / "authorized"
        / "phase_f1_action_labels.parquet"
    )
    restricted_path.parent.mkdir(parents=True, exist_ok=True)
    action_path.parent.mkdir(parents=True, exist_ok=True)
    restricted.to_parquet(restricted_path, index=False)
    actions.to_parquet(action_path, index=False)
    unsigned = {
        "manifest_id": "PHASE_F1_ACTION_LABEL_ACCESS_V1",
        "training_stage_id": "F1",
        "granted_stage_ids": ["F1"],
        "restricted_label_sha256": file_sha256(restricted_path),
        "action_label_sha256": file_sha256(action_path),
        "action_minimum_gain": config.action_minimum_gain,
        "minimum_official_rows_per_day": (
            config.minimum_official_rows_per_day
        ),
    }
    payload = {
        **unsigned,
        "signature_hash": hashlib.sha256(
            canonical_json_bytes(unsigned)
        ).hexdigest(),
    }
    manifest_path = (
        args.cycle_root
        / "training_labels"
        / "authorized"
        / "phase_f1_label_access_manifest.json"
    )
    atomic_write_json(manifest_path, payload)
    print(
        json.dumps(
            {
                "restricted_rows": len(restricted),
                "action_days": len(actions),
                "eligible_action_days": int(
                    actions["status"].eq("ELIGIBLE").sum()
                ),
                "manifest": str(manifest_path),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
