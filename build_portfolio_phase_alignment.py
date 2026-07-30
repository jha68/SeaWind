from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from seawind_portfolio.hashing import file_sha256
from seawind_portfolio.jsonio import atomic_write_json
from seawind_portfolio.phase_alignment import align_phase_rows
from seawind_portfolio.phase_contract import load_phase_config


def _read_frame(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Align label-free frozen-parent and GEFS phase rows."
    )
    parser.add_argument("--parent-oof", type=Path, required=True)
    parser.add_argument("--gefs-source", type=Path, required=True)
    parser.add_argument("--phase-config", type=Path, required=True)
    parser.add_argument("--gate-calibration", type=Path, required=True)
    parser.add_argument("--capacity-config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    phase = load_phase_config(args.phase_config, args.gate_calibration)
    capacity = json.loads(args.capacity_config.read_text(encoding="utf-8"))
    capacities = capacity["target_capacity"]
    aligned = align_phase_rows(
        _read_frame(args.parent_oof),
        _read_frame(args.gefs_source),
        gefs_columns=phase.gefs_columns,
        capacities=capacities,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    aligned.to_parquet(args.output, index=False)
    manifest = {
        "lineage_id": phase.lineage_id,
        "parent_policy_hash": phase.parent_policy_hash,
        "row_count": int(len(aligned)),
        "contains_labels": False,
        "parent_oof_sha256": file_sha256(args.parent_oof),
        "gefs_source_sha256": file_sha256(args.gefs_source),
        "capacity_config_sha256": file_sha256(args.capacity_config),
        "aligned_file_sha256": file_sha256(args.output),
        "sealed": True,
    }
    atomic_write_json(args.manifest, manifest)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
