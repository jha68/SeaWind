from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from seawind_portfolio.calibration import (
    HistoricalEvidence,
    HistoricalRoleEvidence,
    calibrate_experimental_thresholds,
)
from seawind_portfolio.hashing import file_sha256
from seawind_portfolio.jsonio import atomic_write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Calibrate portfolio gates from historical-only evidence."
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--history-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    roles: list[HistoricalRoleEvidence] = []
    matrix_rows: list[dict[str, object]] = []
    source_hashes: dict[str, str] = {}
    for role_id in config["historical_roles"]:
        path = args.history_root / f"{role_id}.json"
        if not path.exists():
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        deltas = tuple(float(value) for value in payload["deltas"])
        roles.append(HistoricalRoleEvidence(role_id, deltas))
        source_hashes[role_id] = file_sha256(path)
        matrix_rows.extend(
            {"role_id": role_id, "delta": delta} for delta in deltas
        )
    bootstrap_path = args.history_root / "paired_bootstrap.json"
    if not bootstrap_path.exists():
        raise FileNotFoundError("paired_bootstrap.json is required for calibration")
    bootstrap = tuple(
        float(value)
        for value in json.loads(
            bootstrap_path.read_text(encoding="utf-8")
        )["deltas"]
    )
    source_hashes["paired_bootstrap"] = file_sha256(bootstrap_path)
    calibration = calibrate_experimental_thresholds(
        HistoricalEvidence(tuple(roles), bootstrap)
    )
    args.output_root.mkdir(parents=True, exist_ok=True)
    atomic_write_json(
        args.output_root / "gate_calibration.json",
        {
            **asdict(calibration),
            "calibration_id": config["calibration_id"],
            "source_hashes": source_hashes,
            "sealed": True,
            "phase_action_contract": config["phase_action_contract"],
        },
    )
    pd.DataFrame(matrix_rows).to_parquet(
        args.output_root / "historical_replay_matrix.parquet",
        index=False,
    )
    atomic_write_json(
        args.output_root / "calibration_audit.json",
        {
            "calibration_id": config["calibration_id"],
            "new_tier1_results_used": False,
            "source_role_count": len(roles),
            "bootstrap_sample_count": len(bootstrap),
            "sealed": True,
        },
    )


if __name__ == "__main__":
    main()
