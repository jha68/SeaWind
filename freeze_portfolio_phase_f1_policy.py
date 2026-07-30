from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from seawind_portfolio.hashing import file_sha256
from seawind_portfolio.jsonio import atomic_write_json
from seawind_portfolio.phase_policy import build_phase_f1_selection_contract


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Freeze the F1-selected phase target scope before F2."
    )
    parser.add_argument("--cycle-root", type=Path, required=True)
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--phase-config", type=Path, required=True)
    parser.add_argument("--feature-manifest", type=Path, required=True)
    parser.add_argument("--parent-policy-id", required=True)
    parser.add_argument("--parent-policy-hash", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metrics = json.loads(args.metrics.read_text(encoding="utf-8"))
    feature_manifest = json.loads(
        args.feature_manifest.read_text(encoding="utf-8")
    )
    contract = build_phase_f1_selection_contract(
        metrics,
        cycle_id="cycle_001",
        parent_policy_id=args.parent_policy_id,
        parent_policy_hash=args.parent_policy_hash,
        config_hash=file_sha256(args.phase_config),
        feature_schema_hash=str(feature_manifest["feature_schema_hash"]),
        source_metrics_hash=file_sha256(args.metrics),
    )
    output = (
        args.cycle_root
        / "phase"
        / "contracts"
        / "phase_f1_selection_contract.json"
    )
    atomic_write_json(output, asdict(contract))
    print(json.dumps(asdict(contract), indent=2))


if __name__ == "__main__":
    main()
