from __future__ import annotations

import argparse
import json
from pathlib import Path

from initialize_portfolio_cycle import (
    CycleInitialization,
    initialize_cycle,
)
from seawind_portfolio.hashing import file_sha256


def _verify_previous_cycle(
    blueprint: Path,
    previous_cycle_close: Path,
) -> dict[str, object]:
    config = json.loads(Path(blueprint).read_text(encoding="utf-8"))
    close = json.loads(
        Path(previous_cycle_close).read_text(encoding="utf-8")
    )
    if close.get("status") != "CLOSED":
        raise ValueError("previous cycle is not closed")
    if close.get("cycle_id") != config.get("source_previous_cycle_id"):
        raise ValueError("previous cycle ID does not match Cycle 2 contract")
    if (
        close.get("cycle_close_hash")
        != config.get("source_previous_cycle_close_hash")
    ):
        raise ValueError("previous cycle close hash does not match contract")
    if (
        close.get("source_stage4_decision_hash")
        != config.get("source_previous_stage4_decision_hash")
    ):
        raise ValueError("previous Stage 4 decision hash does not match contract")
    if (
        close.get("applied_next_parent_policy_id")
        != config.get("source_parent_policy_id")
    ):
        raise ValueError("Cycle 2 source parent was not applied at closeout")
    if len(config.get("eligible_hypothesis_ids", ())) != 1:
        raise ValueError("Cycle 2 must open exactly one eligible hypothesis")
    return config


def initialize_cycle2(
    *,
    blueprint: Path,
    gate_calibration: Path,
    previous_cycle_close: Path,
    output_root: Path,
    data_root: Path,
    local_artifact_root: Path,
) -> CycleInitialization:
    config = _verify_previous_cycle(blueprint, previous_cycle_close)
    root = Path(local_artifact_root)
    contract_path = root / str(config["hypothesis_contract_path"])
    source_manifest = root / str(config["semantic_source_manifest_path"])
    if file_sha256(contract_path) != config["hypothesis_contract_hash"]:
        raise ValueError("residual hypothesis contract hash mismatch")
    if file_sha256(source_manifest) != config["semantic_source_manifest_hash"]:
        raise ValueError("semantic source manifest hash mismatch")
    return initialize_cycle(
        blueprint,
        gate_calibration,
        output_root=output_root,
        data_root=data_root,
        local_artifact_root=local_artifact_root,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Initialize the inherited-parent Cycle 2 experiment."
    )
    parser.add_argument("--blueprint", type=Path, required=True)
    parser.add_argument("--gate-calibration", type=Path, required=True)
    parser.add_argument("--previous-cycle-close", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--local-artifact-root", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    initialized = initialize_cycle2(
        blueprint=args.blueprint,
        gate_calibration=args.gate_calibration,
        previous_cycle_close=args.previous_cycle_close,
        output_root=args.output_root,
        data_root=args.data_root,
        local_artifact_root=args.local_artifact_root,
    )
    print(json.dumps({"cycle_id": initialized.cycle.cycle_id}, indent=2))


if __name__ == "__main__":
    main()
