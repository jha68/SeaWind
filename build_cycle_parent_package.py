from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import pandas as pd

from seawind_portfolio.cycle_parent_package import (
    CycleParentPackageRequest,
    build_exact_parent_package,
)
from seawind_portfolio.hashing import file_sha256
from seawind_portfolio.protocols import expected_nested_keys


def _git_commit() -> str:
    completed = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip()


def build_cycle4_parent_package(
    *,
    cycle4_root: Path,
    output_root: Path,
    data_root: Path,
    cycle4_blueprint: Path,
) -> dict[str, object]:
    cycle4_root = Path(cycle4_root)
    policy_path = (
        cycle4_root
        / "registries"
        / "candidate_policies"
        / "P1_candidate_8dedee8bc34a.json"
    )
    blueprint = json.loads(
        Path(cycle4_blueprint).read_text(encoding="utf-8")
    )
    labels = pd.read_csv(
        Path(data_root) / "train" / "train_labels.csv",
        usecols=["kst_dtm", "kpx_group_1", "kpx_group_2", "kpx_group_3"],
    )
    expected = expected_nested_keys(labels)
    result = build_exact_parent_package(
        CycleParentPackageRequest(
            source_cycle_id="cycle_004",
            target_cycle_id="cycle_005",
            expected_policy_id="P1_candidate_8dedee8bc34a",
            nested_prediction_paths=tuple(
                cycle4_root
                / "predictions"
                / "sealed"
                / f"state_reliability_{stage}_logistic.parquet"
                for stage in ("f1", "f2", "f3")
            ),
            test_prediction_path=(
                cycle4_root / "full_refit" / "test_prediction.parquet"
            ),
            policy_path=policy_path,
            decision_path=(
                cycle4_root
                / "registries"
                / "decisions"
                / "cycle_004_stage4.json"
            ),
            full_refit_manifest_path=(
                cycle4_root / "full_refit" / "full_refit_manifest.json"
            ),
            full_refit_audit_path=(
                cycle4_root
                / "full_refit"
                / "full_refit_independent_audit.json"
            ),
            expected_oof_keys=expected,
            output_root=output_root,
            code_commit=_git_commit(),
            config_hash=file_sha256(policy_path),
            environment_lock_hash=str(blueprint["environment_lock_hash"]),
        )
    )
    return result.manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build the exact Cycle 4 policy package for Cycle 5."
    )
    parser.add_argument("--cycle4-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument(
        "--cycle4-blueprint",
        type=Path,
        default=Path("configs/portfolio_cycle4_blueprint.json"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = build_cycle4_parent_package(
        cycle4_root=args.cycle4_root,
        output_root=args.output_root,
        data_root=args.data_root,
        cycle4_blueprint=args.cycle4_blueprint,
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
