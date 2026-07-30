from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from seawind_portfolio.governed_close import verify_stage4_decision
from seawind_portfolio.hashing import file_sha256
from seawind_portfolio.jsonio import atomic_write_json
from seawind_portfolio.residual_contract import load_residual_adapter_config
from seawind_portfolio.state_reliability_contract import (
    load_state_reliability_config,
)
from seawind_portfolio.state_reliability_refit import (
    build_full_refit_labels,
    build_test_residual_state,
    run_locked_state_reliability_refit,
)
from seawind_portfolio.submissions import assert_submission_parity


KEY = ("protocol_id", "target", "fold_id", "forecast_kst_dtm")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Independently replay and audit Cycle 4 locked refit."
    )
    parser.add_argument("--cycle-root", type=Path, required=True)
    parser.add_argument("--stage4-decision", type=Path, required=True)
    parser.add_argument("--full-refit-manifest", type=Path, required=True)
    parser.add_argument("--reliability-config", type=Path, required=True)
    parser.add_argument("--residual-config", type=Path, required=True)
    parser.add_argument("--history-state", type=Path, required=True)
    parser.add_argument("--parent-oof", type=Path, required=True)
    parser.add_argument("--semantic-source", type=Path, required=True)
    parser.add_argument("--parent-test", type=Path, required=True)
    parser.add_argument("--capacity-config", type=Path, required=True)
    parser.add_argument("--test-prediction", type=Path, required=True)
    parser.add_argument("--submission", type=Path, required=True)
    parser.add_argument("--sample-submission", type=Path, required=True)
    parser.add_argument(
        "--cross-fitted-component",
        type=Path,
        action="append",
        required=True,
    )
    return parser.parse_args()


def _aligned_max_abs(
    expected: pd.DataFrame,
    replay: pd.DataFrame,
) -> float:
    left = expected.sort_values(list(KEY), kind="mergesort").reset_index(
        drop=True
    )
    right = replay.sort_values(list(KEY), kind="mergesort").reset_index(
        drop=True
    )
    if not left.loc[:, KEY].equals(right.loc[:, KEY]):
        raise ValueError("full-refit replay row keys differ")
    return float(
        np.max(
            np.abs(
                left["final_prediction"].to_numpy(dtype=np.float64)
                - right["final_prediction"].to_numpy(dtype=np.float64)
            )
        )
    )


def main() -> None:
    args = parse_args()
    decision = json.loads(args.stage4_decision.read_text(encoding="utf-8"))
    verify_stage4_decision(decision)
    manifest = json.loads(
        args.full_refit_manifest.read_text(encoding="utf-8")
    )
    if (
        manifest["source_decision_id"] != decision["decision_id"]
        or manifest["source_candidate_policy_id"]
        != decision["submission_roles"]["cycle_approved_policy_id"]
    ):
        raise ValueError("full-refit manifest lineage differs from decision")
    reliability_config = load_state_reliability_config(
        args.reliability_config
    )
    residual_config = load_residual_adapter_config(args.residual_config)
    capacities = json.loads(
        args.capacity_config.read_text(encoding="utf-8")
    )["target_capacity"]
    parent_oof = pd.read_csv(
        args.parent_oof,
        usecols=["target", "fold_id", "forecast_kst_dtm", "actual"],
    )
    labels = build_full_refit_labels(
        parent_oof,
        capacities,
        reliability_config.primary_target,
    )
    component = pd.concat(
        [pd.read_parquet(path) for path in args.cross_fitted_component],
        ignore_index=True,
    )
    test_state = build_test_residual_state(
        pd.read_csv(args.parent_test),
        pd.read_parquet(args.semantic_source),
        capacities,
        residual_config,
    )
    replay, reliability, diagnostics, _, _ = (
        run_locked_state_reliability_refit(
            history_state=pd.read_parquet(args.history_state),
            full_history_labels=labels,
            cross_fitted_base_component=component,
            test_state=test_state,
            residual_config=residual_config,
            reliability_config=reliability_config,
        )
    )
    replay = replay.merge(
        test_state.loc[:, [*KEY, "capacity"]],
        on=list(KEY),
        how="inner",
        validate="one_to_one",
    )
    expected = pd.read_parquet(args.test_prediction)
    max_abs = _aligned_max_abs(expected, replay)
    replay_tolerance = 1e-10
    identity = expected["target"].astype(str).isin(
        reliability_config.identity_targets
    )
    identity_max_abs = float(
        np.max(
            np.abs(
                expected.loc[identity, "final_prediction"].to_numpy(
                    dtype=np.float64
                )
                - expected.loc[identity, "anchor_prediction"].to_numpy(
                    dtype=np.float64
                )
            )
        )
    )
    submission = assert_submission_parity(
        args.test_prediction,
        args.submission,
        args.sample_submission,
    )
    passed = (
        max_abs <= replay_tolerance
        and identity_max_abs == 0.0
        and file_sha256(args.test_prediction)
        == manifest["test_prediction_file_sha256"]
        and file_sha256(args.submission)
        == submission.submission_csv_sha256
    )
    report = {
        "audit_id": "CYCLE_004_FULL_REFIT_INDEPENDENT_REPLAY_V1",
        "source_decision_id": decision["decision_id"],
        "source_decision_hash": decision["decision_hash"],
        "source_candidate_policy_id": manifest[
            "source_candidate_policy_id"
        ],
        "replay_mode": "TOLERANCE_REPLAY_SAME_FROZEN_ENVIRONMENT",
        "prediction_max_abs_difference": max_abs,
        "prediction_replay_tolerance": replay_tolerance,
        "identity_target_max_abs_difference": identity_max_abs,
        "replayed_reliability_mean": diagnostics["reliability_mean"],
        "replayed_reliability_rows": len(reliability),
        "test_prediction_file_sha256": file_sha256(args.test_prediction),
        "submission_manifest": asdict(submission),
        "leaderboard_evidence_used": False,
        "passed": passed,
    }
    if not passed:
        raise ValueError("Cycle 4 full-refit independent replay failed")
    atomic_write_json(
        args.cycle_root
        / "full_refit"
        / "full_refit_independent_audit.json",
        report,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
