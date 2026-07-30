from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from seawind_portfolio.governed_close import verify_stage4_decision
from seawind_portfolio.jsonio import atomic_write_json
from seawind_portfolio.submissions import assert_submission_parity


def build_submission_frame(
    sample_submission: pd.DataFrame,
    test_prediction: pd.DataFrame,
) -> pd.DataFrame:
    sample = sample_submission.copy()
    prediction = test_prediction.copy()
    sample["forecast_kst_dtm"] = pd.to_datetime(
        sample["forecast_kst_dtm"], errors="raise"
    )
    prediction["forecast_kst_dtm"] = pd.to_datetime(
        prediction["forecast_kst_dtm"], errors="raise"
    ).dt.tz_localize(None)
    if prediction.duplicated(["forecast_kst_dtm", "target"]).any():
        raise ValueError("test prediction contains duplicate submission keys")
    target_columns = [
        column
        for column in sample.columns
        if column not in {"forecast_id", "forecast_kst_dtm"}
    ]
    wide = prediction.pivot(
        index="forecast_kst_dtm",
        columns="target",
        values="final_prediction",
    )
    missing_targets = sorted(set(target_columns) - set(wide.columns))
    if missing_targets:
        raise ValueError(f"test prediction misses targets: {missing_targets}")
    values = wide.reindex(sample["forecast_kst_dtm"]).loc[:, target_columns]
    if values.isna().any().any():
        raise ValueError("test prediction misses sample submission timestamps")
    output = sample.copy()
    numeric = values.to_numpy(dtype=float)
    for index, column in enumerate(target_columns):
        output[column] = numeric[:, index]
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build one role-authorized portfolio submission."
    )
    parser.add_argument("--cycle-root", type=Path, required=True)
    parser.add_argument("--stage4-decision", type=Path, required=True)
    parser.add_argument("--test-prediction", type=Path, required=True)
    parser.add_argument("--sample-submission", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    decision = json.loads(args.stage4_decision.read_text(encoding="utf-8"))
    verify_stage4_decision(decision)
    approved = decision["submission_roles"].get("cycle_approved_policy_id")
    if approved is None:
        raise PermissionError("Stage 4 did not authorize a Cycle-approved CSV")
    output = build_submission_frame(
        pd.read_csv(args.sample_submission),
        pd.read_parquet(args.test_prediction),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(f"submission already exists: {args.output}")
    output.to_csv(args.output, index=False)
    manifest = assert_submission_parity(
        args.test_prediction,
        args.output,
        args.sample_submission,
    )
    manifest_path = (
        args.cycle_root / "submissions" / "cycle_approved_manifest.json"
    )
    atomic_write_json(
        manifest_path,
        {
            **asdict(manifest),
            "candidate_policy_id": approved,
            "source_decision_id": decision["decision_id"],
            "source_decision_hash": decision["decision_hash"],
            "submission_role": "CYCLE_APPROVED",
            "leaderboard_score": None,
            "score_source": None,
        },
    )
    print(json.dumps(asdict(manifest), indent=2))


if __name__ == "__main__":
    main()
