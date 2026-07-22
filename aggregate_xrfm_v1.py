from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
import pandas as pd

from validation_gbdt_v2 import official_group_metrics
from xrfm_v1_contract import file_sha256


PRIMARY = "xrfm_bounded_l030_c008"
CANDIDATES = (
    "v3",
    "xrfm_standalone",
    "xrfm_unbounded_l030",
    PRIMARY,
    "xrfm_bounded_l030_c006",
)


def aggregate(evaluation_dirs: list[Path], output_dir: Path) -> dict:
    if len(evaluation_dirs) != 3:
        raise ValueError("G3 confirmation aggregation requires F1/F2/F3")
    frames = []
    summaries = []
    for directory in evaluation_dirs:
        summaries.append(
            json.loads((directory / "summary.json").read_text(encoding="utf-8"))
        )
        frames.append(pd.read_csv(directory / "evaluated_predictions.csv"))
    if {summary["target"] for summary in summaries} != {"kpx_group_3"}:
        raise ValueError("aggregate inputs must all be G3")
    if len({summary["fold_id"] for summary in summaries}) != 3:
        raise ValueError("aggregate inputs must cover three distinct folds")
    if len({json.dumps(summary["policy"], sort_keys=True) for summary in summaries}) != 1:
        raise ValueError("xRFM bounded policies differ across folds")
    combined = pd.concat(frames, ignore_index=True)
    if combined[["target", "fold_id", "forecast_kst_dtm"]].duplicated().any():
        raise ValueError("duplicate xRFM confirmation keys")

    fold_rows = []
    for fold_id, rows in combined.groupby("fold_id", sort=True):
        anchor = official_group_metrics(
            "kpx_group_3",
            rows["actual"].to_numpy(dtype=float),
            rows["v3"].to_numpy(dtype=float),
        )
        for candidate in CANDIDATES:
            metrics = official_group_metrics(
                "kpx_group_3",
                rows["actual"].to_numpy(dtype=float),
                rows[candidate].to_numpy(dtype=float),
            )
            fold_rows.append(
                {
                    "fold_id": fold_id,
                    "candidate": candidate,
                    **metrics,
                    "score_delta_vs_v3": metrics["official_score"]
                    - anchor["official_score"],
                    "ficr_delta_vs_v3": metrics["official_ficr"]
                    - anchor["official_ficr"],
                    "one_minus_nmae_delta_vs_v3": metrics[
                        "official_one_minus_nmae"
                    ]
                    - anchor["official_one_minus_nmae"],
                }
            )
    fold_metrics = pd.DataFrame(fold_rows)

    pooled_rows = []
    anchor = official_group_metrics(
        "kpx_group_3",
        combined["actual"].to_numpy(dtype=float),
        combined["v3"].to_numpy(dtype=float),
    )
    for candidate in CANDIDATES:
        metrics = official_group_metrics(
            "kpx_group_3",
            combined["actual"].to_numpy(dtype=float),
            combined[candidate].to_numpy(dtype=float),
        )
        pooled_rows.append(
            {
                "candidate": candidate,
                **metrics,
                "score_delta_vs_v3": metrics["official_score"]
                - anchor["official_score"],
                "ficr_delta_vs_v3": metrics["official_ficr"]
                - anchor["official_ficr"],
                "one_minus_nmae_delta_vs_v3": metrics[
                    "official_one_minus_nmae"
                ]
                - anchor["official_one_minus_nmae"],
            }
        )
    pooled_metrics = pd.DataFrame(pooled_rows)

    robust_rows = []
    for candidate, rows in fold_metrics.groupby("candidate", sort=False):
        scores = rows["official_score"].to_numpy(dtype=float)
        robust_rows.append(
            {
                "candidate": candidate,
                "mean_score": float(scores.mean()),
                "score_std": float(scores.std(ddof=0)),
                "robust_score": float(scores.mean() - 0.3 * scores.std(ddof=0)),
                "positive_fold_count": int((rows["score_delta_vs_v3"] > 0).sum()),
                "ficr_nonnegative_fold_count": int(
                    (rows["ficr_delta_vs_v3"] >= 0).sum()
                ),
                "minimum_score_delta": float(rows["score_delta_vs_v3"].min()),
                "minimum_ficr_delta": float(rows["ficr_delta_vs_v3"].min()),
            }
        )
    robust_metrics = pd.DataFrame(robust_rows)
    v3_robust = float(
        robust_metrics.loc[robust_metrics["candidate"].eq("v3"), "robust_score"].iloc[
            0
        ]
    )
    robust_metrics["robust_delta_vs_v3"] = robust_metrics["robust_score"] - v3_robust
    primary_pooled = pooled_metrics.loc[pooled_metrics["candidate"].eq(PRIMARY)].iloc[0]
    primary_robust = robust_metrics.loc[robust_metrics["candidate"].eq(PRIMARY)].iloc[0]
    confirmation_pass = all(summary["promotion_gate_pass"] for summary in summaries)
    summary = {
        "schema_version": 1,
        "analysis_type": "xrfm_v1_g3_three_fold_confirmation",
        "status": "CLOSED_NO_PROMOTION_NO_SUBMISSION",
        "created_at_utc": datetime.now(timezone.utc).strftime(
            "%Y-%m-%d %H:%M:%S UTC"
        ),
        "target": "kpx_group_3",
        "folds": sorted(summary["fold_id"] for summary in summaries),
        "rows": int(len(combined)),
        "primary_candidate": PRIMARY,
        "primary_pooled": primary_pooled.to_dict(),
        "primary_robust": primary_robust.to_dict(),
        "per_fold_frozen_gate": {
            summary["fold_id"]: bool(summary["promotion_gate_pass"])
            for summary in summaries
        },
        "confirmation_pass": confirmation_pass,
        "promotion_decision": "DO_NOT_PROMOTE",
        "reason": "G3-F2 and G3-F3 both fail the pre-existing score and FiCR protection gate",
        "fit_budget": {
            "successful_artifact_fits": 41,
            "discarded_completed_diagnostic_fits": 3,
            "total_completed_fits": 44,
            "hard_project_fit_limit": 96,
            "within_hard_budget": True,
        },
        "input_sha256": {
            str(directory): {
                "summary": file_sha256(directory / "summary.json"),
                "evaluated_predictions": file_sha256(
                    directory / "evaluated_predictions.csv"
                ),
            }
            for directory in evaluation_dirs
        },
        "submission_created": False,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    fold_metrics.to_csv(output_dir / "fold_metrics.csv", index=False)
    pooled_metrics.to_csv(output_dir / "pooled_metrics.csv", index=False)
    robust_metrics.to_csv(output_dir / "robust_metrics.csv", index=False)
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Aggregate xRFM G3 confirmation.")
    parser.add_argument("--evaluation-dir", type=Path, nargs=3, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    print(json.dumps(aggregate(args.evaluation_dir, args.output_dir), ensure_ascii=False))


__all__ = ["aggregate"]
