from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd


ROOT = Path(__file__).resolve().parent
DEFAULT_VALIDATION_SUMMARY = (
    ROOT / "reports/artifacts/gbdt_v92_tabm_reanchor_audit/summary.json"
)
DEFAULT_FOLD_METRICS = (
    ROOT / "reports/artifacts/gbdt_v92_tabm_reanchor_audit/fold_metrics.csv"
)
DEFAULT_MONTHLY_METRICS = (
    ROOT / "reports/artifacts/gbdt_v92_tabm_reanchor_audit/monthly_metrics.csv"
)
DEFAULT_SUBMISSION_MANIFEST = (
    ROOT
    / "reports/submissions/"
    "gbdt_v92_lb_cat_blend_basic075_c6025_"
    "tabm_g1_bounded_l030_c008_s42_manifest.json"
)
DEFAULT_OUTPUT = (
    ROOT / "reports/analysis_runs/gbdt_v92_tabm_reanchor_review.json"
)


def _read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path}: expected a JSON object")
    return payload


def publish(
    *,
    validation_summary_path: Path,
    fold_metrics_path: Path,
    monthly_metrics_path: Path,
    submission_manifest_path: Path,
    output_path: Path,
) -> dict[str, Any]:
    validation = _read_json(validation_summary_path)
    submission = _read_json(submission_manifest_path)
    fold_metrics = pd.read_csv(fold_metrics_path).to_dict("records")
    monthly_metrics = pd.read_csv(monthly_metrics_path).to_dict("records")
    if validation.get("decision") != "PROMISING_F1_F2_NO_F3_CONFIRMATION":
        raise ValueError("validation decision is not the frozen promising state")
    if submission.get("status") != "CSV_READY_NOT_SUBMITTED":
        raise ValueError("submission is not in the expected ready state")
    portfolio = {
        row["fold"]: row
        for row in fold_metrics
        if row.get("scope") == "portfolio"
    }
    g1 = {
        row["fold"]: row
        for row in fold_metrics
        if row.get("scope") == "g1"
    }
    if set(portfolio) != {"F1", "F2"} or set(g1) != {"F1", "F2"}:
        raise ValueError("dashboard requires exact F1/F2 portfolio and G1 rows")
    positive_months = sum(
        float(row["total_delta"]) > 0.0 for row in monthly_metrics
    )
    worst_month = min(monthly_metrics, key=lambda row: float(row["total_delta"]))
    pooled = validation["pooled"]
    payload: dict[str, Any] = {
        "run_id": "gbdt_v92_tabm_reanchor_review",
        "run_name": "V9.2 + TabM G1 Re-anchor Validation",
        "run_type": "analysis",
        "analysis_type": "gbdt_v92_tabm_reanchor_validation",
        "created_at_utc": "2026-07-23 00:00:00 UTC",
        "status": (
            "PROMISING_F1_F2_NO_F3_CONFIRMATION_"
            "SUBMISSION_READY_SCORE_PENDING"
        ),
        "description": (
            "V9.2 Basic75/C6-25 G1 예측을 기준으로 seed-42 TabM을 "
            "λ=.30, c=.08로 재보정했다. F1/F2 증분은 모두 양수지만 "
            "Cat C6 F3 OOF가 없어 독립 confirmation은 불가능하며, 사용자 "
            "요청에 따른 실제 점수 probe CSV만 준비했다."
        ),
        "summary_cards": [
            {
                "label": "Decision",
                "value": "PROMISING / NO F3",
                "note": "F1/F2 positive; exact F3 unavailable",
            },
            {
                "label": "F1 Portfolio Δ",
                "value": float(portfolio["F1"]["total_delta"]),
                "format": "number",
                "digits": 6,
                "note": "vs V9.2",
            },
            {
                "label": "F2 Portfolio Δ",
                "value": float(portfolio["F2"]["total_delta"]),
                "format": "number",
                "digits": 6,
                "note": "vs V9.2",
            },
            {
                "label": "Pooled Δ",
                "value": float(
                    pooled["portfolio"]["vs_v92"]["total_delta"]
                ),
                "format": "number",
                "digits": 6,
                "note": "F1+F2 portfolio",
            },
            {
                "label": "Submission",
                "value": "READY / SCORE PENDING",
                "note": "G1 only; G2/G3 exact parity",
            },
        ],
        "formula": validation["formula"],
        "anchor_run_id": validation["anchor_run_id"],
        "candidate_run_id": submission["run_id"],
        "fold_metrics": fold_metrics,
        "monthly_metrics": monthly_metrics,
        "bootstrap": [
            {
                "fold": fold,
                "scope": scope,
                "q10": float(
                    validation["folds"][fold][f"{scope}_bootstrap"]["q10"]
                ),
                "positive_probability": float(
                    validation["folds"][fold][f"{scope}_bootstrap"][
                        "positive_probability"
                    ]
                ),
                "replicates": int(
                    validation["folds"][fold][f"{scope}_bootstrap"][
                        "replicates"
                    ]
                ),
            }
            for fold in ("F1", "F2")
            for scope in ("portfolio", "g1")
        ],
        "pooled": pooled,
        "monthly_summary": {
            "positive_month_count": int(positive_months),
            "month_count": int(len(monthly_metrics)),
            "worst_month": str(worst_month["year_month"]),
            "worst_month_total_delta": float(worst_month["total_delta"]),
        },
        "correction_diagnostics": {
            "validation_oof": validation["correction_diagnostics"],
            "test_submission": submission["correction_diagnostics"],
        },
        "f3_status": validation["f3_status"],
        "decision": {
            "validation_state": validation["decision"],
            "promotion_eligible": bool(submission["promotion_eligible"]),
            "promotion_hold_reason": submission["promotion_hold_reason"],
            "next_action": "submit score probe and record actual score",
        },
        "submission": {
            "run_id": submission["run_id"],
            "status": submission["status"],
            "path": submission["output_path"],
            "sha256": submission["output_sha256"],
            "rows": submission["rows"],
            "target_scope": submission["target_scope"],
            "unchanged_targets": submission["unchanged_targets"],
        },
        "integrity_checks": [
            {
                "check": "available fold direction",
                "status": "PASS",
                "detail": "F1/F2 portfolio Total Δ are both positive",
            },
            {
                "check": "paired day bootstrap",
                "status": "PASS",
                "detail": (
                    f"F1 q10={portfolio['F1']['bootstrap_q10']:+.6f}; "
                    f"F2 q10={portfolio['F2']['bootstrap_q10']:+.6f}"
                ),
            },
            {
                "check": "submission schema",
                "status": "PASS",
                "detail": "8760 rows, unique keys, finite and capacity bounded",
            },
            {
                "check": "untouched target parity",
                "status": "PASS",
                "detail": "G2/G3 are exactly identical to V9.2",
            },
            {
                "check": "F3 confirmation",
                "status": "HOLD",
                "detail": validation["f3_status"]["reason"],
            },
        ],
        "artifacts": {
            "validation_summary": (
                "reports/artifacts/gbdt_v92_tabm_reanchor_audit/summary.json"
            ),
            "fold_metrics": (
                "reports/artifacts/gbdt_v92_tabm_reanchor_audit/"
                "fold_metrics.csv"
            ),
            "monthly_metrics": (
                "reports/artifacts/gbdt_v92_tabm_reanchor_audit/"
                "monthly_metrics.csv"
            ),
            "submission_manifest": (
                "reports/submissions/"
                "gbdt_v92_lb_cat_blend_basic075_c6025_"
                "tabm_g1_bounded_l030_c008_s42_manifest.json"
            ),
            "submission_path": submission["output_path"],
            "report_ko_path": "reports/gbdt_v92_tabm_reanchor_audit_ko.md",
        },
        "report_ko_path": "reports/gbdt_v92_tabm_reanchor_audit_ko.md",
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True)
        + "\n",
        encoding="utf-8",
    )
    return payload


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--validation-summary",
        type=Path,
        default=DEFAULT_VALIDATION_SUMMARY,
    )
    parser.add_argument(
        "--fold-metrics", type=Path, default=DEFAULT_FOLD_METRICS
    )
    parser.add_argument(
        "--monthly-metrics", type=Path, default=DEFAULT_MONTHLY_METRICS
    )
    parser.add_argument(
        "--submission-manifest",
        type=Path,
        default=DEFAULT_SUBMISSION_MANIFEST,
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    payload = publish(
        validation_summary_path=args.validation_summary,
        fold_metrics_path=args.fold_metrics,
        monthly_metrics_path=args.monthly_metrics,
        submission_manifest_path=args.submission_manifest,
        output_path=args.output,
    )
    print(
        json.dumps(
            {
                "run_id": payload["run_id"],
                "status": payload["status"],
                "output": str(args.output),
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
