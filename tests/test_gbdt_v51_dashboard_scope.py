from __future__ import annotations

import json
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
REVIEW_PATH = REPORTS / "analysis_runs/gbdt_v51_phase2b_review.json"


def test_v51_review_is_bounded_and_metric_complete() -> None:
    review = json.loads(REVIEW_PATH.read_text())
    assert review["analysis_type"] == "gbdt_v51_phase2b_review"
    assert review["official_metric_disagreement"]["catalog_rows"] == 18
    assert review["official_metric_disagreement"]["action_cohort_rows"] == 7
    assert review["run_budget"]["forecast_training_runs"] == 0
    assert review["phase3_authorized_slots"] <= 3
    assert len(review["parent_v5_freeze_sha256"]) == 64
    assert len(review["high_wind_actionability"]) == 3
    assert len(review["nested_policy_evidence"]) == 24
    assert all(re.fullmatch(r"20\d{2}-(0[1-9]|1[0-2])", row["year_month"])
               for row in review["official_peak_catalog"])


def test_v51_dashboard_renderer_exposes_decision_and_controls() -> None:
    source = (ROOT / "report_results.py").read_text()
    required = [
        "renderGbdtV51Phase2BReview",
        "공식 지표 Peak 불일치",
        "Phase 3 Slot",
        "Forecast 학습",
        "Parent V5 Freeze",
        "Candidate vs controls",
        "Action cohort guard",
        "Official peak catalog",
        "Source artifacts",
    ]
    for value in required:
        assert value in source


def test_v51_review_is_selectable_and_dashboard_stays_under_limit() -> None:
    manifest = json.loads((REPORTS / "results_manifest.json").read_text())
    run = next(item for item in manifest["runs"] if item.get("run_id") == "gbdt_v51_phase2b_review")
    assert run["analysis_type"] == "gbdt_v51_phase2b_review"
    assert run["report_ko_path"] == "reports/gbdt_v51_phase2b_report_ko.md"
    assert (REPORTS / "dashboard.html").stat().st_size < 4_000_000
    assert (REPORTS / "results_manifest.json").stat().st_size < 4_000_000
