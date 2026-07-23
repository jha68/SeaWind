from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RUN_PATH = (
    ROOT / "reports/analysis_runs/gbdt_v92_tabm_reanchor_review.json"
)
SUMMARY_PATH = (
    ROOT / "reports/artifacts/gbdt_v92_tabm_reanchor_audit/summary.json"
)
FOLD_PATH = (
    ROOT / "reports/artifacts/gbdt_v92_tabm_reanchor_audit/fold_metrics.csv"
)
SUBMISSION_MANIFEST = (
    ROOT
    / "reports/submissions/"
    "gbdt_v92_lb_cat_blend_basic075_c6025_"
    "tabm_g1_bounded_l030_c008_s42_manifest.json"
)


def test_dashboard_payload_matches_frozen_validation_and_submission() -> None:
    run = json.loads(RUN_PATH.read_text(encoding="utf-8"))
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    submission = json.loads(SUBMISSION_MANIFEST.read_text(encoding="utf-8"))
    canonical = pd.read_csv(FOLD_PATH).sort_values(["fold", "scope"])
    embedded = pd.DataFrame(run["fold_metrics"]).sort_values(["fold", "scope"])

    assert run["analysis_type"] == "gbdt_v92_tabm_reanchor_validation"
    assert run["decision"]["promotion_eligible"] is False
    assert run["decision"]["validation_state"] == summary["decision"]
    assert run["submission"]["sha256"] == submission["output_sha256"]
    assert run["submission"]["status"] == "CSV_READY_NOT_SUBMITTED"
    assert run["monthly_summary"]["positive_month_count"] == 10
    pd.testing.assert_frame_equal(
        embedded.loc[:, canonical.columns].reset_index(drop=True),
        canonical.reset_index(drop=True),
        check_exact=False,
        rtol=1e-14,
        atol=1e-14,
    )


def test_dashboard_payload_keeps_f3_hold_and_bootstrap_evidence() -> None:
    run = json.loads(RUN_PATH.read_text(encoding="utf-8"))
    portfolio = {
        (row["fold"], row["scope"]): row for row in run["fold_metrics"]
    }

    assert run["f3_status"]["fold"] == "F3"
    assert "never generated" in run["f3_status"]["reason"]
    assert portfolio[("F1", "portfolio")]["total_delta"] > 0.0
    assert portfolio[("F2", "portfolio")]["total_delta"] > 0.0
    assert portfolio[("F1", "portfolio")]["bootstrap_q10"] > 0.0
    assert portfolio[("F2", "portfolio")]["bootstrap_q10"] > 0.0
