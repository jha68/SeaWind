from __future__ import annotations

import json
import re
from pathlib import Path

from report_results import build_dashboard_html, hydrate_dashboard_analysis_report


ROOT = Path(__file__).resolve().parents[1]
RUN_PATH = ROOT / "reports/analysis_runs/xrfm_v1_review.json"
REPORT_PATH = ROOT / "reports/xrfm_v1_report_ko.md"


def load_run() -> dict:
    return json.loads(RUN_PATH.read_text(encoding="utf-8"))


def test_xrfm_dashboard_freezes_closeout_and_evidence() -> None:
    run = load_run()

    assert run["analysis_type"] == "xrfm_v1_frozen_bounded_confirmation"
    assert run["primary_contract"]["g1_candidate"] == "full_global_lpq"
    assert run["primary_contract"]["g3_candidate"] == "full_global_l2"
    assert run["primary_contract"]["prediction_mode"] == "full"
    assert run["decision"]["g3_f1_gate_passed"] is True
    assert run["decision"]["g3_confirmation_passed"] is False
    assert run["decision"]["submission_authorized"] is False
    assert run["submission"]["created"] is False
    assert run["model_evidence"]["pretrained_weights_used"] is False


def test_xrfm_dashboard_preserves_fold_results() -> None:
    run = load_run()
    results = {row["fold_id"]: row for row in run["results"]}

    assert results["G12-F1"]["bounded_delta_vs_v3"] == -0.004454379306333078
    assert results["G3-F1"]["bounded_delta_vs_v3"] == 0.001887548073482681
    assert results["G3-F2"]["gate_passed"] is False
    assert results["G3-F3"]["gate_passed"] is False


def test_xrfm_dashboard_renderer_and_markdown_binding() -> None:
    run = hydrate_dashboard_analysis_report(load_run(), REPORT_PATH.relative_to(ROOT))
    html = build_dashboard_html({"runs": [run]})
    match = re.search(
        r'<script id="dashboard-data" type="application/json">(.*?)</script>',
        html,
        flags=re.DOTALL,
    )

    assert match is not None
    payload = json.loads(match.group(1))
    assert payload["runs"][0]["run_id"] == "xrfm_v1_review"
    assert payload["runs"][0]["report_markdown_ko"] == REPORT_PATH.read_text(
        encoding="utf-8"
    )
    assert "modelFamily = run.analysis_type" in html
    assert "renderTabiclV1Pilot(run);" in html
