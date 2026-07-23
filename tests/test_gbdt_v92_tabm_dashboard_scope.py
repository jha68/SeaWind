from __future__ import annotations

import json
import re
from pathlib import Path

from report_results import (
    V92_TABM_REPORT_PATH,
    build_dashboard_html,
    hydrate_dashboard_analysis_report,
)


ROOT = Path(__file__).resolve().parents[1]
RUN_PATH = (
    ROOT / "reports/analysis_runs/gbdt_v92_tabm_reanchor_review.json"
)
SUMMARY_PATH = (
    ROOT / "reports/artifacts/gbdt_v92_tabm_reanchor_audit/summary.json"
)
MANIFEST_PATH = (
    ROOT
    / "reports/submissions/"
    "gbdt_v92_lb_cat_blend_basic075_c6025_"
    "tabm_g1_bounded_l030_c008_s42_manifest.json"
)


def _run() -> dict[str, object]:
    return json.loads(RUN_PATH.read_text(encoding="utf-8"))


def test_v92_tabm_dashboard_payload_matches_bounded_sources() -> None:
    run = _run()
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    portfolio = {
        row["fold"]: row
        for row in run["fold_metrics"]
        if row["scope"] == "portfolio"
    }

    assert run["analysis_type"] == "gbdt_v92_tabm_reanchor_validation"
    assert run["decision"]["validation_state"] == summary["decision"]
    assert run["decision"]["promotion_eligible"] is False
    assert run["submission"]["sha256"] == manifest["output_sha256"]
    assert portfolio["F1"]["total_delta"] > 0.0
    assert portfolio["F2"]["total_delta"] > 0.0
    assert portfolio["F1"]["bootstrap_q10"] > 0.0
    assert portfolio["F2"]["bootstrap_q10"] > 0.0


def test_v92_tabm_dashboard_renderer_and_markdown_binding() -> None:
    run = hydrate_dashboard_analysis_report(
        _run(), V92_TABM_REPORT_PATH
    )
    html = build_dashboard_html({"runs": [run]})
    match = re.search(
        r'<script id="dashboard-data" type="application/json">(.*?)</script>',
        html,
        flags=re.DOTALL,
    )

    assert match is not None
    payload = json.loads(match.group(1))
    assert payload["runs"][0]["run_id"] == (
        "gbdt_v92_tabm_reanchor_review"
    )
    assert payload["runs"][0]["report_markdown_ko"] == (
        V92_TABM_REPORT_PATH.read_text(encoding="utf-8")
    )
    assert "function renderV92TabmReanchor(run)" in html
    assert "renderV92TabmReanchor(run);" in html
    assert "V9.2 대비 Portfolio Δ" in html
    assert "G1 월별 안정성" in html
