from __future__ import annotations

import json
import re
from pathlib import Path

from report_results import build_dashboard_html, hydrate_dashboard_analysis_report


ROOT = Path(__file__).resolve().parents[1]
RUN_PATH = ROOT / "reports/analysis_runs/tabicl_v1_pilot.json"
REPORT_PATH = ROOT / "reports/tabicl_v1_pilot_report_ko.md"


def load_run() -> dict[str, object]:
    return json.loads(RUN_PATH.read_text(encoding="utf-8"))


def test_tabicl_dashboard_source_freezes_primary_shadow_and_closeout() -> None:
    run = load_run()

    assert run["analysis_type"] == "tabicl_v1_frozen_bounded_evaluation"
    assert run["primary_contract"]["feature_family"] == "tabicl_compact_v1"
    assert run["primary_contract"]["feature_count"] == 126
    assert run["primary_contract"]["offload_mode"] == "gpu"
    assert run["decision"]["primary_candidate_id"] == (
        "tabicl_mean_bounded_l030_c008"
    )
    assert run["decision"]["terminal_state"] == (
        "CLOSED_NO_PROMOTION_NO_SUBMISSION"
    )
    assert run["decision"]["submission_authorized"] is False
    assert run["shadow_full"]["feature_role"] == "diagnostic_only"
    assert run["shadow_full"]["pilot_n_estimators_8_executed"] is False
    assert run["submission"]["created"] is False
    assert run["artifacts"]["submission_path"] is None


def test_tabicl_dashboard_metrics_preserve_primary_results_and_resource_role() -> None:
    run = load_run()
    bounded = {
        row["fold_id"]: row
        for row in run["candidate_metrics"]
        if row["candidate"] == "tabicl_mean_bounded_l030_c008"
    }
    resources = {row["stage"] + ":" + row["label"]: row for row in run["resource_metrics"]}

    assert bounded["G12-F1"]["score_delta_vs_v3"] == -0.0069572440046041795
    assert bounded["G3-F1"]["score_delta_vs_v3"] == -0.0018463114232095679
    assert all(row["n_estimators"] == 8 for row in bounded.values())
    full_scale = resources["scale:G1 full shadow scale"]
    assert full_scale["feature_role"] == "diagnostic_only"
    assert full_scale["n_estimators"] == 1
    assert full_scale["feature_count"] == 1315
    assert full_scale["cuda_peak_reserved_bytes"] == 66171437056


def test_tabicl_dashboard_renderer_and_markdown_binding() -> None:
    run = hydrate_dashboard_analysis_report(load_run(), REPORT_PATH.relative_to(ROOT))
    html = build_dashboard_html({"runs": [run]})
    match = re.search(
        r'<script id="dashboard-data" type="application/json">(.*?)</script>',
        html,
        flags=re.DOTALL,
    )

    assert match is not None
    payload = json.loads(match.group(1))
    assert payload["runs"][0]["run_id"] == "tabicl_v1_pilot"
    assert payload["runs"][0]["report_markdown_ko"] == REPORT_PATH.read_text(
        encoding="utf-8"
    )
    assert "function renderTabiclV1Pilot(run)" in html
    assert "renderTabiclV1Pilot(run);" in html
    assert "Primary Bounded Delta" in html
    assert "Peak GPU Reserved Memory" in html
    assert "Correction·FiCR 진단" in html
