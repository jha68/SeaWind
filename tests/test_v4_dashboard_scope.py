from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"


def test_phase4_source_declares_dashboard_metrics_and_ready_queue() -> None:
    run = json.loads(
        (REPORTS / "analysis_runs/gbdt_v4_phase4_confirmatory.json").read_text()
    )

    assert run["analysis_type"] == "gbdt_v4_phase4_confirmatory"
    assert run["candidate_count"] == 3
    assert run["submit_ready_count"] == 1
    assert [row["run_id"] for row in run["submit_queue"]] == [
        "gbdt_v4_confirm_g1_lgb_b010"
    ]


def test_dashboard_renderer_has_phase4_specific_view() -> None:
    source = (ROOT / "report_results.py").read_text()

    assert "function renderGbdtV4Phase4Confirmatory(run)" in source
    assert "run.analysis_type === 'gbdt_v4_phase4_confirmatory'" in source
    assert "Phase 4 Submit-ready" in source


def test_dashboard_manifest_and_html_include_phase4_analysis() -> None:
    manifest = json.loads((REPORTS / "results_manifest.json").read_text())
    runs = {run["run_id"]: run for run in manifest["runs"]}
    html = (REPORTS / "dashboard.html").read_text()

    assert runs["gbdt_v4_phase4_confirmatory"]["submit_ready_count"] == 1
    assert '"run_id": "gbdt_v4_phase4_confirmatory"' in html
    assert '"submit_readiness": "READY"' in html


def test_phase5_gate_publishes_neutral_actual_as_v3_retained() -> None:
    gate = json.loads(
        (REPORTS / "analysis_runs/gbdt_v4_phase5_gate.json").read_text()
    )
    manifest = json.loads((REPORTS / "results_manifest.json").read_text())
    runs = {run["run_id"]: run for run in manifest["runs"]}
    source = (ROOT / "report_results.py").read_text()
    html = (REPORTS / "dashboard.html").read_text()

    assert gate["phase5_status"] == "V3_RETAINED"
    assert gate["active_ensemble_weight_search"] is False
    assert gate["final_submission_path"] is None
    assert gate["candidates"][0]["actual_status"] == "STOP_REFINEMENT"
    assert runs["gbdt_v4_phase5_gate"]["phase5_status"] == "V3_RETAINED"
    assert "function renderGbdtV4Phase5Gate(run)" in source
    assert "run.analysis_type === 'gbdt_v4_phase5_gate'" in source
    assert '"run_id": "gbdt_v4_phase5_gate"' in html
    assert '"actual_status": "STOP_REFINEMENT"' in html
