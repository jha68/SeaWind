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


def test_v3_prediction_run_publishes_dashboard_chart_profiles() -> None:
    run = json.loads(
        (REPORTS / "runs/gbdt_weighted_ensemble_v3.json").read_text()
    )

    assert len(run["monthly"]) >= 12
    assert len(run["hourly"]) == 24
    assert run["validation_deviation"]["available"] is True
    assert run["validation_deviation"]["monthly"]
    assert len(run["validation_deviation"]["hourly"]) == 24


def test_dashboard_publishes_terminal_v4_core_closeout() -> None:
    closeout = json.loads(
        (REPORTS / "analysis_runs/gbdt_v4_core_closeout.json").read_text()
    )
    manifest = json.loads((REPORTS / "results_manifest.json").read_text())
    runs = {run["run_id"]: run for run in manifest["runs"]}
    source = (ROOT / "report_results.py").read_text()
    html = (REPORTS / "dashboard.html").read_text()

    assert closeout["core_status"] == "COMPLETE"
    assert closeout["promotion_decision"] == "RETAIN_V3"
    assert closeout["composition_check_status"] == "SKIPPED_NO_PROMOTED_COMPONENT"
    assert closeout["v4_prediction_status"] == "NOT_CREATED_BY_GATE"
    assert closeout["final_submission_path"] is None
    assert runs["gbdt_v4_core_closeout"]["core_status"] == "COMPLETE"
    assert "function renderGbdtV4CoreCloseout(run)" in source
    assert "run.analysis_type === 'gbdt_v4_core_closeout'" in source
    assert '"run_id": "gbdt_v4_core_closeout"' in html
    assert '"promotion_decision": "RETAIN_V3"' in html


def test_monthly_residual_diagnostics_real_artifact_is_complete() -> None:
    run = json.loads(
        (
            REPORTS
            / "analysis_runs/gbdt_monthly_residual_diagnostics_v4.json"
        ).read_text()
    )
    assert run["data_quality"]["compatible_run_count"] == 60
    assert run["data_quality"]["canonical_oof_rows"] == 48265
    assert run["data_quality"]["pooled_source_rows"] == 2895900
    assert run["data_quality"]["excluded_run_count"] == 0
    assert run["context_audit"]["stopped"]["available"] is True
    assert run["context_audit"]["weather"]["available"] is True
    assert {row["target"] for row in run["consensus_peak"]} == {
        "kpx_group_1",
        "kpx_group_2",
        "kpx_group_3",
    }
    assert {
        (row["target"], row["scope_value"], row["peak_year_month"])
        for row in run["verified_findings"]["yearly_peak_consensus"]
    } == {
        ("kpx_group_1", "2023", "2023-12"),
        ("kpx_group_1", "2024", "2024-01"),
        ("kpx_group_2", "2023", "2023-12"),
        ("kpx_group_2", "2024", "2024-01"),
        ("kpx_group_3", "2023", "2023-11"),
        ("kpx_group_3", "2024", "2024-01"),
    }
    assert {
        (row["target"], row["peak_calendar_month"])
        for row in run["verified_findings"]["calendar_peak_consensus"]
    } == {
        ("kpx_group_1", 1),
        ("kpx_group_2", 1),
        ("kpx_group_3", 1),
    }


def test_dashboard_has_monthly_residual_diagnostics_view_and_full_period_labels() -> None:
    source = (ROOT / "report_results.py").read_text()
    assert "function renderGbdtMonthlyResidualDiagnosticsV4(run)" in source
    assert "run.analysis_type === 'gbdt_monthly_residual_diagnostics_v4'" in source
    monthly_source = source[
        source.index("function buildMonthlyCombinedRows") : source.index(
            "function buildHourlyCombinedRows"
        )
    ]
    assert ".slice(0, 12)" not in monthly_source
    assert "localeCompare" in monthly_source


def test_dashboard_manifest_includes_bounded_monthly_diagnostics() -> None:
    manifest = json.loads((REPORTS / "results_manifest.json").read_text())
    run = next(
        row
        for row in manifest["runs"]
        if row["run_id"] == "gbdt_monthly_residual_diagnostics_v4"
    )
    assert run["data_quality"]["compatible_run_count"] == 60
    assert (REPORTS / "dashboard.html").stat().st_size < 4_000_000
    assert (REPORTS / "results_manifest.json").stat().st_size < 4_000_000
