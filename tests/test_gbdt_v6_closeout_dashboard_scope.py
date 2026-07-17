from __future__ import annotations

import json
from pathlib import Path

import report_results
from report_results import build_dashboard_html


ROOT = Path(__file__).resolve().parents[1]
REPORT_RESULTS = (ROOT / "report_results.py").read_text(encoding="utf-8")


def _closeout_fixture() -> dict[str, object]:
    return {
        "run_id": "gbdt_v6_core_closeout",
        "run_type": "analysis",
        "analysis_type": "gbdt_v6_core_closeout",
        "core_status": "COMPLETE",
        "promotion_decision": "RETAIN_V3",
        "recommended_run_id": "gbdt_weighted_ensemble_v3",
        "recommended_actual": {
            "total": 0.6291529638,
            "one_minus_nmae": 0.8698336600,
            "ficr": 0.3884722676,
        },
        "survivor_counts": {
            "phase2_direct": 0,
            "phase3a_conditional": 2,
            "phase4a_strong": 0,
        },
        "provenance_status": "BLOCKED_PROVENANCE",
        "submission_authorized": False,
        "phase5_status": "NOT_OPENED_BY_GATE",
        "phase6_status": "BLOCKED_NO_SURVIVOR_AND_PROVENANCE",
        "composition_status": "SKIPPED_NO_STRONG_EXTERNAL_REGIME",
        "v6_prediction_status": "NOT_CREATED_BY_GATE",
        "final_submission_path": None,
        "weight_path": None,
        "v7_handoff_hypotheses": [
            "원시 LDAPS/GFS 결측에 대한 deterministic fallback",
            "LDAPS–GFS 고-disagreement에서 외부예보 합의에 의한 source arbitration",
            "앞 두 구조가 통과한 경우에만 제한적으로 여는 bounded residual correction",
        ],
    }


def _renderer_source() -> str:
    start = REPORT_RESULTS.index("function renderGbdtV6CoreCloseout(run)")
    end = REPORT_RESULTS.index("function renderAnalysis(run)", start)
    return REPORT_RESULTS[start:end]


def test_v6_closeout_has_dedicated_analysis_renderer() -> None:
    assert "function renderGbdtV6CoreCloseout(run)" in REPORT_RESULTS
    assert "run.analysis_type === 'gbdt_v6_core_closeout'" in REPORT_RESULTS
    assert "renderGbdtV6CoreCloseout(run)" in REPORT_RESULTS
    assert REPORT_RESULTS.index("function renderGbdtV6CoreCloseout(run)") < REPORT_RESULTS.index(
        "function renderPrediction(run)"
    )


def test_v6_closeout_does_not_require_prediction_run_copy() -> None:
    assert "reports/runs/gbdt_v6_core_closeout.json" not in REPORT_RESULTS


def test_v6_closeout_renderer_has_fixed_bounded_sections() -> None:
    renderer = _renderer_source()

    assert renderer.count("{label: ") == 6
    for label in (
        "Core",
        "Recommendation",
        "Phase 2 direct",
        "Phase 4A strong pass",
        "Phase 5",
        "Provenance / V6 submit",
    ):
        assert f"label: '{label}'" in renderer

    for phase in ("0", "1", "2", "3A", "4A", "5", "6"):
        assert f"phase: '{phase}'" in renderer

    for text in (
        "V3 actual score",
        "1-nMAE",
        "FiCR",
        "context-only",
        "artifact unavailable",
        "V7 handoff hypotheses",
        "gbdt_v6_phase2_review.json",
        "gbdt_v6_phase3a_review.json",
        "gbdt_v6_phase4a_review.json",
    ):
        assert text in renderer


def test_closeout_fixture_is_loaded_only_from_analysis_runs(
    tmp_path: Path, monkeypatch,
) -> None:
    reports = tmp_path / "reports"
    analysis_runs = reports / "analysis_runs"
    runs = reports / "runs"
    analysis_runs.mkdir(parents=True)
    runs.mkdir()
    (analysis_runs / "gbdt_v6_core_closeout.json").write_text(
        json.dumps(_closeout_fixture(), ensure_ascii=False), encoding="utf-8"
    )

    monkeypatch.setattr(report_results, "REPORT_DIR", reports)
    monkeypatch.setattr(report_results, "RUN_DIR", runs)
    monkeypatch.setattr(report_results, "ANALYSIS_RUN_DIR", analysis_runs)
    monkeypatch.setattr(report_results, "DASHBOARD_PATH", reports / "dashboard.html")
    monkeypatch.setattr(
        report_results, "MANIFEST_PATH", reports / "results_manifest.json"
    )
    monkeypatch.setattr(
        report_results, "OFFICIAL_SCORES_PATH", reports / "official_scores.json"
    )

    report_results.build_dashboard()

    manifest = json.loads((reports / "results_manifest.json").read_text())
    matches = [
        run
        for run in manifest["runs"]
        if run.get("analysis_type") == "gbdt_v6_core_closeout"
    ]
    assert len(matches) == 1
    assert matches[0]["run_type"] == "analysis"
    assert not (runs / "gbdt_v6_core_closeout.json").exists()

    html = (reports / "dashboard.html").read_text(encoding="utf-8")
    for text in (
        "COMPLETE / RETAIN_V3",
        "Phase 4A strong pass",
        "NOT_OPENED_BY_GATE",
        "BLOCKED",
        "NOT_CREATED",
    ):
        assert text in html


def test_closeout_renderer_escapes_fields_and_tolerates_optional_context() -> None:
    fixture = _closeout_fixture()
    fixture["recommended_run_id"] = "</script><script>owned()</script>"
    fixture["v7_handoff_hypotheses"] = ["<img src=x onerror=owned()>"]

    html = build_dashboard_html({"runs": [fixture]})
    renderer = _renderer_source()

    assert "</script><script>owned()" not in html
    assert "<\\/script><script>owned()" in html
    assert "const context = run.dashboard_context || {{}};" in renderer
    assert "const teamBenchmark = context.team_benchmark || {{}};" in renderer
    assert "function safeAnalysisHref" in renderer
    assert "esc(coreDecision)" in renderer
    assert "hypotheses.map((hypothesis" in renderer
    assert "esc(hypothesis)" in renderer
