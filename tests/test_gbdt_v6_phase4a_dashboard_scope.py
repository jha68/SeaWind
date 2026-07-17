from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"


def test_dashboard_source_has_phase4a_specific_renderer() -> None:
    source = (ROOT / "report_results.py").read_text(encoding="utf-8")
    assert "function renderGbdtV6Phase4A" in source
    assert "run.analysis_type === 'gbdt_v6_phase4a_review'" in source
    assert "Paired Capture Delta" in source
    assert "Bootstrap 95% CI" in source


def test_phase4a_review_is_selectable_and_dashboard_stays_bounded() -> None:
    manifest = json.loads((REPORTS / "results_manifest.json").read_text())
    run = next(row for row in manifest["runs"] if row["run_id"] == "gbdt_v6_phase4a_review")
    assert run["summary"]["strong_pass_count"] == 0
    assert run["summary"]["phase5_status"] == "CLOSED_NO_DETECTABLE_REGIME"
    assert len(run["decisions"]) == 4

    html = (REPORTS / "dashboard.html").read_text(encoding="utf-8")
    assert "V6 Phase 4A" in html
    assert "g3_enfo_over_cap2" in html
    assert "CLOSED_NO_DETECTABLE_REGIME" in html
    assert (REPORTS / "dashboard.html").stat().st_size < 4_000_000
    assert (REPORTS / "results_manifest.json").stat().st_size < 4_000_000
