from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "reports/results_manifest.json"
DASHBOARD = ROOT / "reports/dashboard.html"


def _v5_run() -> dict:
    payload = json.loads(MANIFEST.read_text(encoding="utf-8"))
    matches = [run for run in payload["runs"] if run.get("analysis_type") == "gbdt_v5_phase0_2_review"]
    assert len(matches) == 1
    return matches[0]


def test_v5_view_contains_bounded_decision_evidence() -> None:
    run = _v5_run()
    required = {
        "official_vs_all_peaks",
        "directional_boundary",
        "cap_recovery",
        "ficr_migration",
        "conditional_diversity",
        "detector_operating_points",
        "cheap_policy_bounds",
        "temporal_availability",
        "public_alignment",
        "dual_benchmark",
        "revision3_actual_deltas",
        "actual_closures",
        "phase_gates",
        "run_budget",
        "artifacts",
    }
    assert required <= run.keys()
    assert run["public_alignment"]["effective_independent_count"] == 3
    assert run["public_alignment"]["fitted_public_selection_allowed"] is False
    assert run["dual_benchmark"]["team_leaderboard_benchmark"]["status"] == "metadata_only"
    assert len(run["revision3_actual_deltas"]) == 3
    assert len(run["actual_closures"]) == 3
    assert all(item["status"].startswith("CLOSED_BY_ACTUAL") for item in run["actual_closures"])
    assert all(item["reopening_rule"] for item in run["actual_closures"])


def test_v5_payload_has_links_but_no_row_level_predictions() -> None:
    run = _v5_run()
    forbidden = {"forecast_id", "forecast_kst_dtm", "actual", "prediction", "signed_error"}

    def walk(value: object) -> None:
        if isinstance(value, dict):
            assert forbidden.isdisjoint(value)
            for child in value.values():
                walk(child)
        elif isinstance(value, list):
            for child in value:
                walk(child)

    walk(run)
    for path in run["artifacts"].values():
        assert (ROOT / path).exists(), path


def test_dashboard_renders_full_month_labels_and_v5_sections() -> None:
    html = DASHBOARD.read_text(encoding="utf-8")
    for label in (
        "GBDT V5 Phase 0~2 Review",
        "Official vs all-row peak",
        "Directional boundary / cap recovery",
        "FiCR migration",
        "Detector operating points",
        "Cheap vs oracle",
        "Public lineage / dual benchmark",
        "CLOSED_BY_ACTUAL",
        "2024-01",
    ):
        assert label in html
    assert "2024…" not in html
    assert len(html.encode("utf-8")) < 4_000_000
    assert MANIFEST.stat().st_size < 4_000_000
