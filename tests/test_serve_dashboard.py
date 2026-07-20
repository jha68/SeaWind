from __future__ import annotations

import json
from pathlib import Path

import serve_dashboard


def test_api_results_reads_prebuilt_manifest_without_rebuilding(
    tmp_path: Path, monkeypatch,
) -> None:
    manifest_path = tmp_path / "reports" / "results_manifest.json"
    manifest_path.parent.mkdir(parents=True)
    expected = {
        "generated_at_utc": "2026-07-20 00:00:00 UTC",
        "runs": [
            {
                "run_id": "gbdt_v9_fusion_lifecycle",
                "lifecycle_status": "COMPLETE",
                "portfolio_metrics": [{"name": "F2+F3"}],
                "report_markdown_ko": "# GBDT V9 상세 결과 리포트",
            }
        ],
    }
    manifest_path.write_text(json.dumps(expected), encoding="utf-8")
    monkeypatch.setattr(serve_dashboard, "MANIFEST_PATH", manifest_path)
    monkeypatch.setattr(
        serve_dashboard,
        "build_dashboard",
        lambda: (_ for _ in ()).throw(AssertionError("GET must not rebuild")),
    )

    handler = object.__new__(serve_dashboard.DashboardHandler)
    handler.path = "/api/results"
    captured: dict[str, object] = {}
    handler.send_json = lambda payload, status=200: captured.update(
        payload=payload, status=status
    )

    handler.do_GET()

    assert captured == {"payload": expected, "status": 200}


def test_official_score_refresh_preserves_prebuilt_v9_payload(
    tmp_path: Path, monkeypatch,
) -> None:
    reports = tmp_path / "reports"
    reports.mkdir()
    manifest_path = reports / "results_manifest.json"
    dashboard_path = reports / "dashboard.html"
    original_v9 = {
        "run_id": "gbdt_v9_fusion_lifecycle",
        "run_type": "analysis",
        "lifecycle_status": "COMPLETE",
        "portfolio_metrics": [{"name": "F2+F3"}],
        "report_markdown_ko": "# GBDT V9 상세 결과 리포트",
    }
    manifest_path.write_text(
        json.dumps(
            {
                "generated_at_utc": "2026-07-20 00:00:00 UTC",
                "runs": [
                    original_v9,
                    {
                        "run_id": "prediction_run",
                        "run_type": "prediction",
                        "official": {"score": None},
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(serve_dashboard, "MANIFEST_PATH", manifest_path)
    monkeypatch.setattr(serve_dashboard, "DASHBOARD_PATH", dashboard_path)
    monkeypatch.setattr(
        serve_dashboard,
        "official_for_run",
        lambda run_id, fallback=None: {"score": 0.63, "source": "dashboard"},
    )
    monkeypatch.setattr(
        serve_dashboard,
        "build_dashboard_html",
        lambda payload: json.dumps(payload, ensure_ascii=False),
    )

    refreshed = serve_dashboard.refresh_dashboard_official_scores()

    refreshed_v9 = next(
        run
        for run in refreshed["runs"]
        if run["run_id"] == "gbdt_v9_fusion_lifecycle"
    )
    prediction = next(
        run for run in refreshed["runs"] if run["run_id"] == "prediction_run"
    )
    assert refreshed_v9 == original_v9
    assert prediction["official"] == {"score": 0.63, "source": "dashboard"}
    assert json.loads(manifest_path.read_text(encoding="utf-8")) == refreshed
    assert "GBDT V9 상세 결과 리포트" in dashboard_path.read_text(encoding="utf-8")
