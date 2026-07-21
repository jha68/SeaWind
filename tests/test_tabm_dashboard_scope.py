from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

from report_results import build_dashboard_html, hydrate_dashboard_analysis_report


ROOT = Path(__file__).resolve().parents[1]
RUN_PATH = ROOT / "reports/analysis_runs/tabm_v1_integrity_review.json"
METRICS_PATH = ROOT / "reports/tabm_v1_integrity_fold_metrics.csv"
REPORT_PATH = ROOT / "reports/tabm_v1_smoke_report_ko.md"


def load_run() -> dict[str, object]:
    return json.loads(RUN_PATH.read_text(encoding="utf-8"))


def test_tabm_dashboard_source_is_bounded_and_non_promoted() -> None:
    run = load_run()
    fold_metrics = run["fold_metrics"]
    decision = run["decision"]

    assert run["analysis_type"] == "tabm_v1_integrity_review"
    assert run["status"] == (
        "PROMISING_ENSEMBLE_COMPONENT_HOLD_NO_PROMOTION"
    )
    assert len(fold_metrics) == 9
    assert decision["promotion_state"] == "HOLD_NO_PROMOTION"
    assert decision["submission_authorized"] is False
    assert run["summary"]["positive_fold_count"] == 2
    assert run["summary"]["submission_created"] is False
    assert run["artifacts"]["submission_path"] is None


def test_tabm_dashboard_metrics_match_canonical_csv() -> None:
    run = load_run()
    source = pd.DataFrame(run["fold_metrics"]).sort_values(
        ["fold_id", "candidate"]
    )
    canonical = pd.read_csv(METRICS_PATH).rename(
        columns={
            "official_one_minus_nmae": "one_minus_nmae",
            "official_ficr": "ficr",
        }
    )
    canonical["candidate"] = canonical["candidate"].replace(
        {
            "v3": "V3",
            "tabm": "TabM",
            "blend_w030": "V3 70% + TabM 30%",
        }
    )
    canonical = canonical.sort_values(["fold_id", "candidate"])

    columns = [
        "fold_id",
        "candidate",
        "official_score",
        "one_minus_nmae",
        "ficr",
        "mae_kwh",
        "score_delta_vs_v3",
        "volume_ratio_vs_v3",
    ]
    pd.testing.assert_frame_equal(
        source.loc[:, columns].reset_index(drop=True),
        canonical.loc[:, columns].reset_index(drop=True),
    )


def test_tabm_dashboard_renderer_and_embedded_payload() -> None:
    run = hydrate_dashboard_analysis_report(load_run(), REPORT_PATH.relative_to(ROOT))
    html = build_dashboard_html({"runs": [run]})
    match = re.search(
        r'<script id="dashboard-data" type="application/json">(.*?)</script>',
        html,
        flags=re.DOTALL,
    )

    assert match is not None
    payload = json.loads(match.group(1))
    assert payload["runs"][0]["run_id"] == "tabm_v1_integrity_review"
    assert payload["runs"][0]["report_markdown_ko"] == REPORT_PATH.read_text(
        encoding="utf-8"
    )
    assert "function renderTabmV1Integrity(run)" in html
    assert "renderTabmV1Integrity(run);" in html
    assert "동결 30% Blend Fold Delta" in html
    assert "Feature와 preprocessing 계약" in html
