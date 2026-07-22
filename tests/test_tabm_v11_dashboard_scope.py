from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

from report_results import build_dashboard_html, hydrate_dashboard_analysis_report


ROOT = Path(__file__).resolve().parents[1]
RUN_PATH = ROOT / "reports/analysis_runs/tabm_v11_bounded_review.json"
METRICS_PATH = ROOT / "reports/tabm_v11_bounded_fold_metrics.csv"
REPORT_PATH = ROOT / "reports/tabm_v11_bounded_report_ko.md"


def load_run() -> dict[str, object]:
    return json.loads(RUN_PATH.read_text(encoding="utf-8"))


def test_tabm_v11_dashboard_source_freezes_primary_and_shadow() -> None:
    run = load_run()

    assert run["analysis_type"] == "tabm_v11_bounded_review"
    assert run["decision"]["primary_candidate_id"] == ("bounded_l030_c008_primary")
    assert run["decision"]["shadow_candidate_id"] == ("bounded_l030_c006_shadow")
    assert run["decision"]["promotion_state"] == (
        "CLOSED_NO_PROMOTION_G2_CONFIRMATION_FAILED"
    )
    assert run["decision"]["submission_authorized"] is False
    assert run["summary"]["positive_fold_count"] == 3
    assert run["summary"]["submission_created"] is False
    assert run["artifacts"]["submission_path"] is None
    assert run["v2_closeout"]["v11_confirmation"]["g2"]["robust_delta"] < 0
    assert run["v2_closeout"]["selector_ablation"]["selected_policy"] == (
        "single_window_official"
    )
    assert run["v2_closeout"]["alpha_sweep"]["selected_alpha"] == 2.25
    assert run["v2_closeout"]["compact"]["feature_count"] == 425
    assert run["v2_closeout"]["seed_ensemble"]["positive_folds"] == 3


def test_tabm_v11_dashboard_metrics_match_canonical_csv() -> None:
    run = load_run()
    source = pd.DataFrame(run["fold_metrics"]).sort_values(["fold_id", "candidate"])
    canonical = pd.read_csv(METRICS_PATH).sort_values(["fold_id", "candidate"])
    columns = [
        "target",
        "fold_id",
        "candidate",
        "official_score",
        "official_one_minus_nmae",
        "official_ficr",
        "mae_kwh",
        "score_delta_vs_v3",
        "volume_ratio_vs_v3",
    ]

    pd.testing.assert_frame_equal(
        source.loc[:, columns].reset_index(drop=True),
        canonical.loc[:, columns].reset_index(drop=True),
        check_exact=False,
        rtol=1e-14,
        atol=1e-14,
    )


def test_tabm_v11_dashboard_renderer_and_markdown_binding() -> None:
    run = hydrate_dashboard_analysis_report(load_run(), REPORT_PATH.relative_to(ROOT))
    html = build_dashboard_html({"runs": [run]})
    match = re.search(
        r'<script id="dashboard-data" type="application/json">(.*?)</script>',
        html,
        flags=re.DOTALL,
    )

    assert match is not None
    payload = json.loads(match.group(1))
    assert payload["runs"][0]["run_id"] == "tabm_v11_bounded_review"
    assert payload["runs"][0]["report_markdown_ko"] == REPORT_PATH.read_text(
        encoding="utf-8"
    )
    assert "function renderTabmV11Bounded(run)" in html
    assert "renderTabmV11Bounded(run);" in html
    assert "Primary Bounded Fold Delta" in html
    assert "Correction Bound 적용률" in html
