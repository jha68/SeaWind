from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from analyze_gbdt_official_diagnostics_v5 import (
    EXPECTED_ANCHOR_FINGERPRINT,
    OUTPUT_SCHEMAS,
    discover_compatible_runs,
    load_anchor_oof,
)


ROOT = Path(__file__).resolve().parents[1]
ANALYSIS_DIR = ROOT / "reports/analysis_runs"


def test_real_inventory_discovers_sixty_and_reports_two_missing_oof_artifacts() -> None:
    anchor = load_anchor_oof(ROOT, "gbdt_weighted_ensemble_v3")
    inventory = discover_compatible_runs(ROOT, anchor)
    assert len(inventory) == 60
    assert inventory["status"].eq("compatible").sum() == 58
    missing = inventory.loc[inventory["status"].eq("missing_artifact"), "run_id"].tolist()
    assert sorted(missing) == [
        "cat_spatial_core_genw_a185_v4_control",
        "xgb_spatial_core_genw_a185_v4_control",
    ]


def test_anchor_keeps_frozen_canonical_keys() -> None:
    anchor = load_anchor_oof(ROOT, "gbdt_weighted_ensemble_v3")
    assert len(anchor) == 48_265
    assert anchor.attrs["oof_key_fingerprint"] == EXPECTED_ANCHOR_FINGERPRINT
    assert not anchor.duplicated(["target", "fold_id", "forecast_kst_dtm"]).any()


def test_phase01_artifacts_exist_with_fixed_schemas() -> None:
    for filename, expected_columns in OUTPUT_SCHEMAS.items():
        path = ANALYSIS_DIR / filename
        assert path.exists(), filename
        frame = pd.read_csv(path)
        assert list(frame.columns) == list(expected_columns), filename


def test_metric_contract_and_bounded_summary_contain_no_row_predictions() -> None:
    contract = json.loads((ANALYSIS_DIR / "gbdt_v5_metric_contract.json").read_text())
    assert contract["constants"]["mean_score_material_gain"] == 0.0003
    assert contract["canonical_oof_rows"] == 48_265
    summary = json.loads((ANALYSIS_DIR / "gbdt_official_ficr_diagnostics_v5.json").read_text())
    serialized = json.dumps(summary).lower()
    assert '"prediction"' not in serialized
    assert '"residual"' not in serialized
    assert summary["data_quality"]["discovered_run_count"] == 60
    assert summary["data_quality"]["compatible_run_count"] == 58
    assert summary["data_quality"]["missing_artifact_count"] == 2


def test_report_states_target_specific_winter_availability() -> None:
    report = (ROOT / "reports/gbdt_official_ficr_diagnostics_v5_report_ko.md").read_text()
    assert "G1/G2" in report
    assert "partial winter transfer" in report
    assert "G3" in report
    assert "NOT_AVAILABLE" in report
