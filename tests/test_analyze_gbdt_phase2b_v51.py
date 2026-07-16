from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path

import pandas as pd

from analyze_gbdt_phase2b_v51 import OUTPUT_SCHEMAS
from phase2b_gbdt_v51 import validate_v51_freeze


ROOT = Path(__file__).resolve().parents[1]
ANALYSIS_DIR = ROOT / "reports/analysis_runs"
PARENT_FREEZE = ANALYSIS_DIR / "gbdt_v5_hypothesis_freeze.json"


def test_real_phase2b_outputs_are_bounded_and_aggregate_only() -> None:
    outputs = [
        *(ANALYSIS_DIR / filename for filename in OUTPUT_SCHEMAS),
        ANALYSIS_DIR / "gbdt_v51_hypothesis_freeze.json",
        ANALYSIS_DIR / "gbdt_v51_phase2b_review.json",
        ROOT / "reports/gbdt_v51_phase2b_report_ko.md",
    ]
    for path in outputs:
        assert path.exists(), path
        assert path.stat().st_size < 4_000_000, path

    review = json.loads((ANALYSIS_DIR / "gbdt_v51_phase2b_review.json").read_text())
    serialized = json.dumps(review, ensure_ascii=False).lower()
    assert review["analysis_type"] == "gbdt_v51_phase2b_review"
    assert review["run_budget"]["forecast_training_runs"] == 0
    assert "forecast_kst_dtm" not in serialized
    assert '"actual"' not in serialized
    assert '"prediction"' not in serialized
    assert '"residual"' not in serialized


def test_real_phase2b_csv_schemas_and_keys_are_frozen() -> None:
    for filename, columns in OUTPUT_SCHEMAS.items():
        frame = pd.read_csv(ANALYSIS_DIR / filename)
        assert list(frame.columns) == list(columns), filename
    peaks = pd.read_csv(ANALYSIS_DIR / "gbdt_v51_official_peak_catalog.csv")
    actions = pd.read_csv(ANALYSIS_DIR / "gbdt_v51_peak_actionability.csv")
    nested = pd.read_csv(ANALYSIS_DIR / "gbdt_v51_high_wind_nested_policy.csv")
    summary = pd.read_csv(ANALYSIS_DIR / "gbdt_v51_high_wind_actionability_summary.csv")
    assert len(peaks) == 18
    assert not peaks.duplicated(["target", "year", "criterion"]).any()
    assert len(actions) == 7
    assert not actions.duplicated(["target", "year", "year_month"]).any()
    assert len(nested) == 24
    assert not nested.duplicated(["target", "valid_block", "evaluation_kind"]).any()
    assert len(summary) == 3
    assert not summary.duplicated(["target"]).any()


def test_real_v51_freeze_reconciles_hashes_and_preserves_parent() -> None:
    freeze = json.loads((ANALYSIS_DIR / "gbdt_v51_hypothesis_freeze.json").read_text())
    validate_v51_freeze(freeze)
    assert freeze["parent_v5_freeze_sha256"] == sha256(PARENT_FREEZE.read_bytes()).hexdigest()
    for filename, digest in freeze["source_evidence_sha256"].items():
        assert digest == sha256((ANALYSIS_DIR / filename).read_bytes()).hexdigest()
    assert freeze["phase3_authorized_slots"] <= 3
    assert len(freeze["actual_closures"]) == 3


def test_phase2b_does_not_create_submission_artifacts() -> None:
    assert not list((ROOT / "open").glob("gbdt_v51*submit*.csv"))
