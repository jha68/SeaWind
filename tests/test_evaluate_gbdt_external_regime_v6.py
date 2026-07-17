from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from evaluate_gbdt_external_regime_v6 import (
    classify_paired_branch,
    external_detector_features,
    load_phase4a_catalog,
    paired_day_block_bootstrap,
    ranked_operating_point,
    summarize_binary_scores,
)


ROOT = Path(__file__).resolve().parents[1]
CATALOG = ROOT / "configs/gbdt_v6_phase4a_detector_catalog.json"
SOURCE_AUDIT = ROOT / "reports/analysis_runs/gbdt_v6_external_source_audit.csv"
PHASE3_DECISIONS = ROOT / "reports/gbdt_v6_phase3a_decisions.json"


def test_phase4a_catalog_is_exactly_four_frozen_pairs() -> None:
    branches = load_phase4a_catalog(CATALOG, SOURCE_AUDIT, PHASE3_DECISIONS)
    assert {(b.block_id, b.direction, b.cap_fraction) for b in branches} == {
        ("ecmwf_enfo_g3", "over", 0.02),
        ("ecmwf_enfo_g3", "under", 0.02),
        ("ecmwf_det_g3", "over", 0.02),
        ("ecmwf_det_g3", "under", 0.02),
    }
    assert all(b.coverage_budget == 0.10 for b in branches)
    assert all(b.target == "kpx_group_3" for b in branches)


def test_ranked_operating_point_uses_cap_specific_actual_weighted_loss() -> None:
    result = ranked_operating_point(
        scores=np.array([0.9, 0.8, 0.1, 0.0]),
        label=np.array([1, 0, 1, 0], dtype=bool),
        loss_value=np.array([30.0, 0.0, 70.0, 0.0]),
        budget=0.5,
    )
    assert result["loss_capture"] == pytest.approx(0.30)
    assert result["precision"] == pytest.approx(0.50)
    assert result["selected_rows"] == 2


def _bootstrap_rows() -> pd.DataFrame:
    rows = []
    for day in range(20):
        for position in range(10):
            positive = position == 0
            rows.append(
                {
                    "block_key": f"F{2 + day % 2}:2024-01-{day + 1:02d}",
                    "score_a": 0.0 if positive else 1.0,
                    "score_b": 1.0 if positive else 0.0,
                    "label": positive,
                    "loss_value": 100.0 if positive else 0.0,
                }
            )
    return pd.DataFrame(rows)


def test_bootstrap_is_deterministic_and_detects_positive_capture_delta() -> None:
    rows = _bootstrap_rows()
    first = paired_day_block_bootstrap(rows, 1000, 20260716, 0.10)
    second = paired_day_block_bootstrap(rows, 1000, 20260716, 0.10)
    assert first == second
    assert first["valid_repetitions"] == 1000
    assert first["lower_95"] > 0.0


def _passing_operating_points() -> pd.DataFrame:
    rows = []
    for valid_fold in ("G3-F2", "G3-F3"):
        for detector_type, capture, auc in (
            ("base", 0.30, 0.74),
            ("external", 0.40, 0.80),
        ):
            rows.append(
                {
                    "valid_fold": valid_fold,
                    "detector_type": detector_type,
                    "coverage_budget": 0.10,
                    "roc_auc": auc,
                    "pr_auc_lift": 1.8,
                    "recoverable_ficr_loss_capture": capture,
                }
            )
    return pd.DataFrame(rows)


def test_strong_gate_requires_each_fold_increment_and_positive_ci() -> None:
    bootstrap = {
        "valid_repetitions": 1000,
        "mean_delta": 0.10,
        "lower_95": 0.03,
        "upper_95": 0.17,
    }
    assert classify_paired_branch(_passing_operating_points(), bootstrap) == "STRONG_PASS"

    unstable = _passing_operating_points()
    unstable.loc[
        (unstable["valid_fold"] == "G3-F3")
        & (unstable["detector_type"] == "external"),
        "recoverable_ficr_loss_capture",
    ] = 0.29
    assert classify_paired_branch(unstable, bootstrap) == "EXPLORATORY_ONLY"

    weak_ci = {**bootstrap, "lower_95": 0.0}
    assert classify_paired_branch(_passing_operating_points(), weak_ci) == "EXPLORATORY_ONLY"


def test_external_feature_contract_excludes_availability_and_teacher_columns() -> None:
    assert external_detector_features(
        ["v6_ecmwf_enfo_speed10_mean", "v6_ecmwf_available"]
    ) == ("v6_ecmwf_enfo_speed10_mean",)
    with pytest.raises(ValueError, match="teacher-only"):
        external_detector_features(["v6_ecmwf_residual"])


def test_binary_score_summary_reconciles_auc_and_ranked_capture() -> None:
    summary = summarize_binary_scores(
        scores=np.array([0.9, 0.8, 0.1, 0.0]),
        label=np.array([1, 0, 1, 0], dtype=bool),
        loss_value=np.array([30.0, 0.0, 70.0, 0.0]),
        budget=0.5,
    )
    assert summary["roc_auc"] == pytest.approx(0.75)
    assert summary["recoverable_ficr_loss_capture"] == pytest.approx(0.30)
    assert summary["positive_rows"] == 2


def test_phase4a_real_artifacts_reconcile_direction_and_frozen_decisions() -> None:
    decisions = pd.read_json(ROOT / "reports/gbdt_v6_phase4a_decisions.json", typ="series")
    assert decisions["branch_count"] == 4
    assert decisions["strong_pass_count"] == 0
    assert decisions["phase5_status"] == "CLOSED_NO_DETECTABLE_REGIME"
    assert decisions["submission_authorized"] is False

    scores = pd.read_csv(
        ROOT / "reports/analysis_runs/gbdt_v6_phase4a_paired_row_scores.csv"
    )
    assert not scores.duplicated(
        ["branch_id", "target", "fold_id", "forecast_kst_dtm"]
    ).any()
    assert ((scores["loss_value"] > 0) == scores["label"].astype(bool)).all()
    assert set(scores["valid_fold"]) == {"G3-F2", "G3-F3"}

    review = ROOT / "reports/analysis_runs/gbdt_v6_phase4a_review.json"
    assert review.exists()
