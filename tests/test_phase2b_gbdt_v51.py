from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import phase2b_gbdt_v51 as phase2b
from phase2b_gbdt_v51 import (
    action_cohort_catalog,
    derive_official_peak_catalog,
    evaluate_high_wind_nested,
    inner_detector_scores,
    stable_hash_selection,
    summarize_peak_actionability,
    validate_v51_inference_features,
)


ROOT = Path(__file__).resolve().parents[1]


def _actionability_fixture() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rows = []
    family_rows = []
    start = pd.Timestamp("2024-08-01 00:00:00")
    for position in range(120):
        timestamp = start + pd.Timedelta(hours=position)
        actual = 10_000.0
        prediction = 12_000.0 if position < 80 else 9_500.0
        rows.append(
            {
                "target": "kpx_group_1",
                "fold_id": "rolling_3fold_v3_frozen_F3",
                "forecast_kst_dtm": timestamp,
                "actual": actual,
                "prediction": prediction,
                "capacity": 21_600.0,
                "is_official": True,
                "high_scada_wind": position < 60,
            }
        )
        for family, family_prediction in {
            "catboost": prediction,
            "lightgbm": actual + 500.0,
            "xgboost": actual + 2_500.0,
        }.items():
            family_rows.append(
                {
                    "target": "kpx_group_1",
                    "fold_id": "rolling_3fold_v3_frozen_F3",
                    "forecast_kst_dtm": timestamp,
                    "actual": actual,
                    "prediction": family_prediction,
                    "family": family,
                }
            )
    context = pd.DataFrame(rows)
    core = pd.DataFrame(family_rows)
    action = pd.DataFrame(
        [
            {
                "target": "kpx_group_1",
                "year": 2024,
                "year_month": "2024-08",
                "role": "primary",
                "source_criteria": "score_peak|ficr_peak",
            },
            {
                "target": "kpx_group_1",
                "year": 2024,
                "year_month": "2024-07",
                "role": "secondary",
                "source_criteria": "ficr_peak",
            },
        ]
    )
    return context, core, action


def test_peak_catalog_separates_nmae_ficr_and_total() -> None:
    table = pd.read_csv(ROOT / "reports/analysis_runs/gbdt_v5_official_year_month.csv")
    result = derive_official_peak_catalog(table, "gbdt_weighted_ensemble_v3")

    assert len(result) == 18
    assert not result.duplicated(["target", "year", "criterion"]).any()
    mapping = result.set_index(["target", "year", "criterion"])["year_month"].to_dict()
    assert mapping[("kpx_group_1", 2023, "nmae_peak")] == "2023-12"
    assert mapping[("kpx_group_1", 2023, "ficr_peak")] == "2023-02"
    assert mapping[("kpx_group_1", 2024, "score_peak")] == "2024-08"
    assert mapping[("kpx_group_2", 2023, "nmae_peak")] == "2023-07"
    assert mapping[("kpx_group_2", 2023, "ficr_peak")] == "2023-10"
    assert mapping[("kpx_group_2", 2024, "score_peak")] == "2024-08"
    assert mapping[("kpx_group_3", 2023, "score_peak")] == "2023-07"
    assert mapping[("kpx_group_3", 2024, "nmae_peak")] == "2024-03"
    assert mapping[("kpx_group_3", 2024, "ficr_peak")] == "2024-02"
    assert mapping[("kpx_group_3", 2024, "score_peak")] == "2024-02"


def test_action_catalog_uses_total_primary_and_distinct_ficr_secondary() -> None:
    table = pd.read_csv(ROOT / "reports/analysis_runs/gbdt_v5_official_year_month.csv")
    peak = derive_official_peak_catalog(table, "gbdt_weighted_ensemble_v3")
    action = action_cohort_catalog(peak)

    assert set(action["role"]) <= {"primary", "secondary"}
    assert not action.duplicated(["target", "year", "year_month"]).any()
    assert len(action) == 7
    g2_2023 = action.loc[(action["target"] == "kpx_group_2") & (action["year"] == 2023)]
    assert dict(zip(g2_2023["year_month"], g2_2023["role"], strict=True)) == {
        "2023-07": "primary",
        "2023-10": "secondary",
    }


def test_peak_actionability_marks_small_cohorts_without_dropping_them() -> None:
    context, core, action = _actionability_fixture()
    result = summarize_peak_actionability(context, core, action)

    assert len(result) == 2
    assert {"official_rows", "target_year_mass_share", "mass_status"} <= set(result)
    assert set(result["mass_status"]) == {"eligible", "insufficient_mass"}


def test_peak_actionability_reports_ficr_loss_and_high_wind_overlap() -> None:
    context, core, action = _actionability_fixture()
    result = summarize_peak_actionability(context, core, action)
    eligible = result.loc[result["mass_status"].eq("eligible")].iloc[0]

    required = {
        "capacity_normalized_bias",
        "over_actual_mass",
        "under_actual_mass",
        "ficr_loss_value",
        "high_wind_actual_share",
        "high_wind_ficr_loss_share",
        "family_winner",
        "family_class_disagreement",
    }
    assert required <= set(result)
    assert eligible["capacity_normalized_bias"] > 0
    assert eligible["family_winner"] == "lightgbm"
    assert eligible["family_class_disagreement"] > 0


def _nested_fixture() -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    starts = {
        "rolling_3fold_v3_frozen_F1": pd.Timestamp("2023-01-01"),
        "rolling_3fold_v3_frozen_F2": pd.Timestamp("2023-07-01"),
        "rolling_3fold_v3_frozen_F3": pd.Timestamp("2024-01-01"),
    }
    for fold_id, start in starts.items():
        for position in range(20):
            rows.append(
                {
                    "target": "kpx_group_1",
                    "fold_id": fold_id,
                    "forecast_kst_dtm": start + pd.Timedelta(hours=position),
                    "actual": 10_000.0,
                    "prediction": 12_000.0 if position < 10 else 10_200.0,
                    "capacity": 21_600.0,
                    "is_official": True,
                    "feature_ready": True,
                    "gfs_local_wind": float(position),
                    "ldaps_local_wind": float(position) + 0.5,
                    "nwp_disagreement": 0.5,
                    "scada_wind_speed": 20.0 if position < 10 else 5.0,
                    "base_prediction": 12_000.0 if position < 10 else 10_200.0,
                    "predicted_cf": (12_000.0 if position < 10 else 10_200.0) / 21_600.0,
                    "stopped_probability": 0.0,
                    "hour": position,
                    "month": start.month,
                    "pred_cf_g1": 0.5,
                    "pred_cf_g2": 0.5,
                    "pred_cf_g1_minus_g2": 0.0,
                    "family_disagreement": 0.01,
                }
            )
    action = pd.DataFrame(
        [
            {
                "target": "kpx_group_1",
                "year": 2023,
                "year_month": "2023-07",
                "role": "primary",
                "source_criteria": "score_peak",
            },
            {
                "target": "kpx_group_1",
                "year": 2024,
                "year_month": "2024-01",
                "role": "primary",
                "source_criteria": "score_peak",
            },
        ]
    )
    return pd.DataFrame(rows), action


def test_stable_hash_selection_is_order_invariant() -> None:
    frame, _ = _nested_fixture()
    first = stable_hash_selection(frame, 0.10)
    shuffled_frame = frame.sample(frac=1, random_state=7)
    shuffled = stable_hash_selection(shuffled_frame, 0.10)

    first_keys = set(zip(frame.loc[first, "target"], frame.loc[first, "forecast_kst_dtm"], strict=True))
    shuffled_keys = set(
        zip(
            shuffled_frame.loc[shuffled, "target"],
            shuffled_frame.loc[shuffled, "forecast_kst_dtm"],
            strict=True,
        )
    )
    assert first_keys == shuffled_keys


def test_inference_features_reject_teacher_and_explicit_cohort_columns() -> None:
    with pytest.raises(ValueError, match="inference"):
        validate_v51_inference_features(["gfs_local_wind", "scada_wind_speed"])
    with pytest.raises(ValueError, match="cohort"):
        validate_v51_inference_features(["gfs_local_wind", "is_2024_08"])


def test_outer_policy_is_selected_from_train_only(monkeypatch: pytest.MonkeyPatch) -> None:
    context, action = _nested_fixture()
    selected_folds: list[set[str]] = []

    class FakeDetector:
        def predict_probability(self, frame: pd.DataFrame) -> np.ndarray:
            return frame["gfs_local_wind"].rank(pct=True).to_numpy(dtype=float)

    def fake_select(train: pd.DataFrame, score: pd.Series) -> dict[str, object]:
        selected_folds.append(set(train["fold_id"].astype(str)))
        return {
            "coverage_budget": 0.10,
            "delta_fraction": -0.01,
            "selection_kind": "high_wind_detector",
            "inference_feature_names": ("gfs_local_wind",),
        }

    monkeypatch.setattr(phase2b, "inner_detector_scores", lambda train, features: train["gfs_local_wind"].rank(pct=True))
    monkeypatch.setattr(phase2b, "select_gated_policy", fake_select)
    monkeypatch.setattr(phase2b, "fit_operational_detector", lambda train, label, features: FakeDetector())

    result = evaluate_high_wind_nested(context, action)

    assert selected_folds == [
        {"rolling_3fold_v3_frozen_F1"},
        {"rolling_3fold_v3_frozen_F1", "rolling_3fold_v3_frozen_F2"},
    ]
    assert set(result["evaluation_kind"]) == {
        "candidate",
        "global_constant",
        "random_budget",
        "no_correction",
    }
    assert set(result.loc[result["evaluation_kind"].eq("candidate"), "valid_block"]) == {
        "rolling_3fold_v3_frozen_F2",
        "rolling_3fold_v3_frozen_F3",
    }


def test_inner_detector_scores_only_fill_forward_validation_dates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frame = pd.DataFrame(
        {
            "target": "kpx_group_1",
            "forecast_kst_dtm": pd.date_range("2023-01-01", periods=160, freq="D"),
            "scada_wind_speed": np.tile(np.arange(10, dtype=float), 16),
            "gfs_local_wind": np.arange(160, dtype=float),
        }
    )

    class FakeDetector:
        def predict_probability(self, valid: pd.DataFrame) -> np.ndarray:
            return valid["gfs_local_wind"].rank(pct=True).to_numpy(dtype=float)

    monkeypatch.setattr(phase2b, "fit_operational_detector", lambda train, label, features: FakeDetector())
    scores = inner_detector_scores(frame, ("gfs_local_wind",))

    assert scores is not None
    assert int(scores.notna().sum()) == 120
    assert scores.iloc[:40].isna().all()
