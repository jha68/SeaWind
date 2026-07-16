from __future__ import annotations

from pathlib import Path

import pandas as pd

from phase2b_gbdt_v51 import (
    action_cohort_catalog,
    derive_official_peak_catalog,
    summarize_peak_actionability,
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
