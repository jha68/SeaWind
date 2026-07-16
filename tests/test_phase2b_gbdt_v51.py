from __future__ import annotations

from pathlib import Path

import pandas as pd

from phase2b_gbdt_v51 import action_cohort_catalog, derive_official_peak_catalog


ROOT = Path(__file__).resolve().parents[1]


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
