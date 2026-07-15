from __future__ import annotations

import pandas as pd

from fixtures_gbdt_v5 import (
    CAPACITY,
    boundary_fixture,
    clipping_fixture,
    duplicate_fold_fixture,
    event_day_fixture,
    shared_state_fixture,
    temporal_block_fixture,
)


def test_boundary_fixture_has_both_directions_and_exact_thresholds() -> None:
    frame = boundary_fixture()
    assert set(frame["signed_error_rate_expected"]) >= {
        -0.20,
        -0.08,
        -0.06,
        -0.04,
        0.04,
        0.06,
        0.08,
        0.20,
    }
    assert {0.04, 0.06, 0.08, 0.10, 0.15, 0.20}.issubset(
        set(frame["absolute_error_rate_expected"])
    )
    assert frame["target"].map(CAPACITY).eq(frame["capacity"]).all()


def test_shared_fixture_contains_minimum_official_target_cases() -> None:
    frame = shared_state_fixture()
    counts = frame.groupby("forecast_kst_dtm")["is_official_expected"].sum()
    assert {1, 2, 3}.issubset(set(counts))
    assert set(frame["block"]) == {"S1", "S2", "S3"}


def test_clipping_fixture_has_lower_upper_and_simultaneous_cases() -> None:
    frame = clipping_fixture().set_index("case")
    assert {"lower_bound", "upper_bound", "cap_and_capacity"}.issubset(frame.index)
    assert frame.loc["lower_bound", "expected_prediction"] == 0.0
    assert frame.loc["upper_bound", "expected_prediction"] == CAPACITY["kpx_group_1"]
    assert frame.loc["cap_and_capacity", "raw_delta"] > frame.loc[
        "cap_and_capacity", "cap_delta_expected"
    ]


def test_duplicate_fixture_repeats_one_target_timestamp_across_folds() -> None:
    frame = duplicate_fold_fixture()
    duplicated = frame.duplicated(["target", "forecast_kst_dtm"], keep=False)
    assert duplicated.sum() == 2
    assert frame.loc[duplicated, "fold_id"].nunique() == 2


def test_temporal_fixture_covers_frozen_winter_boundaries() -> None:
    frame = temporal_block_fixture()
    values = set(pd.to_datetime(frame["forecast_kst_dtm"]))
    assert pd.Timestamp("2022-12-01") in values
    assert pd.Timestamp("2023-03-01") in values
    assert pd.Timestamp("2023-12-01") in values
    assert pd.Timestamp("2024-03-01") in values
    assert pd.Timestamp("2024-12-01") in values


def test_event_fixture_has_eligible_and_ineligible_days_and_context_columns() -> None:
    frame = event_day_fixture()
    assert {True, False}.issubset(set(frame["eligible_expected"]))
    assert {"gfs_wind_speed", "ldaps_wind_speed", "wind_spread"}.issubset(frame.columns)
    assert {"actual", "residual", "scada_wind"}.issubset(frame.columns)
