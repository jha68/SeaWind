from __future__ import annotations

import numpy as np
import pandas as pd

from seawind_portfolio.phase_features import (
    PHASE_FEATURE_COLUMNS,
    build_complete_profiles,
    build_phase_day_features,
    summarize_gefs_profile,
    summarize_parent_profile,
)


def hourly_rows(
    *,
    periods: int = 24,
    parent: np.ndarray | None = None,
    gefs: np.ndarray | None = None,
) -> pd.DataFrame:
    timestamps = pd.date_range(
        "2024-01-01 01:00",
        periods=periods,
        freq="h",
        tz="Asia/Seoul",
    )
    parent_values = (
        np.linspace(10.0, 80.0, periods) if parent is None else parent
    )
    gefs_values = np.linspace(3.0, 12.0, periods) if gefs is None else gefs
    return pd.DataFrame(
        {
            "protocol_id": "nested",
            "target": "kpx_group_1",
            "fold_id": "G12-F2",
            "forecast_kst_dtm": timestamps,
            "anchor_prediction": parent_values,
            "capacity": 100.0,
            "gefs_wind_speed": gefs_values,
        }
    )


def test_operational_profile_is_0100_to_next_0000_and_uses_cf() -> None:
    profiles, diagnostics = build_complete_profiles(hourly_rows())

    assert len(profiles) == 1
    timestamps = profiles.loc[0, "timestamps"]
    assert pd.Timestamp(timestamps[0]).hour == 1
    assert pd.Timestamp(timestamps[-1]).hour == 0
    assert profiles.loc[0, "operational_day_id"] == "2024-01-01"
    assert profiles.loc[0, "anchor_cf_profile"][0] == 0.1
    assert diagnostics.loc[0, "fallback_reason"] == "NONE"


def test_incomplete_duplicate_and_nonfinite_profiles_have_identity_reasons() -> None:
    incomplete, incomplete_diag = build_complete_profiles(hourly_rows(periods=23))
    assert incomplete.empty
    assert incomplete_diag.loc[0, "fallback_reason"] == "INCOMPLETE_PROFILE"

    duplicated_rows = pd.concat(
        [hourly_rows(), hourly_rows().iloc[[0]]],
        ignore_index=True,
    )
    duplicated, duplicate_diag = build_complete_profiles(duplicated_rows)
    assert duplicated.empty
    assert duplicate_diag.loc[0, "fallback_reason"] == "DUPLICATE_TIMESTAMP"

    nonfinite_parent = hourly_rows()
    nonfinite_parent.loc[0, "anchor_prediction"] = np.nan
    _, parent_diag = build_complete_profiles(nonfinite_parent)
    assert parent_diag.loc[0, "fallback_reason"] == "NONFINITE_PARENT"

    nonfinite_gefs = hourly_rows()
    nonfinite_gefs.loc[0, "gefs_wind_speed"] = np.inf
    _, gefs_diag = build_complete_profiles(nonfinite_gefs)
    assert gefs_diag.loc[0, "fallback_reason"] == "NONFINITE_GEFS"


def test_phase_day_feature_dimension_is_exactly_43() -> None:
    profiles, _ = build_complete_profiles(hourly_rows())
    features = build_phase_day_features(profiles)

    assert len(PHASE_FEATURE_COLUMNS) == 43
    assert list(features.loc[:, PHASE_FEATURE_COLUMNS].columns) == list(
        PHASE_FEATURE_COLUMNS
    )
    assert np.isfinite(features.loc[:, PHASE_FEATURE_COLUMNS]).all().all()
    assert len(summarize_parent_profile(np.arange(24, dtype=float))) == 19
    assert len(summarize_gefs_profile(np.arange(24, dtype=float))) == 17


def test_lag_correlations_use_day_normalization_and_flat_profiles_return_zero() -> None:
    flat = np.ones(24)
    profiles, diagnostics = build_complete_profiles(
        hourly_rows(parent=flat * 50.0, gefs=flat * 7.0)
    )
    features = build_phase_day_features(profiles)

    assert features.loc[0, [f"lag_corr_{lag}" for lag in range(-2, 3)]].tolist() == [
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
    ]
    assert bool(diagnostics.loc[0, "parent_flat"])
    assert bool(diagnostics.loc[0, "gefs_flat"])


def test_profile_grouping_keeps_targets_and_folds_separate() -> None:
    g1 = hourly_rows()
    g2 = hourly_rows()
    g2["target"] = "kpx_group_2"
    g2["fold_id"] = "G12-F3"
    profiles, diagnostics = build_complete_profiles(
        pd.concat([g1, g2], ignore_index=True)
    )

    assert len(profiles) == 2
    assert set(profiles["target"]) == {"kpx_group_1", "kpx_group_2"}
    assert len(diagnostics) == 2


def test_profile_timestamp_timezone_survives_parquet_round_trip(tmp_path) -> None:
    profiles, _ = build_complete_profiles(hourly_rows())
    path = tmp_path / "profiles.parquet"

    profiles.to_parquet(path, index=False)
    restored = pd.read_parquet(path)
    timestamps = tuple(restored.loc[0, "timestamps"])

    assert str(timestamps[0]) == "2024-01-01T01:00:00+09:00"
    assert str(timestamps[-1]) == "2024-01-02T00:00:00+09:00"
