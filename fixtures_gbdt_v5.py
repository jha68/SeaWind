from __future__ import annotations

import numpy as np
import pandas as pd


CAPACITY: dict[str, float] = {
    "kpx_group_1": 21_600.0,
    "kpx_group_2": 21_600.0,
    "kpx_group_3": 21_000.0,
}


def boundary_fixture() -> pd.DataFrame:
    signed_rates = np.asarray(
        [
            -0.20,
            -0.15,
            -0.10,
            -0.085,
            -0.08,
            -0.065,
            -0.06,
            -0.04,
            0.04,
            0.06,
            0.065,
            0.08,
            0.085,
            0.10,
            0.15,
            0.20,
        ],
        dtype=float,
    )
    target = "kpx_group_1"
    capacity = CAPACITY[target]
    actual = np.full(len(signed_rates), capacity * 0.50)
    return pd.DataFrame(
        {
            "target": target,
            "fold_id": "G12-F2",
            "forecast_kst_dtm": pd.date_range("2023-07-01", periods=len(signed_rates), freq="h"),
            "actual": actual,
            "prediction": actual + signed_rates * capacity,
            "capacity": capacity,
            "signed_error_rate_expected": signed_rates,
            "absolute_error_rate_expected": np.abs(signed_rates),
            "is_official_expected": True,
            "gfs_wind_speed": np.linspace(4.0, 12.0, len(signed_rates)),
            "ldaps_wind_speed": np.linspace(4.5, 11.5, len(signed_rates)),
            "wind_spread": np.linspace(-0.5, 0.5, len(signed_rates)),
            "residual": -signed_rates * capacity,
            "scada_wind": np.linspace(4.2, 11.8, len(signed_rates)),
        }
    )


def clipping_fixture() -> pd.DataFrame:
    target = "kpx_group_1"
    capacity = CAPACITY[target]
    cap = 0.03 * capacity
    return pd.DataFrame(
        [
            {
                "case": "lower_bound",
                "target": target,
                "prediction": 100.0,
                "raw_delta": -2_000.0,
                "cap_fraction": 0.03,
                "cap_delta_expected": -cap,
                "expected_prediction": 0.0,
            },
            {
                "case": "upper_bound",
                "target": target,
                "prediction": 21_500.0,
                "raw_delta": 500.0,
                "cap_fraction": 0.03,
                "cap_delta_expected": 500.0,
                "expected_prediction": capacity,
            },
            {
                "case": "cap_and_capacity",
                "target": target,
                "prediction": 21_200.0,
                "raw_delta": 5_000.0,
                "cap_fraction": 0.03,
                "cap_delta_expected": cap,
                "expected_prediction": capacity,
            },
        ]
    )


def duplicate_fold_fixture() -> pd.DataFrame:
    timestamp = pd.Timestamp("2024-01-15 12:00:00")
    return pd.DataFrame(
        [
            {
                "target": "kpx_group_1",
                "fold_id": "G12-F2",
                "forecast_kst_dtm": timestamp,
                "actual": 10_000.0,
                "prediction": 10_500.0,
            },
            {
                "target": "kpx_group_1",
                "fold_id": "G12-F3",
                "forecast_kst_dtm": timestamp,
                "actual": 10_000.0,
                "prediction": 10_300.0,
            },
            {
                "target": "kpx_group_2",
                "fold_id": "G12-F3",
                "forecast_kst_dtm": timestamp,
                "actual": 9_000.0,
                "prediction": 9_100.0,
            },
        ]
    )


def shared_state_fixture() -> pd.DataFrame:
    timestamps = (
        (pd.Timestamp("2023-08-01 00:00:00"), "S1", 1),
        (pd.Timestamp("2024-02-01 00:00:00"), "S2", 2),
        (pd.Timestamp("2024-08-01 00:00:00"), "S3", 3),
    )
    rows: list[dict[str, object]] = []
    targets = tuple(CAPACITY)
    for timestamp, block, official_count in timestamps:
        for index, target in enumerate(targets):
            capacity = CAPACITY[target]
            official = index < official_count
            actual = capacity * (0.40 if official else 0.05)
            signed_rate = 0.09 if index < 2 else 0.03
            rows.append(
                {
                    "target": target,
                    "fold_id": "shared-valid",
                    "outer_role": "valid",
                    "forecast_kst_dtm": timestamp,
                    "block": block,
                    "actual": actual,
                    "prediction": actual + signed_rate * capacity,
                    "signed_error_rate_expected": signed_rate,
                    "is_official_expected": official,
                    "gfs_wind_speed": 8.0 + index,
                    "ldaps_wind_speed": 7.5 + index,
                }
            )
    return pd.DataFrame(rows)


def event_day_fixture() -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    specs = (
        (pd.Timestamp("2023-12-10"), 24, 0.25, True),
        (pd.Timestamp("2023-12-11"), 8, 0.25, False),
        (pd.Timestamp("2023-12-12"), 24, 0.02, False),
    )
    target = "kpx_group_2"
    capacity = CAPACITY[target]
    for day, count, actual_cf, eligible in specs:
        for hour in range(count):
            actual = capacity * actual_cf
            prediction = actual + capacity * (0.09 if eligible else 0.03)
            rows.append(
                {
                    "target": target,
                    "fold_id": "G12-F2",
                    "forecast_kst_dtm": day + pd.Timedelta(hours=hour),
                    "actual": actual,
                    "prediction": prediction,
                    "residual": actual - prediction,
                    "scada_wind": 12.0 if eligible else 6.0,
                    "gfs_wind_speed": 11.0 if eligible else 6.5,
                    "ldaps_wind_speed": 9.0 if eligible else 6.0,
                    "wind_spread": 2.0 if eligible else 0.5,
                    "eligible_expected": eligible,
                }
            )
    return pd.DataFrame(rows)


def temporal_block_fixture() -> pd.DataFrame:
    timestamps = pd.to_datetime(
        [
            "2022-12-01",
            "2023-02-28 23:00:00",
            "2023-03-01",
            "2023-12-01",
            "2024-02-29 23:00:00",
            "2024-03-01",
            "2024-12-01",
            "2025-02-28 23:00:00",
            "2025-03-01",
        ],
        format="mixed",
    )
    return pd.DataFrame({"forecast_kst_dtm": timestamps})
