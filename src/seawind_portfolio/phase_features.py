"""Operational-day profile assembly and frozen 43-feature phase surface."""

from __future__ import annotations

import numpy as np
import pandas as pd

PARENT_FEATURE_COLUMNS = (
    "parent_mean",
    "parent_std",
    "parent_min",
    "parent_max",
    "parent_median",
    "parent_q25",
    "parent_q75",
    "parent_range",
    "parent_total_variation",
    "parent_max_up_ramp",
    "parent_max_down_ramp",
    "parent_argmax_up",
    "parent_argmax_down",
    "parent_fft1_amp",
    "parent_fft1_phase",
    "parent_fft2_amp",
    "parent_fft2_phase",
    "parent_fft3_amp",
    "parent_fft3_phase",
)
GEFS_FEATURE_COLUMNS = (
    "gefs_mean",
    "gefs_std",
    "gefs_min",
    "gefs_max",
    "gefs_median",
    "gefs_q25",
    "gefs_q75",
    "gefs_range",
    "gefs_total_variation",
    "gefs_max_up_ramp",
    "gefs_max_down_ramp",
    "gefs_argmax_up",
    "gefs_argmax_down",
    "gefs_fft1_amp",
    "gefs_fft1_phase",
    "gefs_fft2_amp",
    "gefs_fft2_phase",
)
LAG_FEATURE_COLUMNS = tuple(f"lag_corr_{lag}" for lag in range(-2, 3))
CALENDAR_FEATURE_COLUMNS = ("day_of_year_sin", "day_of_year_cos")
PHASE_FEATURE_COLUMNS = (
    *PARENT_FEATURE_COLUMNS,
    *GEFS_FEATURE_COLUMNS,
    *LAG_FEATURE_COLUMNS,
    *CALENDAR_FEATURE_COLUMNS,
)


def _kst(series: pd.Series) -> pd.Series:
    values = pd.to_datetime(series, errors="raise")
    if values.dt.tz is None:
        return values.dt.tz_localize("Asia/Seoul")
    return values.dt.tz_convert("Asia/Seoul")


def operational_date(timestamp: pd.Series) -> pd.Series:
    return (_kst(timestamp) - pd.Timedelta(hours=1)).dt.strftime("%Y-%m-%d")


def _fft_features(values: np.ndarray, harmonics: tuple[int, ...]) -> list[float]:
    coefficients = np.fft.rfft(values)
    output: list[float] = []
    for harmonic in harmonics:
        coefficient = coefficients[harmonic]
        output.extend(
            [
                float(2.0 * np.abs(coefficient) / len(values)),
                float(np.angle(coefficient)),
            ]
        )
    return output


def _base_summary(values: np.ndarray) -> list[float]:
    values = np.asarray(values, dtype=np.float64)
    if values.shape != (24,) or not np.isfinite(values).all():
        raise ValueError("phase profile summary requires 24 finite values")
    ramps = np.diff(values)
    return [
        float(np.mean(values)),
        float(np.std(values, ddof=0)),
        float(np.min(values)),
        float(np.max(values)),
        float(np.median(values)),
        float(np.quantile(values, 0.25)),
        float(np.quantile(values, 0.75)),
        float(np.max(values) - np.min(values)),
        float(np.sum(np.abs(ramps))),
        float(np.max(ramps)),
        float(np.min(ramps)),
        float(np.argmax(ramps) / 23.0),
        float(np.argmin(ramps) / 23.0),
    ]


def summarize_parent_profile(values: np.ndarray) -> np.ndarray:
    return np.asarray(
        [*_base_summary(values), *_fft_features(values, (1, 2, 3))],
        dtype=np.float64,
    )


def summarize_gefs_profile(values: np.ndarray) -> np.ndarray:
    return np.asarray(
        [*_base_summary(values), *_fft_features(values, (1, 2))],
        dtype=np.float64,
    )


def _lag_correlation(
    parent: np.ndarray,
    gefs: np.ndarray,
    lag: int,
) -> float:
    parent_std = float(np.std(parent, ddof=0))
    gefs_std = float(np.std(gefs, ddof=0))
    if parent_std < 1e-12 or gefs_std < 1e-12:
        return 0.0
    left = (parent - np.mean(parent)) / parent_std
    right = (gefs - np.mean(gefs)) / gefs_std
    if lag < 0:
        left_view = left[:lag]
        right_view = right[-lag:]
    elif lag > 0:
        left_view = left[lag:]
        right_view = right[:-lag]
    else:
        left_view = left
        right_view = right
    return float(np.mean(left_view * right_view))


def build_complete_profiles(
    rows: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    required = {
        "protocol_id",
        "target",
        "fold_id",
        "forecast_kst_dtm",
        "anchor_prediction",
        "capacity",
        "gefs_wind_speed",
    }
    missing = sorted(required - set(rows.columns))
    if missing:
        raise ValueError(f"phase profile rows missing columns: {missing}")
    working = rows.copy()
    working["forecast_kst_dtm"] = _kst(working["forecast_kst_dtm"])
    working["operational_day_id"] = operational_date(
        working["forecast_kst_dtm"]
    )
    working["operational_hour_index"] = (
        working["forecast_kst_dtm"].dt.hour - 1
    ) % 24
    group_columns = [
        "protocol_id",
        "target",
        "fold_id",
        "operational_day_id",
    ]
    profiles: list[dict[str, object]] = []
    diagnostics: list[dict[str, object]] = []
    for group_key, group in working.groupby(group_columns, sort=True, dropna=False):
        group = group.sort_values("operational_hour_index", kind="mergesort")
        duplicate = bool(group["forecast_kst_dtm"].duplicated().any())
        indices = set(group["operational_hour_index"].astype(int))
        anchor = group["anchor_prediction"].to_numpy(dtype=np.float64)
        capacity = group["capacity"].to_numpy(dtype=np.float64)
        gefs = group["gefs_wind_speed"].to_numpy(dtype=np.float64)
        if duplicate:
            reason = "DUPLICATE_TIMESTAMP"
        elif len(group) != 24 or indices != set(range(24)):
            reason = "INCOMPLETE_PROFILE"
        elif not np.isfinite(anchor).all() or not np.isfinite(capacity).all():
            reason = "NONFINITE_PARENT"
        elif np.any(capacity <= 0.0):
            reason = "NONPOSITIVE_CAPACITY"
        elif not np.isfinite(gefs).all():
            reason = "NONFINITE_GEFS"
        else:
            reason = "NONE"
        diagnostic = dict(zip(group_columns, group_key, strict=True))
        diagnostic.update(
            {
                "row_count": int(len(group)),
                "fallback_reason": reason,
                "parent_flat": bool(
                    reason == "NONE"
                    and np.std(anchor / capacity, ddof=0) < 1e-12
                ),
                "gefs_flat": bool(
                    reason == "NONE" and np.std(gefs, ddof=0) < 1e-12
                ),
                "parent_profile_std": float(
                    np.std(anchor / capacity, ddof=0)
                )
                if reason == "NONE"
                else float("nan"),
                "gefs_profile_std": float(np.std(gefs, ddof=0))
                if reason == "NONE"
                else float("nan"),
            }
        )
        diagnostics.append(diagnostic)
        if reason != "NONE":
            continue
        profiles.append(
            {
                **dict(zip(group_columns, group_key, strict=True)),
                "timestamps": tuple(
                    value.isoformat()
                    for value in group["forecast_kst_dtm"]
                ),
                "anchor_prediction_profile": anchor,
                "capacity_profile": capacity,
                "anchor_cf_profile": anchor / capacity,
                "gefs_profile": gefs,
            }
        )
    return pd.DataFrame(profiles), pd.DataFrame(diagnostics)


def build_phase_day_features(profiles: pd.DataFrame) -> pd.DataFrame:
    if profiles.empty:
        return pd.DataFrame(
            columns=[
                "protocol_id",
                "target",
                "fold_id",
                "operational_day_id",
                *PHASE_FEATURE_COLUMNS,
            ]
        )
    rows: list[dict[str, object]] = []
    for profile in profiles.itertuples(index=False):
        parent = np.asarray(profile.anchor_cf_profile, dtype=np.float64)
        gefs = np.asarray(profile.gefs_profile, dtype=np.float64)
        day = pd.Timestamp(profile.operational_day_id)
        angle = 2.0 * np.pi * day.dayofyear / 365.25
        values = np.concatenate(
            (
                summarize_parent_profile(parent),
                summarize_gefs_profile(gefs),
                np.asarray(
                    [_lag_correlation(parent, gefs, lag) for lag in range(-2, 3)]
                ),
                np.asarray([np.sin(angle), np.cos(angle)]),
            )
        )
        if values.shape != (43,) or not np.isfinite(values).all():
            raise ValueError("phase feature surface is not 43 finite values")
        row: dict[str, object] = {
            "protocol_id": profile.protocol_id,
            "target": profile.target,
            "fold_id": profile.fold_id,
            "operational_day_id": profile.operational_day_id,
        }
        row.update(
            {
                name: float(value)
                for name, value in zip(PHASE_FEATURE_COLUMNS, values, strict=True)
            }
        )
        rows.append(row)
    return pd.DataFrame(rows)
