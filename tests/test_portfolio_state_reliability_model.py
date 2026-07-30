from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from seawind_portfolio.state_reliability_contract import (
    load_state_reliability_config,
)
from seawind_portfolio.state_reliability_model import (
    benefit_label,
    fit_state_reliability,
    probability_to_reliability,
    state_reliability_features,
)


CONFIG = load_state_reliability_config(
    Path("configs/portfolio_t2_g1_state_reliability_v1.json")
)


def _evidence(days: int = 20) -> pd.DataFrame:
    timestamp = pd.date_range(
        "2023-01-01 01:00",
        periods=days * 24,
        freq="h",
        tz="Asia/Seoul",
    )
    correction = np.where(np.arange(len(timestamp)) % 2 == 0, 0.02, -0.02)
    residual = np.where(np.arange(len(timestamp)) % 4 < 2, correction, -correction)
    frame = pd.DataFrame(
        {
            "forecast_kst_dtm": timestamp,
            "operational_day_id": (
                timestamp - pd.Timedelta(hours=1)
            ).strftime("%Y-%m-%d"),
            "actual_cf": 0.3 + residual,
            "is_official": True,
            "parent_cf": 0.3,
            "base_correction_cf": correction,
            "parent_delta_1h_cf": 0.0,
            "parent_delta_2h_cf": 0.0,
            "parent_curvature_cf": 0.0,
            "hour_sin": np.sin(2 * np.pi * timestamp.hour / 24),
            "hour_cos": np.cos(2 * np.pi * timestamp.hour / 24),
            "month_sin": 0.0,
            "month_cos": 1.0,
            "gfs_wind_speed_10m": np.linspace(1.0, 5.0, len(timestamp)),
            "ldaps_wind_speed_10m": 4.0,
            "gfs_gust_surface": 6.0,
            "wind_speed_10m_difference": -2.0,
            "wind_vector_10m_distance": 3.0,
        }
    )
    return frame


def test_benefit_label_requires_strict_error_improvement():
    result = benefit_label(
        actual_residual_cf=np.array([0.02, -0.02, 0.01]),
        base_correction_cf=np.array([0.02, 0.02, 0.02]),
        tolerance=CONFIG.benefit_label_tolerance,
    )

    assert result.tolist() == [1, 0, 0]


def test_probability_mapping_has_identity_below_half():
    result = probability_to_reliability(
        np.array([0.25, 0.5, 0.75, 1.0])
    )

    assert np.allclose(result, [0.0, 0.0, 0.5, 1.0])


def test_state_features_include_frozen_interactions():
    transformed = state_reliability_features(_evidence(1), CONFIG)

    assert tuple(transformed.columns) == CONFIG.feature_order
    assert np.allclose(
        transformed["correction_x_parent_cf"],
        transformed["base_correction_cf"] * transformed["parent_cf"],
    )


def test_state_reliability_fit_is_finite_and_bounded():
    evidence = _evidence()

    fitted = fit_state_reliability(evidence, CONFIG)
    probability = fitted.estimator.predict_proba(
        state_reliability_features(evidence.iloc[:10], CONFIG)
    )[:, 1]
    reliability = probability_to_reliability(probability)

    assert fitted.fallback_reason is None
    assert np.isfinite(reliability).all()
    assert ((reliability >= 0.0) & (reliability <= 1.0)).all()


def test_insufficient_state_support_is_identity():
    fitted = fit_state_reliability(_evidence(5), CONFIG)

    assert fitted.estimator is None
    assert fitted.fallback_reason == "INSUFFICIENT_HISTORY"
