"""Deterministic benefit classifier for bounded G1 corrections."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .state_reliability_contract import StateReliabilityConfig


@dataclass(frozen=True)
class StateReliabilityFit:
    estimator: Any | None
    training_row_count: int
    training_day_count: int
    positive_rate: float | None
    fallback_reason: str | None


def benefit_label(
    *,
    actual_residual_cf: np.ndarray,
    base_correction_cf: np.ndarray,
    tolerance: float,
) -> np.ndarray:
    residual = np.asarray(actual_residual_cf, dtype=np.float64)
    correction = np.asarray(base_correction_cf, dtype=np.float64)
    if residual.shape != correction.shape:
        raise ValueError("benefit label arrays have different shapes")
    if not np.isfinite(residual).all() or not np.isfinite(correction).all():
        raise ValueError("benefit label input is non-finite")
    identity_error = np.abs(residual)
    corrected_error = np.abs(residual - correction)
    return (corrected_error < identity_error - tolerance).astype(np.int8)


def probability_to_reliability(probability: np.ndarray) -> np.ndarray:
    values = np.asarray(probability, dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("benefit probability is non-finite")
    if (values < 0.0).any() or (values > 1.0).any():
        raise ValueError("benefit probability is outside [0, 1]")
    return np.clip(2.0 * values - 1.0, 0.0, 1.0)


def state_reliability_features(
    frame: pd.DataFrame,
    config: StateReliabilityConfig,
) -> pd.DataFrame:
    required = {
        "base_correction_cf",
        "parent_cf",
        "parent_delta_1h_cf",
        "parent_delta_2h_cf",
        "parent_curvature_cf",
        "hour_sin",
        "hour_cos",
        "month_sin",
        "month_cos",
        "gfs_wind_speed_10m",
        "ldaps_wind_speed_10m",
        "gfs_gust_surface",
        "wind_speed_10m_difference",
        "wind_vector_10m_distance",
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"state reliability features are incomplete: {missing}")
    result = frame.loc[
        :,
        [
            "base_correction_cf",
            "parent_cf",
            "parent_delta_1h_cf",
            "parent_delta_2h_cf",
            "parent_curvature_cf",
            "hour_sin",
            "hour_cos",
            "month_sin",
            "month_cos",
            "gfs_wind_speed_10m",
            "ldaps_wind_speed_10m",
            "gfs_gust_surface",
            "wind_speed_10m_difference",
            "wind_vector_10m_distance",
        ],
    ].copy()
    correction = result["base_correction_cf"]
    result["abs_base_correction_cf"] = np.abs(correction)
    result["correction_x_parent_cf"] = correction * result["parent_cf"]
    result["correction_x_month_sin"] = correction * result["month_sin"]
    result["correction_x_month_cos"] = correction * result["month_cos"]
    result["correction_x_wind_speed_difference"] = (
        correction * result["wind_speed_10m_difference"]
    )
    result["correction_x_gfs_wind_speed"] = (
        correction * result["gfs_wind_speed_10m"]
    )
    result = result.loc[:, config.feature_order]
    values = result.to_numpy(dtype=np.float64)
    if np.isinf(values).any():
        raise ValueError("state reliability feature contains infinity")
    if result.isna().all().any():
        raise ValueError("state reliability feature is entirely missing")
    return result


def _pipeline(config: StateReliabilityConfig) -> Pipeline:
    return Pipeline(
        steps=(
            ("imputer", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            (
                "model",
                LogisticRegression(
                    penalty="l2",
                    C=config.logistic_c,
                    solver=config.logistic_solver,
                    max_iter=config.logistic_max_iter,
                    class_weight=None,
                    random_state=0,
                ),
            ),
        )
    )


def fit_state_reliability(
    evidence: pd.DataFrame,
    config: StateReliabilityConfig,
) -> StateReliabilityFit:
    required = {
        "actual_cf",
        "parent_cf",
        "base_correction_cf",
        "is_official",
        "operational_day_id",
    }
    missing = sorted(required - set(evidence.columns))
    if missing:
        raise ValueError(f"state reliability evidence is incomplete: {missing}")
    eligible = evidence.loc[evidence["is_official"].astype(bool)].copy()
    row_count = int(len(eligible))
    day_count = int(eligible["operational_day_id"].nunique())
    if (
        row_count < config.minimum_history_rows
        or day_count < config.minimum_history_operational_days
    ):
        return StateReliabilityFit(
            estimator=None,
            training_row_count=row_count,
            training_day_count=day_count,
            positive_rate=None,
            fallback_reason="INSUFFICIENT_HISTORY",
        )
    numeric = eligible.loc[
        :, ["actual_cf", "parent_cf", "base_correction_cf"]
    ].to_numpy(dtype=np.float64)
    if not np.isfinite(numeric).all():
        raise ValueError("state reliability evidence is non-finite")
    labels = benefit_label(
        actual_residual_cf=(
            eligible["actual_cf"].to_numpy(dtype=np.float64)
            - eligible["parent_cf"].to_numpy(dtype=np.float64)
        ),
        base_correction_cf=eligible["base_correction_cf"].to_numpy(
            dtype=np.float64
        ),
        tolerance=config.benefit_label_tolerance,
    )
    if np.unique(labels).size < 2:
        return StateReliabilityFit(
            estimator=None,
            training_row_count=row_count,
            training_day_count=day_count,
            positive_rate=float(np.mean(labels)),
            fallback_reason="SINGLE_BENEFIT_CLASS",
        )
    estimator = _pipeline(config)
    estimator.fit(
        state_reliability_features(eligible, config),
        labels,
    )
    return StateReliabilityFit(
        estimator=estimator,
        training_row_count=row_count,
        training_day_count=day_count,
        positive_rate=float(np.mean(labels)),
        fallback_reason=None,
    )


def predict_state_reliability(
    fit: StateReliabilityFit,
    validation: pd.DataFrame,
    config: StateReliabilityConfig,
) -> np.ndarray:
    if fit.estimator is None:
        return np.zeros(len(validation), dtype=np.float64)
    probability = fit.estimator.predict_proba(
        state_reliability_features(validation, config)
    )[:, 1]
    return probability_to_reliability(probability)
