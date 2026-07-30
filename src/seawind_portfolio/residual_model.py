"""Small deterministic regressors for bounded capacity-factor residuals."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import BayesianRidge, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

from .predictions import build_additive_prediction
from .residual_contract import ResidualAdapterConfig


@dataclass(frozen=True)
class ResidualFit:
    variant: str
    estimator: Any | None
    training_row_count: int
    training_day_count: int
    sample_weight_min: float
    sample_weight_max: float
    fallback_reason: str | None


def _validate_features(
    frame: pd.DataFrame,
    config: ResidualAdapterConfig,
) -> None:
    missing = sorted(set(config.feature_order) - set(frame.columns))
    if missing:
        raise ValueError(f"residual model state missing features: {missing}")
    values = frame.loc[:, config.feature_order].to_numpy(dtype=np.float64)
    if np.isinf(values).any():
        raise ValueError("residual model state contains infinity")
    all_missing = frame.loc[:, config.feature_order].isna().all()
    if all_missing.any():
        names = all_missing.index[all_missing].tolist()
        raise ValueError(f"residual training feature is entirely missing: {names}")


def _linear_pipeline(model: Any) -> Pipeline:
    return Pipeline(
        steps=(
            ("imputer", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            ("model", model),
        )
    )


def _spline_pipeline(config: ResidualAdapterConfig) -> Pipeline:
    linear = tuple(
        feature
        for feature in config.feature_order
        if feature not in config.spline_features
    )
    spline = Pipeline(
        steps=(
            ("imputer", SimpleImputer(strategy="median")),
            (
                "spline",
                SplineTransformer(
                    n_knots=config.spline_knots,
                    degree=config.spline_degree,
                    include_bias=False,
                ),
            ),
            ("scale", StandardScaler()),
        )
    )
    linear_pipe = Pipeline(
        steps=(
            ("imputer", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        )
    )
    preprocessor = ColumnTransformer(
        transformers=(
            ("spline", spline, list(config.spline_features)),
            ("linear", linear_pipe, list(linear)),
        ),
        remainder="drop",
    )
    return Pipeline(
        steps=(
            ("preprocess", preprocessor),
            ("model", Ridge(alpha=config.ridge_alpha)),
        )
    )


def _estimator(
    variant: str,
    config: ResidualAdapterConfig,
) -> Pipeline:
    if variant == "R1_LINEAR_RIDGE":
        return _linear_pipeline(Ridge(alpha=config.ridge_alpha))
    if variant == "R2_BAYESIAN_RIDGE":
        return _linear_pipeline(
            BayesianRidge(
                max_iter=300,
                tol=1e-6,
                fit_intercept=True,
                compute_score=False,
            )
        )
    if variant == "R3_ADDITIVE_SPLINE_RIDGE":
        return _spline_pipeline(config)
    raise ValueError(f"unknown residual variant: {variant}")


def fit_residual_variant(
    variant: str,
    history: pd.DataFrame,
    config: ResidualAdapterConfig,
) -> ResidualFit:
    if variant not in config.variants:
        raise ValueError(f"variant is not in frozen catalog: {variant}")
    required = {
        "actual_cf",
        "is_official",
        "parent_cf",
        "operational_day_id",
        *config.feature_order,
    }
    missing = sorted(required - set(history.columns))
    if missing:
        raise ValueError(f"residual training history is incomplete: {missing}")
    eligible = history.loc[history["is_official"].astype(bool)].copy()
    if eligible.empty:
        row_count = 0
        day_count = 0
    else:
        numeric = eligible.loc[
            :, ["actual_cf", "parent_cf"]
        ].to_numpy(dtype=np.float64)
        if not np.isfinite(numeric).all():
            raise ValueError("residual training label state is non-finite")
        supplied = eligible["actual_cf"].to_numpy(dtype=np.float64) >= 0.10
        if not supplied.all():
            raise ValueError("authorized official mask is inconsistent")
        _validate_features(eligible, config)
        row_count = int(len(eligible))
        day_count = int(eligible["operational_day_id"].nunique())
    if (
        row_count < config.minimum_history_rows
        or day_count < config.minimum_history_days
    ):
        return ResidualFit(
            variant=variant,
            estimator=None,
            training_row_count=row_count,
            training_day_count=day_count,
            sample_weight_min=0.0,
            sample_weight_max=0.0,
            fallback_reason="INSUFFICIENT_HISTORY",
        )
    actual_cf = eligible["actual_cf"].to_numpy(dtype=np.float64)
    mean_actual_cf = float(np.mean(actual_cf))
    if not np.isfinite(mean_actual_cf) or mean_actual_cf <= 0.0:
        raise ValueError("residual sample-weight denominator is invalid")
    sample_weight = np.clip(
        0.5 + 0.5 * actual_cf / mean_actual_cf,
        0.5,
        2.0,
    )
    response = actual_cf - eligible["parent_cf"].to_numpy(dtype=np.float64)
    estimator = _estimator(variant, config)
    estimator.fit(
        eligible.loc[:, config.feature_order],
        response,
        model__sample_weight=sample_weight,
    )
    return ResidualFit(
        variant=variant,
        estimator=estimator,
        training_row_count=row_count,
        training_day_count=day_count,
        sample_weight_min=float(np.min(sample_weight)),
        sample_weight_max=float(np.max(sample_weight)),
        fallback_reason=None,
    )


def _raw_prediction(
    fit: ResidualFit,
    validation: pd.DataFrame,
    config: ResidualAdapterConfig,
) -> tuple[np.ndarray, np.ndarray | None]:
    if fit.estimator is None:
        return np.zeros(len(validation), dtype=np.float64), None
    features = validation.loc[:, config.feature_order]
    if fit.variant == "R2_BAYESIAN_RIDGE":
        transformed = features
        for _, transformer in fit.estimator.steps[:-1]:
            transformed = transformer.transform(transformed)
        model = fit.estimator.named_steps["model"]
        raw, standard_deviation = model.predict(
            transformed,
            return_std=True,
        )
        return (
            np.asarray(raw, dtype=np.float64),
            np.asarray(standard_deviation, dtype=np.float64),
        )
    return (
        np.asarray(fit.estimator.predict(features), dtype=np.float64),
        None,
    )


def predict_residual_variant(
    fit: ResidualFit,
    validation: pd.DataFrame,
    config: ResidualAdapterConfig,
) -> tuple[pd.DataFrame, dict[str, object]]:
    _validate_features(validation, config)
    required = {
        "protocol_id",
        "target",
        "fold_id",
        "forecast_kst_dtm",
        "capacity",
        "anchor_prediction",
    }
    missing = sorted(required - set(validation.columns))
    if missing:
        raise ValueError(f"residual validation state is incomplete: {missing}")
    raw_cf, predictive_std = _raw_prediction(fit, validation, config)
    if not np.isfinite(raw_cf).all():
        raise ValueError("residual model produced non-finite correction")
    bounded_cf = np.clip(
        raw_cf,
        -config.correction_cap_cf,
        config.correction_cap_cf,
    )
    capacity = validation["capacity"].to_numpy(dtype=np.float64)
    request = validation.loc[
        :,
        [
            "protocol_id",
            "target",
            "fold_id",
            "forecast_kst_dtm",
            "capacity",
            "anchor_prediction",
        ],
    ].copy()
    request["raw_correction"] = raw_cf * capacity
    request["bounded_correction"] = bounded_cf * capacity
    prediction = build_additive_prediction(request)
    diagnostics: dict[str, object] = {
        "variant": fit.variant,
        "history_row_count": fit.training_row_count,
        "history_day_count": fit.training_day_count,
        "fallback_reason": fit.fallback_reason,
        "cap_hit_count": int(
            np.count_nonzero(np.abs(raw_cf) > config.correction_cap_cf)
        ),
        "mean_absolute_correction_cf": float(np.mean(np.abs(bounded_cf))),
        "predictive_std_mean": (
            None
            if predictive_std is None
            else float(np.mean(predictive_std))
        ),
    }
    return prediction, diagnostics
