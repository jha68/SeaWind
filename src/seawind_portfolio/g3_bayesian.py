"""Strictly-prior Bayesian residual variants for the G3 specialist."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import BayesianRidge

from .g3_contract import G3AdapterConfig


EMBEDDING_COLUMNS = tuple(f"embedding_{index:02d}" for index in range(64))


@dataclass(frozen=True)
class AdapterPrediction:
    variant: str
    feature_order: tuple[str, ...]
    source_row_count: int
    minimum_source_rows: int
    is_identity: bool
    fold_included: bool
    fallback_reason: str
    prior_mean: float
    feature_mean: np.ndarray
    feature_std: np.ndarray
    zero_variance_columns: tuple[str, ...]
    posterior_mean: np.ndarray
    epistemic_variance: np.ndarray
    noise_variance: float
    reliability: np.ndarray
    raw_correction: np.ndarray
    bounded_correction: np.ndarray
    candidate_cf: np.ndarray


def ablation_columns(
    variant: str,
    config: G3AdapterConfig,
) -> tuple[str, ...]:
    if config.component_state_schema != "PARENT_ONLY_AVAILABLE_STATE_V1":
        raise ValueError("unsupported frozen component-state schema")
    base = config.available_component_columns
    mapping = {
        "B1": base,
        "B2": (*base, "source_head_cf"),
        "B3": (*base, "source_head_cf", *EMBEDDING_COLUMNS),
        "B4": (*base, "source_head_cf", *EMBEDDING_COLUMNS),
    }
    try:
        return tuple(mapping[variant])
    except KeyError as exc:
        raise ValueError(f"unknown Bayesian variant: {variant}") from exc


def minimum_adapter_rows(
    variant: str,
    config: G3AdapterConfig,
) -> int:
    dimension = len(ablation_columns(variant, config))
    return max(config.minimum_adapter_rows_floor, 5 * dimension)


def bounded_posterior_delta(
    posterior_mean: np.ndarray,
    reliability: np.ndarray | None,
    *,
    cap: float,
) -> np.ndarray:
    mean = np.asarray(posterior_mean, dtype=np.float64)
    if not np.isfinite(mean).all() or not np.isfinite(cap) or cap <= 0.0:
        raise ValueError("bounded posterior inputs are non-finite")
    bounded = cap * np.tanh(mean / cap)
    if reliability is not None:
        shrinkage = np.asarray(reliability, dtype=np.float64)
        if (
            shrinkage.shape != mean.shape
            or not np.isfinite(shrinkage).all()
            or np.any((shrinkage < 0.0) | (shrinkage > 1.0))
        ):
            raise ValueError("Bayesian reliability is invalid")
        bounded = bounded * shrinkage
    return bounded


def _timestamps(frame: pd.DataFrame, role: str) -> pd.Series:
    if "forecast_kst_dtm" not in frame:
        raise ValueError(f"{role} is missing forecast_kst_dtm")
    values = pd.to_datetime(frame["forecast_kst_dtm"], errors="raise")
    if values.dt.tz is None:
        raise ValueError(f"{role} timestamps must be timezone-aware")
    return values.dt.tz_convert("Asia/Seoul")


def _finite_matrix(
    frame: pd.DataFrame,
    columns: tuple[str, ...],
    role: str,
) -> np.ndarray:
    missing = sorted(set(columns) - set(frame.columns))
    if missing:
        raise ValueError(f"{role} is missing Bayesian columns: {missing}")
    matrix = frame.loc[:, columns].to_numpy(dtype=np.float64)
    if not np.isfinite(matrix).all():
        raise ValueError(f"{role} Bayesian design is non-finite")
    return matrix


def _identity_result(
    variant: str,
    columns: tuple[str, ...],
    history: pd.DataFrame,
    validation: pd.DataFrame,
    minimum_rows: int,
    prior_mean: float,
) -> AdapterPrediction:
    parent = validation["parent_cf"].to_numpy(dtype=np.float64)
    zeros = np.zeros(len(validation), dtype=np.float64)
    return AdapterPrediction(
        variant=variant,
        feature_order=columns,
        source_row_count=len(history),
        minimum_source_rows=minimum_rows,
        is_identity=True,
        fold_included=True,
        fallback_reason="INSUFFICIENT_ADAPTER_SUPPORT",
        prior_mean=prior_mean,
        feature_mean=np.zeros(len(columns), dtype=np.float64),
        feature_std=np.ones(len(columns), dtype=np.float64),
        zero_variance_columns=(),
        posterior_mean=zeros,
        epistemic_variance=zeros,
        noise_variance=0.0,
        reliability=np.ones(len(validation), dtype=np.float64),
        raw_correction=zeros,
        bounded_correction=zeros,
        candidate_cf=parent.copy(),
    )


def fit_bayesian_variant(
    variant: str,
    history: pd.DataFrame,
    validation: pd.DataFrame,
    config: G3AdapterConfig,
) -> AdapterPrediction:
    columns = ablation_columns(variant, config)
    history_time = _timestamps(history, "adapter history")
    validation_time = _timestamps(validation, "adapter validation")
    if validation.empty:
        raise ValueError("Bayesian adapter requires non-empty validation")
    if not history.empty and history_time.max() >= validation_time.min():
        raise ValueError("Bayesian adapter history is not strictly-prior")
    history_design = _finite_matrix(history, columns, "adapter history")
    validation_design = _finite_matrix(
        validation, columns, "adapter validation"
    )
    if "actual_cf" not in history or "parent_cf" not in validation:
        raise ValueError("Bayesian adapter residual inputs are missing")
    actual = pd.to_numeric(history["actual_cf"], errors="coerce").to_numpy(
        dtype=np.float64
    )
    parent_history = pd.to_numeric(
        history["parent_cf"], errors="coerce"
    ).to_numpy(dtype=np.float64)
    parent_validation = pd.to_numeric(
        validation["parent_cf"], errors="coerce"
    ).to_numpy(dtype=np.float64)
    if not (
        np.isfinite(actual).all()
        and np.isfinite(parent_history).all()
        and np.isfinite(parent_validation).all()
    ):
        raise ValueError("Bayesian adapter residual state is non-finite")

    minimum_rows = minimum_adapter_rows(variant, config)
    if len(history) < minimum_rows:
        return _identity_result(
            variant,
            columns,
            history,
            validation,
            minimum_rows,
            config.prior_mean,
        )

    mean = history_design.mean(axis=0)
    std = history_design.std(axis=0, ddof=0)
    zero = std < 1e-8
    safe_std = std.copy()
    safe_std[zero] = 1.0
    standardized_history = (history_design - mean) / safe_std
    standardized_validation = (validation_design - mean) / safe_std
    standardized_history[:, zero] = 0.0
    standardized_validation[:, zero] = 0.0
    residual = actual - parent_history
    ridge_config = config.raw["bayesian_ridge"]
    model = BayesianRidge(
        max_iter=int(ridge_config["max_iter"]),
        tol=float(ridge_config["tol"]),
        alpha_1=float(ridge_config["alpha_1"]),
        alpha_2=float(ridge_config["alpha_2"]),
        lambda_1=float(ridge_config["lambda_1"]),
        lambda_2=float(ridge_config["lambda_2"]),
        fit_intercept=bool(ridge_config["fit_intercept"]),
        compute_score=bool(ridge_config["compute_score"]),
    )
    model.fit(standardized_history, residual)
    posterior_mean = model.predict(standardized_validation)
    epistemic = np.einsum(
        "ij,jk,ik->i",
        standardized_validation,
        model.sigma_,
        standardized_validation,
    )
    epistemic = np.maximum(epistemic, 0.0)
    noise = float(1.0 / model.alpha_)
    reliability = np.ones(len(validation), dtype=np.float64)
    if variant == "B4":
        reliability = noise / (noise + epistemic)
    bounded = bounded_posterior_delta(
        posterior_mean,
        reliability if variant == "B4" else None,
        cap=config.correction_cap_cf,
    )
    candidate = np.clip(parent_validation + bounded, 0.0, 1.0)
    if not (
        np.isfinite(posterior_mean).all()
        and np.isfinite(epistemic).all()
        and np.isfinite(noise)
        and np.isfinite(candidate).all()
    ):
        raise RuntimeError("Bayesian adapter produced non-finite prediction")
    return AdapterPrediction(
        variant=variant,
        feature_order=columns,
        source_row_count=len(history),
        minimum_source_rows=minimum_rows,
        is_identity=False,
        fold_included=True,
        fallback_reason="NONE",
        prior_mean=config.prior_mean,
        feature_mean=mean,
        feature_std=std,
        zero_variance_columns=tuple(
            column
            for column, is_zero in zip(columns, zero, strict=True)
            if is_zero
        ),
        posterior_mean=posterior_mean,
        epistemic_variance=epistemic,
        noise_variance=noise,
        reliability=reliability,
        raw_correction=posterior_mean,
        bounded_correction=bounded,
        candidate_cf=candidate,
    )
