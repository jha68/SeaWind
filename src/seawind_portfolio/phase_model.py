"""Shift labels and strictly-prior multinomial phase classifier."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from .phase_features import PHASE_FEATURE_COLUMNS


class PhaseModelConfig(Protocol):
    shifts: tuple[int, ...]
    action_minimum_gain: float
    action_label_tie_tolerance: float
    minimum_official_rows_per_day: int
    prior_source_days: int
    logistic_c: float
    solver: str


@dataclass(frozen=True)
class EvaluationDay:
    anchor_cf: np.ndarray
    actual_cf: np.ndarray
    is_official: np.ndarray


@dataclass(frozen=True)
class ActionLabel:
    action: int | None
    status: str
    action_scores: tuple[tuple[int, float], ...]


@dataclass(frozen=True)
class PhaseFit:
    is_identity: bool
    fallback_reason: str
    feature_mean: np.ndarray
    feature_std: np.ndarray
    zero_variance_columns: tuple[str, ...]
    model: LogisticRegression | None
    model_classes: tuple[int, ...]
    source_day_count: int
    training_end: pd.Timestamp | None


def shift_profile(anchor: np.ndarray, shift: int) -> np.ndarray:
    values = np.asarray(anchor, dtype=np.float64)
    if values.ndim != 1:
        raise ValueError("anchor profile must be one-dimensional")
    if abs(shift) >= len(values):
        raise ValueError("shift magnitude must be smaller than profile length")
    shifted = values.copy()
    if shift > 0:
        shifted[shift:] = values[:-shift]
    elif shift < 0:
        magnitude = -shift
        shifted[:-magnitude] = values[magnitude:]
    return shifted


def _day_total(
    actual_cf: np.ndarray,
    prediction_cf: np.ndarray,
    official: np.ndarray,
) -> float:
    actual = actual_cf[official]
    prediction = prediction_cf[official]
    error_rate = np.abs(prediction - actual)
    one_minus_nmae = 1.0 - float(np.mean(error_rate))
    units = np.select(
        [error_rate <= 0.06, error_rate <= 0.08],
        [4.0, 3.0],
        default=0.0,
    )
    denominator = float(np.sum(actual * 4.0))
    ficr = float(np.sum(actual * units) / denominator) if denominator > 0 else 0.0
    return 0.5 * one_minus_nmae + 0.5 * ficr


def choose_action_label(
    day: EvaluationDay,
    config: PhaseModelConfig,
) -> ActionLabel:
    anchor = np.asarray(day.anchor_cf, dtype=np.float64)
    actual = np.asarray(day.actual_cf, dtype=np.float64)
    official = np.asarray(day.is_official, dtype=bool)
    if (
        anchor.shape != (24,)
        or actual.shape != (24,)
        or official.shape != (24,)
    ):
        raise ValueError("action label requires aligned 24-row day profiles")
    if not np.isfinite(anchor).all() or not np.isfinite(actual).all():
        raise ValueError("action label profiles must be finite")
    if int(official.sum()) < config.minimum_official_rows_per_day:
        return ActionLabel(None, "NOT_ELIGIBLE_DAY", ())
    scores = tuple(
        (
            int(shift),
            _day_total(actual, shift_profile(anchor, int(shift)), official),
        )
        for shift in config.shifts
    )
    by_action = dict(scores)
    identity_score = by_action[0]
    best_score = max(by_action.values())
    if (
        best_score - identity_score <= config.action_label_tie_tolerance
        or best_score - identity_score < config.action_minimum_gain
    ):
        return ActionLabel(0, "ELIGIBLE", scores)
    best_actions = [
        action
        for action, score in scores
        if best_score - score <= config.action_label_tie_tolerance
    ]
    if 0 in best_actions:
        action = 0
    else:
        action = sorted(best_actions, key=lambda item: (abs(item), item))[0]
    return ActionLabel(action, "ELIGIBLE", scores)


def _identity_fit(reason: str, source_days: int) -> PhaseFit:
    dimension = len(PHASE_FEATURE_COLUMNS)
    return PhaseFit(
        is_identity=True,
        fallback_reason=reason,
        feature_mean=np.zeros(dimension, dtype=np.float64),
        feature_std=np.ones(dimension, dtype=np.float64),
        zero_variance_columns=(),
        model=None,
        model_classes=(0,),
        source_day_count=source_days,
        training_end=None,
    )


def fit_phase_classifier(
    history: pd.DataFrame,
    config: PhaseModelConfig,
    *,
    validation_start: pd.Timestamp,
) -> PhaseFit:
    required = {"operational_day_id", "action_label", *PHASE_FEATURE_COLUMNS}
    missing = sorted(required - set(history.columns))
    if missing:
        raise ValueError(f"phase history missing columns: {missing}")
    days = pd.to_datetime(history["operational_day_id"], errors="raise")
    cutoff = pd.Timestamp(validation_start)
    if cutoff.tzinfo is not None:
        cutoff = cutoff.tz_localize(None)
    if days.dt.tz is not None:
        days = days.dt.tz_localize(None)
    if (days >= cutoff).any():
        raise ValueError(
            "phase standardization and fit require strictly-prior history"
        )
    source_days = int(days.nunique())
    if source_days < config.prior_source_days:
        return _identity_fit("INSUFFICIENT_PRIOR_DAYS", source_days)
    labels = history["action_label"].to_numpy(dtype=np.int64)
    classes = tuple(int(value) for value in np.unique(labels))
    if len(classes) < 2:
        return _identity_fit("INSUFFICIENT_ACTION_CLASSES", source_days)
    features = history.loc[:, PHASE_FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    if not np.isfinite(features).all():
        raise ValueError("phase training features contain non-finite values")
    mean = np.mean(features, axis=0)
    std = np.std(features, axis=0, ddof=0)
    zero_mask = std < 1e-12
    safe_std = std.copy()
    safe_std[zero_mask] = 1.0
    standardized = (features - mean) / safe_std
    standardized[:, zero_mask] = 0.0
    model = LogisticRegression(
        C=config.logistic_c,
        penalty="l2",
        solver=config.solver,
        max_iter=1000,
        random_state=0,
    )
    model.fit(standardized, labels)
    return PhaseFit(
        is_identity=False,
        fallback_reason="NONE",
        feature_mean=mean,
        feature_std=safe_std,
        zero_variance_columns=tuple(
            name
            for name, is_zero in zip(
                PHASE_FEATURE_COLUMNS, zero_mask, strict=True
            )
            if is_zero
        ),
        model=model,
        model_classes=tuple(int(value) for value in model.classes_),
        source_day_count=source_days,
        training_end=days.max(),
    )


def predict_shift_probabilities(
    model: PhaseFit,
    features: pd.DataFrame,
    config: PhaseModelConfig,
) -> np.ndarray:
    values = features.loc[:, PHASE_FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("phase prediction features contain non-finite values")
    output = np.zeros((len(features), len(config.shifts)), dtype=np.float64)
    action_index = {action: index for index, action in enumerate(config.shifts)}
    if model.is_identity:
        output[:, action_index[0]] = 1.0
        return output
    assert model.model is not None
    standardized = (values - model.feature_mean) / model.feature_std
    zero_indices = [
        PHASE_FEATURE_COLUMNS.index(name)
        for name in model.zero_variance_columns
    ]
    if zero_indices:
        standardized[:, zero_indices] = 0.0
    observed = model.model.predict_proba(standardized)
    for column, action in enumerate(model.model_classes):
        output[:, action_index[action]] = observed[:, column]
    return output

