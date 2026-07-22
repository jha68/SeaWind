from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from features_gbdt_v2 import CAPACITY_KWH


def canonical_sha256(value: Any) -> str:
    encoded = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class WindowMasks:
    score_days: int
    w1_train: pd.Series
    w1_tune: pd.Series
    w1_score: pd.Series
    w2_train: pd.Series
    w2_tune: pd.Series
    w2_score: pd.Series
    outer_train_fit: pd.Series
    outer_tune: pd.Series
    outer_score: pd.Series
    boundaries: dict[str, str]
    coverage: dict[str, dict[str, Any]]


def _proxy_columns(features: pd.DataFrame) -> tuple[list[str], list[str], list[str]]:
    wind_suffixes = (
        "ws10_mean",
        "ws50_mean",
        "ws80_mean",
        "ws100_mean",
    )
    wind = [
        column
        for column in features.columns
        if column.lower().endswith(wind_suffixes)
        and column.startswith(("gfs_", "ldaps_"))
        and not any(
            token in column.lower()
            for token in ("pow", "ratio", "minus", "gust", "flag", "excess", "cutout")
        )
    ]
    disagreement = [
        column
        for column in (
            "forecast_disagreement",
            "forecast_disagreement_index",
            "forecast_disagreement_index_weighted",
        )
        if column in features.columns
    ]
    source = [
        column
        for column in features.columns
        if column.startswith(("gfs_", "ldaps_"))
    ]
    return wind, disagreement, source


def _row_proxy(frame: pd.DataFrame, columns: list[str]) -> pd.Series:
    if not columns:
        return pd.Series(np.nan, index=frame.index, dtype=float)
    numeric = (
        frame.loc[:, columns]
        .apply(pd.to_numeric, errors="coerce")
        .replace([np.inf, -np.inf], np.nan)
    )
    return numeric.median(axis=1, skipna=True)


def _row_wind_proxy(frame: pd.DataFrame, columns: list[str]) -> pd.Series:
    """Conservative regime proxy: highest physical wind-speed mean by source/grid."""
    if not columns:
        return pd.Series(np.nan, index=frame.index, dtype=float)
    numeric = (
        frame.loc[:, columns]
        .apply(pd.to_numeric, errors="coerce")
        .replace([np.inf, -np.inf], np.nan)
    )
    return numeric.max(axis=1, skipna=True)


def coverage_metrics(
    labels: pd.DataFrame,
    features: pd.DataFrame,
    mask: pd.Series,
    *,
    target: str,
    disagreement_threshold: float,
) -> dict[str, Any]:
    wind_columns, disagreement_columns, source_columns = _proxy_columns(features)
    actual = labels.loc[mask, target].astype(float)
    capacity = float(CAPACITY_KWH[target])
    eligible = actual.ge(capacity * 0.10)
    wind = _row_wind_proxy(features.loc[mask], wind_columns)
    disagreement = _row_proxy(features.loc[mask], disagreement_columns)
    if source_columns:
        source = (
            features.loc[mask, source_columns]
            .apply(pd.to_numeric, errors="coerce")
            .replace([np.inf, -np.inf], np.nan)
        )
        # Engineered conditional columns can be NaN by definition.  Treat a row
        # as a source-missing regime only when a material share is unavailable.
        source_missing = source.isna().mean(axis=1).ge(0.10)
    else:
        source_missing = pd.Series(False, index=actual.index)
    timestamps = pd.to_datetime(labels.loc[mask, "forecast_kst_dtm"])
    return {
        "rows": int(mask.sum()),
        "eligible_rows": int(eligible.sum()),
        "eligible_generation_mass_kwh": float(actual.loc[eligible].sum()),
        "low_wind_rows": int(wind.lt(4.0).sum()),
        "high_wind_rows": int(wind.ge(18.0).sum()),
        "source_missing_rows": int(source_missing.sum()),
        "high_disagreement_rows": int(disagreement.ge(disagreement_threshold).sum()),
        "month_composition": {
            str(month): int(count)
            for month, count in timestamps.dt.month.value_counts().sort_index().items()
        },
        "wind_proxy_column_count": len(wind_columns),
        "disagreement_proxy_column_count": len(disagreement_columns),
        "source_column_count": len(source_columns),
    }


def _coverage_pass(metrics: dict[str, Any], minimum: dict[str, Any]) -> bool:
    keys = {
        "rows": "minimum_score_rows",
        "eligible_rows": "minimum_eligible_rows",
        "eligible_generation_mass_kwh": "minimum_eligible_generation_mass_kwh",
        "low_wind_rows": "minimum_low_wind_rows",
        "high_wind_rows": "minimum_high_wind_rows",
        "high_disagreement_rows": "minimum_high_disagreement_rows",
    }
    return all(metrics[key] >= minimum[minimum_key] for key, minimum_key in keys.items())


def resolve_windows(
    labels: pd.DataFrame,
    full_features: pd.DataFrame,
    outer_train: pd.Series,
    outer_valid: pd.Series,
    *,
    target: str,
    selection_contract: dict[str, Any],
) -> WindowMasks:
    timestamps = pd.to_datetime(labels["forecast_kst_dtm"])
    if not outer_train.any() or not outer_valid.any():
        raise ValueError("outer fold masks must be non-empty")
    outer_end = timestamps.loc[outer_train].max() + pd.Timedelta(hours=1)
    tune_days = int(selection_contract["w1_tune_days"])
    coverage_minimum = selection_contract["coverage"]
    _, disagreement_columns, _ = _proxy_columns(full_features)
    outer_disagreement = _row_proxy(
        full_features.loc[outer_train], disagreement_columns
    )
    finite_disagreement = outer_disagreement.dropna()
    disagreement_threshold = (
        float(finite_disagreement.quantile(0.75))
        if len(finite_disagreement)
        else float("inf")
    )

    attempted: dict[str, Any] = {}
    for score_days_value in selection_contract["score_window_day_candidates"]:
        score_days = int(score_days_value)
        w2_score_start = outer_end - pd.Timedelta(days=score_days)
        w1_score_start = outer_end - pd.Timedelta(days=2 * score_days)
        w1_tune_start = w1_score_start - pd.Timedelta(days=tune_days)
        w1_train = outer_train & timestamps.lt(w1_tune_start)
        w1_tune = outer_train & timestamps.ge(w1_tune_start) & timestamps.lt(
            w1_score_start
        )
        w1_score = outer_train & timestamps.ge(w1_score_start) & timestamps.lt(
            w2_score_start
        )
        w2_train = outer_train & timestamps.lt(w1_score_start)
        w2_tune = w1_score.copy()
        w2_score = outer_train & timestamps.ge(w2_score_start) & timestamps.lt(
            outer_end
        )
        outer_train_fit = outer_train & timestamps.lt(w2_score_start)
        outer_tune = w2_score.copy()
        coverage = {
            "w1_score": coverage_metrics(
                labels,
                full_features,
                w1_score,
                target=target,
                disagreement_threshold=disagreement_threshold,
            ),
            "w2_score": coverage_metrics(
                labels,
                full_features,
                w2_score,
                target=target,
                disagreement_threshold=disagreement_threshold,
            ),
        }
        train_tune_ok = all(
            int(mask.sum()) >= minimum
            for mask, minimum in (
                (w1_train, 500),
                (w1_tune, 300),
                (w2_train, 500),
                (w2_tune, 300),
                (outer_train_fit, 500),
                (outer_tune, 300),
            )
        )
        coverage_ok = all(
            _coverage_pass(value, coverage_minimum) for value in coverage.values()
        )
        attempted[str(score_days)] = {
            "train_tune_ok": train_tune_ok,
            "coverage_ok": coverage_ok,
            "coverage": coverage,
        }
        if not train_tune_ok or not coverage_ok:
            continue
        boundaries = {
            "outer_train_end_exclusive": str(outer_end),
            "w1_train_end_exclusive": str(w1_tune_start),
            "w1_tune_start": str(w1_tune_start),
            "w1_tune_end_exclusive": str(w1_score_start),
            "w1_score_start": str(w1_score_start),
            "w1_score_end_exclusive": str(w2_score_start),
            "w2_train_end_exclusive": str(w1_score_start),
            "w2_tune_start": str(w1_score_start),
            "w2_tune_end_exclusive": str(w2_score_start),
            "w2_score_start": str(w2_score_start),
            "w2_score_end_exclusive": str(outer_end),
            "outer_fit_train_end_exclusive": str(w2_score_start),
            "outer_fit_tune_start": str(w2_score_start),
            "outer_fit_tune_end_exclusive": str(outer_end),
        }
        return WindowMasks(
            score_days=score_days,
            w1_train=w1_train,
            w1_tune=w1_tune,
            w1_score=w1_score,
            w2_train=w2_train,
            w2_tune=w2_tune,
            w2_score=w2_score,
            outer_train_fit=outer_train_fit,
            outer_tune=outer_tune,
            outer_score=outer_valid.copy(),
            boundaries=boundaries,
            coverage=coverage,
        )
    raise ValueError(
        "no xRFM inner-window length passed the frozen coverage gate: "
        + json.dumps(attempted, ensure_ascii=False, default=str)
    )


def mask_hash(labels: pd.DataFrame, mask: pd.Series) -> str:
    timestamps = pd.to_datetime(labels.loc[mask, "forecast_kst_dtm"]).dt.strftime(
        "%Y-%m-%d %H:%M:%S"
    )
    return canonical_sha256(timestamps.tolist())


__all__ = [
    "WindowMasks",
    "canonical_sha256",
    "coverage_metrics",
    "file_sha256",
    "mask_hash",
    "resolve_windows",
]
