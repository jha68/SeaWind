"""Closed-form seasonal reliability shrinkage for a bounded correction."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .predictions import PREDICTION_KEY, build_additive_prediction
from .reliability_contract import ReliabilityConfig


@dataclass(frozen=True)
class SeasonReliability:
    season: str
    reliability: float
    official_rows: int
    operational_days: int
    numerator: float
    denominator: float
    fallback_reason: str | None


def fit_seasonal_reliability(
    evidence: pd.DataFrame,
    config: ReliabilityConfig,
) -> dict[str, SeasonReliability]:
    required = {
        "season",
        "operational_day_id",
        "base_correction_cf",
        "actual_residual_cf",
        "is_official",
    }
    missing = sorted(required - set(evidence.columns))
    if missing:
        raise ValueError(f"reliability evidence is incomplete: {missing}")
    result: dict[str, SeasonReliability] = {}
    for season in config.season_order:
        rows = evidence.loc[
            evidence["season"].astype(str).eq(season)
            & evidence["is_official"].astype(bool)
        ].copy()
        official_rows = int(len(rows))
        operational_days = int(rows["operational_day_id"].nunique())
        if (
            official_rows < config.minimum_season_official_rows
            or operational_days < config.minimum_season_operational_days
        ):
            result[season] = SeasonReliability(
                season=season,
                reliability=0.0,
                official_rows=official_rows,
                operational_days=operational_days,
                numerator=0.0,
                denominator=0.0,
                fallback_reason="INSUFFICIENT_SEASON_SUPPORT",
            )
            continue
        correction = rows["base_correction_cf"].to_numpy(
            dtype=np.float64
        )
        residual = rows["actual_residual_cf"].to_numpy(dtype=np.float64)
        if not np.isfinite(correction).all() or not np.isfinite(
            residual
        ).all():
            raise ValueError("reliability evidence contains non-finite values")
        numerator = float(
            np.dot(correction, residual)
            + config.prior_precision * config.prior_reliability
        )
        denominator = float(
            np.dot(correction, correction) + config.prior_precision
        )
        if denominator <= 0.0 or not np.isfinite(denominator):
            raise ValueError("reliability denominator is invalid")
        lower, upper = config.reliability_bounds
        reliability = float(np.clip(numerator / denominator, lower, upper))
        result[season] = SeasonReliability(
            season=season,
            reliability=reliability,
            official_rows=official_rows,
            operational_days=operational_days,
            numerator=numerator,
            denominator=denominator,
            fallback_reason=None,
        )
    return result


def apply_seasonal_reliability(
    base_prediction: pd.DataFrame,
    authorized_context: pd.DataFrame,
    *,
    primary_target: str,
    reliability_by_row: np.ndarray,
) -> pd.DataFrame:
    if len(reliability_by_row) != len(base_prediction):
        raise ValueError("row reliability length differs from prediction")
    reliability = np.asarray(reliability_by_row, dtype=np.float64)
    if (
        not np.isfinite(reliability).all()
        or (reliability < 0.0).any()
        or (reliability > 1.0).any()
    ):
        raise ValueError("row reliability must be finite in [0, 1]")
    context = authorized_context.loc[:, [*PREDICTION_KEY, "capacity"]]
    if context.duplicated(list(PREDICTION_KEY)).any():
        raise ValueError("reliability context has duplicate keys")
    base = base_prediction.copy()
    base["_row_order"] = np.arange(len(base))
    merged = base.merge(
        context,
        on=list(PREDICTION_KEY),
        how="inner",
        validate="one_to_one",
    ).sort_values("_row_order")
    if len(merged) != len(base):
        raise ValueError("reliability context key coverage differs")
    merged["_reliability"] = reliability[merged["_row_order"].to_numpy()]
    primary = merged["target"].astype(str).eq(primary_target)
    request = merged.loc[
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
    request["raw_correction"] = 0.0
    request["bounded_correction"] = 0.0
    request.loc[primary, "raw_correction"] = (
        merged.loc[primary, "bounded_correction"].to_numpy(dtype=np.float64)
        * merged.loc[primary, "_reliability"].to_numpy(dtype=np.float64)
    )
    request.loc[primary, "bounded_correction"] = request.loc[
        primary,
        "raw_correction",
    ]
    return build_additive_prediction(request)
