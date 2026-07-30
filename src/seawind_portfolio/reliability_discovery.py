"""Strictly-prior F1 discovery for seasonal correction reliability."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .predictions import PREDICTION_KEY
from .reliability_contract import ReliabilityConfig, season_for_month
from .reliability_model import (
    apply_seasonal_reliability,
    fit_seasonal_reliability,
)


def _kst(series: pd.Series) -> pd.Series:
    values = pd.to_datetime(series, errors="raise")
    if values.dt.tz is None:
        return values.dt.tz_localize("Asia/Seoul")
    return values.dt.tz_convert("Asia/Seoul")


def _primary_evidence(
    base_prediction: pd.DataFrame,
    context: pd.DataFrame,
    authorized_labels: pd.DataFrame,
    config: ReliabilityConfig,
) -> pd.DataFrame:
    primary_base = base_prediction.loc[
        base_prediction["target"].astype(str).eq(config.primary_target)
    ].copy()
    primary_context = context.loc[
        context["target"].astype(str).eq(config.primary_target),
        [*PREDICTION_KEY, "capacity", "operational_day_id", "parent_cf"],
    ].copy()
    labels = authorized_labels.loc[
        authorized_labels["target"].astype(str).eq(config.primary_target)
    ].copy()
    for frame in (primary_base, primary_context, labels):
        frame["forecast_kst_dtm"] = _kst(frame["forecast_kst_dtm"])
        if frame.duplicated(list(PREDICTION_KEY)).any():
            raise ValueError("reliability F1 source has duplicate keys")
    evidence = primary_base.merge(
        primary_context,
        on=list(PREDICTION_KEY),
        how="inner",
        validate="one_to_one",
    ).merge(
        labels.loc[:, [*PREDICTION_KEY, "actual_cf", "is_official"]],
        on=list(PREDICTION_KEY),
        how="inner",
        validate="one_to_one",
    )
    if (
        len(evidence) != len(primary_base)
        or len(evidence) != len(primary_context)
        or len(evidence) != len(labels)
    ):
        raise ValueError("reliability F1 source key coverage differs")
    evidence["base_correction_cf"] = (
        evidence["bounded_correction"].to_numpy(dtype=np.float64)
        / evidence["capacity"].to_numpy(dtype=np.float64)
    )
    evidence["actual_residual_cf"] = (
        evidence["actual_cf"].to_numpy(dtype=np.float64)
        - evidence["parent_cf"].to_numpy(dtype=np.float64)
    )
    evidence["season"] = [
        season_for_month(int(month))
        for month in evidence["forecast_kst_dtm"].dt.month
    ]
    return evidence.sort_values(
        ["forecast_kst_dtm"],
        kind="mergesort",
        ignore_index=True,
    )


def run_reliability_f1_walk_forward(
    base_prediction: pd.DataFrame,
    authorized_context: pd.DataFrame,
    authorized_labels: pd.DataFrame,
    config: ReliabilityConfig,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    evidence = _primary_evidence(
        base_prediction,
        authorized_context,
        authorized_labels,
        config,
    )
    day_counts = evidence.groupby("operational_day_id", sort=True).size()
    complete_days = tuple(
        str(day) for day, count in day_counts.items() if int(count) == 24
    )
    complete_set = set(complete_days)
    reliability_parts: list[pd.DataFrame] = []
    diagnostics: list[dict[str, object]] = []
    complete_index = 0
    for operational_day_id, validation in evidence.groupby(
        "operational_day_id",
        sort=True,
    ):
        validation = validation.sort_values("forecast_kst_dtm")
        is_complete = str(operational_day_id) in complete_set
        if is_complete:
            stage_id = (
                "F1_SCREEN"
                if complete_index < config.screen_complete_days
                else "F1_DISCOVERY"
            )
            complete_index += 1
        else:
            stage_id = "IDENTITY_BOUNDARY"
        validation_start = validation["forecast_kst_dtm"].min()
        history = evidence.loc[
            evidence["operational_day_id"].astype(str).isin(complete_set)
            & evidence["forecast_kst_dtm"].lt(validation_start)
        ].copy()
        fitted = fit_seasonal_reliability(history, config)
        row_reliability = np.zeros(len(validation), dtype=np.float64)
        if is_complete:
            row_reliability = np.asarray(
                [
                    fitted[str(season)].reliability
                    for season in validation["season"]
                ],
                dtype=np.float64,
            )
        reliability_part = validation.loc[:, list(PREDICTION_KEY)].copy()
        reliability_part["reliability"] = row_reliability
        reliability_parts.append(reliability_part)
        current_seasons = tuple(
            sorted(set(validation["season"].astype(str)))
        )
        current_fit = [fitted[season] for season in current_seasons]
        fallback_reasons = {
            item.fallback_reason
            for item in current_fit
            if item.fallback_reason is not None
        }
        diagnostics.append(
            {
                "target": config.primary_target,
                "fold_id": str(validation["fold_id"].iloc[0]),
                "operational_day_id": str(operational_day_id),
                "stage_id": stage_id,
                "season": ",".join(current_seasons),
                "validation_start": validation_start.isoformat(),
                "history_max_timestamp": (
                    None
                    if history.empty
                    else history["forecast_kst_dtm"].max().isoformat()
                ),
                "season_official_rows": min(
                    item.official_rows for item in current_fit
                ),
                "season_operational_days": min(
                    item.operational_days for item in current_fit
                ),
                "reliability_min": float(np.min(row_reliability)),
                "reliability_max": float(np.max(row_reliability)),
                "reliability_mean": float(np.mean(row_reliability)),
                "fallback_reason": (
                    "INCOMPLETE_OPERATIONAL_DAY"
                    if not is_complete
                    else (
                        None
                        if not fallback_reasons
                        else ",".join(sorted(fallback_reasons))
                    )
                ),
                "fold_included": True,
            }
        )
    reliability = pd.concat(reliability_parts, ignore_index=True)
    base = base_prediction.copy()
    base["_row_order"] = np.arange(len(base))
    base = base.merge(
        reliability,
        on=list(PREDICTION_KEY),
        how="left",
        validate="one_to_one",
    ).sort_values("_row_order")
    base["reliability"] = base["reliability"].fillna(0.0)
    prediction = apply_seasonal_reliability(
        base.drop(columns=["_row_order", "reliability"]),
        authorized_context,
        primary_target=config.primary_target,
        reliability_by_row=base["reliability"].to_numpy(dtype=np.float64),
    )
    return prediction, pd.DataFrame(diagnostics)
