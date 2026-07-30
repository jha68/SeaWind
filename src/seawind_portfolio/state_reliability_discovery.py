"""Strictly-prior F1 discovery for state-dependent reliability."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .predictions import PREDICTION_KEY
from .reliability_model import apply_seasonal_reliability
from .state_reliability_contract import StateReliabilityConfig
from .state_reliability_model import (
    fit_state_reliability,
    predict_state_reliability,
)


def _kst(series: pd.Series) -> pd.Series:
    values = pd.to_datetime(series, errors="raise")
    if values.dt.tz is None:
        return values.dt.tz_localize("Asia/Seoul")
    return values.dt.tz_convert("Asia/Seoul")


def primary_state_evidence(
    base_prediction: pd.DataFrame,
    context: pd.DataFrame,
    authorized_labels: pd.DataFrame,
    config: StateReliabilityConfig,
) -> pd.DataFrame:
    base = base_prediction.loc[
        base_prediction["target"].astype(str).eq(config.primary_target)
    ].copy()
    state = context.loc[
        context["target"].astype(str).eq(config.primary_target)
    ].copy()
    labels = authorized_labels.loc[
        authorized_labels["target"].astype(str).eq(config.primary_target)
    ].copy()
    for frame in (base, state, labels):
        frame["forecast_kst_dtm"] = _kst(frame["forecast_kst_dtm"])
        if frame.duplicated(list(PREDICTION_KEY)).any():
            raise ValueError("state reliability source contains duplicate keys")
    evidence = base.merge(
        state,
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
        len(evidence) != len(base)
        or len(evidence) != len(state)
        or len(evidence) != len(labels)
    ):
        raise ValueError("state reliability source key coverage differs")
    evidence["base_correction_cf"] = (
        evidence["bounded_correction"].to_numpy(dtype=np.float64)
        / evidence["capacity"].to_numpy(dtype=np.float64)
    )
    return evidence.sort_values(
        ["forecast_kst_dtm"],
        kind="mergesort",
        ignore_index=True,
    )


def run_state_reliability_f1_walk_forward(
    base_prediction: pd.DataFrame,
    authorized_context: pd.DataFrame,
    authorized_labels: pd.DataFrame,
    config: StateReliabilityConfig,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    evidence = primary_state_evidence(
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
    q_parts: list[pd.DataFrame] = []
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
        fit = fit_state_reliability(history, config)
        reliability = (
            predict_state_reliability(fit, validation, config)
            if is_complete
            else np.zeros(len(validation), dtype=np.float64)
        )
        part = validation.loc[:, list(PREDICTION_KEY)].copy()
        part["reliability"] = reliability
        q_parts.append(part)
        diagnostics.append(
            {
                "target": config.primary_target,
                "fold_id": str(validation["fold_id"].iloc[0]),
                "operational_day_id": str(operational_day_id),
                "stage_id": stage_id,
                "validation_start": validation_start,
                "history_max_timestamp": (
                    pd.NaT
                    if history.empty
                    else history["forecast_kst_dtm"].max()
                ),
                "history_official_rows": fit.training_row_count,
                "history_operational_days": fit.training_day_count,
                "positive_rate": fit.positive_rate,
                "reliability_min": float(np.min(reliability)),
                "reliability_max": float(np.max(reliability)),
                "reliability_mean": float(np.mean(reliability)),
                "fallback_reason": (
                    "INCOMPLETE_OPERATIONAL_DAY"
                    if not is_complete
                    else fit.fallback_reason
                ),
                "fold_included": True,
            }
        )
    reliability = pd.concat(q_parts, ignore_index=True)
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
