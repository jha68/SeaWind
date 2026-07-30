"""Post-freeze dual stability for state-dependent reliability."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from .predictions import PREDICTION_KEY
from .reliability_model import apply_seasonal_reliability
from .reliability_stability import collapse_nested_history
from .residual_stability import evaluate_residual_dual_stability
from .state_reliability_confirmation import (
    _primary_validation,
    _validate_policy,
)
from .state_reliability_contract import StateReliabilityConfig
from .state_reliability_discovery import primary_state_evidence
from .state_reliability_model import (
    fit_state_reliability,
    predict_state_reliability,
)


def _kst(value: object) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is None:
        return timestamp.tz_localize("Asia/Seoul")
    return timestamp.tz_convert("Asia/Seoul")


def _kst_frame(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    values = pd.to_datetime(result["forecast_kst_dtm"], errors="raise")
    if values.dt.tz is None:
        values = values.dt.tz_localize("Asia/Seoul")
    else:
        values = values.dt.tz_convert("Asia/Seoul")
    result["forecast_kst_dtm"] = values
    return result


def validate_dual_protocol_contract(
    protocol_schema: Mapping[str, object],
) -> Mapping[str, object]:
    dual = protocol_schema.get("dual_protocol")
    if not isinstance(dual, Mapping):
        raise ValueError("dual protocol schema is missing")
    if (
        dual.get("role") != "POST_FREEZE_STABILITY_GUARD"
        or int(dual.get("independent_confirmation_count", -1)) != 0
    ):
        raise ValueError("dual stability role or independence contract changed")
    return dual


def run_state_reliability_dual_stability(
    history_base_prediction: pd.DataFrame,
    history_context: pd.DataFrame,
    authorized_training_labels: pd.DataFrame,
    current_base_prediction: pd.DataFrame,
    current_context: pd.DataFrame,
    config: StateReliabilityConfig,
    selection: Mapping[str, object],
    protocol_schema: Mapping[str, object],
    *,
    protocols: Sequence[str] = ("canonical", "recent"),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    _validate_policy(selection, config)
    dual = validate_dual_protocol_contract(protocol_schema)
    history = collapse_nested_history(history_base_prediction)
    history_context = _kst_frame(history_context)
    labels = _kst_frame(authorized_training_labels)
    current = _kst_frame(current_base_prediction)
    current_context = _kst_frame(current_context)
    predictions: list[pd.DataFrame] = []
    diagnostics: list[dict[str, object]] = []
    for protocol_id in protocols:
        protocol = dual.get(protocol_id)
        if not isinstance(protocol, Mapping):
            raise ValueError(f"{protocol_id} stability schema is missing")
        gap = pd.Timedelta(hours=int(protocol["gap_hours"]))
        windows = protocol.get("windows_half_open")
        if not isinstance(windows, list):
            raise ValueError(f"{protocol_id} stability windows are missing")
        for raw_window in windows:
            if not isinstance(raw_window, list) or len(raw_window) != 3:
                raise ValueError("dual stability window is malformed")
            fold_id = str(raw_window[0])
            validation_start = _kst(raw_window[1])
            validation_end = _kst(raw_window[2])
            training_cutoff = validation_start - gap
            validation_base = current.loc[
                current["protocol_id"].astype(str).eq(protocol_id)
                & current["fold_id"].astype(str).eq(fold_id)
            ].copy()
            if validation_base.empty:
                raise ValueError(
                    f"dual validation is empty: {protocol_id}/{fold_id}"
                )
            timestamp = validation_base["forecast_kst_dtm"]
            if (
                timestamp.lt(validation_start).any()
                or timestamp.ge(validation_end).any()
            ):
                raise ValueError("dual validation is outside frozen window")
            validation_context = current_context.loc[
                current_context["protocol_id"].astype(str).eq(protocol_id)
                & current_context["fold_id"].astype(str).eq(fold_id)
            ].copy()
            history_fold = history.loc[
                history["target"].astype(str).eq(config.primary_target)
                & history["forecast_kst_dtm"].lt(training_cutoff)
            ].copy()
            history_keys = history_fold.loc[:, list(PREDICTION_KEY)]
            context_fold = history_context.merge(
                history_keys,
                on=list(PREDICTION_KEY),
                how="inner",
                validate="one_to_one",
            )
            label_fold = labels.loc[
                labels["training_protocol_id"].astype(str).eq(protocol_id)
                & labels["training_fold_id"].astype(str).eq(fold_id)
            ].drop(columns=["training_protocol_id", "training_fold_id"])
            evidence = primary_state_evidence(
                history_fold,
                context_fold,
                label_fold,
                config,
            )
            history_max = evidence["forecast_kst_dtm"].max()
            if history_max >= training_cutoff:
                raise PermissionError("dual state history crosses cutoff")
            fit = fit_state_reliability(evidence, config)
            validation = _primary_validation(
                validation_base,
                validation_context,
                config,
            )
            primary_q = validation.loc[:, list(PREDICTION_KEY)].copy()
            primary_q["reliability"] = predict_state_reliability(
                fit,
                validation,
                config,
            )
            base = validation_base.copy()
            base["_row_order"] = np.arange(len(base))
            base = base.merge(
                primary_q,
                on=list(PREDICTION_KEY),
                how="left",
                validate="one_to_one",
            ).sort_values("_row_order")
            base["reliability"] = base["reliability"].fillna(0.0)
            prediction = apply_seasonal_reliability(
                base.drop(columns=["_row_order", "reliability"]),
                validation_context,
                primary_target=config.primary_target,
                reliability_by_row=base["reliability"].to_numpy(
                    dtype=np.float64
                ),
            )
            predictions.append(prediction)
            reliability = primary_q["reliability"].to_numpy(dtype=np.float64)
            diagnostics.append(
                {
                    "protocol_id": protocol_id,
                    "fold_id": fold_id,
                    "training_cutoff": training_cutoff,
                    "history_max_timestamp": history_max,
                    "validation_start": validation_start,
                    "validation_end": validation_end,
                    "history_rows": fit.training_row_count,
                    "history_days": fit.training_day_count,
                    "positive_rate": fit.positive_rate,
                    "fallback_reason": fit.fallback_reason,
                    "mean_reliability": float(np.mean(reliability)),
                    "prediction_rows": int(len(prediction)),
                    "independent_confirmation_count": 0,
                    "stability_role": "POST_FREEZE_STABILITY_GUARD",
                }
            )
    output = pd.concat(predictions, ignore_index=True).sort_values(
        list(PREDICTION_KEY),
        kind="mergesort",
        ignore_index=True,
    )
    if output.duplicated(list(PREDICTION_KEY)).any():
        raise ValueError("dual state reliability contains duplicate keys")
    return output, pd.DataFrame(diagnostics)


def evaluate_state_reliability_dual_stability(
    sealed_prediction: pd.DataFrame,
    authorized_context: pd.DataFrame,
    restricted_labels: pd.DataFrame,
    config: StateReliabilityConfig,
) -> tuple[dict[str, object], pd.DataFrame, pd.DataFrame]:
    return evaluate_residual_dual_stability(
        sealed_prediction,
        authorized_context,
        restricted_labels,
        config,
    )
