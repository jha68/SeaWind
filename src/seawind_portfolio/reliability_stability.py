"""Post-freeze Canonical/Recent stability for seasonal reliability."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from .predictions import PREDICTION_KEY
from .reliability_confirmation import _validate_policy
from .reliability_contract import ReliabilityConfig, season_for_month
from .reliability_discovery import _primary_evidence
from .reliability_model import (
    apply_seasonal_reliability,
    fit_seasonal_reliability,
)
from .residual_stability import evaluate_residual_dual_stability


_STAGE_RANK = {"F1": 1, "F2": 2, "F3": 3}


def _kst(value: object) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is None:
        return timestamp.tz_localize("Asia/Seoul")
    return timestamp.tz_convert("Asia/Seoul")


def _kst_column(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    values = pd.to_datetime(result["forecast_kst_dtm"], errors="raise")
    if values.dt.tz is None:
        values = values.dt.tz_localize("Asia/Seoul")
    else:
        values = values.dt.tz_convert("Asia/Seoul")
    result["forecast_kst_dtm"] = values
    return result


def collapse_nested_history(prediction: pd.DataFrame) -> pd.DataFrame:
    """Select one cross-fitted component per target/timestamp.

    Nested validation windows overlap. The frozen rule uses the latest
    available nested stage (F3 > F2 > F1) and never averages duplicate
    evidence rows.
    """

    required = {*PREDICTION_KEY, "bounded_correction"}
    missing = sorted(required - set(prediction.columns))
    if missing:
        raise ValueError(f"nested reliability history is incomplete: {missing}")
    source = _kst_column(prediction)
    if set(source["protocol_id"].astype(str)) != {"nested"}:
        raise ValueError("reliability history must use nested protocol")
    source["_stage"] = (
        source["fold_id"].astype(str).str.rsplit("-", n=1).str[-1]
    )
    unknown = sorted(set(source["_stage"]) - set(_STAGE_RANK))
    if unknown:
        raise ValueError(f"unknown nested stage in reliability history: {unknown}")
    source["_stage_rank"] = source["_stage"].map(_STAGE_RANK).astype(int)
    source = source.sort_values(
        ["target", "forecast_kst_dtm", "_stage_rank", "fold_id"],
        kind="mergesort",
    )
    result = source.drop_duplicates(
        ["target", "forecast_kst_dtm"],
        keep="last",
    ).drop(columns=["_stage", "_stage_rank"])
    return result.sort_values(
        ["target", "forecast_kst_dtm"],
        kind="mergesort",
        ignore_index=True,
    )


def run_reliability_dual_stability(
    history_base_prediction: pd.DataFrame,
    history_context: pd.DataFrame,
    authorized_training_labels: pd.DataFrame,
    current_base_prediction: pd.DataFrame,
    current_context: pd.DataFrame,
    config: ReliabilityConfig,
    selection: Mapping[str, object],
    protocol_schema: Mapping[str, object],
    *,
    protocols: Sequence[str] = ("canonical", "recent"),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply the frozen reliability formula at every dual-protocol boundary."""

    _validate_policy(selection, config)
    dual = protocol_schema.get("dual_protocol")
    if not isinstance(dual, Mapping):
        raise ValueError("dual protocol schema is missing")
    if (
        dual.get("role") != "POST_FREEZE_STABILITY_GUARD"
        or int(dual.get("independent_confirmation_count", -1)) != 0
    ):
        raise ValueError("dual stability role or independence contract changed")
    history = collapse_nested_history(history_base_prediction)
    history_context = _kst_column(history_context)
    labels = _kst_column(authorized_training_labels)
    current = _kst_column(current_base_prediction)
    current_context = _kst_column(current_context)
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
            validation = current.loc[
                current["protocol_id"].astype(str).eq(protocol_id)
                & current["fold_id"].astype(str).eq(fold_id)
            ].copy()
            if validation.empty:
                raise ValueError(
                    f"dual validation is empty: {protocol_id}/{fold_id}"
                )
            timestamps = validation["forecast_kst_dtm"]
            if (
                timestamps.lt(validation_start).any()
                or timestamps.ge(validation_end).any()
            ):
                raise ValueError(
                    f"dual validation key coverage is outside frozen window: "
                    f"{protocol_id}/{fold_id}"
                )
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
            evidence = _primary_evidence(
                history_fold,
                context_fold,
                label_fold,
                config,
            )
            history_max = evidence["forecast_kst_dtm"].max()
            if history_max >= training_cutoff:
                raise PermissionError("dual reliability history crosses cutoff")
            fitted = fit_seasonal_reliability(evidence, config)
            validation = validation.reset_index(drop=True)
            primary = validation["target"].astype(str).eq(
                config.primary_target
            )
            row_reliability = np.zeros(len(validation), dtype=np.float64)
            months = validation.loc[
                primary,
                "forecast_kst_dtm",
            ].dt.month
            row_reliability[np.flatnonzero(primary.to_numpy())] = [
                fitted[season_for_month(int(month))].reliability
                for month in months
            ]
            prediction = apply_seasonal_reliability(
                validation,
                validation_context,
                primary_target=config.primary_target,
                reliability_by_row=row_reliability,
            )
            predictions.append(prediction)
            diagnostics.append(
                {
                    "protocol_id": protocol_id,
                    "fold_id": fold_id,
                    "training_cutoff": training_cutoff,
                    "history_max_timestamp": history_max,
                    "validation_start": validation_start,
                    "validation_end": validation_end,
                    "history_rows": int(len(evidence)),
                    "prediction_rows": int(len(prediction)),
                    "mean_reliability": float(
                        np.mean(row_reliability[primary.to_numpy()])
                    ),
                    "independent_confirmation_count": 0,
                    "stability_role": "POST_FREEZE_STABILITY_GUARD",
                }
            )
    if not predictions:
        raise ValueError("dual reliability prediction is empty")
    output = pd.concat(predictions, ignore_index=True).sort_values(
        list(PREDICTION_KEY),
        kind="mergesort",
        ignore_index=True,
    )
    if output.duplicated(list(PREDICTION_KEY)).any():
        raise ValueError("dual reliability prediction contains duplicate keys")
    return output, pd.DataFrame(diagnostics)


def evaluate_reliability_dual_stability(
    sealed_prediction: pd.DataFrame,
    authorized_context: pd.DataFrame,
    restricted_labels: pd.DataFrame,
    config: ReliabilityConfig,
) -> tuple[dict[str, object], pd.DataFrame, pd.DataFrame]:
    """Evaluate stability without counting it as extra confirmation."""

    return evaluate_residual_dual_stability(
        sealed_prediction,
        authorized_context,
        restricted_labels,
        config,
    )
