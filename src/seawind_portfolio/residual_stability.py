"""Post-freeze Canonical/Recent stability track for the residual policy."""

from __future__ import annotations

from typing import Mapping

import pandas as pd

from .residual_confirmation import _validate_frozen_policy
from .residual_confirmation import evaluate_residual_confirmation_stage
from .residual_contract import ResidualAdapterConfig
from .residual_discovery import (
    expand_primary_prediction_to_portfolio,
    join_authorized_residual_labels,
)
from .residual_model import fit_residual_variant, predict_residual_variant


def build_residual_parent_control(
    candidate_prediction: pd.DataFrame,
) -> pd.DataFrame:
    """Build exact identity control from an already clipped prediction."""

    required = {
        "anchor_prediction",
        "raw_correction",
        "bounded_correction",
        "preclip_prediction",
        "effective_correction",
        "final_prediction",
        "clipping_delta",
    }
    missing = sorted(required - set(candidate_prediction.columns))
    if missing:
        raise ValueError(f"candidate prediction schema is incomplete: {missing}")
    parent = candidate_prediction.copy()
    anchor = parent["anchor_prediction"].astype(float)
    parent["raw_correction"] = 0.0
    parent["bounded_correction"] = 0.0
    parent["preclip_prediction"] = anchor
    parent["effective_correction"] = 0.0
    parent["final_prediction"] = anchor
    parent["clipping_delta"] = 0.0
    return parent


def _kst(value: object) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is None:
        return timestamp.tz_localize("Asia/Seoul")
    return timestamp.tz_convert("Asia/Seoul")


def run_residual_dual_stability(
    state: pd.DataFrame,
    authorized_training_labels: pd.DataFrame,
    config: ResidualAdapterConfig,
    selection: Mapping[str, object],
    protocol_schema: Mapping[str, object],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Refit the frozen procedure at each predeclared dual boundary."""

    variant = _validate_frozen_policy(
        selection,
        config,
        expected_variant=None,
    )
    dual = protocol_schema.get("dual_protocol")
    if not isinstance(dual, Mapping):
        raise ValueError("dual protocol schema is missing")
    if (
        dual.get("role") != "POST_FREEZE_STABILITY_GUARD"
        or int(dual.get("independent_confirmation_count", -1)) != 0
    ):
        raise ValueError("dual protocol role or independence contract changed")
    source = state.copy()
    source["forecast_kst_dtm"] = pd.to_datetime(
        source["forecast_kst_dtm"],
        errors="raise",
    )
    if source["forecast_kst_dtm"].dt.tz is None:
        source["forecast_kst_dtm"] = source[
            "forecast_kst_dtm"
        ].dt.tz_localize("Asia/Seoul")
    else:
        source["forecast_kst_dtm"] = source[
            "forecast_kst_dtm"
        ].dt.tz_convert("Asia/Seoul")
    if set(source["protocol_id"].astype(str)) != {"nested"}:
        raise ValueError("dual stability source must be nested parent state")
    predictions: list[pd.DataFrame] = []
    diagnostics: list[dict[str, object]] = []
    for protocol_id in ("canonical", "recent"):
        protocol = dual.get(protocol_id)
        if not isinstance(protocol, Mapping):
            raise ValueError(f"{protocol_id} stability schema is missing")
        gap = pd.Timedelta(hours=int(protocol["gap_hours"]))
        windows = protocol.get("windows_half_open")
        if not isinstance(windows, list) or not windows:
            raise ValueError(f"{protocol_id} stability windows are missing")
        for raw_window in windows:
            if not isinstance(raw_window, list) or len(raw_window) != 3:
                raise ValueError("dual stability window is malformed")
            fold_id = str(raw_window[0])
            valid_start = _kst(raw_window[1])
            valid_end = _kst(raw_window[2])
            training_cutoff = valid_start - gap
            validation = source.loc[
                source["forecast_kst_dtm"].ge(valid_start)
                & source["forecast_kst_dtm"].lt(valid_end)
            ].copy()
            if validation.empty:
                raise ValueError(
                    f"dual stability validation is empty: {protocol_id}/{fold_id}"
                )
            training_state = source.loc[
                source["target"].astype(str).eq(config.primary_target)
                & source["forecast_kst_dtm"].lt(training_cutoff)
            ].copy()
            labels = authorized_training_labels.loc[
                authorized_training_labels["training_protocol_id"]
                .astype(str)
                .eq(protocol_id)
                & authorized_training_labels["training_fold_id"]
                .astype(str)
                .eq(fold_id)
            ].drop(
                columns=["training_protocol_id", "training_fold_id"]
            )
            if labels.empty:
                raise PermissionError(
                    f"dual training grant is empty: {protocol_id}/{fold_id}"
                )
            history = join_authorized_residual_labels(
                training_state,
                labels,
            )
            history_max = history["forecast_kst_dtm"].max()
            if history_max >= training_cutoff:
                raise PermissionError("dual training labels cross the cutoff")
            fit = fit_residual_variant(variant, history, config)
            validation["protocol_id"] = protocol_id
            validation["fold_id"] = fold_id
            primary = validation.loc[
                validation["target"].astype(str).eq(config.primary_target)
            ].copy()
            primary_prediction, model_diagnostic = predict_residual_variant(
                fit,
                primary,
                config,
            )
            prediction = expand_primary_prediction_to_portfolio(
                primary_prediction,
                validation,
                primary_target=config.primary_target,
            )
            predictions.append(prediction)
            diagnostics.append(
                {
                    **model_diagnostic,
                    "protocol_id": protocol_id,
                    "fold_id": fold_id,
                    "training_cutoff": training_cutoff.isoformat(),
                    "history_max_timestamp": history_max.isoformat(),
                    "validation_start": valid_start.isoformat(),
                    "validation_end": valid_end.isoformat(),
                    "prediction_rows": int(len(prediction)),
                    "independent_confirmation_count": 0,
                    "stability_role": "POST_FREEZE_STABILITY_GUARD",
                }
            )
    output = pd.concat(predictions, ignore_index=True).sort_values(
        ["protocol_id", "target", "fold_id", "forecast_kst_dtm"],
        kind="mergesort",
        ignore_index=True,
    )
    if output.duplicated(
        ["protocol_id", "target", "fold_id", "forecast_kst_dtm"]
    ).any():
        raise ValueError("dual stability prediction contains duplicate keys")
    return output, pd.DataFrame(diagnostics)


def evaluate_residual_dual_stability(
    sealed_prediction: pd.DataFrame,
    authorized_context: pd.DataFrame,
    restricted_labels: pd.DataFrame,
    config: ResidualAdapterConfig,
) -> tuple[dict[str, object], pd.DataFrame, pd.DataFrame]:
    """Evaluate both stability protocols without treating them as holdouts."""

    reports: dict[str, object] = {}
    transitions: list[pd.DataFrame] = []
    volumes: list[pd.DataFrame] = []
    for protocol_id in ("canonical", "recent"):
        prediction = sealed_prediction.loc[
            sealed_prediction["protocol_id"].astype(str).eq(protocol_id)
        ].copy()
        context = authorized_context.loc[
            authorized_context["protocol_id"].astype(str).eq(protocol_id)
        ].copy()
        labels = restricted_labels.loc[
            restricted_labels["protocol_id"].astype(str).eq(protocol_id)
        ].copy()
        aggregate, transition, volume = (
            evaluate_residual_confirmation_stage(
                prediction,
                context,
                labels,
                config,
                stage_id=protocol_id,
            )
        )
        fold_reports: dict[str, object] = {}
        for fold_id in sorted(prediction["fold_id"].astype(str).unique()):
            fold_prediction = prediction.loc[
                prediction["fold_id"].astype(str).eq(fold_id)
            ]
            fold_context = context.loc[
                context["fold_id"].astype(str).eq(fold_id)
            ]
            fold_labels = labels.loc[
                labels["fold_id"].astype(str).eq(fold_id)
            ]
            fold_report, _, _ = evaluate_residual_confirmation_stage(
                fold_prediction,
                fold_context,
                fold_labels,
                config,
                stage_id=protocol_id,
            )
            fold_reports[fold_id] = {
                "target": fold_report["target"],
                "portfolio": fold_report["portfolio"],
            }
        aggregate["folds"] = fold_reports
        reports[protocol_id] = aggregate
        transition.insert(0, "protocol_id", protocol_id)
        volume.insert(0, "protocol_id", protocol_id)
        transitions.append(transition)
        volumes.append(volume)
    report = {
        "stage_id": "DUAL_STABILITY",
        "role": "POST_FREEZE_STABILITY_GUARD",
        "independent_confirmation_count": 0,
        "protocols": reports,
    }
    return (
        report,
        pd.concat(transitions, ignore_index=True),
        pd.concat(volumes, ignore_index=True),
    )
