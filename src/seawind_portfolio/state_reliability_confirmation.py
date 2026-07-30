"""Nested confirmation for the F1-frozen state reliability policy."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from .predictions import PREDICTION_KEY
from .reliability_model import apply_seasonal_reliability
from .state_reliability_contract import StateReliabilityConfig
from .state_reliability_discovery import primary_state_evidence
from .state_reliability_model import (
    fit_state_reliability,
    predict_state_reliability,
)


_AUTHORIZED_HISTORY = {
    "F2": ("F1",),
    "F3": ("F1", "F2"),
}


def _validate_policy(
    selection: Mapping[str, object],
    config: StateReliabilityConfig,
) -> None:
    expected = {
        "status": "SURVIVOR_FROZEN",
        "target_scope": [config.primary_target],
        "base_component_variant": config.base_component_variant,
        "input_schema_version": config.input_schema_version,
        "feature_order": list(config.feature_order),
        "benefit_label_tolerance": config.benefit_label_tolerance,
        "reliability_formula": config.raw["reliability_formula"],
        "model_family": config.model_family,
        "logistic_c": config.logistic_c,
        "minimum_history_rows": config.minimum_history_rows,
        "minimum_history_operational_days": (
            config.minimum_history_operational_days
        ),
        "correction_cap_cf": config.base_correction_cap_cf,
    }
    for key, value in expected.items():
        if selection.get(key) != value:
            raise ValueError(f"frozen state reliability policy changed: {key}")
    if not selection.get("candidate_policy_id") or not selection.get(
        "frozen_policy_hash"
    ):
        raise ValueError("frozen state reliability identity is missing")


def _primary_validation(
    base_prediction: pd.DataFrame,
    context: pd.DataFrame,
    config: StateReliabilityConfig,
) -> pd.DataFrame:
    base = base_prediction.loc[
        base_prediction["target"].astype(str).eq(config.primary_target)
    ].copy()
    state = context.loc[
        context["target"].astype(str).eq(config.primary_target)
    ].copy()
    validation = base.merge(
        state,
        on=list(PREDICTION_KEY),
        how="inner",
        validate="one_to_one",
    )
    if len(validation) != len(base) or len(validation) != len(state):
        raise ValueError("state reliability validation coverage differs")
    validation["base_correction_cf"] = (
        validation["bounded_correction"].to_numpy(dtype=np.float64)
        / validation["capacity"].to_numpy(dtype=np.float64)
    )
    return validation


def run_state_reliability_confirmation_stage(
    history_base_prediction: pd.DataFrame,
    history_context: pd.DataFrame,
    authorized_history_labels: pd.DataFrame,
    current_base_prediction: pd.DataFrame,
    current_context: pd.DataFrame,
    config: StateReliabilityConfig,
    selection: Mapping[str, object],
    *,
    stage_id: str,
) -> tuple[pd.DataFrame, dict[str, object]]:
    try:
        expected_history = _AUTHORIZED_HISTORY[stage_id]
    except KeyError as error:
        raise ValueError("state reliability stage must be F2 or F3") from error
    _validate_policy(selection, config)
    label_stages = tuple(
        sorted(
            set(
                authorized_history_labels["fold_id"]
                .astype(str)
                .str.rsplit("-", n=1)
                .str[-1]
            )
        )
    )
    if set(label_stages) != set(expected_history):
        raise PermissionError(
            "state reliability labels do not match authorized prior folds"
        )
    current_stages = set(
        current_base_prediction["fold_id"]
        .astype(str)
        .str.rsplit("-", n=1)
        .str[-1]
    )
    if current_stages != {stage_id}:
        raise ValueError("state reliability current component stage differs")
    evidence = primary_state_evidence(
        history_base_prediction,
        history_context,
        authorized_history_labels,
        config,
    )
    validation = _primary_validation(
        current_base_prediction,
        current_context,
        config,
    )
    validation_start = pd.to_datetime(
        validation["forecast_kst_dtm"],
        errors="raise",
    ).min()
    history_max = evidence["forecast_kst_dtm"].max()
    if history_max >= validation_start:
        raise PermissionError("state reliability history is not strictly prior")
    fit = fit_state_reliability(evidence, config)
    primary_q = validation.loc[:, list(PREDICTION_KEY)].copy()
    primary_q["reliability"] = predict_state_reliability(
        fit,
        validation,
        config,
    )
    base = current_base_prediction.copy()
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
        current_context,
        primary_target=config.primary_target,
        reliability_by_row=base["reliability"].to_numpy(dtype=np.float64),
    )
    reliability = primary_q["reliability"].to_numpy(dtype=np.float64)
    diagnostic = {
        "stage_id": stage_id,
        "candidate_policy_id": selection["candidate_policy_id"],
        "frozen_policy_hash": selection["frozen_policy_hash"],
        "authorized_history_stages": list(expected_history),
        "history_min_timestamp": evidence[
            "forecast_kst_dtm"
        ].min().isoformat(),
        "history_max_timestamp": history_max.isoformat(),
        "validation_start": pd.Timestamp(validation_start).isoformat(),
        "validation_end": pd.to_datetime(
            validation["forecast_kst_dtm"],
            errors="raise",
        )
        .max()
        .isoformat(),
        "history_official_rows": fit.training_row_count,
        "history_operational_days": fit.training_day_count,
        "positive_rate": fit.positive_rate,
        "fallback_reason": fit.fallback_reason,
        "reliability_min": float(np.min(reliability)),
        "reliability_max": float(np.max(reliability)),
        "reliability_mean": float(np.mean(reliability)),
        "prediction_rows": int(len(prediction)),
    }
    return prediction, diagnostic
