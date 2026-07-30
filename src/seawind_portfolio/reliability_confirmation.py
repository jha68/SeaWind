"""Nested confirmation for the F1-frozen seasonal reliability policy."""

from __future__ import annotations

from typing import Mapping

import numpy as np
import pandas as pd

from .predictions import PREDICTION_KEY
from .reliability_contract import (
    ReliabilityConfig,
    season_for_month,
)
from .reliability_discovery import _primary_evidence
from .reliability_model import (
    apply_seasonal_reliability,
    fit_seasonal_reliability,
)


_AUTHORIZED_HISTORY = {
    "F2": ("F1",),
    "F3": ("F1", "F2"),
}


def _validate_policy(
    selection: Mapping[str, object],
    config: ReliabilityConfig,
) -> None:
    expected = {
        "status": "SURVIVOR_FROZEN",
        "target_scope": [config.primary_target],
        "base_component_variant": config.base_component_variant,
        "reliability_formula": config.raw["reliability_formula"],
        "prior_reliability": config.prior_reliability,
        "prior_equivalent_rows": config.prior_equivalent_rows,
        "minimum_season_official_rows": (
            config.minimum_season_official_rows
        ),
        "minimum_season_operational_days": (
            config.minimum_season_operational_days
        ),
        "correction_cap_cf": config.base_correction_cap_cf,
    }
    for key, value in expected.items():
        if selection.get(key) != value:
            raise ValueError(f"frozen reliability policy changed: {key}")
    if not selection.get("candidate_policy_id") or not selection.get(
        "frozen_policy_hash"
    ):
        raise ValueError("frozen reliability policy identity is missing")


def run_reliability_confirmation_stage(
    history_base_prediction: pd.DataFrame,
    history_context: pd.DataFrame,
    authorized_history_labels: pd.DataFrame,
    current_base_prediction: pd.DataFrame,
    current_context: pd.DataFrame,
    config: ReliabilityConfig,
    selection: Mapping[str, object],
    *,
    stage_id: str,
) -> tuple[pd.DataFrame, dict[str, object]]:
    try:
        expected_history = _AUTHORIZED_HISTORY[stage_id]
    except KeyError as error:
        raise ValueError("reliability stage must be F2 or F3") from error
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
            "reliability labels do not match authorized prior folds"
        )
    current_stages = set(
        current_base_prediction["fold_id"]
        .astype(str)
        .str.rsplit("-", n=1)
        .str[-1]
    )
    if current_stages != {stage_id}:
        raise ValueError("reliability current component has the wrong stage")
    evidence = _primary_evidence(
        history_base_prediction,
        history_context,
        authorized_history_labels,
        config,
    )
    validation_start = pd.to_datetime(
        current_base_prediction["forecast_kst_dtm"],
        errors="raise",
    ).min()
    history_max = evidence["forecast_kst_dtm"].max()
    if history_max >= validation_start:
        raise PermissionError("reliability confirmation history is not prior")
    fitted = fit_seasonal_reliability(evidence, config)
    current = current_base_prediction.copy()
    current["_row_order"] = np.arange(len(current))
    primary = current["target"].astype(str).eq(config.primary_target)
    reliability = np.zeros(len(current), dtype=np.float64)
    months = pd.to_datetime(
        current.loc[primary, "forecast_kst_dtm"],
        errors="raise",
    ).dt.month
    reliability[current.loc[primary, "_row_order"].to_numpy(dtype=int)] = [
        fitted[season_for_month(int(month))].reliability
        for month in months
    ]
    prediction = apply_seasonal_reliability(
        current.drop(columns="_row_order"),
        current_context,
        primary_target=config.primary_target,
        reliability_by_row=reliability,
    )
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
            current_base_prediction["forecast_kst_dtm"],
            errors="raise",
        )
        .max()
        .isoformat(),
        "season_reliability": {
            season: {
                "reliability": item.reliability,
                "official_rows": item.official_rows,
                "operational_days": item.operational_days,
                "fallback_reason": item.fallback_reason,
            }
            for season, item in fitted.items()
        },
        "mean_reliability": float(np.mean(reliability[primary.to_numpy()])),
        "prediction_rows": int(len(prediction)),
    }
    return prediction, diagnostic
