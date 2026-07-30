"""Locked full-history refit for the approved G1 state-reliability policy."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from .predictions import PREDICTION_KEY
from .reliability_model import apply_seasonal_reliability
from .residual_contract import ResidualAdapterConfig
from .residual_discovery import (
    expand_primary_prediction_to_portfolio,
    join_authorized_residual_labels,
)
from .residual_model import (
    ResidualFit,
    fit_residual_variant,
    predict_residual_variant,
)
from .residual_state import build_residual_state
from .state_reliability_contract import StateReliabilityConfig
from .state_reliability_discovery import primary_state_evidence
from .state_reliability_model import (
    StateReliabilityFit,
    fit_state_reliability,
    predict_state_reliability,
)


FULL_REFIT_PROTOCOL_ID = "full_refit"
FULL_REFIT_FOLD_ID = "TEST-2025"


def _kst(series: pd.Series) -> pd.Series:
    timestamps = pd.to_datetime(series, errors="raise")
    if timestamps.dt.tz is None:
        return timestamps.dt.tz_localize("Asia/Seoul")
    return timestamps.dt.tz_convert("Asia/Seoul")


def build_full_refit_labels(
    parent_oof: pd.DataFrame,
    target_capacity: Mapping[str, float],
    primary_target: str,
) -> pd.DataFrame:
    """Create the post-Stage-4, trainer-authorized primary label artifact."""

    required = {"target", "fold_id", "forecast_kst_dtm", "actual"}
    missing = sorted(required - set(parent_oof.columns))
    if missing:
        raise ValueError(f"full-refit parent OOF is incomplete: {missing}")
    rows = parent_oof.loc[
        parent_oof["target"].astype(str).eq(primary_target),
        ["target", "fold_id", "forecast_kst_dtm", "actual"],
    ].copy()
    rows.insert(0, "protocol_id", "nested")
    rows["forecast_kst_dtm"] = _kst(rows["forecast_kst_dtm"])
    rows["capacity"] = rows["target"].map(target_capacity)
    actual = pd.to_numeric(rows["actual"], errors="coerce").to_numpy(
        dtype=np.float64
    )
    capacity = pd.to_numeric(rows["capacity"], errors="coerce").to_numpy(
        dtype=np.float64
    )
    if (
        not np.isfinite(actual).all()
        or not np.isfinite(capacity).all()
        or np.any(capacity <= 0.0)
    ):
        raise ValueError("full-refit label or capacity is invalid")
    rows["actual_cf"] = actual / capacity
    rows["is_official"] = actual >= 0.10 * capacity
    output = rows.loc[
        :, [*PREDICTION_KEY, "actual_cf", "is_official"]
    ].sort_values(list(PREDICTION_KEY), kind="mergesort", ignore_index=True)
    if output.duplicated(list(PREDICTION_KEY)).any():
        raise ValueError("full-refit label artifact has duplicate keys")
    return output


def build_test_residual_state(
    parent_submission: pd.DataFrame,
    semantic_source: pd.DataFrame,
    target_capacity: Mapping[str, float],
    residual_config: ResidualAdapterConfig,
) -> pd.DataFrame:
    """Build label-free test state from the frozen parent and local NWP source."""

    key_columns = {"forecast_id", "forecast_kst_dtm"}
    missing_keys = sorted(key_columns - set(parent_submission.columns))
    if missing_keys:
        raise ValueError(f"parent test submission is incomplete: {missing_keys}")
    targets = tuple(sorted(target_capacity))
    missing_targets = sorted(set(targets) - set(parent_submission.columns))
    if missing_targets:
        raise ValueError(
            f"parent test submission is missing targets: {missing_targets}"
        )
    parent = parent_submission.melt(
        id_vars=["forecast_id", "forecast_kst_dtm"],
        value_vars=list(targets),
        var_name="target",
        value_name="prediction",
    ).drop(columns="forecast_id")
    parent["fold_id"] = FULL_REFIT_FOLD_ID
    parent["forecast_kst_dtm"] = _kst(parent["forecast_kst_dtm"])
    parent = parent.loc[
        :, ["target", "fold_id", "forecast_kst_dtm", "prediction"]
    ]
    context = parent.loc[
        :, ["target", "fold_id", "forecast_kst_dtm"]
    ].copy()
    context.insert(0, "protocol_id", FULL_REFIT_PROTOCOL_ID)
    context["capacity"] = context["target"].map(target_capacity)
    semantic = semantic_source.copy()
    if "split" in semantic.columns:
        semantic = semantic.loc[semantic["split"].astype(str).eq("test")].drop(
            columns="split"
        )
    return build_residual_state(
        parent,
        context,
        semantic,
        residual_config,
        protocol_id=FULL_REFIT_PROTOCOL_ID,
    )


def _primary_validation(
    base_component: pd.DataFrame,
    state: pd.DataFrame,
    config: StateReliabilityConfig,
) -> pd.DataFrame:
    base = base_component.loc[
        base_component["target"].astype(str).eq(config.primary_target)
    ].copy()
    context = state.loc[
        state["target"].astype(str).eq(config.primary_target)
    ].copy()
    validation = base.merge(
        context,
        on=list(PREDICTION_KEY),
        how="inner",
        validate="one_to_one",
        suffixes=("_component", ""),
    )
    if len(validation) != len(base) or len(validation) != len(context):
        raise ValueError("full-refit test state/component coverage differs")
    validation["base_correction_cf"] = (
        validation["bounded_correction"].to_numpy(dtype=np.float64)
        / validation["capacity"].to_numpy(dtype=np.float64)
    )
    return validation


def run_locked_state_reliability_refit(
    *,
    history_state: pd.DataFrame,
    full_history_labels: pd.DataFrame,
    cross_fitted_base_component: pd.DataFrame,
    test_state: pd.DataFrame,
    residual_config: ResidualAdapterConfig,
    reliability_config: StateReliabilityConfig,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    dict[str, object],
    ResidualFit,
    StateReliabilityFit,
]:
    """Refit the frozen R2 component and reliability model without reselection."""

    if reliability_config.base_component_variant != "R2_BAYESIAN_RIDGE":
        raise ValueError("approved state-reliability base component changed")
    if (
        residual_config.correction_cap_cf
        != reliability_config.base_correction_cap_cf
    ):
        raise ValueError("approved correction cap differs from residual refit")
    primary_history = history_state.loc[
        history_state["target"]
        .astype(str)
        .eq(reliability_config.primary_target)
    ].copy()
    joined_history = join_authorized_residual_labels(
        primary_history,
        full_history_labels,
    )
    residual_fit = fit_residual_variant(
        reliability_config.base_component_variant,
        joined_history,
        residual_config,
    )
    if residual_fit.estimator is None:
        raise ValueError("approved full residual refit fell back to identity")
    test_primary = test_state.loc[
        test_state["target"].astype(str).eq(reliability_config.primary_target)
    ].copy()
    primary_component, residual_diagnostic = predict_residual_variant(
        residual_fit,
        test_primary,
        residual_config,
    )
    full_component = expand_primary_prediction_to_portfolio(
        primary_component,
        test_state,
        primary_target=reliability_config.primary_target,
    )

    cross_fitted_evidence = primary_state_evidence(
        cross_fitted_base_component,
        history_state,
        full_history_labels,
        reliability_config,
    )
    reliability_fit = fit_state_reliability(
        cross_fitted_evidence,
        reliability_config,
    )
    if reliability_fit.estimator is None:
        raise ValueError("approved full reliability refit fell back to identity")
    validation = _primary_validation(
        full_component,
        test_state,
        reliability_config,
    )
    primary_reliability = predict_state_reliability(
        reliability_fit,
        validation,
        reliability_config,
    )
    reliability_rows = validation.loc[:, list(PREDICTION_KEY)].copy()
    reliability_rows["reliability"] = primary_reliability
    reliability_rows["base_correction_cf"] = validation[
        "base_correction_cf"
    ].to_numpy(dtype=np.float64)

    expanded = full_component.copy()
    expanded["_row_order"] = np.arange(len(expanded))
    expanded = expanded.merge(
        reliability_rows.loc[:, [*PREDICTION_KEY, "reliability"]],
        on=list(PREDICTION_KEY),
        how="left",
        validate="one_to_one",
    ).sort_values("_row_order")
    expanded["reliability"] = expanded["reliability"].fillna(0.0)
    candidate = apply_seasonal_reliability(
        expanded.drop(columns=["_row_order", "reliability"]),
        test_state,
        primary_target=reliability_config.primary_target,
        reliability_by_row=expanded["reliability"].to_numpy(dtype=np.float64),
    )
    controls = candidate["target"].astype(str).isin(
        reliability_config.identity_targets
    )
    if not np.array_equal(
        candidate.loc[controls, "final_prediction"].to_numpy(dtype=np.float64),
        candidate.loc[controls, "anchor_prediction"].to_numpy(dtype=np.float64),
    ):
        raise ValueError("full-refit identity target parity failed")
    diagnostics = {
        "full_refit_base_variant": residual_fit.variant,
        "full_refit_base_history_rows": residual_fit.training_row_count,
        "full_refit_base_history_days": residual_fit.training_day_count,
        "base_correction_cap_cf": residual_config.correction_cap_cf,
        "base_test_mean_absolute_correction_cf": residual_diagnostic[
            "mean_absolute_correction_cf"
        ],
        "base_test_cap_hit_count": residual_diagnostic["cap_hit_count"],
        "reliability_training_source": "CROSS_FITTED_OOF_BASE_COMPONENT",
        "reliability_training_rows": reliability_fit.training_row_count,
        "reliability_training_days": reliability_fit.training_day_count,
        "reliability_positive_rate": reliability_fit.positive_rate,
        "reliability_min": float(np.min(primary_reliability)),
        "reliability_max": float(np.max(primary_reliability)),
        "reliability_mean": float(np.mean(primary_reliability)),
        "test_prediction_rows": int(len(candidate)),
        "identity_targets": list(reliability_config.identity_targets),
    }
    return (
        candidate,
        reliability_rows,
        diagnostics,
        residual_fit,
        reliability_fit,
    )
