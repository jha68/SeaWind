"""Strictly-prior F1 discovery and frozen survivor selection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np
import pandas as pd

from .predictions import PREDICTION_KEY, build_additive_prediction
from .residual_contract import RESIDUAL_VARIANTS, ResidualAdapterConfig
from .residual_model import (
    ResidualFit,
    fit_residual_variant,
    predict_residual_variant,
)


@dataclass(frozen=True)
class ResidualF1Evidence:
    variant: str
    stage_id: str
    target: str
    screen_target_total_delta: float
    discovery_target_total_delta: float
    discovery_portfolio_total_delta: float
    discovery_target_ficr_delta: float
    mean_absolute_correction_cf: float
    integrity_pass: bool


@dataclass(frozen=True)
class ResidualF1SurvivorSelection:
    status: str
    variant: str | None
    reason: str
    eligible_variants: tuple[str, ...]


def _kst(series: pd.Series) -> pd.Series:
    values = pd.to_datetime(series, errors="raise")
    if values.dt.tz is None:
        return values.dt.tz_localize("Asia/Seoul")
    return values.dt.tz_convert("Asia/Seoul")


def join_authorized_residual_labels(
    state: pd.DataFrame,
    labels: pd.DataFrame,
) -> pd.DataFrame:
    required = {*PREDICTION_KEY, "actual_cf", "is_official"}
    missing = sorted(required - set(labels.columns))
    if missing:
        raise ValueError(f"authorized residual labels are incomplete: {missing}")
    left = state.copy()
    right = labels.copy()
    for frame in (left, right):
        frame["forecast_kst_dtm"] = _kst(frame["forecast_kst_dtm"])
    if left.duplicated(list(PREDICTION_KEY)).any():
        raise ValueError("residual state has duplicate keys")
    if right.duplicated(list(PREDICTION_KEY)).any():
        raise ValueError("authorized residual labels have duplicate keys")
    joined = left.merge(
        right.loc[:, [*PREDICTION_KEY, "actual_cf", "is_official"]],
        on=list(PREDICTION_KEY),
        how="inner",
        validate="one_to_one",
    )
    if len(joined) != len(left) or len(joined) != len(right):
        raise ValueError("residual state/label key coverage differs")
    return joined.sort_values(
        ["target", "fold_id", "forecast_kst_dtm"],
        kind="mergesort",
        ignore_index=True,
    )


def _identity_prediction(rows: pd.DataFrame) -> pd.DataFrame:
    request = rows.loc[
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
    return build_additive_prediction(request)


def expand_primary_prediction_to_portfolio(
    primary_prediction: pd.DataFrame,
    full_state: pd.DataFrame,
    *,
    primary_target: str,
) -> pd.DataFrame:
    primary_state = full_state.loc[
        full_state["target"].astype(str).eq(primary_target)
    ]
    expected = set(
        map(
            tuple,
            primary_state.loc[:, PREDICTION_KEY].itertuples(index=False),
        )
    )
    actual = set(
        map(
            tuple,
            primary_prediction.loc[:, PREDICTION_KEY].itertuples(index=False),
        )
    )
    if expected != actual:
        raise ValueError("primary residual prediction key coverage differs")
    controls = full_state.loc[
        ~full_state["target"].astype(str).eq(primary_target)
    ]
    parts = [primary_prediction]
    if not controls.empty:
        parts.append(_identity_prediction(controls))
    output = pd.concat(parts, ignore_index=True).sort_values(
        list(PREDICTION_KEY),
        kind="mergesort",
        ignore_index=True,
    )
    if output.duplicated(list(PREDICTION_KEY)).any() or len(output) != len(
        full_state
    ):
        raise ValueError("expanded residual portfolio key coverage differs")
    return output


def run_residual_f1_walk_forward(
    state: pd.DataFrame,
    authorized_labels: pd.DataFrame,
    config: ResidualAdapterConfig,
    *,
    screen_days: int,
) -> tuple[Mapping[str, pd.DataFrame], Mapping[str, pd.DataFrame]]:
    if screen_days <= 0:
        raise ValueError("F1 residual screen days must be positive")
    primary = state.loc[
        state["target"].astype(str).eq(config.primary_target)
        & state["fold_id"].astype(str).str.endswith("-F1")
    ].copy()
    labels = authorized_labels.loc[
        authorized_labels["target"].astype(str).eq(config.primary_target)
        & authorized_labels["fold_id"].astype(str).str.endswith("-F1")
    ].copy()
    joined = join_authorized_residual_labels(primary, labels)
    day_counts = joined.groupby("operational_day_id", sort=True).size()
    complete_days = tuple(
        str(day)
        for day, count in day_counts.items()
        if int(count) == 24
    )
    complete_set = set(complete_days)
    prediction_parts: dict[str, list[pd.DataFrame]] = {
        variant: [] for variant in config.variants
    }
    diagnostic_parts: dict[str, list[dict[str, object]]] = {
        variant: [] for variant in config.variants
    }
    for day_index, (operational_day_id, validation) in enumerate(
        joined.groupby("operational_day_id", sort=True)
    ):
        validation = validation.sort_values("forecast_kst_dtm")
        stage_id = (
            "F1_SCREEN"
            if day_index < screen_days
            else "F1_DISCOVERY"
        )
        is_complete = str(operational_day_id) in complete_set
        validation_start = validation["forecast_kst_dtm"].min()
        history = joined.loc[
            joined["operational_day_id"].astype(str).isin(complete_set)
            & (joined["forecast_kst_dtm"] < validation_start)
        ].copy()
        history_max = (
            None
            if history.empty
            else history["forecast_kst_dtm"].max().isoformat()
        )
        for variant in config.variants:
            if not is_complete:
                fit = ResidualFit(
                    variant=variant,
                    estimator=None,
                    training_row_count=int(len(history)),
                    training_day_count=int(
                        history["operational_day_id"].nunique()
                    ),
                    sample_weight_min=0.0,
                    sample_weight_max=0.0,
                    fallback_reason="INCOMPLETE_OPERATIONAL_DAY",
                )
                prediction = _identity_prediction(validation)
                model_diagnostic = {
                    "cap_hit_count": 0,
                    "mean_absolute_correction_cf": 0.0,
                    "predictive_std_mean": None,
                }
            else:
                fit = fit_residual_variant(variant, history, config)
                prediction, model_diagnostic = predict_residual_variant(
                    fit,
                    validation.drop(columns=["actual_cf", "is_official"]),
                    config,
                )
            prediction_parts[variant].append(prediction)
            diagnostic_parts[variant].append(
                {
                    "variant": variant,
                    "target": config.primary_target,
                    "fold_id": str(validation["fold_id"].iloc[0]),
                    "operational_day_id": str(operational_day_id),
                    "stage_id": (
                        stage_id if is_complete else "IDENTITY_BOUNDARY"
                    ),
                    "validation_start": validation_start.isoformat(),
                    "history_max_timestamp": history_max,
                    "history_row_count": fit.training_row_count,
                    "history_day_count": fit.training_day_count,
                    "fallback_reason": fit.fallback_reason,
                    "fold_included": True,
                    "cap_hit_count": int(
                        model_diagnostic["cap_hit_count"]
                    ),
                    "mean_absolute_correction_cf": float(
                        model_diagnostic["mean_absolute_correction_cf"]
                    ),
                    "predictive_std_mean": model_diagnostic[
                        "predictive_std_mean"
                    ],
                }
            )
    predictions = {
        variant: pd.concat(parts, ignore_index=True).sort_values(
            list(PREDICTION_KEY),
            kind="mergesort",
            ignore_index=True,
        )
        for variant, parts in prediction_parts.items()
    }
    diagnostics = {
        variant: pd.DataFrame(parts)
        for variant, parts in diagnostic_parts.items()
    }
    return predictions, diagnostics


def select_residual_f1_survivor(
    evidence: tuple[ResidualF1Evidence, ...],
    calibration: object,
) -> ResidualF1SurvivorSelection:
    if not evidence:
        raise ValueError("residual survivor selection requires F1 evidence")
    variants = tuple(item.variant for item in evidence)
    if len(set(variants)) != len(variants):
        raise ValueError("duplicate residual F1 variant evidence")
    if any(item.stage_id != "F1" for item in evidence):
        raise ValueError("residual survivor selector accepts F1 evidence only")
    if any(item.target != "kpx_group_1" for item in evidence):
        raise ValueError("residual survivor selector accepts primary evidence only")
    unknown = sorted(set(variants) - set(RESIDUAL_VARIANTS))
    if unknown:
        raise ValueError(f"unknown frozen residual variants: {unknown}")
    eligible = [
        item
        for item in evidence
        if (
            item.integrity_pass
            and item.screen_target_total_delta
            >= -float(calibration.material_regression_limit)
            and item.discovery_target_total_delta
            >= float(calibration.minimum_material_gain)
            and item.discovery_portfolio_total_delta
            >= -float(calibration.non_degradation_tolerance)
        )
    ]
    frozen_order = {
        variant: index for index, variant in enumerate(RESIDUAL_VARIANTS)
    }
    eligible.sort(
        key=lambda item: (
            -item.discovery_target_total_delta,
            -item.discovery_portfolio_total_delta,
            -item.discovery_target_ficr_delta,
            frozen_order[item.variant],
            item.mean_absolute_correction_cf,
        )
    )
    eligible_variants = tuple(
        sorted(
            (item.variant for item in eligible),
            key=frozen_order.__getitem__,
        )
    )
    if not eligible:
        return ResidualF1SurvivorSelection(
            status="NOT_ELIGIBLE",
            variant=None,
            reason="NO_VARIANT_PASSED_F1_DISCOVERY_GATES",
            eligible_variants=(),
        )
    return ResidualF1SurvivorSelection(
        status="SURVIVOR_FROZEN",
        variant=eligible[0].variant,
        reason="BEST_ELIGIBLE_F1_POLICY",
        eligible_variants=eligible_variants,
    )
