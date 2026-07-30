"""Label-free parent and semantic-NWP state for bounded residual adapters."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .predictions import FORBIDDEN_LABEL_COLUMNS, PREDICTION_KEY
from .residual_contract import ResidualAdapterConfig


STATE_KEY = PREDICTION_KEY
SEMANTIC_KEY = ("target", "forecast_kst_dtm")
FORBIDDEN_STATE_COLUMNS = frozenset(
    {
        *FORBIDDEN_LABEL_COLUMNS,
        "actual_cf",
        "residual",
        "error_rate",
        "ficr",
    }
)


def _kst(series: pd.Series) -> pd.Series:
    values = pd.to_datetime(series, errors="raise")
    if values.dt.tz is None:
        return values.dt.tz_localize("Asia/Seoul")
    return values.dt.tz_convert("Asia/Seoul")


def _reject_labels(frame: pd.DataFrame, source: str) -> None:
    leaked = sorted(FORBIDDEN_STATE_COLUMNS.intersection(frame.columns))
    if leaked:
        raise ValueError(f"{source} contains forbidden label columns: {leaked}")


def _assert_unique(frame: pd.DataFrame, key: tuple[str, ...], source: str) -> None:
    if frame.duplicated(list(key)).any():
        raise ValueError(f"{source} has duplicate state keys")


def _assert_exact_coverage(
    left: pd.DataFrame,
    right: pd.DataFrame,
    key: tuple[str, ...],
    source: str,
    *,
    allow_right_only: bool = False,
) -> None:
    comparison = left.loc[:, key].merge(
        right.loc[:, key],
        on=list(key),
        how="outer",
        indicator=True,
    )
    counts = {
        str(label): int(count)
        for label, count in comparison["_merge"].value_counts().items()
        if int(count) > 0
    }
    permitted = {"both", "right_only"} if allow_right_only else {"both"}
    if "left_only" in counts or not set(counts).issubset(permitted):
        raise ValueError(f"{source} key coverage differs: {counts}")


def build_residual_state(
    parent_predictions: pd.DataFrame,
    authorized_context: pd.DataFrame,
    semantic_source: pd.DataFrame,
    config: ResidualAdapterConfig,
    *,
    protocol_id: str,
) -> pd.DataFrame:
    """Join prediction-only inputs and derive within-operational-day state."""

    parent = parent_predictions.copy()
    context = authorized_context.copy()
    semantic = semantic_source.copy()
    _reject_labels(parent, "parent prediction")
    _reject_labels(context, "authorized context")
    _reject_labels(semantic, "semantic source")
    parent_required = {"target", "fold_id", "forecast_kst_dtm"}
    context_required = {*STATE_KEY, "capacity"}
    semantic_required = {*SEMANTIC_KEY, *config.calendar_features}
    semantic_required.update(config.weather_features)
    semantic_required.update(config.missing_indicator_features)
    missing_parent = sorted(parent_required - set(parent.columns))
    missing_context = sorted(context_required - set(context.columns))
    missing_semantic = sorted(semantic_required - set(semantic.columns))
    if missing_parent or missing_context or missing_semantic:
        raise ValueError(
            "residual state input is incomplete: "
            f"parent={missing_parent}, context={missing_context}, "
            f"semantic={missing_semantic}"
        )
    prediction_columns = [
        column
        for column in ("prediction", "final_prediction")
        if column in parent.columns
    ]
    if len(prediction_columns) != 1:
        raise ValueError(
            "parent prediction must expose exactly one prediction value"
        )
    prediction_column = prediction_columns[0]
    parent["protocol_id"] = str(protocol_id)
    for frame in (parent, context, semantic):
        frame["forecast_kst_dtm"] = _kst(frame["forecast_kst_dtm"])
    context = context.loc[context["protocol_id"].astype(str).eq(protocol_id)]
    _assert_unique(parent, STATE_KEY, "parent prediction")
    _assert_unique(context, STATE_KEY, "authorized context")
    _assert_unique(semantic, SEMANTIC_KEY, "semantic source")
    _assert_exact_coverage(parent, context, STATE_KEY, "context")
    _assert_exact_coverage(
        parent,
        semantic,
        SEMANTIC_KEY,
        "semantic source",
        allow_right_only=True,
    )

    state = parent.loc[:, [*STATE_KEY, prediction_column]].merge(
        context.loc[:, [*STATE_KEY, "capacity"]],
        on=list(STATE_KEY),
        how="inner",
        validate="one_to_one",
    )
    state = state.merge(
        semantic.loc[
            :,
            [
                *SEMANTIC_KEY,
                *config.calendar_features,
                *config.weather_features,
                *config.missing_indicator_features,
            ],
        ],
        on=list(SEMANTIC_KEY),
        how="inner",
        validate="one_to_one",
    )
    state = state.sort_values(
        ["target", "fold_id", "forecast_kst_dtm"],
        kind="mergesort",
        ignore_index=True,
    )
    parent_value = pd.to_numeric(
        state[prediction_column], errors="coerce"
    ).to_numpy(dtype=np.float64)
    capacity = pd.to_numeric(
        state["capacity"], errors="coerce"
    ).to_numpy(dtype=np.float64)
    if (
        not np.isfinite(parent_value).all()
        or not np.isfinite(capacity).all()
        or np.any(capacity <= 0.0)
    ):
        raise ValueError("parent prediction or authorized capacity is invalid")
    state["anchor_prediction"] = parent_value
    state["parent_cf"] = parent_value / capacity
    state["operational_day_id"] = (
        state["forecast_kst_dtm"] - pd.Timedelta(hours=1)
    ).dt.strftime("%Y-%m-%d")
    group = state.groupby(
        ["target", "fold_id", "operational_day_id"],
        sort=False,
    )["parent_cf"]
    previous_1h = group.shift(1)
    previous_2h = group.shift(2)
    state["operational_day_boundary_1h"] = previous_1h.isna().astype(float)
    state["operational_day_boundary_2h"] = previous_2h.isna().astype(float)
    state["parent_delta_1h_cf"] = (
        state["parent_cf"] - previous_1h
    ).where(previous_1h.notna(), 0.0)
    state["parent_delta_2h_cf"] = (
        state["parent_cf"] - previous_2h
    ).where(previous_2h.notna(), 0.0)
    state["parent_curvature_cf"] = (
        state["parent_cf"] - 2.0 * previous_1h + previous_2h
    ).where(previous_1h.notna() & previous_2h.notna(), 0.0)

    finite_features = (
        *config.parent_state_features,
        *config.calendar_features,
        *config.missing_indicator_features,
    )
    if not np.isfinite(
        state.loc[:, finite_features].to_numpy(dtype=np.float64)
    ).all():
        raise ValueError("finite residual state feature is non-finite")
    weather = state.loc[:, config.weather_features].to_numpy(dtype=np.float64)
    if np.isinf(weather).any():
        raise ValueError("residual weather state contains infinity")
    indicators = state.loc[
        :, config.missing_indicator_features
    ].to_numpy(dtype=np.float64)
    if not np.isin(indicators, (0.0, 1.0)).all():
        raise ValueError("residual missing indicators must be binary")
    output = state.loc[
        :,
        [
            *STATE_KEY,
            "capacity",
            "anchor_prediction",
            "operational_day_id",
            *config.feature_order,
        ],
    ].copy()
    if FORBIDDEN_STATE_COLUMNS.intersection(output.columns):
        raise ValueError("residual state output retained a label")
    return output
