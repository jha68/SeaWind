"""Stage-scoped normalization of heterogeneous provider OOF predictions."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .predictions import PREDICTION_KEY, build_base_prediction
from .providers import (
    UnavailableForComparison,
    audit_provider_completeness,
)


@dataclass(frozen=True)
class ProviderNormalizationAudit:
    row_count: int
    raw_capacity_violation_rows: int
    missing_key_rows: int
    extra_key_rows: int
    labels_stripped: tuple[str, ...]


@dataclass(frozen=True)
class MaterializationRequest:
    stage_id: str
    provider_id: str
    inventory_provider_ids: tuple[str, ...]
    frozen_survivor_provider_id: str | None
    frozen_policy_id: str | None
    requested_policy_id: str | None


def authorize_materialization(request: MaterializationRequest) -> None:
    if request.provider_id not in request.inventory_provider_ids:
        raise ValueError("provider is outside the frozen inventory")
    if request.stage_id in {"F1", "F1_SCREEN", "F1_DISCOVERY"}:
        return
    if request.stage_id == "INVENTORY":
        raise ValueError("provider inventory cannot materialize predictions")
    if request.stage_id not in {"F2", "F3", "CANONICAL", "RECENT"}:
        raise ValueError("unknown provider materialization stage")
    if (
        request.frozen_survivor_provider_id is None
        or request.provider_id != request.frozen_survivor_provider_id
    ):
        raise ValueError("confirmation provider is not the frozen survivor")
    if (
        request.frozen_policy_id is None
        or request.requested_policy_id != request.frozen_policy_id
    ):
        raise ValueError("confirmation policy does not match frozen policy")


def _kst(series: pd.Series) -> pd.Series:
    values = pd.to_datetime(series, errors="raise")
    if values.dt.tz is None:
        return values.dt.tz_localize("Asia/Seoul")
    return values.dt.tz_convert("Asia/Seoul")


def normalize_provider_oof(
    raw: pd.DataFrame,
    expected_keys: pd.DataFrame,
    context: pd.DataFrame,
    *,
    validation_label_blind: bool,
    fold_schema_version: str,
    expected_fold_schema_version: str,
) -> tuple[pd.DataFrame, ProviderNormalizationAudit]:
    audit_provider_completeness(
        raw,
        expected_keys,
        validation_label_blind=validation_label_blind,
        fold_schema_version=fold_schema_version,
        expected_fold_schema_version=expected_fold_schema_version,
    )
    required_expected = set(PREDICTION_KEY)
    missing_expected = sorted(required_expected - set(expected_keys.columns))
    if missing_expected:
        raise UnavailableForComparison(
            f"expected provider keys are incomplete: {missing_expected}"
        )
    if set(PREDICTION_KEY) - set(context.columns) or "capacity" not in context:
        raise UnavailableForComparison("authorized provider context is incomplete")
    if context.duplicated(list(PREDICTION_KEY)).any():
        raise UnavailableForComparison("authorized context has duplicate key")

    raw_key = raw.loc[
        :,
        ["target", "fold_id", "forecast_kst_dtm", "prediction"],
    ].copy()
    raw_key["forecast_kst_dtm"] = _kst(raw_key["forecast_kst_dtm"])
    expected = expected_keys.loc[:, PREDICTION_KEY].copy()
    expected["forecast_kst_dtm"] = _kst(expected["forecast_kst_dtm"])
    merged = expected.merge(
        raw_key,
        on=["target", "fold_id", "forecast_kst_dtm"],
        how="inner",
        validate="one_to_one",
    )
    if len(merged) != len(expected):
        raise UnavailableForComparison("provider key coverage mismatch")
    authorized = context.loc[:, (*PREDICTION_KEY, "capacity")].copy()
    authorized["forecast_kst_dtm"] = _kst(authorized["forecast_kst_dtm"])
    merged = merged.merge(
        authorized,
        on=list(PREDICTION_KEY),
        how="inner",
        validate="one_to_one",
    )
    if len(merged) != len(expected):
        raise UnavailableForComparison("provider/context key coverage mismatch")
    raw_prediction = merged["prediction"].to_numpy(dtype=np.float64)
    capacity = merged["capacity"].to_numpy(dtype=np.float64)
    if not np.isfinite(raw_prediction).all():
        raise UnavailableForComparison("provider prediction is non-finite")
    violation = (raw_prediction < 0.0) | (raw_prediction > capacity)
    request = merged.rename(columns={"prediction": "model_raw_prediction"})
    normalized = build_base_prediction(request)
    labels_stripped = tuple(
        sorted(
            {
                "actual",
                "is_official",
                "is_official_eval",
                "residual",
                "abs_error",
                "error_rate",
            }.intersection(raw.columns)
        )
    )
    return normalized.sort_values(
        list(PREDICTION_KEY),
        kind="mergesort",
        ignore_index=True,
    ), ProviderNormalizationAudit(
        row_count=len(normalized),
        raw_capacity_violation_rows=int(violation.sum()),
        missing_key_rows=0,
        extra_key_rows=0,
        labels_stripped=labels_stripped,
    )
