from __future__ import annotations

import re
from collections.abc import Sequence

import numpy as np
import pandas as pd

from metrics_gbdt_v5 import ficr_class
from validation_gbdt_v2 import CAPACITY_KWH


_TEACHER_TOKENS = (
    "actual",
    "actualcf",
    "residual",
    "resid",
    "signederrorrate",
    "absoluteerrorrate",
    "ficrclass",
    "boundaryband",
    "sharedhardstate",
    "eventlabel",
    "scadawind",
    "scadahighwind",
)


def _normalized(column: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(column).lower())


def _is_teacher_only(column: str) -> bool:
    normalized = _normalized(column)
    return any(normalized == token or normalized.startswith(token) for token in _TEACHER_TOKENS)


def validate_inference_columns(columns: Sequence[str]) -> None:
    forbidden = sorted({str(column) for column in columns if _is_teacher_only(str(column))})
    if forbidden:
        raise ValueError(f"Inference schema contains teacher-only columns: {forbidden}")


def build_teacher_context(source: pd.DataFrame) -> pd.DataFrame:
    required = {"target", "actual", "prediction"}
    missing = required.difference(source.columns)
    if missing:
        raise ValueError(f"Teacher context is missing columns: {sorted(missing)}")
    result = source.copy()
    result["capacity"] = result["target"].map(CAPACITY_KWH).astype(float)
    result["actual_cf"] = result["actual"] / result["capacity"]
    result["residual"] = result["actual"] - result["prediction"]
    result["signed_error_rate"] = (result["prediction"] - result["actual"]) / result["capacity"]
    result["absolute_error_rate"] = result["signed_error_rate"].abs()
    result["ficr_class"] = ficr_class(result["absolute_error_rate"].to_numpy())
    return result


def build_inference_context(source: pd.DataFrame, base_predictions: pd.DataFrame) -> pd.DataFrame:
    keys = [column for column in ("run_id", "family", "target", "fold_id", "forecast_kst_dtm") if column in source.columns]
    merge_keys = [column for column in ("run_id", "family", "target", "forecast_kst_dtm") if column in source.columns and column in base_predictions.columns]
    if not {"target", "forecast_kst_dtm"}.issubset(merge_keys):
        raise ValueError("Inference context requires target/timestamp-aligned base predictions")
    safe_source_columns = [
        column
        for column in source.columns
        if not _is_teacher_only(column) and column != "prediction"
    ]
    safe_source = source[safe_source_columns].copy()
    base_columns = merge_keys + [column for column in base_predictions.columns if column not in merge_keys]
    validate_inference_columns(base_columns)
    result = safe_source.merge(base_predictions[base_columns], on=merge_keys, how="left", validate="one_to_one")
    if "forecast_kst_dtm" in result:
        timestamps = pd.to_datetime(result["forecast_kst_dtm"])
        result["hour"] = timestamps.dt.hour.astype(int)
        result["dayofweek"] = timestamps.dt.dayofweek.astype(int)
        result["month"] = timestamps.dt.month.astype(int)
    validate_inference_columns(result.columns)
    return result


def align_cross_target_predictions(predictions: pd.DataFrame) -> pd.DataFrame:
    required = {"forecast_kst_dtm", "family", "target", "prediction"}
    missing = required.difference(predictions.columns)
    if missing:
        raise ValueError(f"Cross-target predictions are missing: {sorted(missing)}")
    working = predictions.copy()
    working["capacity"] = working["target"].map(CAPACITY_KWH).astype(float)
    if working["capacity"].isna().any():
        raise ValueError("Unknown target in cross-target predictions")
    working["pred_cf"] = working["prediction"] / working["capacity"]
    family_pivot = working.pivot_table(
        index="forecast_kst_dtm",
        columns=["family", "target"],
        values="pred_cf",
        aggfunc="mean",
    )
    rows = pd.DataFrame(index=family_pivot.index)
    family_names = sorted(working["family"].astype(str).unique())
    aliases = {"kpx_group_1": "g1", "kpx_group_2": "g2", "kpx_group_3": "g3"}
    for target, alias in aliases.items():
        target_values = working.loc[working["target"] == target].groupby("forecast_kst_dtm")["pred_cf"].mean()
        rows[f"pred_cf_{alias}"] = target_values
    rows["pred_cf_g1_minus_g2"] = rows["pred_cf_g1"] - rows["pred_cf_g2"]
    rows["abs_pred_cf_g1_minus_g2"] = rows["pred_cf_g1_minus_g2"].abs()
    for family in family_names:
        g1_key = (family, "kpx_group_1")
        g2_key = (family, "kpx_group_2")
        if g1_key in family_pivot and g2_key in family_pivot:
            normalized_family = re.sub(r"[^a-z0-9]+", "_", family.lower()).strip("_")
            rows[f"{normalized_family}_g1_minus_g2"] = family_pivot[g1_key] - family_pivot[g2_key]
    return rows.reset_index()


def _dtype_family(dtype: object) -> str:
    if pd.api.types.is_numeric_dtype(dtype):
        return "numeric"
    if pd.api.types.is_datetime64_any_dtype(dtype):
        return "datetime"
    if pd.api.types.is_bool_dtype(dtype):
        return "bool"
    return "categorical"


def assert_oof_test_schema_parity(oof: pd.DataFrame, test: pd.DataFrame) -> None:
    if list(oof.columns) != list(test.columns):
        raise ValueError(f"OOF/test schema columns or order differ: {list(oof.columns)} != {list(test.columns)}")
    mismatches = [
        column
        for column in oof.columns
        if _dtype_family(oof[column].dtype) != _dtype_family(test[column].dtype)
    ]
    if mismatches:
        raise ValueError(f"OOF/test schema dtype families differ: {mismatches}")
    validate_inference_columns(oof.columns)
