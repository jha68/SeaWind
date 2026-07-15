from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


OOF_KEYS = ["target", "fold_id", "forecast_kst_dtm"]
REQUIRED_OOF_COLUMNS = [*OOF_KEYS, "actual", "prediction"]
CAPACITY_KWH = {
    "kpx_group_1": 21600.0,
    "kpx_group_2": 21600.0,
    "kpx_group_3": 21000.0,
}
GENERATION_LABELS = ["<10%", "10-30%", "30-50%", "50-70%", ">=70%"]


def classify_family(run_id: str) -> str:
    if run_id.startswith("cat_"):
        return "catboost"
    if run_id.startswith("lgb_"):
        return "lightgbm"
    if run_id.startswith("xgb_"):
        return "xgboost"
    if "ensemble" in run_id or run_id.startswith("gbdt_"):
        return "ensemble"
    return "other"


def normalize_oof(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, encoding="utf-8-sig")
    missing = [column for column in REQUIRED_OOF_COLUMNS if column not in frame]
    if missing:
        raise ValueError(f"{path}: missing OOF columns {missing}")

    frame = frame.copy()
    frame["target"] = frame["target"].astype(str)
    frame["fold_id"] = frame["fold_id"].astype(str)
    frame["forecast_kst_dtm"] = pd.to_datetime(frame["forecast_kst_dtm"])
    if frame.duplicated(OOF_KEYS).any():
        raise ValueError(f"{path}: duplicate OOF keys")

    frame["actual"] = pd.to_numeric(frame["actual"], errors="raise")
    frame["prediction"] = pd.to_numeric(frame["prediction"], errors="raise")
    residual = frame["prediction"] - frame["actual"]
    if "residual" in frame and not np.allclose(
        pd.to_numeric(frame["residual"], errors="raise"),
        residual,
        rtol=0,
        atol=1e-9,
    ):
        raise ValueError(f"{path}: stored residual mismatch")
    frame["residual"] = residual
    frame["abs_error"] = residual.abs()
    return frame.sort_values(OOF_KEYS).reset_index(drop=True)


def audit_oof(candidate: pd.DataFrame, canonical: pd.DataFrame) -> None:
    if not candidate[OOF_KEYS].equals(canonical[OOF_KEYS]):
        raise ValueError("candidate OOF keys do not match canonical OOF keys")
    if not np.allclose(candidate["actual"], canonical["actual"], rtol=0, atol=1e-9):
        raise ValueError("candidate actual values do not match canonical actual values")


def build_base_context(canonical: pd.DataFrame) -> pd.DataFrame:
    context = canonical[[*OOF_KEYS, "actual"]].copy()
    context["forecast_kst_dtm"] = pd.to_datetime(context["forecast_kst_dtm"])
    capacity = context["target"].map(CAPACITY_KWH)
    if capacity.isna().any():
        unknown = sorted(context.loc[capacity.isna(), "target"].unique())
        raise ValueError(f"unknown target capacity: {unknown}")
    context["year"] = context["forecast_kst_dtm"].dt.year
    context["month"] = context["forecast_kst_dtm"].dt.month
    context["year_month"] = context["forecast_kst_dtm"].dt.strftime("%Y-%m")
    context["date"] = context["forecast_kst_dtm"].dt.strftime("%Y-%m-%d")
    context["capacity_factor"] = context["actual"] / capacity
    context["is_official_eval"] = context["capacity_factor"].ge(0.10)
    context["generation_bin"] = pd.cut(
        context["capacity_factor"],
        [-np.inf, 0.10, 0.30, 0.50, 0.70, np.inf],
        labels=GENERATION_LABELS,
        right=False,
    )
    return context


def join_optional_context(
    canonical: pd.DataFrame,
    *,
    stopped: pd.DataFrame | None,
    weather: pd.DataFrame | None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    joined = canonical.copy()
    audit: dict[str, Any] = {}

    joined, audit["stopped"] = _join_context_source(
        joined,
        source=stopped,
        output_columns={"stopped_proxy": ("stopped_proxy", "predicted_label")},
        source_name="stopped",
    )
    joined, audit["weather"] = _join_context_source(
        joined,
        source=weather,
        output_columns={
            "high_scada_wind": ("high_scada_wind",),
            "high_nwp_disagreement": ("high_nwp_disagreement",),
        },
        source_name="weather",
    )
    return joined, audit


def _join_context_source(
    canonical: pd.DataFrame,
    *,
    source: pd.DataFrame | None,
    output_columns: dict[str, tuple[str, ...]],
    source_name: str,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    result = canonical.copy()
    if source is None:
        for output_column in output_columns:
            result[output_column] = np.nan
        return result, {
            "available": False,
            "matched_rows": 0,
            "unmatched_rows": len(result),
            "reason": "source unavailable",
        }

    context = source.copy()
    missing_keys = [column for column in OOF_KEYS if column not in context]
    if missing_keys:
        raise ValueError(f"{source_name} context missing OOF keys {missing_keys}")
    context["target"] = context["target"].astype(str)
    context["fold_id"] = context["fold_id"].astype(str)
    context["forecast_kst_dtm"] = pd.to_datetime(context["forecast_kst_dtm"])
    if context.duplicated(OOF_KEYS).any():
        raise ValueError(f"{source_name} context has duplicate OOF keys")

    selected = context[OOF_KEYS].copy()
    missing_values: list[str] = []
    for output_column, candidates in output_columns.items():
        source_column = next((column for column in candidates if column in context), None)
        if source_column is None:
            selected[output_column] = np.nan
            missing_values.append(output_column)
        else:
            selected[output_column] = context[source_column].to_numpy()

    marker = f"__{source_name}_matched"
    selected[marker] = True
    result = result.merge(selected, on=OOF_KEYS, how="left", validate="one_to_one")
    matched_rows = int(result[marker].fillna(False).sum())
    exact = matched_rows == len(result) and len(context) == len(result) and not missing_values
    result = result.drop(columns=marker)
    if not exact:
        for output_column in output_columns:
            result[output_column] = np.nan
    reason = None
    if missing_values:
        reason = f"missing value columns: {missing_values}"
    elif not exact:
        reason = "OOF keys do not fully match canonical context"
    return result, {
        "available": exact,
        "matched_rows": matched_rows,
        "unmatched_rows": len(result) - matched_rows,
        "reason": reason,
    }


def mark_top_error_days(frame: pd.DataFrame, *, top_n: int = 5) -> pd.DataFrame:
    raise NotImplementedError


def aggregate_run(run_id: str, family: str, frame: pd.DataFrame) -> Any:
    raise NotImplementedError


def decompose_generation_mix(generation: pd.DataFrame) -> pd.DataFrame:
    raise NotImplementedError


def build_peak_consensus(year_month: pd.DataFrame) -> pd.DataFrame:
    raise NotImplementedError


def cluster_near_duplicates(pairwise: pd.DataFrame, *, threshold: float = 0.995) -> pd.DataFrame:
    raise NotImplementedError


def build_diagnostics(root: Path, *, include_weather: bool = True) -> Any:
    raise NotImplementedError


def publish_diagnostics(result: Any, root: Path) -> dict[str, Any]:
    raise NotImplementedError
