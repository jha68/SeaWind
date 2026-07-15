from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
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
    if top_n < 1:
        raise ValueError("top_n must be positive")
    marked = frame.copy()
    daily = (
        marked.groupby(["target", "year_month", "date"], as_index=False, observed=True)[
            "abs_error"
        ]
        .sum()
        .rename(columns={"abs_error": "daily_abs_error"})
        .sort_values(
            ["target", "year_month", "daily_abs_error", "date"],
            ascending=[True, True, False, True],
        )
    )
    daily["error_day_rank"] = daily.groupby(
        ["target", "year_month"], observed=True
    ).cumcount() + 1
    day_count = daily.groupby(["target", "year_month"], observed=True)["date"].transform(
        "size"
    )
    effective_top_n = np.minimum(top_n, np.maximum(day_count - 1, 1))
    daily["is_top_error_day"] = daily["error_day_rank"].le(effective_top_n)
    marked = marked.merge(
        daily,
        on=["target", "year_month", "date"],
        how="left",
        validate="many_to_one",
    )
    stopped = marked.get("stopped_proxy", pd.Series(np.nan, index=marked.index)).eq(1)
    marked["event_bucket"] = np.select(
        [stopped, marked["is_top_error_day"]],
        ["stopped_proxy", "top5_error_day_nonstopped"],
        default="normal",
    )
    return marked


@dataclass(frozen=True)
class RunTables:
    year_month: pd.DataFrame
    calendar_month: pd.DataFrame
    generation_bin: pd.DataFrame
    event: pd.DataFrame
    top_days: pd.DataFrame


def aggregate_run(run_id: str, family: str, frame: pd.DataFrame) -> RunTables:
    marked = mark_top_error_days(frame)
    year_month = _aggregate_metrics(
        marked,
        ["target", "fold_id", "year", "month", "year_month"],
        include_sensitivity=True,
    )
    calendar_month = _aggregate_metrics(marked, ["target", "fold_id", "month"])
    generation_bin = _aggregate_generation_bins(marked)
    event = _aggregate_metrics(
        marked,
        ["target", "fold_id", "year_month", "event_bucket"],
    )
    top_days = (
        marked[
            [
                "target",
                "fold_id",
                "year_month",
                "date",
                "daily_abs_error",
                "error_day_rank",
                "is_top_error_day",
            ]
        ]
        .drop_duplicates()
        .sort_values(["target", "fold_id", "year_month", "error_day_rank"])
        .reset_index(drop=True)
    )

    tables = [year_month, calendar_month, generation_bin, event, top_days]
    for table in tables:
        table.insert(0, "family", family)
        table.insert(0, "run_id", run_id)
    return RunTables(*tables)


def _aggregate_metrics(
    frame: pd.DataFrame,
    group_columns: list[str],
    *,
    include_sensitivity: bool = False,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    grouper: str | list[str] = group_columns[0] if len(group_columns) == 1 else group_columns
    for key, group in frame.groupby(grouper, sort=True, observed=True):
        key_values = (key,) if len(group_columns) == 1 else key
        record = dict(zip(group_columns, key_values, strict=True))
        error_sum = float(group["abs_error"].sum())
        official = group["is_official_eval"].fillna(False).astype(bool)
        record.update(
            {
                "rows": int(len(group)),
                "official_rows": int(official.sum()),
                "abs_error_sum": error_sum,
                "mae": float(group["abs_error"].mean()),
                "official_mae": _masked_mean(group["abs_error"], official),
                "bias": float(group["residual"].mean()),
                "median_abs_error": float(group["abs_error"].median()),
                "p90_abs_error": float(group["abs_error"].quantile(0.90)),
                "actual_mean": float(group["actual"].mean()),
                "capacity_factor_mean": float(group["capacity_factor"].mean()),
                "capacity_factor_p10": float(group["capacity_factor"].quantile(0.10)),
                "capacity_factor_p50": float(group["capacity_factor"].quantile(0.50)),
                "capacity_factor_p90": float(group["capacity_factor"].quantile(0.90)),
                "top5_day_error_contribution": _flag_contribution(
                    group, "is_top_error_day", error_sum
                ),
                "stopped_proxy_row_share": _flag_share(group, "stopped_proxy"),
                "stopped_proxy_error_contribution": _flag_contribution(
                    group, "stopped_proxy", error_sum
                ),
                "high_scada_wind_row_share": _flag_share(group, "high_scada_wind"),
                "high_scada_wind_error_contribution": _flag_contribution(
                    group, "high_scada_wind", error_sum
                ),
                "high_nwp_disagreement_row_share": _flag_share(
                    group, "high_nwp_disagreement"
                ),
                "high_nwp_disagreement_error_contribution": _flag_contribution(
                    group, "high_nwp_disagreement", error_sum
                ),
            }
        )
        if include_sensitivity:
            top = group["is_top_error_day"].fillna(False).astype(bool)
            stopped = group.get(
                "stopped_proxy", pd.Series(np.nan, index=group.index)
            )
            stopped_available = not stopped.isna().all()
            stopped_flag = stopped.eq(1)
            record["mae_excluding_top5_days"] = _masked_mean(group["abs_error"], ~top)
            record["mae_excluding_stopped"] = (
                _masked_mean(group["abs_error"], ~stopped_flag)
                if stopped_available
                else np.nan
            )
            record["mae_excluding_top5_and_stopped"] = (
                _masked_mean(group["abs_error"], ~top & ~stopped_flag)
                if stopped_available
                else np.nan
            )
        rows.append(record)
    return pd.DataFrame(rows)


def _masked_mean(values: pd.Series, mask: pd.Series) -> float:
    selected = values[mask]
    return float(selected.mean()) if len(selected) else np.nan


def _flag_share(group: pd.DataFrame, column: str) -> float:
    if column not in group or group[column].isna().all():
        return np.nan
    return float(group[column].eq(1).mean())


def _flag_contribution(group: pd.DataFrame, column: str, error_sum: float) -> float:
    if column not in group or group[column].isna().all():
        return np.nan
    if error_sum == 0:
        return 0.0
    return float(group.loc[group[column].eq(1), "abs_error"].sum() / error_sum)


def _aggregate_generation_bins(frame: pd.DataFrame) -> pd.DataFrame:
    group_columns = ["target", "fold_id", "year_month", "generation_bin"]
    grouped = (
        frame.groupby(group_columns, as_index=False, observed=True)
        .agg(
            rows=("abs_error", "size"),
            abs_error_sum=("abs_error", "sum"),
            mae=("abs_error", "mean"),
            bias=("residual", "mean"),
        )
        .sort_values(group_columns)
        .reset_index(drop=True)
    )
    month_totals = grouped.groupby(
        ["target", "fold_id", "year_month"], observed=True
    ).agg(total_rows=("rows", "sum"), total_abs_error=("abs_error_sum", "sum"))
    grouped = grouped.join(month_totals, on=["target", "fold_id", "year_month"])
    grouped["row_share"] = grouped["rows"] / grouped["total_rows"]
    grouped["abs_error_contribution"] = np.where(
        grouped["total_abs_error"].eq(0),
        0.0,
        grouped["abs_error_sum"] / grouped["total_abs_error"],
    )
    return grouped.drop(columns=["total_rows", "total_abs_error"])


def decompose_generation_mix(generation: pd.DataFrame) -> pd.DataFrame:
    key_columns = ["run_id", "family", "target", "fold_id"]
    rows: list[dict[str, Any]] = []
    for key, group in generation.groupby(key_columns, sort=True, observed=True):
        months = sorted(group["year_month"].unique())
        if len(months) < 2:
            continue
        for focus_month in months:
            focus = group.loc[group["year_month"].eq(focus_month)]
            baseline = group.loc[group["year_month"].ne(focus_month)]
            if baseline.empty:
                continue
            focus_bins = focus.set_index("generation_bin")
            baseline_bins = baseline.groupby("generation_bin", observed=True).agg(
                rows=("rows", "sum"),
                abs_error_sum=("abs_error_sum", "sum"),
            )
            baseline_bins["mae"] = baseline_bins["abs_error_sum"] / baseline_bins["rows"]
            bins = focus_bins.index.union(baseline_bins.index)
            focus_rows = focus_bins["rows"].reindex(bins, fill_value=0).astype(float)
            baseline_rows = baseline_bins["rows"].reindex(bins, fill_value=0).astype(float)
            focus_mae_by_bin = focus_bins["mae"].reindex(bins)
            baseline_mae_by_bin = baseline_bins["mae"].reindex(bins)
            baseline_mae_by_bin = baseline_mae_by_bin.fillna(focus_mae_by_bin)
            focus_mae_by_bin = focus_mae_by_bin.fillna(baseline_mae_by_bin)

            p_focus = focus_rows / focus_rows.sum()
            p_baseline = baseline_rows / baseline_rows.sum()
            composition = float(((p_focus - p_baseline) * baseline_mae_by_bin).sum())
            within = float((p_focus * (focus_mae_by_bin - baseline_mae_by_bin)).sum())
            focus_mae = float((p_focus * focus_mae_by_bin).sum())
            baseline_mae = float((p_baseline * baseline_mae_by_bin).sum())
            observed = focus_mae - baseline_mae
            record = dict(zip(key_columns, key, strict=True))
            record.update(
                {
                    "year_month": focus_month,
                    "baseline_month_count": len(months) - 1,
                    "focus_mae": focus_mae,
                    "baseline_mae": baseline_mae,
                    "observed_mae_delta": observed,
                    "composition_effect": composition,
                    "within_bin_effect": within,
                    "reconciliation_error": observed - composition - within,
                }
            )
            rows.append(record)
    return pd.DataFrame(rows)


def build_peak_consensus(year_month: pd.DataFrame) -> pd.DataFrame:
    required = {"run_id", "target", "year", "year_month", "mae"}
    missing = sorted(required.difference(year_month.columns))
    if missing:
        raise ValueError(f"year-month table missing columns {missing}")

    working = year_month.copy()
    if "rows" in working:
        working["weighted_error"] = working["mae"] * working["rows"]
        collapsed = (
            working.groupby(
                ["run_id", "target", "year", "year_month"],
                as_index=False,
                observed=True,
            )
            .agg(weighted_error=("weighted_error", "sum"), rows=("rows", "sum"))
        )
        collapsed["mae"] = collapsed["weighted_error"] / collapsed["rows"]
    else:
        collapsed = (
            working.groupby(
                ["run_id", "target", "year", "year_month"],
                as_index=False,
                observed=True,
            )["mae"]
            .mean()
        )

    peaks = (
        collapsed.sort_values(
            ["run_id", "target", "year", "mae", "year_month"],
            ascending=[True, True, True, False, True],
        )
        .groupby(["run_id", "target", "year"], as_index=False, observed=True)
        .first()
    )
    counts = (
        peaks.groupby(["target", "year", "year_month"], as_index=False, observed=True)
        .agg(run_count=("run_id", "nunique"))
    )
    totals = peaks.groupby(["target", "year"], observed=True)["run_id"].nunique()
    counts = counts.join(totals.rename("total_runs"), on=["target", "year"])
    counts["share"] = counts["run_count"] / counts["total_runs"]
    counts["scope"] = "year"
    counts["scope_value"] = counts["year"].astype(str)
    counts = counts.rename(columns={"year_month": "peak_year_month"})
    counts["peak_calendar_month"] = pd.NA

    calendar = collapsed.copy()
    calendar["calendar_month"] = calendar["year_month"].str[-2:].astype(int)
    calendar = (
        calendar.groupby(
            ["run_id", "target", "calendar_month"], as_index=False, observed=True
        )["mae"]
        .mean()
    )
    calendar_peaks = (
        calendar.sort_values(
            ["run_id", "target", "mae", "calendar_month"],
            ascending=[True, True, False, True],
        )
        .groupby(["run_id", "target"], as_index=False, observed=True)
        .first()
    )
    calendar_counts = (
        calendar_peaks.groupby(
            ["target", "calendar_month"], as_index=False, observed=True
        )
        .agg(run_count=("run_id", "nunique"))
    )
    calendar_totals = calendar_peaks.groupby("target", observed=True)["run_id"].nunique()
    calendar_counts = calendar_counts.join(
        calendar_totals.rename("total_runs"), on="target"
    )
    calendar_counts["share"] = calendar_counts["run_count"] / calendar_counts["total_runs"]
    calendar_counts["scope"] = "calendar"
    calendar_counts["scope_value"] = "all"
    calendar_counts["peak_year_month"] = pd.NA
    calendar_counts = calendar_counts.rename(
        columns={"calendar_month": "peak_calendar_month"}
    )
    result_columns = [
        "scope",
        "scope_value",
        "target",
        "peak_year_month",
        "peak_calendar_month",
        "run_count",
        "total_runs",
        "share",
    ]
    return pd.concat(
        [counts[result_columns], calendar_counts[result_columns]], ignore_index=True
    ).sort_values(
        ["target", "scope", "scope_value", "share"],
        ascending=[True, True, True, False],
    ).reset_index(drop=True)


def pairwise_residual_correlations(
    residuals: pd.DataFrame, targets: pd.Series
) -> pd.DataFrame:
    if len(residuals) != len(targets):
        raise ValueError("residual matrix and targets must have the same row count")
    rows: list[dict[str, Any]] = []
    target_values = pd.Series(targets).reset_index(drop=True)
    matrix = residuals.reset_index(drop=True)
    for target in sorted(target_values.unique()):
        subset = matrix.loc[target_values.eq(target)]
        for run_a, run_b in combinations(matrix.columns, 2):
            correlation = subset[run_a].corr(subset[run_b])
            rows.append(
                {
                    "target": target,
                    "run_a": run_a,
                    "run_b": run_b,
                    "rows": int(len(subset)),
                    "residual_correlation": float(correlation),
                }
            )
    return pd.DataFrame(rows)


def cluster_near_duplicates(pairwise: pd.DataFrame, *, threshold: float = 0.995) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for target, group in pairwise.groupby("target", sort=True, observed=True):
        run_ids = sorted(set(group["run_a"]).union(group["run_b"]))
        parent = {run_id: run_id for run_id in run_ids}

        def find(run_id: str) -> str:
            while parent[run_id] != run_id:
                parent[run_id] = parent[parent[run_id]]
                run_id = parent[run_id]
            return run_id

        def union(run_a: str, run_b: str) -> None:
            root_a, root_b = find(run_a), find(run_b)
            if root_a == root_b:
                return
            lower, higher = sorted((root_a, root_b))
            parent[higher] = lower

        eligible = group.loc[group["residual_correlation"].ge(threshold)]
        for pair in eligible.itertuples(index=False):
            union(pair.run_a, pair.run_b)

        components: dict[str, list[str]] = {}
        for run_id in run_ids:
            components.setdefault(find(run_id), []).append(run_id)
        ordered_components = sorted(
            (sorted(members) for members in components.values()), key=lambda members: members[0]
        )
        for cluster_number, members in enumerate(ordered_components, start=1):
            cluster_id = f"{target}_C{cluster_number:02d}"
            representative = members[0]
            for run_id in members:
                rows.append(
                    {
                        "target": target,
                        "run_id": run_id,
                        "cluster_id": cluster_id,
                        "cluster_size": len(members),
                        "representative_run_id": representative,
                    }
                )
    return pd.DataFrame(rows)


def build_diagnostics(root: Path, *, include_weather: bool = True) -> Any:
    raise NotImplementedError


def publish_diagnostics(result: Any, root: Path) -> dict[str, Any]:
    raise NotImplementedError
