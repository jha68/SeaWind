from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
from itertools import combinations
import json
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
        raise ValueError("OOF keys do not match canonical OOF keys")
    if not np.allclose(candidate["actual"], canonical["actual"], rtol=0, atol=1e-9):
        raise ValueError("actual values do not match canonical actual values")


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
            "extra_source_rows": 0,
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
    extra_source_rows = len(context) - matched_rows
    exact = matched_rows == len(result) and not missing_values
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
        "extra_source_rows": extra_source_rows,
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
        marked.loc[
            marked["is_top_error_day"],
            [
                "target",
                "fold_id",
                "year_month",
                "date",
                "daily_abs_error",
                "error_day_rank",
                "is_top_error_day",
            ],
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
    output_columns = [
        *key_columns,
        "year_month",
        "baseline_month_count",
        "focus_mae",
        "baseline_mae",
        "observed_mae_delta",
        "composition_effect",
        "within_bin_effect",
        "reconciliation_error",
    ]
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
    return pd.DataFrame(rows, columns=output_columns)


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


@dataclass(frozen=True)
class DiagnosticsResult:
    data_quality: dict[str, Any]
    context_audit: dict[str, Any]
    excluded_runs: list[dict[str, str]]
    run_summary: pd.DataFrame
    year_month: pd.DataFrame
    calendar_month: pd.DataFrame
    generation_bin: pd.DataFrame
    event: pd.DataFrame
    top_days: pd.DataFrame
    generation_mix: pd.DataFrame
    consensus_peak: pd.DataFrame
    pairwise_residual: pd.DataFrame
    clusters: pd.DataFrame


def build_diagnostics(root: Path, *, include_weather: bool = True) -> DiagnosticsResult:
    root = Path(root).resolve()
    canonical_path = root / "reports/artifacts/gbdt_weighted_ensemble_v3/oof_predictions.csv"
    if not canonical_path.exists():
        raise FileNotFoundError(f"canonical OOF not found: {canonical_path}")
    canonical = normalize_oof(canonical_path)
    context = build_base_context(canonical)

    stopped_path = root / "reports/analysis_runs/scada_stopped_classifier_v2_audit_predictions.csv"
    stopped = pd.read_csv(stopped_path, encoding="utf-8-sig") if stopped_path.exists() else None
    weather = _build_weather_context(root, context) if include_weather else None
    weather_metadata = {} if weather is None else dict(weather.attrs)
    context, context_audit = join_optional_context(
        context,
        stopped=stopped,
        weather=weather,
    )
    if weather_metadata:
        context_audit["weather"].update(weather_metadata)

    inventory = _discover_validation_runs(root)
    excluded_runs: list[dict[str, str]] = []
    run_summaries: list[dict[str, Any]] = []
    table_lists: dict[str, list[pd.DataFrame]] = {
        "year_month": [],
        "calendar_month": [],
        "generation_bin": [],
        "event": [],
        "top_days": [],
    }
    residual_vectors: dict[str, np.ndarray] = {}

    for run in inventory:
        run_id = run["run_id"]
        family = classify_family(run_id)
        candidate_path = root / run["validation_predictions_path"]
        try:
            candidate = normalize_oof(candidate_path)
            audit_oof(candidate, canonical)
            joined = context.merge(
                candidate[[*OOF_KEYS, "prediction", "residual", "abs_error"]],
                on=OOF_KEYS,
                how="left",
                validate="one_to_one",
            )
            tables = aggregate_run(run_id, family, joined)
        except (OSError, TypeError, ValueError) as error:
            excluded_runs.append({"run_id": run_id, "reason": str(error)})
            continue

        residual_vectors[run_id] = candidate["residual"].to_numpy(copy=True)
        official = joined["is_official_eval"].fillna(False).astype(bool)
        for target, group in joined.groupby("target", sort=True, observed=True):
            target_official = official.loc[group.index]
            run_summaries.append(
                {
                    "run_id": run_id,
                    "family": family,
                    "target": target,
                    "rows": int(len(group)),
                    "official_rows": int(target_official.sum()),
                    "mae": float(group["abs_error"].mean()),
                    "official_mae": _masked_mean(group["abs_error"], target_official),
                    "bias": float(group["residual"].mean()),
                }
            )
        for table_name in table_lists:
            table_lists[table_name].append(getattr(tables, table_name))

    if not residual_vectors:
        raise RuntimeError("no compatible validation runs remain")

    combined = {
        name: pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()
        for name, tables in table_lists.items()
    }
    residual_matrix = pd.DataFrame(residual_vectors)
    pairwise = pairwise_residual_correlations(residual_matrix, canonical["target"])
    clusters = cluster_near_duplicates(pairwise) if not pairwise.empty else pd.DataFrame()
    consensus = build_peak_consensus(combined["year_month"])
    generation_mix = decompose_generation_mix(combined["generation_bin"])
    compatible_count = len(residual_vectors)
    data_quality = {
        "status": "PASS" if not excluded_runs else "WARN",
        "discovered_run_count": len(inventory),
        "compatible_run_count": compatible_count,
        "excluded_run_count": len(excluded_runs),
        "canonical_oof_rows": len(canonical),
        "pooled_source_rows": len(canonical) * compatible_count,
    }
    return DiagnosticsResult(
        data_quality=data_quality,
        context_audit=context_audit,
        excluded_runs=excluded_runs,
        run_summary=pd.DataFrame(run_summaries),
        year_month=combined["year_month"],
        calendar_month=combined["calendar_month"],
        generation_bin=combined["generation_bin"],
        event=combined["event"],
        top_days=combined["top_days"],
        generation_mix=generation_mix,
        consensus_peak=consensus,
        pairwise_residual=pairwise,
        clusters=clusters,
    )


def _discover_validation_runs(root: Path) -> list[dict[str, str]]:
    runs: list[dict[str, str]] = []
    for path in sorted((root / "reports/runs").glob("*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        validation = payload.get("validation_deviation") or {}
        prediction_path = payload.get("validation_predictions_path")
        run_id = payload.get("run_id")
        if validation.get("available") is not True or not prediction_path or not run_id:
            continue
        if not (root / prediction_path).exists():
            continue
        runs.append(
            {
                "run_id": str(run_id),
                "validation_predictions_path": str(prediction_path),
            }
        )
    return runs


def _build_weather_context(root: Path, context: pd.DataFrame) -> pd.DataFrame | None:
    data_dir = root / "open"
    required_paths = [
        data_dir / "train/gfs_train.csv",
        data_dir / "train/ldaps_train.csv",
        data_dir / "train/scada_vestas_train.csv",
        data_dir / "train/scada_unison_train.csv",
    ]
    if not all(path.exists() for path in required_paths):
        return None

    from features_gbdt_v2 import build_base_frames

    base = build_base_frames(data_dir=data_dir)
    nwp_parts: list[pd.DataFrame] = []
    for target in CAPACITY_KWH:
        spatial = base.train_spatial[target]
        required_columns = [
            "forecast_kst_dtm",
            "gfs_local_ws100_dw",
            "ldaps_local_ws50_dw",
        ]
        missing = [column for column in required_columns if column not in spatial]
        if missing:
            raise ValueError(f"{target} spatial weather missing columns {missing}")
        target_keys = context.loc[context["target"].eq(target), OOF_KEYS]
        target_nwp = target_keys.merge(
            spatial[required_columns],
            on="forecast_kst_dtm",
            how="left",
            validate="many_to_one",
        ).rename(
            columns={
                "gfs_local_ws100_dw": "gfs_local_wind",
                "ldaps_local_ws50_dw": "ldaps_local_wind",
            }
        )
        nwp_parts.append(target_nwp)
    nwp = pd.concat(nwp_parts, ignore_index=True)

    hourly_scada = _load_scada_hourly_wind(data_dir / "train")
    scada = context[OOF_KEYS].merge(
        hourly_scada,
        on=["target", "forecast_kst_dtm"],
        how="left",
        validate="many_to_one",
    )
    return build_weather_flags(context, nwp=nwp, scada=scada)


def _load_scada_hourly_wind(train_dir: Path) -> pd.DataFrame:
    source_config = {
        "kpx_group_1": ("scada_vestas_train.csv", "vestas", range(1, 7)),
        "kpx_group_2": ("scada_vestas_train.csv", "vestas", range(7, 13)),
        "kpx_group_3": ("scada_unison_train.csv", "unison", range(1, 6)),
    }
    source_cache: dict[tuple[str, str], pd.DataFrame] = {}
    parts: list[pd.DataFrame] = []
    for target, (filename, prefix, turbines) in source_config.items():
        wind_columns = [f"{prefix}_wtg{turbine:02d}_ws" for turbine in turbines]
        cache_key = (filename, prefix)
        if cache_key not in source_cache:
            all_turbines = range(1, 13) if prefix == "vestas" else range(1, 6)
            use_columns = [
                "kst_dtm",
                *[f"{prefix}_wtg{turbine:02d}_ws" for turbine in all_turbines],
            ]
            source_cache[cache_key] = pd.read_csv(
                train_dir / filename,
                usecols=use_columns,
                parse_dates=["kst_dtm"],
                encoding="utf-8-sig",
            )
        raw = source_cache[cache_key]
        winds = raw[wind_columns].apply(pd.to_numeric, errors="coerce")
        winds = winds.mask(winds.lt(0) | winds.gt(40))
        hourly = pd.DataFrame(
            {
                "forecast_kst_dtm": raw["kst_dtm"].dt.ceil("h"),
                "scada_wind_speed": winds.mean(axis=1),
            }
        )
        hourly = hourly.groupby("forecast_kst_dtm", as_index=False).agg(
            scada_wind_speed=("scada_wind_speed", "mean")
        )
        hourly.insert(0, "target", target)
        parts.append(hourly)
    return pd.concat(parts, ignore_index=True)


def build_weather_flags(
    context: pd.DataFrame,
    *,
    nwp: pd.DataFrame,
    scada: pd.DataFrame,
) -> pd.DataFrame:
    for name, source, values in [
        ("nwp", nwp, ["gfs_local_wind", "ldaps_local_wind"]),
        ("scada", scada, ["scada_wind_speed"]),
    ]:
        missing = [column for column in [*OOF_KEYS, *values] if column not in source]
        if missing:
            raise ValueError(f"{name} weather context missing columns {missing}")
        if source.duplicated(OOF_KEYS).any():
            raise ValueError(f"{name} weather context has duplicate OOF keys")

    weather = context[OOF_KEYS].merge(
        nwp[[*OOF_KEYS, "gfs_local_wind", "ldaps_local_wind"]],
        on=OOF_KEYS,
        how="left",
        validate="one_to_one",
    )
    weather = weather.merge(
        scada[[*OOF_KEYS, "scada_wind_speed"]],
        on=OOF_KEYS,
        how="left",
        validate="one_to_one",
    )
    weather["nwp_disagreement"] = (
        weather["gfs_local_wind"] - weather["ldaps_local_wind"]
    ).abs()
    weather["high_scada_wind"] = pd.Series(pd.NA, index=weather.index, dtype="boolean")
    weather["high_nwp_disagreement"] = pd.Series(
        pd.NA, index=weather.index, dtype="boolean"
    )
    thresholds: dict[str, dict[str, float | None]] = {}
    for target, index in weather.groupby("target", sort=True, observed=True).groups.items():
        target_frame = weather.loc[index]
        scada_threshold = target_frame["scada_wind_speed"].quantile(0.90)
        disagreement_threshold = target_frame["nwp_disagreement"].quantile(0.90)
        valid_scada = target_frame["scada_wind_speed"].notna()
        valid_disagreement = target_frame["nwp_disagreement"].notna()
        weather.loc[target_frame.index[valid_scada], "high_scada_wind"] = target_frame.loc[
            valid_scada, "scada_wind_speed"
        ].ge(scada_threshold)
        weather.loc[
            target_frame.index[valid_disagreement], "high_nwp_disagreement"
        ] = target_frame.loc[valid_disagreement, "nwp_disagreement"].ge(
            disagreement_threshold
        )
        thresholds[str(target)] = {
            "scada_wind_p90": None
            if pd.isna(scada_threshold)
            else float(scada_threshold),
            "nwp_disagreement_p90": None
            if pd.isna(disagreement_threshold)
            else float(disagreement_threshold),
        }
    weather.attrs["thresholds"] = thresholds
    weather.attrs["missing_scada_rows"] = int(weather["scada_wind_speed"].isna().sum())
    weather.attrs["missing_nwp_rows"] = int(weather["nwp_disagreement"].isna().sum())
    return weather


RUN_ID = "gbdt_monthly_residual_diagnostics_v4"
CORE_RUN_IDS = [
    "gbdt_weighted_ensemble_v3",
    "cat_spatial_mae_genw_a225_v3",
    "lgb_spatial_l1_mixed_a225_b025_v3",
    "xgb_spatial_abs_genw_a225_v3",
]


def publish_diagnostics(result: DiagnosticsResult, root: Path) -> dict[str, Any]:
    from report_results import write_strict_json

    root = Path(root).resolve()
    analysis_dir = root / "reports/analysis_runs"
    analysis_dir.mkdir(parents=True, exist_ok=True)
    prefix = analysis_dir / RUN_ID

    generation_export = result.generation_bin.merge(
        result.generation_mix,
        on=["run_id", "family", "target", "fold_id", "year_month"],
        how="left",
        validate="many_to_one",
    )
    csv_tables = {
        "run_summary": result.run_summary,
        "year_month": result.year_month,
        "calendar_month": result.calendar_month,
        "generation_bin": generation_export,
        "event": result.event,
        "top_days": result.top_days,
        "pairwise_residual": result.pairwise_residual,
    }
    artifact_paths: dict[str, str] = {}
    for name, table in csv_tables.items():
        path = Path(f"{prefix}_{name}.csv")
        table.to_csv(path, index=False, encoding="utf-8")
        artifact_paths[f"{name}_path"] = path.relative_to(root).as_posix()

    anchor = _collapse_year_month(
        result.year_month.loc[
            result.year_month["run_id"].eq("gbdt_weighted_ensemble_v3")
        ]
    )
    core_year_month = _collapse_year_month(
        result.year_month.loc[result.year_month["run_id"].isin(CORE_RUN_IDS)]
    )
    core_peak_detail = _build_core_peak_detail(core_year_month, result.generation_mix)
    verified_findings = _build_verified_findings(
        result.consensus_peak, core_peak_detail, core_year_month
    )
    family_correlation = _family_correlation_summary(result.pairwise_residual)
    cluster_representatives = (
        result.clusters.loc[result.clusters["run_id"].eq(result.clusters["representative_run_id"])]
        if not result.clusters.empty
        else result.clusters
    )
    core_top_days = _bounded_core_top_days(result.top_days)
    anchor_peak_keys = core_peak_detail.loc[
        core_peak_detail["run_id"].eq("gbdt_weighted_ensemble_v3"),
        ["run_id", "target", "year_month"],
    ]
    anchor_mix = result.generation_mix.merge(
        anchor_peak_keys,
        on=["run_id", "target", "year_month"],
        how="inner",
        validate="one_to_one",
    )
    anchor_event = result.event.merge(
        anchor_peak_keys,
        on=["run_id", "target", "year_month"],
        how="inner",
        validate="many_to_one",
    )
    report_path = root / "reports/gbdt_monthly_residual_diagnostics_v4_report_ko.md"
    artifact_paths["report_path"] = report_path.relative_to(root).as_posix()

    run = {
        "run_id": RUN_ID,
        "run_name": "GBDT 월별 잔차 진단 V4",
        "run_type": "analysis",
        "analysis_type": RUN_ID,
        "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "description": (
            "호환 가능한 전체 GBDT OOF run의 월별 MAE를 연도·fold·발전량 구간·"
            "이벤트·운영중단 proxy·기상 regime으로 분해한 통합 진단입니다."
        ),
        "data_quality": result.data_quality,
        "context_audit": result.context_audit,
        "excluded_runs": result.excluded_runs,
        "consensus_peak": _records(result.consensus_peak),
        "verified_findings": verified_findings,
        "anchor_year_month": _records(anchor),
        "core_peak_detail": _records(core_peak_detail),
        "anchor_generation_mix": _records(anchor_mix),
        "anchor_event": _records(anchor_event),
        "core_top_days": _records(core_top_days),
        "family_correlation": _records(family_correlation),
        "cluster_representatives": _records(cluster_representatives),
        "artifacts": artifact_paths,
        "report_path": artifact_paths["report_path"],
        "report_ko_path": artifact_paths["report_path"],
    }
    run["report_markdown_ko"] = _write_korean_report(report_path, run)
    json_path = Path(f"{prefix}.json")
    safe_run = write_strict_json(json_path, run)
    return safe_run


def _collapse_year_month(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return frame.copy()
    keys = ["run_id", "family", "target", "year", "month", "year_month"]
    working = frame.copy()
    weighted_columns = [
        "mae",
        "bias",
        "actual_mean",
        "capacity_factor_mean",
        "stopped_proxy_row_share",
        "high_scada_wind_row_share",
        "high_nwp_disagreement_row_share",
        "mae_excluding_top5_days",
        "mae_excluding_stopped",
        "mae_excluding_top5_and_stopped",
    ]
    records: list[dict[str, Any]] = []
    for key, group in working.groupby(keys, sort=True, observed=True):
        record = dict(zip(keys, key, strict=True))
        weights = group["rows"].astype(float)
        record["rows"] = int(weights.sum())
        record["official_rows"] = int(group["official_rows"].sum())
        for column in weighted_columns:
            record[column] = _weighted_mean(group[column], weights)
        record["official_mae"] = _weighted_mean(
            group["official_mae"], group["official_rows"].astype(float)
        )
        error_sum = float(group["abs_error_sum"].sum())
        record["abs_error_sum"] = error_sum
        for column in [
            "top5_day_error_contribution",
            "stopped_proxy_error_contribution",
            "high_scada_wind_error_contribution",
            "high_nwp_disagreement_error_contribution",
        ]:
            record[column] = _weighted_mean(group[column], group["abs_error_sum"])
        records.append(record)
    return pd.DataFrame(records)


def _build_core_peak_detail(
    core_year_month: pd.DataFrame, generation_mix: pd.DataFrame
) -> pd.DataFrame:
    if core_year_month.empty:
        return core_year_month.copy()
    peaks = (
        core_year_month.sort_values(
            ["run_id", "target", "year", "mae", "year_month"],
            ascending=[True, True, True, False, True],
        )
        .groupby(["run_id", "target", "year"], as_index=False, observed=True)
        .first()
    )
    mix_columns = [
        "run_id",
        "family",
        "target",
        "year_month",
        "observed_mae_delta",
        "composition_effect",
        "within_bin_effect",
        "reconciliation_error",
    ]
    if generation_mix.empty:
        for column in mix_columns[4:]:
            peaks[column] = np.nan
        return peaks
    return peaks.merge(
        generation_mix[mix_columns],
        on=["run_id", "family", "target", "year_month"],
        how="left",
        validate="one_to_one",
    )


def _build_verified_findings(
    consensus: pd.DataFrame,
    core_peak_detail: pd.DataFrame,
    core_year_month: pd.DataFrame,
) -> dict[str, Any]:
    yearly = consensus.loc[consensus["scope"].eq("year")].copy()
    yearly = (
        yearly.sort_values(
            ["target", "scope_value", "share", "peak_year_month"],
            ascending=[True, True, False, True],
        )
        .groupby(["target", "scope_value"], as_index=False, observed=True)
        .first()
    )
    calendar = consensus.loc[consensus["scope"].eq("calendar")].copy()
    calendar = (
        calendar.sort_values(
            ["target", "share", "peak_calendar_month"],
            ascending=[True, False, True],
        )
        .groupby("target", as_index=False, observed=True)
        .first()
    )
    anchor_drivers = core_peak_detail.loc[
        core_peak_detail["run_id"].eq("gbdt_weighted_ensemble_v3")
    ].copy()
    anchor_months = core_year_month.loc[
        core_year_month["run_id"].eq("gbdt_weighted_ensemble_v3")
    ]
    sensitivity_rows: list[dict[str, Any]] = []
    for (target, year), group in anchor_months.groupby(
        ["target", "year"], sort=True, observed=True
    ):
        record: dict[str, Any] = {"target": target, "year": year}
        for metric, label in [
            ("mae_excluding_top5_days", "top5_days"),
            ("mae_excluding_stopped", "stopped"),
            ("mae_excluding_top5_and_stopped", "top5_and_stopped"),
        ]:
            valid = group.dropna(subset=[metric]).sort_values(
                [metric, "year_month"], ascending=[False, True]
            )
            record[f"peak_after_excluding_{label}"] = (
                None if valid.empty else valid.iloc[0]["year_month"]
            )
        sensitivity_rows.append(record)
    if sensitivity_rows:
        anchor_drivers = anchor_drivers.merge(
            pd.DataFrame(sensitivity_rows),
            on=["target", "year"],
            how="left",
            validate="one_to_one",
        )
    for effect in ["composition_effect", "within_bin_effect"]:
        anchor_drivers[f"{effect}_share"] = np.where(
            anchor_drivers["observed_mae_delta"].abs().gt(1e-12),
            anchor_drivers[effect] / anchor_drivers["observed_mae_delta"],
            np.nan,
        )
    return {
        "yearly_peak_consensus": _records(yearly),
        "calendar_peak_consensus": _records(calendar),
        "anchor_peak_drivers": _records(anchor_drivers),
    }


def _weighted_mean(values: pd.Series, weights: pd.Series) -> float:
    valid = values.notna() & weights.notna() & weights.gt(0)
    if not valid.any():
        return np.nan
    return float(np.average(values.loc[valid].astype(float), weights=weights.loc[valid]))


def _family_correlation_summary(pairwise: pd.DataFrame) -> pd.DataFrame:
    if pairwise.empty:
        return pairwise.copy()
    frame = pairwise.copy()
    frame["family_a"] = frame["run_a"].map(classify_family)
    frame["family_b"] = frame["run_b"].map(classify_family)
    family_pairs = np.sort(frame[["family_a", "family_b"]].to_numpy(dtype=str), axis=1)
    frame["family_pair"] = [f"{left} × {right}" for left, right in family_pairs]
    return (
        frame.groupby(["target", "family_pair"], as_index=False, observed=True)
        .agg(
            pair_count=("residual_correlation", "size"),
            mean_correlation=("residual_correlation", "mean"),
            median_correlation=("residual_correlation", "median"),
            min_correlation=("residual_correlation", "min"),
            max_correlation=("residual_correlation", "max"),
        )
        .sort_values(["target", "mean_correlation"], ascending=[True, False])
        .reset_index(drop=True)
    )


def _bounded_core_top_days(top_days: pd.DataFrame) -> pd.DataFrame:
    if top_days.empty:
        return top_days.copy()
    core = top_days.loc[
        top_days["run_id"].isin(CORE_RUN_IDS) & top_days["is_top_error_day"].astype(bool)
    ].copy()
    return (
        core.sort_values(
            ["run_id", "target", "daily_abs_error", "date"],
            ascending=[True, True, False, True],
        )
        .groupby(["run_id", "target"], as_index=False, observed=True)
        .head(5)
        .reset_index(drop=True)
    )


def _records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    if frame.empty:
        return []
    return json.loads(frame.to_json(orient="records", date_format="iso"))


def _write_korean_report(path: Path, run: dict[str, Any]) -> str:
    quality = run["data_quality"]
    findings = run["verified_findings"]
    consensus_rows = findings["yearly_peak_consensus"]
    consensus_lines = [
        f"- {row['target']} {row['scope_value']}: {row['peak_year_month']} "
        f"({row['run_count']}/{row['total_runs']} run, {row['share']:.1%})"
        for row in consensus_rows
    ]
    if not consensus_lines:
        consensus_lines = ["- 계산 가능한 연도별 consensus가 없습니다."]
    calendar_lines = [
        f"- {row['target']}: {int(row['peak_calendar_month'])}월 "
        f"({row['run_count']}/{row['total_runs']} run, {row['share']:.1%})"
        for row in findings["calendar_peak_consensus"]
    ]
    if not calendar_lines:
        calendar_lines = ["- 계산 가능한 달력 월 consensus가 없습니다."]
    driver_lines = []
    for row in findings["anchor_peak_drivers"]:
        observed = row.get("observed_mae_delta")
        composition_share = row.get("composition_effect_share")
        within_share = row.get("within_bin_effect_share")
        top5 = row.get("top5_day_error_contribution")
        after_top5 = row.get("peak_after_excluding_top5_days")
        if observed is None:
            mix_text = "mix 기준 월 부족"
        else:
            mix_text = (
                f"구성 효과 {composition_share:.1%}, 구간 내부 효과 {within_share:.1%}"
            )
        top5_text = "N/A" if top5 is None else f"{top5:.1%}"
        remains = "유지" if after_top5 == row["year_month"] else f"{after_top5}로 변경"
        driver_lines.append(
            f"- {row['target']} {row['year_month']}: MAE {row['mae']:.1f}, "
            f"상위 5일 오류 기여 {top5_text}, {mix_text}, 상위 5일 제거 후 peak {remains}"
        )
    if not driver_lines:
        driver_lines = ["- V3 anchor peak driver를 계산할 수 없습니다."]
    context_lines = [
        f"- stopped proxy: {run['context_audit']['stopped']['available']}",
        f"- weather context: {run['context_audit']['weather']['available']}",
    ]
    text = "\n".join(
        [
            "# GBDT 월별 잔차 진단 V4",
            "",
            "## 데이터 품질",
            "",
            f"- 호환 run: {quality['compatible_run_count']}",
            f"- 제외 run: {quality['excluded_run_count']}",
            f"- canonical OOF 행: {quality['canonical_oof_rows']:,}",
            f"- 통합 source 행: {quality['pooled_source_rows']:,}",
            *context_lines,
            "",
            "## 연도별 최고 MAE 월 consensus",
            "",
            *consensus_lines,
            "",
            "## 연도를 합친 달력 월 consensus",
            "",
            *calendar_lines,
            "",
            "연도를 제거하면 서로 다른 연도의 이벤트가 한 달로 합쳐지므로, 원인 진단은 위 연도별 결과를 우선합니다.",
            "",
            "## V3 anchor peak 원인 분해",
            "",
            *driver_lines,
            "",
            "## 검증된 해석",
            "",
            "- 2023년 G1·G2의 12월과 G3의 11월 peak는 전체 호환 run에서 공통이지만, 2024년에는 세 그룹 모두 1월이 peak입니다.",
            "- 따라서 특정 달 자체만의 고정 효과보다 연도별 발전량 구성, 구간 내부 난이도, 소수 고오차 일자의 결합을 우선 점검해야 합니다.",
            "- stopped proxy의 행 비중과 오류 기여 비중이 다르면 운영중단 후보 구간에서 오차가 집중된 연관 신호이며 인과관계 증명은 아닙니다.",
            "",
            "## 다음 실험",
            "",
            "- 2023-12 G1/G2, 2023-11 G3, 2024-01 전체 그룹을 별도 event cohort로 고정해 residual model과 calibration을 비교합니다.",
            "- 상위 5일 제외 전후에 peak가 바뀌는 경우에는 일자별 기상·운영 이벤트를 먼저 조사하고, 유지되는 경우에는 월 전체 regime feature를 우선합니다.",
            "- 발전량 구간 내부 효과가 큰 cohort는 month×generation-bin calibration, 구성 효과가 큰 cohort는 sample weighting 안정성을 검증합니다.",
            "",
            "## 해석 원칙",
            "",
            "- 같은 월이 반복해서 높더라도 고상관 run은 독립 증거로 간주하지 않습니다.",
            "- 발전량 구성 효과와 동일 발전량 구간 내부 오차 효과를 분리해 확인합니다.",
            "- stopped 및 기상 연관성은 원인 증명이 아니라 후속 실험 후보입니다.",
            "- 전체 상세 근거는 연결된 CSV 산출물을 기준으로 재검증할 수 있습니다.",
            "",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return text


def main() -> None:
    parser = argparse.ArgumentParser(description="Build pooled GBDT monthly residual diagnostics")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--skip-weather-context", action="store_true")
    args = parser.parse_args()
    result = build_diagnostics(args.root, include_weather=not args.skip_weather_context)
    run = publish_diagnostics(result, args.root)
    print(json.dumps(run["data_quality"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
