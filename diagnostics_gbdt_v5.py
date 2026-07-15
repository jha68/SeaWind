from __future__ import annotations

from collections.abc import Mapping
from itertools import combinations

import numpy as np
import pandas as pd

from metrics_gbdt_v5 import (
    FROZEN_V5_CONSTANTS,
    apply_capped_correction,
    capacity_normalized_bias,
    ficr_class,
    reconcile_migration_delta,
    summarize_official_metrics,
)
from validation_gbdt_v2 import CAPACITY_KWH


CONSTANT_CORRECTION_GRID = (-0.03, -0.02, -0.01, -0.005, 0.0, 0.005, 0.01, 0.02, 0.03)
CAP_GRID = (0.01, 0.02, 0.03)


def _base_keys(frame: pd.DataFrame) -> list[str]:
    keys = ["target", "forecast_kst_dtm"]
    if "run_id" in frame.columns:
        keys.insert(0, "run_id")
    return keys


def audit_canonical_oof_keys(frame: pd.DataFrame) -> dict[str, object]:
    keys = _base_keys(frame)
    missing = set(keys + ["actual", "prediction"]).difference(frame.columns)
    if missing:
        raise ValueError(f"Missing OOF columns: {sorted(missing)}")
    duplicated = frame.duplicated(keys, keep=False)
    duplicate_rows = frame.loc[duplicated]
    conflicting = 0
    if not duplicate_rows.empty:
        conflicting = int((duplicate_rows.groupby(keys, dropna=False)["actual"].nunique(dropna=False) > 1).sum())
    return {
        "rows": int(len(frame)),
        "unique_keys": int(frame[keys].drop_duplicates().shape[0]),
        "duplicate_key_rows": int(duplicated.sum()),
        "duplicate_keys": int(duplicate_rows[keys].drop_duplicates().shape[0]),
        "conflicting_actual_keys": conflicting,
        "canonicalization_policy": "mean_prediction_for_duplicate_target_timestamp",
    }


def canonicalize_duplicate_oof(frame: pd.DataFrame) -> pd.DataFrame:
    audit = audit_canonical_oof_keys(frame)
    if audit["conflicting_actual_keys"]:
        raise ValueError("Duplicate target/timestamp keys contain conflicting actual values")
    keys = _base_keys(frame)
    if not frame.duplicated(keys, keep=False).any():
        result = frame.copy()
    else:
        aggregations: dict[str, object] = {}
        for column in frame.columns:
            if column in keys:
                continue
            if column == "prediction":
                aggregations[column] = "mean"
            elif column == "fold_id":
                aggregations[column] = lambda values: "|".join(sorted({str(value) for value in values}))
            else:
                aggregations[column] = "first"
        result = frame.groupby(keys, as_index=False, dropna=False).agg(aggregations)
    result["forecast_kst_dtm"] = pd.to_datetime(result["forecast_kst_dtm"])
    result = result.sort_values(keys).reset_index(drop=True)
    result.attrs["canonicalization_policy"] = audit["canonicalization_policy"]
    result.attrs["source_duplicate_keys"] = audit["duplicate_keys"]
    return result


def _official_enriched(frame: pd.DataFrame) -> pd.DataFrame:
    canonical = canonicalize_duplicate_oof(frame)
    canonical["capacity"] = canonical["target"].map(CAPACITY_KWH).astype(float)
    canonical["is_official"] = canonical["actual"] >= 0.10 * canonical["capacity"]
    result = canonical.loc[canonical["is_official"]].copy()
    result["signed_error_rate"] = (result["prediction"] - result["actual"]) / result["capacity"]
    result["absolute_error_rate"] = result["signed_error_rate"].abs()
    result["ficr_class"] = ficr_class(result["absolute_error_rate"].to_numpy())
    result["date"] = result["forecast_kst_dtm"].dt.strftime("%Y-%m-%d")
    result["year_month"] = result["forecast_kst_dtm"].dt.strftime("%Y-%m")
    return result


def official_year_month(frame: pd.DataFrame) -> pd.DataFrame:
    canonical = canonicalize_duplicate_oof(frame)
    canonical["year_month"] = canonical["forecast_kst_dtm"].dt.strftime("%Y-%m")
    group_columns = (["run_id"] if "run_id" in canonical.columns else []) + ["target", "year_month"]
    rows: list[dict[str, object]] = []
    for key, group in canonical.groupby(group_columns, sort=True):
        key_values = key if isinstance(key, tuple) else (key,)
        row = dict(zip(group_columns, key_values))
        metrics = summarize_official_metrics(group)
        official = group.loc[group["actual"] >= 0.10 * group["target"].map(CAPACITY_KWH)]
        row.update(metrics)
        row["official_rows"] = metrics["official_eval_rows"]
        row["capacity_normalized_bias"] = capacity_normalized_bias(official) if len(official) else float("nan")
        row["actual_mass"] = float(official["actual"].sum())
        rows.append(row)
    return pd.DataFrame(rows)


def daily_official_ficr_loss(frame: pd.DataFrame) -> pd.DataFrame:
    official = _official_enriched(frame)
    group_columns = (["run_id"] if "run_id" in official.columns else []) + ["target", "year_month", "date"]
    official["ficr_loss_value"] = official["actual"] * (4 - official["ficr_class"])
    official["absolute_error"] = (official["prediction"] - official["actual"]).abs()
    rows: list[dict[str, object]] = []
    for key, group in official.groupby(group_columns, sort=True):
        key_values = key if isinstance(key, tuple) else (key,)
        row = dict(zip(group_columns, key_values))
        row.update(
            {
                "official_rows": int(len(group)),
                "actual_mass": float(group["actual"].sum()),
                "absolute_error_sum": float(group["absolute_error"].sum()),
                "ficr_loss_value": float(group["ficr_loss_value"].sum()),
            }
        )
        rows.append(row)
    return pd.DataFrame(rows)


def official_top_days(frame: pd.DataFrame, top_n: int = 5) -> pd.DataFrame:
    daily = daily_official_ficr_loss(frame)
    if daily.empty:
        return daily.assign(rank=pd.Series(dtype=int))
    partition = (["run_id"] if "run_id" in daily.columns else []) + ["target", "year_month"]
    daily = daily.sort_values(partition + ["ficr_loss_value", "absolute_error_sum"], ascending=[True] * len(partition) + [False, False])
    daily["rank"] = daily.groupby(partition, sort=False).cumcount() + 1
    return daily.loc[daily["rank"] <= top_n].reset_index(drop=True)


def _canonical_runs(predictions: pd.DataFrame) -> dict[str, pd.DataFrame]:
    if "run_id" not in predictions:
        raise ValueError("predictions must contain run_id")
    result: dict[str, pd.DataFrame] = {}
    for run_id, run in predictions.groupby("run_id", sort=True):
        normalized = run.drop(columns="run_id").copy()
        result[str(run_id)] = canonicalize_duplicate_oof(normalized)
    return result


def _assert_identical_keys(runs: Mapping[str, pd.DataFrame], target: str) -> pd.DataFrame:
    key_columns = ["target", "forecast_kst_dtm"]
    reference: pd.DataFrame | None = None
    for run_id, frame in runs.items():
        keys = frame.loc[frame["target"] == target, key_columns].sort_values(key_columns).reset_index(drop=True)
        if reference is None:
            reference = keys
        elif not reference.equals(keys):
            raise ValueError(f"Runs do not have identical target/timestamp keys for {target}: {run_id}")
    return reference if reference is not None else pd.DataFrame(columns=key_columns)


def ficr_class_disagreement(predictions: pd.DataFrame) -> pd.DataFrame:
    runs = _canonical_runs(predictions)
    rows: list[dict[str, object]] = []
    for target in sorted(predictions["target"].unique()):
        _assert_identical_keys(runs, target)
        aligned: dict[str, pd.DataFrame] = {}
        for run_id, frame in runs.items():
            target_rows = _official_enriched(frame.loc[frame["target"] == target])
            aligned[run_id] = target_rows.set_index(["target", "forecast_kst_dtm"])
        for run_a, run_b in combinations(sorted(aligned), 2):
            a = aligned[run_a]
            b = aligned[run_b]
            if not a.index.equals(b.index):
                raise ValueError("Runs do not have identical official target/timestamp keys")
            disagree = a["ficr_class"].to_numpy() != b["ficr_class"].to_numpy()
            actual = a["actual"].to_numpy(dtype=float)
            rows.append(
                {
                    "target": target,
                    "run_a": run_a,
                    "run_b": run_b,
                    "official_rows": int(len(a)),
                    "class_disagreement_rows": int(disagree.sum()),
                    "class_disagreement_rate": float(disagree.mean()) if len(disagree) else float("nan"),
                    "actual_weighted_disagreement": float(actual[disagree].sum() / actual.sum()) if actual.sum() else 0.0,
                }
            )
    return pd.DataFrame(rows)


def conditional_residual_correlation(
    predictions: pd.DataFrame,
    cohort_masks: Mapping[str, pd.Series],
) -> pd.DataFrame:
    if "run_id" not in predictions:
        raise ValueError("predictions must contain run_id")
    rows: list[dict[str, object]] = []
    for cohort, mask in cohort_masks.items():
        aligned_mask = pd.Series(mask, index=predictions.index)
        subset = predictions.loc[aligned_mask.fillna(False)].copy()
        runs = _canonical_runs(subset)
        for target in sorted(subset["target"].unique()):
            _assert_identical_keys(runs, target)
            residuals: dict[str, pd.Series] = {}
            for run_id, frame in runs.items():
                target_rows = frame.loc[frame["target"] == target].copy()
                target_rows["residual"] = target_rows["actual"] - target_rows["prediction"]
                residuals[run_id] = target_rows.set_index(["target", "forecast_kst_dtm"])["residual"].sort_index()
            for run_a, run_b in combinations(sorted(residuals), 2):
                if not residuals[run_a].index.equals(residuals[run_b].index):
                    raise ValueError("Runs do not have identical target/timestamp keys")
                rows.append(
                    {
                        "cohort": cohort,
                        "target": target,
                        "run_a": run_a,
                        "run_b": run_b,
                        "rows": int(len(residuals[run_a])),
                        "residual_correlation": float(residuals[run_a].corr(residuals[run_b])),
                    }
                )
    return pd.DataFrame(rows)


def ten_percent_generation_bin(actual_cf: pd.Series) -> pd.Categorical:
    return pd.cut(
        actual_cf.astype(float),
        bins=(-np.inf, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00, np.inf),
        labels=("lt_10", "10_20", "20_30", "30_40", "40_50", "50_60", "60_70", "70_80", "80_90", "90_100", "gt_100"),
        right=False,
        ordered=True,
    )


def generation_decomposition(
    frame: pd.DataFrame,
    focus_mask: pd.Series,
    baseline_mode: str,
) -> dict[str, object]:
    allowed = {
        "same_fold_other_months",
        "cold_season",
        "same_calendar_month_cross_fold",
        "matched_cf_weather",
    }
    if baseline_mode not in allowed:
        raise ValueError(f"Unknown baseline_mode: {baseline_mode}")
    working = frame.copy()
    working["forecast_kst_dtm"] = pd.to_datetime(working["forecast_kst_dtm"])
    working["capacity"] = working["target"].map(CAPACITY_KWH).astype(float)
    working["actual_cf"] = working["actual"] / working["capacity"]
    working["generation_bin"] = ten_percent_generation_bin(working["actual_cf"])
    working["absolute_error_rate"] = (working["prediction"] - working["actual"]).abs() / working["capacity"]
    aligned_focus = pd.Series(focus_mask, index=working.index).fillna(False).astype(bool)
    focus = working.loc[aligned_focus].copy()
    if focus.empty:
        raise ValueError("focus_mask selects no rows")
    complement = working.loc[~aligned_focus].copy()
    matching_features = ["generation_bin"]
    if baseline_mode == "same_fold_other_months":
        baseline = complement.loc[
            complement["target"].isin(focus["target"].unique())
            & complement["fold_id"].isin(focus["fold_id"].unique())
        ]
    elif baseline_mode == "cold_season":
        baseline = complement.loc[complement["forecast_kst_dtm"].dt.month.isin([12, 1, 2])]
    elif baseline_mode == "same_calendar_month_cross_fold":
        baseline = complement.loc[complement["forecast_kst_dtm"].dt.month.isin(focus["forecast_kst_dtm"].dt.month.unique())]
    else:
        if "weather_regime" not in working:
            raise ValueError("matched_cf_weather requires inference-safe weather_regime")
        matching_features.append("weather_regime")
        allowed_pairs = focus[["generation_bin", "weather_regime"]].drop_duplicates()
        baseline = complement.merge(allowed_pairs, on=["generation_bin", "weather_regime"], how="inner")
    if baseline.empty:
        raise ValueError(f"No baseline rows for {baseline_mode}")

    def by_bin(source: pd.DataFrame) -> pd.DataFrame:
        return source.groupby("generation_bin", observed=True).agg(
            rows=("absolute_error_rate", "size"),
            error=("absolute_error_rate", "mean"),
        )

    focus_bins = by_bin(focus)
    baseline_bins = by_bin(baseline)
    bins = focus_bins.index.union(baseline_bins.index)
    focus_rows = focus_bins["rows"].reindex(bins, fill_value=0).astype(float)
    baseline_rows = baseline_bins["rows"].reindex(bins, fill_value=0).astype(float)
    focus_error = focus_bins["error"].reindex(bins)
    baseline_error = baseline_bins["error"].reindex(bins)
    baseline_error = baseline_error.fillna(focus_error)
    focus_error = focus_error.fillna(baseline_error)
    p_focus = focus_rows / focus_rows.sum()
    p_baseline = baseline_rows / baseline_rows.sum()
    focus_mae = float((p_focus * focus_error).sum())
    baseline_mae = float((p_baseline * baseline_error).sum())
    composition = float(((p_focus - p_baseline) * baseline_error).sum())
    within = float((p_focus * (focus_error - baseline_error)).sum())
    observed = focus_mae - baseline_mae
    return {
        "baseline_mode": baseline_mode,
        "focus_rows": int(len(focus)),
        "baseline_rows": int(len(baseline)),
        "focus_actual_mass": float(focus["actual"].sum()),
        "baseline_actual_mass": float(baseline["actual"].sum()),
        "focus_error_rate": focus_mae,
        "baseline_error_rate": baseline_mae,
        "observed_delta": observed,
        "composition_effect": composition,
        "within_bin_effect": within,
        "reconciliation_error": observed - composition - within,
        "matching_features": matching_features,
    }


def consensus_units(run_table: pd.DataFrame, residual_corr: pd.DataFrame) -> pd.DataFrame:
    run_ids = [str(value) for value in run_table["run_id"]]
    parent = {run_id: run_id for run_id in run_ids}

    def find(value: str) -> str:
        while parent[value] != value:
            parent[value] = parent[parent[value]]
            value = parent[value]
        return value

    def union(left: str, right: str) -> None:
        root_left, root_right = find(left), find(right)
        if root_left != root_right:
            parent[root_right] = root_left

    for row in residual_corr.to_dict("records"):
        left, right = str(row["run_a"]), str(row["run_b"])
        if left in parent and right in parent and abs(float(row["residual_correlation"])) >= 0.995:
            union(left, right)
    return pd.DataFrame(
        [
            {
                "raw_run_count": len(run_ids),
                "family_count": int(run_table["family"].nunique()),
                "independent_cluster_count": len({find(run_id) for run_id in run_ids}),
            }
        ]
    )


def family_winner_map(predictions: pd.DataFrame, masks: Mapping[str, pd.Series]) -> pd.DataFrame:
    if "family" not in predictions:
        raise ValueError("predictions must contain family")
    rows: list[dict[str, object]] = []
    for cohort, mask in masks.items():
        subset = predictions.loc[pd.Series(mask, index=predictions.index).fillna(False)].copy()
        for target, target_rows in subset.groupby("target", sort=True):
            scores = []
            for family, family_rows in target_rows.groupby("family", sort=True):
                metrics = summarize_official_metrics(family_rows)
                scores.append((str(family), float(metrics["official_score"]), float(metrics["official_ficr"])))
            scores.sort(key=lambda value: (value[1], value[2]), reverse=True)
            if scores:
                rows.append(
                    {
                        "cohort": cohort,
                        "target": target,
                        "winner_family": scores[0][0],
                        "winner_score": scores[0][1],
                        "runner_up_family": scores[1][0] if len(scores) > 1 else None,
                        "runner_up_score": scores[1][1] if len(scores) > 1 else float("nan"),
                    }
                )
    return pd.DataFrame(rows)


def _single_target(frame: pd.DataFrame) -> str:
    targets = frame["target"].dropna().unique()
    if len(targets) != 1:
        raise ValueError("Cheap policy selection requires exactly one target")
    return str(targets[0])


def apply_frozen_policy(outer: pd.DataFrame, policy: Mapping[str, object]) -> pd.DataFrame:
    result = outer.copy()
    target = str(policy["target"])
    if set(result["target"].unique()) != {target}:
        raise ValueError("Policy target does not match outer rows")
    capacity = float(CAPACITY_KWH[target])
    if policy["kind"] == "constant":
        correction_fraction = np.full(len(result), float(policy["delta_fraction"]))
    elif policy["kind"] == "linear":
        predicted_cf = result["prediction"].to_numpy(dtype=float) / capacity
        correction_fraction = float(policy["intercept"]) + float(policy["slope"]) * predicted_cf
    elif policy["kind"] == "oracle":
        correction_fraction = (result["actual"].to_numpy(dtype=float) - result["prediction"].to_numpy(dtype=float)) / capacity
    else:
        raise ValueError(f"Unknown policy kind: {policy['kind']}")
    raw_delta = correction_fraction * capacity
    corrected, applied = apply_capped_correction(
        target,
        result["prediction"].to_numpy(dtype=float),
        raw_delta,
        float(policy["cap_fraction"]),
    )
    result["base_prediction"] = result["prediction"]
    result["prediction"] = corrected
    result["applied_delta"] = applied
    return result


def _policy_evaluation(inner: pd.DataFrame, policy: Mapping[str, object]) -> dict[str, object]:
    before = summarize_official_metrics(inner)
    corrected = apply_frozen_policy(inner, policy)
    after = summarize_official_metrics(corrected)
    one_minus_delta = float(after["official_one_minus_nmae"] - before["official_one_minus_nmae"])
    ficr_gain = float(after["official_ficr"] - before["official_ficr"])
    score_gain = float(after["official_score"] - before["official_score"])
    migration = float(reconcile_migration_delta(inner, corrected))
    hard_guard = True
    if "hard_cohort" in inner and inner["hard_cohort"].any():
        hard_before = summarize_official_metrics(inner.loc[inner["hard_cohort"]])
        hard_after = summarize_official_metrics(corrected.loc[corrected["hard_cohort"]])
        hard_guard = (
            hard_after["official_score"] - hard_before["official_score"]
            >= FROZEN_V5_CONSTANTS["worst_hard_cohort_score_tolerance"]
        )
    guard_pass = (
        one_minus_delta >= FROZEN_V5_CONSTANTS["robust_score_tolerance"]
        and migration > 0.0
        and hard_guard
    )
    return {
        **policy,
        "official_score_gain": score_gain,
        "official_ficr_gain": ficr_gain,
        "one_minus_nmae_delta": one_minus_delta,
        "migration_net": migration,
        "guard_pass": bool(guard_pass),
    }


def _policy_sort_key(result: Mapping[str, object]) -> tuple[float, float, float, float]:
    magnitude = abs(float(result.get("delta_fraction", result.get("intercept", 0.0)))) + abs(
        float(result.get("slope", 0.0))
    )
    return (
        float(result["official_score_gain"]),
        float(result["official_ficr_gain"]),
        float(result["migration_net"]),
        -magnitude,
    )


def select_constant_policy(
    inner: pd.DataFrame,
    cap_fraction: float,
    grid: tuple[float, ...],
) -> dict[str, object]:
    target = _single_target(inner)
    evaluated = []
    for delta_fraction in grid:
        if abs(float(delta_fraction)) > cap_fraction + 1e-12:
            continue
        evaluated.append(
            _policy_evaluation(
                inner,
                {
                    "kind": "constant",
                    "target": target,
                    "cap_fraction": float(cap_fraction),
                    "delta_fraction": float(delta_fraction),
                },
            )
        )
    allowed = [result for result in evaluated if result["guard_pass"]]
    if not allowed:
        return max(evaluated, key=_policy_sort_key)
    return max(allowed, key=_policy_sort_key)


def fit_linear_policy(inner: pd.DataFrame, cap_fraction: float) -> dict[str, object]:
    target = _single_target(inner)
    evaluated = []
    for intercept in CONSTANT_CORRECTION_GRID:
        for slope in (-0.05, -0.025, 0.0, 0.025, 0.05):
            policy = {
                "kind": "linear",
                "target": target,
                "cap_fraction": float(cap_fraction),
                "intercept": float(intercept),
                "slope": float(slope),
            }
            evaluated.append(_policy_evaluation(inner, policy))
    allowed = [result for result in evaluated if result["guard_pass"]]
    return max(allowed or evaluated, key=_policy_sort_key)


def evaluate_oracle_policy(frame: pd.DataFrame, cap_fraction: float) -> dict[str, float]:
    target = _single_target(frame)
    policy: dict[str, object] = {
        "kind": "oracle",
        "target": target,
        "cap_fraction": float(cap_fraction),
    }
    evaluated = _policy_evaluation(frame, policy)
    return {
        "cap_fraction": float(cap_fraction),
        "official_score_gain": float(evaluated["official_score_gain"]),
        "official_ficr_gain": float(evaluated["official_ficr_gain"]),
        "one_minus_nmae_delta": float(evaluated["one_minus_nmae_delta"]),
        "migration_net": float(evaluated["migration_net"]),
    }
