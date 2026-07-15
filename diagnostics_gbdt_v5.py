from __future__ import annotations

from collections.abc import Mapping
from itertools import combinations

import numpy as np
import pandas as pd

from metrics_gbdt_v5 import capacity_normalized_bias, ficr_class, summarize_official_metrics
from validation_gbdt_v2 import CAPACITY_KWH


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
