from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd

from gbdt_v91 import assert_zero_fit_module, load_v91_contract
from metrics_gbdt_v5 import ficr_class, summarize_official_metrics


KEYS = ["target", "fold_id", "forecast_kst_dtm"]
CLASSES = (4, 3, 0)
SLOT_WEIGHTS = {
    "kpx_group_1": 0.20,
    "kpx_group_2": 0.50,
    "kpx_group_3": 0.05,
}
INCUMBENT_COLUMN = "lgb_spatial_l1_mixed_a225_b025_v3_prediction"
COMPONENT_COLUMNS = (
    "cat_group3_target_composed_v3_prediction",
    "xgb_group3_target_composed_v3_prediction",
    "lgb_group3_target_composed_v3_prediction",
    INCUMBENT_COLUMN,
)
COMPONENT_WEIGHTS = {
    "kpx_group_1": np.array([0.70, 0.10, 0.0, 0.20]),
    "kpx_group_2": np.array([0.25, 0.25, 0.0, 0.50]),
    "kpx_group_3": np.array([0.60, 0.35, 0.0, 0.05]),
}


def _normalized(rows: pd.DataFrame, prediction_col: str = "prediction") -> pd.DataFrame:
    required = {*KEYS, "actual", "capacity", prediction_col}
    missing = sorted(required.difference(rows.columns))
    if missing:
        raise ValueError(f"missing analysis columns: {missing}")
    result = rows.copy()
    result["target"] = result["target"].astype(str)
    result["fold_id"] = result["fold_id"].astype(str)
    result["forecast_kst_dtm"] = pd.to_datetime(result["forecast_kst_dtm"])
    result["prediction"] = pd.to_numeric(result[prediction_col], errors="raise")
    if result.duplicated(KEYS).any():
        raise ValueError("duplicate canonical OOF key")
    numeric = result[["actual", "capacity", "prediction"]].to_numpy(dtype=float)
    if not np.isfinite(numeric).all() or (result["capacity"] <= 0).any():
        raise ValueError("non-finite or invalid metric rows")
    result.sort_values(KEYS, kind="stable", inplace=True)
    result.reset_index(drop=True, inplace=True)
    return result


def _stage(fold_id: pd.Series) -> pd.Series:
    stage = fold_id.astype(str).str.extract(r"(F[123])$", expand=False)
    if stage.isna().any():
        raise ValueError("fold_id does not end in F1/F2/F3")
    return stage


def _naive_local_timestamp(values: pd.Series) -> pd.Series:
    parsed = pd.to_datetime(values, errors="raise")
    if parsed.dt.tz is not None:
        parsed = parsed.dt.tz_localize(None)
    return parsed


def canonical_ficr_classes(
    actual: Iterable[float], prediction: Iterable[float], capacity: Iterable[float]
) -> np.ndarray:
    actual_values = np.asarray(actual, dtype=float)
    prediction_values = np.asarray(prediction, dtype=float)
    capacity_values = np.asarray(capacity, dtype=float)
    if not (
        actual_values.shape == prediction_values.shape == capacity_values.shape
    ):
        raise ValueError("actual, prediction and capacity shapes differ")
    return ficr_class(np.abs(prediction_values - actual_values) / capacity_values)


def official_metrics(rows: pd.DataFrame, prediction_col: str) -> dict[str, float]:
    required = {"target", "actual", "capacity", prediction_col}
    missing = sorted(required.difference(rows.columns))
    if missing:
        raise ValueError(f"missing metric columns: {missing}")
    normalized = rows.loc[:, ["target", "actual", "capacity", prediction_col]].copy()
    normalized.rename(columns={prediction_col: "prediction"}, inplace=True)
    numeric = normalized[["actual", "capacity", "prediction"]].to_numpy(dtype=float)
    if not np.isfinite(numeric).all() or (normalized["capacity"] <= 0).any():
        raise ValueError("non-finite or invalid metric rows")
    return summarize_official_metrics(
        normalized.loc[:, ["target", "actual", "capacity", "prediction"]]
    )


def reconstruct_lgb_slot_portfolio(
    rows: pd.DataFrame, candidate_lgb_col: str
) -> pd.Series:
    required = {
        "target",
        "capacity",
        "anchor_prediction",
        "incumbent_lgb_prediction",
        candidate_lgb_col,
    }
    missing = sorted(required.difference(rows.columns))
    if missing:
        raise ValueError(f"missing portfolio reconstruction columns: {missing}")
    weights = rows["target"].map(SLOT_WEIGHTS)
    if weights.isna().any():
        raise ValueError("unknown target in LGB slot reconstruction")
    raw = rows["anchor_prediction"].to_numpy(dtype=float) + weights.to_numpy(
        dtype=float
    ) * (
        rows[candidate_lgb_col].to_numpy(dtype=float)
        - rows["incumbent_lgb_prediction"].to_numpy(dtype=float)
    )
    return pd.Series(
        np.clip(raw, 0.0, rows["capacity"].to_numpy(dtype=float)),
        index=rows.index,
        name="prediction",
    )


def _anchor_hash(rows: pd.DataFrame) -> str:
    normalized = _normalized(rows)
    columns = [*KEYS, "actual", "prediction", "capacity"]
    hashed = pd.util.hash_pandas_object(
        normalized.loc[:, columns], index=False, categorize=True
    ).to_numpy(dtype=np.uint64)
    return hashlib.sha256(hashed.tobytes()).hexdigest()


def _content_hash(rows: pd.DataFrame) -> str:
    normalized = rows.copy()
    normalized["target"] = normalized["target"].astype(str)
    normalized["fold_id"] = normalized["fold_id"].astype(str)
    normalized["forecast_kst_dtm"] = pd.to_datetime(normalized["forecast_kst_dtm"])
    normalized.sort_values(KEYS, kind="stable", inplace=True)
    normalized.reset_index(drop=True, inplace=True)
    columns = sorted(map(str, normalized.columns))
    hashed = pd.util.hash_pandas_object(
        normalized.loc[:, columns], index=False, categorize=True
    ).to_numpy(dtype=np.uint64)
    schema = json.dumps(
        {
            "columns": columns,
            "dtypes": normalized.loc[:, columns].dtypes.astype(str).tolist(),
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(schema + hashed.tobytes()).hexdigest()


def assert_reconstruction_parity(
    reconstructed: pd.DataFrame,
    expected: pd.DataFrame,
    expected_prediction_hash: str,
    *,
    hash_mode: str = "anchor",
    tolerance: float = 1e-12,
) -> dict[str, Any]:
    left = _normalized(reconstructed)
    right = _normalized(expected)
    if not left[KEYS].equals(right[KEYS]):
        raise ValueError("reconstruction canonical keys differ")
    if not np.array_equal(
        left[["actual", "capacity"]].to_numpy(dtype=float),
        right[["actual", "capacity"]].to_numpy(dtype=float),
    ):
        raise ValueError("reconstruction actual/capacity differ")
    delta = np.abs(
        left["prediction"].to_numpy(dtype=float)
        - right["prediction"].to_numpy(dtype=float)
    )
    max_delta = float(delta.max(initial=0.0))
    if max_delta > tolerance:
        raise ValueError("reconstruction prediction parity failed")
    left_metrics = official_metrics(left, "prediction")
    right_metrics = official_metrics(right, "prediction")
    metric_delta = max(
        abs(float(left_metrics[key]) - float(right_metrics[key]))
        for key in ("official_score", "official_one_minus_nmae", "official_ficr")
    )
    if metric_delta > tolerance:
        raise ValueError("reconstruction metric parity failed")
    left_clip = int(
        (
            left["prediction"].eq(0.0)
            | left["prediction"].eq(left["capacity"])
        ).sum()
    )
    right_clip = int(
        (
            right["prediction"].eq(0.0)
            | right["prediction"].eq(right["capacity"])
        ).sum()
    )
    if left_clip != right_clip:
        raise ValueError("reconstruction clipping-count parity failed")
    if hash_mode == "anchor":
        actual_hash = _anchor_hash(left)
    elif hash_mode == "content":
        actual_hash = _content_hash(reconstructed)
    else:
        raise ValueError("unknown reconstruction hash mode")
    if actual_hash != expected_prediction_hash:
        raise ValueError("reconstruction prediction hash parity failed")
    return {
        "state": "PASS",
        "row_count": int(len(left)),
        "prediction_hash": actual_hash,
        "max_abs_prediction_delta": max_delta,
        "metric_abs_delta": float(metric_delta),
        "clipping_count": left_clip,
    }


def build_named_contrasts(rows: pd.DataFrame) -> pd.DataFrame:
    required = {
        *KEYS,
        "actual",
        "capacity",
        "anchor_prediction",
        "incumbent_lgb_prediction",
        "c5_lgb_prediction",
        "c6_lgb_prediction",
    }
    missing = sorted(required.difference(rows.columns))
    if missing:
        raise ValueError(f"missing contrast columns: {missing}")
    base = rows.copy()
    base["stage_id"] = _stage(base["fold_id"])
    base["c5_portfolio_prediction"] = reconstruct_lgb_slot_portfolio(
        base, "c5_lgb_prediction"
    )
    c6_mask = base["stage_id"].eq("F3") & base["c6_lgb_prediction"].notna()
    base["c6_portfolio_prediction"] = np.nan
    base.loc[c6_mask, "c6_portfolio_prediction"] = (
        reconstruct_lgb_slot_portfolio(base.loc[c6_mask], "c6_lgb_prediction")
        .to_numpy(dtype=float)
    )
    base["prequential_prediction"] = base["c5_portfolio_prediction"]
    base.loc[c6_mask, "prequential_prediction"] = base.loc[
        c6_mask, "c6_portfolio_prediction"
    ]

    specs = (
        ("C5_MINUS_V3", base.index, "anchor_prediction", "c5_portfolio_prediction", "C5", "V3"),
        ("C6_MINUS_C5", base.index[c6_mask], "c5_portfolio_prediction", "c6_portfolio_prediction", "C6", "C5"),
        ("PREQUENTIAL_MINUS_V3", base.index, "anchor_prediction", "prequential_prediction", "C5_F1_F2__C6_F3", "V3"),
    )
    frames: list[pd.DataFrame] = []
    for contrast, index, before, after, source, control in specs:
        part = base.loc[index].copy()
        part["contrast"] = contrast
        part["before_prediction"] = part[before].to_numpy(dtype=float)
        part["after_prediction"] = part[after].to_numpy(dtype=float)
        part["external_lgb_source"] = source
        if contrast == "PREQUENTIAL_MINUS_V3":
            part["external_lgb_source"] = np.where(
                part["stage_id"].eq("F3"), "C6", "C5"
            )
        part["control_source"] = control
        part["policy_lineage"] = (
            "C6_F3_WITH_MATCHED_PARENT_F1_F2"
            if contrast == "PREQUENTIAL_MINUS_V3"
            else contrast
        )
        frames.append(part)
    result = pd.concat(frames, ignore_index=True)
    result["correction"] = result["after_prediction"] - result["before_prediction"]
    result["abs_correction_rate"] = result["correction"].abs() / result["capacity"]
    return result


def pooled_metric_delta(rows: pd.DataFrame) -> dict[str, float]:
    before = official_metrics(rows, "before_prediction")
    after = official_metrics(rows, "after_prediction")
    result: dict[str, float] = {}
    for name in ("official_score", "official_one_minus_nmae", "official_ficr"):
        result[f"before_{name}"] = float(before[name])
        result[f"after_{name}"] = float(after[name])
        result[f"{name}_delta"] = float(after[name] - before[name])
    result["official_eval_rows"] = int(before["official_eval_rows"])
    before_volume = float(rows["before_prediction"].sum())
    after_volume = float(rows["after_prediction"].sum())
    result["prediction_volume_ratio"] = (
        after_volume / before_volume if before_volume else float("nan")
    )
    result["clipping_count_before"] = int(
        (
            rows["before_prediction"].eq(0.0)
            | rows["before_prediction"].eq(rows["capacity"])
        ).sum()
    )
    result["clipping_count_after"] = int(
        (
            rows["after_prediction"].eq(0.0)
            | rows["after_prediction"].eq(rows["capacity"])
        ).sum()
    )
    return result


def ficr_migration(
    before: pd.DataFrame, after: pd.DataFrame, contrast: str
) -> pd.DataFrame:
    left = before.copy().reset_index(drop=True)
    right = after.copy().reset_index(drop=True)
    required = {"target", "actual", "capacity", "prediction"}
    if required.difference(left.columns) or required.difference(right.columns):
        raise ValueError("migration metric columns are missing")
    if len(left) != len(right):
        raise ValueError("migration row counts differ")
    if set(KEYS).issubset(left.columns) and set(KEYS).issubset(right.columns):
        left = _normalized(left)
        right = _normalized(right)
        if not left[KEYS].equals(right[KEYS]):
            raise ValueError("migration keys differ")
    elif not np.array_equal(
        left[["target", "actual", "capacity"]].to_numpy(),
        right[["target", "actual", "capacity"]].to_numpy(),
    ):
        raise ValueError("migration rows differ")
    official = left["actual"].ge(0.10 * left["capacity"])
    left = left.loc[official].reset_index(drop=True)
    right = right.loc[official].reset_index(drop=True)
    before_class = canonical_ficr_classes(
        left["actual"], left["prediction"], left["capacity"]
    )
    after_class = canonical_ficr_classes(
        right["actual"], right["prediction"], right["capacity"]
    )
    correction = right["prediction"].to_numpy(dtype=float) - left[
        "prediction"
    ].to_numpy(dtype=float)
    correction_rate = np.abs(correction) / left["capacity"].to_numpy(dtype=float)
    signed_before_error = (
        left["prediction"].to_numpy(dtype=float)
        - left["actual"].to_numpy(dtype=float)
    )
    denominator = float((4.0 * left["actual"]).sum())
    records: list[dict[str, Any]] = []
    for from_class in CLASSES:
        for to_class in CLASSES:
            mask = (before_class == from_class) & (after_class == to_class)
            count = int(mask.sum())
            actual_mass = float(left.loc[mask, "actual"].sum())
            numerator = float(actual_mass * (to_class - from_class))
            over_mass = float(left.loc[mask & (signed_before_error > 0), "actual"].sum())
            under_mass = float(left.loc[mask & (signed_before_error < 0), "actual"].sum())
            values = correction_rate[mask]
            records.append(
                {
                    "contrast": contrast,
                    "before_class": from_class,
                    "after_class": to_class,
                    "migration": f"{from_class}->{to_class}",
                    "row_count": count,
                    "actual_generation_sum": actual_mass,
                    "settlement_delta_numerator": numerator,
                    "ficr_delta_contribution": numerator / denominator if denominator else 0.0,
                    "mean_abs_correction_rate": float(values.mean()) if count else 0.0,
                    "p90_abs_correction_rate": float(np.quantile(values, 0.9)) if count else 0.0,
                    "overprediction_actual_mass_share": over_mass / actual_mass if actual_mass else 0.0,
                    "underprediction_actual_mass_share": under_mass / actual_mass if actual_mass else 0.0,
                }
            )
    result = pd.DataFrame(records)
    direct = official_metrics(right, "prediction")["official_ficr"] - official_metrics(
        left, "prediction"
    )["official_ficr"]
    if abs(float(result["ficr_delta_contribution"].sum()) - float(direct)) > 1e-12:
        raise ValueError("FiCR migration does not reconcile")
    return result


def _categorize_quantile(values: pd.Series, thresholds: np.ndarray) -> pd.Series:
    bins = np.concatenate(([-np.inf], np.unique(thresholds), [np.inf]))
    labels = [f"q{i + 1}" for i in range(len(bins) - 1)]
    return pd.cut(values, bins=bins, labels=labels, include_lowest=True).astype(str)


def build_condition_slices(
    rows: pd.DataFrame,
    history_rows: pd.DataFrame,
    *,
    minimum_rows: int = 30,
    minimum_actual_mass_fraction: float = 0.005,
) -> pd.DataFrame:
    required = {"target", "actual", "capacity", "before_prediction", "after_prediction"}
    missing = sorted(required.difference(rows.columns))
    if missing:
        raise ValueError(f"missing condition slice columns: {missing}")
    work = rows.copy()
    official = work["actual"].ge(0.10 * work["capacity"])
    work = work.loc[official].copy()
    if work.empty:
        return pd.DataFrame()
    work["correction"] = work["after_prediction"] - work["before_prediction"]
    work["abs_correction_rate"] = work["correction"].abs() / work["capacity"]
    work["before_cf"] = work["before_prediction"] / work["capacity"]
    work["after_cf"] = work["after_prediction"] / work["capacity"]
    work["correction_bin"] = pd.cut(
        work["abs_correction_rate"],
        [-np.inf, 0.005, 0.010, 0.020, np.inf],
        labels=["<0.5%", "0.5-1%", "1-2%", ">=2%"],
        right=False,
    ).astype(str)
    work["predicted_cf_bin"] = pd.cut(
        work["before_cf"],
        [-np.inf, 0.10, 0.30, 0.50, 0.70, np.inf],
        labels=["<10%", "10-30%", "30-50%", "50-70%", ">=70%"],
        right=False,
    ).astype(str)
    condition_columns: list[tuple[str, str, str]] = [
        ("correction_magnitude", "correction_bin", "frozen_physical_bins"),
        ("predicted_cf", "predicted_cf_bin", "frozen_physical_bins"),
    ]
    if "hour" in work:
        work["hour_bin"] = work["hour"].astype("Int64").astype(str)
        condition_columns.append(("hour", "hour_bin", "direct_inference_feature"))
    for column in (
        "wind_speed_bin",
        "direction_sector",
        "source_availability",
        "lead_category",
        "correction_sign",
    ):
        if column in work:
            condition_columns.append((column, column, "frozen_inference_category"))
    for column in (
        "physical_disagreement",
        "ldaps_gfs_speed_gap",
        "gefs_gfs_speed_gap",
        "kma_native_speed_gap",
        "mos_increment_rate",
    ):
        if column not in work or column not in history_rows:
            continue
        history = pd.to_numeric(history_rows[column], errors="coerce").dropna()
        if history.empty:
            continue
        thresholds = history.quantile([0.25, 0.50, 0.75]).to_numpy(dtype=float)
        bin_column = f"{column}_bin"
        work[bin_column] = _categorize_quantile(
            pd.to_numeric(work[column], errors="coerce"), thresholds
        )
        condition_columns.append((column, bin_column, "history_only"))

    parent_mass = float(work["actual"].sum())
    records: list[dict[str, Any]] = []
    for condition_name, column, threshold_source in condition_columns:
        for condition_value, part in work.groupby(column, observed=True, dropna=False):
            metrics = pooled_metric_delta(part)
            actual_mass = float(part["actual"].sum())
            mass_fraction = actual_mass / parent_mass if parent_mass else 0.0
            supported = len(part) >= minimum_rows and mass_fraction >= minimum_actual_mass_fraction
            records.append(
                {
                    "condition_name": condition_name,
                    "condition_value": str(condition_value),
                    "threshold_source": threshold_source,
                    "row_count": int(len(part)),
                    "actual_mass": actual_mass,
                    "actual_mass_fraction": mass_fraction,
                    **metrics,
                    "support_state": "SUPPORTED" if supported else "DESCRIPTIVE_LOW_SUPPORT",
                    "eligible_for_routing": False,
                }
            )
    return pd.DataFrame(records)


def _read_prediction(path: str, target: str, stage: str) -> pd.DataFrame:
    frame = pd.read_parquet(path)
    frame["forecast_kst_dtm"] = pd.to_datetime(frame["forecast_kst_dtm"])
    if not frame["target"].astype(str).eq(target).all():
        raise ValueError("prediction artifact target mismatch")
    if not _stage(frame["fold_id"]).eq(stage).all():
        raise ValueError("prediction artifact stage mismatch")
    return frame.loc[:, ["target", "forecast_kst_dtm", "prediction"]].rename(
        columns={"prediction": f"{stage}_prediction"}
    )


def _load_analysis_rows(audit: Mapping[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    portfolio = pd.read_parquet(
        audit["artifacts"]["portfolio_rows"]["selected_path"]
    )
    portfolio["forecast_kst_dtm"] = pd.to_datetime(portfolio["forecast_kst_dtm"])
    rows = portfolio.copy()
    rows["stage_id"] = _stage(rows["fold_id"])
    rows["incumbent_lgb_prediction"] = rows[INCUMBENT_COLUMN]
    for source in ("c5", "c6"):
        parts: list[pd.DataFrame] = []
        for role, evidence in audit["artifacts"].items():
            if not role.startswith(f"{source}_"):
                continue
            tokens = role.split("_")
            stage = tokens[1].upper()
            target_number = tokens[2][1:]
            target = f"kpx_group_{target_number}"
            part = _read_prediction(evidence["selected_path"], target, stage)
            part.rename(columns={f"{stage}_prediction": f"{source}_lgb_prediction"}, inplace=True)
            parts.append(part)
        combined = pd.concat(parts, ignore_index=True)
        rows = rows.merge(combined, on=["target", "forecast_kst_dtm"], how="left", validate="one_to_one")
    if rows["c5_lgb_prediction"].isna().any():
        raise ValueError("C5 rows do not cover the canonical population")
    c6_expected = rows["stage_id"].eq("F3")
    if rows.loc[c6_expected, "c6_lgb_prediction"].isna().any() or rows.loc[
        ~c6_expected, "c6_lgb_prediction"
    ].notna().any():
        raise ValueError("C6 chronology differs from F3-only contract")
    return rows, portfolio


def _component_reconciliation(rows: pd.DataFrame) -> dict[str, float]:
    deltas: list[np.ndarray] = []
    for target, part in rows.groupby("target", sort=False):
        matrix = part.loc[:, COMPONENT_COLUMNS].to_numpy(dtype=float)
        weights = COMPONENT_WEIGHTS[str(target)]
        anchor_component = matrix[:, 0]
        prediction = anchor_component + (matrix - anchor_component[:, None]) @ weights
        prediction = np.clip(prediction, 0.0, part["capacity"].to_numpy(dtype=float))
        deltas.append(np.abs(prediction - part["anchor_prediction"].to_numpy(dtype=float)))
    values = np.concatenate(deltas)
    return {
        "max_abs_prediction_delta": float(values.max(initial=0.0)),
        "mean_abs_prediction_delta": float(values.mean()),
        "upstream_reconciliation_tolerance": 1e-9,
        "state": "PASS" if float(values.max(initial=0.0)) <= 1e-9 else "FAIL",
    }


def _metric_scopes(contrast_rows: pd.DataFrame) -> pd.DataFrame:
    records: list[dict[str, Any]] = []
    hard_cohorts = {
        "g1_2023_12": ("kpx_group_1", "2023-12"),
        "g1_2024_01": ("kpx_group_1", "2024-01"),
        "g2_2023_12": ("kpx_group_2", "2023-12"),
        "g2_2024_01": ("kpx_group_2", "2024-01"),
        "g3_2023_11": ("kpx_group_3", "2023-11"),
        "g3_2024_01": ("kpx_group_3", "2024-01"),
    }
    for contrast, rows in contrast_rows.groupby("contrast", sort=False):
        rows = rows.copy()
        rows["year_month"] = rows["forecast_kst_dtm"].dt.strftime("%Y-%m")
        scopes: list[tuple[str, str, pd.DataFrame]] = [("all", "all", rows)]
        for stage, part in rows.groupby("stage_id", sort=True):
            scopes.append(("fold", str(stage), part))
        pooled = rows.loc[rows["stage_id"].isin(["F2", "F3"])]
        if not pooled.empty:
            scopes.append(("pooled_confirmatory", "F2_F3", pooled))
        for target, part in rows.groupby("target", sort=True):
            scopes.append(("target", str(target), part))
        for (target, stage), part in rows.groupby(
            ["target", "stage_id"], sort=True
        ):
            scopes.append(("target_fold", f"{target}:{stage}", part))
        confirmatory = rows.loc[rows["stage_id"].isin(["F2", "F3"])]
        for target, part in confirmatory.groupby("target", sort=True):
            scopes.append(
                ("target_pooled_confirmatory", f"{target}:F2_F3", part)
            )
        for (target, month), part in rows.groupby(["target", "year_month"], sort=True):
            scopes.append(("target_month", f"{target}:{month}", part))
        for cohort, (target, month) in hard_cohorts.items():
            part = rows.loc[rows["target"].eq(target) & rows["year_month"].eq(month)]
            if not part.empty:
                scopes.append(("hard_cohort", cohort, part))
        for scope_type, scope_value, part in scopes:
            metrics = pooled_metric_delta(part)
            records.append(
                {
                    "contrast": contrast,
                    "scope_type": scope_type,
                    "scope_value": scope_value,
                    "external_lgb_source": "C6" if contrast == "C6_MINUS_C5" else ("C5_F1_F2__C6_F3" if contrast == "PREQUENTIAL_MINUS_V3" else "C5"),
                    "policy_lineage": str(part["policy_lineage"].iloc[0]),
                    "all_row_count": int(len(part)),
                    **metrics,
                }
            )
    return pd.DataFrame(records)


def _migration_scopes(contrast_rows: pd.DataFrame) -> pd.DataFrame:
    records: list[pd.DataFrame] = []
    for contrast, rows in contrast_rows.groupby("contrast", sort=False):
        rows = rows.copy()
        rows["year_month"] = rows["forecast_kst_dtm"].dt.strftime("%Y-%m")
        scopes: list[tuple[str, str, pd.DataFrame]] = [("all", "all", rows)]
        for target, part in rows.groupby("target", sort=True):
            scopes.append(("target", str(target), part))
        for target, month in (
            ("kpx_group_1", "2023-12"), ("kpx_group_1", "2024-01"),
            ("kpx_group_2", "2023-12"), ("kpx_group_2", "2024-01"),
            ("kpx_group_3", "2023-11"), ("kpx_group_3", "2024-01"),
        ):
            part = rows.loc[rows["target"].eq(target) & rows["year_month"].eq(month)]
            if not part.empty:
                scopes.append(("hard_cohort", f"g{target[-1]}_{month.replace('-', '_')}", part))
        for scope_type, scope_value, part in scopes:
            before = part.loc[:, [*KEYS, "actual", "capacity", "before_prediction"]].rename(columns={"before_prediction": "prediction"})
            after = part.loc[:, [*KEYS, "actual", "capacity", "after_prediction"]].rename(columns={"after_prediction": "prediction"})
            migration = ficr_migration(before, after, contrast)
            migration.insert(1, "scope_type", scope_type)
            migration.insert(2, "scope_value", scope_value)
            records.append(migration)
    return pd.concat(records, ignore_index=True)


def _load_weather_context(root: Path, timestamps: pd.Series) -> pd.DataFrame:
    wanted = pd.Index(pd.to_datetime(timestamps).unique())
    gfs_path = root / "open/train/gfs_train.csv"
    ldaps_path = root / "open/train/ldaps_train.csv"
    gfs = pd.read_csv(
        gfs_path,
        usecols=["forecast_kst_dtm", "heightAboveGround_100_100u", "heightAboveGround_100_100v"],
    )
    gfs["forecast_kst_dtm"] = _naive_local_timestamp(gfs["forecast_kst_dtm"])
    gfs = gfs.loc[gfs["forecast_kst_dtm"].isin(wanted)]
    gfs = gfs.groupby("forecast_kst_dtm", as_index=False).agg(
        gfs_u100=("heightAboveGround_100_100u", "mean"),
        gfs_v100=("heightAboveGround_100_100v", "mean"),
    )
    gfs["gfs_ws100"] = np.hypot(gfs["gfs_u100"], gfs["gfs_v100"])
    gfs["gfs_direction"] = (np.degrees(np.arctan2(gfs["gfs_u100"], gfs["gfs_v100"])) + 360.0) % 360.0

    ldaps = pd.read_csv(
        ldaps_path,
        usecols=[
            "forecast_kst_dtm", "heightAboveGround_50_50MUmax", "heightAboveGround_50_50MUmin",
            "heightAboveGround_50_50MVmax", "heightAboveGround_50_50MVmin",
        ],
    )
    ldaps["forecast_kst_dtm"] = _naive_local_timestamp(ldaps["forecast_kst_dtm"])
    ldaps = ldaps.loc[ldaps["forecast_kst_dtm"].isin(wanted)]
    ldaps["ldaps_u50"] = 0.5 * (ldaps["heightAboveGround_50_50MUmax"] + ldaps["heightAboveGround_50_50MUmin"])
    ldaps["ldaps_v50"] = 0.5 * (ldaps["heightAboveGround_50_50MVmax"] + ldaps["heightAboveGround_50_50MVmin"])
    ldaps = ldaps.groupby("forecast_kst_dtm", as_index=False).agg(
        ldaps_u50=("ldaps_u50", "mean"), ldaps_v50=("ldaps_v50", "mean")
    )
    ldaps["ldaps_ws50"] = np.hypot(ldaps["ldaps_u50"], ldaps["ldaps_v50"])
    context = gfs.merge(ldaps, on="forecast_kst_dtm", how="outer", validate="one_to_one")
    context["ldaps_gfs_speed_gap"] = (context["ldaps_ws50"] - context["gfs_ws100"]).abs()
    context["physical_disagreement"] = np.hypot(
        context["ldaps_u50"] - context["gfs_u100"], context["ldaps_v50"] - context["gfs_v100"]
    )
    context["wind_speed_bin"] = pd.cut(
        context["gfs_ws100"],
        [-np.inf, 4.0, 8.0, 12.0, 16.0, 20.0, np.inf],
        labels=["<4", "4-8", "8-12", "12-16", "16-20", ">=20"],
        right=False,
    ).astype(str)
    context["direction_sector"] = pd.cut(
        context["gfs_direction"],
        [-np.inf, 22.5, 67.5, 112.5, 157.5, 202.5, 247.5, 292.5, 337.5, np.inf],
        labels=["N", "NE", "E", "SE", "S", "SW", "W", "NW", "N_wrap"],
        right=False,
    ).astype(str).replace({"N_wrap": "N"})

    external_root = (
        root
        / "data/processed/api_checks/external_data/external_data/processed"
    )
    gefs_path = external_root / "gefs/gefs_target_hour_wide.csv"
    if gefs_path.is_file():
        gefs = pd.read_csv(
            gefs_path,
            usecols=["forecast_kst_dtm", "gefs_geavg_wind_speed_10_g2"],
        )
        gefs["forecast_kst_dtm"] = _naive_local_timestamp(gefs["forecast_kst_dtm"])
        gefs = gefs.loc[gefs["forecast_kst_dtm"].isin(wanted)]
        context = context.merge(gefs, on="forecast_kst_dtm", how="left", validate="one_to_one")
        context["gefs_gfs_speed_gap"] = (
            context["gefs_geavg_wind_speed_10_g2"] - context["gfs_ws100"]
        ).abs()
    kma_path = external_root / "kma_short_term_forecast/kma_short_forecast_wide.csv"
    if kma_path.is_file():
        kma = pd.read_csv(
            kma_path,
            usecols=[
                "forecast_kst_dtm",
                "kma_wind_speed_filled",
                "kma_wind_speed_was_missing",
                "kma_min_selected_lead_hours",
            ],
        )
        kma["forecast_kst_dtm"] = _naive_local_timestamp(kma["forecast_kst_dtm"])
        kma = kma.loc[kma["forecast_kst_dtm"].isin(wanted)]
        context = context.merge(kma, on="forecast_kst_dtm", how="left", validate="one_to_one")
        context["kma_native_speed_gap"] = np.minimum(
            (context["kma_wind_speed_filled"] - context["gfs_ws100"]).abs(),
            (context["kma_wind_speed_filled"] - context["ldaps_ws50"]).abs(),
        )
        available = context["kma_wind_speed_filled"].notna() & context[
            "gefs_geavg_wind_speed_10_g2"
        ].notna() if "gefs_geavg_wind_speed_10_g2" in context else context["kma_wind_speed_filled"].notna()
        context["source_availability"] = np.where(
            available, "GEFS_KMA_READY", "EXTERNAL_PARTIAL_OR_MISSING"
        )
        context["lead_category"] = pd.cut(
            context["kma_min_selected_lead_hours"],
            [-np.inf, 24.0, 36.0, 48.0, np.inf],
            labels=["<=24h", "24-36h", "36-48h", ">48h"],
            right=True,
        ).astype(str)
    return context


def _condition_rows(root: Path, contrast_rows: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    g2 = contrast_rows.loc[
        contrast_rows["contrast"].eq("C5_MINUS_V3")
        & contrast_rows["target"].eq("kpx_group_2")
    ].copy()
    g2["year_month"] = g2["forecast_kst_dtm"].dt.strftime("%Y-%m")
    g2["hour"] = g2["forecast_kst_dtm"].dt.hour
    g2["correction_sign"] = np.select(
        [g2["correction"].gt(0), g2["correction"].lt(0)],
        ["up", "down"],
        default="zero",
    )
    context = _load_weather_context(root, g2["forecast_kst_dtm"])
    g2 = g2.merge(context, on="forecast_kst_dtm", how="left", validate="many_to_one")
    focus = g2.loc[g2["year_month"].eq("2023-12")].copy()
    history = g2.loc[g2["forecast_kst_dtm"].lt(pd.Timestamp("2023-12-01"))].copy()
    return focus, history


def run_analysis(
    root: Path,
    contract_path: Path,
    audit_path: Path,
    output_dir: Path,
    artifact_dir: Path,
) -> dict[str, Any]:
    root = Path(root).resolve()
    contract = load_v91_contract(contract_path)
    audit = json.loads(Path(audit_path).read_text(encoding="utf-8"))
    if audit.get("integrity_state") != "PASS":
        raise ValueError("V9.1 integrity audit did not pass")
    rows, portfolio = _load_analysis_rows(audit)

    p0 = portfolio.loc[:, [*KEYS, "actual", "capacity", "anchor_prediction"]].rename(columns={"anchor_prediction": "prediction"})
    p0_parity = assert_reconstruction_parity(
        p0,
        p0,
        str(contract.source_hashes["anchor_rows_normalized"]),
        hash_mode="anchor",
        tolerance=float(contract.parity_gate["max_abs_prediction_delta"]),
    )
    prequential_prediction = reconstruct_lgb_slot_portfolio(
        rows.assign(
            prequential_lgb_prediction=np.where(
                rows["stage_id"].eq("F3"), rows["c6_lgb_prediction"], rows["c5_lgb_prediction"]
            )
        ),
        "prequential_lgb_prediction",
    )
    reconstructed_prequential = portfolio.copy()
    reconstructed_prequential["prediction"] = prequential_prediction.to_numpy(dtype=float)
    prequential_parity = assert_reconstruction_parity(
        reconstructed_prequential,
        portfolio,
        str(contract.source_hashes["prequential_rows_normalized"]),
        hash_mode="content",
        tolerance=float(contract.parity_gate["max_abs_prediction_delta"]),
    )
    component_reconciliation = _component_reconciliation(rows)
    if component_reconciliation["state"] != "PASS":
        raise ValueError("V3 component reconciliation failed")

    contrasts = build_named_contrasts(rows)
    attribution = _metric_scopes(contrasts)
    migration = _migration_scopes(contrasts)
    evidence_root = Path(audit.get("roots", [str(root)])[0])
    focus, history = _condition_rows(evidence_root, contrasts)
    condition = build_condition_slices(
        focus,
        history,
        minimum_rows=int(contract.condition_slice_reporting["minimum_rows"]),
        minimum_actual_mass_fraction=float(
            contract.condition_slice_reporting["minimum_actual_mass_fraction"]
        ),
    )
    if not condition.empty:
        condition.insert(0, "contrast", "C5_MINUS_V3")
        condition.insert(1, "cohort", "g2_2023_12")
        condition["chronology_note"] = "C6 unavailable on F2; this cohort isolates C5 interaction, not MOS"

    output_dir.mkdir(parents=True, exist_ok=True)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    attribution.to_csv(output_dir / "gbdt_v91_attribution_metrics.csv", index=False)
    migration.to_csv(output_dir / "gbdt_v91_ficr_migration.csv", index=False)
    condition.to_csv(output_dir / "gbdt_v91_condition_slices.csv", index=False)
    contrasts.to_parquet(artifact_dir / "row_diagnostics.parquet", index=False)
    parity = {
        "version": "gbdt_v91_reconstruction_parity_v1",
        "p0_reconstruction_parity": p0_parity,
        "prequential_reconstruction_parity": prequential_parity,
        "component_reconciliation": component_reconciliation,
        "chronology": {
            "C5": ["F1", "F2", "F3"],
            "C6": ["F3"],
            "g2_2023_12_source": "C5",
        },
    }
    (output_dir / "gbdt_v91_reconstruction_parity.json").write_text(
        json.dumps(parity, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return parity


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze frozen V9.1 prediction evidence")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--artifact-dir", type=Path, required=True)
    args = parser.parse_args()
    assert_zero_fit_module(Path(__file__))
    result = run_analysis(
        args.root, args.contract, args.audit, args.output_dir, args.artifact_dir
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
