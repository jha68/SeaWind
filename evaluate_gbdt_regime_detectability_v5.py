from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from diagnostics_gbdt_v5 import (
    CONSTANT_CORRECTION_GRID,
    apply_frozen_policy,
    evaluate_oracle_policy,
    fit_linear_policy,
    select_constant_policy,
)
from metrics_gbdt_v5 import (
    FROZEN_V5_CONSTANTS,
    apply_capped_correction,
    ficr_class,
    optimistic_boundary_gain_ceiling,
    reconcile_migration_delta,
    summarize_official_metrics,
)
from regime_context_gbdt_v5 import validate_inference_columns
from validation_gbdt_v2 import CAPACITY_KWH


WINTER_BLOCKS = {
    "winter_2022_23": ("2022-12-01", "2023-03-01"),
    "winter_2023_24": ("2023-12-01", "2024-03-01"),
    "winter_2024_25": ("2024-12-01", "2025-03-01"),
}
SHARED_BLOCKS = {
    "S1": ("2023-07-01", "2024-01-01"),
    "S2": ("2024-01-01", "2024-07-01"),
    "S3": ("2024-07-01", "2025-01-01"),
}

PHASE2_OUTPUT_SCHEMAS: dict[str, tuple[str, ...]] = {
    "gbdt_v5_high_wind_proxy.csv": (
        "branch_id", "target", "train_block", "valid_block", "rows", "positive_rows", "roc_auc",
        "pr_auc_lift", "precision_lift", "budget10_loss_capture", "gate_status", "feature_columns",
    ),
    "gbdt_v5_event_detectability.csv": (
        "branch_id", "target", "train_block", "valid_block", "rows", "positive_rows", "roc_auc",
        "pr_auc_lift", "precision_lift", "budget10_loss_capture", "gate_status", "feature_columns",
    ),
    "gbdt_v5_detector_operating_points.csv": (
        "branch_id", "branch_type", "target", "cap_fraction", "direction", "train_block", "valid_block",
        "coverage_budget", "rows", "positive_rows", "prevalence", "roc_auc", "pr_auc", "pr_auc_lift",
        "precision_at_budget", "precision_lift", "recall_at_budget", "recoverable_loss_denominator",
        "recoverable_ficr_loss_capture", "operating_threshold", "temporal_direction_stable", "gate_status", "feature_columns",
    ),
    "gbdt_v5_event_consensus.csv": (
        "target", "date", "eligible", "hard_family_count", "hard_cluster_count", "consensus_hard", "consensus_rule",
    ),
    "gbdt_v5_cheap_policy_bounds.csv": (
        "branch_id", "target", "cap_fraction", "policy_level", "optimistic_boundary_gain_ceiling",
        "oracle_gain_under_cap", "cross_fitted_feasible_gain", "oracle_feasible_gap", "official_score_gain",
        "official_ficr_gain", "one_minus_nmae_delta", "migration_net", "guard_pass", "policy",
    ),
    "gbdt_v5_temporal_transfer.csv": (
        "target", "kind", "train_block", "valid_block", "status", "evidence_note",
    ),
}


@dataclass
class FittedDetector:
    model: Any
    feature_columns: tuple[str, ...]
    descriptive: bool
    operational_gate_authorized: bool
    threshold: float = 0.5

    def _features(self, frame: pd.DataFrame) -> pd.DataFrame:
        missing = set(self.feature_columns).difference(frame.columns)
        if missing:
            raise ValueError(f"Detector inference is missing features: {sorted(missing)}")
        validate_inference_columns(self.feature_columns)
        return frame.loc[:, self.feature_columns]

    def predict_probability(self, frame: pd.DataFrame) -> np.ndarray:
        probabilities = self.model.predict_proba(self._features(frame))
        classes = list(self.model.classes_)
        if True in classes:
            return probabilities[:, classes.index(True)]
        if 1 in classes:
            return probabilities[:, classes.index(1)]
        return np.zeros(len(frame), dtype=float)

    def predict_frame(self, frame: pd.DataFrame) -> pd.DataFrame:
        if not self.descriptive:
            probability = self.predict_probability(frame)
            return pd.DataFrame({"probability": probability}, index=frame.index)
        probabilities = self.model.predict_proba(self._features(frame))
        classes = list(self.model.classes_)
        result = pd.DataFrame(index=frame.index)
        for output, settlement_class in (("p4", 4), ("p3", 3), ("p0", 0)):
            result[output] = probabilities[:, classes.index(settlement_class)] if settlement_class in classes else 0.0
        result["expected_ficr_loss"] = result["p3"] + 4.0 * result["p0"]
        return result


def _model(label: pd.Series, *, multiclass: bool = False) -> Any:
    unique = pd.Series(label).dropna().unique()
    if len(unique) < 2:
        return Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("model", DummyClassifier(strategy="prior")),
            ]
        )
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            ("model", LogisticRegression(max_iter=2_000, random_state=42, class_weight="balanced")),
        ]
    )


def _fit_model(frame: pd.DataFrame, label: pd.Series, features: Sequence[str], *, multiclass: bool) -> Any:
    validate_inference_columns(features)
    model = _model(label, multiclass=multiclass)
    model.fit(frame.loc[:, list(features)], pd.Series(label, index=frame.index))
    return model


def _rates(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    capacities = frame["target"].map(CAPACITY_KWH).to_numpy(dtype=float)
    actual = frame["actual"].to_numpy(dtype=float)
    prediction = frame["prediction"].to_numpy(dtype=float)
    signed = (prediction - actual) / capacities
    return signed, np.abs(signed), capacities


def fit_boundary_multiclass_descriptive(
    outer_train: pd.DataFrame,
    feature_columns: Sequence[str],
) -> FittedDetector:
    _, absolute, _ = _rates(outer_train)
    label = pd.Series(ficr_class(absolute), index=outer_train.index)
    model = _fit_model(outer_train, label, feature_columns, multiclass=True)
    return FittedDetector(model, tuple(feature_columns), descriptive=True, operational_gate_authorized=False)


def make_recoverable_failure_label(
    frame: pd.DataFrame,
    cap_fraction: float,
    direction: Literal["over", "under"],
) -> pd.Series:
    if direction not in {"over", "under"}:
        raise ValueError(f"Unknown direction: {direction}")
    signed, absolute, _ = _rates(frame)
    before = ficr_class(absolute)
    after = np.zeros(len(frame), dtype=int)
    for target, index in frame.groupby("target", sort=False).groups.items():
        rows = frame.loc[index]
        corrected, _ = apply_capped_correction(
            str(target),
            rows["prediction"].to_numpy(dtype=float),
            rows["actual"].to_numpy(dtype=float) - rows["prediction"].to_numpy(dtype=float),
            cap_fraction,
        )
        capacity = float(CAPACITY_KWH[str(target)])
        after[list(frame.index.get_indexer(index))] = ficr_class(
            np.abs(corrected - rows["actual"].to_numpy(dtype=float)) / capacity
        )
    direction_mask = signed > 0 if direction == "over" else signed < 0
    return pd.Series(direction_mask & (after > before), index=frame.index, dtype=bool)


def make_shared_state_label(frame: pd.DataFrame, block: str) -> pd.Series:
    if block not in SHARED_BLOCKS:
        raise ValueError(f"Unknown shared block: {block}")
    working = frame.copy()
    if "block" in working:
        in_block = working["block"].eq(block)
    else:
        timestamp = pd.to_datetime(working["forecast_kst_dtm"])
        start, end = SHARED_BLOCKS[block]
        in_block = timestamp.ge(start) & timestamp.lt(end)
    signed, _, capacities = _rates(working)
    working["is_official"] = working["actual"].to_numpy(dtype=float) >= 0.10 * capacities
    working["large_positive"] = signed > 0.08
    working["in_block"] = in_block.to_numpy()
    positive_timestamps: set[pd.Timestamp] = set()
    for timestamp, group in working.loc[working["in_block"]].groupby("forecast_kst_dtm", sort=False):
        official = group.loc[group["is_official"]]
        same_role = "outer_role" not in official or official["outer_role"].nunique(dropna=False) == 1
        if len(official) >= 2 and official["target"].nunique() >= 2 and official["large_positive"].sum() >= 2 and same_role:
            positive_timestamps.add(pd.Timestamp(timestamp))
    timestamps = pd.to_datetime(working["forecast_kst_dtm"])
    return pd.Series(in_block.to_numpy() & timestamps.isin(positive_timestamps), index=frame.index, dtype=bool)


def make_g3_sign_label(frame: pd.DataFrame) -> pd.Series:
    if not frame["target"].eq("kpx_group_3").all():
        raise ValueError("G3 sign label accepts kpx_group_3 rows only")
    signed, _, _ = _rates(frame)
    threshold = float(FROZEN_V5_CONSTANTS["g3_near_zero_threshold"])
    epsilon = 1e-12
    values = np.select(
        [signed < -threshold - epsilon, signed > threshold + epsilon],
        ["underprediction", "overprediction"],
        default="near_zero",
    )
    return pd.Series(values, index=frame.index)


def fit_operational_detector(
    outer_train: pd.DataFrame,
    label: pd.Series,
    feature_columns: Sequence[str],
) -> FittedDetector:
    model = _fit_model(outer_train, pd.Series(label, index=outer_train.index).astype(bool), feature_columns, multiclass=False)
    return FittedDetector(model, tuple(feature_columns), descriptive=False, operational_gate_authorized=True)


def _recoverable_values(
    frame: pd.DataFrame,
    cap_fraction: float,
    direction: str,
) -> tuple[pd.Series, pd.Series]:
    label = make_recoverable_failure_label(frame, cap_fraction, direction)
    signed, absolute, _ = _rates(frame)
    before = ficr_class(absolute)
    values = np.zeros(len(frame), dtype=float)
    for target, index in frame.groupby("target", sort=False).groups.items():
        rows = frame.loc[index]
        corrected, _ = apply_capped_correction(
            str(target),
            rows["prediction"].to_numpy(dtype=float),
            rows["actual"].to_numpy(dtype=float) - rows["prediction"].to_numpy(dtype=float),
            cap_fraction,
        )
        after = ficr_class(
            np.abs(corrected - rows["actual"].to_numpy(dtype=float)) / float(CAPACITY_KWH[str(target)])
        )
        positions = frame.index.get_indexer(index)
        values[positions] = rows["actual"].to_numpy(dtype=float) * (after - before[positions])
    values[~label.to_numpy(dtype=bool)] = 0.0
    return label, pd.Series(values, index=frame.index)


def score_operating_points(
    detector: FittedDetector,
    outer_valid: pd.DataFrame,
    cap_fraction: float,
    direction: str,
    budgets: tuple[float, ...] = (0.05, 0.10),
) -> pd.DataFrame:
    label, recoverable_value = _recoverable_values(outer_valid, cap_fraction, direction)
    scores = detector.predict_probability(outer_valid)
    prevalence = float(label.mean()) if len(label) else 0.0
    if label.nunique() >= 2:
        roc_auc = float(roc_auc_score(label, scores))
        pr_auc = float(average_precision_score(label, scores))
    else:
        roc_auc = float("nan")
        pr_auc = prevalence
    pr_lift = pr_auc / prevalence if prevalence > 0 else float("nan")
    denominator = float(recoverable_value.clip(lower=0).sum())
    order = np.argsort(-scores, kind="stable")
    rows: list[dict[str, object]] = []
    for budget in budgets:
        take = max(1, int(np.ceil(len(outer_valid) * budget))) if len(outer_valid) else 0
        selected_positions = order[:take]
        selected_label = label.to_numpy()[selected_positions] if take else np.asarray([], dtype=bool)
        selected_value = recoverable_value.to_numpy()[selected_positions] if take else np.asarray([], dtype=float)
        precision = float(selected_label.mean()) if take else float("nan")
        rows.append(
            {
                "cap_fraction": float(cap_fraction),
                "direction": direction,
                "coverage_budget": float(budget),
                "rows": int(len(outer_valid)),
                "positive_rows": int(label.sum()),
                "prevalence": prevalence,
                "roc_auc": roc_auc,
                "pr_auc": pr_auc,
                "pr_auc_lift": pr_lift,
                "precision_at_budget": precision,
                "precision_lift": precision / prevalence if prevalence > 0 else float("nan"),
                "recall_at_budget": float(selected_label.sum() / label.sum()) if label.sum() else 0.0,
                "recoverable_loss_denominator": denominator,
                "recoverable_ficr_loss_capture": float(np.clip(selected_value, 0, None).sum() / denominator) if denominator else 0.0,
                "operating_threshold": float(scores[selected_positions[-1]]) if take else 1.0,
            }
        )
    return pd.DataFrame(rows)


def define_eligible_event_days(outer_train: pd.DataFrame) -> pd.DataFrame:
    working = outer_train.copy()
    working["forecast_kst_dtm"] = pd.to_datetime(working["forecast_kst_dtm"])
    working["date"] = working["forecast_kst_dtm"].dt.strftime("%Y-%m-%d")
    working["capacity"] = working["target"].map(CAPACITY_KWH).astype(float)
    working["is_official"] = working["actual"] >= 0.10 * working["capacity"]
    daily = (
        working.loc[working["is_official"]]
        .groupby(["target", "date"], as_index=False)
        .agg(official_rows=("actual", "size"), actual_mass=("actual", "sum"), capacity=("capacity", "first"))
    )
    all_days = working[["target", "date", "capacity"]].drop_duplicates()
    daily = all_days.merge(daily, on=["target", "date", "capacity"], how="left")
    daily[["official_rows", "actual_mass"]] = daily[["official_rows", "actual_mass"]].fillna(0.0)
    daily["official_rows"] = daily["official_rows"].astype(int)
    q10 = daily.groupby("target")["actual_mass"].transform(lambda values: values.quantile(0.10))
    daily["minimum_actual_mass"] = np.maximum(1.2 * daily["capacity"], q10)
    daily["eligible"] = (daily["official_rows"] >= 12) & (daily["actual_mass"] >= daily["minimum_actual_mass"])
    daily["ineligible_reason"] = np.select(
        [daily["official_rows"] < 12, daily["actual_mass"] < daily["minimum_actual_mass"]],
        ["official_rows_below_12", "actual_mass_below_threshold"],
        default="",
    )
    return daily.sort_values(["target", "date"]).reset_index(drop=True)


def mark_family_hard_days(outer_train: pd.DataFrame) -> pd.DataFrame:
    required = {"family", "target", "forecast_kst_dtm", "actual", "prediction"}
    missing = required.difference(outer_train.columns)
    if missing:
        raise ValueError(f"Family hard-day input is missing: {sorted(missing)}")
    parts: list[pd.DataFrame] = []
    for family, family_rows in outer_train.groupby("family", sort=True):
        working = family_rows.copy()
        working["forecast_kst_dtm"] = pd.to_datetime(working["forecast_kst_dtm"])
        working["date"] = working["forecast_kst_dtm"].dt.strftime("%Y-%m-%d")
        working["capacity"] = working["target"].map(CAPACITY_KWH).astype(float)
        working["is_official"] = working["actual"] >= 0.10 * working["capacity"]
        rate = (working["prediction"] - working["actual"]).abs() / working["capacity"]
        working["ficr_loss_value"] = working["actual"] * (4 - ficr_class(rate.to_numpy()))
        daily = (
            working.loc[working["is_official"]]
            .groupby(["target", "date"], as_index=False)
            .agg(
                official_rows=("actual", "size"),
                actual_mass=("actual", "sum"),
                capacity=("capacity", "first"),
                daily_ficr_loss=("ficr_loss_value", "sum"),
            )
        )
        eligibility = define_eligible_event_days(working)
        daily = eligibility.merge(
            daily[["target", "date", "daily_ficr_loss"]],
            on=["target", "date"],
            how="left",
        )
        daily["daily_ficr_loss"] = daily["daily_ficr_loss"].fillna(0.0)
        thresholds = daily.groupby("target")["daily_ficr_loss"].transform(lambda values: values.quantile(0.90))
        daily["hard_threshold"] = thresholds
        daily["is_hard"] = daily["eligible"] & daily["daily_ficr_loss"].gt(daily["hard_threshold"])
        daily["hard_threshold_source"] = "outer_train_daily_ficr_loss_q90"
        daily.insert(0, "family", family)
        parts.append(daily)
    return pd.concat(parts, ignore_index=True)


def event_consensus(family_days: pd.DataFrame, residual_clusters: pd.DataFrame) -> pd.DataFrame:
    cluster_map = residual_clusters.set_index("family")["cluster_id"].to_dict() if len(residual_clusters) else {}
    working = family_days.copy()
    working["cluster_id"] = working["family"].map(cluster_map).fillna(working["family"])
    rows: list[dict[str, object]] = []
    for (target, date), group in working.groupby(["target", "date"], sort=True):
        hard = group.loc[group["is_hard"]]
        family_count = int(hard["family"].nunique())
        cluster_count = int(hard["cluster_id"].nunique())
        eligible = bool(group["eligible"].any())
        rows.append(
            {
                "target": target,
                "date": date,
                "eligible": eligible,
                "hard_family_count": family_count,
                "hard_cluster_count": cluster_count,
                "consensus_hard": bool(eligible and (family_count >= 2 or cluster_count >= 2)),
                "consensus_rule": "2_of_3_family_or_2_independent_clusters",
            }
        )
    return pd.DataFrame(rows)


def evaluate_temporal_transfer(spec: Mapping[str, object]) -> pd.DataFrame:
    target = str(spec.get("target"))
    kind = str(spec.get("kind"))
    if target == "kpx_group_3" and kind == "cross_winter":
        return pd.DataFrame(
            [{"target": target, "kind": kind, "train_block": None, "valid_block": None, "status": "NOT_AVAILABLE"}]
        )
    if kind == "shared":
        return pd.DataFrame(
            [
                {"target": target, "kind": kind, "train_block": "S1", "valid_block": "S2", "status": "AVAILABLE"},
                {"target": target, "kind": kind, "train_block": "S1+S2", "valid_block": "S3", "status": "AVAILABLE"},
            ]
        )
    if target in {"kpx_group_1", "kpx_group_2"} and kind == "cross_winter":
        return pd.DataFrame(
            [
                {
                    "target": target,
                    "kind": kind,
                    "train_block": "2023-01/02",
                    "valid_block": "2023-12/2024-01/02",
                    "status": "PARTIAL_ONLY",
                }
            ]
        )
    return pd.DataFrame(
        [{"target": target, "kind": kind, "train_block": None, "valid_block": None, "status": "NOT_AVAILABLE"}]
    )


def evaluate_cheap_policy_ladder(spec: Mapping[str, object]) -> pd.DataFrame:
    frame = spec.get("frame")
    if not isinstance(frame, pd.DataFrame):
        raise ValueError("cheap policy spec requires a frame")
    caps = tuple(float(value) for value in spec.get("caps", (0.01, 0.02, 0.03)))
    rows: list[dict[str, object]] = []
    ceiling = optimistic_boundary_gain_ceiling(frame)
    for cap in caps:
        oracle = evaluate_oracle_policy(frame, cap)
        constant = select_constant_policy(frame, cap, CONSTANT_CORRECTION_GRID)
        linear = fit_linear_policy(frame, cap)
        for level, result in (("oracle", oracle), ("constant", constant), ("linear", linear)):
            rows.append(
                {
                    "policy_level": level,
                    "cap_fraction": cap,
                    "optimistic_boundary_gain_ceiling": ceiling,
                    "official_score_gain": float(result["official_score_gain"]),
                    "official_ficr_gain": float(result["official_ficr_gain"]),
                    "one_minus_nmae_delta": float(result["one_minus_nmae_delta"]),
                    "migration_net": float(result["migration_net"]),
                    "guard_pass": bool(result.get("guard_pass", True)),
                    "policy": json.dumps(
                        {
                            key: value
                            for key, value in result.items()
                            if key in {"kind", "target", "delta_fraction", "intercept", "slope", "cap_fraction"}
                        },
                        sort_keys=True,
                    ),
                }
            )
    return pd.DataFrame(rows)


def gate_detector(operating_points: pd.DataFrame) -> dict[str, object]:
    if operating_points.empty:
        return {"status": "closed", "reason": "no operating points"}
    auc = pd.to_numeric(operating_points["roc_auc"], errors="coerce")
    pr_lift = pd.to_numeric(operating_points["pr_auc_lift"], errors="coerce")
    precision_lift = pd.to_numeric(operating_points["precision_lift"], errors="coerce")
    capture = pd.to_numeric(operating_points["recoverable_ficr_loss_capture"], errors="coerce")
    stable = operating_points.get("temporal_direction_stable", pd.Series(True, index=operating_points.index)).fillna(False)
    if auc.isna().any() or pr_lift.isna().any() or precision_lift.isna().any():
        return {"status": "closed", "reason": "one or more held-out blocks has an undefined operational metric"}
    budget10 = operating_points.loc[np.isclose(operating_points["coverage_budget"], 0.10)]
    strong = (
        auc.mean() >= 0.75
        and auc.min() >= 0.65
        and pr_lift.min() >= 1.5
        and precision_lift.min() >= 1.5
        and bool(stable.all())
        and not budget10.empty
        and pd.to_numeric(budget10["recoverable_ficr_loss_capture"], errors="coerce").min() >= 0.25
    )
    if strong:
        return {"status": "strong_pass", "reason": "all operational gates passed"}
    if auc.min() < 0.60 or auc.mean() < 0.60:
        return {"status": "closed", "reason": "binary ROC-AUC below 0.60"}
    return {"status": "exploratory_only", "reason": "strong operational gate not met"}


def _forward_fold_splits(frame: pd.DataFrame) -> list[tuple[str, str, pd.DataFrame, pd.DataFrame]]:
    fold_order = [str(value) for value in frame["fold_id"].drop_duplicates()]
    fold_order.sort(key=lambda value: int(value.rsplit("F", 1)[-1]))
    splits = []
    for position in range(1, len(fold_order)):
        train_folds = fold_order[:position]
        valid_fold = fold_order[position]
        splits.append(
            (
                "+".join(train_folds),
                valid_fold,
                frame.loc[frame["fold_id"].isin(train_folds)].copy(),
                frame.loc[frame["fold_id"].eq(valid_fold)].copy(),
            )
        )
    return splits


def _generic_operating_points(
    detector: FittedDetector,
    valid: pd.DataFrame,
    label: pd.Series,
    loss_value: pd.Series,
    *,
    cap_fraction: float,
    direction: str,
    budgets: tuple[float, ...] = (0.05, 0.10),
) -> pd.DataFrame:
    scores = detector.predict_probability(valid)
    label = pd.Series(label, index=valid.index).astype(bool)
    loss_value = pd.Series(loss_value, index=valid.index).clip(lower=0.0)
    prevalence = float(label.mean()) if len(label) else 0.0
    if label.nunique() >= 2:
        roc_auc = float(roc_auc_score(label, scores))
        pr_auc = float(average_precision_score(label, scores))
    else:
        roc_auc = float("nan")
        pr_auc = prevalence
    denominator = float(loss_value.sum())
    order = np.argsort(-scores, kind="stable")
    rows = []
    for budget in budgets:
        take = max(1, int(np.ceil(len(valid) * budget))) if len(valid) else 0
        positions = order[:take]
        selected = label.to_numpy()[positions] if take else np.asarray([], dtype=bool)
        selected_loss = loss_value.to_numpy()[positions] if take else np.asarray([], dtype=float)
        precision = float(selected.mean()) if take else float("nan")
        rows.append(
            {
                "cap_fraction": cap_fraction,
                "direction": direction,
                "coverage_budget": budget,
                "rows": int(len(valid)),
                "positive_rows": int(label.sum()),
                "prevalence": prevalence,
                "roc_auc": roc_auc,
                "pr_auc": pr_auc,
                "pr_auc_lift": pr_auc / prevalence if prevalence else float("nan"),
                "precision_at_budget": precision,
                "precision_lift": precision / prevalence if prevalence else float("nan"),
                "recall_at_budget": float(selected.sum() / label.sum()) if label.sum() else 0.0,
                "recoverable_loss_denominator": denominator,
                "recoverable_ficr_loss_capture": float(selected_loss.sum() / denominator) if denominator else 0.0,
                "operating_threshold": float(scores[positions[-1]]) if take else 1.0,
            }
        )
    return pd.DataFrame(rows)


def _phase2_context(root: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    from analyze_gbdt_official_diagnostics_v5 import (
        CORE_RUN_IDS,
        _anchor_context,
        _load_run,
        discover_compatible_runs,
        load_anchor_oof,
    )

    root = Path(root).resolve()
    anchor = load_anchor_oof(root, "gbdt_weighted_ensemble_v3")
    inventory = discover_compatible_runs(root, anchor)
    context, _ = _anchor_context(root, anchor)
    context["base_prediction"] = context["prediction"]
    context["predicted_cf"] = context["prediction"] / context["capacity"]
    context["hour"] = context["forecast_kst_dtm"].dt.hour.astype(int)
    context["month"] = context["forecast_kst_dtm"].dt.month.astype(int)
    pivot = context.pivot_table(index="forecast_kst_dtm", columns="target", values="predicted_cf", aggfunc="first")
    pivot = pivot.rename(
        columns={"kpx_group_1": "pred_cf_g1", "kpx_group_2": "pred_cf_g2", "kpx_group_3": "pred_cf_g3"}
    )
    pivot["pred_cf_g1_minus_g2"] = pivot["pred_cf_g1"] - pivot["pred_cf_g2"]
    context = context.merge(pivot.reset_index(), on="forecast_kst_dtm", how="left", validate="many_to_one")
    family_parts = []
    for run_id in CORE_RUN_IDS[1:]:
        run = _load_run(root, inventory, run_id)[[*["target", "fold_id", "forecast_kst_dtm"], "prediction"]].copy()
        run["family"] = run_id.split("_", 1)[0]
        run["capacity"] = run["target"].map(CAPACITY_KWH).astype(float)
        run["family_prediction_cf"] = run["prediction"] / run["capacity"]
        family_parts.append(run)
    family = pd.concat(family_parts, ignore_index=True)
    disagreement = family.groupby(["target", "fold_id", "forecast_kst_dtm"], as_index=False).agg(
        family_disagreement=("family_prediction_cf", "std")
    )
    context = context.merge(disagreement, on=["target", "fold_id", "forecast_kst_dtm"], how="left", validate="one_to_one")
    context["is_official"] = context["actual"] >= 0.10 * context["capacity"]
    context["feature_ready"] = context["gfs_local_wind"].notna() & context["ldaps_local_wind"].notna()

    core_parts = []
    for run_id in CORE_RUN_IDS[1:]:
        run = _load_run(root, inventory, run_id)
        run["family"] = {"cat": "catboost", "lgb": "lightgbm", "xgb": "xgboost"}[run_id.split("_", 1)[0]]
        core_parts.append(run)
    return context, pd.concat(core_parts, ignore_index=True), inventory


def _detector_features(frame: pd.DataFrame) -> tuple[str, ...]:
    candidates = (
        "gfs_local_wind",
        "ldaps_local_wind",
        "nwp_disagreement",
        "base_prediction",
        "predicted_cf",
        "stopped_probability",
        "hour",
        "month",
        "pred_cf_g1",
        "pred_cf_g2",
        "pred_cf_g1_minus_g2",
        "family_disagreement",
    )
    features = tuple(column for column in candidates if column in frame.columns)
    validate_inference_columns(features)
    return features


def _evaluate_boundary_detectors(context: pd.DataFrame) -> pd.DataFrame:
    features = _detector_features(context)
    output = []
    for target, target_rows in context.loc[context["is_official"] & context["feature_ready"]].groupby("target", sort=True):
        for cap in (0.01, 0.02, 0.03):
            for direction in ("over", "under"):
                branch_id = f"boundary_{target[-1]}_{direction}_cap{int(cap * 100)}"
                branch_parts = []
                for train_block, valid_block, train, valid in _forward_fold_splits(target_rows):
                    label = make_recoverable_failure_label(train, cap, direction)
                    if label.nunique() < 2:
                        continue
                    detector = fit_operational_detector(train, label, features)
                    scored = score_operating_points(detector, valid, cap, direction)
                    scored["branch_id"] = branch_id
                    scored["branch_type"] = "boundary_risk"
                    scored["target"] = target
                    scored["train_block"] = train_block
                    scored["valid_block"] = valid_block
                    scored["temporal_direction_stable"] = scored["roc_auc"].ge(0.50)
                    scored["feature_columns"] = "|".join(features)
                    branch_parts.append(scored)
                if not branch_parts:
                    continue
                branch = pd.concat(branch_parts, ignore_index=True)
                gate = gate_detector(branch)
                branch["gate_status"] = gate["status"]
                output.append(branch)
    if not output:
        return pd.DataFrame(columns=PHASE2_OUTPUT_SCHEMAS["gbdt_v5_detector_operating_points.csv"])
    result = pd.concat(output, ignore_index=True)
    return result.loc[:, PHASE2_OUTPUT_SCHEMAS["gbdt_v5_detector_operating_points.csv"]]


def _attach_branch_metadata(
    scored: pd.DataFrame,
    *,
    branch_id: str,
    branch_type: str,
    target: str,
    train_block: str,
    valid_block: str,
    features: Sequence[str],
) -> pd.DataFrame:
    result = scored.copy()
    result["branch_id"] = branch_id
    result["branch_type"] = branch_type
    result["target"] = target
    result["train_block"] = train_block
    result["valid_block"] = valid_block
    result["temporal_direction_stable"] = result["roc_auc"].ge(0.50)
    result["feature_columns"] = "|".join(features)
    return result


def _shared_rows(context: pd.DataFrame, blocks: Sequence[str]) -> pd.DataFrame:
    parts = []
    for block in blocks:
        start, end = SHARED_BLOCKS[block]
        timestamps = pd.to_datetime(context["forecast_kst_dtm"])
        source = context.loc[timestamps.ge(start) & timestamps.lt(end) & context["is_official"] & context["feature_ready"]].copy()
        if source.empty:
            continue
        source["block"] = block
        label = make_shared_state_label(source, block)
        source["shared_label_teacher"] = label.to_numpy()
        feature_columns = _detector_features(source)
        aggregations: dict[str, tuple[str, str]] = {
            column: (column, "mean") for column in feature_columns
        }
        aggregations.update(
            {
                "shared_label_teacher": ("shared_label_teacher", "max"),
                "actual_mass": ("actual", "sum"),
            }
        )
        aggregated = source.groupby("forecast_kst_dtm", as_index=False).agg(**aggregations)
        aggregated["block"] = block
        parts.append(aggregated)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def _evaluate_shared_detector(context: pd.DataFrame) -> pd.DataFrame:
    split_specs = ((["S1"], ["S2"], "S1", "S2"), (["S1", "S2"], ["S3"], "S1+S2", "S3"))
    branch_parts = []
    features: tuple[str, ...] | None = None
    for train_blocks, valid_blocks, train_name, valid_name in split_specs:
        train = _shared_rows(context, train_blocks)
        valid = _shared_rows(context, valid_blocks)
        if train.empty or valid.empty:
            continue
        features = _detector_features(train)
        label = train["shared_label_teacher"].astype(bool)
        valid_label = valid["shared_label_teacher"].astype(bool)
        if label.nunique() < 2 or valid_label.sum() == 0:
            continue
        detector = fit_operational_detector(train, label, features)
        loss = valid["actual_mass"] * valid_label.astype(float)
        scored = _generic_operating_points(
            detector,
            valid,
            valid_label,
            loss,
            cap_fraction=0.0,
            direction="shared",
        )
        branch_parts.append(
            _attach_branch_metadata(
                scored,
                branch_id="shared_hard_state",
                branch_type="shared_hard_state",
                target="shared",
                train_block=train_name,
                valid_block=valid_name,
                features=features,
            )
        )
    if not branch_parts:
        return pd.DataFrame(columns=PHASE2_OUTPUT_SCHEMAS["gbdt_v5_detector_operating_points.csv"])
    result = pd.concat(branch_parts, ignore_index=True)
    result["gate_status"] = gate_detector(result)["status"]
    return result.loc[:, PHASE2_OUTPUT_SCHEMAS["gbdt_v5_detector_operating_points.csv"]]


def _evaluate_g3_sign_detectors(context: pd.DataFrame) -> pd.DataFrame:
    g3 = context.loc[
        context["target"].eq("kpx_group_3") & context["is_official"] & context["feature_ready"]
    ].copy()
    features = _detector_features(g3)
    outputs = []
    for sign_class in ("underprediction", "overprediction"):
        branch_parts = []
        for train_block, valid_block, train, valid in _forward_fold_splits(g3):
            train_label = make_g3_sign_label(train).eq(sign_class)
            valid_label = make_g3_sign_label(valid).eq(sign_class)
            if train_label.nunique() < 2 or valid_label.sum() == 0:
                continue
            detector = fit_operational_detector(train, train_label, features)
            loss = valid["actual"] * valid_label.astype(float)
            scored = _generic_operating_points(
                detector,
                valid,
                valid_label,
                loss,
                cap_fraction=0.0,
                direction=sign_class,
            )
            branch_parts.append(
                _attach_branch_metadata(
                    scored,
                    branch_id=f"g3_sign_{sign_class}",
                    branch_type="g3_sign",
                    target="kpx_group_3",
                    train_block=train_block,
                    valid_block=valid_block,
                    features=features,
                )
            )
        if branch_parts:
            branch = pd.concat(branch_parts, ignore_index=True)
            branch["gate_status"] = gate_detector(branch)["status"]
            outputs.append(branch)
    if not outputs:
        return pd.DataFrame(columns=PHASE2_OUTPUT_SCHEMAS["gbdt_v5_detector_operating_points.csv"])
    result = pd.concat(outputs, ignore_index=True)
    return result.loc[:, PHASE2_OUTPUT_SCHEMAS["gbdt_v5_detector_operating_points.csv"]]


def _summary_from_operating_points(
    branch_id: str,
    target: str,
    train_block: str,
    valid_block: str,
    scored: pd.DataFrame,
    gate_status: str,
    features: Sequence[str],
) -> dict[str, object]:
    budget10 = scored.loc[np.isclose(scored["coverage_budget"], 0.10)]
    return {
        "branch_id": branch_id,
        "target": target,
        "train_block": train_block,
        "valid_block": valid_block,
        "rows": int(scored["rows"].max()),
        "positive_rows": int(scored["positive_rows"].max()),
        "roc_auc": float(scored["roc_auc"].mean()),
        "pr_auc_lift": float(scored["pr_auc_lift"].mean()),
        "precision_lift": float(scored["precision_lift"].mean()),
        "budget10_loss_capture": float(budget10["recoverable_ficr_loss_capture"].mean()) if len(budget10) else 0.0,
        "gate_status": gate_status,
        "feature_columns": "|".join(features),
    }


def _evaluate_high_wind_proxy(context: pd.DataFrame) -> pd.DataFrame:
    features = _detector_features(context)
    rows = []
    for target, target_rows in context.loc[context["is_official"] & context["feature_ready"]].groupby("target", sort=True):
        branch_scores = []
        split_records = []
        for train_block, valid_block, train, valid in _forward_fold_splits(target_rows):
            threshold = float(train["scada_wind_speed"].quantile(0.90))
            train_label = train["scada_wind_speed"].ge(threshold)
            valid_label = valid["scada_wind_speed"].ge(threshold)
            if train_label.nunique() < 2:
                continue
            detector = fit_operational_detector(train, train_label, features)
            loss = valid["actual"] * valid_label.astype(float)
            scored = _generic_operating_points(
                detector, valid, valid_label, loss, cap_fraction=0.0, direction="high_wind"
            )
            scored["temporal_direction_stable"] = scored["roc_auc"].ge(0.50)
            branch_scores.append(scored)
            split_records.append((train_block, valid_block, scored))
        if not branch_scores:
            continue
        combined = pd.concat(branch_scores, ignore_index=True)
        gate = gate_detector(combined)
        for train_block, valid_block, scored in split_records:
            rows.append(
                _summary_from_operating_points(
                    f"high_wind_proxy_{target[-1]}", target, train_block, valid_block, scored, gate["status"], features
                )
            )
    return pd.DataFrame(rows, columns=PHASE2_OUTPUT_SCHEMAS["gbdt_v5_high_wind_proxy.csv"])


def _event_consensus_and_detector(context: pd.DataFrame, core: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    clusters = pd.DataFrame(
        {"family": ["catboost", "lightgbm", "xgboost"], "cluster_id": ["cat", "lgb", "xgb"]}
    )
    hard = mark_family_hard_days(core)
    consensus = event_consensus(hard, clusters)
    features = _detector_features(context)
    g2 = context.loc[context["target"].eq("kpx_group_2") & context["is_official"] & context["feature_ready"]].copy()
    g2["date"] = g2["forecast_kst_dtm"].dt.strftime("%Y-%m-%d")
    label_map = consensus.set_index("date")["consensus_hard"].to_dict()
    g2["event_label_teacher"] = g2["date"].map(label_map).fillna(False)
    rows = []
    branch_scores = []
    split_records = []
    for train_block, valid_block, train, valid in _forward_fold_splits(g2):
        train_label = train["event_label_teacher"].astype(bool)
        valid_label = valid["event_label_teacher"].astype(bool)
        if train_label.nunique() < 2 or valid_label.sum() == 0:
            continue
        detector = fit_operational_detector(train, train_label, features)
        loss = valid["actual"] * valid_label.astype(float)
        scored = _generic_operating_points(detector, valid, valid_label, loss, cap_fraction=0.0, direction="event")
        scored["temporal_direction_stable"] = scored["roc_auc"].ge(0.50)
        branch_scores.append(scored)
        split_records.append((train_block, valid_block, scored))
    gate_status = "closed"
    if branch_scores:
        gate_status = gate_detector(pd.concat(branch_scores, ignore_index=True))["status"]
    for train_block, valid_block, scored in split_records:
        rows.append(
            _summary_from_operating_points(
                "g2_event_consensus", "kpx_group_2", train_block, valid_block, scored, gate_status, features
            )
        )
    detectability = pd.DataFrame(rows, columns=PHASE2_OUTPUT_SCHEMAS["gbdt_v5_event_detectability.csv"])
    return consensus.loc[:, PHASE2_OUTPUT_SCHEMAS["gbdt_v5_event_consensus.csv"]], detectability


def _cross_fitted_policy_bounds(context: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for target, target_rows in context.loc[context["is_official"]].groupby("target", sort=True):
        splits = _forward_fold_splits(target_rows)
        for cap in (0.01, 0.02, 0.03):
            per_level: dict[str, list[dict[str, float]]] = {"oracle": [], "constant": [], "linear": []}
            policies: dict[str, list[str]] = {"oracle": [], "constant": [], "linear": []}
            ceilings = []
            for _, _, train, valid in splits:
                ceilings.append(optimistic_boundary_gain_ceiling(valid))
                oracle = evaluate_oracle_policy(valid, cap)
                per_level["oracle"].append(oracle)
                policies["oracle"].append(json.dumps({"kind": "oracle", "cap_fraction": cap}, sort_keys=True))
                for level, policy in (
                    ("constant", select_constant_policy(train, cap, CONSTANT_CORRECTION_GRID)),
                    ("linear", fit_linear_policy(train, cap)),
                ):
                    after = apply_frozen_policy(valid, policy)
                    before_metrics = summarize_official_metrics(valid)
                    after_metrics = summarize_official_metrics(after)
                    evaluated = {
                        "official_score_gain": after_metrics["official_score"] - before_metrics["official_score"],
                        "official_ficr_gain": after_metrics["official_ficr"] - before_metrics["official_ficr"],
                        "one_minus_nmae_delta": after_metrics["official_one_minus_nmae"] - before_metrics["official_one_minus_nmae"],
                        "migration_net": reconcile_migration_delta(valid, after),
                    }
                    per_level[level].append(evaluated)
                    policies[level].append(
                        json.dumps(
                            {key: value for key, value in policy.items() if key in {"kind", "cap_fraction", "delta_fraction", "intercept", "slope"}},
                            sort_keys=True,
                        )
                    )
            if not per_level["oracle"]:
                continue
            oracle_gain = float(np.mean([value["official_ficr_gain"] for value in per_level["oracle"]]))
            for level in ("oracle", "constant", "linear"):
                values = per_level[level]
                feasible_gain = float(np.mean([value["official_ficr_gain"] for value in values]))
                score_gain = float(np.mean([value["official_score_gain"] for value in values]))
                nmae_delta = float(np.mean([value["one_minus_nmae_delta"] for value in values]))
                migration = float(np.mean([value["migration_net"] for value in values]))
                rows.append(
                    {
                        "branch_id": f"cheap_{target[-1]}_cap{int(cap * 100)}",
                        "target": target,
                        "cap_fraction": cap,
                        "policy_level": level,
                        "optimistic_boundary_gain_ceiling": float(np.mean(ceilings)),
                        "oracle_gain_under_cap": oracle_gain,
                        "cross_fitted_feasible_gain": feasible_gain,
                        "oracle_feasible_gap": oracle_gain - feasible_gain,
                        "official_score_gain": score_gain,
                        "official_ficr_gain": feasible_gain,
                        "one_minus_nmae_delta": nmae_delta,
                        "migration_net": migration,
                        "guard_pass": bool(
                            nmae_delta >= FROZEN_V5_CONSTANTS["robust_score_tolerance"] and migration > 0
                        ),
                        "policy": " || ".join(policies[level]),
                    }
                )
    return pd.DataFrame(rows, columns=PHASE2_OUTPUT_SCHEMAS["gbdt_v5_cheap_policy_bounds.csv"])


def _temporal_table() -> pd.DataFrame:
    parts = [
        evaluate_temporal_transfer({"target": "kpx_group_1", "kind": "cross_winter"}),
        evaluate_temporal_transfer({"target": "kpx_group_2", "kind": "cross_winter"}),
        evaluate_temporal_transfer({"target": "kpx_group_3", "kind": "cross_winter"}),
        evaluate_temporal_transfer({"target": "shared", "kind": "shared"}),
    ]
    result = pd.concat(parts, ignore_index=True)
    result["evidence_note"] = np.where(
        result["status"].eq("NOT_AVAILABLE"),
        "No comparable earlier winter labels for this target",
        "One forward direction only; not blind multi-winter confirmation",
    )
    return result.loc[:, PHASE2_OUTPUT_SCHEMAS["gbdt_v5_temporal_transfer.csv"]]


def build_phase2(root: Path) -> dict[str, pd.DataFrame]:
    context, core, _ = _phase2_context(root)
    event_consensus_table, event_detectability = _event_consensus_and_detector(context, core)
    detector_tables = [
        _evaluate_boundary_detectors(context),
        _evaluate_shared_detector(context),
        _evaluate_g3_sign_detectors(context),
    ]
    detector_points = pd.concat(detector_tables, ignore_index=True)
    return {
        "gbdt_v5_high_wind_proxy.csv": _evaluate_high_wind_proxy(context),
        "gbdt_v5_event_detectability.csv": event_detectability,
        "gbdt_v5_detector_operating_points.csv": detector_points.loc[
            :, PHASE2_OUTPUT_SCHEMAS["gbdt_v5_detector_operating_points.csv"]
        ],
        "gbdt_v5_event_consensus.csv": event_consensus_table,
        "gbdt_v5_cheap_policy_bounds.csv": _cross_fitted_policy_bounds(context),
        "gbdt_v5_temporal_transfer.csv": _temporal_table(),
    }


def publish_phase2(tables: Mapping[str, pd.DataFrame], output_dir: Path) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for filename, columns in PHASE2_OUTPUT_SCHEMAS.items():
        table = tables[filename]
        if list(table.columns) != list(columns):
            raise ValueError(f"{filename} schema mismatch: {list(table.columns)}")
        table.to_csv(output_dir / filename, index=False, encoding="utf-8-sig")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate GBDT V5 regime detectability")
    parser.add_argument("--analysis-run-id", default="gbdt_official_ficr_diagnostics_v5")
    parser.add_argument("--output-dir", type=Path, default=Path("reports/analysis_runs"))
    parser.add_argument("--workspace", type=Path, default=Path(__file__).resolve().parent)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    analysis_path = args.workspace / "reports/analysis_runs" / f"{args.analysis_run_id}.json"
    if not analysis_path.exists():
        raise FileNotFoundError(f"Phase 0~1 analysis is missing: {analysis_path}")
    tables = build_phase2(args.workspace)
    output_dir = args.output_dir if args.output_dir.is_absolute() else args.workspace / args.output_dir
    publish_phase2(tables, output_dir)
    print(
        json.dumps(
            {"status": "complete", "outputs": {name: len(table) for name, table in tables.items()}},
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
