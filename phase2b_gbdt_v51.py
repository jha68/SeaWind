from __future__ import annotations

from collections.abc import Sequence
from hashlib import sha256
import re
from typing import Final

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

from evaluate_gbdt_regime_detectability_v5 import (
    _forward_fold_splits,
    fit_operational_detector,
)
from metrics_gbdt_v5 import (
    apply_capped_correction,
    ficr_class,
    reconcile_migration_delta,
    summarize_official_metrics,
)
from regime_context_gbdt_v5 import validate_inference_columns
from validation_gbdt_v2 import CAPACITY_KWH


PEAK_CRITERIA: Final[dict[str, tuple[str, str]]] = {
    "nmae_peak": ("official_nmae", "max"),
    "ficr_peak": ("official_ficr", "min"),
    "score_peak": ("official_score", "min"),
}

PEAK_CATALOG_COLUMNS: Final[tuple[str, ...]] = (
    "target",
    "year",
    "criterion",
    "year_month",
    "official_rows",
    "official_nmae",
    "official_one_minus_nmae",
    "official_ficr",
    "official_score",
    "capacity_normalized_bias",
    "actual_mass",
)

ACTION_CATALOG_COLUMNS: Final[tuple[str, ...]] = (
    "target",
    "year",
    "year_month",
    "role",
    "source_criteria",
)

PEAK_ACTIONABILITY_COLUMNS: Final[tuple[str, ...]] = (
    *ACTION_CATALOG_COLUMNS,
    "official_rows",
    "actual_mass",
    "target_year_actual_mass",
    "target_year_mass_share",
    "mass_status",
    "capacity_normalized_bias",
    "over_actual_mass",
    "under_actual_mass",
    "ficr_loss_value",
    "high_wind_actual_share",
    "high_wind_ficr_loss_share",
    "family_winner",
    "family_winner_score",
    "family_class_disagreement",
)

CORRECTION_GRID: Final[tuple[float, ...]] = (
    -0.03,
    -0.02,
    -0.01,
    -0.005,
    0.0,
    0.005,
    0.01,
    0.02,
    0.03,
)
COVERAGE_BUDGETS: Final[tuple[float, ...]] = (0.05, 0.10)
NESTED_POLICY_COLUMNS: Final[tuple[str, ...]] = (
    "target",
    "train_block",
    "valid_block",
    "evaluation_kind",
    "evaluable",
    "coverage_budget",
    "delta_fraction",
    "selection_kind",
    "feature_columns",
    "official_rows",
    "selected_rows",
    "selected_coverage",
    "correction_direction",
    "official_score_gain",
    "official_ficr_gain",
    "one_minus_nmae_delta",
    "migration_net",
    "action_cohort_count",
    "worst_action_cohort_score_gain",
    "not_evaluable_reason",
)


def derive_official_peak_catalog(
    year_month: pd.DataFrame,
    anchor_run_id: str,
) -> pd.DataFrame:
    required = {
        "run_id",
        "target",
        "year_month",
        "official_rows",
        "official_nmae",
        "official_one_minus_nmae",
        "official_ficr",
        "official_score",
        "capacity_normalized_bias",
        "actual_mass",
    }
    missing = required.difference(year_month.columns)
    if missing:
        raise ValueError(f"Official year-month table is missing columns: {sorted(missing)}")
    source = year_month.loc[year_month["run_id"].eq(anchor_run_id)].copy()
    if source.empty:
        raise ValueError(f"Anchor run is missing from official year-month table: {anchor_run_id}")
    source["year"] = source["year_month"].astype(str).str.slice(0, 4).astype(int)
    rows: list[dict[str, object]] = []
    for (target, year), group in source.groupby(["target", "year"], sort=True):
        for criterion, (metric, direction) in PEAK_CRITERIA.items():
            index = group[metric].idxmax() if direction == "max" else group[metric].idxmin()
            selected = group.loc[index]
            rows.append(
                {
                    "target": target,
                    "year": int(year),
                    "criterion": criterion,
                    **{column: selected[column] for column in PEAK_CATALOG_COLUMNS[3:]},
                }
            )
    result = pd.DataFrame(rows, columns=PEAK_CATALOG_COLUMNS)
    return result.sort_values(["target", "year", "criterion"]).reset_index(drop=True)


def action_cohort_catalog(peak_catalog: pd.DataFrame) -> pd.DataFrame:
    required = {"target", "year", "criterion", "year_month"}
    missing = required.difference(peak_catalog.columns)
    if missing:
        raise ValueError(f"Peak catalog is missing columns: {sorted(missing)}")
    rows: list[dict[str, object]] = []
    for (target, year), group in peak_catalog.groupby(["target", "year"], sort=True):
        score_month = str(group.loc[group["criterion"].eq("score_peak"), "year_month"].iloc[0])
        ficr_month = str(group.loc[group["criterion"].eq("ficr_peak"), "year_month"].iloc[0])
        rows.append(
            {
                "target": target,
                "year": int(year),
                "year_month": score_month,
                "role": "primary",
                "source_criteria": "score_peak" + ("|ficr_peak" if score_month == ficr_month else ""),
            }
        )
        if ficr_month != score_month:
            rows.append(
                {
                    "target": target,
                    "year": int(year),
                    "year_month": ficr_month,
                    "role": "secondary",
                    "source_criteria": "ficr_peak",
                }
            )
    result = pd.DataFrame(rows, columns=ACTION_CATALOG_COLUMNS)
    return result.sort_values(["target", "year", "role", "year_month"]).reset_index(drop=True)


def _official_context(context: pd.DataFrame) -> pd.DataFrame:
    required = {"target", "forecast_kst_dtm", "actual", "prediction"}
    missing = required.difference(context.columns)
    if missing:
        raise ValueError(f"Context is missing columns: {sorted(missing)}")
    result = context.copy()
    result["forecast_kst_dtm"] = pd.to_datetime(result["forecast_kst_dtm"])
    result["year"] = result["forecast_kst_dtm"].dt.year.astype(int)
    result["year_month"] = result["forecast_kst_dtm"].dt.strftime("%Y-%m")
    if "capacity" not in result:
        result["capacity"] = result["target"].map(CAPACITY_KWH).astype(float)
    if "is_official" not in result:
        result["is_official"] = result["actual"] >= 0.10 * result["capacity"]
    result = result.loc[result["is_official"]].copy()
    result["signed_error_rate"] = (result["prediction"] - result["actual"]) / result["capacity"]
    result["absolute_error_rate"] = result["signed_error_rate"].abs()
    result["ficr_class"] = ficr_class(result["absolute_error_rate"].to_numpy(dtype=float))
    result["ficr_loss_value"] = result["actual"] * (4 - result["ficr_class"])
    return result


def _family_cohort_diagnostics(
    core: pd.DataFrame,
    official: pd.DataFrame,
) -> tuple[object, float, float]:
    if official.empty or core.empty:
        return None, float("nan"), float("nan")
    keys = ["target", "fold_id", "forecast_kst_dtm"]
    required = {*keys, "actual", "prediction", "family"}
    missing = required.difference(core.columns)
    if missing:
        raise ValueError(f"Core family predictions are missing columns: {sorted(missing)}")
    cohort_keys = official[keys + ["actual"]].drop_duplicates(keys)
    families = core.copy()
    families["forecast_kst_dtm"] = pd.to_datetime(families["forecast_kst_dtm"])
    families = families.merge(
        cohort_keys,
        on=keys,
        how="inner",
        suffixes=("_source", ""),
        validate="many_to_one",
    )
    if families.empty:
        return None, float("nan"), float("nan")
    if "actual_source" in families:
        delta = (families["actual_source"] - families["actual"]).abs().max()
        if pd.notna(delta) and float(delta) > 1e-9:
            raise ValueError("Core family actual values do not match the anchor cohort")
        families = families.drop(columns="actual_source")
    anchor_family = official[keys + ["actual", "prediction"]].copy()
    anchor_family["family"] = "ensemble_v3"
    families = pd.concat([families, anchor_family], ignore_index=True)
    scores: list[tuple[str, float, float]] = []
    for family, family_rows in families.groupby("family", sort=True):
        metrics = summarize_official_metrics(family_rows)
        scores.append((str(family), float(metrics["official_score"]), float(metrics["official_ficr"])))
    scores.sort(key=lambda value: (value[1], value[2], value[0]), reverse=True)

    family_capacity = families["target"].map(CAPACITY_KWH).astype(float)
    families["family_class"] = ficr_class(
        ((families["prediction"] - families["actual"]).abs() / family_capacity).to_numpy(dtype=float)
    )
    pivot = families.pivot_table(index=keys, columns="family", values="family_class", aggfunc="first")
    actual = cohort_keys.set_index(keys)["actual"].reindex(pivot.index)
    disagreement = pivot.nunique(axis=1, dropna=False).gt(1)
    denominator = float(actual.sum())
    weighted_disagreement = float(actual.loc[disagreement].sum() / denominator) if denominator else 0.0
    return scores[0][0], scores[0][1], weighted_disagreement


def summarize_peak_actionability(
    context: pd.DataFrame,
    core: pd.DataFrame,
    action_catalog: pd.DataFrame,
) -> pd.DataFrame:
    missing = set(ACTION_CATALOG_COLUMNS).difference(action_catalog.columns)
    if missing:
        raise ValueError(f"Action catalog is missing columns: {sorted(missing)}")
    official_context = _official_context(context)
    target_year_mass = official_context.groupby(["target", "year"], sort=True)["actual"].sum()
    rows: list[dict[str, object]] = []
    for action in action_catalog.loc[:, ACTION_CATALOG_COLUMNS].to_dict("records"):
        target = str(action["target"])
        year = int(action["year"])
        cohort = official_context.loc[
            official_context["target"].eq(target)
            & official_context["year_month"].eq(str(action["year_month"]))
        ].copy()
        denominator = float(target_year_mass.get((target, year), 0.0))
        actual_mass = float(cohort["actual"].sum())
        mass_share = actual_mass / denominator if denominator else 0.0
        high_wind = cohort.get("high_scada_wind", pd.Series(False, index=cohort.index)).fillna(False).astype(bool)
        loss = cohort["ficr_loss_value"] if "ficr_loss_value" in cohort else pd.Series(dtype=float)
        loss_denominator = float(loss.sum())
        winner, winner_score, disagreement = _family_cohort_diagnostics(core, cohort)
        rows.append(
            {
                **action,
                "official_rows": int(len(cohort)),
                "actual_mass": actual_mass,
                "target_year_actual_mass": denominator,
                "target_year_mass_share": mass_share,
                "mass_status": "eligible" if len(cohort) >= 100 and mass_share >= 0.01 else "insufficient_mass",
                "capacity_normalized_bias": float(cohort["signed_error_rate"].mean()) if len(cohort) else float("nan"),
                "over_actual_mass": float(cohort.loc[cohort["signed_error_rate"].gt(0), "actual"].sum()),
                "under_actual_mass": float(cohort.loc[cohort["signed_error_rate"].lt(0), "actual"].sum()),
                "ficr_loss_value": loss_denominator,
                "high_wind_actual_share": float(cohort.loc[high_wind, "actual"].sum() / actual_mass) if actual_mass else 0.0,
                "high_wind_ficr_loss_share": float(loss.loc[high_wind].sum() / loss_denominator) if loss_denominator else 0.0,
                "family_winner": winner,
                "family_winner_score": winner_score,
                "family_class_disagreement": disagreement,
            }
        )
    return pd.DataFrame(rows, columns=PEAK_ACTIONABILITY_COLUMNS)


def validate_v51_inference_features(features: Sequence[str]) -> None:
    try:
        validate_inference_columns(features)
    except ValueError as exc:
        raise ValueError(f"V5.1 inference feature contract failed: {exc}") from exc
    explicit = []
    for feature in features:
        normalized = str(feature).lower()
        if (
            "cohort" in normalized
            or "year_month" in normalized
            or re.search(r"20\d{2}[-_]?(?:0[1-9]|1[0-2])", normalized)
        ):
            explicit.append(str(feature))
    if explicit:
        raise ValueError(f"V5.1 inference schema contains explicit cohort features: {sorted(explicit)}")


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
    if not features:
        raise ValueError("No V5.1 inference-safe detector features are available")
    validate_v51_inference_features(features)
    return features


def stable_hash_selection(frame: pd.DataFrame, budget: float) -> pd.Series:
    if not 0.0 <= budget <= 1.0:
        raise ValueError("budget must be between zero and one")
    required = {"target", "forecast_kst_dtm"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Stable selection is missing keys: {sorted(missing)}")
    selected = pd.Series(False, index=frame.index, dtype=bool)
    if frame.empty or budget == 0.0:
        return selected
    take = min(len(frame), max(1, int(np.ceil(len(frame) * budget))))
    timestamps = pd.to_datetime(frame["forecast_kst_dtm"])
    hashes = pd.Series(
        [
            sha256(f"{target}|{timestamp.isoformat()}".encode("utf-8")).hexdigest()
            for target, timestamp in zip(frame["target"].astype(str), timestamps, strict=True)
        ],
        index=frame.index,
    )
    chosen = hashes.sort_values(kind="stable").index[:take]
    selected.loc[chosen] = True
    return selected


def inner_detector_scores(
    train: pd.DataFrame,
    features: Sequence[str],
) -> pd.Series | None:
    validate_v51_inference_features(features)
    required = {"forecast_kst_dtm", "scada_wind_speed", *features}
    missing = required.difference(train.columns)
    if missing:
        raise ValueError(f"Inner detector data is missing columns: {sorted(missing)}")
    timestamps = pd.to_datetime(train["forecast_kst_dtm"])
    dates = np.array(sorted(timestamps.dt.normalize().unique()))
    if len(dates) < 4:
        return None
    splitter = TimeSeriesSplit(n_splits=3)
    scores = pd.Series(np.nan, index=train.index, dtype=float)
    valid_folds = 0
    normalized_dates = timestamps.dt.normalize()
    for train_positions, valid_positions in splitter.split(dates):
        if len(valid_positions) < 30:
            return None
        inner_train = train.loc[normalized_dates.isin(dates[train_positions])].copy()
        inner_valid = train.loc[normalized_dates.isin(dates[valid_positions])].copy()
        threshold = float(inner_train["scada_wind_speed"].quantile(0.90))
        label = inner_train["scada_wind_speed"].ge(threshold)
        if label.nunique() < 2:
            return None
        detector = fit_operational_detector(inner_train, label, features)
        scores.loc[inner_valid.index] = detector.predict_probability(inner_valid)
        valid_folds += 1
    return scores if valid_folds >= 2 else None


def _score_selection(frame: pd.DataFrame, detector_score: pd.Series, budget: float) -> pd.Series:
    aligned = pd.Series(detector_score, index=frame.index, dtype=float)
    if aligned.isna().any():
        raise ValueError("Detector score contains missing values on the policy population")
    take = min(len(frame), max(1, int(np.ceil(len(frame) * budget)))) if len(frame) else 0
    stable_rank = stable_hash_selection(frame, 1.0)
    if not stable_rank.all():
        raise AssertionError("Full-budget stable selection must include every row")
    timestamps = pd.to_datetime(frame["forecast_kst_dtm"])
    tie_break = [
        sha256(f"{target}|{timestamp.isoformat()}".encode("utf-8")).hexdigest()
        for target, timestamp in zip(frame["target"].astype(str), timestamps, strict=True)
    ]
    ranking = pd.DataFrame(
        {"score": aligned, "tie_break": tie_break},
        index=frame.index,
    ).sort_values(["score", "tie_break"], ascending=[False, True], kind="stable")
    selected = pd.Series(False, index=frame.index, dtype=bool)
    selected.loc[ranking.index[:take]] = True
    return selected


def _apply_masked_correction(
    frame: pd.DataFrame,
    selected: pd.Series,
    delta_fraction: float,
) -> pd.DataFrame:
    result = frame.copy()
    aligned = pd.Series(selected, index=result.index).fillna(False).astype(bool)
    if result["target"].nunique() != 1:
        raise ValueError("Masked correction requires exactly one target")
    target = str(result["target"].iloc[0])
    capacity = float(CAPACITY_KWH[target])
    raw_delta = aligned.to_numpy(dtype=float) * float(delta_fraction) * capacity
    corrected, applied = apply_capped_correction(
        target,
        result["prediction"].to_numpy(dtype=float),
        raw_delta,
        abs(float(delta_fraction)),
    )
    result["base_prediction"] = result["prediction"]
    result["prediction"] = corrected
    result["applied_delta"] = applied
    return result


def _policy_metrics(
    frame: pd.DataFrame,
    selected: pd.Series,
    delta_fraction: float,
) -> tuple[pd.DataFrame, dict[str, float]]:
    before = summarize_official_metrics(frame)
    after = _apply_masked_correction(frame, selected, delta_fraction)
    after_metrics = summarize_official_metrics(after)
    return after, {
        "official_score_gain": float(after_metrics["official_score"] - before["official_score"]),
        "official_ficr_gain": float(after_metrics["official_ficr"] - before["official_ficr"]),
        "one_minus_nmae_delta": float(
            after_metrics["official_one_minus_nmae"] - before["official_one_minus_nmae"]
        ),
        "migration_net": float(reconcile_migration_delta(frame, after)),
    }


def _objective(metrics: dict[str, float], delta_fraction: float) -> tuple[float, float, float, float]:
    return (
        metrics["official_score_gain"],
        metrics["official_ficr_gain"],
        metrics["migration_net"],
        -abs(delta_fraction),
    )


def select_gated_policy(
    train: pd.DataFrame,
    detector_score: pd.Series,
) -> dict[str, object]:
    score = pd.Series(detector_score, index=train.index, dtype=float)
    usable = score.notna()
    policy_rows = train.loc[usable].copy()
    policy_scores = score.loc[usable]
    if policy_rows.empty:
        raise ValueError("No inner validation rows are available for policy selection")
    best: tuple[tuple[float, float, float, float], dict[str, object]] | None = None
    for budget in COVERAGE_BUDGETS:
        selected = _score_selection(policy_rows, policy_scores, budget)
        for delta_fraction in CORRECTION_GRID:
            _, metrics = _policy_metrics(policy_rows, selected, delta_fraction)
            key = _objective(metrics, delta_fraction)
            policy = {
                "coverage_budget": budget,
                "delta_fraction": delta_fraction,
                "selection_kind": "high_wind_detector",
                "inference_feature_names": tuple(train.attrs.get("inference_feature_names", ())),
            }
            if best is None or key > best[0]:
                best = (key, policy)
    if best is None:
        raise AssertionError("Frozen V5.1 policy grid is empty")
    return best[1]


def _select_global_policy(train: pd.DataFrame) -> dict[str, object]:
    selected = pd.Series(True, index=train.index, dtype=bool)
    best: tuple[tuple[float, float, float, float], float] | None = None
    for delta_fraction in CORRECTION_GRID:
        _, metrics = _policy_metrics(train, selected, delta_fraction)
        key = _objective(metrics, delta_fraction)
        if best is None or key > best[0]:
            best = (key, delta_fraction)
    if best is None:
        raise AssertionError("Frozen V5.1 global policy grid is empty")
    return {
        "coverage_budget": 1.0,
        "delta_fraction": best[1],
        "selection_kind": "global_constant",
        "inference_feature_names": (),
    }


def _action_guard(
    before: pd.DataFrame,
    after: pd.DataFrame,
    action_catalog: pd.DataFrame,
) -> tuple[int, float]:
    target = str(before["target"].iloc[0])
    timestamps = pd.to_datetime(before["forecast_kst_dtm"])
    year_month = timestamps.dt.strftime("%Y-%m")
    gains = []
    for cohort in action_catalog.loc[action_catalog["target"].eq(target)].to_dict("records"):
        mask = year_month.eq(str(cohort["year_month"]))
        if not mask.any():
            continue
        before_metrics = summarize_official_metrics(before.loc[mask])
        after_metrics = summarize_official_metrics(after.loc[mask])
        gains.append(float(after_metrics["official_score"] - before_metrics["official_score"]))
    return len(gains), min(gains) if gains else float("nan")


def _nested_record(
    valid: pd.DataFrame,
    action_catalog: pd.DataFrame,
    *,
    target: str,
    train_block: str,
    valid_block: str,
    evaluation_kind: str,
    policy: dict[str, object],
    selected: pd.Series,
    feature_columns: Sequence[str],
) -> dict[str, object]:
    delta_fraction = float(policy["delta_fraction"])
    after, metrics = _policy_metrics(valid, selected, delta_fraction)
    action_count, worst_action = _action_guard(valid, after, action_catalog)
    selected_rows = int(pd.Series(selected, index=valid.index).sum())
    return {
        "target": target,
        "train_block": train_block,
        "valid_block": valid_block,
        "evaluation_kind": evaluation_kind,
        "evaluable": True,
        "coverage_budget": float(policy["coverage_budget"]),
        "delta_fraction": delta_fraction,
        "selection_kind": str(policy["selection_kind"]),
        "feature_columns": "|".join(feature_columns),
        "official_rows": int(len(valid)),
        "selected_rows": selected_rows,
        "selected_coverage": selected_rows / len(valid) if len(valid) else 0.0,
        "correction_direction": "down" if delta_fraction < 0 else "up" if delta_fraction > 0 else "none",
        **metrics,
        "action_cohort_count": action_count,
        "worst_action_cohort_score_gain": worst_action,
        "not_evaluable_reason": "",
    }


def _not_evaluable_records(
    target: str,
    train_block: str,
    valid_block: str,
    reason: str,
    features: Sequence[str],
) -> list[dict[str, object]]:
    rows = []
    for kind in ("candidate", "global_constant", "random_budget", "no_correction"):
        rows.append(
            {
                "target": target,
                "train_block": train_block,
                "valid_block": valid_block,
                "evaluation_kind": kind,
                "evaluable": False,
                "coverage_budget": float("nan"),
                "delta_fraction": float("nan"),
                "selection_kind": kind,
                "feature_columns": "|".join(features),
                "official_rows": 0,
                "selected_rows": 0,
                "selected_coverage": float("nan"),
                "correction_direction": "not_evaluable",
                "official_score_gain": float("nan"),
                "official_ficr_gain": float("nan"),
                "one_minus_nmae_delta": float("nan"),
                "migration_net": float("nan"),
                "action_cohort_count": 0,
                "worst_action_cohort_score_gain": float("nan"),
                "not_evaluable_reason": reason,
            }
        )
    return rows


def evaluate_high_wind_nested(
    context: pd.DataFrame,
    action_catalog: pd.DataFrame,
) -> pd.DataFrame:
    required = {
        "target",
        "fold_id",
        "forecast_kst_dtm",
        "actual",
        "prediction",
        "scada_wind_speed",
    }
    missing = required.difference(context.columns)
    if missing:
        raise ValueError(f"Nested high-wind context is missing columns: {sorted(missing)}")
    working = context.copy()
    working["forecast_kst_dtm"] = pd.to_datetime(working["forecast_kst_dtm"])
    if "is_official" not in working:
        capacity = working["target"].map(CAPACITY_KWH).astype(float)
        working["is_official"] = working["actual"] >= 0.10 * capacity
    if "feature_ready" not in working:
        working["feature_ready"] = True
    working = working.loc[working["is_official"] & working["feature_ready"]].copy()
    features = _detector_features(working)
    rows: list[dict[str, object]] = []
    for target, target_rows in working.groupby("target", sort=True):
        for train_block, valid_block, train, valid in _forward_fold_splits(target_rows):
            train = train.copy()
            train.attrs["inference_feature_names"] = features
            inner_scores = inner_detector_scores(train, features)
            if inner_scores is None:
                rows.extend(
                    _not_evaluable_records(
                        str(target), train_block, valid_block, "inner_detector_not_evaluable", features
                    )
                )
                continue
            usable = inner_scores.notna()
            if not usable.any():
                rows.extend(
                    _not_evaluable_records(
                        str(target), train_block, valid_block, "inner_detector_has_no_scores", features
                    )
                )
                continue
            policy_train = train.loc[usable].copy()
            policy_train.attrs["inference_feature_names"] = features
            policy = select_gated_policy(policy_train, inner_scores.loc[usable])
            global_policy = _select_global_policy(policy_train)
            threshold = float(train["scada_wind_speed"].quantile(0.90))
            teacher_label = train["scada_wind_speed"].ge(threshold)
            if teacher_label.nunique() < 2:
                rows.extend(
                    _not_evaluable_records(
                        str(target), train_block, valid_block, "outer_teacher_has_one_class", features
                    )
                )
                continue
            detector = fit_operational_detector(train, teacher_label, features)
            valid_score = pd.Series(detector.predict_probability(valid), index=valid.index, dtype=float)
            candidate_selection = _score_selection(valid, valid_score, float(policy["coverage_budget"]))
            random_selection = stable_hash_selection(valid, float(policy["coverage_budget"]))
            all_selection = pd.Series(True, index=valid.index, dtype=bool)
            no_selection = pd.Series(False, index=valid.index, dtype=bool)
            rows.extend(
                [
                    _nested_record(
                        valid,
                        action_catalog,
                        target=str(target),
                        train_block=train_block,
                        valid_block=valid_block,
                        evaluation_kind="candidate",
                        policy=policy,
                        selected=candidate_selection,
                        feature_columns=features,
                    ),
                    _nested_record(
                        valid,
                        action_catalog,
                        target=str(target),
                        train_block=train_block,
                        valid_block=valid_block,
                        evaluation_kind="global_constant",
                        policy=global_policy,
                        selected=all_selection,
                        feature_columns=features,
                    ),
                    _nested_record(
                        valid,
                        action_catalog,
                        target=str(target),
                        train_block=train_block,
                        valid_block=valid_block,
                        evaluation_kind="random_budget",
                        policy={**policy, "selection_kind": "random_budget"},
                        selected=random_selection,
                        feature_columns=features,
                    ),
                    _nested_record(
                        valid,
                        action_catalog,
                        target=str(target),
                        train_block=train_block,
                        valid_block=valid_block,
                        evaluation_kind="no_correction",
                        policy={
                            "coverage_budget": 0.0,
                            "delta_fraction": 0.0,
                            "selection_kind": "no_correction",
                        },
                        selected=no_selection,
                        feature_columns=features,
                    ),
                ]
            )
    return pd.DataFrame(rows, columns=NESTED_POLICY_COLUMNS)
