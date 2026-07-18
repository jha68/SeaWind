from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import json
from pathlib import Path

import numpy as np
import pandas as pd

from metrics_gbdt_v5 import reconcile_migration_delta, summarize_official_metrics
from validation_gbdt_v2 import CAPACITY_KWH


G3_TARGET = "kpx_group_3"
OOF_KEYS = ("target", "fold_id", "forecast_kst_dtm")
FAMILY_SLOT_WEIGHTS = {"catboost": 0.60, "xgboost": 0.35, "lightgbm": 0.05}
FAMILY_SLOT_THRESHOLDS = {"catboost": 0.0003, "xgboost": 0.0003, "lightgbm": 0.0001}
FINAL_COMPOSITION_SCORE_MIN = 0.0003
HARD_COHORT_DELTA_MIN = -0.002
VOLUME_SHIFT_ABS_MAX = 0.05
HISTORY_BY_STAGE = {
    "F2": ("F1",),
    "F3": ("F1", "F2"),
    "FINAL": ("F1", "F2", "F3"),
}
TEST_KEYS = ("forecast_id", "forecast_kst_dtm", "target")


def _fold_label(values: pd.Series) -> pd.Series:
    return values.astype(str).str.extract(r"(F[123])$", expand=False)


def _normalized_timestamp(values: pd.Series) -> pd.Series:
    parsed = pd.to_datetime(values, errors="raise")
    if isinstance(parsed.dtype, pd.DatetimeTZDtype):
        parsed = parsed.dt.tz_convert("Asia/Seoul").dt.tz_localize(None)
    return parsed.astype("datetime64[us]")


def _canonical_oof(frame: pd.DataFrame, label: str, *, g3_only: bool) -> pd.DataFrame:
    if not isinstance(frame, pd.DataFrame):
        raise TypeError(f"{label} must be a DataFrame")
    result = frame.copy(deep=True)
    for canonical, stored in (("actual", "actual_kwh"), ("prediction", "prediction_kwh")):
        if canonical not in result and stored in result:
            result.rename(columns={stored: canonical}, inplace=True)
    required = {*OOF_KEYS, "actual", "prediction"}
    missing = required.difference(result.columns)
    if missing:
        raise ValueError(f"{label} is missing columns: {sorted(missing)}")
    result["target"] = result["target"].astype(str)
    if g3_only and set(result["target"]) != {G3_TARGET}:
        raise ValueError(f"{label} must contain G3 rows only")
    result["forecast_kst_dtm"] = _normalized_timestamp(result["forecast_kst_dtm"])
    if result.duplicated(list(OOF_KEYS)).any():
        raise ValueError(f"{label} contains duplicate OOF keys")
    for column in ("actual", "prediction"):
        result[column] = pd.to_numeric(result[column], errors="coerce")
        if not np.isfinite(result[column].to_numpy(dtype=float)).all():
            raise ValueError(f"{label} contains non-finite {column}")
    if "capacity" not in result:
        result["capacity"] = result["target"].map(CAPACITY_KWH)
    result["capacity"] = pd.to_numeric(result["capacity"], errors="coerce")
    if not np.isfinite(result["capacity"].to_numpy(dtype=float)).all():
        raise ValueError(f"{label} contains invalid capacity")
    return result


def aligned_predictions(
    candidate_oof: pd.DataFrame,
    anchor_oof: pd.DataFrame,
    ensemble_g3: pd.DataFrame,
) -> pd.DataFrame:
    candidate = _canonical_oof(candidate_oof, "candidate", g3_only=True)
    anchor = _canonical_oof(anchor_oof, "anchor", g3_only=True)
    ensemble = _canonical_oof(ensemble_g3, "ensemble", g3_only=True)
    for frame in (candidate, anchor, ensemble):
        frame.sort_values(list(OOF_KEYS), kind="stable", inplace=True)
        frame.reset_index(drop=True, inplace=True)
    if not candidate.loc[:, OOF_KEYS].equals(anchor.loc[:, OOF_KEYS]):
        raise ValueError("candidate and anchor OOF keys differ")
    if not candidate.loc[:, OOF_KEYS].equals(ensemble.loc[:, OOF_KEYS]):
        raise ValueError("family and ensemble OOF keys differ")
    for column in ("actual", "capacity"):
        reference = ensemble[column].to_numpy(dtype=float)
        if not np.array_equal(candidate[column].to_numpy(dtype=float), reference):
            raise ValueError(f"candidate and ensemble {column} values differ")
        if not np.array_equal(anchor[column].to_numpy(dtype=float), reference):
            raise ValueError(f"anchor and ensemble {column} values differ")
    return pd.DataFrame(
        {
            **{key: ensemble[key] for key in OOF_KEYS},
            "actual": ensemble["actual"],
            "capacity": ensemble["capacity"],
            "ensemble_prediction": ensemble["prediction"],
            "anchor_prediction": anchor["prediction"],
            "candidate_prediction": candidate["prediction"],
        }
    )


def replace_family_slots(
    ensemble_oof: pd.DataFrame,
    *,
    anchors: Mapping[str, pd.DataFrame],
    candidates: Mapping[str, pd.DataFrame],
    weights: Mapping[str, float] = FAMILY_SLOT_WEIGHTS,
) -> pd.DataFrame:
    if not candidates or set(candidates) != set(anchors):
        raise ValueError("anchors and candidates must contain the same families")
    unsupported = sorted(set(candidates).difference(FAMILY_SLOT_WEIGHTS))
    if unsupported:
        raise ValueError(f"unsupported family slots: {unsupported}")
    missing_weights = sorted(set(candidates).difference(weights))
    if missing_weights:
        raise ValueError(f"missing family weights: {missing_weights}")

    result = _canonical_oof(ensemble_oof, "ensemble", g3_only=False)
    g3_mask = result["target"].eq(G3_TARGET)
    if not g3_mask.any():
        raise ValueError("ensemble contains no G3 rows")
    ensemble_g3 = result.loc[g3_mask].copy()
    original_g3_index = ensemble_g3.index
    delta = np.zeros(len(ensemble_g3), dtype=float)
    for family in sorted(candidates):
        aligned = aligned_predictions(candidates[family], anchors[family], ensemble_g3)
        delta += float(weights[family]) * (
            aligned["candidate_prediction"].to_numpy(dtype=float)
            - aligned["anchor_prediction"].to_numpy(dtype=float)
        )
    capacity = ensemble_g3["capacity"].to_numpy(dtype=float)
    prediction = np.clip(
        ensemble_g3["prediction"].to_numpy(dtype=float) + delta,
        0.0,
        capacity,
    )
    result.loc[original_g3_index, "prediction"] = prediction
    if "residual" in result:
        result.loc[g3_mask, "residual"] = prediction - result.loc[g3_mask, "actual"].to_numpy(dtype=float)
    if "abs_error" in result:
        result.loc[g3_mask, "abs_error"] = np.abs(
            prediction - result.loc[g3_mask, "actual"].to_numpy(dtype=float)
        )
    if "error_rate" in result:
        result.loc[g3_mask, "error_rate"] = np.abs(
            prediction - result.loc[g3_mask, "actual"].to_numpy(dtype=float)
        ) / capacity
    return result


def _canonical_test(frame: pd.DataFrame, label: str) -> pd.DataFrame:
    if not isinstance(frame, pd.DataFrame):
        raise TypeError(f"{label} must be a DataFrame")
    result = frame.copy(deep=True)
    if "prediction" not in result and G3_TARGET in result:
        result["prediction"] = result[G3_TARGET]
        result["target"] = G3_TARGET
    required = {*TEST_KEYS, "prediction"}
    missing = required.difference(result.columns)
    if missing:
        raise ValueError(f"{label} is missing test columns: {sorted(missing)}")
    result = result.loc[result["target"].astype(str).eq(G3_TARGET)].copy()
    if result.empty:
        raise ValueError(f"{label} contains no G3 test rows")
    result["forecast_kst_dtm"] = _normalized_timestamp(result["forecast_kst_dtm"])
    result["prediction"] = pd.to_numeric(result["prediction"], errors="coerce")
    if (
        result.duplicated(list(TEST_KEYS)).any()
        or not np.isfinite(result["prediction"].to_numpy(dtype=float)).all()
    ):
        raise ValueError(f"{label} contains invalid test predictions")
    return result


def replace_test_family_slots(
    ensemble_test: pd.DataFrame,
    *,
    anchors: Mapping[str, pd.DataFrame],
    candidates: Mapping[str, pd.DataFrame],
    capacity: float = float(CAPACITY_KWH[G3_TARGET]),
    weights: Mapping[str, float] = FAMILY_SLOT_WEIGHTS,
) -> pd.DataFrame:
    if not candidates or set(candidates) != set(anchors):
        raise ValueError("test anchors and candidates must contain the same families")
    result = _canonical_test(ensemble_test, "ensemble test")
    result.sort_values(list(TEST_KEYS), kind="stable", inplace=True)
    result.reset_index(drop=True, inplace=True)
    delta = np.zeros(len(result), dtype=float)
    for family in sorted(candidates):
        if family not in weights:
            raise ValueError(f"missing test family weight for {family}")
        anchor = _canonical_test(anchors[family], f"{family} test anchor")
        candidate = _canonical_test(candidates[family], f"{family} test candidate")
        for frame in (anchor, candidate):
            frame.sort_values(list(TEST_KEYS), kind="stable", inplace=True)
            frame.reset_index(drop=True, inplace=True)
        if not anchor.loc[:, TEST_KEYS].equals(result.loc[:, TEST_KEYS]):
            raise ValueError(f"{family} test anchor keys differ")
        if not candidate.loc[:, TEST_KEYS].equals(result.loc[:, TEST_KEYS]):
            raise ValueError(f"{family} test candidate keys differ")
        delta += float(weights[family]) * (
            candidate["prediction"].to_numpy(dtype=float)
            - anchor["prediction"].to_numpy(dtype=float)
        )
    result["prediction"] = np.clip(
        result["prediction"].to_numpy(dtype=float) + delta,
        0.0,
        float(capacity),
    )
    return result


def _weighted_test_composition(
    ensemble_test: pd.DataFrame,
    family_anchor_test: Mapping[str, pd.DataFrame],
    family_candidate_test: Mapping[str, pd.DataFrame],
    weights: Mapping[str, float],
) -> pd.DataFrame:
    result = _canonical_test(ensemble_test, "ensemble test")
    result.sort_values(list(TEST_KEYS), kind="stable", inplace=True)
    result.reset_index(drop=True, inplace=True)
    components: dict[str, np.ndarray] = {}
    for family in ("catboost", "lightgbm"):
        candidate = _canonical_test(
            family_candidate_test[family], f"{family} test candidate"
        )
        candidate.sort_values(list(TEST_KEYS), kind="stable", inplace=True)
        candidate.reset_index(drop=True, inplace=True)
        if not candidate.loc[:, TEST_KEYS].equals(result.loc[:, TEST_KEYS]):
            raise ValueError(f"{family} weighted test keys differ")
        components[family] = candidate["prediction"].to_numpy(dtype=float)
    xgb = _canonical_test(family_anchor_test["xgboost"], "XGB test anchor")
    xgb.sort_values(list(TEST_KEYS), kind="stable", inplace=True)
    xgb.reset_index(drop=True, inplace=True)
    if not xgb.loc[:, TEST_KEYS].equals(result.loc[:, TEST_KEYS]):
        raise ValueError("XGB weighted test keys differ")
    components["xgboost"] = xgb["prediction"].to_numpy(dtype=float)
    result["prediction"] = np.clip(
        sum(
            float(weights[family]) * components[family]
            for family in ("catboost", "xgboost", "lightgbm")
        ),
        0.0,
        float(CAPACITY_KWH[G3_TARGET]),
    )
    return result


def assert_nested_anchor_parity(
    candidate_oof: pd.DataFrame,
    anchor_oof: pd.DataFrame,
    *,
    folds: Sequence[str],
) -> None:
    requested = tuple(str(fold) for fold in folds)
    if not requested or not set(requested).issubset({"F1", "F2", "F3"}):
        raise ValueError("folds must be a non-empty F1/F2/F3 sequence")
    candidate = _canonical_oof(candidate_oof, "candidate", g3_only=True)
    anchor = _canonical_oof(anchor_oof, "anchor", g3_only=True)
    candidate = candidate.loc[_fold_label(candidate["fold_id"]).isin(requested)].copy()
    anchor = anchor.loc[_fold_label(anchor["fold_id"]).isin(requested)].copy()
    candidate.sort_values(list(OOF_KEYS), kind="stable", inplace=True)
    anchor.sort_values(list(OOF_KEYS), kind="stable", inplace=True)
    candidate.reset_index(drop=True, inplace=True)
    anchor.reset_index(drop=True, inplace=True)
    if not candidate.loc[:, OOF_KEYS].equals(anchor.loc[:, OOF_KEYS]):
        raise ValueError("nested candidate and anchor keys differ")
    for column in ("actual", "capacity"):
        if not np.array_equal(
            candidate[column].to_numpy(dtype=float),
            anchor[column].to_numpy(dtype=float),
        ):
            raise ValueError(f"nested candidate and anchor {column} differ")


def branch_open_decision(
    fixed_slot_history: pd.DataFrame,
    *,
    evaluation_fold: str,
) -> bool:
    try:
        history_folds = HISTORY_BY_STAGE[str(evaluation_fold)]
    except KeyError as error:
        raise ValueError("evaluation_fold must be F2, F3, or FINAL") from error
    required = {"family", "fold_id", "official_score_delta"}
    missing = required.difference(fixed_slot_history.columns)
    if missing:
        raise ValueError(f"fixed-slot history is missing columns: {sorted(missing)}")
    history = fixed_slot_history.loc[
        fixed_slot_history["fold_id"].astype(str).isin(history_folds)
    ].copy()
    families = set(fixed_slot_history["family"].astype(str))
    if not families or set(history["family"].astype(str)) != families:
        return False
    values = pd.to_numeric(history["official_score_delta"], errors="coerce")
    return bool(np.isfinite(values.to_numpy(dtype=float)).all() and values.ge(0.0).all())


def fixed_slot_gate(family: str, official_score_delta: float) -> bool:
    try:
        threshold = FAMILY_SLOT_THRESHOLDS[str(family)]
    except KeyError as error:
        raise ValueError(f"unsupported family: {family}") from error
    value = float(official_score_delta)
    if not np.isfinite(value):
        raise ValueError("official_score_delta must be finite")
    return value >= threshold


def composition_gate(
    row: Mapping[str, object],
    *,
    score_min: float = FINAL_COMPOSITION_SCORE_MIN,
) -> str:
    required = (
        "portfolio_score_delta",
        "portfolio_ficr_delta",
        "f2_portfolio_score_delta",
        "f3_portfolio_score_delta",
        "worst_hard_cohort_delta",
        "prediction_volume_shift",
    )
    try:
        values = {key: float(row[key]) for key in required}
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("composition gate input is incomplete") from error
    if not np.isfinite([*values.values(), float(score_min)]).all():
        raise ValueError("composition gate values must be finite")
    if values["portfolio_score_delta"] < float(score_min):
        return "FAIL_POOLED_SCORE"
    if values["portfolio_ficr_delta"] < 0.0:
        return "FAIL_POOLED_FICR"
    if (
        values["f2_portfolio_score_delta"] < 0.0
        or values["f3_portfolio_score_delta"] < 0.0
    ):
        return "FAIL_CONFIRMATORY_DIRECTION"
    if values["worst_hard_cohort_delta"] < HARD_COHORT_DELTA_MIN:
        return "FAIL_HARD_COHORT"
    if abs(values["prediction_volume_shift"]) > VOLUME_SHIFT_ABS_MAX:
        return "FAIL_VOLUME_SHIFT"
    return "PASS"


def _subset_folds(frame: pd.DataFrame, folds: Sequence[str]) -> pd.DataFrame:
    requested = tuple(str(fold) for fold in folds)
    labels = _fold_label(frame["fold_id"])
    result = frame.loc[labels.isin(requested)].copy()
    if result.empty:
        raise ValueError(f"no OOF rows for folds {requested}")
    return result


def _metric_delta(candidate: pd.DataFrame, anchor: pd.DataFrame) -> dict[str, float | int]:
    candidate = _canonical_oof(candidate, "candidate metrics", g3_only=False)
    anchor = _canonical_oof(anchor, "anchor metrics", g3_only=False)
    for frame in (candidate, anchor):
        frame.sort_values(list(OOF_KEYS), kind="stable", inplace=True)
        frame.reset_index(drop=True, inplace=True)
    if not candidate.loc[:, OOF_KEYS].equals(anchor.loc[:, OOF_KEYS]):
        raise ValueError("candidate and anchor metric keys differ")
    if not np.array_equal(
        candidate["actual"].to_numpy(dtype=float),
        anchor["actual"].to_numpy(dtype=float),
    ):
        raise ValueError("candidate and anchor actual values differ")
    candidate_metrics = summarize_official_metrics(candidate)
    anchor_metrics = summarize_official_metrics(anchor)
    anchor_volume = float(anchor["prediction"].sum())
    if anchor_volume == 0.0:
        raise ValueError("anchor prediction volume is zero")
    return {
        "official_rows": int(candidate_metrics["official_eval_rows"]),
        "official_score": float(candidate_metrics["official_score"]),
        "official_score_anchor": float(anchor_metrics["official_score"]),
        "official_score_delta": float(
            candidate_metrics["official_score"] - anchor_metrics["official_score"]
        ),
        "one_minus_nmae": float(candidate_metrics["official_one_minus_nmae"]),
        "one_minus_nmae_delta": float(
            candidate_metrics["official_one_minus_nmae"]
            - anchor_metrics["official_one_minus_nmae"]
        ),
        "ficr": float(candidate_metrics["official_ficr"]),
        "ficr_delta": float(
            candidate_metrics["official_ficr"] - anchor_metrics["official_ficr"]
        ),
        "ficr_migration_delta": float(reconcile_migration_delta(anchor, candidate)),
        "prediction_volume_shift": float(
            candidate["prediction"].sum() / anchor_volume - 1.0
        ),
    }


def _pooled_delta(
    candidate: pd.DataFrame,
    anchor: pd.DataFrame,
    folds: Sequence[str],
) -> dict[str, float | int]:
    return _metric_delta(_subset_folds(candidate, folds), _subset_folds(anchor, folds))


def _g3_rows(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.loc[frame["target"].astype(str).eq(G3_TARGET)].copy()
    if result.empty:
        raise ValueError("OOF contains no G3 rows")
    return result


def _history_branch_open(
    single_slot_oof: Mapping[str, pd.DataFrame],
    ensemble_oof: pd.DataFrame,
    stage: str,
) -> bool:
    history = HISTORY_BY_STAGE[stage]
    for candidate in single_slot_oof.values():
        metrics = _pooled_delta(candidate, ensemble_oof, history)
        if float(metrics["official_score_delta"]) < 0.0:
            return False
    return True


def _weighted_family_composition(
    ensemble_oof: pd.DataFrame,
    family_anchor_oof: Mapping[str, pd.DataFrame],
    family_candidate_oof: Mapping[str, pd.DataFrame],
    weights: Mapping[str, float],
) -> pd.DataFrame:
    if set(family_anchor_oof) != set(FAMILY_SLOT_WEIGHTS):
        raise ValueError("weighted composition requires all frozen family anchors")
    if set(family_candidate_oof) != {"catboost", "lightgbm"}:
        raise ValueError("weighted composition requires Cat and LGB candidates")
    if set(weights) != set(FAMILY_SLOT_WEIGHTS):
        raise ValueError("weighted composition requires Cat, XGB, and LGB weights")
    if any(float(value) < 0.0 for value in weights.values()) or not np.isclose(
        sum(map(float, weights.values())), 1.0
    ):
        raise ValueError("family weights must be nonnegative and sum to one")
    ensemble = _canonical_oof(ensemble_oof, "ensemble", g3_only=False)
    g3 = _g3_rows(ensemble)
    components: dict[str, np.ndarray] = {}
    for family in ("catboost", "lightgbm"):
        aligned = aligned_predictions(
            family_candidate_oof[family], family_anchor_oof[family], g3
        )
        components[family] = aligned["candidate_prediction"].to_numpy(dtype=float)
    xgb = _canonical_oof(family_anchor_oof["xgboost"], "XGB anchor", g3_only=True)
    xgb.sort_values(list(OOF_KEYS), kind="stable", inplace=True)
    xgb.reset_index(drop=True, inplace=True)
    g3_sorted = g3.sort_values(list(OOF_KEYS), kind="stable").reset_index(drop=True)
    if not xgb.loc[:, OOF_KEYS].equals(g3_sorted.loc[:, OOF_KEYS]):
        raise ValueError("XGB and ensemble OOF keys differ")
    components["xgboost"] = xgb["prediction"].to_numpy(dtype=float)
    prediction = sum(
        float(weights[family]) * components[family]
        for family in ("catboost", "xgboost", "lightgbm")
    )
    prediction = np.clip(
        prediction, 0.0, g3_sorted["capacity"].to_numpy(dtype=float)
    )
    replacement = g3_sorted.loc[:, [*OOF_KEYS]].copy()
    replacement["prediction_weighted"] = prediction
    result = ensemble.merge(
        replacement,
        on=list(OOF_KEYS),
        how="left",
        sort=False,
        validate="one_to_one",
    )
    g3_mask = result["target"].eq(G3_TARGET)
    result.loc[g3_mask, "prediction"] = result.loc[
        g3_mask, "prediction_weighted"
    ].to_numpy(dtype=float)
    result.drop(columns="prediction_weighted", inplace=True)
    return result


def forward_nested_weights(
    ensemble_oof: pd.DataFrame,
    family_anchor_oof: Mapping[str, pd.DataFrame],
    family_candidate_oof: Mapping[str, pd.DataFrame],
    *,
    evaluation_stage: str,
    material_floor: float = FINAL_COMPOSITION_SCORE_MIN,
) -> dict[str, float] | None:
    try:
        history = HISTORY_BY_STAGE[str(evaluation_stage)]
    except KeyError as error:
        raise ValueError("evaluation_stage must be F2, F3, or FINAL") from error
    single = {
        family: replace_family_slots(
            ensemble_oof,
            anchors={family: family_anchor_oof[family]},
            candidates={family: family_candidate_oof[family]},
            weights=FAMILY_SLOT_WEIGHTS,
        )
        for family in ("catboost", "lightgbm")
    }
    if not _history_branch_open(single, ensemble_oof, str(evaluation_stage)):
        return None
    fixed = replace_family_slots(
        ensemble_oof,
        anchors={
            family: family_anchor_oof[family]
            for family in ("catboost", "lightgbm")
        },
        candidates={
            family: family_candidate_oof[family]
            for family in ("catboost", "lightgbm")
        },
        weights=FAMILY_SLOT_WEIGHTS,
    )
    fixed_metrics = _pooled_delta(fixed, ensemble_oof, history)
    if (
        float(fixed_metrics["official_score_delta"]) < float(material_floor)
        or float(fixed_metrics["ficr_delta"]) < 0.0
    ):
        return None

    rows: list[tuple[float, float, float, float, float, dict[str, float]]] = []
    for cat_weight in (0.55, 0.60, 0.65):
        for xgb_weight in (0.30, 0.35, 0.40):
            lgb_weight = 1.0 - cat_weight - xgb_weight
            if lgb_weight < -1e-12 or lgb_weight > 0.10 + 1e-12:
                continue
            weights = {
                "catboost": float(cat_weight),
                "xgboost": float(xgb_weight),
                "lightgbm": float(max(0.0, lgb_weight)),
            }
            candidate = _weighted_family_composition(
                ensemble_oof, family_anchor_oof, family_candidate_oof, weights
            )
            metrics = _pooled_delta(candidate, ensemble_oof, history)
            distance = sum(
                abs(weights[family] - FAMILY_SLOT_WEIGHTS[family])
                for family in FAMILY_SLOT_WEIGHTS
            )
            rows.append(
                (
                    float(metrics["official_score_delta"]),
                    float(metrics["ficr_delta"]),
                    -float(distance),
                    -cat_weight,
                    -xgb_weight,
                    weights,
                )
            )
    if not rows:
        return None
    return max(rows, key=lambda row: row[:-1])[-1]


def _nested_combination(
    ensemble_oof: pd.DataFrame,
    fixed_combination_oof: pd.DataFrame,
    *,
    f2_open: bool,
    f3_open: bool,
) -> pd.DataFrame:
    result = _canonical_oof(ensemble_oof, "ensemble", g3_only=False)
    fixed = _canonical_oof(fixed_combination_oof, "fixed combination", g3_only=False)
    for frame in (result, fixed):
        frame.sort_values(list(OOF_KEYS), kind="stable", inplace=True)
        frame.reset_index(drop=True, inplace=True)
    if not result.loc[:, OOF_KEYS].equals(fixed.loc[:, OOF_KEYS]):
        raise ValueError("nested combination and anchor keys differ")
    labels = _fold_label(result["fold_id"])
    apply_mask = labels.eq("F1")
    if f2_open:
        apply_mask |= labels.eq("F2")
    if f3_open:
        apply_mask |= labels.eq("F3")
    g3_mask = result["target"].eq(G3_TARGET)
    apply_mask &= g3_mask
    result.loc[apply_mask, "prediction"] = fixed.loc[apply_mask, "prediction"].to_numpy(
        dtype=float
    )
    return result


def _apply_stage_prediction(
    base_oof: pd.DataFrame,
    stage_oof: pd.DataFrame,
    stage: str,
) -> pd.DataFrame:
    result = _canonical_oof(base_oof, "stage base", g3_only=False)
    candidate = _canonical_oof(stage_oof, "stage candidate", g3_only=False)
    for frame in (result, candidate):
        frame.sort_values(list(OOF_KEYS), kind="stable", inplace=True)
        frame.reset_index(drop=True, inplace=True)
    if not result.loc[:, OOF_KEYS].equals(candidate.loc[:, OOF_KEYS]):
        raise ValueError("stage candidate and anchor keys differ")
    mask = result["target"].eq(G3_TARGET) & _fold_label(result["fold_id"]).eq(stage)
    result.loc[mask, "prediction"] = candidate.loc[mask, "prediction"].to_numpy(
        dtype=float
    )
    return result


def _hard_cohort_summary(
    candidate_g3: pd.DataFrame,
    anchor_g3: pd.DataFrame,
) -> tuple[bool, float, dict[str, float]]:
    from evaluate_g3_external_version_a import (
        CONFIRMATORY_HARD_COHORTS,
        hard_cohort_metrics,
    )

    tables = []
    for history, evaluation, stage in (
        (("F1",), ("F2",), "F2"),
        (("F1", "F2"), ("F3",), "F3"),
    ):
        tables.append(
            hard_cohort_metrics(
                candidate_g3,
                anchor_g3,
                history_folds=history,
                evaluation_folds=evaluation,
            ).assign(stage=stage)
        )
    hard = pd.concat(tables, ignore_index=True)
    confirmatory = hard.loc[hard["cohort_id"].isin(CONFIRMATORY_HARD_COHORTS)]
    evidence = confirmatory.groupby("cohort_id", sort=True)["row_count"].sum()
    complete = bool(
        set(evidence.index) == set(CONFIRMATORY_HARD_COHORTS)
        and evidence.gt(0).all()
    )
    finite = pd.to_numeric(
        confirmatory.loc[confirmatory["row_count"].gt(0), "official_score_delta"],
        errors="coerce",
    )
    finite = finite.loc[np.isfinite(finite)]
    worst = float(finite.min()) if complete and not finite.empty else float("nan")
    deltas: dict[str, float] = {}
    for cohort_id, part in hard.loc[hard["row_count"].gt(0)].groupby(
        "cohort_id", sort=True
    ):
        values = pd.to_numeric(part["official_score_delta"], errors="coerce")
        values = values.loc[np.isfinite(values)]
        deltas[f"hard_{cohort_id}_delta"] = (
            float(values.min()) if not values.empty else float("nan")
        )
    return complete, worst, deltas


def _distribution_rows(
    composition: str,
    candidate: pd.DataFrame,
    anchor: pd.DataFrame,
) -> list[dict[str, object]]:
    candidate = _g3_rows(_canonical_oof(candidate, composition, g3_only=False))
    anchor = _g3_rows(_canonical_oof(anchor, "distribution anchor", g3_only=False))
    for frame in (candidate, anchor):
        frame.sort_values(list(OOF_KEYS), kind="stable", inplace=True)
        frame.reset_index(drop=True, inplace=True)
    if not candidate.loc[:, OOF_KEYS].equals(anchor.loc[:, OOF_KEYS]):
        raise ValueError("distribution audit keys differ")
    candidate["fold"] = _fold_label(candidate["fold_id"])
    candidate["year_month"] = candidate["forecast_kst_dtm"].dt.strftime("%Y-%m")
    anchor["fold"] = _fold_label(anchor["fold_id"])
    anchor["year_month"] = anchor["forecast_kst_dtm"].dt.strftime("%Y-%m")
    rows: list[dict[str, object]] = []
    for (fold, year_month), part in candidate.groupby(
        ["fold", "year_month"], sort=True
    ):
        base = anchor.loc[
            anchor["fold"].eq(fold) & anchor["year_month"].eq(year_month)
        ]
        prediction = part["prediction"].to_numpy(dtype=float)
        capacity = part["capacity"].to_numpy(dtype=float)
        base_volume = float(base["prediction"].sum())
        rows.append(
            {
                "composition": composition,
                "split": "oof",
                "fold_id": fold,
                "year_month": year_month,
                "rows": int(len(part)),
                "prediction_volume": float(prediction.sum()),
                "anchor_prediction_volume": base_volume,
                "prediction_volume_shift": float(
                    prediction.sum() / base_volume - 1.0
                ),
                "predicted_cf_q50": float(np.quantile(prediction / capacity, 0.50)),
                "predicted_cf_q90": float(np.quantile(prediction / capacity, 0.90)),
                "predicted_cf_q99": float(np.quantile(prediction / capacity, 0.99)),
                "capacity_clipping_frequency": float(
                    np.mean((prediction == 0.0) | (prediction == capacity))
                ),
                "upper_tail_frequency": float(np.mean(prediction / capacity >= 0.90)),
            }
        )
    return rows


def _test_distribution_rows(
    composition: str,
    candidate_test: pd.DataFrame,
    anchor_test: pd.DataFrame,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    candidate = _canonical_test(candidate_test, f"{composition} test")
    anchor = _canonical_test(anchor_test, "test distribution anchor")
    for frame in (candidate, anchor):
        frame.sort_values(list(TEST_KEYS), kind="stable", inplace=True)
        frame.reset_index(drop=True, inplace=True)
    if not candidate.loc[:, TEST_KEYS].equals(anchor.loc[:, TEST_KEYS]):
        raise ValueError("test distribution keys differ")
    candidate["year_month"] = candidate["forecast_kst_dtm"].dt.strftime("%Y-%m")
    anchor["year_month"] = anchor["forecast_kst_dtm"].dt.strftime("%Y-%m")
    capacity = float(CAPACITY_KWH[G3_TARGET])
    rows: list[dict[str, object]] = []
    for year_month, part in candidate.groupby("year_month", sort=True):
        base = anchor.loc[anchor["year_month"].eq(year_month)]
        prediction = part["prediction"].to_numpy(dtype=float)
        base_prediction = base["prediction"].to_numpy(dtype=float)
        rows.append(
            {
                "composition": composition,
                "split": "test",
                "fold_id": "test",
                "year_month": year_month,
                "rows": int(len(part)),
                "prediction_volume": float(prediction.sum()),
                "anchor_prediction_volume": float(base_prediction.sum()),
                "prediction_volume_shift": float(
                    prediction.sum() / base_prediction.sum() - 1.0
                ),
                "predicted_cf_q50": float(np.quantile(prediction / capacity, 0.50)),
                "predicted_cf_q90": float(np.quantile(prediction / capacity, 0.90)),
                "predicted_cf_q99": float(np.quantile(prediction / capacity, 0.99)),
                "capacity_clipping_frequency": float(
                    np.mean((prediction == 0.0) | (prediction == capacity))
                ),
                "upper_tail_frequency": float(np.mean(prediction / capacity >= 0.90)),
            }
        )
    prediction = candidate["prediction"].to_numpy(dtype=float)
    base_prediction = anchor["prediction"].to_numpy(dtype=float)
    volume_shift = float(prediction.sum() / base_prediction.sum() - 1.0)
    upper_tail_shift = float(
        np.mean(prediction / capacity >= 0.90)
        - np.mean(base_prediction / capacity >= 0.90)
    )
    guard = bool(abs(volume_shift) <= 0.05 and abs(upper_tail_shift) <= 0.05)
    return rows, {
        "prediction_volume_shift": volume_shift,
        "upper_tail_frequency_shift": upper_tail_shift,
        "guard": "PASS" if guard else "FAIL_TEST_DISTRIBUTION",
    }


def evaluate_composition_phase(
    ensemble_oof: pd.DataFrame,
    family_anchor_oof: Mapping[str, pd.DataFrame],
    family_candidate_oof: Mapping[str, pd.DataFrame],
    *,
    output_root: Path,
    ensemble_test: pd.DataFrame | None = None,
    family_anchor_test: Mapping[str, pd.DataFrame] | None = None,
    family_candidate_test: Mapping[str, pd.DataFrame] | None = None,
) -> dict[str, Path]:
    if set(family_anchor_oof) != set(FAMILY_SLOT_WEIGHTS):
        raise ValueError("A4 requires frozen Cat, XGB, and LGB anchors")
    if set(family_candidate_oof) != {"catboost", "lightgbm"}:
        raise ValueError("A4 requires the eligible Cat diversity and LGB ENFO candidates")
    ensemble = _canonical_oof(ensemble_oof, "V3 ensemble", g3_only=False)
    g3_anchor = _g3_rows(ensemble)
    if "gfs_ldaps_physical_gap" not in g3_anchor:
        raise ValueError("A4 hard-cohort audit requires gfs_ldaps_physical_gap")

    single = {
        family: replace_family_slots(
            ensemble,
            anchors={family: family_anchor_oof[family]},
            candidates={family: family_candidate_oof[family]},
            weights=FAMILY_SLOT_WEIGHTS,
        )
        for family in ("lightgbm", "catboost")
    }
    fixed_both = replace_family_slots(
        ensemble,
        anchors={family: family_anchor_oof[family] for family in ("catboost", "lightgbm")},
        candidates={
            family: family_candidate_oof[family]
            for family in ("catboost", "lightgbm")
        },
        weights=FAMILY_SLOT_WEIGHTS,
    )
    f2_open = _history_branch_open(single, ensemble, "F2")
    f3_open = _history_branch_open(single, ensemble, "F3")
    final_open = _history_branch_open(single, ensemble, "FINAL")
    nested_both = _nested_combination(
        ensemble, fixed_both, f2_open=f2_open, f3_open=f3_open
    )
    weight_search = {
        stage: forward_nested_weights(
            ensemble,
            family_anchor_oof,
            family_candidate_oof,
            evaluation_stage=stage,
        )
        for stage in ("F2", "F3", "FINAL")
    }
    compositions = {
        "lgb_only": single["lightgbm"],
        "cat_only": single["catboost"],
        "cat_lgb": nested_both,
    }
    branch_state = {
        "lgb_only": (True, True, True),
        "cat_only": (True, True, True),
        "cat_lgb": (f2_open, f3_open, final_open),
    }
    if weight_search["F2"] is not None or weight_search["F3"] is not None:
        weighted_nested = ensemble.copy(deep=True)
        for stage in ("F2", "F3"):
            weights = weight_search[stage]
            if weights is None:
                continue
            stage_candidate = _weighted_family_composition(
                ensemble, family_anchor_oof, family_candidate_oof, weights
            )
            weighted_nested = _apply_stage_prediction(
                weighted_nested, stage_candidate, stage
            )
        compositions["cat_lgb_weighted"] = weighted_nested
        branch_state["cat_lgb_weighted"] = (
            weight_search["F2"] is not None,
            weight_search["F3"] is not None,
            weight_search["FINAL"] is not None,
        )
    rows: list[dict[str, object]] = []
    distribution_rows: list[dict[str, object]] = []
    artifact_root = Path(output_root) / "reports" / "artifacts"
    artifact_root.mkdir(parents=True, exist_ok=True)
    for composition, candidate in compositions.items():
        portfolio = _pooled_delta(candidate, ensemble, ("F2", "F3"))
        f2 = _pooled_delta(candidate, ensemble, ("F2",))
        f3 = _pooled_delta(candidate, ensemble, ("F3",))
        g3_candidate = _g3_rows(candidate)
        g3 = _pooled_delta(g3_candidate, g3_anchor, ("F2", "F3"))
        hard_complete, worst_hard, hard_deltas = _hard_cohort_summary(
            g3_candidate, g3_anchor
        )
        f2_branch, f3_branch, final_branch = branch_state[composition]
        score_min = (
            FAMILY_SLOT_THRESHOLDS["lightgbm"]
            if composition == "lgb_only"
            else FAMILY_SLOT_THRESHOLDS["catboost"]
            if composition == "cat_only"
            else FINAL_COMPOSITION_SCORE_MIN
        )
        gate_input = {
            "portfolio_score_delta": portfolio["official_score_delta"],
            "portfolio_ficr_delta": portfolio["ficr_delta"],
            "f2_portfolio_score_delta": f2["official_score_delta"],
            "f3_portfolio_score_delta": f3["official_score_delta"],
            "worst_hard_cohort_delta": worst_hard,
            "prediction_volume_shift": g3["prediction_volume_shift"],
        }
        gate = (
            composition_gate(gate_input, score_min=score_min)
            if hard_complete
            else "FAIL_HARD_COHORT_EVIDENCE"
        )
        if composition in {"cat_lgb", "cat_lgb_weighted"} and not final_branch:
            gate = "FAIL_FINAL_BRANCH_CLOSED"
        rows.append(
            {
                "composition": composition,
                "families": (
                    "lightgbm"
                    if composition == "lgb_only"
                    else "catboost"
                    if composition == "cat_only"
                    else (
                        "catboost|xgboost|lightgbm"
                        if composition == "cat_lgb_weighted"
                        else "catboost|lightgbm"
                    )
                ),
                "f2_branch_open": f2_branch,
                "f3_branch_open": f3_branch,
                "final_branch_open": final_branch,
                "portfolio_score": portfolio["official_score"],
                "portfolio_score_delta": portfolio["official_score_delta"],
                "portfolio_one_minus_nmae_delta": portfolio[
                    "one_minus_nmae_delta"
                ],
                "portfolio_ficr_delta": portfolio["ficr_delta"],
                "portfolio_ficr_migration_delta": portfolio[
                    "ficr_migration_delta"
                ],
                "g3_score_delta": g3["official_score_delta"],
                "g3_one_minus_nmae_delta": g3["one_minus_nmae_delta"],
                "g3_ficr_delta": g3["ficr_delta"],
                "f2_portfolio_score_delta": f2["official_score_delta"],
                "f3_portfolio_score_delta": f3["official_score_delta"],
                "hard_cohort_evidence_complete": hard_complete,
                "worst_hard_cohort_delta": worst_hard,
                "prediction_volume_shift": g3["prediction_volume_shift"],
                "gate": gate,
                **hard_deltas,
            }
        )
        distribution_rows.extend(_distribution_rows(composition, candidate, ensemble))
        stored = _g3_rows(candidate)
        stored.to_parquet(
            artifact_root / f"g3a_composition_{composition}_oof_predictions.parquet",
            index=False,
        )
    metrics = pd.DataFrame(rows)
    test_distribution: dict[str, dict[str, object]] = {}
    test_inputs = (ensemble_test, family_anchor_test, family_candidate_test)
    if any(value is not None for value in test_inputs):
        if not all(value is not None for value in test_inputs):
            raise ValueError("A4 test distribution requires all test prediction inputs")
        assert ensemble_test is not None
        assert family_anchor_test is not None
        assert family_candidate_test is not None
        if set(family_anchor_test) != set(FAMILY_SLOT_WEIGHTS):
            raise ValueError("A4 test anchors are incomplete")
        if set(family_candidate_test) != {"catboost", "lightgbm"}:
            raise ValueError("A4 test candidates are incomplete")
        base_test = _canonical_test(ensemble_test, "V3 ensemble test")
        single_test = {
            family: replace_test_family_slots(
                base_test,
                anchors={family: family_anchor_test[family]},
                candidates={family: family_candidate_test[family]},
            )
            for family in ("lightgbm", "catboost")
        }
        test_compositions = {
            "lgb_only": single_test["lightgbm"],
            "cat_only": single_test["catboost"],
            "cat_lgb": (
                replace_test_family_slots(
                    base_test,
                    anchors={
                        family: family_anchor_test[family]
                        for family in ("catboost", "lightgbm")
                    },
                    candidates={
                        family: family_candidate_test[family]
                        for family in ("catboost", "lightgbm")
                    },
                )
                if final_open
                else base_test.copy(deep=True)
            ),
        }
        if "cat_lgb_weighted" in compositions:
            final_weights = weight_search["FINAL"]
            test_compositions["cat_lgb_weighted"] = (
                _weighted_test_composition(
                    base_test,
                    family_anchor_test,
                    family_candidate_test,
                    final_weights,
                )
                if final_weights is not None
                else base_test.copy(deep=True)
            )
        for composition, test_candidate in test_compositions.items():
            test_rows, audit = _test_distribution_rows(
                composition, test_candidate, base_test
            )
            distribution_rows.extend(test_rows)
            test_distribution[composition] = audit
            test_candidate.to_parquet(
                artifact_root
                / f"g3a_composition_{composition}_test_predictions.parquet",
                index=False,
            )
        metrics["test_prediction_volume_shift"] = metrics["composition"].map(
            {
                key: float(value["prediction_volume_shift"])
                for key, value in test_distribution.items()
            }
        )
        metrics["test_upper_tail_frequency_shift"] = metrics["composition"].map(
            {
                key: float(value["upper_tail_frequency_shift"])
                for key, value in test_distribution.items()
            }
        )
        metrics["test_distribution_guard"] = metrics["composition"].map(
            {key: str(value["guard"]) for key, value in test_distribution.items()}
        )
        failed_test = metrics["test_distribution_guard"].ne("PASS")
        metrics.loc[failed_test & metrics["gate"].eq("PASS"), "gate"] = (
            "FAIL_TEST_DISTRIBUTION"
        )
    passing = metrics.loc[metrics["gate"].eq("PASS")].copy()
    if passing.empty:
        selected = ""
        final_decision = "NO_PROMOTION"
    else:
        passing.sort_values(
            ["portfolio_score_delta", "portfolio_ficr_delta", "composition"],
            ascending=[False, False, True],
            kind="stable",
            inplace=True,
        )
        selected = str(passing.iloc[0]["composition"])
        final_decision = "PROMOTE_LOCAL_ONLY"
    analysis_root = Path(output_root) / "reports" / "analysis_runs"
    analysis_root.mkdir(parents=True, exist_ok=True)
    paths = {
        "composition_metrics": analysis_root
        / "gbdt_g3_version_a_composition_metrics.csv",
        "distribution_audit": analysis_root
        / "gbdt_g3_version_a_distribution_audit.csv",
        "decision": analysis_root / "gbdt_g3_version_a_decision.json",
    }
    metrics.to_csv(paths["composition_metrics"], index=False, lineterminator="\n")
    pd.DataFrame(distribution_rows).to_csv(
        paths["distribution_audit"], index=False, lineterminator="\n"
    )
    decision = {
        "version": "gbdt_g3_version_a_a4_decision_v1",
        "status": "A4_COMPLETE",
        "final_decision": final_decision,
        "selected_composition": selected,
        "eligible_candidates": passing["composition"].astype(str).tolist(),
        "branch_opening": {
            "cat_lgb": {
                "F2": bool(f2_open),
                "F3": bool(f3_open),
                "FINAL": bool(final_open),
            }
        },
        "weight_search": {
            stage: (
                {family: float(value) for family, value in weights.items()}
                if weights is not None
                else None
            )
            for stage, weights in weight_search.items()
        },
        "test_distribution": test_distribution,
        "submission_authorized": False,
        "submission_block_reason": "BLOCKED_PROVENANCE",
    }
    paths["decision"].write_text(
        json.dumps(decision, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return paths


def _read_frame(path: Path) -> pd.DataFrame:
    path = Path(path)
    if path.suffix.lower() in {".parquet", ".pq"}:
        return pd.read_parquet(path)
    return pd.read_csv(path)


def _attach_native_gap(
    ensemble_oof: pd.DataFrame, native_gap_rows: pd.DataFrame
) -> pd.DataFrame:
    from evaluate_g3_external_version_a import attach_native_gap

    ensemble = _canonical_oof(ensemble_oof, "V3 ensemble", g3_only=False)
    g3 = attach_native_gap(_g3_rows(ensemble), native_gap_rows)
    gap = g3.loc[:, [*OOF_KEYS, "gfs_ldaps_physical_gap"]].copy()
    result = ensemble.drop(columns="gfs_ldaps_physical_gap", errors="ignore").merge(
        gap,
        on=list(OOF_KEYS),
        how="left",
        sort=False,
        validate="one_to_one",
    )
    if result.loc[
        result["target"].eq(G3_TARGET), "gfs_ldaps_physical_gap"
    ].isna().any():
        raise ValueError("native-gap audit does not cover all G3 OOF rows")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Compose G3 Version A family slots")
    parser.add_argument(
        "--ensemble-oof",
        type=Path,
        default=Path("open/gbdt_weighted_ensemble_v3_models/oof_predictions.csv"),
    )
    parser.add_argument(
        "--lgb-anchor-oof",
        type=Path,
        default=Path(
            "open/lgb_spatial_l1_mixed_a225_b025_v3_models/oof_predictions.csv"
        ),
    )
    parser.add_argument(
        "--cat-anchor-oof",
        type=Path,
        default=Path("open/cat_g3_genw_a275_v3_models/oof_predictions.csv"),
    )
    parser.add_argument(
        "--xgb-anchor-oof",
        type=Path,
        default=Path("open/xgb_g3_genw_a275_v3_models/oof_predictions.csv"),
    )
    parser.add_argument(
        "--lgb-candidate-oof",
        type=Path,
        default=Path(
            "reports/artifacts/g3a_lgb_both_ecmwf_enfo/oof_predictions.parquet"
        ),
    )
    parser.add_argument(
        "--cat-candidate-oof",
        type=Path,
        default=Path("reports/artifacts/g3a_cat_diversity/oof_predictions.parquet"),
    )
    parser.add_argument(
        "--native-gap",
        type=Path,
        default=Path("reports/analysis_runs/gbdt_v7_physical_gap_audit.csv"),
    )
    parser.add_argument(
        "--ensemble-test",
        type=Path,
        default=Path("open/gbdt_weighted_ensemble_v3_submit.csv"),
    )
    parser.add_argument(
        "--lgb-anchor-test",
        type=Path,
        default=Path("open/lgb_spatial_l1_mixed_a225_b025_v3_submit.csv"),
    )
    parser.add_argument(
        "--cat-anchor-test",
        type=Path,
        default=Path("open/cat_g3_genw_a275_v3_models/test_predictions.csv"),
    )
    parser.add_argument(
        "--xgb-anchor-test",
        type=Path,
        default=Path("open/xgb_g3_genw_a275_v3_models/test_predictions.csv"),
    )
    parser.add_argument(
        "--lgb-candidate-test",
        type=Path,
        default=Path(
            "reports/artifacts/g3a_lgb_both_ecmwf_enfo/test_predictions.parquet"
        ),
    )
    parser.add_argument(
        "--cat-candidate-test",
        type=Path,
        default=Path("reports/artifacts/g3a_cat_diversity/test_predictions.parquet"),
    )
    parser.add_argument("--skip-test-audit", action="store_true")
    parser.add_argument("--output-root", type=Path, default=Path("."))
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    ensemble = _attach_native_gap(
        _read_frame(args.ensemble_oof), _read_frame(args.native_gap)
    )
    family_anchors = {
        "lightgbm": _g3_rows(_read_frame(args.lgb_anchor_oof)),
        "catboost": _g3_rows(_read_frame(args.cat_anchor_oof)),
        "xgboost": _g3_rows(_read_frame(args.xgb_anchor_oof)),
    }
    family_candidates = {
        "lightgbm": _g3_rows(_read_frame(args.lgb_candidate_oof)),
        "catboost": _g3_rows(_read_frame(args.cat_candidate_oof)),
    }
    if args.skip_test_audit:
        ensemble_test = None
        family_anchor_test = None
        family_candidate_test = None
    else:
        ensemble_test = _read_frame(args.ensemble_test)
        family_anchor_test = {
            "lightgbm": _read_frame(args.lgb_anchor_test),
            "catboost": _read_frame(args.cat_anchor_test),
            "xgboost": _read_frame(args.xgb_anchor_test),
        }
        family_candidate_test = {
            "lightgbm": _read_frame(args.lgb_candidate_test),
            "catboost": _read_frame(args.cat_candidate_test),
        }
    paths = evaluate_composition_phase(
        ensemble,
        family_anchors,
        family_candidates,
        output_root=args.output_root,
        ensemble_test=ensemble_test,
        family_anchor_test=family_anchor_test,
        family_candidate_test=family_candidate_test,
    )
    print(json.dumps({key: str(path) for key, path in paths.items()}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
