"""Forward-nested, official-score evaluation for the frozen V7 router.

The module is deliberately prediction-only: it evaluates already-produced OOF
rows and never uses labels to choose a route for the same evaluation fold.
"""

from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from metrics_gbdt_v5 import ficr_class, summarize_official_metrics


SAFETY_ONLY = "SAFETY_ONLY"
INDEPENDENT_CONSENSUS_UNAVAILABLE = "INDEPENDENT_CONSENSUS_UNAVAILABLE"
PROMOTION_EVIDENCE_READY = "PROMOTION_EVIDENCE_READY"
CONFIRMATORY_FOLDS = ("F2", "F3")
KEY_CANDIDATES = ("ID", "target", "fold", "year_month")
NATURAL_SCORE_FILE = (
    "reports/analysis_runs/gbdt_v7_natural_fallback_evaluation.csv"
)
SYNTHETIC_SCORE_FILE = (
    "reports/analysis_runs/gbdt_v7_synthetic_fallback_evaluation.csv"
)
ARBITRATION_AUDIT_FILE = (
    "reports/analysis_runs/gbdt_v7_arbitration_row_audit.parquet"
)
DECISION_FILE = (
    "reports/analysis_runs/gbdt_v7_forward_nested_decisions.json"
)
ARTIFACT_MANIFEST_FILE = "configs/gbdt_v7_artifact_manifest.json"
PHASE0_REPORT_FILE = "reports/gbdt_v7_phase0_report_ko.md"
PHASE1_REPORT_FILE = "reports/gbdt_v7_phase1_report_ko.md"
PHASE2_4_REPORT_FILE = "reports/gbdt_v7_phase2_4_report_ko.md"
PHASE0_REVIEW_FILE = "reports/analysis_runs/gbdt_v7_phase0_review.json"
PHASE1_REVIEW_FILE = "reports/analysis_runs/gbdt_v7_phase1_review.json"
ROUTING_REVIEW_FILE = "reports/analysis_runs/gbdt_v7_routing_review.json"
SUBMISSION_BLOCK = {
    "eligible": False,
    "reason": "BLOCKED_PROVENANCE_OR_NO_PROMOTED_BRANCH",
    "path": None,
}

_MANIFEST_ARTIFACTS = {
    "phase0a": {
        "source_quality_contract": (
            "configs/gbdt_v7_source_quality_contract.json",
            "gbdt_v7_source_quality_contract_v1",
        ),
        "source_selection": (
            "reports/analysis_runs/gbdt_v7_external_source_selection.csv",
            "gbdt_v7_external_source_selection_v1",
        ),
    },
    "phase0b": {
        "phase0_decision": (
            "reports/analysis_runs/gbdt_v7_phase0_decision.json",
            "gbdt_v7_phase0_decision_v1",
        )
    },
    "phase1": {
        "expert_catalog": (
            "configs/gbdt_v7_expert_catalog.json",
            "gbdt_v7_expert_catalog_v1",
        ),
        "feature_lineage": (
            "reports/analysis_runs/gbdt_v7_feature_lineage_manifest.csv",
            "gbdt_v7_feature_lineage_manifest_v1",
        ),
    },
    "phase2": {
        "natural_fallback": (
            NATURAL_SCORE_FILE,
            "gbdt_v7_natural_fallback_evaluation_v1",
        ),
        "synthetic_fallback": (
            SYNTHETIC_SCORE_FILE,
            "gbdt_v7_synthetic_fallback_evaluation_v1",
        ),
    },
    "phase3": {
        "routing_catalog": (
            "configs/gbdt_v7_routing_catalog.json",
            "gbdt_v7_routing_catalog_v1",
        ),
        "arbitration_audit": (
            ARBITRATION_AUDIT_FILE,
            "gbdt_v7_arbitration_row_audit_v1",
        ),
    },
    "phase4": {
        "forward_decision": (
            DECISION_FILE,
            "gbdt_v7_forward_nested_decision_v1",
        )
    },
}


def _required_frame(frame: pd.DataFrame, label: str) -> pd.DataFrame:
    if not isinstance(frame, pd.DataFrame):
        raise TypeError(f"{label} must be a DataFrame")
    required = {"ID", "target", "fold", "actual", "prediction", "capacity"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{label} is missing columns: {sorted(missing)}")
    result = frame.copy(deep=True)
    for column in ("actual", "prediction", "capacity"):
        values = pd.to_numeric(result[column], errors="coerce").to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"{label} contains non-finite {column}")
        result[column] = values
    if (result["capacity"] <= 0.0).any():
        raise ValueError(f"{label} capacity must be positive")
    key_columns = [column for column in KEY_CANDIDATES if column in result.columns]
    if result.duplicated(key_columns).any():
        raise ValueError(f"{label} contains duplicate evaluation keys")
    return result


def _evaluation_rows(
    frame: pd.DataFrame, folds: Sequence[str], label: str
) -> pd.DataFrame:
    result = _required_frame(frame, label)
    requested = tuple(str(fold) for fold in folds)
    if not requested or len(requested) != len(set(requested)):
        raise ValueError("folds must be a non-empty unique sequence")
    result = result.loc[result["fold"].astype(str).isin(requested)].copy()
    observed = set(result["fold"].astype(str))
    missing = sorted(set(requested).difference(observed))
    if missing:
        raise ValueError(f"{label} is missing folds: {missing}")
    key_columns = [column for column in KEY_CANDIDATES if column in result.columns]
    result.sort_values(key_columns, kind="stable", inplace=True)
    result.reset_index(drop=True, inplace=True)
    return result


def _common_keys(candidate: pd.DataFrame, anchor: pd.DataFrame) -> list[str]:
    keys = [column for column in KEY_CANDIDATES if column in candidate and column in anchor]
    if "ID" not in keys or "target" not in keys or "fold" not in keys:
        raise ValueError("candidate and anchor require ID, target, and fold keys")
    return keys


def assert_same_evaluation_keys(
    candidate: pd.DataFrame,
    anchor: pd.DataFrame,
    folds: Sequence[str],
) -> None:
    """Require exact confirmatory populations, actuals, and capacities."""

    candidate_rows = _evaluation_rows(candidate, folds, "candidate")
    anchor_rows = _evaluation_rows(anchor, folds, "anchor")
    keys = _common_keys(candidate_rows, anchor_rows)
    candidate_rows.sort_values(keys, kind="stable", inplace=True)
    anchor_rows.sort_values(keys, kind="stable", inplace=True)
    candidate_rows.reset_index(drop=True, inplace=True)
    anchor_rows.reset_index(drop=True, inplace=True)
    for column in keys:
        if not candidate_rows[column].equals(anchor_rows[column]):
            raise ValueError(f"candidate {column} evaluation keys differ from anchor")
    for column in ("actual", "capacity"):
        if not np.array_equal(
            candidate_rows[column].to_numpy(dtype=float),
            anchor_rows[column].to_numpy(dtype=float),
        ):
            raise ValueError(f"candidate {column} values differ from anchor")


def _rows_on_keys(frame: pd.DataFrame, keys: pd.DataFrame) -> pd.DataFrame:
    source = _required_frame(frame, "metric frame")
    if not isinstance(keys, pd.DataFrame):
        raise TypeError("keys must be a DataFrame")
    key_columns = [column for column in KEY_CANDIDATES if column in source and column in keys]
    if "ID" not in key_columns or "target" not in key_columns:
        raise ValueError("metric keys require ID and target")
    requested = keys.loc[:, key_columns].copy()
    if requested.duplicated(key_columns).any():
        raise ValueError("metric keys contain duplicates")
    selected = requested.merge(
        source,
        on=key_columns,
        how="left",
        sort=False,
        validate="one_to_one",
    )
    if selected["prediction"].isna().any():
        raise ValueError("metric frame does not cover every requested key")
    return selected


def official_metrics_on_keys(frame: pd.DataFrame, keys: pd.DataFrame) -> dict[str, float]:
    selected = _rows_on_keys(frame, keys)
    official = selected.loc[
        selected["actual"] >= 0.10 * selected["capacity"]
    ].copy()
    metrics = summarize_official_metrics(selected)
    absolute_error_rate = (
        (official["prediction"] - official["actual"]).abs()
        / official["capacity"]
    )
    classes = ficr_class(absolute_error_rate.to_numpy(dtype=float))
    return {
        "row_count": int(metrics["official_eval_rows"]),
        "eligible_actual": float(official["actual"].sum()),
        "nmae": float(metrics["official_nmae"]),
        "one_minus_nmae": float(metrics["official_one_minus_nmae"]),
        "ficr": float(metrics["official_ficr"]),
        "official_score": float(metrics["official_score"]),
        "absolute_error_rate_sum": float(absolute_error_rate.sum()),
        "settlement_value": float((official["actual"] * classes).sum()),
    }


def passes_materiality_threshold(
    official_delta: float, ficr_delta: float
) -> bool:
    values = np.asarray([official_delta, ficr_delta], dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("materiality metrics must be finite")
    return bool(values[0] >= 0.0003 or values[1] >= 0.0006)


def pooled_confirmatory_delta(
    candidate: pd.DataFrame,
    anchor: pd.DataFrame,
    folds: Sequence[str] = CONFIRMATORY_FOLDS,
) -> dict[str, Any]:
    requested = tuple(str(fold) for fold in folds)
    assert_same_evaluation_keys(candidate, anchor, requested)
    candidate_rows = _evaluation_rows(candidate, requested, "candidate")
    anchor_rows = _evaluation_rows(anchor, requested, "anchor")
    keys = anchor_rows.loc[:, _common_keys(candidate_rows, anchor_rows)]
    candidate_metrics = official_metrics_on_keys(candidate_rows, keys)
    anchor_metrics = official_metrics_on_keys(anchor_rows, keys)
    result: dict[str, Any] = {
        "evaluation_folds": list(requested),
        "official_delta": (
            candidate_metrics["official_score"] - anchor_metrics["official_score"]
        ),
        "ficr_delta": candidate_metrics["ficr"] - anchor_metrics["ficr"],
        "one_minus_nmae_delta": (
            candidate_metrics["one_minus_nmae"]
            - anchor_metrics["one_minus_nmae"]
        ),
        "candidate_metrics": candidate_metrics,
        "anchor_metrics": anchor_metrics,
    }
    result["passes_pooled_threshold"] = passes_materiality_threshold(
        result["official_delta"], result["ficr_delta"]
    )
    return result


def actual_weighted_ficr_migration(
    before: pd.DataFrame, after: pd.DataFrame
) -> pd.DataFrame:
    before_rows = _required_frame(before, "before")
    after_rows = _required_frame(after, "after")
    folds = tuple(sorted(set(before_rows["fold"].astype(str))))
    assert_same_evaluation_keys(after_rows, before_rows, folds)
    keys = _common_keys(after_rows, before_rows)
    before_rows.sort_values(keys, kind="stable", inplace=True)
    after_rows.sort_values(keys, kind="stable", inplace=True)
    before_rows.reset_index(drop=True, inplace=True)
    after_rows.reset_index(drop=True, inplace=True)
    official_mask = before_rows["actual"] >= 0.10 * before_rows["capacity"]
    working = pd.DataFrame(
        {
            "actual": before_rows.loc[official_mask, "actual"].to_numpy(dtype=float),
            "before_rate": (
                np.abs(
                    before_rows.loc[official_mask, "prediction"].to_numpy(dtype=float)
                    - before_rows.loc[official_mask, "actual"].to_numpy(dtype=float)
                )
                / before_rows.loc[official_mask, "capacity"].to_numpy(dtype=float)
            ),
            "after_rate": (
                np.abs(
                    after_rows.loc[official_mask, "prediction"].to_numpy(dtype=float)
                    - after_rows.loc[official_mask, "actual"].to_numpy(dtype=float)
                )
                / after_rows.loc[official_mask, "capacity"].to_numpy(dtype=float)
            ),
        }
    )
    columns = (
        "before_class",
        "after_class",
        "row_count",
        "actual_mass",
        "actual_weight",
        "settlement_delta",
    )
    if working.empty:
        return pd.DataFrame(columns=columns)
    working["before_class"] = ficr_class(working["before_rate"].to_numpy())
    working["after_class"] = ficr_class(working["after_rate"].to_numpy())
    total_actual = float(working["actual"].sum())
    grouped = (
        working.groupby(["before_class", "after_class"], as_index=False, sort=True)
        .agg(row_count=("actual", "size"), actual_mass=("actual", "sum"))
    )
    grouped["actual_weight"] = grouped["actual_mass"] / total_actual
    grouped["settlement_delta"] = (
        grouped["actual_mass"]
        * (grouped["after_class"] - grouped["before_class"])
        / (4.0 * total_actual)
    )
    return grouped.loc[:, list(columns)]


def prediction_volume_delta(candidate: pd.DataFrame, anchor: pd.DataFrame) -> float:
    candidate_rows = _required_frame(candidate, "candidate")
    anchor_rows = _required_frame(anchor, "anchor")
    folds = tuple(sorted(set(anchor_rows["fold"].astype(str))))
    assert_same_evaluation_keys(candidate_rows, anchor_rows, folds)
    anchor_volume = float(anchor_rows["prediction"].sum())
    if anchor_volume == 0.0:
        raise ValueError("anchor prediction volume is zero")
    return abs(float(candidate_rows["prediction"].sum()) / anchor_volume - 1.0)


def hard_cohort_guard(candidate: pd.DataFrame, anchor: pd.DataFrame) -> dict[str, float]:
    candidate_rows = _required_frame(candidate, "candidate")
    anchor_rows = _required_frame(anchor, "anchor")
    folds = tuple(sorted(set(anchor_rows["fold"].astype(str))))
    assert_same_evaluation_keys(candidate_rows, anchor_rows, folds)
    target_deltas: list[float] = []
    for target in sorted(set(anchor_rows["target"].astype(str))):
        anchor_target = anchor_rows.loc[anchor_rows["target"].astype(str).eq(target)]
        candidate_target = candidate_rows.loc[
            candidate_rows["target"].astype(str).eq(target)
        ]
        target_keys = [column for column in KEY_CANDIDATES if column in anchor_target]
        anchor_metric = official_metrics_on_keys(
            anchor_target, anchor_target[target_keys]
        )
        candidate_metric = official_metrics_on_keys(
            candidate_target, anchor_target[target_keys]
        )
        target_deltas.append(
            candidate_metric["official_score"] - anchor_metric["official_score"]
        )
    hard_column = next(
        (
            column
            for column in ("is_hard_cohort", "hard_cohort")
            if column in candidate and column in anchor
        ),
        None,
    )
    hard_ficr_delta = float("nan")
    hard_evidence_ready = False
    if hard_column is not None:
        candidate_mask = candidate[hard_column].map(
            lambda value: isinstance(value, (bool, np.bool_))
        )
        anchor_mask = anchor[hard_column].map(
            lambda value: isinstance(value, (bool, np.bool_))
        )
        if not candidate_mask.all() or not anchor_mask.all():
            raise TypeError(f"{hard_column} must be boolean")
        keys = _common_keys(candidate_rows, anchor_rows)
        candidate_flags = candidate.loc[:, [*keys, hard_column]].sort_values(
            keys, kind="stable"
        )
        anchor_flags = anchor.loc[:, [*keys, hard_column]].sort_values(
            keys, kind="stable"
        )
        if not candidate_flags[hard_column].reset_index(drop=True).equals(
            anchor_flags[hard_column].reset_index(drop=True)
        ):
            raise ValueError("candidate hard-cohort flags differ from frozen anchor")
        hard_keys = candidate.loc[
            candidate[hard_column],
            [column for column in KEY_CANDIDATES if column in candidate],
        ]
        if not hard_keys.empty:
            candidate_metric = official_metrics_on_keys(candidate, hard_keys)
            anchor_metric = official_metrics_on_keys(anchor, hard_keys)
            hard_ficr_delta = candidate_metric["ficr"] - anchor_metric["ficr"]
            hard_evidence_ready = True
    return {
        "worst_target_delta": min(target_deltas) if target_deltas else 0.0,
        "hard_cohort_ficr_delta": float(hard_ficr_delta),
        "hard_cohort_evidence_ready": hard_evidence_ready,
    }


def select_policy(
    metrics: pd.DataFrame,
    history_folds: Sequence[str],
    evaluation_fold: str,
) -> dict[str, Any]:
    if not isinstance(metrics, pd.DataFrame):
        raise TypeError("metrics must be a DataFrame")
    required = {
        "policy",
        "fold",
        "official_delta",
        "ficr_delta",
        "official_rows",
        "official_actual_mass",
        "candidate_absolute_error_rate_sum",
        "anchor_absolute_error_rate_sum",
        "candidate_settlement_value",
        "anchor_settlement_value",
        "migration_net",
        "intervention_coverage",
        "mean_absolute_prediction_delta",
        "promotion_eligible",
    }
    missing = required.difference(metrics.columns)
    if missing:
        raise ValueError(f"policy metrics are missing columns: {sorted(missing)}")
    histories = tuple(str(fold) for fold in history_folds)
    frozen = {"F2": ("F1",), "F3": ("F1", "F2")}
    if evaluation_fold not in frozen or histories != frozen[evaluation_fold]:
        raise ValueError("selection folds differ from the frozen forward history")
    if metrics.duplicated(["policy", "fold"]).any():
        raise ValueError("policy metrics contain duplicate policy/fold rows")
    eligibility_is_boolean = metrics["promotion_eligible"].map(
        lambda value: isinstance(value, (bool, np.bool_))
    )
    if not eligibility_is_boolean.all():
        raise TypeError("promotion_eligible must be boolean")
    rows = metrics.loc[
        metrics["fold"].astype(str).isin(histories)
        & metrics["promotion_eligible"]
        & ~metrics["policy"].astype(str).eq("NEAREST_SOURCE_HARD_SWITCH")
    ].copy()
    if rows.empty or set(rows["fold"].astype(str)) != set(histories):
        raise ValueError("policy metrics do not cover every selection fold")
    policy_fold_counts = rows.groupby("policy")["fold"].agg(
        lambda values: set(values.astype(str))
    )
    complete_policies = policy_fold_counts.loc[
        policy_fold_counts.map(lambda value: value == set(histories))
    ].index
    rows = rows.loc[rows["policy"].isin(complete_policies)].copy()
    if rows.empty:
        raise ValueError("no promotion-eligible policy has complete selection history")
    numeric_columns = (
        "official_delta",
        "ficr_delta",
        "official_rows",
        "official_actual_mass",
        "candidate_absolute_error_rate_sum",
        "anchor_absolute_error_rate_sum",
        "candidate_settlement_value",
        "anchor_settlement_value",
        "migration_net",
        "intervention_coverage",
        "mean_absolute_prediction_delta",
    )
    for column in numeric_columns:
        rows[column] = pd.to_numeric(rows[column], errors="coerce")
        if not np.isfinite(rows[column]).all():
            raise ValueError(f"policy metrics contain non-finite {column}")
    if (rows["official_rows"] <= 0).any() or (rows["official_actual_mass"] <= 0).any():
        raise ValueError("policy selection sufficient-statistic denominators must be positive")

    aggregate_rows: list[dict[str, Any]] = []
    for policy, policy_rows in rows.groupby("policy", sort=True):
        official_rows = float(policy_rows["official_rows"].sum())
        actual_mass = float(policy_rows["official_actual_mass"].sum())
        candidate_one_minus_nmae = 1.0 - float(
            policy_rows["candidate_absolute_error_rate_sum"].sum()
        ) / official_rows
        anchor_one_minus_nmae = 1.0 - float(
            policy_rows["anchor_absolute_error_rate_sum"].sum()
        ) / official_rows
        candidate_ficr = float(policy_rows["candidate_settlement_value"].sum()) / (
            4.0 * actual_mass
        )
        anchor_ficr = float(policy_rows["anchor_settlement_value"].sum()) / (
            4.0 * actual_mass
        )
        aggregate_rows.append(
            {
                "policy": str(policy),
                "official_delta": 0.5
                * (
                    candidate_one_minus_nmae
                    + candidate_ficr
                    - anchor_one_minus_nmae
                    - anchor_ficr
                ),
                "ficr_delta": candidate_ficr - anchor_ficr,
                "migration_net": float(policy_rows["migration_net"].sum()),
                "worst_fold_delta": float(policy_rows["official_delta"].min()),
                "intervention_coverage": float(
                    np.average(
                        policy_rows["intervention_coverage"],
                        weights=policy_rows["official_actual_mass"],
                    )
                ),
                "mean_absolute_prediction_delta": float(
                    np.average(
                        policy_rows["mean_absolute_prediction_delta"],
                        weights=policy_rows["official_actual_mass"],
                    )
                ),
            }
        )
    aggregate = pd.DataFrame(aggregate_rows).sort_values(
        [
            "official_delta",
            "ficr_delta",
            "migration_net",
            "worst_fold_delta",
            "intervention_coverage",
            "mean_absolute_prediction_delta",
            "policy",
        ],
        ascending=[False, False, False, False, True, True, True],
        kind="stable",
    )
    selected_policy = str(aggregate.iloc[0]["policy"])
    selected_rows = rows.loc[rows["policy"].astype(str).eq(selected_policy)]
    selection_metrics = {
        str(row.fold): {
            "official_delta": float(row.official_delta),
            "ficr_delta": float(row.ficr_delta),
        }
        for row in selected_rows.itertuples(index=False)
    }
    return {
        "selected_policy": selected_policy,
        "selection_folds": list(histories),
        "evaluation_fold": str(evaluation_fold),
        "selection_metrics": selection_metrics,
        "aggregate_selection_metrics": {
            "official_delta": float(aggregate.iloc[0]["official_delta"]),
            "ficr_delta": float(aggregate.iloc[0]["ficr_delta"]),
            "migration_net": float(aggregate.iloc[0]["migration_net"]),
            "worst_fold_delta": float(aggregate.iloc[0]["worst_fold_delta"]),
            "intervention_coverage": float(
                aggregate.iloc[0]["intervention_coverage"]
            ),
            "mean_absolute_prediction_delta": float(
                aggregate.iloc[0]["mean_absolute_prediction_delta"]
            ),
        },
    }


def evaluate_selected_policy(
    selected: Mapping[str, Any],
    evaluation_fold: str,
    rows: pd.DataFrame,
    anchor: pd.DataFrame,
) -> dict[str, Any]:
    if selected.get("evaluation_fold") != evaluation_fold:
        raise ValueError("selected policy evaluation fold mismatch")
    policy = selected.get("selected_policy")
    if "policy" not in rows:
        raise ValueError("candidate rows are missing policy")
    candidate = rows.loc[
        rows["policy"].astype(str).eq(str(policy))
        & rows["fold"].astype(str).eq(str(evaluation_fold))
    ].copy()
    anchor_fold = anchor.loc[anchor["fold"].astype(str).eq(str(evaluation_fold))].copy()
    pooled = pooled_confirmatory_delta(
        candidate, anchor_fold, folds=(str(evaluation_fold),)
    )
    return {
        "selected_policy": str(policy),
        "evaluation_fold": str(evaluation_fold),
        "official_delta": pooled["official_delta"],
        "ficr_delta": pooled["ficr_delta"],
    }


def coverage_shift_guard(
    oof_coverage: pd.DataFrame, test_coverage: pd.DataFrame
) -> pd.DataFrame:
    reference_dimensions = ["target", "route", "fold", "year_month"]
    test_dimensions = ["target", "route", "year_month"]
    if not isinstance(oof_coverage, pd.DataFrame) or not {
        *reference_dimensions,
        "coverage",
    }.issubset(oof_coverage.columns):
        raise ValueError("OOF coverage lacks frozen reference dimensions")
    if not isinstance(test_coverage, pd.DataFrame) or not {
        *test_dimensions,
        "coverage",
    }.issubset(test_coverage.columns):
        raise ValueError("test coverage lacks target/route/month dimensions")
    if oof_coverage.duplicated(reference_dimensions).any():
        raise ValueError("OOF coverage contains duplicate reference cells")
    if test_coverage.duplicated(test_dimensions).any():
        raise ValueError("test coverage contains duplicate reference cells")
    oof = oof_coverage.loc[:, [*reference_dimensions, "coverage"]].copy()
    test = test_coverage.loc[:, [*test_dimensions, "coverage"]].copy()
    for frame in (oof, test):
        frame["coverage"] = pd.to_numeric(frame["coverage"], errors="coerce")
        if (
            not np.isfinite(frame["coverage"]).all()
            or frame["coverage"].lt(0.0).any()
            or frame["coverage"].gt(1.0).any()
        ):
            raise ValueError("coverage must be finite and in [0, 1]")
    reference = (
        oof.groupby(["target", "route"], as_index=False, sort=True)["coverage"]
        .agg(
            coverage_oof_median="median",
            coverage_oof_q25=lambda values: values.quantile(0.25),
            coverage_oof_q75=lambda values: values.quantile(0.75),
            reference_cell_count="size",
        )
    )
    reference["coverage_oof_iqr"] = (
        reference["coverage_oof_q75"] - reference["coverage_oof_q25"]
    )
    merged = test.rename(columns={"coverage": "coverage_test"}).merge(
        reference,
        on=["target", "route"],
        how="left",
        validate="many_to_one",
    )
    if merged["coverage_oof_median"].isna().any():
        missing = merged.loc[
            merged["coverage_oof_median"].isna(), ["target", "route"]
        ].drop_duplicates()
        raise ValueError(
            "test coverage has no OOF reference: "
            + ", ".join(f"{row.target}/{row.route}" for row in missing.itertuples())
        )
    merged["absolute_shift"] = (
        merged["coverage_test"] - merged["coverage_oof_median"]
    ).abs()
    merged["coverage_ratio"] = np.divide(
        merged["coverage_test"],
        merged["coverage_oof_median"],
        out=np.full(len(merged), np.inf),
        where=merged["coverage_oof_median"].to_numpy(dtype=float) != 0.0,
    )
    merged["ratio_reference_only"] = merged["coverage_oof_median"].lt(0.01)
    merged["absolute_warning_threshold"] = np.maximum(
        0.02, 2.0 * merged["coverage_oof_iqr"]
    )
    merged["absolute_block_threshold"] = np.maximum(
        0.05, 3.0 * merged["coverage_oof_iqr"]
    )
    merged["absolute_warning"] = merged["absolute_shift"].gt(
        merged["absolute_warning_threshold"]
    )
    merged["absolute_block"] = merged["absolute_shift"].gt(
        merged["absolute_block_threshold"]
    )
    ratio_enabled = ~merged["ratio_reference_only"]
    merged["relative_warning"] = ratio_enabled & (
        merged["coverage_ratio"].lt(0.5) | merged["coverage_ratio"].gt(2.0)
    )
    merged["relative_block"] = ratio_enabled & (
        merged["coverage_ratio"].lt(1.0 / 3.0)
        | merged["coverage_ratio"].gt(3.0)
    )
    merged["warning"] = merged["absolute_warning"] | merged["relative_warning"]
    merged["block"] = merged["absolute_block"] | merged["relative_block"]
    merged.attrs["reference_dimensions"] = reference_dimensions
    return merged


def _coverage_blocked(coverage_decision: object) -> bool:
    if isinstance(coverage_decision, pd.DataFrame):
        if "block" not in coverage_decision:
            raise ValueError("coverage decision is missing block")
        return bool(coverage_decision["block"].any())
    if isinstance(coverage_decision, Mapping):
        if "block" not in coverage_decision:
            return True
        value = coverage_decision["block"]
        if not isinstance(value, (bool, np.bool_)):
            return True
        return bool(value)
    raise TypeError("coverage decision must be a mapping or DataFrame")


def _is_true_bool(value: object) -> bool:
    return isinstance(value, (bool, np.bool_)) and bool(value)


def _finite_gate_value(value: object) -> float | None:
    if isinstance(value, (bool, np.bool_)):
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    return numeric if np.isfinite(numeric) else None


def _pooled_gate_pass(pooled: object) -> bool:
    if not isinstance(pooled, Mapping):
        return False
    official_delta = _finite_gate_value(pooled.get("official_delta"))
    ficr_delta = _finite_gate_value(pooled.get("ficr_delta"))
    if official_delta is None or ficr_delta is None:
        return False
    return passes_materiality_threshold(official_delta, ficr_delta)


def missingness_promotion_decision(
    stage_results: Mapping[str, Any], coverage_decision: object
) -> dict[str, Any]:
    status = str(stage_results.get("status", ""))
    evidence_status = str(stage_results.get("natural_evidence_status", ""))
    if status.startswith(SAFETY_ONLY) or evidence_status.startswith(SAFETY_ONLY):
        return {
            "status": SAFETY_ONLY,
            "promote": False,
            "normal_closure": True,
            "failed_gates": [],
        }
    failed: list[str] = []
    fold_metrics = stage_results.get("fold_metrics", {})
    for fold in CONFIRMATORY_FOLDS:
        value = _finite_gate_value(
            fold_metrics.get(fold, {}).get("official_delta")
            if isinstance(fold_metrics, Mapping)
            and isinstance(fold_metrics.get(fold), Mapping)
            else None
        )
        if value is None or value < 0.0:
            failed.append(f"{fold}_NONNEGATIVE")
    if not _pooled_gate_pass(stage_results.get("pooled")):
        failed.append("POOLED_MATERIALITY")
    if stage_results.get("natural_evidence_status") != PROMOTION_EVIDENCE_READY:
        failed.append("NATURAL_EVIDENCE")
    if not _is_true_bool(stage_results.get("normal_prediction_parity")):
        failed.append("NORMAL_PARITY")
    if not _is_true_bool(stage_results.get("synthetic_baseline_guard_pass")):
        failed.append("SYNTHETIC_GUARD")
    if _coverage_blocked(coverage_decision):
        failed.append("COVERAGE_SHIFT")
    return {
        "status": "PROMOTE" if not failed else "RETAIN_ANCHOR",
        "promote": not failed,
        "normal_closure": False,
        "failed_gates": failed,
    }


def arbitration_promotion_decision(
    stage_results: Mapping[str, Any], guards: Mapping[str, Any]
) -> dict[str, Any]:
    if stage_results.get("status") == INDEPENDENT_CONSENSUS_UNAVAILABLE:
        return {
            "status": INDEPENDENT_CONSENSUS_UNAVAILABLE,
            "promote": False,
            "normal_closure": True,
            "failed_gates": [],
        }
    failed: list[str] = []
    fold_metrics = stage_results.get("fold_metrics", {})
    for fold in CONFIRMATORY_FOLDS:
        value = _finite_gate_value(
            fold_metrics.get(fold, {}).get("official_delta")
            if isinstance(fold_metrics, Mapping)
            and isinstance(fold_metrics.get(fold), Mapping)
            else None
        )
        if value is None or value < 0.0:
            failed.append(f"{fold}_NONNEGATIVE")
    if not _pooled_gate_pass(stage_results.get("pooled")):
        failed.append("POOLED_MATERIALITY")
    if not _is_true_bool(stage_results.get("normal_low_gap_parity")):
        failed.append("NORMAL_LOW_GAP_PARITY")
    worst_target = _finite_gate_value(guards.get("worst_target_delta"))
    hard_cohort = _finite_gate_value(guards.get("hard_cohort_ficr_delta"))
    volume_shift = _finite_gate_value(guards.get("absolute_volume_shift"))
    if worst_target is None or worst_target < -0.001:
        failed.append("WORST_TARGET")
    if hard_cohort is None or hard_cohort < -0.002:
        failed.append("HARD_COHORT_FICR")
    if volume_shift is None or volume_shift > 0.05:
        failed.append("VOLUME_SHIFT")
    if not _is_true_bool(guards.get("correction_cap_pass")):
        failed.append("CORRECTION_CAP")
    if not _is_true_bool(guards.get("weight_simplex_pass")):
        failed.append("WEIGHT_SIMPLEX")
    coverage_block = guards.get("coverage_block")
    if not isinstance(coverage_block, (bool, np.bool_)) or bool(coverage_block):
        failed.append("COVERAGE_SHIFT")
    return {
        "status": "PROMOTE" if not failed else "RETAIN_ANCHOR",
        "promote": not failed,
        "normal_closure": False,
        "failed_gates": failed,
    }


def build_forward_nested_decision(
    all_results: Mapping[str, Any], catalog_hash: str, contract_hash: str
) -> dict[str, Any]:
    if not isinstance(all_results, Mapping):
        raise TypeError("all_results must be a mapping")
    required = {"natural", "synthetic", "arbitration"}
    missing = required.difference(all_results)
    if missing:
        raise ValueError(f"forward results are missing sections: {sorted(missing)}")
    if not isinstance(catalog_hash, str) or not catalog_hash:
        raise ValueError("catalog_hash must be a non-empty string")
    if not isinstance(contract_hash, str) or not contract_hash:
        raise ValueError("contract_hash must be a non-empty string")
    return {
        "version": "gbdt_v7_forward_nested_decision_v1",
        "catalog_hash": catalog_hash,
        "contract_hash": contract_hash,
        "selection_contract": {
            "F1": "descriptive_only",
            "F2": ["F1"],
            "F3": ["F1", "F2"],
        },
        "score_files": {
            "natural": NATURAL_SCORE_FILE,
            "synthetic": SYNTHETIC_SCORE_FILE,
        },
        "arbitration_row_audit": ARBITRATION_AUDIT_FILE,
        "natural": copy.deepcopy(all_results["natural"]),
        "synthetic": copy.deepcopy(all_results["synthetic"]),
        "arbitration": copy.deepcopy(all_results["arbitration"]),
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            json.dump(
                payload,
                stream,
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
                allow_nan=False,
            )
            stream.write("\n")
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def _read_json_object(path: Path, expected_version: str) -> dict[str, Any]:
    try:
        payload = json.loads(
            path.read_text(encoding="utf-8"),
            parse_constant=lambda value: (_ for _ in ()).throw(
                ValueError(f"non-finite JSON constant: {value}")
            ),
        )
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot load {path}: {error}") from error
    if not isinstance(payload, dict) or payload.get("version") != expected_version:
        raise ValueError(f"{path} has an invalid version")
    return payload


def _atomic_frame(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    os.close(handle)
    try:
        if path.suffix == ".parquet":
            frame.to_parquet(temporary, index=False)
        else:
            frame.to_csv(temporary, index=False)
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def _natural_evidence_rows(phase0: Mapping[str, Any]) -> pd.DataFrame:
    evidence = phase0.get("target_route_evidence")
    if not isinstance(evidence, list) or not evidence:
        raise ValueError("Phase 0 decision lacks target_route_evidence")
    output: list[dict[str, Any]] = []
    for raw in evidence:
        if not isinstance(raw, Mapping):
            raise ValueError("Phase 0 route evidence must be an object")
        status = str(raw.get("status", ""))
        if not status:
            raise ValueError("Phase 0 route evidence lacks status")
        row = {
            "target": str(raw.get("target", "")),
            "route": str(raw.get("route", "")),
            "status": status,
            "total_days": int(raw.get("total_days", 0)),
            "total_rows": int(raw.get("total_rows", 0)),
            "total_actual_mass": float(raw.get("total_actual_mass", 0.0)),
        }
        for fold in CONFIRMATORY_FOLDS:
            fold_evidence = raw.get(fold, {})
            if not isinstance(fold_evidence, Mapping):
                raise ValueError(f"Phase 0 {fold} route evidence must be an object")
            row[f"{fold}_days"] = int(fold_evidence.get("distinct_days", 0))
            row[f"{fold}_rows"] = int(fold_evidence.get("official_rows", 0))
            row[f"{fold}_actual_mass"] = float(
                fold_evidence.get("actual_mass", 0.0)
            )
        output.append(row)
    result = pd.DataFrame(output)
    if result[["target", "route"]].eq("").any().any():
        raise ValueError("Phase 0 route evidence has empty target/route")
    return result


def _prediction_frame(rows: pd.DataFrame, prediction_column: str) -> pd.DataFrame:
    required = {
        "target",
        "fold_id",
        "forecast_kst_dtm",
        "actual",
        "capacity",
        prediction_column,
    }
    missing = required.difference(rows.columns)
    if missing:
        raise ValueError(f"routed rows are missing columns: {sorted(missing)}")
    result = pd.DataFrame(
        {
            "target": rows["target"].astype(str),
            "fold": rows["fold_id"].astype(str).str.rsplit("-", n=1).str[-1],
            "forecast_kst_dtm": pd.to_datetime(
                rows["forecast_kst_dtm"], errors="raise"
            ),
            "actual": rows["actual"],
            "capacity": rows["capacity"],
            "prediction": rows[prediction_column],
        }
    )
    result["ID"] = (
        result["target"]
        + "|"
        + result["fold"]
        + "|"
        + result["forecast_kst_dtm"].dt.strftime("%Y-%m-%dT%H:%M:%S")
    )
    result["year_month"] = result["forecast_kst_dtm"].dt.strftime("%Y-%m")
    return result


def _load_expert_oof(
    root: Path, expert_catalog: Mapping[str, Any]
) -> dict[str, pd.DataFrame]:
    candidates = expert_catalog.get("candidates")
    if not isinstance(candidates, list):
        raise ValueError("expert catalog lacks candidates")
    output: dict[str, pd.DataFrame] = {}
    for candidate in candidates:
        if not isinstance(candidate, Mapping):
            raise ValueError("expert catalog candidate must be an object")
        role = str(candidate.get("role", ""))
        target_scope = candidate.get("target_scope")
        if isinstance(target_scope, list) and not target_scope:
            continue
        paths = candidate.get("artifact_paths")
        if not role or not isinstance(paths, Mapping) or not paths.get("oof"):
            raise ValueError("expert catalog candidate lacks role/oof path")
        path = Path(str(paths["oof"]))
        if not path.is_absolute():
            path = root / path
        if not path.is_file():
            raise FileNotFoundError(path)
        output[role] = pd.read_parquet(path)
    return output


def _synthetic_evaluation(
    root: Path,
    expert_catalog: Mapping[str, Any],
    anchor_ensemble_path: Path,
    anchor_lgb_path: Path,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    replay_root = root / "reports/artifacts/gbdt_v7_lgb_masked_replay"
    paths = {
        "parity": replay_root / "parity.csv",
        "blocks": replay_root / "mask_blocks.csv",
        "predictions": replay_root / "masked_predictions.csv",
    }
    if not all(path.is_file() for path in paths.values()):
        frame = pd.DataFrame(
            [{"status": "SYNTHETIC_BASELINE_UNAVAILABLE", "reason": "artifact_missing"}]
        )
        return frame, {"status": "SYNTHETIC_BASELINE_UNAVAILABLE"}

    from route_gbdt_sources_v7 import build_synthetic_fallback_rows

    anchors = {
        "P_anchor": pd.read_csv(anchor_ensemble_path),
        "P_both_lgb": pd.read_csv(anchor_lgb_path),
        "P_both_lgb_replay_parity": pd.read_csv(paths["parity"]),
    }
    experts = _load_expert_oof(root, expert_catalog)
    blocks = pd.read_csv(paths["blocks"])
    replay = pd.read_csv(paths["predictions"])
    evaluated: list[pd.DataFrame] = []
    for source in sorted(blocks["source"].astype(str).str.upper().unique()):
        source_blocks = blocks.loc[
            blocks["source"].astype(str).str.upper().eq(source)
        ].copy()
        source_replay = replay.loc[
            replay["masked_source"].astype(str).str.upper().eq(source)
        ].copy()
        evaluated.append(
            build_synthetic_fallback_rows(
                source_blocks, experts, source_replay, anchors
            )
        )
    routed = pd.concat(evaluated, ignore_index=True)
    summaries: list[dict[str, Any]] = []
    group_columns = ["target", "fold_id", "masked_source", "route_role"]
    for keys, group in routed.groupby(group_columns, sort=True):
        candidate = _prediction_frame(group, "prediction")
        baseline = _prediction_frame(group, "masked_baseline_prediction")
        metrics = pooled_confirmatory_delta(
            candidate, baseline, folds=(candidate["fold"].iloc[0],)
        )
        summaries.append(
            {
                **dict(zip(group_columns, keys, strict=True)),
                "status": "EVALUATED",
                "official_rows": metrics["candidate_metrics"]["row_count"],
                "official_delta": metrics["official_delta"],
                "one_minus_nmae_delta": metrics["one_minus_nmae_delta"],
                "ficr_delta": metrics["ficr_delta"],
            }
        )
    summary = pd.DataFrame(summaries)
    confirmatory = summary.loc[
        summary["fold_id"].astype(str).str.rsplit("-", n=1).str[-1].isin(
            CONFIRMATORY_FOLDS
        )
    ]
    guard_pass = bool(
        not confirmatory.empty
        and np.isfinite(confirmatory["official_delta"]).all()
        and confirmatory["official_delta"].ge(-0.002).all()
    )
    return summary, {
        "status": "EVALUATED",
        "row_count": int(len(routed)),
        "masked_baseline_guard_pass": guard_pass,
    }


def _arbitration_closure_rows(
    contract: Mapping[str, Any], phase0: Mapping[str, Any]
) -> tuple[pd.DataFrame, dict[str, Any]]:
    readiness = phase0.get("arbitration_readiness", contract.get("external_consensus"))
    if not isinstance(readiness, Mapping) or not readiness:
        raise ValueError("arbitration readiness is unavailable")
    rows: list[dict[str, Any]] = []
    ready = False
    for target, raw in sorted(readiness.items()):
        if not isinstance(raw, Mapping):
            raise ValueError("target arbitration readiness must be an object")
        state = str(raw.get("state", ""))
        count = raw.get("independent_family_vote_count")
        if type(count) is not int or count < 0:
            raise ValueError("independent family vote count is invalid")
        ready = ready or state == "READY"
        rows.append(
            {
                "target": str(target),
                "status": state,
                "independent_family_vote_count": count,
                "arbitration_applied": False,
                "no_op_reason": state,
            }
        )
    if ready:
        raise RuntimeError(
            "arbitration READY requires materialized routed prediction evidence"
        )
    if not all(row["status"] == INDEPENDENT_CONSENSUS_UNAVAILABLE for row in rows):
        raise ValueError("arbitration readiness has an unsupported closed state")
    return pd.DataFrame(rows), {"status": INDEPENDENT_CONSENSUS_UNAVAILABLE}


def _manifest_entry(root: Path, relative_path: str, schema_version: str) -> dict[str, str]:
    path = root / relative_path
    if not path.is_file():
        raise FileNotFoundError(path)
    if path.stat().st_size <= 0:
        raise ValueError(f"V7 artifact is empty: {relative_path}")
    return {
        "path": relative_path,
        "sha256": _sha256(path),
        "schema_version": schema_version,
    }


def validate_v7_artifact_manifest(manifest: Mapping[str, Any], root: Path) -> None:
    """Validate the immutable V7 publication manifest and every referenced file."""

    if not isinstance(manifest, Mapping) or manifest.get("version") != "gbdt_v7_artifact_manifest_v1":
        raise ValueError("V7 artifact manifest version is invalid")
    required_top = {"version", *_MANIFEST_ARTIFACTS, "submission"}
    if set(manifest) != required_top:
        raise ValueError("V7 artifact manifest phase set is invalid")
    for phase, required_entries in _MANIFEST_ARTIFACTS.items():
        entries = manifest.get(phase)
        if not isinstance(entries, Mapping) or set(entries) != set(required_entries):
            raise ValueError(f"V7 artifact manifest {phase} entries are invalid")
        for name, entry in entries.items():
            if not isinstance(entry, Mapping) or set(entry) != {
                "path",
                "sha256",
                "schema_version",
            }:
                raise ValueError(
                    f"V7 artifact {phase}/{name} requires path, sha256, and schema_version"
                )
            expected_path, expected_schema = required_entries[name]
            if entry["path"] != expected_path or entry["schema_version"] != expected_schema:
                raise ValueError(f"V7 artifact {phase}/{name} identity differs from contract")
            path = Path(root) / expected_path
            if not path.is_file():
                raise FileNotFoundError(path)
            digest = str(entry["sha256"])
            if len(digest) != 64 or digest != _sha256(path):
                raise ValueError(f"V7 artifact {phase}/{name} SHA256 mismatch")
    if manifest.get("submission") != SUBMISSION_BLOCK:
        raise ValueError("V7 submission must remain blocked")


def _build_v7_artifact_manifest(root: Path) -> dict[str, Any]:
    manifest: dict[str, Any] = {"version": "gbdt_v7_artifact_manifest_v1"}
    for phase, artifacts in _MANIFEST_ARTIFACTS.items():
        manifest[phase] = {
            name: _manifest_entry(root, path, schema)
            for name, (path, schema) in artifacts.items()
        }
    manifest["submission"] = copy.deepcopy(SUBMISSION_BLOCK)
    validate_v7_artifact_manifest(manifest, root)
    return manifest


def _json_records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    return json.loads(frame.to_json(orient="records", date_format="iso"))


def _atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            stream.write(text)
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def _review_base(
    run_id: str, run_name: str, analysis_type: str, report_path: str
) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "run_name": run_name,
        "run_type": "analysis",
        "analysis_type": analysis_type,
        "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "report_ko_path": report_path,
        "submission": copy.deepcopy(SUBMISSION_BLOCK),
    }


def _final_v7_decision(decision: Mapping[str, Any]) -> str:
    def promoted(value: object) -> bool:
        if isinstance(value, Mapping):
            return value.get("promote") is True or any(promoted(item) for item in value.values())
        if isinstance(value, list):
            return any(promoted(item) for item in value)
        return False

    if promoted(decision):
        return "PROMOTE_LOCAL_ONLY"
    statuses = json.dumps(decision, ensure_ascii=False)
    if SAFETY_ONLY in statuses:
        return SAFETY_ONLY
    return "RETAIN_V3"


def publish_v7_review_artifacts(output_root: Path) -> dict[str, Path]:
    """Publish strict V7 manifest, Korean reports, and dashboard analysis runs."""

    root = Path(output_root)
    manifest = _build_v7_artifact_manifest(root)
    phase0 = _read_json_object(
        root / _MANIFEST_ARTIFACTS["phase0b"]["phase0_decision"][0],
        "gbdt_v7_phase0_decision_v1",
    )
    contract = _read_json_object(
        root / _MANIFEST_ARTIFACTS["phase0a"]["source_quality_contract"][0],
        "gbdt_v7_source_quality_contract_v1",
    )
    experts = _read_json_object(
        root / _MANIFEST_ARTIFACTS["phase1"]["expert_catalog"][0],
        "gbdt_v7_expert_catalog_v1",
    )
    decision = _read_json_object(root / DECISION_FILE, "gbdt_v7_forward_nested_decision_v1")
    source_selection = pd.read_csv(root / _MANIFEST_ARTIFACTS["phase0a"]["source_selection"][0])
    lineage = pd.read_csv(root / _MANIFEST_ARTIFACTS["phase1"]["feature_lineage"][0])
    natural = pd.read_csv(root / NATURAL_SCORE_FILE)
    synthetic = pd.read_csv(root / SYNTHETIC_SCORE_FILE)
    arbitration = pd.read_parquet(root / ARBITRATION_AUDIT_FILE)

    phase0_report = (
        "# V7 Phase 0 소스 품질 보고서\n\n"
        "Fallback usable과 consensus ready는 독립 상태로 검토했습니다. "
        "Raw missing/degraded coverage와 F2/F3 표본은 Phase 0 결정에 고정됩니다.\n\n"
        "제출 상태: **BLOCKED** — provenance 또는 승격 branch가 완결되지 않았습니다.\n"
    )
    phase1_report = (
        "# V7 Phase 1 소스 Expert 보고서\n\n"
        "역할별 descriptive metric과 route-specific metric, exact artifact/model fit budget, "
        "feature lineage를 분리해 기록했습니다.\n\n제출 상태: **BLOCKED**.\n"
    )
    phase2_4_report = (
        "# V7 Phase 2~4 라우팅 결정 보고서\n\n"
        "Natural fallback과 synthetic stress를 분리하고 F2/F3 forward-nested 선택, "
        "pooled delta, promotion guard, coverage shift와 provenance를 검토했습니다.\n\n"
        f"최종 결정: **{_final_v7_decision(decision)}**\n\n제출 상태: **BLOCKED**.\n"
    )

    phase0_review = {
        **_review_base(
            "gbdt_v7_phase0_review",
            "V7 source quality",
            "gbdt_v7_source_quality",
            PHASE0_REPORT_FILE,
        ),
        "fallback_usability": _json_records(source_selection),
        "consensus_readiness": phase0.get(
            "arbitration_readiness", contract.get("external_consensus", {})
        ),
        "raw_coverage": copy.deepcopy(phase0.get("target_route_evidence", [])),
        "confirmatory_f2_f3_samples": copy.deepcopy(
            phase0.get("target_route_evidence", [])
        ),
        "provenance": {"manifest_path": ARTIFACT_MANIFEST_FILE},
        "report_markdown_ko": phase0_report,
    }
    candidates = copy.deepcopy(experts.get("candidates", []))
    phase1_review = {
        **_review_base(
            "gbdt_v7_phase1_review",
            "V7 source experts",
            "gbdt_v7_source_experts",
            PHASE1_REPORT_FILE,
        ),
        "model_fit_budget": copy.deepcopy(experts.get("fit_budget", {})),
        "role_metrics": candidates,
        "feature_lineage": _json_records(lineage),
        "provenance": {"manifest_path": ARTIFACT_MANIFEST_FILE},
        "report_markdown_ko": phase1_report,
    }
    routing_review = {
        **_review_base(
            "gbdt_v7_routing_review",
            "V7 routing decision",
            "gbdt_v7_routing_decision",
            PHASE2_4_REPORT_FILE,
        ),
        "natural_evidence": _json_records(natural),
        "synthetic_evidence": _json_records(synthetic),
        "arbitration_audit": _json_records(arbitration),
        "forward_selection": copy.deepcopy(decision.get("selection_contract", {})),
        "pooled_delta": copy.deepcopy(decision.get("pooled", {})),
        "promotion_guards": copy.deepcopy(decision.get("promotion_guards", {})),
        "coverage_shift": copy.deepcopy(decision.get("coverage_shift", {})),
        "provenance": {"manifest_path": ARTIFACT_MANIFEST_FILE},
        "final_decision": _final_v7_decision(decision),
        "report_markdown_ko": phase2_4_report,
    }
    paths = {
        "manifest": root / ARTIFACT_MANIFEST_FILE,
        "phase0_report": root / PHASE0_REPORT_FILE,
        "phase1_report": root / PHASE1_REPORT_FILE,
        "phase2_4_report": root / PHASE2_4_REPORT_FILE,
        "phase0_review": root / PHASE0_REVIEW_FILE,
        "phase1_review": root / PHASE1_REVIEW_FILE,
        "routing_review": root / ROUTING_REVIEW_FILE,
    }
    _atomic_json(paths["manifest"], manifest)
    _atomic_text(paths["phase0_report"], phase0_report)
    _atomic_text(paths["phase1_report"], phase1_report)
    _atomic_text(paths["phase2_4_report"], phase2_4_report)
    _atomic_json(paths["phase0_review"], phase0_review)
    _atomic_json(paths["phase1_review"], phase1_review)
    _atomic_json(paths["routing_review"], routing_review)
    return paths


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--expert-catalog", type=Path, required=True)
    parser.add_argument("--routing-catalog", type=Path, required=True)
    parser.add_argument("--anchor-ensemble", type=Path, required=True)
    parser.add_argument("--anchor-lgb", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=Path("."))
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    for path in (
        args.contract,
        args.expert_catalog,
        args.routing_catalog,
        args.anchor_ensemble,
        args.anchor_lgb,
    ):
        if not path.is_file():
            raise FileNotFoundError(path)
    contract = _read_json_object(
        args.contract, "gbdt_v7_source_quality_contract_v1"
    )
    expert_catalog = _read_json_object(
        args.expert_catalog, "gbdt_v7_expert_catalog_v1"
    )
    _read_json_object(args.routing_catalog, "gbdt_v7_routing_catalog_v1")
    pd.read_csv(args.anchor_ensemble, nrows=1)
    pd.read_csv(args.anchor_lgb, nrows=1)
    phase0_path = (
        args.output_root
        / "reports/analysis_runs/gbdt_v7_phase0_decision.json"
    )
    phase0 = _read_json_object(phase0_path, "gbdt_v7_phase0_decision_v1")
    natural = _natural_evidence_rows(phase0)
    if natural["status"].eq(PROMOTION_EVIDENCE_READY).any():
        raise RuntimeError(
            "natural missingness promotion requires routed prediction evidence"
        )
    natural_status = SAFETY_ONLY
    synthetic, synthetic_result = _synthetic_evaluation(
        args.output_root,
        expert_catalog,
        args.anchor_ensemble,
        args.anchor_lgb,
    )
    arbitration_audit, arbitration_result = _arbitration_closure_rows(
        contract, phase0
    )
    decision = build_forward_nested_decision(
        {
            "natural": {
                "status": natural_status,
                "route_count": int(len(natural)),
            },
            "synthetic": synthetic_result,
            "arbitration": arbitration_result,
        },
        _sha256(args.routing_catalog),
        _sha256(args.contract),
    )
    _atomic_frame(args.output_root / NATURAL_SCORE_FILE, natural)
    _atomic_frame(args.output_root / SYNTHETIC_SCORE_FILE, synthetic)
    _atomic_frame(args.output_root / ARBITRATION_AUDIT_FILE, arbitration_audit)
    destination = args.output_root / DECISION_FILE
    _atomic_json(destination, decision)
    publish_v7_review_artifacts(args.output_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "INDEPENDENT_CONSENSUS_UNAVAILABLE",
    "SAFETY_ONLY",
    "actual_weighted_ficr_migration",
    "arbitration_promotion_decision",
    "assert_same_evaluation_keys",
    "build_forward_nested_decision",
    "coverage_shift_guard",
    "evaluate_selected_policy",
    "hard_cohort_guard",
    "missingness_promotion_decision",
    "official_metrics_on_keys",
    "passes_materiality_threshold",
    "pooled_confirmatory_delta",
    "prediction_volume_delta",
    "publish_v7_review_artifacts",
    "select_policy",
    "validate_v7_artifact_manifest",
]
