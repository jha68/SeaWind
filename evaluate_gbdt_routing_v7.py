"""Forward-nested, official-score evaluation for the frozen V7 router.

The module is deliberately prediction-only: it evaluates already-produced OOF
rows and never uses labels to choose a route for the same evaluation fold.
"""

from __future__ import annotations

import argparse
import copy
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
    return {
        "row_count": int(metrics["official_eval_rows"]),
        "eligible_actual": float(official["actual"].sum()),
        "nmae": float(metrics["official_nmae"]),
        "one_minus_nmae": float(metrics["official_one_minus_nmae"]),
        "ficr": float(metrics["official_ficr"]),
        "official_score": float(metrics["official_score"]),
    }


def pooled_confirmatory_delta(
    candidate: pd.DataFrame,
    anchor: pd.DataFrame,
    folds: Sequence[str] = CONFIRMATORY_FOLDS,
    *,
    metric_overrides: Mapping[str, float] | None = None,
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
    if metric_overrides is not None:
        unknown = set(metric_overrides).difference({"official_delta", "ficr_delta"})
        if unknown:
            raise ValueError(f"unknown metric overrides: {sorted(unknown)}")
        result.update({key: float(value) for key, value in metric_overrides.items()})
    result["passes_pooled_threshold"] = bool(
        result["official_delta"] >= 0.0003 or result["ficr_delta"] >= 0.0006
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
        (column for column in ("is_hard_cohort", "hard_cohort") if column in candidate),
        None,
    )
    hard_ficr_delta = 0.0
    if hard_column is not None:
        mask = candidate[hard_column].map(lambda value: isinstance(value, (bool, np.bool_)))
        if not mask.all():
            raise TypeError(f"{hard_column} must be boolean")
        hard_keys = candidate.loc[
            candidate[hard_column],
            [column for column in KEY_CANDIDATES if column in candidate],
        ]
        if not hard_keys.empty:
            candidate_metric = official_metrics_on_keys(candidate, hard_keys)
            anchor_metric = official_metrics_on_keys(anchor, hard_keys)
            hard_ficr_delta = candidate_metric["ficr"] - anchor_metric["ficr"]
    return {
        "worst_target_delta": min(target_deltas) if target_deltas else 0.0,
        "hard_cohort_ficr_delta": float(hard_ficr_delta),
    }


def select_policy(
    metrics: pd.DataFrame,
    history_folds: Sequence[str],
    evaluation_fold: str,
) -> dict[str, Any]:
    if not isinstance(metrics, pd.DataFrame):
        raise TypeError("metrics must be a DataFrame")
    required = {"policy", "fold", "official_delta", "ficr_delta"}
    missing = required.difference(metrics.columns)
    if missing:
        raise ValueError(f"policy metrics are missing columns: {sorted(missing)}")
    histories = tuple(str(fold) for fold in history_folds)
    frozen = {"F2": ("F1",), "F3": ("F1", "F2")}
    if evaluation_fold not in frozen or histories != frozen[evaluation_fold]:
        raise ValueError("selection folds differ from the frozen forward history")
    rows = metrics.loc[metrics["fold"].astype(str).isin(histories)].copy()
    if rows.empty or set(rows["fold"].astype(str)) != set(histories):
        raise ValueError("policy metrics do not cover every selection fold")
    for column in ("official_delta", "ficr_delta"):
        rows[column] = pd.to_numeric(rows[column], errors="coerce")
        if not np.isfinite(rows[column]).all():
            raise ValueError(f"policy metrics contain non-finite {column}")
    aggregate = (
        rows.groupby("policy", as_index=False, sort=True)[
            ["official_delta", "ficr_delta"]
        ]
        .mean()
        .sort_values(
            ["official_delta", "ficr_delta", "policy"],
            ascending=[False, False, True],
            kind="stable",
        )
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
    dimensions = ["target", "route", "fold", "year_month"]
    required = {*dimensions, "coverage"}
    for frame, label in ((oof_coverage, "OOF"), (test_coverage, "test")):
        if not isinstance(frame, pd.DataFrame) or not required.issubset(frame.columns):
            raise ValueError(f"{label} coverage lacks frozen reference dimensions")
        if frame.duplicated(dimensions).any():
            raise ValueError(f"{label} coverage contains duplicate reference cells")
    merged = oof_coverage.loc[:, [*dimensions, "coverage"]].merge(
        test_coverage.loc[:, [*dimensions, "coverage"]],
        on=dimensions,
        how="outer",
        validate="one_to_one",
        suffixes=("_oof", "_test"),
        indicator=True,
    )
    if not merged["_merge"].eq("both").all():
        raise ValueError("OOF and test coverage reference cells differ")
    for column in ("coverage_oof", "coverage_test"):
        merged[column] = pd.to_numeric(merged[column], errors="coerce")
        if (
            not np.isfinite(merged[column]).all()
            or merged[column].lt(0.0).any()
            or merged[column].gt(1.0).any()
        ):
            raise ValueError("coverage must be finite and in [0, 1]")
    merged["absolute_shift"] = (
        merged["coverage_test"] - merged["coverage_oof"]
    ).abs()
    merged["coverage_ratio"] = np.divide(
        merged["coverage_test"],
        merged["coverage_oof"],
        out=np.full(len(merged), np.inf),
        where=merged["coverage_oof"].to_numpy(dtype=float) != 0.0,
    )
    merged["ratio_reference_only"] = merged["coverage_oof"].lt(0.01)
    merged["absolute_warning"] = merged["absolute_shift"].gt(0.02)
    merged["absolute_block"] = merged["absolute_shift"].gt(0.05)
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
    merged.drop(columns="_merge", inplace=True)
    merged.attrs["reference_dimensions"] = dimensions
    return merged


def _coverage_blocked(coverage_decision: object) -> bool:
    if isinstance(coverage_decision, pd.DataFrame):
        if "block" not in coverage_decision:
            raise ValueError("coverage decision is missing block")
        return bool(coverage_decision["block"].any())
    if isinstance(coverage_decision, Mapping):
        return bool(coverage_decision.get("block", False))
    raise TypeError("coverage decision must be a mapping or DataFrame")


def missingness_promotion_decision(
    stage_results: Mapping[str, Any], coverage_decision: object
) -> dict[str, Any]:
    if stage_results.get("status") == SAFETY_ONLY or stage_results.get(
        "natural_evidence_status"
    ) == SAFETY_ONLY:
        return {
            "status": SAFETY_ONLY,
            "promote": False,
            "normal_closure": True,
            "failed_gates": [],
        }
    failed: list[str] = []
    fold_metrics = stage_results.get("fold_metrics", {})
    for fold in CONFIRMATORY_FOLDS:
        if float(fold_metrics.get(fold, {}).get("official_delta", -np.inf)) < 0.0:
            failed.append(f"{fold}_NONNEGATIVE")
    if not bool(stage_results.get("pooled", {}).get("passes_pooled_threshold", False)):
        failed.append("POOLED_MATERIALITY")
    if stage_results.get("natural_evidence_status") != PROMOTION_EVIDENCE_READY:
        failed.append("NATURAL_EVIDENCE")
    if not bool(stage_results.get("normal_prediction_parity", False)):
        failed.append("NORMAL_PARITY")
    if not bool(stage_results.get("synthetic_baseline_guard_pass", False)):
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
        if float(fold_metrics.get(fold, {}).get("official_delta", -np.inf)) < 0.0:
            failed.append(f"{fold}_NONNEGATIVE")
    if not bool(stage_results.get("pooled", {}).get("passes_pooled_threshold", False)):
        failed.append("POOLED_MATERIALITY")
    if not bool(stage_results.get("normal_low_gap_parity", False)):
        failed.append("NORMAL_LOW_GAP_PARITY")
    if float(guards.get("worst_target_delta", -np.inf)) < -0.001:
        failed.append("WORST_TARGET")
    if float(guards.get("hard_cohort_ficr_delta", -np.inf)) < -0.002:
        failed.append("HARD_COHORT_FICR")
    if float(guards.get("absolute_volume_shift", np.inf)) > 0.05:
        failed.append("VOLUME_SHIFT")
    if not bool(guards.get("correction_cap_pass", False)):
        failed.append("CORRECTION_CAP")
    if not bool(guards.get("weight_simplex_pass", False)):
        failed.append("WEIGHT_SIMPLEX")
    if bool(guards.get("coverage_block", True)):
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
            json.dump(payload, stream, ensure_ascii=False, indent=2, sort_keys=True)
            stream.write("\n")
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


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
    pd.read_csv(args.anchor_ensemble, nrows=1)
    pd.read_csv(args.anchor_lgb, nrows=1)
    decision = build_forward_nested_decision(
        {
            "natural": {"status": SAFETY_ONLY},
            "synthetic": {"status": SAFETY_ONLY},
            "arbitration": {"status": INDEPENDENT_CONSENSUS_UNAVAILABLE},
        },
        _sha256(args.routing_catalog),
        _sha256(args.contract),
    )
    destination = args.output_root / DECISION_FILE
    _atomic_json(destination, decision)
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
    "pooled_confirmatory_delta",
    "prediction_volume_delta",
    "select_policy",
]
