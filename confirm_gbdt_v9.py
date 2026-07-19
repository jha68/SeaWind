from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import tempfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from compose_gbdt_submission_v4 import OOF_KEYS
from compose_gbdt_v9 import (
    FROZEN_HARD_COHORTS,
    LOCAL_PORTFOLIO_ROWS_RELATIVE,
    PORTFOLIO_SUMMARY_NAME,
    _decision_anchor_rows,
    _decision_lgb_rows,
    _summary_rows,
    evaluate_composition_gate,
)
from evaluate_gbdt_v9 import pooled_official_delta
from gbdt_v9 import V9Contract, canonical_sha256, load_v9_contract
from train_gbdt_backbone_v3 import file_sha256


ROOT = Path(__file__).resolve().parent
FROZEN_CONFIRMATION_SEED = 20260719
CONFIRMATION_NAME = "gbdt_v9_confirmation.json"
_SHA256 = re.compile(r"[0-9a-f]{64}")
_SELECTED_FIELDS = (
    "selected_candidate_id",
    "selected_candidate_run_id",
    "selected_parent_id",
    "selected_parent_run_id",
    "candidate_policy",
    "candidate_lineage_sha256",
    "portfolio_status",
    "task7_evidence_sha256",
)


def _valid_sha256(value: object) -> bool:
    return isinstance(value, str) and _SHA256.fullmatch(value) is not None


def _unique_scalar(frame: pd.DataFrame, column: str) -> Any:
    if column not in frame:
        raise ValueError(f"Task 7 portfolio rows lack {column}")
    values = tuple(dict.fromkeys(frame[column].tolist()))
    if len(values) != 1:
        raise ValueError(f"Task 7 portfolio rows lack one frozen {column}")
    value = values[0]
    return value.item() if isinstance(value, np.generic) else value


def _validate_selected_candidate(selected_candidate: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(selected_candidate, Mapping):
        raise TypeError("selected_candidate must be signed Task 7 evidence")
    missing = [field for field in _SELECTED_FIELDS if field not in selected_candidate]
    if missing:
        raise ValueError(f"selected candidate evidence is incomplete: {missing}")
    selected = {field: selected_candidate[field] for field in _SELECTED_FIELDS}
    for field in (
        "selected_candidate_id",
        "selected_candidate_run_id",
        "selected_parent_id",
        "selected_parent_run_id",
        "candidate_policy",
    ):
        if not isinstance(selected[field], str) or not selected[field]:
            raise ValueError(f"selected candidate {field} is invalid")
    for field in ("candidate_lineage_sha256", "task7_evidence_sha256"):
        if not _valid_sha256(selected[field]):
            raise ValueError(f"selected candidate {field} is invalid")
    if selected["portfolio_status"] not in {
        "PROMOTE_V9_LGB_SLOT",
        "CLOSED_NO_ENSEMBLE_GAIN",
    }:
        raise ValueError("selected candidate portfolio status is invalid")
    return selected


def _not_run_confirmation(selected: Mapping[str, Any], contract: V9Contract) -> dict[str, Any]:
    result: dict[str, Any] = {
        "version": "gbdt_v9_confirmation_v1",
        "status": "NOT_RUN_UPSTREAM_CLOSED",
        "seed": FROZEN_CONFIRMATION_SEED,
        "mode": "NOT_RUN",
        "deterministic_equivalent": False,
        "outer_fit_count": 0,
        "selected_candidate_id": selected["selected_candidate_id"],
        "selected_candidate_run_id": selected["selected_candidate_run_id"],
        "candidate_policy": selected["candidate_policy"],
        "candidate_lineage_sha256": selected["candidate_lineage_sha256"],
        "selected_parent_id": selected["selected_parent_id"],
        "selected_parent_run_id": selected["selected_parent_run_id"],
        "evaluated_candidate_ids": [],
        "portfolio_total_delta": None,
        "ficr_delta": None,
        "hard_cohort_deltas": {},
        "worst_hard_cohort_delta": None,
        "hold_reasons": ["upstream_portfolio_closed"],
        "confirmation_hold": dict(contract.confirmation_hold),
        "contract_sha256": contract.config_sha256,
        "task7_evidence_sha256": selected["task7_evidence_sha256"],
        "perturbation_evidence_sha256": None,
        "perturbation": None,
    }
    result["config_sha256"] = canonical_sha256(result)
    return result


def run_confirmation(
    selected_candidate: Mapping[str, Any],
    perturbation: Mapping[str, Any]
    | Callable[[dict[str, Any]], Mapping[str, Any]],
    contract: V9Contract,
) -> dict[str, Any]:
    """Evaluate one frozen selected policy under the V9 perturbation contract."""

    if not isinstance(contract, V9Contract):
        raise TypeError("contract must be a V9Contract")
    selected = _validate_selected_candidate(selected_candidate)
    if selected["portfolio_status"] != "PROMOTE_V9_LGB_SLOT":
        return _not_run_confirmation(selected, contract)
    if callable(perturbation):
        raw = perturbation(dict(selected), seed=FROZEN_CONFIRMATION_SEED)
    else:
        raw = perturbation
    if not isinstance(raw, Mapping):
        raise TypeError("confirmation perturbation must return a mapping")
    evidence = dict(raw)
    if evidence.get("seed") != FROZEN_CONFIRMATION_SEED:
        raise ValueError("confirmation seed differs from frozen seed 20260719")
    for field in (
        "selected_candidate_id",
        "selected_candidate_run_id",
        "candidate_policy",
        "candidate_lineage_sha256",
    ):
        if evidence.get(field) != selected[field]:
            raise PermissionError("confirmation differs from the frozen selected policy")
    evaluated = evidence.get("evaluated_candidate_ids")
    if evaluated != [selected["selected_candidate_id"]]:
        raise PermissionError("confirmation may evaluate only the frozen selected policy")
    mode = evidence.get("mode")
    if mode not in {
        "STOCHASTIC_LIGHTGBM_SEED",
        "DETERMINISTIC_DAY_BLOCK_RESAMPLING",
    }:
        raise ValueError("confirmation perturbation mode is not frozen")
    deterministic = mode == "DETERMINISTIC_DAY_BLOCK_RESAMPLING"
    outer_fit_count = evidence.get("outer_fit_count", 0 if deterministic else None)
    if (
        type(outer_fit_count) is not int
        or outer_fit_count < 0
        or outer_fit_count > 9
        or (deterministic and outer_fit_count != 0)
    ):
        raise ValueError("confirmation outer fit evidence exceeds the frozen policy")
    try:
        portfolio_total = float(evidence["portfolio_total_delta"])
        ficr = float(evidence["ficr_delta"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("confirmation metric evidence is incomplete") from error
    hard_cohorts = evidence.get("hard_cohort_deltas")
    if (
        not isinstance(hard_cohorts, Mapping)
        or set(hard_cohorts) != set(FROZEN_HARD_COHORTS)
    ):
        raise ValueError("confirmation requires the exact frozen hard-cohort evidence")
    try:
        normalized_cohorts = {
            str(cohort): float(value) for cohort, value in hard_cohorts.items()
        }
    except (TypeError, ValueError) as error:
        raise ValueError("confirmation hard-cohort evidence is invalid") from error
    values = np.asarray(
        [portfolio_total, ficr, *normalized_cohorts.values()], dtype=float
    )
    if not np.isfinite(values).all():
        raise ValueError("confirmation metric evidence must be finite")
    perturbation_hash = evidence.get("perturbation_evidence_sha256")
    if not _valid_sha256(perturbation_hash):
        raise ValueError("confirmation perturbation evidence hash is invalid")
    if evidence.get("task7_evidence_sha256") != selected["task7_evidence_sha256"]:
        raise PermissionError(
            "confirmation perturbation is not bound to current signed Task 7 evidence"
        )
    unsigned_perturbation = dict(evidence)
    unsigned_perturbation.pop("perturbation_evidence_sha256", None)
    if perturbation_hash != canonical_sha256(unsigned_perturbation):
        raise ValueError("confirmation perturbation hash differs from its content")

    hold = contract.confirmation_hold
    worst = min(normalized_cohorts.values())
    hold_reasons: list[str] = []
    if portfolio_total <= float(hold["portfolio_total_max"]):
        hold_reasons.append("portfolio_total")
    if ficr <= float(hold["ficr_max"]):
        hold_reasons.append("ficr")
    if worst <= float(hold["worst_hard_cohort_max"]):
        hold_reasons.append("worst_hard_cohort")
    result = {
        "version": "gbdt_v9_confirmation_v1",
        "status": "HOLD" if hold_reasons else "PASS",
        "seed": FROZEN_CONFIRMATION_SEED,
        "mode": mode,
        "deterministic_equivalent": deterministic,
        "outer_fit_count": outer_fit_count,
        "selected_candidate_id": selected["selected_candidate_id"],
        "selected_candidate_run_id": selected["selected_candidate_run_id"],
        "candidate_policy": selected["candidate_policy"],
        "candidate_lineage_sha256": selected["candidate_lineage_sha256"],
        "selected_parent_id": selected["selected_parent_id"],
        "selected_parent_run_id": selected["selected_parent_run_id"],
        "evaluated_candidate_ids": list(evaluated),
        "portfolio_total_delta": portfolio_total,
        "ficr_delta": ficr,
        "hard_cohort_deltas": normalized_cohorts,
        "worst_hard_cohort_delta": worst,
        "hold_reasons": hold_reasons,
        "confirmation_hold": dict(hold),
        "contract_sha256": contract.config_sha256,
        "task7_evidence_sha256": selected["task7_evidence_sha256"],
        "perturbation_evidence_sha256": perturbation_hash,
        "perturbation": dict(evidence),
    }
    result["config_sha256"] = canonical_sha256(result)
    return result


def _absolute(path: Path, root: Path) -> Path:
    return path.absolute() if path.is_absolute() else (root / path).absolute()


def _reject_symlink_path(path: Path, root: Path) -> None:
    current = path
    while True:
        if current.is_symlink():
            raise ValueError("signed Task 7 evidence path contains a symbolic link")
        if current == root:
            return
        if current.parent == current or not current.is_relative_to(root):
            raise ValueError("signed Task 7 evidence is outside the repository root")
        current = current.parent


def _enrich_recomputed_decision(
    decision: dict[str, Any], rows: pd.DataFrame
) -> dict[str, Any]:
    enriched = dict(decision)
    for field in (
        "selected_candidate_id",
        "selected_candidate_run_id",
        "selected_parent_id",
        "selected_parent_run_id",
        "candidate_policy",
    ):
        enriched[field] = _unique_scalar(rows, field)
    lineage_columns = sorted(
        column for column in rows.columns if str(column).startswith("lineage_")
    )
    if lineage_columns:
        enriched["candidate_lineage"] = {
            "c6_evidence": {
                column.removeprefix("lineage_"): _unique_scalar(rows, column)
                for column in lineage_columns
            }
        }
    return enriched


def load_signed_task7_evidence(
    report_dir: Path, *, root: Path = Path(".")
) -> dict[str, Any]:
    """Load and recompute the canonical Task 7 row and summary evidence."""

    root = Path(root).absolute()
    report_dir = _absolute(Path(report_dir), root)
    expected_report_dir = (root / "reports/analysis_runs").absolute()
    if report_dir != expected_report_dir:
        raise ValueError("Task 7 evidence must use reports/analysis_runs")
    row_path = (root / LOCAL_PORTFOLIO_ROWS_RELATIVE).absolute()
    summary_path = (report_dir / PORTFOLIO_SUMMARY_NAME).absolute()
    for path in (row_path, summary_path):
        _reject_symlink_path(path, root)
        if not path.is_file():
            raise FileNotFoundError(f"missing signed Task 7 evidence: {path}")
    try:
        rows = pd.read_parquet(row_path)
        observed_summary = pd.read_csv(summary_path)
    except (OSError, ValueError, pd.errors.ParserError) as error:
        raise ValueError("signed Task 7 evidence is unreadable") from error
    contract = load_v9_contract(root / "configs/gbdt_v9_contract.json")
    decision = evaluate_composition_gate(
        _decision_anchor_rows(rows),
        rows,
        _decision_lgb_rows(rows, "candidate_lgb_prediction"),
        _decision_lgb_rows(rows, "selected_control_lgb_prediction"),
        contract,
    )
    decision = _enrich_recomputed_decision(decision, rows)
    expected_summary = _summary_rows(decision)
    try:
        pd.testing.assert_frame_equal(observed_summary, expected_summary)
    except AssertionError as error:
        raise ValueError(
            "Task 7 summary differs from recomputed signed row evidence"
        ) from error
    task7_identity = {
        "version": "gbdt_v9_task7_evidence_identity_v1",
        "portfolio_rows_path": LOCAL_PORTFOLIO_ROWS_RELATIVE.as_posix(),
        "portfolio_rows_file_sha256": file_sha256(row_path),
        "portfolio_summary_path": f"reports/analysis_runs/{PORTFOLIO_SUMMARY_NAME}",
        "portfolio_summary_file_sha256": file_sha256(summary_path),
        "candidate_rows_sha256": decision["candidate_rows_sha256"],
        "contract_sha256": contract.config_sha256,
        "status": decision["status"],
        "selected_candidate_id": decision["selected_candidate_id"],
        "selected_candidate_run_id": decision["selected_candidate_run_id"],
        "candidate_policy": decision["candidate_policy"],
        "candidate_lineage_sha256": decision["candidate_lineage_sha256"],
    }
    task7_hash = canonical_sha256(task7_identity)
    selected = {
        "selected_candidate_id": decision["selected_candidate_id"],
        "selected_candidate_run_id": decision["selected_candidate_run_id"],
        "selected_parent_id": decision["selected_parent_id"],
        "selected_parent_run_id": decision["selected_parent_run_id"],
        "candidate_policy": decision["candidate_policy"],
        "candidate_lineage_sha256": decision["candidate_lineage_sha256"],
        "portfolio_status": decision["status"],
        "task7_evidence_sha256": task7_hash,
    }
    return {
        "selected_candidate": selected,
        "rows": rows,
        "decision": decision,
        "task7_evidence": task7_identity,
        "task7_evidence_sha256": task7_hash,
    }


def _sample_day_blocks(rows: pd.DataFrame, seed: int) -> pd.DataFrame:
    timestamps = pd.to_datetime(rows["forecast_kst_dtm"], errors="raise")
    work = rows.copy(deep=True)
    work["__day"] = timestamps.dt.floor("D")
    work["__month"] = timestamps.dt.strftime("%Y-%m")
    generator = np.random.default_rng(seed)
    selected_indices: list[int] = []
    grouped = work.groupby(["target", "fold_id", "__month"], sort=True)
    for _, group in grouped:
        days = np.asarray(sorted(group["__day"].unique()))
        count = max(1, int(np.ceil(len(days) * 0.8)))
        chosen = set(generator.choice(days, size=count, replace=False).tolist())
        selected_indices.extend(group.index[group["__day"].isin(chosen)].tolist())
    return work.loc[sorted(set(selected_indices))].drop(
        columns=["__day", "__month"]
    )


def _frame_sha256(frame: pd.DataFrame) -> str:
    normalized = frame.copy(deep=True)
    normalized["forecast_kst_dtm"] = pd.to_datetime(
        normalized["forecast_kst_dtm"], errors="raise"
    ).astype(str)
    columns = sorted(map(str, normalized.columns))
    hashes = pd.util.hash_pandas_object(
        normalized.loc[:, columns], index=False, categorize=True
    ).to_numpy(dtype=np.uint64)
    schema = json.dumps(columns, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(schema + hashes.tobytes()).hexdigest()


def deterministic_day_block_perturbation(
    task7_evidence: Mapping[str, Any],
    *,
    seed: int,
    contract: V9Contract,
) -> dict[str, Any]:
    """Re-evaluate only the frozen policy on a seeded temporal-block subset."""

    if seed != FROZEN_CONFIRMATION_SEED:
        raise ValueError("confirmation day-block seed differs from 20260719")
    if not isinstance(contract, V9Contract):
        raise TypeError("contract must be a V9Contract")
    rows = task7_evidence.get("rows")
    selected = task7_evidence.get("selected_candidate")
    if not isinstance(rows, pd.DataFrame) or not isinstance(selected, Mapping):
        raise ValueError("day-block confirmation requires signed Task 7 rows")
    selected = _validate_selected_candidate(selected)
    sampled = _sample_day_blocks(rows, seed)
    stages = sampled["fold_id"].astype(str).str.rsplit("-", n=1).str[-1]
    selection = sampled.loc[stages.isin(("F2", "F3"))].copy()
    if selection.empty:
        raise ValueError("day-block perturbation lacks F2/F3 policy rows")

    def metric(frame: pd.DataFrame) -> dict[str, float]:
        anchor = frame.loc[:, [*OOF_KEYS, "actual", "capacity"]].copy()
        anchor["prediction"] = frame["anchor_prediction"].to_numpy(dtype=float)
        candidate = frame.loc[:, [*OOF_KEYS, "actual", "capacity", "prediction"]]
        return pooled_official_delta(anchor, candidate)

    pooled = metric(selection)
    timestamps = pd.to_datetime(sampled["forecast_kst_dtm"], errors="raise")
    hard_cohorts: dict[str, float] = {}
    for cohort, (target, year_month) in FROZEN_HARD_COHORTS.items():
        cohort_rows = sampled.loc[
            sampled["target"].eq(target)
            & timestamps.dt.strftime("%Y-%m").eq(year_month)
        ]
        if cohort_rows.empty:
            raise ValueError(f"day-block perturbation lacks hard cohort {cohort}")
        hard_cohorts[cohort] = float(metric(cohort_rows)["official_score_delta"])
    perturbation = {
        "seed": seed,
        "mode": "DETERMINISTIC_DAY_BLOCK_RESAMPLING",
        "selected_candidate_id": selected["selected_candidate_id"],
        "selected_candidate_run_id": selected["selected_candidate_run_id"],
        "candidate_policy": selected["candidate_policy"],
        "candidate_lineage_sha256": selected["candidate_lineage_sha256"],
        "evaluated_candidate_ids": [selected["selected_candidate_id"]],
        "portfolio_total_delta": float(pooled["official_score_delta"]),
        "ficr_delta": float(pooled["official_ficr_delta"]),
        "hard_cohort_deltas": hard_cohorts,
        "sampled_row_count": int(len(sampled)),
        "sampled_rows_sha256": _frame_sha256(sampled),
        "task7_evidence_sha256": selected["task7_evidence_sha256"],
    }
    perturbation["perturbation_evidence_sha256"] = canonical_sha256(perturbation)
    return perturbation


def recompute_confirmation_from_task7(
    task7_evidence: Mapping[str, Any],
    *,
    seed: int,
    contract: V9Contract,
) -> dict[str, Any]:
    """Reconstruct confirmation only from current recomputed Task 7 evidence."""

    if seed != FROZEN_CONFIRMATION_SEED:
        raise ValueError("confirmation seed differs from frozen seed 20260719")
    selected = task7_evidence.get("selected_candidate")
    if not isinstance(selected, Mapping):
        raise ValueError("current signed Task 7 evidence lacks its selected policy")
    frozen = _validate_selected_candidate(selected)
    perturbation: Mapping[str, Any]
    if frozen["portfolio_status"] == "PROMOTE_V9_LGB_SLOT":
        perturbation = deterministic_day_block_perturbation(
            task7_evidence, seed=seed, contract=contract
        )
    else:
        perturbation = {}
    return run_confirmation(frozen, perturbation, contract)


def validate_confirmation_result(
    confirmation: Mapping[str, Any], contract: V9Contract
) -> dict[str, Any]:
    """Strictly rederive every confirmation result field from its perturbation."""

    if not isinstance(confirmation, Mapping):
        raise TypeError("confirmation must be a mapping")
    supplied = dict(confirmation)
    if supplied.get("config_sha256") != canonical_sha256(supplied):
        raise ValueError("confirmation result self-hash mismatch")
    selected = {
        "selected_candidate_id": supplied.get("selected_candidate_id"),
        "selected_candidate_run_id": supplied.get("selected_candidate_run_id"),
        "selected_parent_id": supplied.get("selected_parent_id"),
        "selected_parent_run_id": supplied.get("selected_parent_run_id"),
        "candidate_policy": supplied.get("candidate_policy"),
        "candidate_lineage_sha256": supplied.get("candidate_lineage_sha256"),
        "portfolio_status": (
            "CLOSED_NO_ENSEMBLE_GAIN"
            if supplied.get("status") == "NOT_RUN_UPSTREAM_CLOSED"
            else "PROMOTE_V9_LGB_SLOT"
        ),
        "task7_evidence_sha256": supplied.get("task7_evidence_sha256"),
    }
    perturbation = supplied.get("perturbation")
    if selected["portfolio_status"] == "PROMOTE_V9_LGB_SLOT" and not isinstance(
        perturbation, Mapping
    ):
        raise ValueError("confirmation result lacks full perturbation content")
    expected = run_confirmation(
        selected,
        {} if perturbation is None else perturbation,
        contract,
    )
    if supplied != expected:
        raise ValueError("confirmation result differs from recomputed perturbation")
    return expected


def _atomic_json(payload: Mapping[str, Any], path: Path) -> None:
    if path.exists():
        raise FileExistsError(f"confirmation evidence already exists: {path}")
    if path.is_symlink() or path.parent.is_symlink():
        raise ValueError("confirmation destination contains a symbolic link")
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False
    ) as handle:
        handle.write(encoded)
        temporary = Path(handle.name)
    try:
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def execute_confirmation(
    seed: int,
    report_dir: Path,
    *,
    root: Path = Path("."),
) -> dict[str, Any]:
    if seed != FROZEN_CONFIRMATION_SEED:
        raise ValueError("confirmation seed differs from frozen seed 20260719")
    root = Path(root).absolute()
    report_dir = _absolute(Path(report_dir), root)
    if report_dir != (root / "reports/analysis_runs").absolute():
        raise ValueError("confirmation report directory must be reports/analysis_runs")
    contract = load_v9_contract(root / "configs/gbdt_v9_contract.json")
    task7 = load_signed_task7_evidence(report_dir, root=root)
    result = recompute_confirmation_from_task7(
        task7, seed=seed, contract=contract
    )
    _atomic_json(result, report_dir / CONFIRMATION_NAME)
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the frozen selected-policy V9 confirmation perturbation"
    )
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--report-dir", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=Path("."))
    args = parser.parse_args(argv)
    result = execute_confirmation(
        args.seed, args.report_dir, root=args.root
    )
    print(
        json.dumps(
            {
                "status": result["status"],
                "selected_candidate_id": result["selected_candidate_id"],
                "seed": result["seed"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "FROZEN_CONFIRMATION_SEED",
    "deterministic_day_block_perturbation",
    "execute_confirmation",
    "load_signed_task7_evidence",
    "recompute_confirmation_from_task7",
    "run_confirmation",
    "validate_confirmation_result",
]
