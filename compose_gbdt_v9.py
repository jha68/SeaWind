from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping

import numpy as np
import pandas as pd

from compose_gbdt_submission_v4 import (
    OOF_KEYS,
    SUBMISSION_KEYS,
    _normalize_oof as _normalize_v4_oof,
    _normalize_submission,
)
from evaluate_gbdt_v9 import (
    _normalize_oof as _normalize_metric_oof,
    pooled_official_delta,
)
from gbdt_v9 import V9Contract, V9PortfolioContract
from validation_gbdt_v3 import CAPACITY_KWH, TARGET_COLS


ROOT = Path(__file__).resolve().parent
SELECTION_PARTITIONS = ("F2", "F3")
FROZEN_HARD_COHORTS = MappingProxyType(
    {
        "g1_2023_12": ("kpx_group_1", "2023-12"),
        "g1_2024_01": ("kpx_group_1", "2024-01"),
        "g2_2023_12": ("kpx_group_2", "2023-12"),
        "g2_2024_01": ("kpx_group_2", "2024-01"),
        "g3_2023_11": ("kpx_group_3", "2023-11"),
        "g3_2024_01": ("kpx_group_3", "2024-01"),
    }
)


@dataclass(frozen=True)
class PortfolioComponents:
    anchor_oof: pd.DataFrame
    anchor_test: pd.DataFrame
    oof_by_run: Mapping[str, pd.DataFrame]
    test_by_run: Mapping[str, pd.DataFrame]
    target_weights: Mapping[str, Mapping[str, float]]
    lgb_slot_weights: Mapping[str, float]
    renormalization_allowed: bool
    contract_sha256: str
    oof_keys: tuple[str, ...] = tuple(OOF_KEYS)
    test_keys: tuple[str, ...] = tuple(SUBMISSION_KEYS)


def _freeze_nested_weights(
    weights: Mapping[str, Mapping[str, float]],
) -> Mapping[str, Mapping[str, float]]:
    return MappingProxyType(
        {
            target: MappingProxyType(dict(component_weights))
            for target, component_weights in weights.items()
        }
    )


def _validate_frozen_weights(contract: V9PortfolioContract) -> None:
    if not isinstance(contract, V9PortfolioContract):
        raise TypeError("contract must be a V9PortfolioContract")
    if contract.renormalization_allowed is not False:
        raise ValueError("V9 LGB-slot renormalization is forbidden")
    if set(contract.lgb_slot_weights) != set(TARGET_COLS) or set(
        contract.target_weights
    ) != set(TARGET_COLS):
        raise ValueError("portfolio contract must contain every frozen target")
    component_ids = set(contract.components)
    incumbent = contract.incumbent_lgb_run_id
    if incumbent not in component_ids:
        raise ValueError("incumbent LGB component is absent from the portfolio")
    for target in TARGET_COLS:
        weights = contract.target_weights[target]
        if set(weights) != component_ids:
            raise ValueError("target component weights differ from the frozen set")
        values = np.asarray(list(weights.values()), dtype=float)
        if (
            not np.isfinite(values).all()
            or (values < 0.0).any()
            or not np.isclose(values.sum(), 1.0, rtol=0.0, atol=1e-15)
        ):
            raise ValueError("frozen component weights must be finite and sum to one")
        if float(weights[incumbent]) != float(contract.lgb_slot_weights[target]):
            raise ValueError("LGB slot weight differs from the frozen target weight")
        for run_id, component in contract.components.items():
            if (
                component["family"] == "lightgbm"
                and run_id != incumbent
                and float(weights[run_id]) != 0.0
            ):
                raise ValueError("only the frozen incumbent LGB slot may carry weight")


def _contract_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def _read_csv(path: Path, label: str) -> pd.DataFrame:
    path = Path(path)
    try:
        return pd.read_csv(path, encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError, pd.errors.ParserError) as error:
        raise ValueError(f"invalid frozen portfolio CSV: {path}") from error


def _normalize_bounded_oof(frame: pd.DataFrame, label: str) -> pd.DataFrame:
    normalized = _normalize_v4_oof(frame, label)
    capacity = normalized["target"].map(CAPACITY_KWH)
    if capacity.isna().any():
        raise ValueError(f"{label}: OOF contains an unknown target")
    if (
        normalized["prediction"].lt(0.0)
        | normalized["prediction"].gt(capacity)
    ).any():
        raise ValueError(f"{label}: OOF prediction violates the capacity clip")
    normalized["capacity"] = capacity.astype(float)
    return normalized


def _assert_oof_parity(
    anchor: pd.DataFrame, candidate: pd.DataFrame, label: str
) -> None:
    if not candidate.loc[:, OOF_KEYS].equals(anchor.loc[:, OOF_KEYS]):
        raise ValueError(f"{label}: canonical OOF keys differ from the anchor")
    if not np.array_equal(
        candidate["actual"].to_numpy(dtype=float),
        anchor["actual"].to_numpy(dtype=float),
    ):
        raise ValueError(f"{label}: OOF actual values differ from the anchor")


def _assert_test_parity(
    anchor: pd.DataFrame, candidate: pd.DataFrame, label: str
) -> None:
    if not candidate.loc[:, SUBMISSION_KEYS].equals(anchor.loc[:, SUBMISSION_KEYS]):
        raise ValueError(f"{label}: canonical test keys differ from the anchor")


def _validate_anchor_reconstruction(
    anchor_oof: pd.DataFrame,
    anchor_test: pd.DataFrame,
    oof_by_run: Mapping[str, pd.DataFrame],
    test_by_run: Mapping[str, pd.DataFrame],
    contract: V9PortfolioContract,
) -> None:
    for target in TARGET_COLS:
        target_mask = anchor_oof["target"].eq(target)
        reconstructed_oof = sum(
            oof_by_run[run_id].loc[target_mask, "prediction"].to_numpy(dtype=float)
            * float(weight)
            for run_id, weight in contract.target_weights[target].items()
        )
        reconstructed_oof = np.clip(
            reconstructed_oof, 0.0, float(CAPACITY_KWH[target])
        )
        if not np.allclose(
            reconstructed_oof,
            anchor_oof.loc[target_mask, "prediction"].to_numpy(dtype=float),
            rtol=0.0,
            atol=1e-9,
        ):
            raise ValueError("frozen OOF anchor does not reconcile to component weights")
        reconstructed_test = sum(
            test_by_run[run_id][target].to_numpy(dtype=float) * float(weight)
            for run_id, weight in contract.target_weights[target].items()
        )
        reconstructed_test = np.clip(
            reconstructed_test, 0.0, float(CAPACITY_KWH[target])
        )
        if not np.allclose(
            reconstructed_test,
            anchor_test[target].to_numpy(dtype=float),
            rtol=0.0,
            atol=1e-9,
        ):
            raise ValueError("frozen test anchor does not reconcile to component weights")


def load_frozen_portfolio_components(
    contract: V9PortfolioContract,
) -> PortfolioComponents:
    _validate_frozen_weights(contract)
    anchor_oof = _normalize_bounded_oof(
        _read_csv(_contract_path(contract.anchor_oof_path), "portfolio anchor OOF"),
        "portfolio anchor OOF",
    )
    anchor_test = _normalize_submission(
        _read_csv(_contract_path(contract.anchor_test_path), "portfolio anchor test"),
        "portfolio anchor test",
    )
    oof_by_run: dict[str, pd.DataFrame] = {}
    test_by_run: dict[str, pd.DataFrame] = {}
    for run_id, component in contract.components.items():
        component_oof = _normalize_bounded_oof(
            _read_csv(_contract_path(component["oof_path"]), f"{run_id} OOF"),
            f"{run_id} OOF",
        )
        component_test = _normalize_submission(
            _read_csv(_contract_path(component["test_path"]), f"{run_id} test"),
            f"{run_id} test",
        )
        _assert_oof_parity(anchor_oof, component_oof, run_id)
        _assert_test_parity(anchor_test, component_test, run_id)
        oof_by_run[run_id] = component_oof
        test_by_run[run_id] = component_test
    _validate_anchor_reconstruction(
        anchor_oof, anchor_test, oof_by_run, test_by_run, contract
    )
    return PortfolioComponents(
        anchor_oof=anchor_oof,
        anchor_test=anchor_test,
        oof_by_run=MappingProxyType(oof_by_run),
        test_by_run=MappingProxyType(test_by_run),
        target_weights=_freeze_nested_weights(contract.target_weights),
        lgb_slot_weights=MappingProxyType(dict(contract.lgb_slot_weights)),
        renormalization_allowed=contract.renormalization_allowed,
        contract_sha256=contract.config_sha256,
    )


def _validate_component_contract(
    components: PortfolioComponents, contract: V9PortfolioContract
) -> None:
    if not isinstance(components, PortfolioComponents):
        raise TypeError("anchor_components must be PortfolioComponents")
    _validate_frozen_weights(contract)
    if (
        components.contract_sha256 != contract.config_sha256
        or components.renormalization_allowed is not False
        or dict(components.lgb_slot_weights) != dict(contract.lgb_slot_weights)
        or {
            target: dict(weights)
            for target, weights in components.target_weights.items()
        }
        != {
            target: dict(weights)
            for target, weights in contract.target_weights.items()
        }
    ):
        raise ValueError("portfolio components differ from the frozen contract")
    if set(components.oof_by_run) != set(contract.components) or set(
        components.test_by_run
    ) != set(contract.components):
        raise ValueError("portfolio component set differs from the frozen contract")
    anchor_oof = _normalize_bounded_oof(components.anchor_oof, "portfolio anchor")
    anchor_test = _normalize_submission(components.anchor_test, "portfolio anchor")
    normalized_oof: dict[str, pd.DataFrame] = {}
    normalized_test: dict[str, pd.DataFrame] = {}
    for run_id in contract.components:
        normalized_oof[run_id] = _normalize_bounded_oof(
            components.oof_by_run[run_id], run_id
        )
        normalized_test[run_id] = _normalize_submission(
            components.test_by_run[run_id], run_id
        )
        _assert_oof_parity(anchor_oof, normalized_oof[run_id], run_id)
        _assert_test_parity(anchor_test, normalized_test[run_id], run_id)
    _validate_anchor_reconstruction(
        anchor_oof, anchor_test, normalized_oof, normalized_test, contract
    )


def replace_lgb_slot_oof(
    anchor_components: PortfolioComponents,
    candidate_lgb: pd.DataFrame,
    contract: V9PortfolioContract,
) -> pd.DataFrame:
    _validate_component_contract(anchor_components, contract)
    anchor = _normalize_bounded_oof(anchor_components.anchor_oof, "portfolio anchor")
    incumbent = _normalize_bounded_oof(
        anchor_components.oof_by_run[contract.incumbent_lgb_run_id],
        "incumbent LGB",
    )
    candidate = _normalize_bounded_oof(candidate_lgb, "candidate LGB")
    _assert_oof_parity(anchor, incumbent, "incumbent LGB")
    _assert_oof_parity(anchor, candidate, "candidate LGB")
    component_frames: dict[str, pd.DataFrame] = {}
    for run_id, frame in anchor_components.oof_by_run.items():
        normalized = _normalize_bounded_oof(frame, run_id)
        _assert_oof_parity(anchor, normalized, run_id)
        component_frames[run_id] = normalized

    result = anchor.loc[:, [*OOF_KEYS, "actual", "capacity"]].copy()
    result["anchor_prediction"] = anchor["prediction"].to_numpy(dtype=float)
    for run_id, frame in component_frames.items():
        result[f"{run_id}_prediction"] = frame["prediction"].to_numpy(dtype=float)
    result["candidate_lgb_prediction"] = candidate["prediction"].to_numpy(
        dtype=float
    )
    weights = result["target"].map(contract.lgb_slot_weights).astype(float)
    result["lgb_slot_weight"] = weights
    raw = result["anchor_prediction"].to_numpy(dtype=float) + weights.to_numpy(
        dtype=float
    ) * (
        result["candidate_lgb_prediction"].to_numpy(dtype=float)
        - incumbent["prediction"].to_numpy(dtype=float)
    )
    result["prediction"] = np.clip(
        raw, 0.0, result["capacity"].to_numpy(dtype=float)
    )
    return result


def replace_lgb_slot_test(
    anchor_components: PortfolioComponents,
    candidate_lgb: pd.DataFrame,
    contract: V9PortfolioContract,
) -> pd.DataFrame:
    _validate_component_contract(anchor_components, contract)
    anchor = _normalize_submission(anchor_components.anchor_test, "portfolio anchor")
    incumbent = _normalize_submission(
        anchor_components.test_by_run[contract.incumbent_lgb_run_id],
        "incumbent LGB",
    )
    candidate = _normalize_submission(candidate_lgb, "candidate LGB")
    _assert_test_parity(anchor, incumbent, "incumbent LGB")
    _assert_test_parity(anchor, candidate, "candidate LGB")
    result = anchor.loc[:, SUBMISSION_KEYS].copy()
    for target in TARGET_COLS:
        raw = anchor[target].to_numpy(dtype=float) + float(
            contract.lgb_slot_weights[target]
        ) * (
            candidate[target].to_numpy(dtype=float)
            - incumbent[target].to_numpy(dtype=float)
        )
        result[target] = np.clip(raw, 0.0, float(CAPACITY_KWH[target]))
    return result.loc[:, [*SUBMISSION_KEYS, *TARGET_COLS]]


def _stage_values(frame: pd.DataFrame) -> pd.Series:
    return frame["fold_id"].astype(str).str.extract(r"-(F[123])$", expand=False)


def _validate_portfolio_rows(frame: pd.DataFrame, label: str) -> pd.DataFrame:
    normalized = _normalize_metric_oof(frame, label, require_f1=False)
    stages = _stage_values(normalized)
    expected_prefix = normalized["target"].map(
        {
            "kpx_group_1": "G12",
            "kpx_group_2": "G12",
            "kpx_group_3": "G3",
        }
    )
    expected_fold = expected_prefix + "-" + stages
    if stages.isna().any() or not normalized["fold_id"].astype(str).eq(
        expected_fold
    ).all():
        raise ValueError(f"{label}: fold IDs differ from frozen target roles")
    return normalized


def _matched_portfolio_rows(
    anchor_rows: pd.DataFrame, candidate_rows: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    anchor = _validate_portfolio_rows(anchor_rows, "portfolio anchor")
    candidate = _validate_portfolio_rows(candidate_rows, "portfolio candidate")
    if not candidate.loc[:, OOF_KEYS].equals(anchor.loc[:, OOF_KEYS]):
        raise ValueError("candidate and anchor canonical evaluation keys differ")
    if not np.array_equal(
        candidate["actual"].to_numpy(dtype=float),
        anchor["actual"].to_numpy(dtype=float),
    ):
        raise ValueError("candidate and anchor actual values differ")
    return anchor, candidate


def evaluate_portfolio_gate(
    anchor: pd.DataFrame,
    candidate: pd.DataFrame,
    contract: V9Contract,
) -> dict[str, Any]:
    if not isinstance(contract, V9Contract):
        raise TypeError("contract must be a V9Contract")
    anchor_full, candidate_full = _matched_portfolio_rows(anchor, candidate)
    anchor_stages = _stage_values(anchor_full)
    candidate_stages = _stage_values(candidate_full)
    selection_mask = anchor_stages.isin(SELECTION_PARTITIONS)
    if not selection_mask.any() or not selection_mask.equals(
        candidate_stages.isin(SELECTION_PARTITIONS)
    ):
        raise ValueError("portfolio gate requires matched F2/F3 rows")
    anchor_selection = anchor_full.loc[selection_mask].reset_index(drop=True)
    candidate_selection = candidate_full.loc[selection_mask].reset_index(drop=True)
    selection_stages = _stage_values(anchor_selection)
    for stage in SELECTION_PARTITIONS:
        stage_rows = anchor_selection.loc[selection_stages.eq(stage)]
        if set(stage_rows["target"]) != set(TARGET_COLS):
            raise ValueError(
                f"portfolio gate requires {stage} rows for every frozen target"
            )

    fold_deltas: dict[str, dict[str, float]] = {}
    for stage in SELECTION_PARTITIONS:
        mask = selection_stages.eq(stage)
        fold_deltas[stage] = pooled_official_delta(
            anchor_selection.loc[mask], candidate_selection.loc[mask]
        )
    pooled_delta = pooled_official_delta(anchor_selection, candidate_selection)
    target_metric_deltas = {
        target: pooled_official_delta(
            anchor_selection.loc[anchor_selection["target"].eq(target)],
            candidate_selection.loc[candidate_selection["target"].eq(target)],
        )
        for target in TARGET_COLS
    }
    target_deltas = {
        target: metrics["official_score_delta"]
        for target, metrics in target_metric_deltas.items()
    }

    month = anchor_selection["forecast_kst_dtm"].dt.strftime("%Y-%m")
    hard_cohort_metric_deltas: dict[str, dict[str, float]] = {}
    for cohort, (target, year_month) in FROZEN_HARD_COHORTS.items():
        mask = anchor_selection["target"].eq(target) & month.eq(year_month)
        if mask.any():
            hard_cohort_metric_deltas[cohort] = pooled_official_delta(
                anchor_selection.loc[mask], candidate_selection.loc[mask]
            )
    hard_cohort_deltas = {
        cohort: metrics["official_score_delta"]
        for cohort, metrics in hard_cohort_metric_deltas.items()
    }
    gate = contract.portfolio_gate
    gates = {
        "f2_total": bool(
            fold_deltas["F2"]["official_score_delta"] >= gate["f2_total_min"]
        ),
        "f3_total": bool(
            fold_deltas["F3"]["official_score_delta"] >= gate["f3_total_min"]
        ),
        "pooled_total": bool(
            pooled_delta["official_score_delta"] >= gate["pooled_total_min"]
        ),
        "pooled_ficr": bool(
            pooled_delta["official_ficr_delta"] >= gate["pooled_ficr_min"]
        ),
        "worst_target": bool(
            min(target_deltas.values()) >= gate["worst_target_min"]
        ),
        "worst_hard_cohort": bool(
            hard_cohort_deltas
            and min(hard_cohort_deltas.values())
            >= gate["worst_hard_cohort_min"]
        ),
        "volume": bool(
            pooled_delta["prediction_volume_abs_shift"] <= gate["volume_abs_max"]
        ),
        "clipping": True,
        "evaluation_key_parity": True,
    }
    return {
        "status": (
            "PROMOTE_V9_LGB_SLOT"
            if all(gates.values())
            else "CLOSED_NO_ENSEMBLE_GAIN"
        ),
        "selection_partitions": SELECTION_PARTITIONS,
        "metric_combination": "POOLED_CANONICAL_ROWS",
        "selection_row_count": int(len(anchor_selection)),
        "gates": gates,
        "fold_deltas": fold_deltas,
        "pooled_delta": pooled_delta,
        "target_deltas": target_deltas,
        "target_metric_deltas": target_metric_deltas,
        "hard_cohort_deltas": hard_cohort_deltas,
        "hard_cohort_metric_deltas": hard_cohort_metric_deltas,
        "full_history_descriptive_delta": pooled_official_delta(
            anchor_full, candidate_full
        ),
        "portfolio_gate": dict(gate),
        "contract_sha256": contract.config_sha256,
    }


def _summary_rows(decision: Mapping[str, Any]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    def append(scope: str, name: str, metrics: Mapping[str, Any], passed: bool) -> None:
        rows.append(
            {
                "scope": scope,
                "name": name,
                **{
                    key: metrics[key]
                    for key in (
                        "official_score_delta",
                        "official_ficr_delta",
                        "official_one_minus_nmae_delta",
                        "official_nmae_delta",
                        "prediction_volume_ratio",
                        "prediction_volume_abs_shift",
                        "official_eval_rows",
                    )
                },
                "passed": bool(passed),
            }
        )

    append(
        "FOLD",
        "F2",
        decision["fold_deltas"]["F2"],
        decision["gates"]["f2_total"],
    )
    append(
        "FOLD",
        "F3",
        decision["fold_deltas"]["F3"],
        decision["gates"]["f3_total"],
    )
    append(
        "POOLED",
        "F2+F3",
        decision["pooled_delta"],
        decision["gates"]["pooled_total"]
        and decision["gates"]["pooled_ficr"]
        and decision["gates"]["volume"],
    )
    target_minimum = float(decision["portfolio_gate"]["worst_target_min"])
    for target, metrics in decision["target_metric_deltas"].items():
        append(
            "TARGET",
            target,
            metrics,
            float(metrics["official_score_delta"]) >= target_minimum,
        )
    cohort_minimum = float(decision["portfolio_gate"]["worst_hard_cohort_min"])
    for cohort, metrics in decision["hard_cohort_metric_deltas"].items():
        append(
            "HARD_COHORT",
            cohort,
            metrics,
            float(metrics["official_score_delta"]) >= cohort_minimum,
        )
    return pd.DataFrame(rows)


def _reject_submission_path(path: Path) -> None:
    if any(
        "submit" in part.casefold() or "submission" in part.casefold()
        for part in path.parts
    ):
        raise ValueError("submission-format output is disabled for V9 portfolio composition")


def write_portfolio_evidence(
    rows: pd.DataFrame,
    decision: Mapping[str, Any],
    row_parquet_path: Path,
    summary_csv_path: Path,
) -> pd.DataFrame:
    row_path = Path(row_parquet_path)
    summary_path = Path(summary_csv_path)
    _reject_submission_path(row_path)
    _reject_submission_path(summary_path)
    if row_path.suffix != ".parquet" or summary_path.suffix != ".csv":
        raise ValueError("portfolio evidence requires local parquet rows and CSV summary")
    if not isinstance(decision, Mapping) or decision.get("status") not in {
        "PROMOTE_V9_LGB_SLOT",
        "CLOSED_NO_ENSEMBLE_GAIN",
    }:
        raise ValueError("portfolio decision is invalid")
    _validate_portfolio_rows(rows, "portfolio evidence rows")
    summary = _summary_rows(decision)
    row_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    rows.to_parquet(row_path, index=False)
    summary.to_csv(summary_path, index=False)
    return summary


__all__ = [
    "PortfolioComponents",
    "evaluate_portfolio_gate",
    "load_frozen_portfolio_components",
    "replace_lgb_slot_oof",
    "replace_lgb_slot_test",
    "write_portfolio_evidence",
]
