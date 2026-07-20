from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from analyze_gbdt_v91 import pooled_metric_delta
from gbdt_v91 import (
    V91Candidate,
    V91Contract,
    assert_zero_fit_module,
    load_v91_catalog,
    load_v91_contract,
)


SLOT_WEIGHTS = {
    "kpx_group_1": 0.20,
    "kpx_group_2": 0.50,
    "kpx_group_3": 0.05,
}
HARD_COHORTS = {
    "g1_2023_12": ("kpx_group_1", "2023-12"),
    "g1_2024_01": ("kpx_group_1", "2024-01"),
    "g2_2023_12": ("kpx_group_2", "2023-12"),
    "g2_2024_01": ("kpx_group_2", "2024-01"),
    "g3_2023_11": ("kpx_group_3", "2023-11"),
    "g3_2024_01": ("kpx_group_3", "2024-01"),
}


def _stage(rows: pd.DataFrame) -> pd.Series:
    if "stage_id" in rows:
        result = rows["stage_id"].astype(str)
    else:
        result = rows["fold_id"].astype(str).str.extract(
            r"(F[123])$", expand=False
        )
    if result.isna().any() or not result.isin(["F1", "F2", "F3"]).all():
        raise ValueError("invalid V9.1 stage")
    return result


def _required_rows(rows: pd.DataFrame) -> pd.DataFrame:
    required = {
        "target",
        "fold_id",
        "forecast_kst_dtm",
        "actual",
        "capacity",
        "anchor_prediction",
        "incumbent_lgb_prediction",
        "c5_lgb_prediction",
        "c6_lgb_prediction",
    }
    missing = sorted(required.difference(rows.columns))
    if missing:
        raise ValueError(f"missing composition columns: {missing}")
    result = rows.copy()
    result["forecast_kst_dtm"] = pd.to_datetime(result["forecast_kst_dtm"])
    result["stage_id"] = _stage(result)
    if result.duplicated(["target", "fold_id", "forecast_kst_dtm"]).any():
        raise ValueError("duplicate composition OOF key")
    return result.reset_index(drop=True)


def external_policy_lgb(rows: pd.DataFrame) -> pd.Series:
    normalized = _required_rows(rows)
    result = normalized["c5_lgb_prediction"].astype(float).copy()
    f3 = normalized["stage_id"].eq("F3")
    if normalized.loc[f3, "c6_lgb_prediction"].isna().any():
        raise ValueError("C6 F3 prediction is missing")
    if normalized.loc[~f3, "c6_lgb_prediction"].notna().any():
        raise ValueError("C6 evidence outside F3 is forbidden")
    result.loc[f3] = normalized.loc[f3, "c6_lgb_prediction"].to_numpy(dtype=float)
    result.name = "external_policy_lgb_prediction"
    return result


def _portfolio_from_lgb(rows: pd.DataFrame, candidate_lgb: pd.Series) -> pd.Series:
    weights = rows["target"].map(SLOT_WEIGHTS)
    if weights.isna().any():
        raise ValueError("unknown target in composition")
    raw = rows["anchor_prediction"].to_numpy(dtype=float) + weights.to_numpy(
        dtype=float
    ) * (
        candidate_lgb.to_numpy(dtype=float)
        - rows["incumbent_lgb_prediction"].to_numpy(dtype=float)
    )
    return pd.Series(
        np.clip(raw, 0.0, rows["capacity"].to_numpy(dtype=float)),
        index=rows.index,
        name="prediction",
    )


def compose_candidate(rows: pd.DataFrame, candidate: V91Candidate) -> pd.Series:
    normalized = _required_rows(rows)
    if not isinstance(candidate, V91Candidate):
        raise TypeError("candidate must be V91Candidate")
    external = external_policy_lgb(normalized)
    candidate_lgb = normalized["incumbent_lgb_prediction"].astype(float).copy()
    policies = {
        "kpx_group_1": candidate.g1_policy,
        "kpx_group_2": candidate.g2_policy,
        "kpx_group_3": candidate.g3_policy,
    }
    for target, policy in policies.items():
        mask = normalized["target"].eq(target)
        incumbent = normalized.loc[mask, "incumbent_lgb_prediction"].to_numpy(
            dtype=float
        )
        ext = external.loc[mask].to_numpy(dtype=float)
        if policy == "incumbent":
            values = incumbent
        elif policy == "external_policy":
            values = ext
        elif policy == "shrink_lgb_component":
            if target != "kpx_group_2" or candidate.g2_lambda is None:
                raise ValueError("shrink policy is only valid for frozen G2 lambda")
            values = incumbent + float(candidate.g2_lambda) * (ext - incumbent)
        elif policy == "cap_lgb_component_delta":
            if target != "kpx_group_2" or candidate.g2_lgb_delta_cap_capacity is None:
                raise ValueError("cap policy is only valid for frozen G2 cap")
            cap = float(candidate.g2_lgb_delta_cap_capacity) * normalized.loc[
                mask, "capacity"
            ].to_numpy(dtype=float)
            values = incumbent + np.clip(ext - incumbent, -cap, cap)
        else:
            raise ValueError(f"unknown composition policy: {policy}")
        candidate_lgb.loc[mask] = values
    prediction = _portfolio_from_lgb(normalized, candidate_lgb)
    if candidate.candidate_id == "P1":
        g2 = normalized["target"].eq("kpx_group_2")
        if not np.array_equal(
            prediction.loc[g2].to_numpy(dtype=float),
            normalized.loc[g2, "anchor_prediction"].to_numpy(dtype=float),
        ):
            raise ValueError("P1 must preserve G2 anchor exactly")
    if candidate.candidate_id == "P3":
        g2 = normalized["target"].eq("kpx_group_2")
        bound = float(candidate.effective_portfolio_delta_cap_capacity or 0.0)
        delta = np.abs(
            prediction.loc[g2].to_numpy(dtype=float)
            - normalized.loc[g2, "anchor_prediction"].to_numpy(dtype=float)
        )
        if (
            delta
            > bound * normalized.loc[g2, "capacity"].to_numpy(dtype=float) + 1e-9
        ).any():
            raise ValueError("P3 effective portfolio cap violated")
    return prediction


def compose_s1_g3_mos_off(rows: pd.DataFrame) -> pd.Series:
    normalized = _required_rows(rows)
    candidate_lgb = external_policy_lgb(normalized)
    g3_f3 = normalized["target"].eq("kpx_group_3") & normalized[
        "stage_id"
    ].eq("F3")
    candidate_lgb.loc[g3_f3] = normalized.loc[
        g3_f3, "c5_lgb_prediction"
    ].to_numpy(dtype=float)
    return _portfolio_from_lgb(normalized, candidate_lgb)


def _scope_rows(rows: pd.DataFrame) -> list[tuple[str, str, pd.DataFrame]]:
    work = rows.copy()
    work["year_month"] = work["forecast_kst_dtm"].dt.strftime("%Y-%m")
    scopes: list[tuple[str, str, pd.DataFrame]] = [("all", "all", work)]
    for stage, part in work.groupby("stage_id", sort=True):
        scopes.append(("fold", str(stage), part))
    pooled = work.loc[work["stage_id"].isin(["F2", "F3"])]
    scopes.append(("pooled_confirmatory", "F2_F3", pooled))
    for target, part in work.groupby("target", sort=True):
        scopes.append(("target", str(target), part))
    for (target, stage), part in work.groupby(["target", "stage_id"], sort=True):
        scopes.append(("target_fold", f"{target}:{stage}", part))
    for target, part in pooled.groupby("target", sort=True):
        scopes.append(("target_pooled_confirmatory", f"{target}:F2_F3", part))
    for (target, month), part in work.groupby(["target", "year_month"], sort=True):
        scopes.append(("target_month", f"{target}:{month}", part))
    for cohort, (target, month) in HARD_COHORTS.items():
        part = work.loc[
            work["target"].eq(target) & work["year_month"].eq(month)
        ]
        if not part.empty:
            scopes.append(("hard_cohort", cohort, part))
    return scopes


def _evaluate_prediction(
    rows: pd.DataFrame,
    prediction: pd.Series,
    *,
    candidate_id: str,
    evaluation_kind: str,
    baseline_prediction: pd.Series | None = None,
    comparison_baseline: str = "P0",
) -> pd.DataFrame:
    normalized = _required_rows(rows)
    work = normalized.copy()
    work["before_prediction"] = (
        normalized["anchor_prediction"].to_numpy(dtype=float)
        if baseline_prediction is None
        else baseline_prediction.to_numpy(dtype=float)
    )
    work["after_prediction"] = prediction.to_numpy(dtype=float)
    correction = work["after_prediction"] - work["before_prediction"]
    records: list[dict[str, Any]] = []
    for scope_type, scope_value, part in _scope_rows(work):
        metrics = pooled_metric_delta(part)
        stage_source = "C5_F1_F2__C6_F3"
        if scope_type == "fold":
            stage_source = "C6" if scope_value == "F3" else "C5"
        records.append(
            {
                "candidate_id": candidate_id,
                "evaluation_kind": evaluation_kind,
                "selection_eligible": evaluation_kind == "primary",
                "comparison_baseline": comparison_baseline,
                "scope_type": scope_type,
                "scope_value": scope_value,
                "external_lgb_source": (
                    "NONE" if candidate_id == "P0" else stage_source
                ),
                "policy_lineage": (
                    "PRIMARY_FROZEN_P0_P3"
                    if evaluation_kind == "primary"
                    else "EXPLORATORY_NEXT_LINEAGE"
                ),
                "all_row_count": int(len(part)),
                "max_abs_portfolio_correction_rate": float(
                    np.max(
                        correction.loc[part.index].abs().to_numpy(dtype=float)
                        / part["capacity"].to_numpy(dtype=float),
                        initial=0.0,
                    )
                ),
                **metrics,
            }
        )
    return pd.DataFrame(records)


def evaluate_composition_catalog(
    rows: pd.DataFrame, catalog: Sequence[V91Candidate]
) -> pd.DataFrame:
    normalized = _required_rows(rows)
    if [candidate.candidate_id for candidate in catalog] != ["P0", "P1", "P2", "P3"]:
        raise ValueError("primary catalog must contain exactly P0-P3")
    records = [
        _evaluate_prediction(
            normalized,
            compose_candidate(normalized, candidate),
            candidate_id=candidate.candidate_id,
            evaluation_kind="primary",
        )
        for candidate in catalog
    ]
    return pd.concat(records, ignore_index=True)


def evaluate_s1_sensitivity(rows: pd.DataFrame) -> pd.DataFrame:
    normalized = _required_rows(rows)
    s1 = compose_s1_g3_mos_off(normalized)
    full_external = _portfolio_from_lgb(normalized, external_policy_lgb(normalized))
    versus_p0 = _evaluate_prediction(
        normalized,
        s1,
        candidate_id="S1_G3_MOS_OFF",
        evaluation_kind="sensitivity",
        comparison_baseline="P0",
    )
    versus_full = _evaluate_prediction(
        normalized,
        s1,
        candidate_id="S1_G3_MOS_OFF",
        evaluation_kind="sensitivity",
        baseline_prediction=full_external,
        comparison_baseline="PREQUENTIAL_FULL_EXTERNAL",
    )
    return pd.concat([versus_p0, versus_full], ignore_index=True)


def _metric_row(
    metrics: pd.DataFrame, candidate: str, scope_type: str, scope_value: str
) -> pd.Series:
    rows = metrics.loc[
        metrics["candidate_id"].eq(candidate)
        & metrics["scope_type"].eq(scope_type)
        & metrics["scope_value"].eq(scope_value)
    ]
    if len(rows) != 1:
        raise ValueError(
            f"expected one metric row for {candidate}/{scope_type}/{scope_value}"
        )
    return rows.iloc[0]


def apply_exploratory_screen(
    metrics: pd.DataFrame, contract: V91Contract | Any
) -> dict[str, Any]:
    thresholds = contract.exploratory_screen
    results: dict[str, dict[str, Any]] = {}
    for candidate in ("P1", "P2", "P3"):
        f2 = _metric_row(metrics, candidate, "fold", "F2")
        f3 = _metric_row(metrics, candidate, "fold", "F3")
        pooled = _metric_row(metrics, candidate, "pooled_confirmatory", "F2_F3")
        target_rows = metrics.loc[
            metrics["candidate_id"].eq(candidate)
            & metrics["scope_type"].eq("target")
        ]
        hard_rows = metrics.loc[
            metrics["candidate_id"].eq(candidate)
            & metrics["scope_type"].eq("hard_cohort")
        ]
        g2_dec = _metric_row(metrics, candidate, "hard_cohort", "g2_2023_12")
        all_row = _metric_row(metrics, candidate, "all", "all")
        checks = {
            "f2_total": float(f2["official_score_delta"])
            >= float(thresholds["f2_total_min"]),
            "f3_total": float(f3["official_score_delta"])
            >= float(thresholds["f3_total_min"]),
            "pooled_total": float(pooled["official_score_delta"])
            >= float(thresholds["pooled_total_min"]),
            "pooled_ficr": float(pooled["official_ficr_delta"])
            >= float(thresholds["pooled_ficr_min"]),
            "pooled_one_minus_nmae": float(
                pooled["official_one_minus_nmae_delta"]
            )
            >= float(thresholds["pooled_one_minus_nmae_min"]),
            "worst_target": float(target_rows["official_score_delta"].min())
            >= float(thresholds["worst_target_min"]),
            "worst_hard_cohort": float(hard_rows["official_score_delta"].min())
            >= float(thresholds["worst_hard_cohort_min"]),
            "g2_2023_12_total": float(g2_dec["official_score_delta"])
            >= float(thresholds["g2_2023_12_total_min"]),
            "g2_2023_12_ficr": float(g2_dec["official_ficr_delta"])
            >= float(thresholds["g2_2023_12_ficr_min"]),
            "volume": abs(float(all_row["prediction_volume_ratio"]) - 1.0)
            <= float(thresholds["volume_abs_max"]),
        }
        results[candidate] = {
            "state": (
                "EXPLORATORY_REPAIR_SURVIVOR"
                if all(checks.values())
                else "EXPLORATORY_REPAIR_REJECTED"
            ),
            "failed_guards": sorted(
                name for name, passed in checks.items() if not passed
            ),
            "checks": checks,
            "pooled_total_delta": float(pooled["official_score_delta"]),
            "pooled_ficr_delta": float(pooled["official_ficr_delta"]),
            "max_abs_portfolio_correction_rate": float(
                all_row["max_abs_portfolio_correction_rate"]
            ),
        }
    survivors = [
        candidate
        for candidate in ("P2", "P3")
        if results[candidate]["state"] == "EXPLORATORY_REPAIR_SURVIVOR"
    ]
    if survivors:
        selected = sorted(
            survivors,
            key=lambda candidate: (
                -results[candidate]["pooled_total_delta"],
                -results[candidate]["pooled_ficr_delta"],
                results[candidate]["max_abs_portfolio_correction_rate"],
                candidate,
            ),
        )[0]
    elif results["P1"]["state"] == "EXPLORATORY_REPAIR_SURVIVOR":
        selected = "P1"
    else:
        selected = None
    return {
        "screen_state": "EXPLORATORY_ONLY",
        "selected_primary_candidate": selected,
        "candidates": results,
    }


def build_decision_axes(
    attribution: pd.DataFrame,
    screen: Mapping[str, Any],
    contract: V91Contract | Any,
) -> dict[str, Any]:
    c6_fold = attribution.loc[
        attribution["contrast"].eq("C6_MINUS_C5")
        & attribution["scope_type"].eq("fold")
        & attribution["scope_value"].eq("F3")
    ]
    if len(c6_fold) != 1:
        raise ValueError("C6-minus-C5 F3 global evidence is missing")
    c6_targets = attribution.loc[
        attribution["contrast"].eq("C6_MINUS_C5")
        & attribution["scope_type"].eq("target_fold")
        & attribution["scope_value"].astype(str).str.endswith(":F3")
    ].copy()
    if len(c6_targets) != 3:
        raise ValueError("C6-minus-C5 target-by-F3 evidence is incomplete")
    global_gate = contract.routing_gate["mos_globally_harmful"]
    target_gate = contract.routing_gate["mos_target_scope_regression"]
    global_harmful = (
        float(c6_fold.iloc[0]["official_score_delta"])
        <= float(global_gate["f3_total_max"])
        or float(c6_fold.iloc[0]["official_ficr_delta"])
        <= float(global_gate["f3_ficr_max"])
    )
    c6_targets["target"] = c6_targets["scope_value"].str.split(":").str[0]
    c6_targets["regressed"] = (
        c6_targets["official_score_delta"].astype(float)
        <= float(target_gate["worst_target_f3_total_max"])
    ) | (
        c6_targets["official_ficr_delta"].astype(float)
        <= float(target_gate["worst_target_f3_ficr_max"])
    )
    regressed = sorted(c6_targets.loc[c6_targets["regressed"], "target"])
    safe = sorted(c6_targets.loc[~c6_targets["regressed"], "target"])

    c5_target_fold = attribution.loc[
        attribution["contrast"].eq("C5_MINUS_V3")
        & attribution["scope_type"].eq("target_fold")
    ].copy()
    stable_positive: list[str] = []
    unstable: list[str] = []
    if not c5_target_fold.empty:
        c5_target_fold["target"] = c5_target_fold["scope_value"].str.split(":").str[0]
        for target, part in c5_target_fold.groupby("target"):
            if part["official_score_delta"].astype(float).ge(0.0).all():
                stable_positive.append(str(target))
            else:
                unstable.append(str(target))
    selected = screen.get("selected_primary_candidate")
    repair_state = {
        "P1": "G2_EXTERNAL_EXCLUDED",
        "P2": "G2_EXTERNAL_SHRINK_25_PERCENT",
        "P3": "G2_EXTERNAL_LGB_DELTA_CAP_1_PERCENT_C",
        None: "NO_PRIMARY_REPAIR_SURVIVOR",
    }[selected]
    return {
        "interaction_transfer_state": (
            "TARGET_FOLD_HETEROGENEOUS"
            if unstable
            else "STABLE_NONNEGATIVE_ALL_TARGET_FOLDS"
        ),
        "interaction_stable_targets": sorted(stable_positive),
        "interaction_unstable_targets": sorted(unstable),
        "mos_transfer_state": (
            "F3_GLOBAL_HARMFUL"
            if global_harmful
            else (
                "F3_GLOBAL_PASS_TARGET_SCOPED" if regressed else "F3_GLOBAL_AND_TARGET_PASS"
            )
        ),
        "mos_safe_targets": safe,
        "mos_regressed_targets": regressed,
        "g2_repair_state": repair_state,
        "selected_primary_candidate": selected,
        "g2_2023_12_attribution": "C5_INTERACTION_NOT_C6_MOS",
        "chronology_not_applicable": dict(
            contract.routing_gate["chronology_not_applicable"]
        ),
        "v92_transfer_recommendation": (
            "DO_NOT_TRANSFER_CURRENT_PACKAGE"
            if selected is None
            else "TRANSFER_BY_INDEPENDENT_INTERACTION_MOS_REPAIR_AXES_EXPLORATORY"
        ),
    }


def _load_base_rows(path: Path) -> pd.DataFrame:
    diagnostics = pd.read_parquet(path)
    if "contrast" in diagnostics:
        diagnostics = diagnostics.loc[
            diagnostics["contrast"].eq("C5_MINUS_V3")
        ].copy()
    return _required_rows(diagnostics)


def run_composition(
    contract_path: Path,
    catalog_path: Path,
    audit_path: Path,
    attribution_path: Path,
    row_diagnostics_path: Path,
    metrics_output: Path,
    sensitivity_output: Path,
    decision_output: Path,
) -> dict[str, Any]:
    contract = load_v91_contract(contract_path)
    catalog = load_v91_catalog(catalog_path, contract)
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    if audit.get("integrity_state") != "PASS":
        raise ValueError("V9.1 integrity audit did not pass")
    rows = _load_base_rows(row_diagnostics_path)
    metrics = evaluate_composition_catalog(rows, catalog)
    sensitivity = evaluate_s1_sensitivity(rows)
    attribution = pd.read_csv(attribution_path)
    screen = apply_exploratory_screen(metrics, contract)
    axes = build_decision_axes(attribution, screen, contract)
    decision = {
        "version": "gbdt_v91_decision_v2",
        "lifecycle_state": "ANALYSIS_COMPLETE_EXPLORATORY_ONLY",
        "predictive_state": (
            "EXPLORATORY_REPAIR_FOUND"
            if screen["selected_primary_candidate"]
            else "NO_REPAIR_FOUND"
        ),
        "operational_state": "PASS_ZERO_FIT_BUDGET",
        "provenance_state": "HOLD_KMA_PROVENANCE",
        "contract_sha256": contract.config_sha256,
        "primary_catalog": [candidate.candidate_id for candidate in catalog],
        "diagnostic_sensitivity": {
            "candidate_id": "S1_G3_MOS_OFF",
            "state": "EXPLORATORY_NEXT_LINEAGE",
            "selection_eligible": False,
        },
        "screen": screen,
        "decision_axes": axes,
    }
    metrics_output.parent.mkdir(parents=True, exist_ok=True)
    sensitivity_output.parent.mkdir(parents=True, exist_ok=True)
    decision_output.parent.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(metrics_output, index=False)
    sensitivity.to_csv(sensitivity_output, index=False)
    decision_output.write_text(
        json.dumps(decision, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return decision


def main() -> None:
    parser = argparse.ArgumentParser(description="Compose frozen V9.1 repair policies")
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--attribution", type=Path, required=True)
    parser.add_argument("--row-diagnostics", type=Path, required=True)
    parser.add_argument("--metrics-output", type=Path, required=True)
    parser.add_argument("--sensitivity-output", type=Path, required=True)
    parser.add_argument("--decision-output", type=Path, required=True)
    args = parser.parse_args()
    assert_zero_fit_module(Path(__file__))
    decision = run_composition(
        args.contract,
        args.catalog,
        args.audit,
        args.attribution,
        args.row_diagnostics,
        args.metrics_output,
        args.sensitivity_output,
        args.decision_output,
    )
    print(json.dumps(decision, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
