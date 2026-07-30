from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict, fields
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from seawind_portfolio.calibration import GateCalibration
from seawind_portfolio.cohorts import worst_eligible_cohort_delta
from seawind_portfolio.context import join_for_evaluation
from seawind_portfolio.decisions import (
    ParentSelectionRule,
    PolicyDecision,
    assign_submission_roles,
    choose_next_parent,
)
from seawind_portfolio.hashing import file_sha256
from seawind_portfolio.jsonio import atomic_write_json, canonical_json_bytes
from seawind_portfolio.policies import (
    PolicyArtifactPart,
    PolicyParts,
    seal_candidate_policy,
)
from seawind_portfolio.residual_decision import decide_residual_policy
from seawind_portfolio.scoring import score_official


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Seal the Cycle 2 residual Stage-4 decision."
    )
    parser.add_argument("--cycle-root", type=Path, required=True)
    parser.add_argument("--gate-calibration", type=Path, required=True)
    parser.add_argument("--cohort-schema", type=Path, required=True)
    parser.add_argument("--selection-contract", type=Path, required=True)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    return parser.parse_args()


def _calibration(path: Path) -> GateCalibration:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("sealed") is not True:
        raise ValueError("Cycle 2 decision requires sealed calibration")
    names = {field.name for field in fields(GateCalibration)}
    return GateCalibration(**{name: payload[name] for name in names})


def _paths(
    cycle_root: Path,
) -> dict[str, tuple[Path, Path, Path, Path]]:
    return {
        "F2": (
            cycle_root
            / "predictions"
            / "sealed"
            / "residual_f2_survivor.parquet",
            cycle_root
            / "predictions"
            / "sealed"
            / "residual_f2_parent_control.parquet",
            cycle_root
            / "inference_context"
            / "authorized"
            / "residual_f2_context.parquet",
            cycle_root
            / "evaluation_labels"
            / "restricted"
            / "residual_f2_labels.parquet",
        ),
        "F3": (
            cycle_root
            / "predictions"
            / "sealed"
            / "residual_f3_survivor.parquet",
            cycle_root
            / "predictions"
            / "sealed"
            / "residual_f3_parent_control.parquet",
            cycle_root
            / "inference_context"
            / "authorized"
            / "residual_f3_context.parquet",
            cycle_root
            / "evaluation_labels"
            / "restricted"
            / "residual_f3_labels.parquet",
        ),
        **{
            protocol: (
                cycle_root
                / "predictions"
                / "sealed"
                / f"residual_{protocol}_stability.parquet",
                cycle_root
                / "predictions"
                / "sealed"
                / f"residual_{protocol}_parent_control.parquet",
                cycle_root
                / "inference_context"
                / "authorized"
                / "residual_dual_context.parquet",
                cycle_root
                / "evaluation_labels"
                / "restricted"
                / "residual_dual_labels.parquet",
            )
            for protocol in ("canonical", "recent")
        },
    }


def _evaluated(
    paths: tuple[Path, Path, Path, Path],
    *,
    protocol_id: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    candidate_path, parent_path, context_path, label_path = paths
    context = pd.read_parquet(context_path)
    labels = pd.read_parquet(label_path)
    if protocol_id is not None:
        context = context.loc[
            context["protocol_id"].astype(str).eq(protocol_id)
        ]
        labels = labels.loc[
            labels["protocol_id"].astype(str).eq(protocol_id)
        ]
    return (
        join_for_evaluation(
            pd.read_parquet(candidate_path),
            context,
            labels,
        ),
        join_for_evaluation(
            pd.read_parquet(parent_path),
            context,
            labels,
        ),
    )


def _delta(candidate: pd.DataFrame, parent: pd.DataFrame) -> float:
    return (
        score_official(candidate).official_total
        - score_official(parent).official_total
    )


def _cohort_audit(
    evaluated: dict[str, tuple[pd.DataFrame, pd.DataFrame]],
    state: pd.DataFrame,
    schema: dict[str, object],
    calibration: GateCalibration,
) -> tuple[pd.DataFrame, float]:
    dimensions = schema["dimensions"]
    wind_boundaries = dimensions["wind_bin"]["boundaries"]
    cf_boundaries = dimensions["capacity_factor_bin"]["boundaries"]
    weather = state.loc[
        :,
        ["target", "forecast_kst_dtm", "gfs_wind_speed_10m"],
    ].drop_duplicates(["target", "forecast_kst_dtm"])
    key = ["protocol_id", "target", "fold_id", "forecast_kst_dtm"]
    rows: list[dict[str, object]] = []
    for stage_id, (candidate, parent) in evaluated.items():
        joined = parent.loc[
            :, [*key, "actual", "capacity", "is_official", "final_prediction"]
        ].merge(
            candidate.loc[:, [*key, "final_prediction"]],
            on=key,
            how="inner",
            suffixes=("_parent", "_candidate"),
            validate="one_to_one",
        )
        joined = joined.merge(
            weather,
            on=["target", "forecast_kst_dtm"],
            how="left",
            validate="many_to_one",
        )
        timestamp = pd.to_datetime(joined["forecast_kst_dtm"], errors="raise")
        joined["month"] = timestamp.dt.month.astype(str)
        joined["wind_bin"] = pd.cut(
            joined["gfs_wind_speed_10m"],
            wind_boundaries,
            right=False,
            include_lowest=True,
        ).astype(str)
        joined["capacity_factor_bin"] = pd.cut(
            joined["actual"] / joined["capacity"],
            cf_boundaries[:-1] + [float(cf_boundaries[-1]) + 1e-12],
            right=False,
            include_lowest=True,
        ).astype(str)
        joined["operational_day_id"] = (
            timestamp - pd.Timedelta(hours=1)
        ).dt.strftime("%Y-%m-%d")
        for target, target_rows in joined.groupby("target", sort=True):
            for dimension in ("month", "wind_bin", "capacity_factor_bin"):
                for value, group in target_rows.groupby(
                    dimension,
                    observed=True,
                ):
                    official = group.loc[group["is_official"].astype(bool)]
                    official_rows = int(len(official))
                    days = int(official["operational_day_id"].nunique())
                    delta = float("nan")
                    if official_rows:
                        common = group.loc[
                            :, [*key, "actual", "capacity", "is_official"]
                        ]
                        delta = _delta(
                            common.assign(
                                final_prediction=group[
                                    "final_prediction_candidate"
                                ].to_numpy()
                            ),
                            common.assign(
                                final_prediction=group[
                                    "final_prediction_parent"
                                ].to_numpy()
                            ),
                        )
                    rows.append(
                        {
                            "cohort_id": (
                                f"{stage_id}:{target}:{dimension}:{value}"
                            ),
                            "stage_id": stage_id,
                            "target": target,
                            "dimension": dimension,
                            "value": str(value),
                            "total_delta": delta,
                            "official_rows": official_rows,
                            "operational_days": days,
                            "bootstrap_day_blocks": days,
                            "hard_gate_dimension": str(value) != "nan",
                        }
                    )
    result = pd.DataFrame(rows)
    worst = worst_eligible_cohort_delta(result, calibration)
    return result, worst


def _combined_volume(
    evaluated: dict[str, tuple[pd.DataFrame, pd.DataFrame]],
) -> float:
    candidate_sum = 0.0
    parent_sum = 0.0
    for stage_id in ("F2", "F3"):
        candidate, parent = evaluated[stage_id]
        candidate_sum += float(
            candidate.loc[
                candidate["target"].eq("kpx_group_1"),
                "final_prediction",
            ].sum()
        )
        parent_sum += float(
            parent.loc[
                parent["target"].eq("kpx_group_1"),
                "final_prediction",
            ].sum()
        )
    return (candidate_sum - parent_sum) / parent_sum


def _mean_abs_correction(
    evaluated: dict[str, tuple[pd.DataFrame, pd.DataFrame]],
) -> float:
    values: list[np.ndarray] = []
    for stage_id in ("F2", "F3"):
        candidate, parent = evaluated[stage_id]
        primary = candidate["target"].eq("kpx_group_1")
        values.append(
            np.abs(
                candidate.loc[primary, "final_prediction"].to_numpy(float)
                - parent.loc[primary, "final_prediction"].to_numpy(float)
            )
        )
    return float(np.mean(np.concatenate(values)))


def main() -> None:
    args = parse_args()
    calibration = _calibration(args.gate_calibration)
    cohort_schema = json.loads(args.cohort_schema.read_text(encoding="utf-8"))
    if (
        cohort_schema.get("cohort_schema_version")
        != "PORTFOLIO_COHORT_SCHEMA_V1"
    ):
        raise ValueError("Cycle 2 cohort schema changed")
    selection = json.loads(
        args.selection_contract.read_text(encoding="utf-8")
    )
    audit = json.loads(args.audit.read_text(encoding="utf-8"))
    if (
        audit.get("passed") is not True
        or audit.get("candidate_policy_id")
        != selection.get("candidate_policy_id")
        or audit.get("frozen_policy_hash")
        != selection.get("frozen_policy_hash")
    ):
        raise ValueError("Cycle 2 independent audit is not valid")
    source_paths = _paths(args.cycle_root)
    evaluated = {
        "F2": _evaluated(source_paths["F2"]),
        "F3": _evaluated(source_paths["F3"]),
        "canonical": _evaluated(
            source_paths["canonical"],
            protocol_id="canonical",
        ),
        "recent": _evaluated(
            source_paths["recent"],
            protocol_id="recent",
        ),
    }
    cohort, worst_cohort = _cohort_audit(
        evaluated,
        pd.read_parquet(args.state),
        cohort_schema,
        calibration,
    )
    audit_root = args.cycle_root / "residual" / "audits"
    cohort_path = audit_root / "hard_cohort_gate_matrix.parquet"
    cohort.to_parquet(cohort_path, index=False)
    target_rows: list[dict[str, object]] = []
    for stage_id, (candidate, parent) in evaluated.items():
        for target in sorted(candidate["target"].astype(str).unique()):
            target_rows.append(
                {
                    "stage_id": stage_id,
                    "target": target,
                    "total_delta": _delta(
                        candidate.loc[candidate["target"].eq(target)],
                        parent.loc[parent["target"].eq(target)],
                    ),
                }
            )
    target_audit = pd.DataFrame(target_rows)
    target_path = audit_root / "target_gate_matrix.parquet"
    target_audit.to_parquet(target_path, index=False)
    worst_target = float(target_audit["total_delta"].min())
    portfolio_delta = {
        stage: _delta(*frames)
        for stage, frames in evaluated.items()
    }
    volume = _combined_volume(evaluated)
    evidence_sources = {
        "f2_metrics_sha256": file_sha256(
            args.cycle_root
            / "metrics"
            / "released"
            / "residual_f2_confirmation.json"
        ),
        "f3_metrics_sha256": file_sha256(
            args.cycle_root
            / "metrics"
            / "released"
            / "residual_f3_confirmation.json"
        ),
        "dual_metrics_sha256": file_sha256(
            args.cycle_root
            / "metrics"
            / "released"
            / "residual_dual_stability.json"
        ),
        "audit_sha256": file_sha256(args.audit),
        "cohort_audit_sha256": file_sha256(cohort_path),
        "target_audit_sha256": file_sha256(target_path),
    }
    evidence_id = "residual_stage4_" + hashlib.sha256(
        canonical_json_bytes(evidence_sources)
    ).hexdigest()[:16]
    matrix, outcome = decide_residual_policy(
        f2_portfolio_delta=portfolio_delta["F2"],
        f3_portfolio_delta=portfolio_delta["F3"],
        canonical_portfolio_delta=portfolio_delta["canonical"],
        recent_portfolio_delta=portfolio_delta["recent"],
        worst_target_delta=worst_target,
        worst_cohort_delta=worst_cohort,
        target_volume_delta=volume,
        integrity_pass=True,
        identity_pass=True,
        chronology_pass=True,
        replay_pass=True,
        evidence_artifact_id=evidence_id,
        calibration=calibration,
    )
    policy_id = str(selection["candidate_policy_id"])
    frozen_hash = str(selection["frozen_policy_hash"])
    artifact_parts = (
        PolicyArtifactPart(
            "residual_f2_" + file_sha256(source_paths["F2"][0])[:16],
            "F2",
            "nested",
            "F2",
            frozen_hash,
        ),
        PolicyArtifactPart(
            "residual_f3_" + file_sha256(source_paths["F3"][0])[:16],
            "F3",
            "nested",
            "F3",
            frozen_hash,
        ),
        PolicyArtifactPart(
            "residual_canonical_"
            + file_sha256(source_paths["canonical"][0])[:16],
            "CANONICAL",
            "canonical",
            "ALL",
            frozen_hash,
        ),
        PolicyArtifactPart(
            "residual_recent_"
            + file_sha256(source_paths["recent"][0])[:16],
            "RECENT",
            "recent",
            "ALL",
            frozen_hash,
        ),
        PolicyArtifactPart(
            "residual_diagnostic_" + file_sha256(cohort_path)[:16],
            "DIAGNOSTIC",
            "all",
            "ALL",
            frozen_hash,
        ),
        PolicyArtifactPart(
            "residual_identity_" + file_sha256(target_path)[:16],
            "IDENTITY",
            "all",
            "ALL",
            frozen_hash,
        ),
        PolicyArtifactPart(
            "residual_replay_" + file_sha256(args.audit)[:16],
            "REPLAY",
            "all",
            "ALL",
            frozen_hash,
        ),
    )
    parent_policy_id = str(selection["parent_policy_id"])
    policy = seal_candidate_policy(
        PolicyParts(
            candidate_policy_id=policy_id,
            cycle_id="cycle_002",
            hypothesis_id="T2_B_G1_SMALL_RESIDUAL_ADAPTER",
            parent_policy_id=parent_policy_id,
            role="BOUNDED_SPECIALIST",
            target_scope=("kpx_group_1",),
            artifacts=artifact_parts,
            seed_aggregation_contract="DETERMINISTIC_SINGLE_FIT",
            required_artifact_roles=(
                "F2",
                "F3",
                "CANONICAL",
                "RECENT",
                "DIAGNOSTIC",
                "IDENTITY",
                "REPLAY",
            ),
            frozen_policy_hash=frozen_hash,
            comparison_policy_id=parent_policy_id,
        )
    )
    policy_path = (
        args.cycle_root
        / "registries"
        / "candidate_policies"
        / f"{policy_id}.json"
    )
    atomic_write_json(policy_path, asdict(policy))
    nested_metric = 0.5 * (
        portfolio_delta["F2"] + portfolio_delta["F3"]
    )
    dual_metric = 0.5 * (
        portfolio_delta["canonical"] + portfolio_delta["recent"]
    )
    policy_decision = PolicyDecision(
        candidate_policy_id=policy_id,
        outcome=outcome,
        nested_promotion_metric=nested_metric,
        dual_selection_delta=dual_metric,
        worst_target_delta=worst_target,
        complexity_rank=1,
        mean_absolute_correction=_mean_abs_correction(evaluated),
        axis="G1_RESIDUAL",
        is_combined=False,
        combination_gate_pass=False,
        lineage_id="T2_B_G1_SMALL_RESIDUAL_ADAPTER_V1",
    )
    parent_rule = ParentSelectionRule(
        axis_priority=("G1_RESIDUAL", "G3", "PHASE", "G1_GRAFT"),
        current_parent_policy_id=parent_policy_id,
    )
    next_parent = choose_next_parent((policy_decision,), parent_rule)
    roles = assign_submission_roles((policy_decision,))
    gate_payload = {
        "candidate_policy_id": policy_id,
        "metric_level": "PORTFOLIO_OFFICIAL_TOTAL",
        "nested_mean_formula": "0.5*F2_delta + 0.5*F3_delta",
        "portfolio_deltas": portfolio_delta,
        "worst_target_delta": worst_target,
        "worst_cohort_delta": worst_cohort,
        "target_volume_delta": volume,
        "gate_matrix": asdict(matrix),
        "automatic_outcome": outcome.value,
        "manual_override": False,
        "override_reason": None,
        "evidence_sources": evidence_sources,
    }
    decision_root = args.cycle_root / "decisions"
    decision_root.mkdir(parents=True, exist_ok=True)
    gate_path = decision_root / "residual_stage4_gate_matrix.json"
    atomic_write_json(gate_path, gate_payload)
    decision_input = {
        "candidate_policy_hash": policy.candidate_policy_hash,
        "gate_result_hash": file_sha256(gate_path),
        "gate_calibration_hash": file_sha256(args.gate_calibration),
        "cohort_schema_hash": file_sha256(args.cohort_schema),
        "leaderboard_fields_used": [],
    }
    decision_input_hash = hashlib.sha256(
        canonical_json_bytes(decision_input)
    ).hexdigest()
    decision_unsigned = {
        "decision_id": "cycle_002_stage4",
        "cycle_id": "cycle_002",
        "candidate_policy_ids": [policy_id],
        "gate_id": "PORTFOLIO_GATE_CALIBRATION_V1",
        "gate_calibration_hash": file_sha256(args.gate_calibration),
        "decision_input_hash": decision_input_hash,
        "gate_result_hash": file_sha256(gate_path),
        "decision_outcome": outcome.value,
        "decision_reason": "AUTOMATIC_FROZEN_GATE_MATRIX_NO_MANUAL_OVERRIDE",
        "decided_at": datetime.now(timezone.utc)
        .isoformat()
        .replace("+00:00", "Z"),
        "automatic_outcome": outcome.value,
        "manual_override": False,
        "override_reason": None,
        "next_parent_policy_id": next_parent,
        "submission_roles": asdict(roles),
        "promotion_sealed_before_leaderboard": True,
        "leaderboard_evidence_used": False,
    }
    decision_hash = hashlib.sha256(
        canonical_json_bytes(decision_unsigned)
    ).hexdigest()
    decision = {**decision_unsigned, "decision_hash": decision_hash}
    decision_path = (
        args.cycle_root
        / "registries"
        / "decisions"
        / "cycle_002_stage4.json"
    )
    atomic_write_json(decision_path, decision)
    atomic_write_json(
        decision_root / "submission_role_manifest.json",
        {
            "decision_id": decision["decision_id"],
            "decision_hash": decision_hash,
            **asdict(roles),
            "sealed_before_leaderboard": True,
        },
    )
    eligible = cohort.loc[cohort["hard_gate_eligible"]].sort_values(
        "total_delta"
    )
    print(
        json.dumps(
            {
                "candidate_policy_id": policy_id,
                "automatic_outcome": outcome.value,
                "next_parent_policy_id": next_parent,
                "submission_roles": asdict(roles),
                "nested_promotion_metric": nested_metric,
                "dual_selection_delta": dual_metric,
                "target_volume_delta": volume,
                "worst_target_delta": worst_target,
                "worst_cohort_delta": worst_cohort,
                "worst_cohort": eligible.iloc[0].to_dict(),
                "decision_hash": decision_hash,
                "leaderboard_evidence_used": False,
            },
            indent=2,
            default=str,
        )
    )


if __name__ == "__main__":
    main()
