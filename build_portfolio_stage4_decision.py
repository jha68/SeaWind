from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict, fields
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from seawind_portfolio.batches import LabelAccessManifest
from seawind_portfolio.calibration import GateCalibration
from seawind_portfolio.cohorts import worst_eligible_cohort_delta
from seawind_portfolio.context import join_for_evaluation
from seawind_portfolio.contracts import DecisionOutcome
from seawind_portfolio.decisions import (
    ParentSelectionRule,
    PolicyDecision,
    assign_submission_roles,
    choose_next_parent,
)
from seawind_portfolio.gates import (
    EvidenceBundle,
    build_gate_matrix,
    classify_outcome,
)
from seawind_portfolio.hashing import file_sha256
from seawind_portfolio.jsonio import (
    atomic_write_json,
    canonical_json_bytes,
    load_strict_dataclass,
)
from seawind_portfolio.policies import (
    PolicyArtifactPart,
    PolicyParts,
    seal_candidate_policy,
)
from seawind_portfolio.scoring import score_official


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Seal Cycle 1 Stage 4 policy decisions before leaderboard use."
    )
    parser.add_argument("--cycle-root", type=Path, required=True)
    parser.add_argument("--gate-calibration", type=Path, required=True)
    parser.add_argument("--cohort-schema", type=Path, required=True)
    parser.add_argument("--f2-metrics", type=Path, required=True)
    parser.add_argument("--f3-metrics", type=Path, required=True)
    parser.add_argument("--dual-metrics", type=Path, required=True)
    parser.add_argument("--nested-aligned-rows", type=Path, required=True)
    parser.add_argument("--f3-label-access-manifest", type=Path, required=True)
    parser.add_argument("--dual-label-access-manifest", type=Path, required=True)
    parser.add_argument("--parent-policy-id", required=True)
    return parser.parse_args()


def _calibration(path: Path) -> GateCalibration:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("sealed") is not True:
        raise ValueError("Stage 4 requires sealed gate calibration")
    names = {field.name for field in fields(GateCalibration)}
    return GateCalibration(**{name: payload[name] for name in names})


def _stage_sources(cycle_root: Path) -> dict[str, tuple[Path, Path, Path, Path]]:
    return {
        "F2": (
            cycle_root / "predictions" / "sealed" / "phase_f2.parquet",
            cycle_root
            / "predictions"
            / "sealed"
            / "portfolio_f2_parent_control.parquet",
            cycle_root
            / "inference_context"
            / "authorized"
            / "phase_f2_context.parquet",
            cycle_root
            / "evaluation_labels"
            / "restricted"
            / "portfolio_f2_labels.parquet",
        ),
        "F3": (
            cycle_root / "predictions" / "sealed" / "phase_f3.parquet",
            cycle_root
            / "predictions"
            / "sealed"
            / "portfolio_f3_parent_control.parquet",
            cycle_root
            / "inference_context"
            / "authorized"
            / "phase_f3_context.parquet",
            cycle_root
            / "evaluation_labels"
            / "restricted"
            / "portfolio_f3_labels.parquet",
        ),
        "canonical": (
            cycle_root
            / "predictions"
            / "sealed"
            / "phase_canonical_stability.parquet",
            cycle_root
            / "predictions"
            / "sealed"
            / "parent_canonical_stability.parquet",
            cycle_root
            / "inference_context"
            / "authorized"
            / "phase_canonical_context.parquet",
            cycle_root
            / "evaluation_labels"
            / "restricted"
            / "phase_canonical_labels.parquet",
        ),
        "recent": (
            cycle_root
            / "predictions"
            / "sealed"
            / "phase_recent_stability.parquet",
            cycle_root
            / "predictions"
            / "sealed"
            / "parent_recent_stability.parquet",
            cycle_root
            / "inference_context"
            / "authorized"
            / "phase_recent_context.parquet",
            cycle_root
            / "evaluation_labels"
            / "restricted"
            / "phase_recent_labels.parquet",
        ),
    }


def _evaluated_stage(
    paths: tuple[Path, Path, Path, Path],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    candidate_path, parent_path, context_path, labels_path = paths
    context = pd.read_parquet(context_path)
    labels = pd.read_parquet(labels_path)
    candidate = join_for_evaluation(
        pd.read_parquet(candidate_path),
        context,
        labels,
    )
    parent = join_for_evaluation(
        pd.read_parquet(parent_path),
        context,
        labels,
    )
    return candidate, parent


def _score_delta(candidate: pd.DataFrame, parent: pd.DataFrame) -> float:
    candidate_score = score_official(candidate)
    parent_score = score_official(parent)
    return candidate_score.official_total - parent_score.official_total


def _cohort_audit(
    evaluated: dict[str, tuple[pd.DataFrame, pd.DataFrame]],
    aligned: pd.DataFrame,
    cohort_schema: dict[str, object],
    calibration: GateCalibration,
) -> tuple[pd.DataFrame, float]:
    dimensions = cohort_schema["dimensions"]
    wind_boundaries = dimensions["wind_bin"]["boundaries"]
    cf_boundaries = dimensions["capacity_factor_bin"]["boundaries"]
    weather = aligned.loc[
        :,
        ["target", "forecast_kst_dtm", "gefs_wind_speed"],
    ].drop_duplicates(["target", "forecast_kst_dtm"])
    rows: list[dict[str, object]] = []
    key = ["protocol_id", "target", "fold_id", "forecast_kst_dtm"]
    for stage_id, (candidate, parent) in evaluated.items():
        candidate_target = candidate.loc[
            candidate["target"].eq("kpx_group_2")
        ].copy()
        parent_target = parent.loc[
            parent["target"].eq("kpx_group_2")
        ].copy()
        joined = parent_target.loc[
            :, [*key, "actual", "capacity", "is_official", "final_prediction"]
        ].merge(
            candidate_target.loc[:, [*key, "final_prediction"]],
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
        if joined["gefs_wind_speed"].isna().any():
            raise ValueError("cohort audit lacks GEFS wind coverage")
        timestamp = pd.to_datetime(
            joined["forecast_kst_dtm"],
            errors="raise",
        )
        joined["month"] = timestamp.dt.month
        joined["wind_bin"] = pd.cut(
            joined["gefs_wind_speed"],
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
        for dimension in ("month", "wind_bin", "capacity_factor_bin"):
            for value, group in joined.groupby(dimension, observed=True):
                official = group.loc[group["is_official"].astype(bool)]
                official_rows = int(len(official))
                operational_days = int(
                    official["operational_day_id"].nunique()
                )
                delta = float("nan")
                if official_rows:
                    common = group.loc[
                        :,
                        [*key, "actual", "capacity", "is_official"],
                    ]
                    parent_frame = common.assign(
                        final_prediction=group[
                            "final_prediction_parent"
                        ].to_numpy()
                    )
                    candidate_frame = common.assign(
                        final_prediction=group[
                            "final_prediction_candidate"
                        ].to_numpy()
                    )
                    delta = _score_delta(candidate_frame, parent_frame)
                rows.append(
                    {
                        "cohort_id": (
                            f"{stage_id}:{dimension}:{value}"
                        ),
                        "stage_id": stage_id,
                        "dimension": dimension,
                        "value": str(value),
                        "total_delta": delta,
                        "official_rows": official_rows,
                        "operational_days": operational_days,
                        "bootstrap_day_blocks": operational_days,
                        "hard_gate_dimension": True,
                    }
                )
    result = pd.DataFrame(rows)
    worst = worst_eligible_cohort_delta(result, calibration)
    return result, worst


def _combined_nested_volume(
    evaluated: dict[str, tuple[pd.DataFrame, pd.DataFrame]],
) -> float:
    candidate_sum = 0.0
    parent_sum = 0.0
    for stage_id in ("F2", "F3"):
        candidate, parent = evaluated[stage_id]
        candidate_sum += float(
            candidate.loc[
                candidate["target"].eq("kpx_group_2"),
                "final_prediction",
            ].sum()
        )
        parent_sum += float(
            parent.loc[
                parent["target"].eq("kpx_group_2"),
                "final_prediction",
            ].sum()
        )
    return (candidate_sum - parent_sum) / parent_sum


def _mean_absolute_correction(
    evaluated: dict[str, tuple[pd.DataFrame, pd.DataFrame]],
) -> float:
    correction = []
    for stage_id in ("F2", "F3"):
        candidate, parent = evaluated[stage_id]
        candidate_target = candidate.loc[
            candidate["target"].eq("kpx_group_2"),
            "final_prediction",
        ].to_numpy(float)
        parent_target = parent.loc[
            parent["target"].eq("kpx_group_2"),
            "final_prediction",
        ].to_numpy(float)
        correction.append(np.abs(candidate_target - parent_target))
    return float(np.mean(np.concatenate(correction)))


def main() -> None:
    args = parse_args()
    calibration = _calibration(args.gate_calibration)
    cohort_schema = json.loads(args.cohort_schema.read_text(encoding="utf-8"))
    if (
        cohort_schema.get("cohort_schema_version")
        != "PORTFOLIO_COHORT_SCHEMA_V1"
    ):
        raise ValueError("Stage 4 cohort schema version changed")
    f2 = json.loads(args.f2_metrics.read_text(encoding="utf-8"))
    f3 = json.loads(args.f3_metrics.read_text(encoding="utf-8"))
    dual = json.loads(args.dual_metrics.read_text(encoding="utf-8"))
    policy_id = str(f3["candidate_policy_id"])
    frozen_policy_hash = str(f3["frozen_policy_hash"])
    if (
        f2["candidate_policy_id"] != policy_id
        or dual["candidate_policy_id"] != policy_id
        or f2["frozen_policy_hash"] != frozen_policy_hash
        or dual["frozen_policy_hash"] != frozen_policy_hash
    ):
        raise ValueError("Stage 4 candidate policy lineage differs by protocol")

    sources = _stage_sources(args.cycle_root)
    evaluated = {
        stage_id: _evaluated_stage(paths)
        for stage_id, paths in sources.items()
    }
    cohort_metrics, worst_cohort = _cohort_audit(
        evaluated,
        pd.read_parquet(args.nested_aligned_rows),
        cohort_schema,
        calibration,
    )
    cohort_path = (
        args.cycle_root
        / "phase"
        / "audits"
        / "hard_cohort_gate_matrix.parquet"
    )
    cohort_metrics.to_parquet(cohort_path, index=False)

    audit_paths = {
        stage: args.cycle_root
        / "phase"
        / "audits"
        / f"{stage}_audit.json"
        for stage in ("f2", "f3", "canonical", "recent")
    }
    audit_results = {
        stage: json.loads(path.read_text(encoding="utf-8"))
        for stage, path in audit_paths.items()
    }
    replay_pass = all(
        result.get("passed") is True
        for result in audit_results.values()
    )
    f3_access = load_strict_dataclass(
        args.f3_label_access_manifest,
        LabelAccessManifest,
    )
    dual_access = load_strict_dataclass(
        args.dual_label_access_manifest,
        LabelAccessManifest,
    )
    chronology_pass = (
        f3_access.verify()
        and f3_access.granted_stage_ids == ("F1", "F2")
        and dual_access.verify()
        and dual_access.granted_stage_ids == ("F1", "F2", "F3")
    )
    identity_pass = (
        f2["identity"]["pass"]
        and f3["identity"]["pass"]
        and all(
            protocol["identity"]["pass"]
            for protocol in dual["protocols"].values()
        )
    )
    integrity_pass = (
        identity_pass
        and replay_pass
        and f2["ficr_migration_parity"]["reconstructed_delta"]
        == f2["ficr_migration_parity"]["reconstructed_delta"]
        and f3["ficr_migration_parity"]["reconstructed_delta"]
        == f3["ficr_migration_parity"]["reconstructed_delta"]
    )
    target = "kpx_group_2"
    aggregate_target_deltas = (
        float(f2["targets"][target]["total_delta"]),
        float(f3["targets"][target]["total_delta"]),
        float(
            dual["protocols"]["canonical"]["targets"][target][
                "total_delta"
            ]
        ),
        float(
            dual["protocols"]["recent"]["targets"][target]["total_delta"]
        ),
        0.0,
    )
    evidence_id_payload = {
        "f2_metrics_sha256": file_sha256(args.f2_metrics),
        "f3_metrics_sha256": file_sha256(args.f3_metrics),
        "dual_metrics_sha256": file_sha256(args.dual_metrics),
        "cohort_audit_sha256": file_sha256(cohort_path),
        "audit_hashes": {
            stage: file_sha256(path)
            for stage, path in audit_paths.items()
        },
    }
    evidence_artifact_id = "phase_stage4_" + hashlib.sha256(
        canonical_json_bytes(evidence_id_payload)
    ).hexdigest()[:16]
    evidence = EvidenceBundle(
        role="BOUNDED_SPECIALIST",
        f2_delta=float(f2["targets"][target]["total_delta"]),
        f3_delta=float(f3["targets"][target]["total_delta"]),
        canonical_delta=float(
            dual["protocols"]["canonical"]["targets"][target][
                "total_delta"
            ]
        ),
        recent_delta=float(
            dual["protocols"]["recent"]["targets"][target]["total_delta"]
        ),
        worst_target_delta=min(aggregate_target_deltas),
        worst_cohort_delta=worst_cohort,
        target_volume_delta=_combined_nested_volume(evaluated),
        integrity_pass=integrity_pass,
        identity_pass=identity_pass,
        chronology_pass=chronology_pass,
        replay_pass=replay_pass,
        orthogonal_gain_pass=False,
        nested_combination_gain=None,
        evidence_artifact_id=evidence_artifact_id,
    )
    gate_matrix = build_gate_matrix(evidence, calibration)
    outcome = classify_outcome(gate_matrix, calibration)

    artifact_parts = (
        PolicyArtifactPart(
            "phase_f2_" + file_sha256(sources["F2"][0])[:16],
            "F2",
            "nested",
            "F2",
            frozen_policy_hash,
        ),
        PolicyArtifactPart(
            "phase_f3_" + file_sha256(sources["F3"][0])[:16],
            "F3",
            "nested",
            "F3",
            frozen_policy_hash,
        ),
        PolicyArtifactPart(
            "phase_canonical_"
            + file_sha256(sources["canonical"][0])[:16],
            "CANONICAL",
            "canonical",
            "ALL",
            frozen_policy_hash,
        ),
        PolicyArtifactPart(
            "phase_recent_" + file_sha256(sources["recent"][0])[:16],
            "RECENT",
            "recent",
            "ALL",
            frozen_policy_hash,
        ),
        PolicyArtifactPart(
            "phase_diagnostic_" + file_sha256(cohort_path)[:16],
            "DIAGNOSTIC",
            "all",
            "ALL",
            frozen_policy_hash,
        ),
        PolicyArtifactPart(
            "phase_identity_" + file_sha256(args.f3_metrics)[:16],
            "IDENTITY",
            "all",
            "ALL",
            frozen_policy_hash,
        ),
        PolicyArtifactPart(
            "phase_replay_" + file_sha256(audit_paths["f3"])[:16],
            "REPLAY",
            "all",
            "ALL",
            frozen_policy_hash,
        ),
    )
    policy = seal_candidate_policy(
        PolicyParts(
            candidate_policy_id=policy_id,
            cycle_id="cycle_001",
            hypothesis_id="T1_PHASE",
            parent_policy_id=args.parent_policy_id,
            role="BOUNDED_SPECIALIST",
            target_scope=(target,),
            artifacts=artifact_parts,
            seed_aggregation_contract="NONE",
            required_artifact_roles=(
                "F2",
                "F3",
                "CANONICAL",
                "RECENT",
                "DIAGNOSTIC",
                "IDENTITY",
                "REPLAY",
            ),
            frozen_policy_hash=frozen_policy_hash,
            comparison_policy_id=args.parent_policy_id,
        )
    )
    policy_path = (
        args.cycle_root
        / "registries"
        / "candidate_policies"
        / f"{policy_id}.json"
    )
    atomic_write_json(policy_path, asdict(policy))

    nested_metric = 0.5 * evidence.f2_delta + 0.5 * evidence.f3_delta
    dual_delta = 0.5 * evidence.canonical_delta + 0.5 * evidence.recent_delta
    mean_correction = _mean_absolute_correction(evaluated)
    policy_decision = PolicyDecision(
        candidate_policy_id=policy_id,
        outcome=outcome,
        nested_promotion_metric=nested_metric,
        dual_selection_delta=dual_delta,
        worst_target_delta=evidence.worst_target_delta,
        complexity_rank=1,
        mean_absolute_correction=mean_correction,
        axis="PHASE",
        is_combined=False,
        combination_gate_pass=False,
        lineage_id="EXP117_INSPIRED_GEFS_PHASE_RECONSTRUCTION",
    )
    parent_rule = ParentSelectionRule(
        axis_priority=("G3", "PHASE", "G1"),
        current_parent_policy_id=args.parent_policy_id,
    )
    next_parent = choose_next_parent((policy_decision,), parent_rule)
    roles = assign_submission_roles((policy_decision,))
    gate_payload = {
        "candidate_policy_id": policy_id,
        "evidence": asdict(evidence),
        "gate_matrix": asdict(gate_matrix),
        "automatic_outcome": outcome.value,
        "manual_override": False,
        "override_reason": None,
        "evidence_sources": evidence_id_payload,
    }
    gate_path = (
        args.cycle_root
        / "decisions"
        / "phase_stage4_gate_matrix.json"
    )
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
    decided_at = (
        datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    )
    decision_unsigned = {
        "decision_id": "cycle_001_stage4",
        "cycle_id": "cycle_001",
        "candidate_policy_ids": [policy_id],
        "gate_id": "PORTFOLIO_GATE_CALIBRATION_V1",
        "gate_calibration_hash": file_sha256(args.gate_calibration),
        "decision_input_hash": decision_input_hash,
        "gate_result_hash": file_sha256(gate_path),
        "decision_outcome": outcome.value,
        "decision_reason": (
            "AUTOMATIC_FROZEN_GATE_MATRIX_NO_MANUAL_OVERRIDE"
        ),
        "decided_at": decided_at,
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
        / "cycle_001_stage4.json"
    )
    atomic_write_json(decision_path, decision)
    atomic_write_json(
        args.cycle_root
        / "decisions"
        / "submission_role_manifest.json",
        {
            "decision_id": decision["decision_id"],
            "decision_hash": decision_hash,
            **asdict(roles),
            "sealed_before_leaderboard": True,
        },
    )
    print(
        json.dumps(
            {
                "candidate_policy_id": policy_id,
                "automatic_outcome": outcome.value,
                "next_parent_policy_id": next_parent,
                "submission_roles": asdict(roles),
                "nested_promotion_metric": nested_metric,
                "dual_selection_delta": dual_delta,
                "worst_cohort_delta": worst_cohort,
                "worst_cohort": cohort_metrics.loc[
                    cohort_metrics["hard_gate_eligible"]
                ].sort_values("total_delta").iloc[0].to_dict(),
                "decision_hash": decision_hash,
                "leaderboard_evidence_used": False,
            },
            indent=2,
            default=str,
        )
    )


if __name__ == "__main__":
    main()
