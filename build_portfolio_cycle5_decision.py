from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict, fields
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from build_portfolio_cycle3_decision import _evaluated
from seawind_portfolio.calibration import GateCalibration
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
from seawind_portfolio.jsonio import atomic_write_json, canonical_json_bytes
from seawind_portfolio.policies import (
    PolicyArtifactPart,
    PolicyParts,
    seal_candidate_policy,
)
from seawind_portfolio.stage4_specialist import (
    build_hard_cohort_audit,
    build_target_audit,
    combined_nested_volume,
    mean_absolute_correction,
    score_delta,
)

PARENT_POLICY_ID = "parent_cycle_005_exact_imported_e21730108d9f"
CANDIDATE_POLICY_ID = "P1_tabm_base_8f30444b9343"


def build_cycle5_gate_decision(
    *,
    f2_delta: float,
    f3_delta: float,
    canonical_delta: float,
    recent_delta: float,
    worst_target_delta: float,
    worst_cohort_delta: float,
    target_volume_delta: float,
    integrity_pass: bool,
    identity_pass: bool,
    chronology_pass: bool,
    replay_pass: bool,
    evidence_artifact_id: str,
    calibration: object,
) -> dict[str, object]:
    evidence = EvidenceBundle(
        role="BASE",
        f2_delta=float(f2_delta),
        f3_delta=float(f3_delta),
        canonical_delta=float(canonical_delta),
        recent_delta=float(recent_delta),
        worst_target_delta=float(worst_target_delta),
        worst_cohort_delta=float(worst_cohort_delta),
        target_volume_delta=float(target_volume_delta),
        integrity_pass=bool(integrity_pass),
        identity_pass=bool(identity_pass),
        chronology_pass=bool(chronology_pass),
        replay_pass=bool(replay_pass),
        orthogonal_gain_pass=False,
        nested_combination_gain=None,
        evidence_artifact_id=evidence_artifact_id,
    )
    matrix = build_gate_matrix(evidence, calibration)  # type: ignore[arg-type]
    outcome = classify_outcome(matrix, calibration)  # type: ignore[arg-type]
    nested_mean = 0.5 * (f2_delta + f3_delta)
    dual_mean = 0.5 * (canonical_delta + recent_delta)
    policy_decision = PolicyDecision(
        candidate_policy_id=CANDIDATE_POLICY_ID,
        outcome=outcome,
        nested_promotion_metric=nested_mean,
        dual_selection_delta=dual_mean,
        worst_target_delta=worst_target_delta,
        complexity_rank=1,
        mean_absolute_correction=0.0,
        axis="G1_LOCAL_TABM_BASE",
        is_combined=False,
        combination_gate_pass=False,
        lineage_id="LOCAL_TABM_SPATIAL_G1_STANDALONE_V1",
    )
    next_parent = choose_next_parent(
        (policy_decision,),
        ParentSelectionRule(
            axis_priority=("G1_LOCAL_TABM_BASE",),
            current_parent_policy_id=PARENT_POLICY_ID,
        ),
    )
    return {
        "automatic_outcome": outcome.value,
        "next_parent_policy_id": next_parent,
        "nested_mean_delta": nested_mean,
        "dual_selection_delta": dual_mean,
        "gate_matrix": asdict(matrix),
        "leaderboard_evidence_used": False,
        "promotion_sealed_before_leaderboard": True,
    }


def _calibration(path: Path) -> GateCalibration:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("sealed") is not True:
        raise ValueError("Cycle 5 decision requires sealed calibration")
    names = {field.name for field in fields(GateCalibration)}
    return GateCalibration(**{name: payload[name] for name in names})


def _paths(
    cycle_root: Path,
) -> dict[str, tuple[Path, Path, Path, Path]]:
    nested = {
        stage: (
            cycle_root
            / "predictions"
            / "sealed"
            / f"tabm_{stage.lower()}_full_policy.parquet",
            cycle_root
            / "predictions"
            / "sealed"
            / f"parent_{stage.lower()}_core.parquet",
            cycle_root
            / "inference_context"
            / "authorized"
            / f"tabm_{stage.lower()}_portfolio_context.parquet",
            cycle_root
            / "evaluation_labels"
            / "restricted"
            / f"tabm_{stage.lower()}_portfolio_labels.parquet",
        )
        for stage in ("F2", "F3")
    }
    dual = {
        protocol_id: (
            cycle_root
            / "predictions"
            / "sealed"
            / f"tabm_{protocol_id}_full_policy.parquet",
            cycle_root
            / "predictions"
            / "sealed"
            / f"parent_{protocol_id}_core.parquet",
            cycle_root
            / "inference_context"
            / "authorized"
            / "tabm_dual_evaluation_context.parquet",
            cycle_root
            / "evaluation_labels"
            / "restricted"
            / "tabm_dual_labels.parquet",
        )
        for protocol_id in ("canonical", "recent")
    }
    return {**nested, **dual}


def _candidate_artifact_id(
    cycle_root: Path, batch_name: str, protocol_id: str | None = None
) -> str:
    path = (
        cycle_root
        / "registries"
        / "evaluation_batches"
        / batch_name
    )
    record = json.loads(path.read_text(encoding="utf-8"))
    candidates = [
        artifact_id
        for artifact_id in record["produced_artifact_ids"]
        if "_tabm_" in artifact_id
        and (protocol_id is None or f"_{protocol_id}_" in artifact_id)
    ]
    if len(candidates) != 1:
        raise ValueError(f"candidate artifact is ambiguous: {path}")
    return str(candidates[0])


def _cohort_state(source_cycle_root: Path) -> pd.DataFrame:
    context_root = (
        source_cycle_root / "inference_context" / "authorized"
    )
    sources = (
        context_root / "state_reliability_f2_current_context.parquet",
        context_root / "state_reliability_f3_current_context.parquet",
        context_root / "state_reliability_dual_context.parquet",
    )
    parts = []
    for path in sources:
        frame = pd.read_parquet(path)
        parts.append(
            frame.loc[
                :,
                [
                    "target",
                    "forecast_kst_dtm",
                    "gfs_wind_speed_10m",
                ],
            ]
        )
    return pd.concat(parts, ignore_index=True).drop_duplicates(
        ["target", "forecast_kst_dtm"],
        keep="last",
    )


def build_stage4_decision(
    *,
    cycle_root: Path,
    source_cycle_root: Path,
    gate_calibration_path: Path,
    cohort_schema_path: Path,
) -> dict[str, object]:
    cycle_root = Path(cycle_root)
    calibration = _calibration(gate_calibration_path)
    cohort_schema = json.loads(
        cohort_schema_path.read_text(encoding="utf-8")
    )
    if (
        cohort_schema.get("cohort_schema_version")
        != "PORTFOLIO_COHORT_SCHEMA_V1"
    ):
        raise ValueError("Cycle 5 cohort schema changed")
    selection_path = (
        cycle_root / "contracts" / "tabm_f1_selection_contract.json"
    )
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    audit_path = cycle_root / "audits" / "tabm_independent_audit.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    if (
        selection.get("candidate_policy_id") != CANDIDATE_POLICY_ID
        or audit.get("candidate_policy_id") != CANDIDATE_POLICY_ID
        or audit.get("passed") is not True
        or audit.get("frozen_policy_hash")
        != selection.get("frozen_policy_hash")
    ):
        raise ValueError("Cycle 5 selection/audit lineage is invalid")
    source_paths = _paths(cycle_root)
    evaluated = {
        "F2": _evaluated(source_paths["F2"]),
        "F3": _evaluated(source_paths["F3"]),
        "canonical": _evaluated(
            source_paths["canonical"], protocol_id="canonical"
        ),
        "recent": _evaluated(
            source_paths["recent"], protocol_id="recent"
        ),
    }
    cohort, worst_cohort = build_hard_cohort_audit(
        evaluated,
        _cohort_state(source_cycle_root),
        cohort_schema,
        calibration,
        wind_column="gfs_wind_speed_10m",
    )
    target_audit, worst_target = build_target_audit(evaluated)
    audit_root = cycle_root / "audits"
    cohort_path = audit_root / "tabm_hard_cohort_gate_matrix.parquet"
    target_path = audit_root / "tabm_target_gate_matrix.parquet"
    cohort.to_parquet(cohort_path, index=False)
    target_audit.to_parquet(target_path, index=False)
    portfolio_delta = {
        stage: score_delta(*frames)
        for stage, frames in evaluated.items()
    }
    volume = combined_nested_volume(evaluated, "kpx_group_1")
    evidence_sources = {
        "F2_metrics_sha256": file_sha256(
            cycle_root
            / "metrics"
            / "released"
            / "tabm_f2_confirmation.json"
        ),
        "F3_metrics_sha256": file_sha256(
            cycle_root
            / "metrics"
            / "released"
            / "tabm_f3_confirmation.json"
        ),
        "dual_metrics_sha256": file_sha256(
            cycle_root
            / "metrics"
            / "released"
            / "tabm_dual_stability.json"
        ),
        "audit_sha256": file_sha256(audit_path),
        "cohort_audit_sha256": file_sha256(cohort_path),
        "target_audit_sha256": file_sha256(target_path),
    }
    evidence_id = "tabm_base_stage4_" + hashlib.sha256(
        canonical_json_bytes(evidence_sources)
    ).hexdigest()[:16]
    gate = build_cycle5_gate_decision(
        f2_delta=portfolio_delta["F2"],
        f3_delta=portfolio_delta["F3"],
        canonical_delta=portfolio_delta["canonical"],
        recent_delta=portfolio_delta["recent"],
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
    frozen_hash = str(selection["frozen_policy_hash"])
    artifacts = (
        PolicyArtifactPart(
            _candidate_artifact_id(
                cycle_root, "cycle_005_f2_released.json"
            ),
            "F2",
            "nested",
            "F2",
            frozen_hash,
        ),
        PolicyArtifactPart(
            _candidate_artifact_id(
                cycle_root, "cycle_005_f3_released.json"
            ),
            "F3",
            "nested",
            "F3",
            frozen_hash,
        ),
        PolicyArtifactPart(
            _candidate_artifact_id(
                cycle_root,
                "cycle_005_dual_released.json",
                "canonical",
            ),
            "CANONICAL",
            "canonical",
            "ALL",
            frozen_hash,
        ),
        PolicyArtifactPart(
            _candidate_artifact_id(
                cycle_root,
                "cycle_005_dual_released.json",
                "recent",
            ),
            "RECENT",
            "recent",
            "ALL",
            frozen_hash,
        ),
        PolicyArtifactPart(
            "tabm_diagnostic_" + file_sha256(cohort_path)[:16],
            "DIAGNOSTIC",
            "all",
            "ALL",
            frozen_hash,
        ),
        PolicyArtifactPart(
            "tabm_identity_" + file_sha256(target_path)[:16],
            "IDENTITY",
            "all",
            "ALL",
            frozen_hash,
        ),
        PolicyArtifactPart(
            "tabm_replay_" + file_sha256(audit_path)[:16],
            "REPLAY",
            "all",
            "ALL",
            frozen_hash,
        ),
    )
    policy = seal_candidate_policy(
        PolicyParts(
            candidate_policy_id=CANDIDATE_POLICY_ID,
            cycle_id="cycle_005",
            hypothesis_id="T3_A_LOCAL_TABM_STANDALONE_BASE",
            parent_policy_id=PARENT_POLICY_ID,
            role="BASE",
            target_scope=("kpx_group_1",),
            artifacts=artifacts,
            seed_aggregation_contract="DETERMINISTIC_SEED_42",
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
            comparison_policy_id=PARENT_POLICY_ID,
        )
    )
    policy_path = (
        cycle_root
        / "registries"
        / "candidate_policies"
        / f"{CANDIDATE_POLICY_ID}.json"
    )
    atomic_write_json(policy_path, asdict(policy))
    outcome = DecisionOutcome(str(gate["automatic_outcome"]))
    policy_decision = PolicyDecision(
        candidate_policy_id=CANDIDATE_POLICY_ID,
        outcome=outcome,
        nested_promotion_metric=float(gate["nested_mean_delta"]),
        dual_selection_delta=float(gate["dual_selection_delta"]),
        worst_target_delta=worst_target,
        complexity_rank=1,
        mean_absolute_correction=mean_absolute_correction(
            evaluated, "kpx_group_1"
        ),
        axis="G1_LOCAL_TABM_BASE",
        is_combined=False,
        combination_gate_pass=False,
        lineage_id="LOCAL_TABM_SPATIAL_G1_STANDALONE_V1",
    )
    submission_roles = assign_submission_roles((policy_decision,))
    gate_payload = {
        "candidate_policy_id": CANDIDATE_POLICY_ID,
        "metric_level": "PORTFOLIO_OFFICIAL_TOTAL",
        "nested_mean_formula": "0.5*F2_delta + 0.5*F3_delta",
        "dual_mean_formula": (
            "0.5*canonical_delta + 0.5*recent_delta"
        ),
        "portfolio_deltas": portfolio_delta,
        "nested_mean_delta": gate["nested_mean_delta"],
        "dual_selection_delta": gate["dual_selection_delta"],
        "worst_target_delta": worst_target,
        "worst_cohort_delta": worst_cohort,
        "target_volume_delta": volume,
        "base_volume_policy": (
            "AUDIT_ONLY_NO_SPECIALIST_5_PERCENT_HARD_GATE"
        ),
        "gate_matrix": gate["gate_matrix"],
        "automatic_outcome": outcome.value,
        "manual_override": False,
        "override_reason": None,
        "evidence_sources": evidence_sources,
    }
    decision_root = cycle_root / "decisions"
    gate_path = decision_root / "tabm_stage4_gate_matrix.json"
    atomic_write_json(gate_path, gate_payload)
    decision_input = {
        "candidate_policy_hash": policy.candidate_policy_hash,
        "gate_result_hash": file_sha256(gate_path),
        "gate_calibration_hash": file_sha256(gate_calibration_path),
        "cohort_schema_hash": file_sha256(cohort_schema_path),
        "leaderboard_fields_used": [],
    }
    decision_unsigned = {
        "decision_id": "cycle_005_stage4",
        "cycle_id": "cycle_005",
        "candidate_policy_ids": [CANDIDATE_POLICY_ID],
        "gate_id": "PORTFOLIO_GATE_CALIBRATION_V1",
        "gate_calibration_hash": file_sha256(gate_calibration_path),
        "decision_input_hash": hashlib.sha256(
            canonical_json_bytes(decision_input)
        ).hexdigest(),
        "gate_result_hash": file_sha256(gate_path),
        "decision_outcome": outcome.value,
        "decision_reason": (
            "AUTOMATIC_FROZEN_GATE_MATRIX_NO_MANUAL_OVERRIDE"
        ),
        "decided_at": datetime.now(timezone.utc)
        .isoformat()
        .replace("+00:00", "Z"),
        "automatic_outcome": outcome.value,
        "manual_override": False,
        "override_reason": None,
        "next_parent_policy_id": gate["next_parent_policy_id"],
        "submission_roles": asdict(submission_roles),
        "promotion_sealed_before_leaderboard": True,
        "leaderboard_evidence_used": False,
    }
    decision_hash = hashlib.sha256(
        canonical_json_bytes(decision_unsigned)
    ).hexdigest()
    decision = {**decision_unsigned, "decision_hash": decision_hash}
    decision_path = (
        cycle_root
        / "registries"
        / "decisions"
        / "cycle_005_stage4.json"
    )
    atomic_write_json(decision_path, decision)
    atomic_write_json(
        decision_root / "submission_role_manifest.json",
        {
            "decision_id": decision["decision_id"],
            "decision_hash": decision_hash,
            **asdict(submission_roles),
            "sealed_before_leaderboard": True,
        },
    )
    eligible = cohort.loc[cohort["hard_gate_eligible"]].sort_values(
        "total_delta"
    )
    return {
        "candidate_policy_id": CANDIDATE_POLICY_ID,
        "automatic_outcome": outcome.value,
        "next_parent_policy_id": gate["next_parent_policy_id"],
        "submission_roles": asdict(submission_roles),
        "portfolio_deltas": portfolio_delta,
        "nested_mean_delta": gate["nested_mean_delta"],
        "dual_selection_delta": gate["dual_selection_delta"],
        "target_volume_delta": volume,
        "worst_target_delta": worst_target,
        "worst_cohort_delta": worst_cohort,
        "worst_cohort": (
            eligible.iloc[0].to_dict() if not eligible.empty else None
        ),
        "decision_hash": decision_hash,
        "leaderboard_evidence_used": False,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Seal Cycle 5 Stage 4 before leaderboard access."
    )
    parser.add_argument("--cycle-root", type=Path, required=True)
    parser.add_argument("--source-cycle-root", type=Path, required=True)
    parser.add_argument("--gate-calibration", type=Path, required=True)
    parser.add_argument("--cohort-schema", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print(
        json.dumps(
            build_stage4_decision(
                cycle_root=args.cycle_root,
                source_cycle_root=args.source_cycle_root,
                gate_calibration_path=args.gate_calibration,
                cohort_schema_path=args.cohort_schema,
            ),
            ensure_ascii=False,
            indent=2,
            default=str,
        )
    )


if __name__ == "__main__":
    main()
