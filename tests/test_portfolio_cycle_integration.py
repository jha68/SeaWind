from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest

from seawind_portfolio.access import RuntimeRoots, TrainerAccess
from seawind_portfolio.batches import EvaluationBatch, issue_label_access_manifest
from seawind_portfolio.calibration import GateCalibration
from seawind_portfolio.context import join_for_evaluation
from seawind_portfolio.contracts import (
    CycleRecord,
    DecisionOutcome,
    DecisionRecord,
    ExecutionStatus,
    ExpectedPredictionSlot,
)
from seawind_portfolio.decisions import (
    ParentSelectionRule,
    PolicyDecision,
    choose_next_parent,
)
from seawind_portfolio.gates import (
    EvidenceBundle,
    build_gate_matrix,
    classify_outcome,
)
from seawind_portfolio.policies import (
    PolicyArtifactPart,
    PolicyParts,
    seal_candidate_policy,
)
from seawind_portfolio.refit import (
    FrozenPolicyManifest,
    FullRefitManifest,
    PolicyExecutionContract,
    assert_full_refit_parity,
)
from seawind_portfolio.registry import RegistryStore
from seawind_portfolio.scoring import score_official


def slot(policy_id: str, stage: str) -> ExpectedPredictionSlot:
    return ExpectedPredictionSlot(
        candidate_policy_id=policy_id,
        protocol_id="nested",
        fold_id=stage,
        target_scope=("G3",),
        seed_or_aggregate="aggregate",
    )


def calibration() -> GateCalibration:
    return GateCalibration(
        numeric_score_tolerance=1e-12,
        non_degradation_tolerance=0.0001,
        screen_negative_tolerance=0.0002,
        minimum_material_gain=0.0003,
        material_regression_limit=0.001,
        bounded_upside_margin=0.0005,
        worst_target_regression_limit=0.001,
        worst_cohort_regression_limit=0.002,
        specialist_volume_auto_limit=0.05,
        specialist_volume_reject_limit=0.10,
        combination_volume_limit=0.05,
        minimum_cohort_official_rows=120,
        minimum_cohort_operational_days=15,
        minimum_bootstrap_day_blocks=15,
        uses_numeric_tolerance_for_promotion=False,
    )


def evaluation_tables() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    keys = {
        "protocol_id": ["nested", "nested"],
        "target": ["G3", "G3"],
        "fold_id": ["F2", "F2"],
        "forecast_kst_dtm": pd.date_range(
            "2024-01-01 01:00",
            periods=2,
            freq="h",
            tz="Asia/Seoul",
        ),
    }
    prediction = pd.DataFrame(
        {
            **keys,
            "preclip_prediction": [50.0, 60.0],
            "final_prediction": [50.0, 60.0],
            "clipping_delta": [0.0, 0.0],
        }
    )
    context = pd.DataFrame({**keys, "capacity": [100.0, 100.0]})
    labels = pd.DataFrame(
        {
            **keys,
            "actual": [50.0, 60.0],
            "is_official": [True, True],
        }
    )
    return prediction, context, labels


def artifact(role: str, policy_hash: str = "policy-hash") -> PolicyArtifactPart:
    return PolicyArtifactPart(
        artifact_id=f"artifact_{role.lower()}",
        artifact_role=role,
        protocol_id=role.lower(),
        fold_id=role,
        frozen_policy_hash=policy_hash,
    )


def test_synthetic_f2_to_f3_cycle_closes_before_decision_and_refit(
    tmp_path: Path,
) -> None:
    roots = RuntimeRoots.under(tmp_path)
    for root in roots.all_roots():
        root.mkdir(parents=True, exist_ok=True)
    for stage in ("F1", "F2"):
        (roots.training_labels_authorized / f"{stage}.parquet").touch()

    f2 = EvaluationBatch("batch_f2", "cycle_001", "F2")
    f2.register_expected((slot("P0", "F2"), slot("P2", "F2")))
    f2.mark_not_eligible("P1", "no F1 survivor")
    f2.bind_artifact(slot("P0", "F2"), "parent_f2")
    f2.bind_artifact(slot("P2", "F2"), "g3_f2")
    f2.seal()
    f2.release_metrics()
    label_manifest = issue_label_access_manifest(f2, "f3-contract")
    assert TrainerAccess(roots).open_training_actual(
        "F2", label_manifest
    ).exists()

    f3 = EvaluationBatch("batch_f3", "cycle_001", "F3")
    f3.register_expected(
        (slot("P0", "F3"), slot("P2", "F3"), slot("P4", "F3"))
    )
    for expected, artifact_id in (
        (slot("P0", "F3"), "parent_f3"),
        (slot("P2", "F3"), "g3_f3"),
        (slot("P4", "F3"), "combined_f3"),
    ):
        f3.bind_artifact(expected, artifact_id)
    f3.seal()
    f3.release_metrics()

    policy = seal_candidate_policy(
        PolicyParts(
            candidate_policy_id="P2",
            cycle_id="cycle_001",
            hypothesis_id="T1_G3",
            parent_policy_id="P0",
            role="BOUNDED_SPECIALIST",
            target_scope=("G3",),
            artifacts=tuple(
                artifact(role)
                for role in (
                    "F2",
                    "F3",
                    "CANONICAL",
                    "RECENT",
                    "DIAGNOSTIC",
                    "IDENTITY",
                    "REPLAY",
                    "SEED_AGGREGATE",
                )
            ),
            seed_aggregation_contract="MEAN_17_42_73",
            required_artifact_roles=(
                "F2",
                "F3",
                "CANONICAL",
                "RECENT",
                "DIAGNOSTIC",
                "IDENTITY",
                "REPLAY",
                "SEED_AGGREGATE",
            ),
            frozen_policy_hash="policy-hash",
            comparison_policy_id="P0",
        )
    )
    evidence = EvidenceBundle(
        role="BOUNDED_SPECIALIST",
        f2_delta=0.0004,
        f3_delta=0.0004,
        canonical_delta=0.0004,
        recent_delta=0.0004,
        worst_target_delta=-0.0002,
        worst_cohort_delta=-0.0003,
        target_volume_delta=0.02,
        integrity_pass=True,
        identity_pass=True,
        chronology_pass=True,
        replay_pass=True,
        orthogonal_gain_pass=True,
        nested_combination_gain=None,
        evidence_artifact_id="evaluation_bundle",
    )
    matrix = build_gate_matrix(evidence, calibration())
    outcome = classify_outcome(matrix, calibration())
    assert outcome is DecisionOutcome.CYCLE_APPROVED
    selected = choose_next_parent(
        (
            PolicyDecision(
                candidate_policy_id=policy.candidate_policy_id,
                outcome=outcome,
                nested_promotion_metric=0.0004,
                dual_selection_delta=0.0004,
                worst_target_delta=-0.0002,
                complexity_rank=1,
                mean_absolute_correction=0.01,
                axis="G3",
                is_combined=False,
                combination_gate_pass=False,
                lineage_id="T1_G3",
            ),
        ),
        ParentSelectionRule(("G3", "PHASE", "G1")),
    )
    assert selected == "P2"

    execution = PolicyExecutionContract(
        component_ids=("G3",),
        target_scope=("G3",),
        correction_cap=0.04,
        seed_aggregation_contract="MEAN_17_42_73",
        preprocessing_hash="preprocess",
        feature_schema_hash="features",
        router_level="NONE",
        phase_ordering=("AMPLITUDE", "CLIP"),
        training_procedure_hash="training",
        hyperparameter_hash="hyperparameters",
    )
    assert_full_refit_parity(
        FrozenPolicyManifest("P2", "policy-hash", execution),
        FullRefitManifest(
            full_refit_run_id="refit_001",
            source_candidate_policy_id="P2",
            source_decision_id="decision_001",
            frozen_policy_hash="policy-hash",
            full_refit_of_lineage_id="T1_G3",
            training_data_manifest_hash="history",
            test_prediction_artifact_id="test",
            test_prediction_hash="test-hash",
            execution_contract=execution,
        ),
    )


def test_integration_tamper_barriers_fail_closed(tmp_path: Path) -> None:
    incomplete = EvaluationBatch("batch_f3", "cycle_001", "F3")
    incomplete.register_expected((slot("P0", "F3"), slot("P4", "F3")))
    incomplete.bind_artifact(slot("P0", "F3"), "parent")
    with pytest.raises(RuntimeError, match="batch"):
        incomplete.release_metrics()

    prediction, context, labels = evaluation_tables()
    tampered_context = context.copy()
    tampered_context["capacity"] = 40.0
    with pytest.raises(ValueError, match="clipping"):
        join_for_evaluation(prediction, tampered_context, labels)

    with pytest.raises(ValueError, match="frozen policy hash"):
        seal_candidate_policy(
            PolicyParts(
                candidate_policy_id="P4",
                cycle_id="cycle_001",
                hypothesis_id="COMBINATION",
                parent_policy_id="P0",
                role="COMBINATION",
                target_scope=("G3",),
                artifacts=(artifact("F2"), artifact("F3", "tampered")),
                seed_aggregation_contract="NONE",
                required_artifact_roles=("F2", "F3"),
                frozen_policy_hash="policy-hash",
                comparison_policy_id="P0",
            )
        )


def test_decided_cycle_root_detects_gate_or_decision_tampering(
    tmp_path: Path,
) -> None:
    store = RegistryStore(tmp_path)
    cycle = CycleRecord(
        cycle_id="cycle_001",
        cycle_contract_hash="contract",
        frozen_parent_policy_id="P0",
        eligible_hypothesis_ids=("T1_G3",),
        fold_schema_version="fold",
        scorer_version="scorer",
        gate_calibration_hash="gates",
        metric_schema_version="metrics",
        cohort_schema_version="cohorts",
        operational_day_schema_version="days",
        pre_f3_selection_rule_hash="pre-f3",
        parent_selection_rule_hash="parent",
        combination_policy_hash="combination",
        label_access_manifest_hash="labels",
        status=ExecutionStatus.DECIDED,
    )
    decision = DecisionRecord(
        decision_id="decision_001",
        cycle_id="cycle_001",
        candidate_policy_ids=("P2",),
        gate_id="gate-v1",
        gate_calibration_hash="gates",
        decision_input_hash="inputs",
        gate_result_hash="results",
        decision_outcome=DecisionOutcome.CYCLE_APPROVED,
        decision_reason="all gates passed",
        decided_at="2026-07-30T00:00:00Z",
    )
    store.create(cycle)
    decision_path = store.create(decision)
    store.seal_root_manifest("cycle_001")
    assert store.validate_root_manifest("cycle_001")

    payload = json.loads(decision_path.read_text(encoding="utf-8"))
    payload["gate_result_hash"] = "tampered"
    decision_path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="root manifest"):
        store.validate_root_manifest("cycle_001")


def test_sealed_prediction_scores_only_after_authorized_three_way_join() -> None:
    prediction, context, labels = evaluation_tables()
    evaluated = join_for_evaluation(prediction, context, labels)
    metrics = score_official(evaluated)
    assert metrics.official_total == pytest.approx(1.0)
