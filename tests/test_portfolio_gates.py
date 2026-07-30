from __future__ import annotations

from dataclasses import replace

import pytest

from seawind_portfolio.calibration import GateCalibration
from seawind_portfolio.contracts import DecisionOutcome
from seawind_portfolio.gates import (
    CohortEvidence,
    EvidenceBundle,
    build_gate_matrix,
    classify_outcome,
    eligible_hard_cohort,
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


def passing_evidence(**overrides: object) -> EvidenceBundle:
    values: dict[str, object] = {
        "role": "BOUNDED_SPECIALIST",
        "f2_delta": 0.0004,
        "f3_delta": 0.0004,
        "canonical_delta": 0.0004,
        "recent_delta": 0.0004,
        "worst_target_delta": -0.0002,
        "worst_cohort_delta": -0.0003,
        "target_volume_delta": 0.02,
        "integrity_pass": True,
        "identity_pass": True,
        "chronology_pass": True,
        "replay_pass": True,
        "orthogonal_gain_pass": True,
        "nested_combination_gain": None,
        "evidence_artifact_id": "evaluation_bundle_001",
    }
    values.update(overrides)
    return EvidenceBundle(**values)


def test_all_gates_pass_to_cycle_approved() -> None:
    matrix = build_gate_matrix(passing_evidence(), calibration())

    assert classify_outcome(matrix, calibration()) is DecisionOutcome.CYCLE_APPROVED
    assert all(result.pass_fail for result in matrix.results)


def test_bounded_upside_allows_only_one_scalar_miss_within_margin() -> None:
    evidence = passing_evidence(f2_delta=0.0001, f3_delta=0.0001)
    matrix = build_gate_matrix(evidence, calibration())

    failed = [result for result in matrix.results if not result.pass_fail]
    assert [result.gate_name for result in failed] == ["NESTED_MATERIAL_GAIN"]
    assert classify_outcome(matrix, calibration()) is DecisionOutcome.BOUNDED_UPSIDE

    two_misses = build_gate_matrix(
        replace(evidence, canonical_delta=-0.0002),
        calibration(),
    )
    assert classify_outcome(two_misses, calibration()) is DecisionOutcome.REJECT


def test_bounded_upside_never_waives_integrity_direction_or_cohort() -> None:
    for changed in (
        {"integrity_pass": False},
        {"recent_delta": -0.0002},
        {"worst_cohort_delta": -0.0021},
    ):
        matrix = build_gate_matrix(passing_evidence(**changed), calibration())
        assert classify_outcome(matrix, calibration()) not in {
            DecisionOutcome.CYCLE_APPROVED,
            DecisionOutcome.BOUNDED_UPSIDE,
        }


def test_specialist_volume_is_approved_held_or_rejected_by_band() -> None:
    approved = build_gate_matrix(
        passing_evidence(target_volume_delta=0.049),
        calibration(),
    )
    held = build_gate_matrix(
        passing_evidence(target_volume_delta=0.07),
        calibration(),
    )
    rejected = build_gate_matrix(
        passing_evidence(target_volume_delta=0.11),
        calibration(),
    )

    assert classify_outcome(approved, calibration()) is DecisionOutcome.CYCLE_APPROVED
    assert classify_outcome(held, calibration()) is DecisionOutcome.HOLD
    assert classify_outcome(rejected, calibration()) is DecisionOutcome.REJECT


def test_cohort_eligibility_requires_rows_days_and_bootstrap_blocks() -> None:
    eligible = CohortEvidence(
        cohort_id="month_01",
        official_rows=120,
        operational_days=15,
        bootstrap_day_blocks=15,
    )
    too_small = replace(eligible, official_rows=119)

    assert eligible_hard_cohort(eligible, calibration())
    assert not eligible_hard_cohort(too_small, calibration())


def test_orthogonal_role_requires_paired_gain_not_just_low_correlation() -> None:
    failed = build_gate_matrix(
        passing_evidence(role="ORTHOGONAL_DIVERSITY", orthogonal_gain_pass=False),
        calibration(),
    )
    assert classify_outcome(failed, calibration()) is DecisionOutcome.REJECT

    passed = build_gate_matrix(
        passing_evidence(role="ORTHOGONAL_DIVERSITY"),
        calibration(),
    )
    assert (
        classify_outcome(passed, calibration())
        is DecisionOutcome.ORTHOGONAL_DIVERSITY
    )
