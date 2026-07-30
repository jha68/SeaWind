from __future__ import annotations

from seawind_portfolio.calibration import GateCalibration
from seawind_portfolio.contracts import DecisionOutcome
from seawind_portfolio.residual_decision import decide_residual_policy


CALIBRATION = GateCalibration(
    numeric_score_tolerance=2e-13,
    non_degradation_tolerance=5e-5,
    screen_negative_tolerance=5e-5,
    minimum_material_gain=0.0007220979,
    material_regression_limit=0.0014441958,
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


def _decision(*, volume: float, worst_cohort: float = 0.0):
    return decide_residual_policy(
        f2_portfolio_delta=0.006,
        f3_portfolio_delta=0.008,
        canonical_portfolio_delta=0.005,
        recent_portfolio_delta=0.006,
        worst_target_delta=0.0,
        worst_cohort_delta=worst_cohort,
        target_volume_delta=volume,
        integrity_pass=True,
        identity_pass=True,
        chronology_pass=True,
        replay_pass=True,
        evidence_artifact_id="evidence",
        calibration=CALIBRATION,
    )


def test_residual_policy_is_cycle_approved_below_auto_volume_limit() -> None:
    _, outcome = _decision(volume=0.04)
    assert outcome is DecisionOutcome.CYCLE_APPROVED


def test_residual_policy_is_hold_between_auto_and_reject_volume_limits() -> None:
    matrix, outcome = _decision(volume=0.08)
    assert outcome is DecisionOutcome.HOLD
    volume = next(
        result for result in matrix.results if result.gate_name == "VOLUME_GUARD"
    )
    assert volume.pass_fail is False


def test_residual_policy_rejects_hard_cohort_regression() -> None:
    _, outcome = _decision(volume=0.04, worst_cohort=-0.0021)
    assert outcome is DecisionOutcome.REJECT
