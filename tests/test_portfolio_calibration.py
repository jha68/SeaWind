from __future__ import annotations

import pytest

from seawind_portfolio.calibration import (
    GateCalibration,
    HistoricalEvidence,
    HistoricalRoleEvidence,
    ReplayPair,
    calibrate_experimental_thresholds,
    calibrate_numeric_tolerance,
)


def historical_evidence() -> HistoricalEvidence:
    return HistoricalEvidence(
        roles=(
            HistoricalRoleEvidence("null_replay", (0.0, 1e-13, -1e-13)),
            HistoricalRoleEvidence("seed_replay", (0.00002, -0.00003, 0.00001)),
            HistoricalRoleEvidence("failed_base", (-0.0015, -0.0012)),
            HistoricalRoleEvidence("historical_phase", (0.0004, 0.0006)),
        ),
        bootstrap_deltas=(-0.00004, 0.00002, 0.00005, -0.00003),
    )


def test_numeric_and_non_degradation_tolerance_are_distinct() -> None:
    calibration = calibrate_experimental_thresholds(historical_evidence())

    assert calibration.numeric_score_tolerance < (
        calibration.non_degradation_tolerance
    )
    assert not calibration.uses_numeric_tolerance_for_promotion
    assert calibration.non_degradation_tolerance < calibration.minimum_material_gain
    assert calibration.minimum_material_gain < calibration.material_regression_limit


def test_numeric_tolerance_uses_only_identical_prediction_replays() -> None:
    pairs = (
        ReplayPair(0.6, 0.6 + 1e-13, identical_prediction=True),
        ReplayPair(0.6, 0.61, identical_prediction=False),
    )

    tolerance = calibrate_numeric_tolerance(pairs)

    assert 1e-13 <= tolerance < 1e-10


def test_calibration_requires_null_failure_and_stable_roles() -> None:
    missing_failure = HistoricalEvidence(
        roles=(
            HistoricalRoleEvidence("null_replay", (0.0,)),
            HistoricalRoleEvidence("seed_replay", (0.0,)),
            HistoricalRoleEvidence("historical_phase", (0.0004,)),
        ),
        bootstrap_deltas=(0.0,),
    )
    with pytest.raises(ValueError, match="failure"):
        calibrate_experimental_thresholds(missing_failure)

    missing_stable = HistoricalEvidence(
        roles=(
            HistoricalRoleEvidence("null_replay", (0.0,)),
            HistoricalRoleEvidence("seed_replay", (0.0,)),
            HistoricalRoleEvidence("failed_base", (-0.001,)),
        ),
        bootstrap_deltas=(0.0,),
    )
    with pytest.raises(ValueError, match="stable"):
        calibrate_experimental_thresholds(missing_stable)


def test_gate_calibration_rejects_numeric_tolerance_reuse() -> None:
    with pytest.raises(ValueError, match="numeric_score_tolerance"):
        GateCalibration(
            numeric_score_tolerance=0.0001,
            non_degradation_tolerance=0.0001,
            screen_negative_tolerance=0.0001,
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
            uses_numeric_tolerance_for_promotion=True,
        )

