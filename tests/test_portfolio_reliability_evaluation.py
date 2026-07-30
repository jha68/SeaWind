from __future__ import annotations

from seawind_portfolio.reliability_evaluation import (
    ReliabilityF1Evidence,
    select_reliability_f1_survivor,
)


def _calibration() -> object:
    return type(
        "Calibration",
        (),
        {
            "material_regression_limit": 0.0014,
            "minimum_material_gain": 0.0007,
            "non_degradation_tolerance": 0.00005,
        },
    )()


def test_reliability_f1_survives_only_all_frozen_gates() -> None:
    evidence = ReliabilityF1Evidence(
        screen_target_total_delta=0.001,
        discovery_target_total_delta=0.002,
        discovery_portfolio_total_delta=0.0008,
        identity_pass=True,
    )
    assert (
        select_reliability_f1_survivor(evidence, _calibration())
        == "SURVIVOR_FROZEN"
    )


def test_reliability_f1_rejects_material_screen_or_portfolio_loss() -> None:
    bad_screen = ReliabilityF1Evidence(
        screen_target_total_delta=-0.0015,
        discovery_target_total_delta=0.01,
        discovery_portfolio_total_delta=0.01,
        identity_pass=True,
    )
    bad_portfolio = ReliabilityF1Evidence(
        screen_target_total_delta=0.0,
        discovery_target_total_delta=0.01,
        discovery_portfolio_total_delta=-0.0001,
        identity_pass=True,
    )
    assert (
        select_reliability_f1_survivor(bad_screen, _calibration())
        == "NOT_ELIGIBLE"
    )
    assert (
        select_reliability_f1_survivor(bad_portfolio, _calibration())
        == "NOT_ELIGIBLE"
    )
