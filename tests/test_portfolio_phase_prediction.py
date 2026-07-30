from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from seawind_portfolio.phase_prediction import (
    PhaseDayRequest,
    Stage1ScreenEvidence,
    TargetDiscoveryEvidence,
    build_phase_day_prediction,
    phase_mix,
    reconstruct_phase,
    screen_phase_candidate,
    select_phase_target_scope,
)
from seawind_portfolio.phase_model import shift_profile


ANCHOR = np.linspace(10.0, 90.0, 24)


def config() -> SimpleNamespace:
    return SimpleNamespace(
        shifts=(-2, -1, 0, 1, 2),
        phase_weight=0.5,
    )


def test_phase_prediction_formula() -> None:
    q = np.array([0.0, 0.0, 0.5, 0.5, 0.0])
    mixed = phase_mix(ANCHOR, q, config().shifts)
    expected = 0.5 * ANCHOR + 0.5 * shift_profile(ANCHOR, 1)

    assert np.allclose(mixed, expected)
    assert np.allclose(
        reconstruct_phase(ANCHOR, q, 0.5, config().shifts),
        0.5 * ANCHOR + 0.5 * expected,
    )


def test_phase_day_output_reconciles_clipping_and_sidecar() -> None:
    timestamps = pd.date_range(
        "2024-01-01 01:00", periods=24, freq="h", tz="Asia/Seoul"
    )
    q = np.array([0.0, 0.0, 0.0, 1.0, 0.0])
    request = PhaseDayRequest(
        protocol_id="nested",
        target="G1",
        fold_id="F2",
        operational_day_id="2024-01-01",
        timestamps=tuple(timestamps),
        anchor_prediction=ANCHOR,
        capacity=np.full(24, 80.0),
        shift_probability=q,
        source_day_count=100,
        action_class_count=3,
        fallback_reason="NONE",
    )

    prediction, diagnostics = build_phase_day_prediction(request, config())

    assert {
        "anchor_prediction",
        "phase_mix_prediction",
        "phase_weight",
        "preclip_prediction",
        "effective_correction",
        "final_prediction",
        "clipping_delta",
    }.issubset(prediction.columns)
    assert np.all(prediction["final_prediction"] <= 80.0)
    assert np.allclose(
        prediction["clipping_delta"],
        prediction["final_prediction"] - prediction["preclip_prediction"],
    )
    assert diagnostics["q_delay_1h"] == 1.0
    assert diagnostics["shift_sign_contract"] == (
        "POSITIVE_DELAY_NEGATIVE_ADVANCE"
    )


def test_identity_fallback_is_exact_anchor_before_clipping() -> None:
    timestamps = pd.date_range(
        "2024-01-01 01:00", periods=24, freq="h", tz="Asia/Seoul"
    )
    request = PhaseDayRequest(
        protocol_id="nested",
        target="G1",
        fold_id="F2",
        operational_day_id="2024-01-01",
        timestamps=tuple(timestamps),
        anchor_prediction=ANCHOR,
        capacity=np.full(24, 100.0),
        shift_probability=np.array([0.0, 0.0, 1.0, 0.0, 0.0]),
        source_day_count=59,
        action_class_count=1,
        fallback_reason="INSUFFICIENT_PRIOR_DAYS",
    )
    prediction, diagnostics = build_phase_day_prediction(request, config())
    assert np.array_equal(
        prediction["preclip_prediction"].to_numpy(), ANCHOR
    )
    assert diagnostics["fallback_reason"] == "INSUFFICIENT_PRIOR_DAYS"


def test_stage1_is_f1_screen_rejection_only() -> None:
    calibration = SimpleNamespace(
        material_regression_limit=0.001,
        screen_negative_tolerance=0.0002,
    )
    rejected = screen_phase_candidate(
        Stage1ScreenEvidence(
            stage_id="F1_SCREEN",
            protocol_id="nested",
            total_delta=-0.0011,
            paired_bootstrap_improvement_probability=0.2,
            complete_day_blocks=30,
            score_enabled=True,
            integrity_pass=True,
        ),
        calibration,
        minimum_improvement_probability=0.1,
    )
    assert rejected.outcome == "REJECT"

    mild_negative = screen_phase_candidate(
        Stage1ScreenEvidence(
            stage_id="F1_SCREEN",
            protocol_id="nested",
            total_delta=-0.00005,
            paired_bootstrap_improvement_probability=0.5,
            complete_day_blocks=30,
            score_enabled=True,
            integrity_pass=True,
        ),
        calibration,
        minimum_improvement_probability=0.1,
    )
    assert mild_negative.outcome == "CONTINUE_TO_F1_DISCOVERY"

    integrity_only = screen_phase_candidate(
        Stage1ScreenEvidence(
            stage_id="F1_SCREEN",
            protocol_id="nested",
            total_delta=-1.0,
            paired_bootstrap_improvement_probability=0.0,
            complete_day_blocks=20,
            score_enabled=False,
            integrity_pass=True,
        ),
        calibration,
        minimum_improvement_probability=0.9,
    )
    assert integrity_only.outcome == "CONTINUE_INTEGRITY_ONLY"


def test_stage1_rejects_confirmation_or_stability_metric_inputs() -> None:
    calibration = SimpleNamespace(
        material_regression_limit=0.001,
        screen_negative_tolerance=0.0002,
    )
    for stage, protocol in (
        ("F2", "nested"),
        ("F3", "nested"),
        ("F1_SCREEN", "canonical"),
        ("F1_SCREEN", "recent"),
    ):
        with pytest.raises(ValueError, match="F1_SCREEN"):
            screen_phase_candidate(
                Stage1ScreenEvidence(
                    stage_id=stage,
                    protocol_id=protocol,
                    total_delta=0.0,
                    paired_bootstrap_improvement_probability=0.5,
                    complete_day_blocks=30,
                    score_enabled=True,
                    integrity_pass=True,
                ),
                calibration,
                minimum_improvement_probability=0.1,
            )


def test_f1_target_scope_is_union_of_independent_target_gates() -> None:
    scope = select_phase_target_scope(
        (
            TargetDiscoveryEvidence("G1", 0.0005, True),
            TargetDiscoveryEvidence("G2", -0.0001, True),
            TargetDiscoveryEvidence("G3", 0.0004, True),
        ),
        minimum_target_gain=0.0003,
    )
    assert scope.target_scope == ("G1", "G3")
    assert scope.status == "CONSTRUCTION_CANDIDATE"

    none = select_phase_target_scope(
        (
            TargetDiscoveryEvidence("G1", 0.0, True),
            TargetDiscoveryEvidence("G2", 0.0, True),
            TargetDiscoveryEvidence("G3", 0.0, True),
        ),
        minimum_target_gain=0.0003,
    )
    assert none.target_scope == ()
    assert none.status == "NOT_ELIGIBLE"
