from __future__ import annotations

import inspect

import numpy as np
import pandas as pd
import pytest

import audit_portfolio_phase
from audit_portfolio_phase import (
    audit_phase_prediction,
    compose_with_frozen_phase_q,
)
from seawind_portfolio.phase_prediction import PhaseDayRequest, build_phase_day_prediction


def config() -> object:
    return type(
        "Config",
        (),
        {"shifts": (-2, -1, 0, 1, 2), "phase_weight": 0.5},
    )()


def prediction_fixture() -> tuple[pd.DataFrame, pd.DataFrame]:
    anchor = np.linspace(10.0, 90.0, 24)
    timestamps = pd.date_range(
        "2024-01-01 01:00", periods=24, freq="h", tz="Asia/Seoul"
    )
    prediction, diagnostic = build_phase_day_prediction(
        PhaseDayRequest(
            protocol_id="nested",
            target="G1",
            fold_id="F2",
            operational_day_id="2024-01-01",
            timestamps=tuple(timestamps),
            anchor_prediction=anchor,
            capacity=np.full(24, 100.0),
            shift_probability=np.array([0.0, 0.0, 0.2, 0.8, 0.0]),
            source_day_count=100,
            action_class_count=3,
            fallback_reason="NONE",
        ),
        config(),
    )
    return prediction, pd.DataFrame([diagnostic])


def test_independent_audit_reconciles_q_phase_clipping_and_feature_count() -> None:
    prediction, diagnostics = prediction_fixture()
    result = audit_phase_prediction(
        prediction,
        diagnostics,
        feature_count=43,
        expected_target_scope=("G1",),
        numeric_tolerance=1e-12,
    )
    assert result.passed
    assert result.phase_formula_max_abs_delta <= 1e-12
    assert result.clipping_formula_max_abs_delta <= 1e-12


def test_independent_audit_detects_prediction_and_identity_tampering() -> None:
    prediction, diagnostics = prediction_fixture()
    tampered = prediction.copy()
    tampered.loc[5, "preclip_prediction"] += 1.0
    result = audit_phase_prediction(
        tampered,
        diagnostics,
        feature_count=43,
        expected_target_scope=("G1",),
        numeric_tolerance=1e-12,
    )
    assert not result.passed

    prediction, diagnostics = prediction_fixture()
    diagnostics.loc[0, "fallback_reason"] = "INSUFFICIENT_PRIOR_DAYS"
    result = audit_phase_prediction(
        prediction,
        diagnostics,
        feature_count=43,
        expected_target_scope=("G1",),
        numeric_tolerance=1e-12,
    )
    assert not result.identity_parity


def test_missing_day_diagnostic_is_allowed_only_for_exact_identity_boundary() -> None:
    prediction, diagnostics = prediction_fixture()
    boundary = prediction.iloc[[0]].copy()
    boundary["forecast_kst_dtm"] = pd.Timestamp(
        "2024-01-01 00:00",
        tz="Asia/Seoul",
    )
    boundary["phase_mix_prediction"] = boundary["anchor_prediction"]
    boundary["preclip_prediction"] = boundary["anchor_prediction"]
    boundary["effective_correction"] = 0.0
    boundary["final_prediction"] = boundary["anchor_prediction"]
    boundary["clipping_delta"] = 0.0

    result = audit_phase_prediction(
        pd.concat([boundary, prediction], ignore_index=True),
        diagnostics,
        feature_count=43,
        expected_target_scope=("G1",),
        numeric_tolerance=1e-12,
    )
    assert result.passed

    tampered = boundary.copy()
    tampered["preclip_prediction"] += 1.0
    with pytest.raises(ValueError, match="diagnostics"):
        audit_phase_prediction(
            pd.concat([tampered, prediction], ignore_index=True),
            diagnostics,
            feature_count=43,
            expected_target_scope=("G1",),
            numeric_tolerance=1e-12,
        )


def test_combination_uses_q_from_original_parent_on_amplitude_profile() -> None:
    original = np.linspace(10.0, 90.0, 24)
    amplitude = original + 5.0
    q = np.array([0.0, 0.0, 0.0, 1.0, 0.0])
    combined = compose_with_frozen_phase_q(
        original_parent_profile=original,
        amplitude_corrected_profile=amplitude,
        frozen_q=q,
        shifts=(-2, -1, 0, 1, 2),
        phase_weight=0.5,
    )
    expected_mix = amplitude.copy()
    expected_mix[1:] = amplitude[:-1]
    expected = 0.5 * amplitude + 0.5 * expected_mix
    assert np.allclose(combined, expected)


def test_auditor_does_not_import_phase_training_or_prediction_math() -> None:
    source = inspect.getsource(audit_portfolio_phase)
    assert "from seawind_portfolio.phase_model" not in source
    assert "from seawind_portfolio.phase_prediction" not in source
    assert "from seawind_portfolio.scoring" not in source
