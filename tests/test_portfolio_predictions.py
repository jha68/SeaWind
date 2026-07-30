from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from seawind_portfolio.predictions import (
    build_additive_prediction,
    build_base_prediction,
    build_phase_prediction,
    validate_prediction_core,
)


KEY = {
    "protocol_id": ["nested"],
    "target": ["G3"],
    "fold_id": ["F2"],
    "forecast_kst_dtm": pd.to_datetime(["2024-01-01 01:00"]).tz_localize(
        "Asia/Seoul"
    ),
}


def test_base_reconciliation() -> None:
    frame = pd.DataFrame({**KEY, "model_raw_prediction": [120.0], "capacity": [95.0]})

    out = build_base_prediction(frame)

    assert out.loc[0, "preclip_prediction"] == 120.0
    assert out.loc[0, "final_prediction"] == 95.0
    assert out.loc[0, "clipping_delta"] == -25.0
    assert "capacity" not in out.columns


def test_additive_reconciliation() -> None:
    frame = pd.DataFrame(
        {
            **KEY,
            "anchor_prediction": [90.0],
            "raw_correction": [30.0],
            "bounded_correction": [10.0],
            "capacity": [95.0],
        }
    )

    out = build_additive_prediction(frame)

    assert out.loc[0, "preclip_prediction"] == 100.0
    assert out.loc[0, "final_prediction"] == 95.0
    assert out.loc[0, "effective_correction"] == 10.0
    assert out.loc[0, "clipping_delta"] == -5.0
    assert "capacity" not in out.columns


def test_phase_reconciliation() -> None:
    frame = pd.DataFrame(
        {
            **KEY,
            "anchor_prediction": [40.0],
            "phase_mix_prediction": [60.0],
            "phase_weight": [0.5],
            "capacity": [45.0],
        }
    )

    out = build_phase_prediction(frame)

    assert out.loc[0, "preclip_prediction"] == 50.0
    assert out.loc[0, "final_prediction"] == 45.0
    assert out.loc[0, "effective_correction"] == 10.0
    assert out.loc[0, "clipping_delta"] == -5.0
    assert "capacity" not in out.columns


def test_phase_weight_must_be_probability() -> None:
    frame = pd.DataFrame(
        {
            **KEY,
            "anchor_prediction": [40.0],
            "phase_mix_prediction": [60.0],
            "phase_weight": [1.1],
            "capacity": [100.0],
        }
    )
    with pytest.raises(ValueError, match="phase_weight"):
        build_phase_prediction(frame)


def test_prediction_builder_rejects_nonpositive_capacity() -> None:
    frame = pd.DataFrame({**KEY, "model_raw_prediction": [1.0], "capacity": [0.0]})
    with pytest.raises(ValueError, match="capacity"):
        build_base_prediction(frame)


def test_core_reconciliation_detects_tampering() -> None:
    frame = pd.DataFrame(
        {
            **KEY,
            "preclip_prediction": [100.0],
            "final_prediction": [95.0],
            "clipping_delta": [1.0],
        }
    )
    with pytest.raises(ValueError, match="clipping_delta"):
        validate_prediction_core(frame)


def test_prediction_builder_rejects_label_columns() -> None:
    frame = pd.DataFrame(
        {
            **KEY,
            "model_raw_prediction": [1.0],
            "capacity": [10.0],
            "actual": [2.0],
        }
    )
    with pytest.raises(ValueError, match="actual"):
        build_base_prediction(frame)


def test_clipping_normalizes_negative_zero() -> None:
    frame = pd.DataFrame({**KEY, "model_raw_prediction": [-0.0], "capacity": [10.0]})
    out = build_base_prediction(frame)
    assert out.loc[0, "final_prediction"] == 0.0
    assert not np.signbit(out.loc[0, "final_prediction"])
