from __future__ import annotations

import pandas as pd
import pytest

from seawind_portfolio.residual_audit import compare_prediction_replay


def _prediction(value: float) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "protocol_id": ["nested"],
            "target": ["kpx_group_1"],
            "fold_id": ["G12-F2"],
            "forecast_kst_dtm": [
                pd.Timestamp("2023-07-01 01:00", tz="Asia/Seoul")
            ],
            "anchor_prediction": [10.0],
            "raw_correction": [value],
            "bounded_correction": [value],
            "preclip_prediction": [10.0 + value],
            "effective_correction": [value],
            "final_prediction": [10.0 + value],
            "clipping_delta": [0.0],
        }
    )


def test_exact_replay_requires_identical_prediction_values() -> None:
    result = compare_prediction_replay(
        _prediction(1.0),
        _prediction(1.0),
        replay_mode="EXACT",
        tolerance=0.0,
    )

    assert result["passed"] is True
    assert result["max_abs_difference"] == 0.0


def test_tolerance_replay_uses_frozen_numeric_limit() -> None:
    result = compare_prediction_replay(
        _prediction(1.0),
        _prediction(1.0 + 5e-11),
        replay_mode="TOLERANCE",
        tolerance=1e-10,
    )
    assert result["passed"] is True

    with pytest.raises(ValueError, match="exceeds"):
        compare_prediction_replay(
            _prediction(1.0),
            _prediction(1.0 + 5e-9),
            replay_mode="TOLERANCE",
            tolerance=1e-10,
        )
