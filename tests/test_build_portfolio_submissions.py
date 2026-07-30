from __future__ import annotations

import pandas as pd

from build_portfolio_submissions import build_submission_frame


def test_submission_builder_preserves_sample_order_and_uses_test_values():
    sample = pd.DataFrame(
        {
            "forecast_id": ["forecast_0002", "forecast_0001"],
            "forecast_kst_dtm": [
                "2025-01-01 02:00:00",
                "2025-01-01 01:00:00",
            ],
            "kpx_group_1": [0, 0],
            "kpx_group_2": [0, 0],
        }
    )
    prediction = pd.DataFrame(
        {
            "forecast_kst_dtm": pd.to_datetime(
                [
                    "2025-01-01 01:00:00",
                    "2025-01-01 02:00:00",
                    "2025-01-01 01:00:00",
                    "2025-01-01 02:00:00",
                ]
            ).tz_localize("Asia/Seoul"),
            "target": [
                "kpx_group_1",
                "kpx_group_1",
                "kpx_group_2",
                "kpx_group_2",
            ],
            "final_prediction": [10.0, 20.0, 30.0, 40.0],
        }
    )

    result = build_submission_frame(sample, prediction)

    assert result["forecast_id"].tolist() == [
        "forecast_0002",
        "forecast_0001",
    ]
    assert result["kpx_group_1"].tolist() == [20.0, 10.0]
    assert result["kpx_group_2"].tolist() == [40.0, 30.0]
