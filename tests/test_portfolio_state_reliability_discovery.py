from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from seawind_portfolio.state_reliability_contract import (
    load_state_reliability_config,
)
from seawind_portfolio.state_reliability_discovery import (
    run_state_reliability_f1_walk_forward,
)


CONFIG = load_state_reliability_config(
    Path("configs/portfolio_t2_g1_state_reliability_v1.json")
)


def test_state_reliability_walk_forward_is_prior_and_identity_safe():
    timestamp = pd.date_range(
        "2023-01-01 01:00",
        periods=24 * 35,
        freq="h",
        tz="Asia/Seoul",
    )
    base_rows = []
    context_rows = []
    label_rows = []
    for target in ("kpx_group_1", "kpx_group_2"):
        for index, current in enumerate(timestamp):
            correction = 2.0 if target == "kpx_group_1" else 0.0
            base_rows.append(
                {
                    "protocol_id": "nested",
                    "target": target,
                    "fold_id": "G12-F1",
                    "forecast_kst_dtm": current,
                    "anchor_prediction": 30.0,
                    "raw_correction": correction,
                    "bounded_correction": correction,
                    "effective_correction": correction,
                    "preclip_prediction": 30.0 + correction,
                    "final_prediction": 30.0 + correction,
                    "clipping_delta": 0.0,
                }
            )
            context_rows.append(
                {
                    "protocol_id": "nested",
                    "target": target,
                    "fold_id": "G12-F1",
                    "forecast_kst_dtm": current,
                    "capacity": 100.0,
                    "operational_day_id": str(
                        (current - pd.Timedelta(hours=1)).date()
                    ),
                    "parent_cf": 0.3,
                    "parent_delta_1h_cf": 0.0,
                    "parent_delta_2h_cf": 0.0,
                    "parent_curvature_cf": 0.0,
                    "hour_sin": np.sin(2 * np.pi * current.hour / 24),
                    "hour_cos": np.cos(2 * np.pi * current.hour / 24),
                    "month_sin": 0.0,
                    "month_cos": 1.0,
                    "gfs_wind_speed_10m": 3.0,
                    "ldaps_wind_speed_10m": 5.0,
                    "gfs_gust_surface": 7.0,
                    "wind_speed_10m_difference": -2.0,
                    "wind_vector_10m_distance": 3.0,
                }
            )
            if target == "kpx_group_1":
                label_rows.append(
                    {
                        "protocol_id": "nested",
                        "target": target,
                        "fold_id": "G12-F1",
                        "forecast_kst_dtm": current,
                        "actual_cf": 0.32 if index % 2 == 0 else 0.28,
                        "is_official": True,
                    }
                )

    prediction, diagnostics = run_state_reliability_f1_walk_forward(
        pd.DataFrame(base_rows),
        pd.DataFrame(context_rows),
        pd.DataFrame(label_rows),
        CONFIG,
    )

    assert (
        pd.to_datetime(
            diagnostics.loc[
                diagnostics["history_max_timestamp"].notna(),
                "history_max_timestamp",
            ]
        )
        < pd.to_datetime(
            diagnostics.loc[
                diagnostics["history_max_timestamp"].notna(),
                "validation_start",
            ]
        )
    ).all()
    identity = prediction.loc[prediction["target"].eq("kpx_group_2")]
    assert (identity["effective_correction"] == 0.0).all()
    assert diagnostics["fold_included"].all()
