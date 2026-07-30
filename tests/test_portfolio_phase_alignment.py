from __future__ import annotations

import pandas as pd
import pytest

from seawind_portfolio.phase_alignment import align_phase_rows


def test_align_phase_rows_builds_label_free_exact_join() -> None:
    parent = pd.DataFrame(
        {
            "target": ["kpx_group_1", "kpx_group_3"],
            "fold_id": ["G12-F1", "G3-F1"],
            "forecast_kst_dtm": [
                "2023-01-01 01:00:00",
                "2023-07-01 01:00:00",
            ],
            "prediction": [10_000.0, 9_000.0],
            "actual": [10_500.0, 9_500.0],
            "is_official_eval": [True, True],
        }
    )
    gefs = pd.DataFrame(
        {
            "forecast_kst_dtm": [
                "2023-01-01 01:00:00",
                "2023-07-01 01:00:00",
            ],
            "gefs_geavg_wind_speed_10_g1": [5.0, 6.0],
            "gefs_geavg_wind_speed_10_g2": [7.0, 8.0],
            "gefs_geavg_wind_speed_10_g3": [9.0, 10.0],
        }
    )

    aligned = align_phase_rows(
        parent,
        gefs,
        gefs_columns={
            "kpx_group_1": "gefs_geavg_wind_speed_10_g1",
            "kpx_group_2": "gefs_geavg_wind_speed_10_g2",
            "kpx_group_3": "gefs_geavg_wind_speed_10_g3",
        },
        capacities={
            "kpx_group_1": 21_600.0,
            "kpx_group_2": 21_600.0,
            "kpx_group_3": 21_000.0,
        },
    )

    assert tuple(aligned["gefs_wind_speed"]) == (5.0, 10.0)
    assert tuple(aligned["capacity"]) == (21_600.0, 21_000.0)
    assert "actual" not in aligned
    assert "is_official_eval" not in aligned
    assert aligned["protocol_id"].eq("nested").all()
    assert str(aligned["forecast_kst_dtm"].dt.tz) == "Asia/Seoul"


def test_align_phase_rows_rejects_missing_gefs_key() -> None:
    parent = pd.DataFrame(
        {
            "target": ["kpx_group_1"],
            "fold_id": ["G12-F1"],
            "forecast_kst_dtm": ["2023-01-01 01:00:00"],
            "prediction": [10_000.0],
        }
    )
    empty_gefs = pd.DataFrame(
        columns=[
            "forecast_kst_dtm",
            "gefs_geavg_wind_speed_10_g1",
        ]
    )

    with pytest.raises(ValueError, match="coverage"):
        align_phase_rows(
            parent,
            empty_gefs,
            gefs_columns={
                "kpx_group_1": "gefs_geavg_wind_speed_10_g1",
            },
            capacities={"kpx_group_1": 21_600.0},
        )
