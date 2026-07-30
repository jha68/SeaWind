from __future__ import annotations

import pandas as pd

from seawind_portfolio.g1_evaluation import g1_f1_period_masks


def test_g1_screen_and_discovery_are_both_inside_f1() -> None:
    timestamps = pd.date_range(
        "2023-01-01 01:00",
        periods=31 * 24,
        freq="h",
        tz="Asia/Seoul",
    )
    frame = pd.DataFrame(
        {
            "protocol_id": "nested",
            "target": "kpx_group_1",
            "fold_id": "G12-F1",
            "forecast_kst_dtm": timestamps,
        }
    )

    screen, discovery = g1_f1_period_masks(frame)

    assert screen.sum() == 30 * 24
    assert discovery.sum() == 24
    assert not (screen & discovery).any()
    assert (screen | discovery).all()


def test_g1_period_split_requires_complete_operational_days() -> None:
    timestamps = pd.date_range(
        "2023-01-01 01:00",
        periods=31 * 24,
        freq="h",
        tz="Asia/Seoul",
    ).delete(10)
    frame = pd.DataFrame(
        {
            "protocol_id": "nested",
            "target": "kpx_group_1",
            "fold_id": "G12-F1",
            "forecast_kst_dtm": timestamps,
        }
    )

    screen, discovery = g1_f1_period_masks(frame)

    assert screen.sum() == 30 * 24
    assert discovery.sum() == 0
    assert not screen.iloc[:23].any()
