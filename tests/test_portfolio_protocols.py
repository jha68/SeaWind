from __future__ import annotations

import pandas as pd

from seawind_portfolio.protocols import (
    dual_protocol_windows,
    expected_nested_keys,
    nested_protocol_windows,
    stage1_f1_split,
    validate_nested_protocol_parity,
)


def test_nested_protocol_has_exact_v3_parity() -> None:
    assert validate_nested_protocol_parity()
    windows = nested_protocol_windows()
    assert len(windows) == 9
    assert {(window.target, window.stage_id) for window in windows} == {
        ("kpx_group_1", "F1"),
        ("kpx_group_1", "F2"),
        ("kpx_group_1", "F3"),
        ("kpx_group_2", "F1"),
        ("kpx_group_2", "F2"),
        ("kpx_group_2", "F3"),
        ("kpx_group_3", "F1"),
        ("kpx_group_3", "F2"),
        ("kpx_group_3", "F3"),
    }


def test_dual_protocol_windows_are_half_open_and_recent_has_24h_gap() -> None:
    windows = dual_protocol_windows()
    canonical = [window for window in windows if window.protocol_id == "canonical"]
    recent = [window for window in windows if window.protocol_id == "recent"]

    assert [(window.fold_id, window.valid_start.date(), window.valid_end.date()) for window in canonical] == [
        ("C1", pd.Timestamp("2023-07-01").date(), pd.Timestamp("2023-09-29").date()),
        ("C2", pd.Timestamp("2023-10-01").date(), pd.Timestamp("2023-12-30").date()),
        ("C3", pd.Timestamp("2024-01-01").date(), pd.Timestamp("2024-03-31").date()),
        ("C4", pd.Timestamp("2024-04-01").date(), pd.Timestamp("2024-06-30").date()),
        ("C5", pd.Timestamp("2024-07-01").date(), pd.Timestamp("2024-09-29").date()),
    ]
    assert [window.fold_id for window in recent] == ["R1", "R2", "R3", "R4"]
    assert all(window.train_validation_gap_hours == 24 for window in recent)
    assert all(window.train_end == window.valid_start - pd.Timedelta(hours=24) for window in recent)


def test_stage1_score_screen_uses_only_first_30_complete_f1_days() -> None:
    timestamps = pd.date_range(
        "2023-01-01 01:00",
        periods=70 * 24,
        freq="h",
        tz="Asia/Seoul",
    )
    f1 = pd.DataFrame(
        {
            "target": "kpx_group_1",
            "fold_id": "G12-F1",
            "forecast_kst_dtm": timestamps,
        }
    )
    f2 = f1.copy()
    f2["fold_id"] = "G12-F2"
    f2["forecast_kst_dtm"] += pd.DateOffset(years=1)

    split = stage1_f1_split(pd.concat([f1, f2], ignore_index=True))

    assert split.score_enabled
    assert split.screen_keys["operational_day_id"].nunique() == 30
    assert split.discovery_keys["operational_day_id"].nunique() == 40
    assert set(split.screen_keys["fold_id"]) == {"G12-F1"}
    assert set(split.discovery_keys["fold_id"]) == {"G12-F1"}


def test_stage1_disables_score_reject_when_f1_has_under_60_complete_days() -> None:
    timestamps = pd.date_range(
        "2023-01-01 01:00",
        periods=50 * 24,
        freq="h",
        tz="Asia/Seoul",
    )
    keys = pd.DataFrame(
        {
            "target": "kpx_group_1",
            "fold_id": "G12-F1",
            "forecast_kst_dtm": timestamps,
        }
    )

    split = stage1_f1_split(keys)

    assert not split.score_enabled
    assert split.reason == "INSUFFICIENT_F1_COMPLETE_DAYS"


def test_expected_nested_keys_accepts_official_kst_dtm_label_schema() -> None:
    labels = pd.DataFrame(
        {
            "kst_dtm": [
                "2023-01-01 01:00:00",
                "2023-07-01 01:00:00",
                "2024-01-01 01:00:00",
            ],
            "kpx_group_1": [1.0, 2.0, 3.0],
            "kpx_group_2": [4.0, 5.0, 6.0],
            "kpx_group_3": [float("nan"), 7.0, 8.0],
        }
    )

    keys = expected_nested_keys(labels)

    assert "forecast_kst_dtm" in keys
    assert set(keys["fold_id"]) == {
        "G12-F1",
        "G12-F2",
        "G12-F3",
        "G3-F1",
        "G3-F2",
    }
