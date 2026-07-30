from __future__ import annotations

import pandas as pd
import pytest

from seawind_portfolio.operational_days import (
    KST_0100_TO_NEXT_0000_V1,
    OperationalDaySchema,
    audit_operational_day_submission_parity,
    map_operational_day,
    seal_operational_day_contract,
    submission_keys_to_long,
)


def hourly_keys() -> pd.DataFrame:
    timestamps = pd.date_range(
        "2025-01-01 01:00",
        periods=24,
        freq="h",
        tz="Asia/Seoul",
    )
    return pd.DataFrame(
        {
            "target": "kpx_group_1",
            "forecast_kst_dtm": timestamps,
        }
    )


def test_operational_day_maps_0100_to_zero_and_next_0000_to_23() -> None:
    mapped = map_operational_day(hourly_keys(), KST_0100_TO_NEXT_0000_V1)

    assert mapped.loc[0, "operational_hour_index"] == 0
    assert mapped.loc[23, "operational_hour_index"] == 23
    assert mapped["operational_day_id"].nunique() == 1
    assert mapped.loc[0, "operational_day_id"] == "2025-01-01"


def test_complete_operational_day_requires_all_24_unique_hours() -> None:
    incomplete = hourly_keys().drop(index=10)
    with pytest.raises(ValueError, match="complete operational day"):
        map_operational_day(
            incomplete,
            OperationalDaySchema(
                schema_version="TEST_COMPLETE",
                start_hour=1,
                expected_rows_per_target_day=24,
                require_complete_days=True,
            ),
        )


def test_operational_mapping_round_trips_official_submission_keys() -> None:
    keys = hourly_keys()
    mapped = map_operational_day(keys, KST_0100_TO_NEXT_0000_V1)
    audit = audit_operational_day_submission_parity(mapped, keys)

    assert audit.parity
    assert audit.duplicate_count == 0
    assert audit.missing_count == 0
    assert audit.extra_count == 0
    assert audit.schema_version == "KST_0100_TO_NEXT_0000_V1"


def test_operational_mapping_rejects_duplicate_keys() -> None:
    duplicated = pd.concat([hourly_keys(), hourly_keys().iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate"):
        map_operational_day(duplicated, KST_0100_TO_NEXT_0000_V1)


def test_submission_keys_to_long_preserves_forecast_order_and_targets() -> None:
    timestamps = pd.date_range(
        "2025-01-01 01:00",
        periods=24,
        freq="h",
    )
    submission = pd.DataFrame(
        {
            "forecast_id": [f"forecast_{index:04d}" for index in range(1, 25)],
            "forecast_kst_dtm": timestamps,
            "kpx_group_1": 0.0,
            "kpx_group_2": 0.0,
            "kpx_group_3": 0.0,
        }
    )

    long = submission_keys_to_long(submission)

    assert len(long) == 72
    assert tuple(long["target"].drop_duplicates()) == (
        "kpx_group_1",
        "kpx_group_2",
        "kpx_group_3",
    )
    assert long.groupby("target", sort=False).size().tolist() == [24, 24, 24]


def test_seal_operational_day_contract_requires_exact_submission_parity(
    tmp_path,
) -> None:
    timestamps = pd.date_range(
        "2025-01-01 01:00",
        periods=24,
        freq="h",
    )
    submission = pd.DataFrame(
        {
            "forecast_id": [f"forecast_{index:04d}" for index in range(1, 25)],
            "forecast_kst_dtm": timestamps,
            "kpx_group_1": 0.0,
            "kpx_group_2": 0.0,
            "kpx_group_3": 0.0,
        }
    )
    output = tmp_path / "operational_day_contract_audit.json"

    payload = seal_operational_day_contract(submission, output)

    assert payload["sealed"] is True
    assert payload["parity"] is True
    assert payload["schema_version"] == "KST_0100_TO_NEXT_0000_V1"
    assert payload["source_row_count"] == 72
    assert payload["complete_operational_day_count"] == 3
    assert output.is_file()
