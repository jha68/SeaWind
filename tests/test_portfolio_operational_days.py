from __future__ import annotations

import pandas as pd
import pytest

from seawind_portfolio.operational_days import (
    KST_0100_TO_NEXT_0000_V1,
    OperationalDaySchema,
    audit_operational_day_submission_parity,
    map_operational_day,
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

