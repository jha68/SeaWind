"""Versioned KST operational-day mapping and submission-key audit."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import pandas as pd

from .jsonio import canonical_json_bytes


@dataclass(frozen=True)
class OperationalDaySchema:
    schema_version: str
    start_hour: int
    expected_rows_per_target_day: int
    require_complete_days: bool


@dataclass(frozen=True)
class OperationalDayAudit:
    schema_version: str
    source_key_hash: str
    mapped_key_hash: str
    duplicate_count: int
    missing_count: int
    extra_count: int
    parity: bool


KST_0100_TO_NEXT_0000_V1 = OperationalDaySchema(
    schema_version="KST_0100_TO_NEXT_0000_V1",
    start_hour=1,
    expected_rows_per_target_day=24,
    require_complete_days=True,
)


def _kst(series: pd.Series) -> pd.Series:
    values = pd.to_datetime(series, errors="raise")
    if values.dt.tz is None:
        return values.dt.tz_localize("Asia/Seoul")
    return values.dt.tz_convert("Asia/Seoul")


def _key_columns(frame: pd.DataFrame) -> list[str]:
    preferred = ["protocol_id", "target", "fold_id", "forecast_kst_dtm"]
    return [column for column in preferred if column in frame.columns]


def _key_hash(frame: pd.DataFrame) -> str:
    columns = _key_columns(frame)
    normalized = frame.loc[:, columns].copy()
    normalized["forecast_kst_dtm"] = _kst(
        normalized["forecast_kst_dtm"]
    ).map(lambda value: value.isoformat())
    rows = normalized.sort_values(columns, kind="mergesort").to_dict("records")
    return hashlib.sha256(canonical_json_bytes(rows)).hexdigest()


def map_operational_day(
    keys: pd.DataFrame,
    schema: OperationalDaySchema,
) -> pd.DataFrame:
    required = {"target", "forecast_kst_dtm"}
    missing = sorted(required - set(keys.columns))
    if missing:
        raise ValueError(f"operational keys missing columns: {missing}")
    key_columns = _key_columns(keys)
    if keys.duplicated(key_columns).any():
        raise ValueError("duplicate operational row key")
    if not 0 <= schema.start_hour <= 23:
        raise ValueError("operational start_hour must be in [0, 23]")

    result = keys.copy()
    result["forecast_kst_dtm"] = _kst(result["forecast_kst_dtm"])
    shifted = result["forecast_kst_dtm"] - pd.Timedelta(hours=schema.start_hour)
    result["operational_day_id"] = shifted.dt.strftime("%Y-%m-%d")
    result["operational_hour_index"] = (
        result["forecast_kst_dtm"].dt.hour - schema.start_hour
    ) % 24

    if schema.require_complete_days:
        group_columns = [
            column
            for column in ("protocol_id", "target", "fold_id")
            if column in result.columns
        ] + ["operational_day_id"]
        expected = set(range(schema.expected_rows_per_target_day))
        failures: list[tuple[object, ...]] = []
        for group_key, group in result.groupby(group_columns, dropna=False, sort=False):
            indices = set(group["operational_hour_index"].astype(int))
            if len(group) != schema.expected_rows_per_target_day or indices != expected:
                failures.append(
                    group_key if isinstance(group_key, tuple) else (group_key,)
                )
        if failures:
            raise ValueError(
                f"incomplete operational day under {schema.schema_version}: "
                f"{failures[:3]}"
            )
    return result


def audit_operational_day_submission_parity(
    mapped: pd.DataFrame,
    official_keys: pd.DataFrame,
) -> OperationalDayAudit:
    key_columns = _key_columns(official_keys)
    if key_columns != _key_columns(mapped):
        raise ValueError("mapped and official key schemas differ")
    mapped_keys = mapped.loc[:, key_columns].copy()
    official = official_keys.loc[:, key_columns].copy()
    mapped_keys["forecast_kst_dtm"] = _kst(mapped_keys["forecast_kst_dtm"])
    official["forecast_kst_dtm"] = _kst(official["forecast_kst_dtm"])
    duplicate_count = int(mapped_keys.duplicated(key_columns).sum())
    joined = mapped_keys.drop_duplicates().merge(
        official.drop_duplicates(),
        on=key_columns,
        how="outer",
        indicator=True,
    )
    missing_count = int(joined["_merge"].eq("right_only").sum())
    extra_count = int(joined["_merge"].eq("left_only").sum())
    parity = duplicate_count == 0 and missing_count == 0 and extra_count == 0
    schema_values = mapped.get("operational_day_schema_version")
    if schema_values is not None and schema_values.nunique() == 1:
        schema_version = str(schema_values.iloc[0])
    else:
        schema_version = KST_0100_TO_NEXT_0000_V1.schema_version
    return OperationalDayAudit(
        schema_version=schema_version,
        source_key_hash=_key_hash(official),
        mapped_key_hash=_key_hash(mapped_keys),
        duplicate_count=duplicate_count,
        missing_count=missing_count,
        extra_count=extra_count,
        parity=parity,
    )

