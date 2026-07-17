from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from features_gbdt_v2 import grid_distance_table, load_turbine_info
from validation_gbdt_v3 import canonical_sha256


KST_TIMEZONE = "Asia/Seoul"
FORECAST_TIMESTAMP_COLUMN = "forecast_kst_dtm"
AVAILABLE_TIMESTAMP_COLUMN = "data_available_kst_dtm"
RAW_NAN_MASK_ATTR = "gbdt_v7_raw_nan_mask"
RAW_ROW_COUNT_ATTR = "gbdt_v7_raw_row_count"
RAW_ROW_ORDER_ATTR = "gbdt_v7_raw_row_order"
RAW_MASK_AVAILABLE = "RAW_MASK_AVAILABLE"
BLOCKED_RAW_MASK_UNAVAILABLE = "BLOCKED_RAW_MASK_UNAVAILABLE"

USABLE_MIN_FRACTION = 0.75
DEGRADED_MIN_FRACTION = 0.25


@dataclass(frozen=True)
class ForecastOnlyInputs:
    train: dict[str, pd.DataFrame]
    test: dict[str, pd.DataFrame]
    turbine_info: pd.DataFrame


@dataclass(frozen=True)
class AvailabilityResult:
    rows: pd.DataFrame
    target_grid_map: pd.DataFrame
    audit: dict[str, object]


def _kst_aware(values: pd.Series) -> pd.Series:
    parsed = pd.to_datetime(values, errors="raise")
    if not isinstance(parsed, pd.Series):
        parsed = pd.Series(parsed, index=values.index, name=values.name)
    if parsed.dt.tz is None:
        return parsed.dt.tz_localize(KST_TIMEZONE)
    return parsed.dt.tz_convert(KST_TIMEZONE)


def _load_forecast_csv(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, encoding="utf-8-sig")
    missing_timestamps = {
        FORECAST_TIMESTAMP_COLUMN,
        AVAILABLE_TIMESTAMP_COLUMN,
    }.difference(frame.columns)
    if missing_timestamps:
        missing = ", ".join(sorted(missing_timestamps))
        raise ValueError(f"Forecast file {path} is missing timestamp columns: {missing}")

    raw_nan_mask = {
        column: tuple(bool(value) for value in frame[column].isna()) for column in frame.columns
    }
    raw_row_order = tuple(frame.index.tolist())
    frame[FORECAST_TIMESTAMP_COLUMN] = _kst_aware(frame[FORECAST_TIMESTAMP_COLUMN])
    frame[AVAILABLE_TIMESTAMP_COLUMN] = _kst_aware(frame[AVAILABLE_TIMESTAMP_COLUMN])
    frame.attrs[RAW_NAN_MASK_ATTR] = raw_nan_mask
    frame.attrs[RAW_ROW_COUNT_ATTR] = len(frame)
    frame.attrs[RAW_ROW_ORDER_ATTR] = raw_row_order
    return frame


def load_forecast_only_inputs(data_dir: Path) -> ForecastOnlyInputs:
    """Load only inference-safe GFS/LDAPS forecasts and static turbine metadata."""

    data_dir = Path(data_dir)
    train_dir = data_dir / "train"
    test_dir = data_dir / "test"
    train = {
        "GFS": _load_forecast_csv(train_dir / "gfs_train.csv"),
        "LDAPS": _load_forecast_csv(train_dir / "ldaps_train.csv"),
    }
    test = {
        "GFS": _load_forecast_csv(test_dir / "gfs_test.csv"),
        "LDAPS": _load_forecast_csv(test_dir / "ldaps_test.csv"),
    }
    return ForecastOnlyInputs(
        train=train,
        test=test,
        turbine_info=load_turbine_info(data_dir / "info.xlsx"),
    )


def contract_config_sha256(contract: Mapping[str, Any]) -> str:
    """Hash a contract canonically without allowing its self-hash to affect the digest."""

    payload = {key: value for key, value in contract.items() if key != "config_sha256"}
    return canonical_sha256(payload)


def operational_cutoff(forecast_kst_dtm: pd.Series) -> pd.Series:
    """Return D-1 14:00 KST for the operating day D (D 01:00 through D+1 00:00)."""

    forecast = _kst_aware(forecast_kst_dtm)
    operating_day = (forecast - pd.Timedelta(hours=1)).dt.normalize()
    cutoff = operating_day - pd.Timedelta(days=1) + pd.Timedelta(hours=14)
    cutoff.name = "operational_cutoff_kst_dtm"
    return cutoff


def target_local_grid_map(
    weather: pd.DataFrame,
    source: str,
    turbine_info: pd.DataFrame,
    top_n: int = 4,
) -> pd.DataFrame:
    if isinstance(top_n, bool) or not isinstance(top_n, int) or top_n <= 0:
        raise ValueError("top_n must be a positive integer")
    distances = grid_distance_table(weather, str(source).upper(), turbine_info)
    return (
        distances.loc[distances["rank"].le(top_n)]
        .sort_values(["target", "source", "rank"], kind="stable")
        .reset_index(drop=True)
    )


def classify_source_state(required_set_fractions: Sequence[float], cutoff_ok: bool) -> str:
    if pd.isna(cutoff_ok) or not bool(cutoff_ok):
        return "unusable"
    fractions = np.asarray(tuple(required_set_fractions), dtype=float)
    if fractions.size == 0 or not np.isfinite(fractions).all():
        return "unusable"
    worst_fraction = float(fractions.min())
    if worst_fraction >= USABLE_MIN_FRACTION:
        return "usable"
    if worst_fraction >= DEGRADED_MIN_FRACTION:
        return "degraded"
    return "unusable"


def consecutive_unusable_hours(state_series: pd.Series) -> pd.Series:
    """Count adjacent hourly unusable states, including runs that cross midnight."""

    run_length = 0
    previous_index: object | None = None
    counts: list[int] = []
    datetime_index = isinstance(state_series.index, pd.DatetimeIndex)
    for index, state in state_series.items():
        is_next_hour = True
        if datetime_index and previous_index is not None:
            is_next_hour = index - previous_index == pd.Timedelta(hours=1)
        if state == "unusable":
            run_length = run_length + 1 if is_next_hour else 1
        else:
            run_length = 0
        counts.append(run_length)
        previous_index = index
    return pd.Series(
        counts,
        index=state_series.index,
        name="consecutive_unusable_hours",
        dtype="int64",
    )


def _required_vector_sets(contract: Mapping[str, Any], source: str) -> tuple[tuple[str, ...], ...]:
    configured = contract.get("required_vector_sets")
    if not isinstance(configured, Mapping) or source not in configured:
        raise KeyError(f"No required vector sets configured for source {source}")
    vector_sets = tuple(tuple(str(column) for column in columns) for columns in configured[source])
    if not vector_sets or any(not columns for columns in vector_sets):
        raise ValueError(f"Required vector sets for source {source} must not be empty")
    return vector_sets


def _raw_mask_unavailable_reason(
    weather: pd.DataFrame,
    required_columns: set[str],
) -> str | None:
    missing_columns = required_columns.difference(weather.columns)
    if missing_columns:
        return "missing raw columns: " + ", ".join(sorted(missing_columns))

    raw_mask = weather.attrs.get(RAW_NAN_MASK_ATTR)
    row_count = weather.attrs.get(RAW_ROW_COUNT_ATTR)
    row_order = weather.attrs.get(RAW_ROW_ORDER_ATTR)
    if not isinstance(raw_mask, Mapping) or row_count != len(weather):
        return "pre-imputation raw NaN mask provenance is unavailable"
    if not isinstance(row_order, tuple) or row_order != tuple(weather.index):
        return "raw row order no longer matches the positional NaN mask"

    missing_mask_columns = required_columns.difference(raw_mask)
    if missing_mask_columns:
        return "missing raw mask columns: " + ", ".join(sorted(missing_mask_columns))
    wrong_lengths = sorted(column for column in required_columns if len(raw_mask[column]) != len(weather))
    if wrong_lengths:
        return "raw mask length mismatch: " + ", ".join(wrong_lengths)
    return None


def _availability_base_rows(
    weather: pd.DataFrame,
    source: str,
    target_grid_map: pd.DataFrame,
) -> pd.DataFrame:
    if FORECAST_TIMESTAMP_COLUMN not in weather.columns:
        return pd.DataFrame(columns=["target", "source", FORECAST_TIMESTAMP_COLUMN])
    forecast_times = _kst_aware(weather[FORECAST_TIMESTAMP_COLUMN]).drop_duplicates()
    source_map = target_grid_map.copy()
    if "source" in source_map.columns:
        source_map = source_map.loc[source_map["source"].astype(str).str.upper().eq(source)]
    targets = source_map["target"].drop_duplicates() if "target" in source_map.columns else pd.Series(dtype=object)
    rows = [
        {"target": target, "source": source, FORECAST_TIMESTAMP_COLUMN: forecast_time}
        for target in targets
        for forecast_time in forecast_times
    ]
    return pd.DataFrame(rows, columns=["target", "source", FORECAST_TIMESTAMP_COLUMN])


def _blocked_availability(
    weather: pd.DataFrame,
    source: str,
    target_grid_map: pd.DataFrame,
    reason: str,
) -> pd.DataFrame:
    rows = _availability_base_rows(weather, source, target_grid_map)
    if rows.empty:
        return rows.assign(
            operational_cutoff_kst_dtm=pd.Series(dtype=f"datetime64[ns, {KST_TIMEZONE}]"),
            cutoff_ok=pd.Series(dtype=bool),
            required_set_complete_grid_counts=pd.Series(dtype=object),
            required_set_fractions=pd.Series(dtype=object),
            minimum_required_set_fraction=pd.Series(dtype=float),
            usable_grid_fraction=pd.Series(dtype=float),
            raw_mask_state=pd.Series(dtype=object),
            raw_mask_unavailable_reason=pd.Series(dtype=object),
            source_state=pd.Series(dtype=object),
            state=pd.Series(dtype=object),
            consecutive_unusable_hours=pd.Series(dtype="int64"),
        )
    rows["operational_cutoff_kst_dtm"] = operational_cutoff(rows[FORECAST_TIMESTAMP_COLUMN])
    rows["cutoff_ok"] = False
    rows["required_set_complete_grid_counts"] = [tuple()] * len(rows)
    rows["required_set_fractions"] = [tuple()] * len(rows)
    rows["minimum_required_set_fraction"] = np.nan
    rows["usable_grid_fraction"] = np.nan
    rows["raw_mask_state"] = BLOCKED_RAW_MASK_UNAVAILABLE
    rows["raw_mask_unavailable_reason"] = reason
    rows["source_state"] = BLOCKED_RAW_MASK_UNAVAILABLE
    rows["state"] = BLOCKED_RAW_MASK_UNAVAILABLE
    rows["consecutive_unusable_hours"] = 0
    return rows


def raw_source_availability(
    weather: pd.DataFrame,
    source: str,
    target_grid_map: pd.DataFrame,
    contract: Mapping[str, Any],
) -> pd.DataFrame:
    """Classify source availability exclusively from the saved pre-imputation cell mask."""

    source = str(source).upper()
    vector_sets = _required_vector_sets(contract, source)
    required_weather_columns = {
        FORECAST_TIMESTAMP_COLUMN,
        AVAILABLE_TIMESTAMP_COLUMN,
        "grid_id",
        *(column for vector_set in vector_sets for column in vector_set),
    }
    reason = _raw_mask_unavailable_reason(weather, required_weather_columns)
    if reason is not None:
        return _blocked_availability(weather, source, target_grid_map, reason)

    expected_grid_count = int(contract.get("target_local_grid_count", 4))
    source_map = target_grid_map.copy()
    required_map_columns = {"target", "source", "grid_id", "rank"}
    missing_map_columns = required_map_columns.difference(source_map.columns)
    if missing_map_columns:
        reason = "target grid map is missing columns: " + ", ".join(sorted(missing_map_columns))
        return _blocked_availability(weather, source, target_grid_map, reason)
    source_map = source_map.loc[source_map["source"].astype(str).str.upper().eq(source)].copy()
    source_map = source_map.loc[source_map["rank"].le(expected_grid_count)]
    grid_counts = source_map.groupby("target", sort=False)["grid_id"].nunique()
    incomplete_targets = grid_counts.loc[grid_counts.ne(expected_grid_count)]
    if source_map.empty or not incomplete_targets.empty:
        details = ", ".join(f"{target}={count}" for target, count in incomplete_targets.items())
        reason = f"target grid map does not contain exactly {expected_grid_count} grids"
        if details:
            reason = f"{reason}: {details}"
        return _blocked_availability(weather, source, target_grid_map, reason)

    working = weather.copy()
    working[FORECAST_TIMESTAMP_COLUMN] = _kst_aware(working[FORECAST_TIMESTAMP_COLUMN])
    working[AVAILABLE_TIMESTAMP_COLUMN] = _kst_aware(working[AVAILABLE_TIMESTAMP_COLUMN])
    working["__row_present"] = True
    raw_mask = weather.attrs[RAW_NAN_MASK_ATTR]
    component_columns = sorted({column for vector_set in vector_sets for column in vector_set})
    availability_columns: dict[str, str] = {}
    for position, column in enumerate(component_columns):
        availability_column = f"__raw_component_available_{position}"
        availability_columns[column] = availability_column
        working[availability_column] = ~np.asarray(raw_mask[column], dtype=bool)

    duplicate_keys = working.duplicated([FORECAST_TIMESTAMP_COLUMN, "grid_id"], keep=False)
    if duplicate_keys.any():
        return _blocked_availability(
            weather,
            source,
            target_grid_map,
            "duplicate forecast timestamp and grid rows prevent unambiguous raw mask alignment",
        )

    strict_cutoff = bool(contract.get("strict_cutoff", True))
    forecast_times = working[FORECAST_TIMESTAMP_COLUMN].drop_duplicates().sort_values(kind="stable")
    output_rows: list[dict[str, Any]] = []
    for target, target_map in source_map.groupby("target", sort=False):
        ordered_grid_ids = target_map.sort_values("rank", kind="stable")["grid_id"].tolist()
        for forecast_time in forecast_times:
            timestamp_rows = working.loc[
                working[FORECAST_TIMESTAMP_COLUMN].eq(forecast_time)
                & working["grid_id"].isin(ordered_grid_ids)
            ].set_index("grid_id")
            aligned = timestamp_rows.reindex(ordered_grid_ids)
            row_present = aligned["__row_present"].fillna(False).astype(bool)
            cutoff = operational_cutoff(pd.Series([forecast_time])).iloc[0]
            available_at = aligned[AVAILABLE_TIMESTAMP_COLUMN]
            if strict_cutoff:
                row_cutoff_ok = available_at.lt(cutoff)
            else:
                row_cutoff_ok = available_at.le(cutoff)
            cutoff_ok = bool((row_present & row_cutoff_ok.fillna(False)).all())

            complete_grid_counts: list[int] = []
            fractions: list[float] = []
            for vector_set in vector_sets:
                complete = row_present.copy()
                for component in vector_set:
                    complete &= aligned[availability_columns[component]].fillna(False).astype(bool)
                complete_count = int(complete.sum())
                complete_grid_counts.append(complete_count)
                fractions.append(complete_count / expected_grid_count)

            source_state = classify_source_state(fractions, cutoff_ok=cutoff_ok)
            minimum_fraction = float(min(fractions))
            output_rows.append(
                {
                    "target": target,
                    "source": source,
                    FORECAST_TIMESTAMP_COLUMN: forecast_time,
                    "operational_cutoff_kst_dtm": cutoff,
                    "cutoff_ok": cutoff_ok,
                    "required_grid_count": expected_grid_count,
                    "required_set_complete_grid_counts": tuple(complete_grid_counts),
                    "required_set_fractions": tuple(fractions),
                    "minimum_required_set_fraction": minimum_fraction,
                    "usable_grid_fraction": minimum_fraction,
                    "raw_mask_state": RAW_MASK_AVAILABLE,
                    "raw_mask_unavailable_reason": "",
                    "source_state": source_state,
                    "state": source_state,
                }
            )

    result = pd.DataFrame(output_rows)
    result["consecutive_unusable_hours"] = 0
    for _, index in result.groupby(["target", "source"], sort=False).groups.items():
        group_index = list(index)
        states = pd.Series(
            result.loc[group_index, "source_state"].to_numpy(),
            index=pd.DatetimeIndex(result.loc[group_index, FORECAST_TIMESTAMP_COLUMN]),
        )
        result.loc[group_index, "consecutive_unusable_hours"] = consecutive_unusable_hours(states).to_numpy()
    result["consecutive_unusable_hours"] = result["consecutive_unusable_hours"].astype("int64")
    return result
