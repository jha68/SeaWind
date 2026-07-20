from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from features_gbdt_v2 import TARGET_COLS, grid_distance_table, load_turbine_info
from validation_gbdt_v3 import canonical_sha256, rolling_fold_definitions


KST_TIMEZONE = "Asia/Seoul"
FORECAST_TIMESTAMP_COLUMN = "forecast_kst_dtm"
AVAILABLE_TIMESTAMP_COLUMN = "data_available_kst_dtm"
RAW_NAN_MASK_ATTR = "gbdt_v7_raw_nan_mask"
RAW_ROW_COUNT_ATTR = "gbdt_v7_raw_row_count"
RAW_ROW_IDENTITY_ATTR = "gbdt_v7_raw_row_identity_fingerprint"
RAW_ROW_ORDER_ATTR = RAW_ROW_IDENTITY_ATTR
RAW_MASK_AVAILABLE = "RAW_MASK_AVAILABLE"
BLOCKED_RAW_MASK_UNAVAILABLE = "BLOCKED_RAW_MASK_UNAVAILABLE"

USABLE_MIN_FRACTION = 0.75
DEGRADED_MIN_FRACTION = 0.25

PHYSICAL_GAP_WEIGHTS = {
    "uv": 0.50,
    "speed": 0.20,
    "direction": 0.15,
    "dispersion": 0.15,
}
PHYSICAL_GAP_SCALE_FLOORS = {
    "uv": 1.0,
    "speed": 0.5,
    "dispersion": 0.5,
}
DIRECTION_MIN_WIND_MPS = 2.0
MATERIAL_UV_GAP_MPS = 3.0
MATERIAL_SPEED_GAP_MPS = 2.0
MATERIAL_DIRECTION_GAP_DEG = 60.0
MATERIAL_DIRECTION_MIN_WIND_MPS = 4.0
STAGE_HISTORY_FOLDS = {
    "F2": ("F1",),
    "F3": ("F1", "F2"),
    "test": ("F1", "F2", "F3"),
}
SOURCE_FAMILIES = {
    "NOAA_GFS_FAMILY": ("gfs", "gefs"),
    "KMA_FAMILY": ("ldaps", "kma_safe"),
    "ECMWF_FAMILY": ("ecmwf_det", "ecmwf_enfo", "ecmwf_thermo"),
}
EXCLUDED_PRIMARY_VOTE_FAMILIES = frozenset(
    {"NOAA_GFS_FAMILY", "KMA_FAMILY"}
)
SOURCE_SELECTION_COLUMNS = (
    "target",
    "source_id",
    "provider",
    "independence_family",
    "canonical_height",
    "eligible_for_fallback",
    "eligible_for_consensus",
    "exclusion_reason",
    "cutoff_state",
    "coverage_state",
)
AVAILABILITY_ARTIFACT_COLUMNS = frozenset(
    {
        "split",
        "target",
        "source",
        FORECAST_TIMESTAMP_COLUMN,
        "operational_cutoff_kst_dtm",
        "cutoff_ok",
        "required_grid_count",
        "required_set_complete_grid_counts",
        "required_set_fractions",
        "minimum_required_set_fraction",
        "usable_grid_fraction",
        "raw_mask_state",
        "raw_mask_unavailable_reason",
        "source_state",
        "state",
        "consecutive_unusable_hours",
    }
)
AVAILABILITY_REQUIRED_COLUMNS = frozenset(
    {"target", "source", FORECAST_TIMESTAMP_COLUMN, "source_state"}
)
INDEPENDENT_CONSENSUS_UNAVAILABLE = "INDEPENDENT_CONSENSUS_UNAVAILABLE"
FROZEN_TASK2_SEED_FRAGMENT = {
    "physical_gap": {
        "q": 0.75,
        "high_gap_quantile": 0.90,
        "weights": {
            "uv": 0.50,
            "speed": 0.20,
            "direction": 0.15,
            "dispersion": 0.15,
        },
        "scale_floor": {
            "uv_mps": 1.0,
            "speed_mps": 0.5,
            "dispersion_mps": 0.5,
        },
        "direction_min_wind_mps": 2.0,
        "absolute_floor": {
            "uv_mps": 3.0,
            "speed_mps": 2.0,
            "direction_deg": 60.0,
            "direction_min_wind_mps": 4.0,
        },
    },
    "independence_families": {
        "NOAA_GFS_FAMILY": ["gfs", "gefs"],
        "KMA_FAMILY": ["ldaps", "kma_safe"],
        "ECMWF_FAMILY": ["ecmwf_det", "ecmwf_enfo", "ecmwf_thermo"],
    },
    "allowed_external_fallback_sources": [
        "gefs",
        "kma_safe",
        "ecmwf_det",
        "ecmwf_enfo",
        "ecmwf_thermo",
    ],
    "forbidden_v7_sources": [
        "station_d2",
        "station_mos",
        "open_meteo_history",
    ],
    "consensus": {
        "minimum_independent_family_votes": 2,
        "excluded_primary_vote_families": [
            "NOAA_GFS_FAMILY",
            "KMA_FAMILY",
        ],
        "canonical_height": "10m_uv",
    },
    "open_meteo_forbidden": True,
}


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


@dataclass(frozen=True)
class PackedRawNanMask(Mapping[str, tuple[bool, ...]]):
    """Immutable, compact pre-imputation masks that are cheap to propagate in attrs."""

    columns: tuple[str, ...]
    packed_masks: tuple[bytes, ...]
    row_count: int

    @classmethod
    def from_frame(cls, frame: pd.DataFrame) -> PackedRawNanMask:
        columns = tuple(str(column) for column in frame.columns)
        packed_masks = tuple(
            np.packbits(frame[column].isna().to_numpy(dtype=np.uint8), bitorder="little").tobytes()
            for column in frame.columns
        )
        return cls(columns=columns, packed_masks=packed_masks, row_count=len(frame))

    def __deepcopy__(self, memo: dict[int, object]) -> PackedRawNanMask:
        return self

    def __getitem__(self, column: str) -> tuple[bool, ...]:
        return tuple(bool(value) for value in self.to_numpy(column))

    def __iter__(self):
        return iter(self.columns)

    def __len__(self) -> int:
        return len(self.columns)

    def to_numpy(self, column: str) -> np.ndarray:
        try:
            position = self.columns.index(column)
        except ValueError as error:
            raise KeyError(column) from error
        packed = np.frombuffer(self.packed_masks[position], dtype=np.uint8)
        return np.unpackbits(packed, bitorder="little")[: self.row_count].astype(bool, copy=False)


@dataclass(frozen=True)
class RawRowIdentityFingerprint:
    """Ordered immutable raw-row identity, independent of weather values and index labels."""

    identity_columns: tuple[str, ...]
    sha256: str

    def __deepcopy__(self, memo: dict[int, object]) -> RawRowIdentityFingerprint:
        return self


def _kst_aware(values: pd.Series) -> pd.Series:
    parsed = pd.to_datetime(values, errors="raise")
    if not isinstance(parsed, pd.Series):
        parsed = pd.Series(parsed, index=values.index, name=values.name)
    if parsed.dt.tz is None:
        return parsed.dt.tz_localize(KST_TIMEZONE)
    return parsed.dt.tz_convert(KST_TIMEZONE)


def _raw_identity_columns(frame: pd.DataFrame) -> tuple[str, ...]:
    identity_columns: list[str] = []
    for column in frame.columns:
        name = str(column)
        lowered = name.lower()
        if (
            name in {
                FORECAST_TIMESTAMP_COLUMN,
                AVAILABLE_TIMESTAMP_COLUMN,
                "grid_id",
                "latitude",
                "longitude",
            }
            or lowered.endswith(("_dtm", "_timestamp", "_id"))
            or "lead" in lowered
            or "horizon" in lowered
            or lowered == "source"
            or lowered.startswith("source_")
            or lowered.endswith("_source")
        ):
            identity_columns.append(name)
    return tuple(identity_columns)


def _row_identity_sha256(frame: pd.DataFrame, identity_columns: Sequence[str]) -> str:
    columns = tuple(identity_columns)
    hasher = hashlib.sha256()
    hasher.update(len(frame).to_bytes(8, byteorder="little", signed=False))
    for column in columns:
        encoded_column = column.encode("utf-8")
        encoded_dtype = str(frame[column].dtype).encode("utf-8")
        hasher.update(len(encoded_column).to_bytes(4, byteorder="little", signed=False))
        hasher.update(encoded_column)
        hasher.update(len(encoded_dtype).to_bytes(4, byteorder="little", signed=False))
        hasher.update(encoded_dtype)
    row_hashes = pd.util.hash_pandas_object(
        frame.loc[:, list(columns)],
        index=False,
        categorize=False,
    ).to_numpy(dtype="uint64", copy=False)
    hasher.update(row_hashes.astype("<u8", copy=False).tobytes())
    return hasher.hexdigest()


def _capture_raw_provenance(
    frame: pd.DataFrame,
    *,
    raw_nan_mask: PackedRawNanMask | None = None,
) -> pd.DataFrame:
    identity_columns = _raw_identity_columns(frame)
    if not identity_columns:
        raise ValueError("Forecast frame has no immutable raw identity columns")
    frame.attrs[RAW_NAN_MASK_ATTR] = raw_nan_mask or PackedRawNanMask.from_frame(frame)
    frame.attrs[RAW_ROW_COUNT_ATTR] = len(frame)
    frame.attrs[RAW_ROW_IDENTITY_ATTR] = RawRowIdentityFingerprint(
        identity_columns=identity_columns,
        sha256=_row_identity_sha256(frame, identity_columns),
    )
    return frame


def _load_forecast_csv(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, encoding="utf-8-sig")
    missing_timestamps = {
        FORECAST_TIMESTAMP_COLUMN,
        AVAILABLE_TIMESTAMP_COLUMN,
    }.difference(frame.columns)
    if missing_timestamps:
        missing = ", ".join(sorted(missing_timestamps))
        raise ValueError(f"Forecast file {path} is missing timestamp columns: {missing}")

    raw_nan_mask = PackedRawNanMask.from_frame(frame)
    frame[FORECAST_TIMESTAMP_COLUMN] = _kst_aware(frame[FORECAST_TIMESTAMP_COLUMN])
    frame[AVAILABLE_TIMESTAMP_COLUMN] = _kst_aware(frame[AVAILABLE_TIMESTAMP_COLUMN])
    return _capture_raw_provenance(frame, raw_nan_mask=raw_nan_mask)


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
    if (
        fractions.size == 0
        or not np.isfinite(fractions).all()
        or (fractions < 0.0).any()
        or (fractions > 1.0).any()
    ):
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
    row_identity = weather.attrs.get(RAW_ROW_IDENTITY_ATTR)
    if not isinstance(raw_mask, PackedRawNanMask) or row_count != len(weather):
        return "pre-imputation raw NaN mask provenance is unavailable"
    if raw_mask.row_count != len(weather):
        return "pre-imputation raw NaN mask row count no longer matches"
    if not isinstance(row_identity, RawRowIdentityFingerprint):
        return "raw row identity fingerprint is unavailable"
    missing_identity_columns = set(row_identity.identity_columns).difference(weather.columns)
    if missing_identity_columns:
        return "missing raw row identity columns: " + ", ".join(sorted(missing_identity_columns))
    if _row_identity_sha256(weather, row_identity.identity_columns) != row_identity.sha256:
        return "raw row identity fingerprint no longer matches row count, order, or keys"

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
    targets = pd.DataFrame({"target": TARGET_COLS, "source": source})
    return targets.merge(
        forecast_times.rename(FORECAST_TIMESTAMP_COLUMN).to_frame(),
        how="cross",
    )


def _validated_target_grid_map(
    target_grid_map: pd.DataFrame,
    source: str,
    expected_grid_count: int,
) -> tuple[pd.DataFrame | None, str | None]:
    required_columns = {"target", "source", "grid_id", "rank"}
    missing_columns = required_columns.difference(target_grid_map.columns)
    if missing_columns:
        return None, "target grid map is missing columns: " + ", ".join(sorted(missing_columns))

    source_map = target_grid_map.loc[
        target_grid_map["source"].astype(str).str.upper().eq(source)
    ].copy()
    actual_targets = set(source_map["target"].astype(str))
    expected_targets = set(TARGET_COLS)
    if actual_targets != expected_targets:
        missing_targets = sorted(expected_targets.difference(actual_targets))
        extra_targets = sorted(actual_targets.difference(expected_targets))
        details = []
        if missing_targets:
            details.append("missing=" + ",".join(missing_targets))
        if extra_targets:
            details.append("extra=" + ",".join(extra_targets))
        return None, "target grid map target set is incomplete: " + "; ".join(details)

    if source_map[["target", "grid_id", "rank"]].isna().any().any():
        return None, "target grid map target, grid_id, and rank values must be non-null"
    duplicate_target_grid = source_map.duplicated(["target", "grid_id"], keep=False)
    duplicate_target_rank = source_map.duplicated(["target", "rank"], keep=False)
    if duplicate_target_grid.any() or duplicate_target_rank.any():
        return None, "target grid map contains duplicate target/grid or target/rank rows"

    row_counts = source_map.groupby("target", sort=False).size()
    grid_counts = source_map.groupby("target", sort=False)["grid_id"].nunique()
    if row_counts.ne(expected_grid_count).any() or grid_counts.ne(expected_grid_count).any():
        return None, f"target grid map must contain exactly {expected_grid_count} unique grids per target"

    numeric_ranks = pd.to_numeric(source_map["rank"], errors="coerce")
    integer_ranks = numeric_ranks.notna() & numeric_ranks.eq(np.floor(numeric_ranks))
    if not integer_ranks.all():
        return None, "target grid map ranks must be integers"
    source_map["rank"] = numeric_ranks.astype("int64")
    expected_ranks = set(range(1, expected_grid_count + 1))
    invalid_rank_targets = [
        target
        for target, ranks in source_map.groupby("target", sort=False)["rank"]
        if set(ranks) != expected_ranks
    ]
    if invalid_rank_targets:
        return None, "target grid map ranks must be exactly 1.." + str(expected_grid_count)

    source_map["source"] = source
    source_map = source_map.sort_values(["target", "rank"], kind="stable").reset_index(drop=True)
    return source_map, None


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

    configured_grid_count = contract.get("target_local_grid_count")
    if type(configured_grid_count) is not int or configured_grid_count != 4:
        return _blocked_availability(
            weather,
            source,
            target_grid_map,
            "target_local_grid_count must be the integer 4",
        )
    expected_grid_count = 4
    source_map, reason = _validated_target_grid_map(
        target_grid_map,
        source,
        expected_grid_count,
    )
    if reason is not None:
        return _blocked_availability(weather, source, target_grid_map, reason)
    if source_map is None:
        return _blocked_availability(
            weather,
            source,
            target_grid_map,
            "target grid map validation did not return a source map",
        )

    raw_mask = weather.attrs[RAW_NAN_MASK_ATTR]
    base_columns = [FORECAST_TIMESTAMP_COLUMN, AVAILABLE_TIMESTAMP_COLUMN, "grid_id"]
    working = pd.DataFrame(
        {column: weather[column].to_numpy(copy=False) for column in base_columns},
        copy=False,
    )
    working.attrs.clear()
    working[FORECAST_TIMESTAMP_COLUMN] = _kst_aware(working[FORECAST_TIMESTAMP_COLUMN])
    working[AVAILABLE_TIMESTAMP_COLUMN] = _kst_aware(working[AVAILABLE_TIMESTAMP_COLUMN])
    working["__row_present"] = True
    component_columns = sorted({column for vector_set in vector_sets for column in vector_set})
    availability_columns: dict[str, str] = {}
    for position, column in enumerate(component_columns):
        availability_column = f"__raw_component_available_{position}"
        availability_columns[column] = availability_column
        working[availability_column] = ~raw_mask.to_numpy(column)

    duplicate_keys = working.duplicated([FORECAST_TIMESTAMP_COLUMN, "grid_id"], keep=False)
    if duplicate_keys.any():
        return _blocked_availability(
            weather,
            source,
            target_grid_map,
            "duplicate forecast timestamp and grid rows prevent unambiguous raw mask alignment",
        )

    strict_cutoff = bool(contract.get("strict_cutoff", True))
    forecast_rows = (
        working[[FORECAST_TIMESTAMP_COLUMN]]
        .drop_duplicates()
        .sort_values(FORECAST_TIMESTAMP_COLUMN, kind="stable")
        .reset_index(drop=True)
    )
    forecast_rows["operational_cutoff_kst_dtm"] = operational_cutoff(
        forecast_rows[FORECAST_TIMESTAMP_COLUMN]
    )
    expected_rows = source_map.merge(forecast_rows, how="cross")
    aligned = expected_rows.merge(
        working[
            [
                FORECAST_TIMESTAMP_COLUMN,
                "grid_id",
                AVAILABLE_TIMESTAMP_COLUMN,
                "__row_present",
                *availability_columns.values(),
            ]
        ],
        on=[FORECAST_TIMESTAMP_COLUMN, "grid_id"],
        how="left",
        sort=False,
        validate="many_to_one",
    )
    row_present = aligned["__row_present"].eq(True)
    if strict_cutoff:
        row_cutoff_ok = aligned[AVAILABLE_TIMESTAMP_COLUMN].lt(
            aligned["operational_cutoff_kst_dtm"]
        )
    else:
        row_cutoff_ok = aligned[AVAILABLE_TIMESTAMP_COLUMN].le(
            aligned["operational_cutoff_kst_dtm"]
        )
    aligned["__cutoff_grid_ok"] = row_present & row_cutoff_ok.eq(True)

    complete_columns: list[str] = []
    for position, vector_set in enumerate(vector_sets):
        complete_column = f"__required_set_complete_{position}"
        complete = row_present.copy()
        for component in vector_set:
            complete &= aligned[availability_columns[component]].eq(True)
        aligned[complete_column] = complete
        complete_columns.append(complete_column)

    group_columns = [
        "target",
        "source",
        FORECAST_TIMESTAMP_COLUMN,
        "operational_cutoff_kst_dtm",
    ]
    aggregations: dict[str, pd.NamedAgg] = {
        "cutoff_ok": pd.NamedAgg(column="__cutoff_grid_ok", aggfunc="all"),
    }
    for position, complete_column in enumerate(complete_columns):
        aggregations[f"__complete_count_{position}"] = pd.NamedAgg(
            column=complete_column,
            aggfunc="sum",
        )
    result = (
        aligned.groupby(group_columns, sort=False, as_index=False, dropna=False)
        .agg(**aggregations)
        .sort_values(["target", "source", FORECAST_TIMESTAMP_COLUMN], kind="stable")
        .reset_index(drop=True)
    )

    count_columns = [f"__complete_count_{position}" for position in range(len(vector_sets))]
    complete_counts = result[count_columns].to_numpy(dtype="int64")
    if (complete_counts > expected_grid_count).any():
        return _blocked_availability(
            weather,
            source,
            target_grid_map,
            "target grid map produced a complete-grid fraction above one",
        )
    fractions = complete_counts.astype(float) / expected_grid_count
    minimum_fractions = fractions.min(axis=1)
    cutoff_ok = result["cutoff_ok"].to_numpy(dtype=bool)
    source_states = np.select(
        [
            cutoff_ok & (minimum_fractions >= USABLE_MIN_FRACTION),
            cutoff_ok & (minimum_fractions >= DEGRADED_MIN_FRACTION),
        ],
        ["usable", "degraded"],
        default="unusable",
    )

    result["required_grid_count"] = expected_grid_count
    result["required_set_complete_grid_counts"] = [
        tuple(int(value) for value in row) for row in complete_counts
    ]
    result["required_set_fractions"] = [
        tuple(float(value) for value in row) for row in fractions
    ]
    result["minimum_required_set_fraction"] = minimum_fractions
    result["usable_grid_fraction"] = minimum_fractions
    result["raw_mask_state"] = RAW_MASK_AVAILABLE
    result["raw_mask_unavailable_reason"] = ""
    result["source_state"] = source_states
    result["state"] = source_states
    result = result.drop(columns=count_columns)

    same_group_as_previous = result[["target", "source"]].eq(
        result[["target", "source"]].shift()
    ).all(axis=1)
    next_hour = result[FORECAST_TIMESTAMP_COLUMN].sub(
        result[FORECAST_TIMESTAMP_COLUMN].shift()
    ).eq(pd.Timedelta(hours=1))
    unusable = result["source_state"].eq("unusable")
    continues_unusable_run = (
        same_group_as_previous & next_hour & unusable & unusable.shift(fill_value=False)
    )
    run_id = (~continues_unusable_run).cumsum()
    result["consecutive_unusable_hours"] = (
        unusable.astype("int64").groupby(run_id, sort=False).cumsum().astype("int64")
    )
    return result


def wrapped_angle_difference_deg(first: float, second: float) -> float:
    """Return the shortest nonnegative separation between two directions."""

    if not np.isfinite(first) or not np.isfinite(second):
        return float("nan")
    return float(abs((float(first) - float(second) + 180.0) % 360.0 - 180.0))


def physical_gap_components(
    u_gfs: float,
    v_gfs: float,
    u_ldaps: float,
    v_ldaps: float,
    sd_gfs: float | None,
    sd_ldaps: float | None,
) -> dict[str, object]:
    """Compute the frozen common-10m physical disagreement components."""

    vector_values = np.asarray((u_gfs, v_gfs, u_ldaps, v_ldaps), dtype=float)
    vector_available = bool(np.isfinite(vector_values).all())
    if not vector_available:
        return {
            "uv_gap": float("nan"),
            "speed_gap": float("nan"),
            "direction_gap_deg": float("nan"),
            "direction_term": float("nan"),
            "direction_on": False,
            "dispersion_gap": (
                float(abs(float(sd_gfs) - float(sd_ldaps)))
                if sd_gfs is not None
                and sd_ldaps is not None
                and np.isfinite(sd_gfs)
                and np.isfinite(sd_ldaps)
                else float("nan")
            ),
            "minimum_wind_speed": float("nan"),
            "gap_available": False,
            "missing_components": ("uv", "speed", "direction"),
        }

    speed_gfs = float(np.hypot(u_gfs, v_gfs))
    speed_ldaps = float(np.hypot(u_ldaps, v_ldaps))
    minimum_wind_speed = min(speed_gfs, speed_ldaps)
    direction_gfs = float(np.degrees(np.arctan2(v_gfs, u_gfs)) % 360.0)
    direction_ldaps = float(np.degrees(np.arctan2(v_ldaps, u_ldaps)) % 360.0)
    direction_gap = wrapped_angle_difference_deg(direction_gfs, direction_ldaps)
    direction_on = minimum_wind_speed >= DIRECTION_MIN_WIND_MPS
    dispersion_available = (
        sd_gfs is not None
        and sd_ldaps is not None
        and np.isfinite(sd_gfs)
        and np.isfinite(sd_ldaps)
    )
    missing_components = tuple(() if dispersion_available else ("dispersion",))
    return {
        "uv_gap": float(np.hypot(u_gfs - u_ldaps, v_gfs - v_ldaps)),
        "speed_gap": abs(speed_gfs - speed_ldaps),
        "direction_gap_deg": direction_gap,
        "direction_term": direction_gap / 180.0 if direction_on else 0.0,
        "direction_on": bool(direction_on),
        "dispersion_gap": (
            float(abs(float(sd_gfs) - float(sd_ldaps)))
            if dispersion_available
            else float("nan")
        ),
        "minimum_wind_speed": minimum_wind_speed,
        "gap_available": True,
        "missing_components": missing_components,
    }


def target_local_u10_v10(
    weather: pd.DataFrame,
    source: str,
    target_grid_map: pd.DataFrame,
) -> pd.DataFrame:
    """Aggregate only common 10m U/V and target-local grid speed dispersion."""

    required_weather = {
        FORECAST_TIMESTAMP_COLUMN,
        "grid_id",
        "heightAboveGround_10_10u",
        "heightAboveGround_10_10v",
    }
    missing_weather = required_weather.difference(weather.columns)
    if missing_weather:
        raise ValueError("weather is missing common 10m columns: " + ", ".join(sorted(missing_weather)))
    required_map = {"target", "source", "grid_id"}
    missing_map = required_map.difference(target_grid_map.columns)
    if missing_map:
        raise ValueError("target_grid_map is missing columns: " + ", ".join(sorted(missing_map)))

    source = str(source).upper()
    source_map = target_grid_map.loc[
        target_grid_map["source"].astype(str).str.upper().eq(source),
        ["target", "grid_id"],
    ].drop_duplicates()
    if source_map.empty:
        raise ValueError(f"target_grid_map has no rows for source {source}")
    duplicate_weather = weather.duplicated(
        [FORECAST_TIMESTAMP_COLUMN, "grid_id"], keep=False
    )
    if duplicate_weather.any():
        raise ValueError("weather has duplicate forecast timestamp/grid rows")

    aligned = source_map.merge(
        weather.loc[
            :,
            [
                FORECAST_TIMESTAMP_COLUMN,
                "grid_id",
                "heightAboveGround_10_10u",
                "heightAboveGround_10_10v",
            ],
        ],
        on="grid_id",
        how="inner",
        validate="many_to_many",
    )
    u_column = "heightAboveGround_10_10u"
    v_column = "heightAboveGround_10_10v"
    complete_vector = aligned[[u_column, v_column]].notna().all(axis=1)
    aligned["__u10"] = pd.to_numeric(aligned[u_column], errors="coerce").where(complete_vector)
    aligned["__v10"] = pd.to_numeric(aligned[v_column], errors="coerce").where(complete_vector)
    aligned["__grid_ws10"] = np.hypot(aligned["__u10"], aligned["__v10"])
    group_columns = ["target", FORECAST_TIMESTAMP_COLUMN]
    result = (
        aligned.groupby(group_columns, sort=False, as_index=False, dropna=False)
        .agg(
            u10=("__u10", "mean"),
            v10=("__v10", "mean"),
            spatial_sd_ws10=(
                "__grid_ws10",
                lambda values: float(np.nanstd(values.to_numpy(dtype=float), ddof=0))
                if values.notna().any()
                else float("nan"),
            ),
            complete_grid_count=("__grid_ws10", "count"),
        )
        .sort_values(group_columns, kind="stable")
        .reset_index(drop=True)
    )
    result.insert(1, "source", source)
    result["ws10"] = np.hypot(result["u10"], result["v10"])
    return result[
        [
            "target",
            "source",
            FORECAST_TIMESTAMP_COLUMN,
            "u10",
            "v10",
            "ws10",
            "spatial_sd_ws10",
            "complete_grid_count",
        ]
    ]


def _target_stage_parameters(
    stage_contract: Mapping[str, Any], target: object
) -> Mapping[str, Any]:
    targets = stage_contract.get("targets")
    if not isinstance(targets, Mapping) or str(target) not in targets:
        raise KeyError(f"No physical gap stage contract for target {target}")
    parameters = targets[str(target)]
    if not isinstance(parameters, Mapping):
        raise TypeError(f"Physical gap stage contract for target {target} must be a mapping")
    return parameters


def material_physical_gap(rows: pd.DataFrame) -> pd.Series:
    """Apply the frozen material floor; direction requires the stronger wind gate."""

    index = rows.index
    uv_gap = pd.to_numeric(rows.get("uv_gap", pd.Series(np.nan, index=index)), errors="coerce")
    speed_gap = pd.to_numeric(
        rows.get("speed_gap", pd.Series(np.nan, index=index)), errors="coerce"
    )
    direction_gap = pd.to_numeric(
        rows.get("direction_gap_deg", pd.Series(np.nan, index=index)), errors="coerce"
    )
    minimum_wind = pd.to_numeric(
        rows.get("minimum_wind_speed", pd.Series(np.nan, index=index)), errors="coerce"
    )
    result = (
        uv_gap.ge(MATERIAL_UV_GAP_MPS)
        | speed_gap.ge(MATERIAL_SPEED_GAP_MPS)
        | (
            minimum_wind.ge(MATERIAL_DIRECTION_MIN_WIND_MPS)
            & direction_gap.ge(MATERIAL_DIRECTION_GAP_DEG)
        )
    )
    result.name = "material_physical_gap"
    return result.astype(bool)


def score_physical_gap(
    rows: pd.DataFrame,
    stage_contract: Mapping[str, Any],
) -> pd.DataFrame:
    """Score only frozen physical components with missing-weight renormalization."""

    if "target" not in rows:
        raise ValueError("physical gap rows require target")
    result = rows.copy()
    index = result.index
    uv_gap = pd.to_numeric(result.get("uv_gap", pd.Series(np.nan, index=index)), errors="coerce")
    speed_gap = pd.to_numeric(
        result.get("speed_gap", pd.Series(np.nan, index=index)), errors="coerce"
    )
    direction_term = pd.to_numeric(
        result.get("direction_term", pd.Series(np.nan, index=index)), errors="coerce"
    )
    dispersion_gap = pd.to_numeric(
        result.get("dispersion_gap", pd.Series(np.nan, index=index)), errors="coerce"
    )
    available = result.get("gap_available", uv_gap.notna() & speed_gap.notna())
    available = pd.Series(available, index=index).eq(True) & uv_gap.notna() & speed_gap.notna()

    scale_uv = result["target"].map(
        lambda target: float(_target_stage_parameters(stage_contract, target)["scale_uv"])
    )
    scale_speed = result["target"].map(
        lambda target: float(_target_stage_parameters(stage_contract, target)["scale_speed"])
    )
    scale_dispersion = result["target"].map(
        lambda target: float(
            _target_stage_parameters(stage_contract, target)["scale_dispersion"]
        )
    )
    if (
        (~np.isfinite(scale_uv) | scale_uv.le(0)).any()
        or (~np.isfinite(scale_speed) | scale_speed.le(0)).any()
        or (~np.isfinite(scale_dispersion) | scale_dispersion.le(0)).any()
    ):
        raise ValueError("physical gap scales must be finite and positive")

    result["scaled_uv"] = (uv_gap / scale_uv).clip(lower=0.0, upper=5.0)
    result["scaled_speed"] = (speed_gap / scale_speed).clip(lower=0.0, upper=5.0)
    result["scaled_direction"] = direction_term.clip(lower=0.0, upper=5.0)
    result["scaled_dispersion"] = (dispersion_gap / scale_dispersion).clip(
        lower=0.0, upper=5.0
    )
    component_columns = {
        "uv": "scaled_uv",
        "speed": "scaled_speed",
        "direction": "scaled_direction",
        "dispersion": "scaled_dispersion",
    }
    weighted_sum = pd.Series(0.0, index=index)
    active_weight_sum = pd.Series(0.0, index=index)
    for component, column in component_columns.items():
        active = available & result[column].notna()
        weight = PHYSICAL_GAP_WEIGHTS[component]
        result[f"active_{component}"] = active
        result[f"effective_weight_{component}"] = 0.0
        weighted_sum = weighted_sum.add(result[column].fillna(0.0) * weight)
        active_weight_sum = active_weight_sum.add(active.astype(float) * weight)
    result["active_weight_sum"] = active_weight_sum
    result["physical_gap_score"] = weighted_sum.div(active_weight_sum).where(available)
    for component, column in component_columns.items():
        active = result[f"active_{component}"]
        result.loc[active, f"effective_weight_{component}"] = (
            PHYSICAL_GAP_WEIGHTS[component] / active_weight_sum.loc[active]
        )
    q90 = result["target"].map(
        lambda target: float(
            _target_stage_parameters(stage_contract, target)["high_gap_q90"]
        )
    )
    result["material_physical_gap"] = material_physical_gap(result)
    result["high_gap_trigger"] = (
        available
        & result["physical_gap_score"].gt(q90)
        & result["material_physical_gap"]
    )
    return result


def fit_stage_gap_contract(
    rows: pd.DataFrame,
    history_folds: Sequence[str],
    evaluation_fold: str,
) -> dict[str, object]:
    """Fit target-specific Q75 scales and Q90 threshold from prior folds only."""

    evaluation_fold = str(evaluation_fold)
    requested_history = tuple(str(fold) for fold in history_folds)
    expected_history = STAGE_HISTORY_FOLDS.get(evaluation_fold)
    if expected_history is None:
        raise ValueError(f"Unknown evaluation_fold: {evaluation_fold}")
    if requested_history != expected_history:
        raise ValueError(
            f"history_folds for {evaluation_fold} must be {expected_history}, got {requested_history}"
        )
    required_columns = {
        "target",
        "fold",
        "uv_gap",
        "speed_gap",
        "dispersion_gap",
        "arbitration_eligible",
    }
    missing = required_columns.difference(rows.columns)
    if missing:
        raise ValueError("gap history is missing columns: " + ", ".join(sorted(missing)))
    history = rows.loc[rows["fold"].astype(str).isin(requested_history)].copy()
    if history.empty:
        raise ValueError("gap history has no rows in history_folds")
    observed_targets = set(history["target"].astype(str))
    expected_targets = set(TARGET_COLS)
    if observed_targets != expected_targets:
        missing_targets = sorted(expected_targets.difference(observed_targets))
        extra_targets = sorted(observed_targets.difference(expected_targets))
        raise ValueError(
            f"gap history target coverage mismatch for folds {list(requested_history)}; "
            f"missing={missing_targets}, extra={extra_targets}"
        )

    targets: dict[str, dict[str, float]] = {}
    for target, target_rows in history.groupby("target", sort=True, dropna=False):
        target_fold_set = set(target_rows["fold"].astype(str))
        missing_folds = sorted(set(requested_history).difference(target_fold_set))
        extra_folds = sorted(target_fold_set.difference(requested_history))
        if missing_folds or extra_folds:
            raise ValueError(
                f"gap history for target {target} does not contain every requested "
                f"history fold; missing={missing_folds}, extra={extra_folds}"
            )
        arbitration_eligible = target_rows["arbitration_eligible"].eq(True)
        if "gap_available" in target_rows:
            gap_available = target_rows["gap_available"].eq(True)
        else:
            gap_available = target_rows[["uv_gap", "speed_gap"]].notna().all(axis=1)
        scale_rows = target_rows.loc[arbitration_eligible & gap_available]
        scales: dict[str, float] = {}
        for component, column in (
            ("uv", "uv_gap"),
            ("speed", "speed_gap"),
            ("dispersion", "dispersion_gap"),
        ):
            values = pd.to_numeric(scale_rows[column], errors="coerce")
            finite_values = values[np.isfinite(values)]
            quantile = (
                float(finite_values.quantile(0.75)) if not finite_values.empty else 0.0
            )
            scales[f"scale_{component}"] = max(
                quantile, PHYSICAL_GAP_SCALE_FLOORS[component]
            )
        provisional = {
            "targets": {
                str(target): {
                    **scales,
                    "high_gap_q90": float("inf"),
                }
            }
        }
        scored = score_physical_gap(scale_rows, provisional)
        finite_scores = scored.loc[
            np.isfinite(scored["physical_gap_score"]), "physical_gap_score"
        ]
        if finite_scores.empty:
            raise ValueError(f"gap history has no available physical scores for target {target}")
        targets[str(target)] = {
            **scales,
            "high_gap_q90": float(finite_scores.quantile(0.90)),
        }
    return {
        "evaluation_fold": evaluation_fold,
        "fit_folds": list(requested_history),
        "scale_quantile": 0.75,
        "high_gap_quantile": 0.90,
        "targets": targets,
    }


def _source_family_lookup(
    source_families: Mapping[str, Sequence[str]],
) -> dict[str, str]:
    lookup: dict[str, str] = {}
    for family, source_ids in source_families.items():
        for source_id in source_ids:
            normalized = str(source_id).strip().lower()
            if normalized in lookup and lookup[normalized] != str(family):
                raise ValueError(f"source_id {normalized} belongs to multiple independence families")
            lookup[normalized] = str(family)
    return lookup


def build_family_votes(
    rows: pd.DataFrame,
    source_families: Mapping[str, Sequence[str]],
) -> pd.DataFrame:
    """Deduplicate products to robust family votes after excluding GFS/KMA lineages."""

    required = {"source_id", "u10", "v10"}
    missing = required.difference(rows.columns)
    if missing:
        raise ValueError("family vote rows are missing columns: " + ", ".join(sorted(missing)))
    working = rows.copy()
    working["source_id"] = working["source_id"].astype(str).str.strip().str.lower()
    lookup = _source_family_lookup(source_families)
    working["independence_family"] = working["source_id"].map(lookup)
    if "eligible_for_consensus" in working:
        working = working.loc[working["eligible_for_consensus"].eq(True)]
    working = working.loc[
        working["independence_family"].notna()
        & ~working["independence_family"].isin(EXCLUDED_PRIMARY_VOTE_FAMILIES)
    ].copy()
    working["u10"] = pd.to_numeric(working["u10"], errors="coerce")
    working["v10"] = pd.to_numeric(working["v10"], errors="coerce")
    working = working.loc[working[["u10", "v10"]].notna().all(axis=1)]

    identifier_candidates = (
        "target",
        FORECAST_TIMESTAMP_COLUMN,
        "valid_time",
        "fold",
    )
    identifiers = [column for column in identifier_candidates if column in working]
    output_columns = [
        *identifiers,
        "independence_family",
        "u10",
        "v10",
        "source_ids",
        "family_product_count",
        "independent_family_vote_count",
        "consensus_state",
    ]
    if "spatial_sd_ws10" in working:
        working["spatial_sd_ws10"] = pd.to_numeric(
            working["spatial_sd_ws10"], errors="coerce"
        )
        output_columns.insert(output_columns.index("source_ids"), "spatial_sd_ws10")
    if working.empty:
        result = pd.DataFrame(columns=output_columns)
        result.attrs["consensus_state"] = INDEPENDENT_CONSENSUS_UNAVAILABLE
        return result

    product_key = [*identifiers, "source_id"]
    product_value_columns = ["u10", "v10"]
    if "spatial_sd_ws10" in working:
        product_value_columns.append("spatial_sd_ws10")
    duplicated_products = working.duplicated(product_key, keep=False)
    if duplicated_products.any():
        for key, duplicate_rows in working.loc[duplicated_products].groupby(
            product_key, sort=False, dropna=False
        ):
            if len(duplicate_rows[product_value_columns].drop_duplicates()) > 1:
                source_id = key[-1] if isinstance(key, tuple) else key
                raise ValueError(
                    f"conflicting duplicate source product rows: {source_id}"
                )
        working = working.drop_duplicates(product_key, keep="first")

    group_columns = [*identifiers, "independence_family"]
    aggregations: dict[str, tuple[str, object]] = {
        "u10": ("u10", "median"),
        "v10": ("v10", "median"),
        "source_ids": (
            "source_id",
            lambda values: "|".join(sorted(set(values.astype(str)))),
        ),
        "family_product_count": ("source_id", "nunique"),
    }
    if "spatial_sd_ws10" in working:
        aggregations["spatial_sd_ws10"] = ("spatial_sd_ws10", "median")
    votes = (
        working.groupby(group_columns, sort=True, as_index=False, dropna=False)
        .agg(**aggregations)
        .sort_values(group_columns, kind="stable")
        .reset_index(drop=True)
    )
    if identifiers:
        vote_counts = votes.groupby(identifiers, sort=False)[
            "independence_family"
        ].transform("nunique")
    else:
        vote_counts = pd.Series(votes["independence_family"].nunique(), index=votes.index)
    votes["independent_family_vote_count"] = vote_counts.astype("int64")
    votes["consensus_state"] = np.where(
        votes["independent_family_vote_count"].ge(2),
        "READY",
        INDEPENDENT_CONSENSUS_UNAVAILABLE,
    )
    states = set(votes["consensus_state"])
    votes.attrs["consensus_state"] = (
        next(iter(states)) if len(states) == 1 else "MIXED"
    )
    return votes.loc[:, output_columns]


def _reject_target_metric_columns(columns: Sequence[object]) -> None:
    forbidden_tokens = (
        "actual",
        "residual",
        "prediction",
        "metric",
        "score",
        "winner",
        "ficr",
    )
    forbidden = sorted(
        str(column)
        for column in columns
        if str(column).strip().lower() == "target"
        or any(token in str(column).strip().lower() for token in forbidden_tokens)
    )
    if forbidden:
        raise ValueError(
            "Phase 0A source selection must remain teacher-blind; forbidden columns: "
            + ", ".join(forbidden)
        )


def _provider_for_family(family: str, audit_family: object) -> str:
    providers = {
        "NOAA_GFS_FAMILY": "NOAA",
        "KMA_FAMILY": "KMA",
        "ECMWF_FAMILY": "ECMWF",
    }
    return providers.get(family, str(audit_family).strip().upper())


def _is_explicit_audit_pass(value: object) -> bool:
    if value is None or pd.isna(value):
        return False
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
        return int(value) == 1
    return False


def select_external_sources(
    v6_source_audit: pd.DataFrame,
    seed_contract: Mapping[str, Any],
) -> pd.DataFrame:
    """Select forecast sources using only V6 cutoff, integrity, and local-state evidence."""

    _reject_target_metric_columns(v6_source_audit.columns)
    required_columns = {
        "source_id",
        "source_family",
        "strict_cutoff_pass",
        "integrity_pass",
        "local_state",
    }
    missing = required_columns.difference(v6_source_audit.columns)
    if missing:
        raise ValueError("V6 source audit is missing columns: " + ", ".join(sorted(missing)))
    if v6_source_audit["source_id"].astype(str).str.lower().duplicated().any():
        raise ValueError("V6 source audit contains duplicate source_id rows")

    configured_families = seed_contract.get("independence_families")
    if not isinstance(configured_families, Mapping):
        raise ValueError("seed contract lacks independence_families")
    family_lookup = _source_family_lookup(configured_families)
    allowed = {
        str(value).strip().lower()
        for value in seed_contract.get("allowed_external_fallback_sources", ())
    }
    forbidden = {
        str(value).strip().lower()
        for value in seed_contract.get("forbidden_v7_sources", ())
    }
    consensus = seed_contract.get("consensus")
    if not isinstance(consensus, Mapping):
        raise ValueError("seed contract lacks consensus settings")
    excluded_families = {
        str(value) for value in consensus.get("excluded_primary_vote_families", ())
    }
    canonical_height = str(consensus.get("canonical_height", ""))

    records: list[dict[str, object]] = []
    for audit_row in v6_source_audit.itertuples(index=False):
        row = audit_row._asdict()
        source_id = str(row["source_id"]).strip().lower()
        normalized_source = source_id.replace("-", "_")
        if "open_meteo" in normalized_source:
            continue
        family = family_lookup.get(source_id, "UNMAPPED_FAMILY")
        semantic_forbidden = any(
            token in normalized_source
            for token in ("station", "residual", "terrain")
        )
        forecast_allowlisted = (
            source_id in allowed
            and source_id not in forbidden
            and not semantic_forbidden
            and family != "UNMAPPED_FAMILY"
        )
        cutoff_pass = _is_explicit_audit_pass(row["strict_cutoff_pass"])
        coverage_pass = _is_explicit_audit_pass(row["integrity_pass"])
        local_pass = str(row["local_state"]) == "ELIGIBLE_FOR_LOCAL_EXPERIMENT"
        eligible_for_fallback = bool(
            forecast_allowlisted and cutoff_pass and coverage_pass and local_pass
        )
        eligible_for_consensus = bool(
            eligible_for_fallback and family not in excluded_families
        )
        if not forecast_allowlisted:
            exclusion_reason = "NOT_FORECAST_SOURCE_V7"
        elif not cutoff_pass:
            exclusion_reason = "CUTOFF_BLOCKED"
        elif not coverage_pass:
            exclusion_reason = "COVERAGE_BLOCKED"
        elif not local_pass:
            exclusion_reason = str(row["local_state"])
        elif family in excluded_families:
            exclusion_reason = "PRIMARY_VOTE_FAMILY_EXCLUDED"
        else:
            exclusion_reason = ""
        for target in TARGET_COLS:
            records.append(
                {
                    "target": target,
                    "source_id": source_id,
                    "provider": _provider_for_family(family, row["source_family"]),
                    "independence_family": family,
                    "canonical_height": canonical_height,
                    "eligible_for_fallback": eligible_for_fallback,
                    "eligible_for_consensus": eligible_for_consensus,
                    "exclusion_reason": exclusion_reason,
                    "cutoff_state": "PASS" if cutoff_pass else "BLOCKED",
                    "coverage_state": "PASS" if coverage_pass else "BLOCKED",
                }
            )
    return (
        pd.DataFrame(records, columns=SOURCE_SELECTION_COLUMNS)
        .sort_values(["target", "source_id"], kind="stable")
        .reset_index(drop=True)
    )


def _canonical_artifact_frame(frame: pd.DataFrame, role: str) -> pd.DataFrame:
    canonical = frame.copy()
    if role == "source_selection":
        missing = set(SOURCE_SELECTION_COLUMNS).difference(canonical.columns)
        if missing:
            raise ValueError(
                "source selection is missing columns: " + ", ".join(sorted(missing))
            )
        canonical = canonical.loc[:, SOURCE_SELECTION_COLUMNS]
        if canonical["source_id"].astype(str).str.contains(
            r"open.?meteo", case=False, regex=True
        ).any():
            raise ValueError("Open-Meteo is forbidden from V7 source selection")
        sort_columns = ["target", "source_id"]
    elif role == "availability":
        forbidden = sorted(
            str(column)
            for column in canonical.columns
            if any(
                token in str(column).strip().lower()
                for token in (
                    "actual",
                    "label",
                    "residual",
                    "prediction",
                    "official",
                    "metric",
                    "score",
                    "winner",
                    "ficr",
                    "settlement",
                )
            )
        )
        if forbidden:
            raise ValueError(
                "Phase 0A availability is teacher-blind; forbidden columns: "
                + ", ".join(forbidden)
            )
        unknown = sorted(set(canonical.columns).difference(AVAILABILITY_ARTIFACT_COLUMNS))
        if unknown:
            raise ValueError(
                "Phase 0A availability contains columns outside its frozen schema: "
                + ", ".join(unknown)
            )
        missing = sorted(AVAILABILITY_REQUIRED_COLUMNS.difference(canonical.columns))
        if missing:
            raise ValueError(
                "Phase 0A availability is missing columns: " + ", ".join(missing)
            )
        sort_columns = [
            column
            for column in ("split", "target", "source", FORECAST_TIMESTAMP_COLUMN)
            if column in canonical
        ]
    elif role == "physical_gap_audit":
        forbidden = sorted(
            str(column)
            for column in canonical.columns
            if any(
                token in str(column).strip().lower()
                for token in (
                    "actual",
                    "residual",
                    "prediction",
                    "winner",
                    "ficr",
                )
            )
        )
        if forbidden:
            raise ValueError(
                "Phase 0A physical gap audit is teacher-blind; forbidden columns: "
                + ", ".join(forbidden)
            )
        sort_columns = [
            column
            for column in (
                "split",
                "target",
                "fold",
                FORECAST_TIMESTAMP_COLUMN,
            )
            if column in canonical
        ]
    else:
        raise ValueError(f"Unknown Phase 0A artifact frame role: {role}")
    if sort_columns:
        canonical = canonical.sort_values(sort_columns, kind="stable")
    return canonical.reset_index(drop=True)


def _frame_csv_bytes(frame: pd.DataFrame, role: str) -> bytes:
    canonical = _canonical_artifact_frame(frame, role)
    return canonical.to_csv(index=False, lineterminator="\n").encode("utf-8")


def _strict_json_bytes(payload: Mapping[str, Any]) -> bytes:
    try:
        serialized = json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
    except (TypeError, ValueError) as error:
        raise ValueError(f"Phase 0A contract is not strict JSON: {error}") from error
    return (serialized + "\n").encode("utf-8")


def _consensus_readiness(
    source_selection: pd.DataFrame,
    minimum_votes: int,
) -> dict[str, dict[str, object]]:
    result: dict[str, dict[str, object]] = {}
    for target in TARGET_COLS:
        target_rows = source_selection.loc[
            source_selection["target"].astype(str).eq(target)
            & source_selection["eligible_for_consensus"].eq(True)
        ]
        family_count = int(target_rows["independence_family"].nunique())
        result[target] = {
            "independent_family_vote_count": family_count,
            "state": "READY" if family_count >= minimum_votes else INDEPENDENT_CONSENSUS_UNAVAILABLE,
        }
    return result


def _validate_frozen_task2_seed(seed: Mapping[str, Any]) -> None:
    drifted = [
        key
        for key, expected in FROZEN_TASK2_SEED_FRAGMENT.items()
        if seed.get(key) != expected
    ]
    if drifted:
        raise ValueError(
            "seed differs from the frozen Task 2 contract: " + ", ".join(drifted)
        )


def build_phase0a_contract(
    seed: Mapping[str, Any],
    availability: pd.DataFrame,
    gap_rows: pd.DataFrame,
    source_selection: pd.DataFrame,
) -> dict[str, object]:
    """Freeze the teacher-blind Phase 0A contract and deterministic artifact hashes."""

    _validate_frozen_task2_seed(seed)
    try:
        payload = json.loads(json.dumps(seed, allow_nan=False))
    except (TypeError, ValueError) as error:
        raise ValueError(f"Phase 0A seed is not strict JSON: {error}") from error
    if not isinstance(payload, dict):
        raise ValueError("Phase 0A seed must be a JSON object")
    source_selection = _canonical_artifact_frame(source_selection, "source_selection")
    availability = _canonical_artifact_frame(availability, "availability")
    gap_rows = _canonical_artifact_frame(gap_rows, "physical_gap_audit")

    stage_contracts = {
        evaluation_fold: fit_stage_gap_contract(
            gap_rows,
            history_folds=history_folds,
            evaluation_fold=evaluation_fold,
        )
        for evaluation_fold, history_folds in STAGE_HISTORY_FOLDS.items()
    }
    physical_gap = payload.get("physical_gap")
    if not isinstance(physical_gap, dict):
        raise ValueError("Phase 0A seed lacks physical_gap contract")
    physical_gap["stage_contracts"] = stage_contracts

    consensus = payload.get("consensus")
    if not isinstance(consensus, Mapping):
        raise ValueError("Phase 0A seed lacks consensus contract")
    minimum_votes = consensus.get("minimum_independent_family_votes")
    if type(minimum_votes) is not int or minimum_votes < 1:
        raise ValueError("minimum_independent_family_votes must be a positive integer")

    seed_version = str(payload.get("version", ""))
    payload["seed_version"] = seed_version
    payload["version"] = "gbdt_v7_source_quality_contract_v1"
    payload["seed_config_sha256"] = canonical_sha256(seed)
    payload["source_selection_sha256"] = hashlib.sha256(
        _frame_csv_bytes(source_selection, "source_selection")
    ).hexdigest()
    payload["availability_sha256"] = hashlib.sha256(
        _frame_csv_bytes(availability, "availability")
    ).hexdigest()
    payload["physical_gap_audit_sha256"] = hashlib.sha256(
        _frame_csv_bytes(gap_rows, "physical_gap_audit")
    ).hexdigest()
    payload["external_consensus"] = _consensus_readiness(
        source_selection, minimum_votes
    )
    payload["config_sha256"] = contract_config_sha256(payload)
    _strict_json_bytes(payload)
    return payload


def _stage_artifact_bytes(path: Path, content: bytes, suffix: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=suffix,
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        return temporary_path
    except BaseException:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        raise


def _publish_artifact_bundle(updates: Sequence[tuple[Path, bytes]]) -> None:
    staged: dict[Path, Path] = {}
    backups: dict[Path, Path | None] = {}
    committed: list[Path] = []
    temporary_paths: set[Path] = set()
    try:
        for destination, content in updates:
            staged_path = _stage_artifact_bytes(destination, content, ".tmp")
            staged[destination] = staged_path
            temporary_paths.add(staged_path)
            if destination.exists():
                backup_path = _stage_artifact_bytes(
                    destination, destination.read_bytes(), ".bak"
                )
                backups[destination] = backup_path
                temporary_paths.add(backup_path)
            else:
                backups[destination] = None

        for destination, _ in updates:
            os.replace(staged[destination], destination)
            temporary_paths.discard(staged[destination])
            committed.append(destination)
    except BaseException:
        for destination in reversed(committed):
            backup_path = backups[destination]
            if backup_path is None:
                destination.unlink(missing_ok=True)
            else:
                os.replace(backup_path, destination)
                temporary_paths.discard(backup_path)
        raise
    finally:
        for temporary_path in temporary_paths:
            temporary_path.unlink(missing_ok=True)


def write_phase0a_artifacts(
    root: Path,
    contract: Mapping[str, Any],
    availability: pd.DataFrame,
    gap_rows: pd.DataFrame,
    source_selection: pd.DataFrame,
) -> dict[str, Path]:
    """Atomically write validated Phase 0A artifacts after validating the full set."""

    root = Path(root)
    contract_bytes = _strict_json_bytes(contract)
    if contract.get("config_sha256") != contract_config_sha256(contract):
        raise ValueError("Phase 0A contract config_sha256 does not match its content")
    csv_bytes = {
        "source_selection": _frame_csv_bytes(source_selection, "source_selection"),
        "availability": _frame_csv_bytes(availability, "availability"),
        "physical_gap_audit": _frame_csv_bytes(gap_rows, "physical_gap_audit"),
    }
    expected_hash_fields = {
        "source_selection": "source_selection_sha256",
        "availability": "availability_sha256",
        "physical_gap_audit": "physical_gap_audit_sha256",
    }
    for role, hash_field in expected_hash_fields.items():
        actual_hash = hashlib.sha256(csv_bytes[role]).hexdigest()
        if contract.get(hash_field) != actual_hash:
            raise ValueError(f"Phase 0A {hash_field} does not match {role} bytes")

    paths = {
        "contract": root / "configs" / "gbdt_v7_source_quality_contract.json",
        "source_selection": root
        / "reports"
        / "analysis_runs"
        / "gbdt_v7_external_source_selection.csv",
        "availability": root
        / "reports"
        / "analysis_runs"
        / "gbdt_v7_source_availability.csv",
        "physical_gap_audit": root
        / "reports"
        / "analysis_runs"
        / "gbdt_v7_physical_gap_audit.csv",
    }
    _publish_artifact_bundle(
        [
            (paths["source_selection"], csv_bytes["source_selection"]),
            (paths["availability"], csv_bytes["availability"]),
            (paths["physical_gap_audit"], csv_bytes["physical_gap_audit"]),
            (paths["contract"], contract_bytes),
        ]
    )
    return paths


def _load_v6_source_audit_teacher_blind(path: Path) -> pd.DataFrame:
    """Read only the V6 source audit fields authorized for Phase 0A selection."""

    path = Path(path)
    columns = pd.read_csv(path, nrows=0, encoding="utf-8-sig").columns.tolist()
    _reject_target_metric_columns(columns)
    safe_columns = [
        "source_id",
        "source_family",
        "strict_cutoff_pass",
        "integrity_pass",
        "local_state",
    ]
    missing = set(safe_columns).difference(columns)
    if missing:
        raise ValueError("V6 source audit is missing columns: " + ", ".join(sorted(missing)))
    return pd.read_csv(path, usecols=safe_columns, encoding="utf-8-sig")


def _gap_rows_from_local_vectors(
    gfs: pd.DataFrame,
    ldaps: pd.DataFrame,
    split: str,
) -> pd.DataFrame:
    keys = ["target", FORECAST_TIMESTAMP_COLUMN]
    gfs_columns = gfs.loc[
        :, [*keys, "u10", "v10", "spatial_sd_ws10"]
    ].rename(
        columns={
            "u10": "u_gfs",
            "v10": "v_gfs",
            "spatial_sd_ws10": "sd_gfs",
        }
    )
    ldaps_columns = ldaps.loc[
        :, [*keys, "u10", "v10", "spatial_sd_ws10"]
    ].rename(
        columns={
            "u10": "u_ldaps",
            "v10": "v_ldaps",
            "spatial_sd_ws10": "sd_ldaps",
        }
    )
    aligned = gfs_columns.merge(
        ldaps_columns,
        on=keys,
        how="outer",
        sort=False,
        validate="one_to_one",
    )
    component_rows = [
        physical_gap_components(
            row.u_gfs,
            row.v_gfs,
            row.u_ldaps,
            row.v_ldaps,
            row.sd_gfs,
            row.sd_ldaps,
        )
        for row in aligned.itertuples(index=False)
    ]
    components = pd.DataFrame(component_rows, index=aligned.index)
    result = pd.concat([aligned, components], axis=1)
    result.insert(0, "split", str(split))
    return result


def _assign_oof_fold(gap_rows: pd.DataFrame) -> pd.DataFrame:
    result = gap_rows.copy()
    result["fold"] = "pre_oof"
    forecast = _kst_aware(result[FORECAST_TIMESTAMP_COLUMN]).dt.tz_localize(None)
    for definition in rolling_fold_definitions():
        suffix = definition.fold_id.rsplit("-", 1)[-1]
        mask = (
            result["target"].astype(str).eq(definition.target)
            & forecast.ge(definition.valid_start)
            & forecast.lt(definition.valid_end)
        )
        result.loc[mask, "fold"] = suffix
    return result


def _attach_arbitration_eligibility(
    gap_rows: pd.DataFrame,
    availability: pd.DataFrame,
) -> pd.DataFrame:
    """Attach the forecast-only GFS+LDAPS routing eligibility used to fit gap rules."""

    keys = ["split", "target", FORECAST_TIMESTAMP_COLUMN]
    required_availability = {
        *keys,
        "source",
        "source_state",
        "cutoff_ok",
    }
    missing = required_availability.difference(availability.columns)
    if missing:
        raise ValueError(
            "availability is missing arbitration columns: "
            + ", ".join(sorted(missing))
        )
    gap_missing = set(keys).difference(gap_rows.columns)
    if gap_missing:
        raise ValueError(
            "gap rows are missing arbitration keys: " + ", ".join(sorted(gap_missing))
        )

    states = availability.loc[
        availability["source"].astype(str).str.upper().isin(("GFS", "LDAPS")),
        [*keys, "source", "source_state", "cutoff_ok"],
    ].copy()
    states["source"] = states["source"].astype(str).str.upper()
    duplicate_keys = [*keys, "source"]
    if states.duplicated(duplicate_keys, keep=False).any():
        raise ValueError("availability contains duplicate arbitration source rows")
    states["eligible"] = states["source_state"].eq("usable") & states[
        "cutoff_ok"
    ].eq(True)
    eligibility = states.pivot(index=keys, columns="source", values="eligible")
    eligibility = eligibility.reindex(columns=["GFS", "LDAPS"], fill_value=False)
    eligibility["arbitration_eligible"] = (
        eligibility["GFS"].fillna(False) & eligibility["LDAPS"].fillna(False)
    )
    eligibility = eligibility[["arbitration_eligible"]].reset_index()

    result = gap_rows.drop(columns=["arbitration_eligible"], errors="ignore").merge(
        eligibility,
        on=keys,
        how="left",
        sort=False,
        validate="one_to_one",
    )
    result["arbitration_eligible"] = result["arbitration_eligible"].eq(True)
    return result


def _load_strict_json_object(path: Path) -> dict[str, object]:
    def reject_constant(value: str) -> object:
        raise ValueError(f"non-finite JSON constant {value}")

    payload = json.loads(
        Path(path).read_text(encoding="utf-8"), parse_constant=reject_constant
    )
    if not isinstance(payload, dict):
        raise ValueError(f"JSON input must be an object: {path}")
    return payload


def run_phase0a(
    *,
    root: Path,
    seed_path: Path,
    data_dir: Path,
    v6_source_audit_path: Path,
) -> dict[str, Path]:
    """Build Phase 0A from forecast-only inputs; callers control whether it is executed."""

    root = Path(root).resolve()
    seed = _load_strict_json_object(seed_path)
    v6_audit = _load_v6_source_audit_teacher_blind(v6_source_audit_path)
    source_selection = select_external_sources(v6_audit, seed)
    inputs = load_forecast_only_inputs(data_dir)

    availability_parts: list[pd.DataFrame] = []
    local_vectors: dict[tuple[str, str], pd.DataFrame] = {}
    for split, source_frames in (("train", inputs.train), ("test", inputs.test)):
        for source, weather in source_frames.items():
            grid_map = target_local_grid_map(
                weather, source, inputs.turbine_info, top_n=int(seed["target_local_grid_count"])
            )
            availability_parts.append(
                raw_source_availability(weather, source, grid_map, seed).assign(split=split)
            )
            local_vectors[(split, source)] = target_local_u10_v10(
                weather, source, grid_map
            )
    availability = pd.concat(availability_parts, ignore_index=True)
    train_gap = _assign_oof_fold(
        _gap_rows_from_local_vectors(
            local_vectors[("train", "GFS")],
            local_vectors[("train", "LDAPS")],
            "train",
        )
    )
    test_gap = _gap_rows_from_local_vectors(
        local_vectors[("test", "GFS")],
        local_vectors[("test", "LDAPS")],
        "test",
    ).assign(fold="test")
    gap_rows = pd.concat([train_gap, test_gap], ignore_index=True)
    gap_rows = _attach_arbitration_eligibility(gap_rows, availability)
    contract = build_phase0a_contract(seed, availability, gap_rows, source_selection)
    return write_phase0a_artifacts(
        root,
        contract,
        availability,
        gap_rows,
        source_selection,
    )


def _resolve_cli_path(root: Path, value: str) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (root / path).resolve()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="GBDT V7 teacher-blind source-quality contract")
    subparsers = parser.add_subparsers(dest="command", required=True)
    phase0a = subparsers.add_parser("phase0a", help="build forecast-only Phase 0A artifacts")
    phase0a.add_argument("--root", default=".")
    phase0a.add_argument(
        "--seed", default="configs/gbdt_v7_source_quality_contract_seed.json"
    )
    phase0a.add_argument("--data-dir", default="open")
    phase0a.add_argument(
        "--v6-source-audit",
        default="reports/analysis_runs/gbdt_v6_external_source_audit.csv",
    )
    args = parser.parse_args(argv)
    root = Path(args.root).resolve()
    outputs = run_phase0a(
        root=root,
        seed_path=_resolve_cli_path(root, args.seed),
        data_dir=_resolve_cli_path(root, args.data_dir),
        v6_source_audit_path=_resolve_cli_path(root, args.v6_source_audit),
    )
    print(
        json.dumps(
            {
                "phase": "phase0a",
                "outputs": {key: str(path) for key, path in outputs.items()},
            },
            ensure_ascii=False,
            sort_keys=True,
            allow_nan=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
