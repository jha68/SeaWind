from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from features_gbdt_v2 import TARGET_COLS, grid_distance_table, load_turbine_info
from validation_gbdt_v3 import canonical_sha256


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
