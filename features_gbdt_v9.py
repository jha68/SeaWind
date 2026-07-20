from __future__ import annotations

import copy
import json
import os
import re
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np
import pandas as pd

from external_features_gbdt_v6 import join_external_blocks
from audit_gbdt_v9_sources import (
    _OPEN_METEO as TASK2_OPEN_METEO,
    _PROVIDER_TOKEN as TASK2_PROVIDER_TOKEN,
    _later_issue_fallback_mask as task2_later_issue_fallback_mask,
    operational_cutoff,
)
from features_gbdt_v2 import BaseFeatureFrames, FeatureBundle, TARGET_COLS
from features_gbdt_v7 import feature_schema_hash
from gbdt_v9 import V9Candidate, canonical_sha256
from mos_gbdt_v9 import MOS_COLUMNS, augment_with_mos
from validation_gbdt_v3 import canonical_sha256 as schema_canonical_sha256


FORECAST_TIME_COLUMN = "forecast_kst_dtm"
SOURCE_MANIFEST_SHA256 = (
    "75764f15ec3ddb83a8626560c1ea30d1107777b200ddec5879e7f6f4a9f83381"
)
FINAL_SCHEMA_VERSION = "gbdt_v9_final_candidate_schema_v1"
RATIO_DENOMINATOR_FLOOR_MPS = 0.5
SPEED_RATIO_UPPER_BOUND = 20.0
CALM_DIRECTION_THRESHOLD_MPS = 2.0
SPEED_AGREEMENT_THRESHOLD_MPS = 2.0
VECTOR_AGREEMENT_THRESHOLD_MPS = 2.0
CAPACITY_FACTOR_RATED_SPEED_MPS = 12.0
HIGH_WIND_THRESHOLD_MPS = 18.0
AUDIT_ONLY_PROVENANCE_COLUMNS = frozenset(
    {("ecmwf_det", "ecmwf_ifs_path_root")}
)
CORE_CANDIDATE_IDS = ("C0", "C1", "C2", "C3", "C4", "C5")
CORE_RUN_IDS = (
    "v9_lgb_native_replay",
    "v9_lgb_official_only_control",
    "v9_lgb_kma_compact",
    "v9_lgb_kma_gefs",
    "v9_lgb_full_source",
    "v9_lgb_full_interaction",
)
EXPECTED_TARGET_BLOCKS = {
    "C0": {target: () for target in TARGET_COLS},
    "C1": {target: () for target in TARGET_COLS},
    "C2": {target: ("kma_compact",) for target in TARGET_COLS},
    "C3": {target: ("kma_compact", "gefs") for target in TARGET_COLS},
    "C4": {
        "kpx_group_1": ("kma_compact", "gefs"),
        "kpx_group_2": ("kma_compact", "gefs"),
        "kpx_group_3": ("kma_compact", "gefs", "ecmwf_det"),
    },
    "C5": {
        "kpx_group_1": ("kma_compact", "gefs", "interaction"),
        "kpx_group_2": ("kma_compact", "gefs", "interaction"),
        "kpx_group_3": (
            "kma_compact",
            "gefs",
            "ecmwf_det",
            "interaction",
        ),
    },
}
BLOCK_SOURCE_ID = {
    "kma_compact": "kma_safe",
    "gefs": "gefs",
    "ecmwf_det": "ecmwf_det",
}
SOURCE_FRAME_ALIASES = {
    "kma_compact": ("kma_compact", "kma_safe"),
    "gefs": ("gefs",),
    "ecmwf_det": ("ecmwf_det",),
}


@dataclass(frozen=True)
class V9FeatureBlock:
    train: pd.DataFrame
    test: pd.DataFrame
    lineage: Mapping[str, frozenset[str]]
    metadata: Mapping[str, Any]


def _manifest_payload(manifest: Mapping[str, Any] | Path) -> dict[str, Any]:
    if isinstance(manifest, (str, Path)):
        payload = json.loads(Path(manifest).read_text(encoding="utf-8"))
    elif isinstance(manifest, Mapping):
        payload = copy.deepcopy(dict(manifest))
    else:
        raise TypeError("source manifest must be a mapping or path")
    if type(payload) is not dict:
        raise ValueError("source allowlist manifest must be a JSON object")
    return payload


def _validate_source_manifest(manifest: Mapping[str, Any] | Path) -> dict[str, Any]:
    payload = _manifest_payload(manifest)
    if payload.get("manifest_kind") != "SOURCE_ALLOWLIST_MANIFEST":
        raise ValueError("source allowlist manifest kind mismatch")
    supplied = payload.get("config_sha256")
    calculated = canonical_sha256(payload)
    if supplied != calculated:
        raise ValueError("source allowlist manifest self-hash mismatch")
    if supplied != SOURCE_MANIFEST_SHA256:
        raise ValueError("source allowlist manifest hash changed from frozen Task 2")
    features = payload.get("features")
    if type(features) is not list or not features:
        raise ValueError("source allowlist manifest has no feature entries")
    caps = payload.get("frozen_caps")
    expected_caps = {
        "kma_compact": 96,
        "gefs": 48,
        "ecmwf_det": 36,
        "interaction": 64,
        "mos": 6,
    }
    if caps != expected_caps:
        raise ValueError("source allowlist manifest feature caps changed")
    return payload


def _entries_for(
    manifest: Mapping[str, Any], block_id: str, target: str
) -> list[dict[str, Any]]:
    if target not in TARGET_COLS:
        raise ValueError(f"unknown target: {target}")
    entries = [
        entry
        for entry in manifest["features"]
        if entry.get("block_id") == block_id
        and target in entry.get("target_scope", ())
    ]
    columns = [str(entry["feature"]) for entry in entries]
    if columns != sorted(columns):
        raise ValueError(f"{block_id}/{target} source allowlist order is not lexical")
    if len(columns) != len(set(columns)):
        raise ValueError(f"{block_id}/{target} source allowlist has duplicate features")
    for entry in entries:
        if entry.get("dtype") != "float64":
            raise ValueError(f"{block_id}/{target} source dtype must be float64")
        if entry.get("forbidden_reason"):
            raise ValueError(f"{block_id}/{target} includes a forbidden source feature")
        if not entry.get("source_lineage"):
            raise ValueError(f"{block_id}/{target} source feature lacks lineage")
    return entries


def _base_keys(bundle: FeatureBundle, split: str) -> pd.DataFrame:
    frame = bundle.base.train_df if split == "train" else bundle.base.test_df
    if FORECAST_TIME_COLUMN not in frame:
        raise ValueError(f"base {split} frame lacks {FORECAST_TIME_COLUMN}")
    return frame.loc[:, [FORECAST_TIME_COLUMN]].copy(deep=True)


def _kst_timestamps(
    values: pd.Series, *, label: str, allow_missing: bool = False
) -> pd.Series:
    supplied = values.notna() & values.astype(str).str.strip().ne("")
    if pd.api.types.is_datetime64_any_dtype(values.dtype):
        parsed = pd.to_datetime(values, errors="coerce", format="mixed")
    elif pd.api.types.is_bool_dtype(values.dtype) or pd.api.types.is_numeric_dtype(
        values.dtype
    ):
        if supplied.any():
            raise ValueError(f"{label} datetime evidence cannot be boolean or numeric")
        parsed = pd.Series(pd.NaT, index=values.index, dtype="datetime64[ns]")
    else:
        non_string = supplied & ~values.map(lambda value: isinstance(value, str))
        normalized = values.fillna("").astype(str).str.strip()
        numeric_string = supplied & normalized.str.fullmatch(
            r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
        )
        if non_string.any() or numeric_string.any():
            raise ValueError(
                f"{label} datetime evidence must be nonnumeric datetime strings"
            )
        parsed = pd.to_datetime(values, errors="coerce", format="mixed")
    if (supplied & parsed.isna()).any() or (not allow_missing and parsed.isna().any()):
        raise ValueError(f"{label} contains invalid point-in-time metadata")
    if isinstance(parsed.dtype, pd.DatetimeTZDtype):
        return parsed.dt.tz_convert("Asia/Seoul")
    return parsed.dt.tz_localize(
        "Asia/Seoul", ambiguous="raise", nonexistent="raise"
    )


def _validate_source_provenance(
    source_frame: pd.DataFrame,
    feature_columns: Sequence[str],
    *,
    block_id: str,
    target: str,
) -> None:
    projected = {FORECAST_TIME_COLUMN, *map(str, feature_columns)}
    for column in source_frame.columns:
        name = str(column)
        normalized = re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")
        if TASK2_OPEN_METEO.search(name):
            raise ValueError(f"{block_id}/{target} contains forbidden Open-Meteo provenance")
        if (block_id, name) in AUDIT_ONLY_PROVENANCE_COLUMNS:
            if name in projected:
                raise ValueError(
                    f"{block_id}/{target} audit-only provenance cannot be a model feature: {name}"
                )
            raw_values = source_frame[column]
            values = raw_values.fillna("").astype(str).str.strip()
            active = source_frame.loc[:, list(feature_columns)].notna().any(axis=1)
            supplied = raw_values.notna() & values.ne("")
            if (
                (active & ~supplied).any()
                or not values.loc[supplied]
                .str.fullmatch(
                    r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}(?:/[A-Za-z0-9][A-Za-z0-9._-]{0,127})*"
                )
                .all()
                or values.loc[supplied].str.contains(TASK2_OPEN_METEO).any()
            ):
                raise ValueError(
                    f"{block_id}/{target} contains invalid audit-only provenance: {name}"
                )
            continue
        if name not in projected and TASK2_PROVIDER_TOKEN.search(normalized):
            raise ValueError(
                f"{block_id}/{target} contains forbidden provenance name/path: {name}"
            )
        if not (
            pd.api.types.is_object_dtype(source_frame[column].dtype)
            or pd.api.types.is_string_dtype(source_frame[column].dtype)
        ):
            continue
        values = source_frame[column].fillna("").astype(str)
        if values.str.contains(TASK2_OPEN_METEO).any():
            raise ValueError(f"{block_id}/{target} contains forbidden Open-Meteo provenance")
        if name not in projected and values.str.contains(
            r"(?i)(?:https?|s3|gs)://|(?:^|\s)/[^\s]+|(?:^|\s)[a-z]:\\",
            regex=True,
        ).any():
            raise ValueError(f"{block_id}/{target} contains forbidden provenance URL/path")


def _validate_source_selection_metadata(
    source_frame: pd.DataFrame,
    feature_columns: Sequence[str],
    *,
    block_id: str,
    target: str,
) -> None:
    active = source_frame.loc[:, list(feature_columns)].notna().any(axis=1)
    if task2_later_issue_fallback_mask(source_frame).any():
        raise ValueError(
            f"{block_id}/{target} contains forbidden later issue fallback/substitution"
        )
    _validate_source_provenance(
        source_frame, feature_columns, block_id=block_id, target=target
    )
    availability_columns = [
        str(column)
        for column in source_frame.columns
        if re.sub(r"[^a-z0-9]+", "_", str(column).strip().lower()).strip("_").endswith(
            (
                "availability_kst_dtm",
                "source_available_kst_dtm",
                "data_available_kst_dtm",
                "observation_available_kst_dtm",
                "nwp_available_kst_dtm",
            )
        )
    ]
    issue_columns = [
        str(column)
        for column in source_frame.columns
        if re.sub(r"[^a-z0-9]+", "_", str(column).strip().lower()).strip("_").endswith(
            "issue_kst_dtm"
        )
    ]
    evidence_columns = [*issue_columns, *availability_columns]
    if not evidence_columns:
        if not active.any():
            return
        raise ValueError(
            f"{block_id}/{target} source frame lacks cutoff/issue selection evidence"
        )
    targets = _kst_timestamps(
        source_frame[FORECAST_TIME_COLUMN],
        label=f"{block_id}/{FORECAST_TIME_COLUMN}",
    )
    cutoffs = pd.Series(
        [operational_cutoff(value) for value in targets],
        index=source_frame.index,
    )
    parsed_evidence: dict[str, pd.Series] = {}
    for column in evidence_columns:
        evidence = _kst_timestamps(
            source_frame[column], label=f"{block_id}/{column}", allow_missing=True
        )
        parsed_evidence[column] = evidence
        if (active & (evidence.isna() | ~evidence.lt(cutoffs))).any():
            raise ValueError(
                f"{block_id}/{target} source issue/availability must be strictly before cutoff"
            )
    if issue_columns and availability_columns:
        latest_issue = pd.concat(
            [parsed_evidence[column] for column in issue_columns], axis=1
        ).max(axis=1)
        earliest_availability = pd.concat(
            [parsed_evidence[column] for column in availability_columns], axis=1
        ).min(axis=1)
        if (active & latest_issue.gt(earliest_availability)).any():
            raise ValueError(f"{block_id}/{target} source issue occurs after availability")


def _validate_atomic_native_parity(bundle: FeatureBundle, target: str) -> None:
    if target not in TARGET_COLS:
        raise ValueError(f"unknown target: {target}")
    for split, native, keys in (
        ("train", bundle.x_train[target], bundle.base.train_df),
        ("test", bundle.x_test[target], bundle.base.test_df),
    ):
        if FORECAST_TIME_COLUMN not in keys:
            raise ValueError(f"base {split} frame lacks {FORECAST_TIME_COLUMN}")
        if len(native) != len(keys):
            raise ValueError(f"{target} native {split} row parity mismatch")
        if not native.index.equals(keys.index):
            raise ValueError(f"{target} native {split} ordered key/index parity mismatch")
    if list(bundle.x_train[target].columns) != list(bundle.x_test[target].columns):
        raise ValueError(f"{target} native train/test schema mismatch")
    if bundle.x_train[target].dtypes.astype(str).tolist() != bundle.x_test[
        target
    ].dtypes.astype(str).tolist():
        raise ValueError(f"{target} native train/test dtype parity mismatch")


def _joined_source_projection(
    bundle: FeatureBundle,
    source_frame: pd.DataFrame,
    entries: Sequence[Mapping[str, Any]],
    *,
    block_id: str,
    target: str,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, frozenset[str]], dict[str, Any]]:
    columns = [str(entry["feature"]) for entry in entries]
    missing = [column for column in columns if column not in source_frame]
    if missing:
        raise ValueError(
            f"{block_id}/{target} source frame is missing manifest columns: {missing[:8]}"
        )
    if FORECAST_TIME_COLUMN not in source_frame:
        raise ValueError(f"{block_id}/{target} source frame lacks forecast timestamp")
    _validate_source_selection_metadata(
        source_frame,
        columns,
        block_id=block_id,
        target=target,
    )
    selected = source_frame.loc[:, [FORECAST_TIME_COLUMN, *columns]].copy(deep=True)
    joined: dict[str, pd.DataFrame] = {}
    audits: dict[str, list[dict[str, Any]]] = {}
    for split in ("train", "test"):
        projected, audit = join_external_blocks(_base_keys(bundle, split), [selected])
        numeric = projected.drop(columns=FORECAST_TIME_COLUMN).copy(deep=True)
        for column in columns:
            try:
                numeric[column] = pd.to_numeric(numeric[column], errors="raise").astype(
                    "float64"
                )
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"{block_id}/{target}/{column} cannot be projected as float64"
                ) from error
        for entry in entries:
            if not bool(entry.get("is_quality_flag")):
                continue
            column = str(entry["feature"])
            observed = numeric[column].dropna()
            if column.endswith("_was_missing"):
                if not observed.isin((0.0, 1.0)).all():
                    raise ValueError(
                        f"{column} quality flag must be bounded to 0 or 1"
                    )
            elif column.endswith("_selected_variable_count"):
                integral = np.equal(observed, np.floor(observed))
                if (
                    not bool(np.asarray(integral).all())
                    or not observed.between(0.0, 8.0, inclusive="both").all()
                ):
                    raise ValueError(
                        f"{column} quality count must be an integer bounded to [0, 8]"
                    )
        joined[split] = numeric
        audits[split] = audit.to_dict("records")
    lineage = {
        str(entry["feature"]): frozenset(map(str, entry["source_lineage"]))
        for entry in entries
    }
    return joined["train"], joined["test"], lineage, audits


def _numeric(frame: pd.DataFrame, column: str) -> pd.Series:
    if column not in frame:
        raise ValueError(f"required wind feature is missing: {column}")
    return pd.to_numeric(frame[column], errors="coerce").astype("float64")


def _first_numeric(frame: pd.DataFrame, columns: Sequence[str]) -> pd.Series:
    for column in columns:
        if column in frame:
            return _numeric(frame, column)
    raise ValueError("required common 10m native wind feature is missing: " + ", ".join(columns))


def _native_uv(frame: pd.DataFrame, source: str) -> tuple[pd.Series, pd.Series]:
    source = str(source).lower()
    if source not in {"gfs", "ldaps"}:
        raise ValueError(f"unknown native NWP source: {source}")
    u = _first_numeric(
        frame,
        (
            f"{source}_heightAboveGround_10_10u_mean",
            f"{source}_local_heightAboveGround_10_10u_dw",
            f"{source}_local_10u_dw",
        ),
    )
    v = _first_numeric(
        frame,
        (
            f"{source}_heightAboveGround_10_10v_mean",
            f"{source}_local_heightAboveGround_10_10v_dw",
            f"{source}_local_10v_dw",
        ),
    )
    return u, v


def _speed(u: pd.Series, v: pd.Series) -> pd.Series:
    return pd.Series(np.hypot(u.to_numpy(dtype=float), v.to_numpy(dtype=float)), index=u.index, dtype="float64")


def _direction_degrees(u: pd.Series, v: pd.Series) -> pd.Series:
    values = (np.degrees(np.arctan2(-u.to_numpy(dtype=float), -v.to_numpy(dtype=float))) + 360.0) % 360.0
    return pd.Series(values, index=u.index, dtype="float64")


def _direction_difference(
    left_u: pd.Series,
    left_v: pd.Series,
    right_u: pd.Series,
    right_v: pd.Series,
) -> pd.Series:
    left_direction = _direction_degrees(left_u, left_v)
    right_direction = _direction_degrees(right_u, right_v)
    wrapped = np.abs(((left_direction - right_direction + 180.0) % 360.0) - 180.0)
    both_calm = _speed(left_u, left_v).lt(CALM_DIRECTION_THRESHOLD_MPS) & _speed(
        right_u, right_v
    ).lt(CALM_DIRECTION_THRESHOLD_MPS)
    return wrapped.mask(both_calm).astype("float64")


def _alignment(
    left_u: pd.Series,
    left_v: pd.Series,
    right_u: pd.Series,
    right_v: pd.Series,
) -> pd.Series:
    denominator = _speed(left_u, left_v).clip(lower=RATIO_DENOMINATOR_FLOOR_MPS) * _speed(
        right_u, right_v
    ).clip(lower=RATIO_DENOMINATOR_FLOOR_MPS)
    values = (left_u * right_u + left_v * right_v) / denominator
    return values.clip(lower=-1.0, upper=1.0).astype("float64")


def _cross_product(
    left_u: pd.Series,
    left_v: pd.Series,
    right_u: pd.Series,
    right_v: pd.Series,
) -> pd.Series:
    denominator = _speed(left_u, left_v).clip(lower=RATIO_DENOMINATOR_FLOOR_MPS) * _speed(
        right_u, right_v
    ).clip(lower=RATIO_DENOMINATOR_FLOOR_MPS)
    return ((left_u * right_v - left_v * right_u) / denominator).clip(
        lower=-1.0, upper=1.0
    ).astype("float64")


def _comparison_features(
    prefix: str,
    left_u: pd.Series,
    left_v: pd.Series,
    right_u: pd.Series,
    right_v: pd.Series,
    *,
    ratio: bool,
    cross: bool,
) -> dict[str, pd.Series]:
    left_speed = _speed(left_u, left_v)
    right_speed = _speed(right_u, right_v)
    result = {
        f"{prefix}_speed_difference": (left_speed - right_speed).astype("float64"),
        f"{prefix}_vector_distance": _speed(left_u - right_u, left_v - right_v),
        f"{prefix}_direction_difference": _direction_difference(
            left_u, left_v, right_u, right_v
        ),
        f"{prefix}_direction_alignment": _alignment(
            left_u, left_v, right_u, right_v
        ),
    }
    if ratio:
        result[f"{prefix}_speed_ratio"] = (
            left_speed / right_speed.clip(lower=RATIO_DENOMINATOR_FLOOR_MPS)
        ).clip(lower=0.0, upper=SPEED_RATIO_UPPER_BOUND).astype("float64")
    if cross:
        result[f"{prefix}_direction_cross_product"] = _cross_product(
            left_u, left_v, right_u, right_v
        )
    return result


def _freeze_block(
    train: pd.DataFrame,
    test: pd.DataFrame,
    lineage: Mapping[str, Sequence[str] | frozenset[str]],
    metadata: Mapping[str, Any],
    *,
    cap: int,
) -> V9FeatureBlock:
    ordered = sorted(map(str, train.columns))
    if set(ordered) != set(test.columns) or len(ordered) != len(test.columns):
        raise ValueError("compact block train/test schema mismatch")
    train = train.loc[:, ordered].copy(deep=True)
    test = test.loc[:, ordered].copy(deep=True)
    if len(ordered) > cap:
        raise ValueError(f"compact block feature cap {cap} exceeded: {len(ordered)}")
    normalized: dict[str, frozenset[str]] = {}
    for column in ordered:
        tokens = frozenset(map(str, lineage.get(column, ())))
        if not tokens:
            raise ValueError(f"compact feature {column} lacks source lineage")
        normalized[column] = tokens
        train[column] = pd.to_numeric(train[column], errors="coerce").astype("float64")
        test[column] = pd.to_numeric(test[column], errors="coerce").astype("float64")
    if train.dtypes.astype(str).tolist() != test.dtypes.astype(str).tolist():
        raise ValueError("compact block train/test dtype mismatch")
    meta = dict(metadata)
    meta["feature_count"] = len(ordered)
    meta["feature_columns"] = tuple(ordered)
    return V9FeatureBlock(
        train=train,
        test=test,
        lineage=MappingProxyType(normalized),
        metadata=MappingProxyType(meta),
    )


def _add_kma_derived(
    raw: pd.DataFrame, native: pd.DataFrame
) -> tuple[pd.DataFrame, dict[str, frozenset[str]]]:
    out = raw.copy(deep=True)
    lineage: dict[str, frozenset[str]] = {}
    pairs = {
        "component_speed": (
            _numeric(raw, "kma_component_wind_speed"),
            _numeric(raw, "kma_cheoram_component_wind_speed"),
        ),
        "u": (
            _numeric(raw, "kma_east_wind_component"),
            _numeric(raw, "kma_cheoram_east_wind_component"),
        ),
        "v": (
            _numeric(raw, "kma_north_wind_component"),
            _numeric(raw, "kma_cheoram_north_wind_component"),
        ),
    }
    for quantity, (samsu, cheoram) in pairs.items():
        station = pd.concat([samsu, cheoram], axis=1)
        values = {
            "mean": station.mean(axis=1, skipna=True),
            "min": station.min(axis=1, skipna=True),
            "max": station.max(axis=1, skipna=True),
            "range": station.max(axis=1, skipna=True) - station.min(axis=1, skipna=True),
            "samsu_minus_cheoram": samsu - cheoram,
        }
        for stat, values_series in values.items():
            column = f"v9_kma_station_{quantity}_{stat}"
            out[column] = values_series.astype("float64")
            lineage[column] = frozenset({"kma_safe"})
    kma_u = _numeric(raw, "kma_east_wind_component")
    kma_v = _numeric(raw, "kma_north_wind_component")
    for source in ("gfs", "ldaps"):
        native_u, native_v = _native_uv(native, source)
        derived = _comparison_features(
            f"v9_kma_{source}_10m",
            kma_u,
            kma_v,
            native_u,
            native_v,
            ratio=True,
            cross=True,
        )
        for column, values_series in derived.items():
            out[column] = values_series
            lineage[column] = frozenset({"kma_safe", source})
    return out, lineage


def build_kma_compact(
    base_bundle: FeatureBundle,
    source_frame: pd.DataFrame,
    target: str,
    manifest: Mapping[str, Any] | Path,
) -> V9FeatureBlock:
    _validate_atomic_native_parity(base_bundle, target)
    payload = _validate_source_manifest(manifest)
    entries = _entries_for(payload, "kma_compact", target)
    train_raw, test_raw, lineage, joins = _joined_source_projection(
        base_bundle, source_frame, entries, block_id="kma_compact", target=target
    )
    train, train_lineage = _add_kma_derived(train_raw, base_bundle.x_train[target])
    test, test_lineage = _add_kma_derived(test_raw, base_bundle.x_test[target])
    if train_lineage != test_lineage:
        raise AssertionError("KMA train/test derived lineage drift")
    lineage.update(train_lineage)
    return _freeze_block(
        train,
        test,
        lineage,
        {
            "block_id": "kma_compact",
            "target": target,
            "source_manifest_sha256": payload["config_sha256"],
            "joins": joins,
        },
        cap=int(payload["frozen_caps"]["kma_compact"]),
    )


def _gefs_uv(raw: pd.DataFrame, target: str, level: str) -> tuple[pd.Series, pd.Series]:
    token = f"g{TARGET_COLS.index(target) + 1}"
    return (
        _numeric(raw, f"gefs_geavg_u{level}_{token}"),
        _numeric(raw, f"gefs_geavg_v{level}_{token}"),
    )


def _add_gefs_derived(
    raw: pd.DataFrame, native: pd.DataFrame, target: str
) -> tuple[pd.DataFrame, dict[str, frozenset[str]]]:
    out = raw.copy(deep=True)
    lineage: dict[str, frozenset[str]] = {}
    vectors = {level: _gefs_uv(raw, target, level) for level in ("10", "925", "850")}
    for level, (u, v) in vectors.items():
        radians = np.radians(_direction_degrees(u, v))
        for component, values in (("sin", np.sin(radians)), ("cos", np.cos(radians))):
            column = f"v9_gefs_direction_{level}_{component}"
            out[column] = pd.Series(values, index=raw.index, dtype="float64")
            lineage[column] = frozenset({"gefs"})
    for high, low in (("925", "10"), ("850", "925"), ("850", "10")):
        shear = _speed(*vectors[high]) - _speed(*vectors[low])
        shear_column = f"v9_gefs_speed_shear_{high}_minus_{low}"
        alignment_column = f"v9_gefs_direction_alignment_{high}_{low}"
        out[shear_column] = shear.astype("float64")
        out[alignment_column] = _alignment(*vectors[high], *vectors[low])
        lineage[shear_column] = frozenset({"gefs"})
        lineage[alignment_column] = frozenset({"gefs"})
    for source in ("gfs", "ldaps"):
        native_u, native_v = _native_uv(native, source)
        derived = _comparison_features(
            f"v9_gefs_{source}_10m",
            *vectors["10"],
            native_u,
            native_v,
            ratio=True,
            cross=False,
        )
        for column, values in derived.items():
            out[column] = values
            lineage[column] = frozenset({"gefs", source})
    kma_u = _numeric(native, "kma_east_wind_component")
    kma_v = _numeric(native, "kma_north_wind_component")
    kma_comparisons = _comparison_features(
        "v9_gefs_kma_10m",
        *vectors["10"],
        kma_u,
        kma_v,
        ratio=False,
        cross=False,
    )
    kma_comparisons.pop("v9_gefs_kma_10m_direction_alignment")
    for column, values in kma_comparisons.items():
        out[column] = values
        lineage[column] = frozenset({"gefs", "kma_safe"})
    return out, lineage


def build_gefs_compact(
    base_bundle: FeatureBundle,
    source_frame: pd.DataFrame,
    target: str,
    manifest: Mapping[str, Any] | Path,
) -> V9FeatureBlock:
    _validate_atomic_native_parity(base_bundle, target)
    payload = _validate_source_manifest(manifest)
    entries = _entries_for(payload, "gefs", target)
    train_raw, test_raw, lineage, joins = _joined_source_projection(
        base_bundle, source_frame, entries, block_id="gefs", target=target
    )
    train, train_lineage = _add_gefs_derived(train_raw, base_bundle.x_train[target], target)
    test, test_lineage = _add_gefs_derived(test_raw, base_bundle.x_test[target], target)
    if train_lineage != test_lineage:
        raise AssertionError("GEFS train/test derived lineage drift")
    lineage.update(train_lineage)
    return _freeze_block(
        train,
        test,
        lineage,
        {
            "block_id": "gefs",
            "target": target,
            "source_manifest_sha256": payload["config_sha256"],
            "joins": joins,
        },
        cap=int(payload["frozen_caps"]["gefs"]),
    )


def _ecmwf_uv(raw: pd.DataFrame, level: str) -> tuple[pd.Series, pd.Series]:
    return (
        _numeric(raw, f"ecmwf_ifs_u{level}_g3"),
        _numeric(raw, f"ecmwf_ifs_v{level}_g3"),
    )


def _gefs_uv_from_augmented(frame: pd.DataFrame, level: str = "10") -> tuple[pd.Series, pd.Series]:
    return _numeric(frame, f"gefs_geavg_u{level}_g3"), _numeric(
        frame, f"gefs_geavg_v{level}_g3"
    )


def _add_ecmwf_derived(
    raw: pd.DataFrame, augmented: pd.DataFrame
) -> tuple[pd.DataFrame, dict[str, frozenset[str]]]:
    out = raw.copy(deep=True)
    lineage: dict[str, frozenset[str]] = {}
    vectors = {level: _ecmwf_uv(raw, level) for level in ("10", "925", "850")}
    for level, (u, v) in vectors.items():
        radians = np.radians(_direction_degrees(u, v))
        for component, values in (("sin", np.sin(radians)), ("cos", np.cos(radians))):
            column = f"v9_ecmwf_direction_{level}_{component}"
            out[column] = pd.Series(values, index=raw.index, dtype="float64")
            lineage[column] = frozenset({"ecmwf_det"})
    for high, low in (("925", "10"), ("850", "925"), ("850", "10")):
        shear_column = f"v9_ecmwf_speed_shear_{high}_minus_{low}"
        alignment_column = f"v9_ecmwf_direction_alignment_{high}_{low}"
        out[shear_column] = (_speed(*vectors[high]) - _speed(*vectors[low])).astype(
            "float64"
        )
        out[alignment_column] = _alignment(*vectors[high], *vectors[low])
        lineage[shear_column] = frozenset({"ecmwf_det"})
        lineage[alignment_column] = frozenset({"ecmwf_det"})
    comparison_vectors = {
        "gfs": _native_uv(augmented, "gfs"),
        "ldaps": _native_uv(augmented, "ldaps"),
        "gefs": _gefs_uv_from_augmented(augmented),
    }
    for source, other_vector in comparison_vectors.items():
        derived = _comparison_features(
            f"v9_ecmwf_{source}_10m",
            *vectors["10"],
            *other_vector,
            ratio=False,
            cross=False,
        )
        for column, values in derived.items():
            out[column] = values
            lineage[column] = frozenset({"ecmwf_det", source})
    return out, lineage


def build_ecmwf_det_compact(
    base_bundle: FeatureBundle,
    source_frame: pd.DataFrame,
    target: str,
    manifest: Mapping[str, Any] | Path,
) -> V9FeatureBlock:
    if target != "kpx_group_3":
        raise ValueError("ECMWF deterministic compact is G3-only (kpx_group_3)")
    _validate_atomic_native_parity(base_bundle, target)
    payload = _validate_source_manifest(manifest)
    entries = _entries_for(payload, "ecmwf_det", target)
    train_raw, test_raw, lineage, joins = _joined_source_projection(
        base_bundle, source_frame, entries, block_id="ecmwf_det", target=target
    )
    train, train_lineage = _add_ecmwf_derived(train_raw, base_bundle.x_train[target])
    test, test_lineage = _add_ecmwf_derived(test_raw, base_bundle.x_test[target])
    if train_lineage != test_lineage:
        raise AssertionError("ECMWF train/test derived lineage drift")
    lineage.update(train_lineage)
    return _freeze_block(
        train,
        test,
        lineage,
        {
            "block_id": "ecmwf_det",
            "target": target,
            "source_manifest_sha256": payload["config_sha256"],
            "joins": joins,
        },
        cap=int(payload["frozen_caps"]["ecmwf_det"]),
    )


def _native_pair(native_frame: Any, target: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    if isinstance(native_frame, FeatureBundle):
        _validate_atomic_native_parity(native_frame, target)
        return native_frame.x_train[target], native_frame.x_test[target]
    if isinstance(native_frame, Mapping):
        train = native_frame.get("train")
        test = native_frame.get("test")
        if isinstance(train, pd.DataFrame) and isinstance(test, pd.DataFrame):
            return train, test
    if isinstance(native_frame, Sequence) and len(native_frame) == 2:
        train, test = native_frame
        if isinstance(train, pd.DataFrame) and isinstance(test, pd.DataFrame):
            return train, test
    raise TypeError("native_frame must provide train and test feature frames")


def _validate_interaction_parity(
    train_native: pd.DataFrame,
    test_native: pd.DataFrame,
    source_blocks: Mapping[str, V9FeatureBlock],
    *,
    target: str,
) -> None:
    if list(train_native.columns) != list(test_native.columns):
        raise ValueError(f"{target} interaction native train/test schema mismatch")
    if train_native.dtypes.astype(str).tolist() != test_native.dtypes.astype(str).tolist():
        raise ValueError(f"{target} interaction native train/test dtype parity mismatch")
    for block_id, block in source_blocks.items():
        if not isinstance(block, V9FeatureBlock):
            raise TypeError(f"interaction source block is invalid: {block_id}")
        if list(block.train.columns) != list(block.test.columns):
            raise ValueError(f"{target}/{block_id} interaction block schema mismatch")
        if block.train.dtypes.astype(str).tolist() != block.test.dtypes.astype(str).tolist():
            raise ValueError(f"{target}/{block_id} interaction block dtype parity mismatch")
        for split, native, external in (
            ("train", train_native, block.train),
            ("test", test_native, block.test),
        ):
            if len(native) != len(external):
                raise ValueError(f"{target}/{block_id} {split} row parity mismatch")
            if not native.index.equals(external.index):
                raise ValueError(
                    f"{target}/{block_id} {split} ordered key/index parity mismatch"
                )


def _interaction_sources(
    native: pd.DataFrame,
    blocks: Mapping[str, V9FeatureBlock],
    target: str,
    split: str,
) -> tuple[dict[str, tuple[pd.Series, pd.Series]], pd.DataFrame]:
    frame_for = lambda block: block.train if split == "train" else block.test
    vectors: dict[str, tuple[pd.Series, pd.Series]] = {
        "gfs": _native_uv(native, "gfs"),
        "ldaps": _native_uv(native, "ldaps"),
    }
    if "kma_compact" not in blocks or "gefs" not in blocks:
        raise ValueError("interaction requires materialized KMA and GEFS source blocks")
    kma = frame_for(blocks["kma_compact"])
    vectors["kma"] = (
        _numeric(kma, "kma_east_wind_component"),
        _numeric(kma, "kma_north_wind_component"),
    )
    gefs = frame_for(blocks["gefs"])
    vectors["gefs"] = _gefs_uv(gefs, target, "10")
    if target == "kpx_group_3":
        if "ecmwf_det" not in blocks:
            raise ValueError("G3 interaction requires materialized ECMWF deterministic block")
        vectors["ecmwf"] = _ecmwf_uv(frame_for(blocks["ecmwf_det"]), "10")
    elif "ecmwf_det" in blocks:
        raise ValueError("ECMWF interaction input is forbidden outside G3")
    return vectors, gefs


def _interaction_frame(
    native: pd.DataFrame,
    blocks: Mapping[str, V9FeatureBlock],
    target: str,
    split: str,
) -> pd.DataFrame:
    vectors, gefs = _interaction_sources(native, blocks, target, split)
    source_names = list(vectors)
    u_frame = pd.concat({name: vectors[name][0] for name in source_names}, axis=1)
    v_frame = pd.concat({name: vectors[name][1] for name in source_names}, axis=1)
    speed_frame = pd.concat(
        {name: _speed(*vectors[name]) for name in source_names}, axis=1
    )
    result: dict[str, pd.Series] = {
        "v9_interaction_speed_min": speed_frame.min(axis=1, skipna=True),
        "v9_interaction_speed_max": speed_frame.max(axis=1, skipna=True),
        "v9_interaction_speed_mean": speed_frame.mean(axis=1, skipna=True),
        "v9_interaction_speed_median": speed_frame.median(axis=1, skipna=True),
        "v9_interaction_speed_range": speed_frame.max(axis=1, skipna=True)
        - speed_frame.min(axis=1, skipna=True),
        "v9_interaction_speed_std": speed_frame.std(axis=1, ddof=0, skipna=True),
        "v9_interaction_u_consensus": u_frame.mean(axis=1, skipna=True),
        "v9_interaction_v_consensus": v_frame.mean(axis=1, skipna=True),
    }
    consensus_u = result["v9_interaction_u_consensus"]
    consensus_v = result["v9_interaction_v_consensus"]
    consensus_speed = result["v9_interaction_speed_mean"]
    consensus_direction = _direction_degrees(consensus_u, consensus_v)
    result["v9_interaction_direction_consensus_sin"] = np.sin(
        np.radians(consensus_direction)
    )
    result["v9_interaction_direction_consensus_cos"] = np.cos(
        np.radians(consensus_direction)
    )
    direction_agreement = pd.Series(0.0, index=native.index, dtype="float64")
    direction_valid_count = pd.Series(0.0, index=native.index, dtype="float64")
    for name in source_names:
        difference = _direction_difference(*vectors[name], consensus_u, consensus_v)
        valid = difference.notna()
        direction_agreement += difference.le(30.0).astype("float64").where(valid, 0.0)
        direction_valid_count += valid.astype("float64")
        result[f"v9_interaction_{name}_distance_to_consensus"] = _speed(
            vectors[name][0] - consensus_u, vectors[name][1] - consensus_v
        )
    result["v9_interaction_direction_agreement_count"] = direction_agreement.mask(
        direction_valid_count.eq(0.0)
    )
    speed_agreement = pd.Series(0.0, index=native.index, dtype="float64")
    vector_agreement = pd.Series(0.0, index=native.index, dtype="float64")
    speed_valid_count = pd.Series(0.0, index=native.index, dtype="float64")
    vector_valid_count = pd.Series(0.0, index=native.index, dtype="float64")
    for left_index, left_name in enumerate(source_names):
        for right_name in source_names[left_index + 1 :]:
            left_u, left_v = vectors[left_name]
            right_u, right_v = vectors[right_name]
            left_speed = _speed(left_u, left_v)
            right_speed = _speed(right_u, right_v)
            speed_valid = left_speed.notna() & right_speed.notna()
            vector_distance = _speed(left_u - right_u, left_v - right_v)
            vector_valid = vector_distance.notna()
            speed_agreement += (left_speed - right_speed).abs().le(
                SPEED_AGREEMENT_THRESHOLD_MPS
            ).astype("float64").where(speed_valid, 0.0)
            vector_agreement += vector_distance.le(
                VECTOR_AGREEMENT_THRESHOLD_MPS
            ).astype("float64").where(vector_valid, 0.0)
            speed_valid_count += speed_valid.astype("float64")
            vector_valid_count += vector_valid.astype("float64")
    result["v9_interaction_speed_agreement_pair_count"] = speed_agreement.mask(
        speed_valid_count.eq(0.0)
    )
    result["v9_interaction_vector_agreement_pair_count"] = vector_agreement.mask(
        vector_valid_count.eq(0.0)
    )
    token = f"g{TARGET_COLS.index(target) + 1}"
    for level in ("925", "850"):
        vertical_speeds = [
            _speed(
                _numeric(gefs, f"gefs_geavg_u{level}_{token}"),
                _numeric(gefs, f"gefs_geavg_v{level}_{token}"),
            )
        ]
        if target == "kpx_group_3":
            ecmwf = (
                blocks["ecmwf_det"].train
                if split == "train"
                else blocks["ecmwf_det"].test
            )
            vertical_speeds.append(_speed(*_ecmwf_uv(ecmwf, level)))
        vertical = pd.concat(vertical_speeds, axis=1)
        result[f"v9_interaction_vertical_{level}_speed_mean"] = vertical.mean(
            axis=1, skipna=True
        )
        if target == "kpx_group_3":
            result[f"v9_interaction_vertical_{level}_speed_range"] = vertical.max(
                axis=1, skipna=True
            ) - vertical.min(axis=1, skipna=True)
    capacity_factor = np.clip(
        (consensus_speed / CAPACITY_FACTOR_RATED_SPEED_MPS) ** 3, 0.0, 1.0
    )
    high_wind = consensus_speed.ge(HIGH_WIND_THRESHOLD_MPS).where(
        consensus_speed.notna()
    )
    result["v9_interaction_nwp_cf_proxy"] = capacity_factor.astype("float64")
    result["v9_interaction_high_wind_proxy"] = high_wind.astype("float64")
    spread_10 = _numeric(gefs, f"gefs_gespr_component_magnitude_10_{token}")
    crosses = {
        "speed_range": result["v9_interaction_speed_range"],
        "speed_std": result["v9_interaction_speed_std"],
        "gefs_spread_10": spread_10,
    }
    for name, values in crosses.items():
        result[f"v9_interaction_cf_x_{name}"] = capacity_factor * values
        result[f"v9_interaction_high_wind_x_{name}"] = high_wind.astype(
            "float64"
        ) * values
    return pd.DataFrame(result, index=native.index).astype("float64")


def build_multisource_interactions(
    native_frame: Any,
    source_blocks: Mapping[str, V9FeatureBlock],
    target: str,
    manifest: Mapping[str, Any] | Path,
) -> V9FeatureBlock:
    payload = _validate_source_manifest(manifest)
    train_native, test_native = _native_pair(native_frame, target)
    _validate_interaction_parity(
        train_native, test_native, source_blocks, target=target
    )
    train = _interaction_frame(train_native, source_blocks, target, "train")
    test = _interaction_frame(test_native, source_blocks, target, "test")
    eligible = {"gfs", "ldaps", "kma_safe", "gefs"}
    if target == "kpx_group_3":
        eligible.add("ecmwf_det")
    lineage = {column: frozenset(eligible) for column in train.columns}
    vertical_lineage = {"gefs"}
    if target == "kpx_group_3":
        vertical_lineage.add("ecmwf_det")
    for column in train.columns:
        if column.startswith("v9_interaction_vertical_"):
            lineage[column] = frozenset(vertical_lineage)
    return _freeze_block(
        train,
        test,
        lineage,
        {
            "block_id": "interaction",
            "target": target,
            "source_manifest_sha256": payload["config_sha256"],
            "capacity_factor_proxy": {
                "kind": "deterministic_nwp_wind_power_curve_proxy",
                "rated_speed_mps": CAPACITY_FACTOR_RATED_SPEED_MPS,
                "uses_predictions": False,
            },
            "speed_agreement_threshold_mps": SPEED_AGREEMENT_THRESHOLD_MPS,
            "vector_agreement_threshold_mps": VECTOR_AGREEMENT_THRESHOLD_MPS,
        },
        cap=int(payload["frozen_caps"]["interaction"]),
    )


def _copy_base_frames(base: BaseFeatureFrames) -> BaseFeatureFrames:
    return BaseFeatureFrames(
        train_df=base.train_df.copy(deep=True),
        test_df=base.test_df.copy(deep=True),
        train_spatial={key: value.copy(deep=True) for key, value in base.train_spatial.items()},
        test_spatial={key: value.copy(deep=True) for key, value in base.test_spatial.items()},
        spatial_metadata=base.spatial_metadata.copy(deep=True),
    )


def _candidate_fields(candidate: V9Candidate | Mapping[str, Any]) -> tuple[str, str, Mapping[str, Sequence[str]]]:
    if isinstance(candidate, V9Candidate):
        return candidate.candidate_id, candidate.run_id, candidate.target_blocks
    if isinstance(candidate, Mapping):
        return (
            str(candidate["candidate_id"]),
            str(candidate["run_id"]),
            candidate["target_blocks"],
        )
    raise TypeError("candidate must be a V9Candidate or candidate mapping")


def _source_for(source_frames: Mapping[str, pd.DataFrame], block_id: str) -> pd.DataFrame:
    for alias in SOURCE_FRAME_ALIASES[block_id]:
        frame = source_frames.get(alias)
        if isinstance(frame, pd.DataFrame):
            return frame
    raise ValueError(f"candidate requires source frame for {block_id}")


def _native_lineage(column: str) -> frozenset[str]:
    lowered = str(column).lower()
    if "gfs_ldaps" in lowered or "disagreement" in lowered:
        return frozenset({"gfs", "ldaps"})
    if lowered.startswith("gfs_") or "_gfs_" in lowered:
        return frozenset({"gfs"})
    if lowered.startswith("ldaps_") or "_ldaps_" in lowered:
        return frozenset({"ldaps"})
    if lowered in {
        "month",
        "day",
        "hour",
        "dayofweek",
        "dayofyear",
        "season",
        "is_weekend",
        "is_winter",
        "is_jan_or_dec",
        "is_daytime_10_19",
        "hour_sin",
        "hour_cos",
        "month_sin",
        "month_cos",
        "doy_sin",
        "doy_cos",
    }:
        return frozenset({"time"})
    return frozenset({"native"})


def _append_block(
    bundle: FeatureBundle, target: str, block: V9FeatureBlock
) -> FeatureBundle:
    for split, native, external in (
        ("train", bundle.x_train[target], block.train),
        ("test", bundle.x_test[target], block.test),
    ):
        if len(native) != len(external):
            raise ValueError(f"{target} {split} block row parity mismatch")
        if not native.index.equals(external.index):
            raise ValueError(f"{target} {split} block index parity mismatch")
    collisions = sorted(
        set(block.train.columns).intersection(bundle.x_train[target].columns)
    )
    if collisions:
        raise ValueError(f"V9 feature collision for {target}: {collisions[:8]}")
    bundle.x_train[target] = pd.concat(
        [bundle.x_train[target], block.train.copy(deep=True)], axis=1
    )
    bundle.x_test[target] = pd.concat(
        [bundle.x_test[target], block.test.copy(deep=True)], axis=1
    )
    bundle.feature_columns[target] = list(bundle.x_train[target].columns)
    return bundle


def build_v9_bundle(
    base_bundle: FeatureBundle,
    candidate: V9Candidate | Mapping[str, Any],
    source_frames: Mapping[str, pd.DataFrame],
    manifest: Mapping[str, Any] | Path,
) -> FeatureBundle:
    payload = _validate_source_manifest(manifest)
    candidate_id, run_id, target_blocks = _candidate_fields(candidate)
    if candidate_id not in CORE_CANDIDATE_IDS or run_id not in CORE_RUN_IDS:
        raise ValueError("Task 3 materializes only frozen C0-C5 candidates")
    if CORE_CANDIDATE_IDS.index(candidate_id) != CORE_RUN_IDS.index(run_id):
        raise ValueError("candidate ID/run ID mismatch")
    if set(target_blocks) != set(TARGET_COLS):
        raise ValueError("candidate target block scope mismatch")
    normalized_target_blocks = {
        target: tuple(map(str, target_blocks[target])) for target in TARGET_COLS
    }
    if normalized_target_blocks != EXPECTED_TARGET_BLOCKS[candidate_id]:
        raise ValueError(f"{candidate_id} frozen target block sequence mismatch")
    working = FeatureBundle(
        base=_copy_base_frames(base_bundle.base),
        x_train={target: base_bundle.x_train[target].copy(deep=True) for target in TARGET_COLS},
        x_test={target: base_bundle.x_test[target].copy(deep=True) for target in TARGET_COLS},
        feature_columns={target: list(base_bundle.x_train[target].columns) for target in TARGET_COLS},
        audit=copy.deepcopy(base_bundle.audit),
    )
    lineage_by_target: dict[str, dict[str, frozenset[str]]] = {}
    membership_by_target: dict[str, dict[str, str]] = {}
    block_counts: dict[str, dict[str, int]] = {}
    for target in TARGET_COLS:
        for split, feature_frame, key_frame in (
            ("train", working.x_train[target], working.base.train_df),
            ("test", working.x_test[target], working.base.test_df),
        ):
            if len(feature_frame) != len(key_frame):
                raise ValueError(f"{target} native {split} row parity mismatch")
            if not feature_frame.index.equals(key_frame.index):
                raise ValueError(f"{target} native {split} index parity mismatch")
        if list(working.x_train[target].columns) != list(working.x_test[target].columns):
            raise ValueError(f"{target} native train/test schema mismatch")
        if working.x_train[target].dtypes.astype(str).tolist() != working.x_test[
            target
        ].dtypes.astype(str).tolist():
            raise ValueError(f"{target} native train/test dtype mismatch")
        lineage_by_target[target] = {
            column: _native_lineage(column) for column in working.x_train[target].columns
        }
        membership_by_target[target] = {
            column: "native" for column in working.x_train[target].columns
        }
        block_counts[target] = {"native": len(working.x_train[target].columns)}
        materialized: dict[str, V9FeatureBlock] = {}
        for block_id in normalized_target_blocks[target]:
            if block_id == "kma_compact":
                block = build_kma_compact(
                    working, _source_for(source_frames, block_id), target, payload
                )
            elif block_id == "gefs":
                block = build_gefs_compact(
                    working, _source_for(source_frames, block_id), target, payload
                )
            elif block_id == "ecmwf_det":
                block = build_ecmwf_det_compact(
                    working, _source_for(source_frames, block_id), target, payload
                )
            elif block_id == "interaction":
                block = build_multisource_interactions(
                    working, materialized, target, payload
                )
            else:
                raise ValueError(f"unsupported or unmaterialized V9 block: {block_id}")
            if tuple(block.train.columns) != tuple(sorted(block.train.columns)):
                raise ValueError(f"{block_id}/{target} block feature order is not lexical")
            materialized[block_id] = block
            working = _append_block(working, target, block)
            lineage_by_target[target].update(block.lineage)
            membership_by_target[target].update(
                {column: block_id for column in block.train.columns}
            )
            block_counts[target][block_id] = len(block.train.columns)
    schema_hashes: dict[str, str] = {}
    for target in TARGET_COLS:
        train = working.x_train[target]
        test = working.x_test[target]
        if list(train.columns) != list(test.columns):
            raise ValueError(f"{candidate_id}/{target} train/test schema mismatch")
        if train.dtypes.astype(str).tolist() != test.dtypes.astype(str).tolist():
            raise ValueError(f"{candidate_id}/{target} train/test dtype mismatch")
        if list(lineage_by_target[target]) != list(train.columns):
            raise ValueError(f"{candidate_id}/{target} lineage order mismatch")
        if list(membership_by_target[target]) != list(train.columns):
            raise ValueError(f"{candidate_id}/{target} block membership order mismatch")
        schema_hashes[target] = feature_schema_hash(train, lineage_by_target[target])
    audit = copy.deepcopy(working.audit)
    audit["v9"] = {
        "candidate_id": candidate_id,
        "run_id": run_id,
        "source_manifest_sha256": payload["config_sha256"],
        "target_blocks": {
            target: list(normalized_target_blocks[target]) for target in TARGET_COLS
        },
        "block_counts": block_counts,
        "block_membership": membership_by_target,
        "lineage": {
            target: {
                column: sorted(tokens)
                for column, tokens in lineage_by_target[target].items()
            }
            for target in TARGET_COLS
        },
        "schema_hashes": schema_hashes,
    }
    return FeatureBundle(
        base=working.base,
        x_train={target: frame.copy(deep=True) for target, frame in working.x_train.items()},
        x_test={target: frame.copy(deep=True) for target, frame in working.x_test.items()},
        feature_columns={target: list(frame.columns) for target, frame in working.x_train.items()},
        audit=audit,
    )


def _candidate_bundle_map(
    bundles: Mapping[str, FeatureBundle]
) -> dict[str, FeatureBundle]:
    by_id: dict[str, FeatureBundle] = {}
    for bundle in bundles.values():
        if not isinstance(bundle, FeatureBundle):
            raise TypeError("final schema bundles must contain FeatureBundle values")
        v9 = bundle.audit.get("v9")
        if not isinstance(v9, Mapping):
            raise ValueError("final schema bundle lacks V9 materialization audit")
        candidate_id = str(v9.get("candidate_id"))
        if candidate_id in by_id:
            raise ValueError(f"duplicate final schema candidate: {candidate_id}")
        by_id[candidate_id] = bundle
    if tuple(sorted(by_id, key=lambda value: int(value[1:]))) != CORE_CANDIDATE_IDS:
        raise ValueError("final schema requires every C0-C5 bundle exactly once")
    return by_id


def _validate_final_bundle_lattice(by_id: Mapping[str, FeatureBundle]) -> None:
    for candidate_id in CORE_CANDIDATE_IDS:
        audit = by_id[candidate_id].audit["v9"]
        observed_blocks = {
            target: tuple(map(str, audit.get("target_blocks", {}).get(target, ())))
            for target in TARGET_COLS
        }
        if observed_blocks != EXPECTED_TARGET_BLOCKS[candidate_id]:
            raise ValueError(
                f"{candidate_id} final schema frozen block sequence mismatch"
            )
    for target in TARGET_COLS:
        c0 = by_id["C0"].feature_columns[target]
        c1 = by_id["C1"].feature_columns[target]
        if c0 != c1:
            raise ValueError(f"C0/C1 native schema mismatch for {target}")
        previous = by_id["C2"].feature_columns[target]
        if previous[: len(c0)] != c0:
            raise ValueError(f"C2 native prefix is not cumulative for {target}")
        for smaller, larger in (("C2", "C3"), ("C3", "C4"), ("C4", "C5")):
            smaller_columns = by_id[smaller].feature_columns[target]
            larger_columns = by_id[larger].feature_columns[target]
            if larger_columns[: len(smaller_columns)] != smaller_columns:
                raise ValueError(
                    f"{smaller}->{larger} schema is not cumulative for {target}"
                )
        if target != "kpx_group_3":
            membership = by_id["C5"].audit["v9"]["block_membership"][target]
            if any(block_id == "ecmwf_det" for block_id in membership.values()):
                raise ValueError(f"ECMWF deterministic is forbidden for {target}")


def _validate_mos_declaration(source_manifest: Mapping[str, Any]) -> None:
    mos = source_manifest.get("deferred_blocks", {}).get("mos", {})
    if mos.get("state") != "NOT_MATERIALIZED" or mos.get("exact_columns") != 6:
        raise ValueError("MOS schema mismatch in source allowlist declaration")
    if tuple(mos.get("contract_columns", ())) != MOS_COLUMNS:
        raise ValueError("MOS schema mismatch in source allowlist declaration")


def _definition_hash(features: Sequence[Mapping[str, Any]]) -> str:
    return canonical_sha256({"features": list(features)})


def _derived_feature_contract() -> dict[str, Any]:
    return {
        "ratio_denominator_floor_mps": RATIO_DENOMINATOR_FLOOR_MPS,
        "speed_ratio_upper_bound": SPEED_RATIO_UPPER_BOUND,
        "direction_difference": {
            "range_degrees": [0.0, 180.0],
            "both_speeds_below_mps": CALM_DIRECTION_THRESHOLD_MPS,
            "suppressed_value": "NaN",
        },
        "agreement_thresholds_mps": {
            "speed": SPEED_AGREEMENT_THRESHOLD_MPS,
            "vector": VECTOR_AGREEMENT_THRESHOLD_MPS,
        },
        "agreement_missing_semantics": {"zero_valid_pairs": "NaN"},
        "gefs_kma_10m_disagreement": [
            "speed_difference",
            "vector_distance",
            "direction_difference",
        ],
        "capacity_factor_proxy": {
            "formula": "clip((source_10m_speed_mean_mps / rated_speed_mps)^3, 0, 1)",
            "rated_speed_mps": CAPACITY_FACTOR_RATED_SPEED_MPS,
            "uses_labels": False,
            "uses_model_predictions": False,
        },
        "high_wind_proxy": {
            "formula": "source_10m_speed_mean_mps >= threshold_mps",
            "threshold_mps": HIGH_WIND_THRESHOLD_MPS,
        },
    }


def _schema_hash_from_materialized(features: Sequence[Mapping[str, Any]]) -> str:
    return schema_canonical_sha256(
        [
            {
                "feature": str(feature["feature"]),
                "dtype": str(feature["dtype"]),
                "source_lineage": list(map(str, feature["source_lineage"])),
            }
            for feature in features
        ]
    )


def _materialize_schema_target(
    payload: Mapping[str, Any],
    candidate: Mapping[str, Any],
    target: str,
) -> tuple[list[dict[str, Any]], tuple[str, ...], frozenset[str]]:
    candidate_id = str(candidate["candidate_id"])
    target_schema = candidate["targets"][target]
    if type(target_schema) is not dict or set(target_schema) != {
        "feature_count",
        "schema_hash",
        "materialized_schema_sha256",
        "segments",
    }:
        raise ValueError(f"final schema target shape mismatch: {candidate_id}/{target}")
    references = target_schema.get("segments")
    if type(references) is not list or not references:
        raise ValueError(f"final schema segments are missing: {candidate_id}/{target}")
    definitions = payload["schema_definitions"]
    materialized: list[dict[str, Any]] = []
    segment_blocks: list[str] = []
    referenced: set[str] = set()
    for reference in references:
        if type(reference) is not dict or tuple(reference) != (
            "definition_id",
            "start_position",
        ):
            raise ValueError("final schema segment reference shape mismatch")
        if type(reference["start_position"]) is not int or reference[
            "start_position"
        ] != len(materialized):
            raise ValueError("final schema segment start position is not cumulative")
        definition_id = str(reference["definition_id"])
        definition = definitions.get(definition_id)
        if not isinstance(definition, Mapping):
            raise ValueError(f"final schema definition is missing: {definition_id}")
        features = definition["features"]
        block_ids = tuple(dict.fromkeys(str(feature["block_id"]) for feature in features))
        if len(block_ids) != 1:
            raise ValueError(f"final schema definition crosses block boundaries: {definition_id}")
        segment_blocks.append(block_ids[0])
        referenced.add(definition_id)
        for feature in features:
            materialized.append(
                {
                    "position": len(materialized),
                    "feature": str(feature["feature"]),
                    "dtype": str(feature["dtype"]),
                    "source_lineage": list(map(str, feature["source_lineage"])),
                    "block_id": str(feature["block_id"]),
                }
            )
    if len(materialized) != target_schema.get("feature_count"):
        raise ValueError(f"final schema reconstructed count mismatch: {candidate_id}/{target}")
    if canonical_sha256({"features": materialized}) != target_schema.get(
        "materialized_schema_sha256"
    ):
        raise ValueError(f"final schema reconstructed hash mismatch: {candidate_id}/{target}")
    if _schema_hash_from_materialized(materialized) != target_schema.get("schema_hash"):
        raise ValueError(f"final schema feature/lineage hash mismatch: {candidate_id}/{target}")
    return materialized, tuple(segment_blocks), frozenset(referenced)


def _validate_final_schema_payload(
    payload: Mapping[str, Any],
) -> dict[str, dict[str, list[dict[str, Any]]]]:
    if set(payload) != {
        "version",
        "manifest_kind",
        "gate_state",
        "source_allowlist_manifest_sha256",
        "candidate_catalog_scope",
        "ordering",
        "storage",
        "derived_feature_contract",
        "schema_definitions",
        "candidates",
        "mos",
        "config_sha256",
    }:
        raise ValueError("final candidate schema header shape mismatch")
    if payload.get("manifest_kind") != "FINAL_CANDIDATE_SCHEMA":
        raise ValueError("final candidate schema manifest kind mismatch")
    if payload.get("config_sha256") != canonical_sha256(payload):
        raise ValueError("final candidate schema self-hash mismatch")
    if payload.get("gate_state") != "PASS":
        raise ValueError("final candidate schema gate is not PASS")
    if payload.get("version") != FINAL_SCHEMA_VERSION:
        raise ValueError("final candidate schema version mismatch")
    if payload.get("source_allowlist_manifest_sha256") != SOURCE_MANIFEST_SHA256:
        raise ValueError("final candidate schema source allowlist hash is not frozen")
    if payload.get("candidate_catalog_scope") != "C0-C5":
        raise ValueError("final candidate schema catalog scope mismatch")
    if payload.get("ordering") != "native_then_catalog_block_then_lexical_feature":
        raise ValueError("final candidate schema ordering contract mismatch")
    if payload.get("storage") != "factorized_exact_schema_segments_v1":
        raise ValueError("final candidate schema storage contract mismatch")
    if payload.get("derived_feature_contract") != _derived_feature_contract():
        raise ValueError("final candidate schema derived feature contract mismatch")
    if payload.get("mos") != {
        "state": "DEFERRED_CONDITIONAL_C6",
        "contract_columns": list(MOS_COLUMNS),
    }:
        raise ValueError("final candidate schema MOS deferred contract mismatch")

    definitions = payload.get("schema_definitions")
    if type(definitions) is not dict or not definitions:
        raise ValueError("final candidate schema lacks factorized definitions")
    for definition_id, definition in definitions.items():
        if type(definition) is not dict or set(definition) != {
            "feature_count",
            "schema_sha256",
            "features",
        }:
            raise ValueError(f"final schema definition shape mismatch: {definition_id}")
        features = definition.get("features")
        if type(features) is not list or not features or len(features) != definition.get(
            "feature_count"
        ):
            raise ValueError(f"final schema definition count mismatch: {definition_id}")
        if definition.get("schema_sha256") != _definition_hash(features):
            raise ValueError(f"final schema definition hash mismatch: {definition_id}")
        names: list[str] = []
        for feature in features:
            if type(feature) is not dict or tuple(feature) != (
                "feature",
                "dtype",
                "source_lineage",
                "block_id",
            ):
                raise ValueError(f"final schema definition feature shape mismatch: {definition_id}")
            if type(feature["source_lineage"]) is not list or not feature[
                "source_lineage"
            ]:
                raise ValueError(f"final schema definition lineage mismatch: {definition_id}")
            names.append(str(feature["feature"]))
        if len(names) != len(set(names)):
            raise ValueError(f"final schema definition has duplicate features: {definition_id}")

    candidates = payload.get("candidates")
    if type(candidates) is not list or len(candidates) != len(CORE_CANDIDATE_IDS):
        raise ValueError("final candidate schema lacks complete C0-C5 entries")
    if any(type(candidate) is not dict for candidate in candidates):
        raise ValueError("final candidate schema candidate shape mismatch")
    if [candidate.get("candidate_id") for candidate in candidates] != list(
        CORE_CANDIDATE_IDS
    ):
        raise ValueError("final candidate schema catalog candidate order mismatch")
    if [candidate.get("run_id") for candidate in candidates] != list(CORE_RUN_IDS):
        raise ValueError("final candidate schema catalog run ID mismatch")

    materialized_by_candidate: dict[str, dict[str, list[dict[str, Any]]]] = {}
    used_definitions: set[str] = set()
    for candidate in candidates:
        candidate_id = str(candidate["candidate_id"])
        if set(candidate) != {"candidate_id", "run_id", "targets"}:
            raise ValueError(f"final schema candidate shape mismatch: {candidate_id}")
        targets = candidate.get("targets")
        if type(targets) is not dict or tuple(targets) != tuple(TARGET_COLS):
            raise ValueError(f"final schema target scope is incomplete: {candidate_id}")
        materialized_by_candidate[candidate_id] = {}
        for target in TARGET_COLS:
            materialized, segment_blocks, referenced = _materialize_schema_target(
                payload, candidate, target
            )
            expected_blocks = ("native", *EXPECTED_TARGET_BLOCKS[candidate_id][target])
            if segment_blocks != expected_blocks:
                raise ValueError(
                    f"final schema reconstructed block sequence mismatch: {candidate_id}/{target}"
                )
            materialized_by_candidate[candidate_id][target] = materialized
            used_definitions.update(referenced)
    if used_definitions != set(definitions):
        raise ValueError("final schema definitions and references are not exact")

    for target in TARGET_COLS:
        if materialized_by_candidate["C0"][target] != materialized_by_candidate["C1"][target]:
            raise ValueError(f"final schema C0/C1 native mismatch: {target}")
        native = materialized_by_candidate["C0"][target]
        if materialized_by_candidate["C2"][target][: len(native)] != native:
            raise ValueError(f"final schema C2 native prefix mismatch: {target}")
        for smaller, larger in (("C2", "C3"), ("C3", "C4"), ("C4", "C5")):
            prefix = materialized_by_candidate[smaller][target]
            if materialized_by_candidate[larger][target][: len(prefix)] != prefix:
                raise ValueError(
                    f"final schema {smaller}->{larger} is not cumulative: {target}"
                )
    return materialized_by_candidate


def materialize_v9_candidate_target_schema(
    final_schema: Mapping[str, Any] | Path,
    candidate_id: str,
    target: str,
) -> list[dict[str, Any]]:
    payload = _manifest_payload(final_schema)
    if candidate_id not in CORE_CANDIDATE_IDS:
        raise ValueError(f"final schema candidate must exist exactly once: {candidate_id}")
    if target not in TARGET_COLS:
        raise ValueError(f"unknown target: {target}")
    validated = _validate_final_schema_payload(payload)
    return copy.deepcopy(validated[str(candidate_id)][target])


def _expected_writer_membership(
    by_id: Mapping[str, FeatureBundle], candidate_id: str, target: str
) -> tuple[dict[str, str], dict[str, int]]:
    native = list(by_id["C0"].feature_columns[target])
    c2 = list(by_id["C2"].feature_columns[target])
    c3 = list(by_id["C3"].feature_columns[target])
    c4 = list(by_id["C4"].feature_columns[target])
    c5 = list(by_id["C5"].feature_columns[target])
    segments = {
        "native": native,
        "kma_compact": c2[len(native) :],
        "gefs": c3[len(c2) :],
        "ecmwf_det": c4[len(c3) :],
        "interaction": c5[len(c4) :],
    }
    expected_columns: list[str] = []
    expected_membership: dict[str, str] = {}
    expected_counts: dict[str, int] = {}
    for block_id in ("native", *EXPECTED_TARGET_BLOCKS[candidate_id][target]):
        block_columns = segments[block_id]
        expected_counts[block_id] = len(block_columns)
        for column in block_columns:
            expected_columns.append(column)
            expected_membership[column] = block_id
    if expected_columns != list(by_id[candidate_id].feature_columns[target]):
        raise ValueError(f"{candidate_id}/{target} block boundary reconstruction mismatch")
    return expected_membership, expected_counts


def write_v9_final_feature_schema(
    bundles: Mapping[str, FeatureBundle],
    source_manifest: Mapping[str, Any] | Path,
    output_path: Path,
) -> dict[str, Any]:
    raw_manifest = _manifest_payload(source_manifest)
    _validate_mos_declaration(raw_manifest)
    manifest = _validate_source_manifest(raw_manifest)
    by_id = _candidate_bundle_map(bundles)
    _validate_final_bundle_lattice(by_id)
    candidate_rows: list[dict[str, Any]] = []
    schema_definitions: dict[str, dict[str, Any]] = {}
    definition_id_by_hash: dict[str, str] = {}
    for candidate_id, expected_run_id in zip(CORE_CANDIDATE_IDS, CORE_RUN_IDS):
        bundle = by_id[candidate_id]
        audit = bundle.audit["v9"]
        if audit.get("run_id") != expected_run_id:
            raise ValueError(f"{candidate_id} final schema run ID mismatch")
        if audit.get("source_manifest_sha256") != SOURCE_MANIFEST_SHA256:
            raise ValueError(f"{candidate_id} source allowlist hash mismatch")
        targets: dict[str, Any] = {}
        for target in TARGET_COLS:
            train = bundle.x_train[target]
            test = bundle.x_test[target]
            expected_columns = bundle.feature_columns[target]
            if list(train.columns) != expected_columns or list(test.columns) != expected_columns:
                raise ValueError(f"{candidate_id}/{target} schema mutation or schema drift")
            if train.dtypes.astype(str).tolist() != test.dtypes.astype(str).tolist():
                raise ValueError(f"{candidate_id}/{target} schema mutation or dtype drift")
            lineage_payload = audit["lineage"][target]
            membership = audit["block_membership"][target]
            if list(lineage_payload) != expected_columns or list(membership) != expected_columns:
                raise ValueError(f"{candidate_id}/{target} schema mutation or audit drift")
            expected_membership, expected_counts = _expected_writer_membership(
                by_id, candidate_id, target
            )
            if dict(membership) != expected_membership:
                raise ValueError(f"{candidate_id}/{target} block membership boundary mismatch")
            if audit.get("block_counts", {}).get(target) != expected_counts:
                raise ValueError(f"{candidate_id}/{target} block count boundary mismatch")
            lineage = {
                column: frozenset(map(str, lineage_payload[column]))
                for column in expected_columns
            }
            actual_hash = feature_schema_hash(train, lineage)
            if actual_hash != audit["schema_hashes"][target]:
                raise ValueError(f"{candidate_id}/{target} schema mutation detected")
            if candidate_id == "C5" and not any(
                membership[column] == "interaction" for column in expected_columns
            ):
                raise ValueError(f"{candidate_id}/{target} interaction is unmaterialized")
            feature_rows = [
                {
                    "position": int(position),
                    "feature": column,
                    "dtype": str(train[column].dtype),
                    "source_lineage": sorted(lineage[column]),
                    "block_id": str(membership[column]),
                }
                for position, column in enumerate(expected_columns)
            ]
            segment_references: list[dict[str, Any]] = []
            for _, grouped_rows in groupby(
                feature_rows, key=lambda row: str(row["block_id"])
            ):
                segment = list(grouped_rows)
                definition_features = [
                    {
                        "feature": row["feature"],
                        "dtype": row["dtype"],
                        "source_lineage": row["source_lineage"],
                        "block_id": row["block_id"],
                    }
                    for row in segment
                ]
                definition_hash = _definition_hash(definition_features)
                definition_id = definition_id_by_hash.get(definition_hash)
                if definition_id is None:
                    definition_id = f"segment_{len(schema_definitions):04d}"
                    definition_id_by_hash[definition_hash] = definition_id
                    schema_definitions[definition_id] = {
                        "feature_count": len(definition_features),
                        "schema_sha256": definition_hash,
                        "features": definition_features,
                    }
                segment_references.append(
                    {
                        "definition_id": definition_id,
                        "start_position": int(segment[0]["position"]),
                    }
                )
            targets[target] = {
                "feature_count": len(feature_rows),
                "schema_hash": actual_hash,
                "materialized_schema_sha256": canonical_sha256(
                    {"features": feature_rows}
                ),
                "segments": segment_references,
            }
        candidate_rows.append(
            {
                "candidate_id": candidate_id,
                "run_id": expected_run_id,
                "targets": targets,
            }
        )
    payload: dict[str, Any] = {
        "version": FINAL_SCHEMA_VERSION,
        "manifest_kind": "FINAL_CANDIDATE_SCHEMA",
        "gate_state": "PASS",
        "source_allowlist_manifest_sha256": SOURCE_MANIFEST_SHA256,
        "candidate_catalog_scope": "C0-C5",
        "ordering": "native_then_catalog_block_then_lexical_feature",
        "storage": "factorized_exact_schema_segments_v1",
        "derived_feature_contract": _derived_feature_contract(),
        "schema_definitions": schema_definitions,
        "candidates": candidate_rows,
        "mos": {
            "state": "DEFERRED_CONDITIONAL_C6",
            "contract_columns": list(MOS_COLUMNS),
        },
    }
    payload["config_sha256"] = canonical_sha256(payload)
    _validate_final_schema_payload(payload)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=False) + "\n"
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=output.parent,
        prefix=f".{output.name}.",
        suffix=".tmp",
        delete=False,
    ) as handle:
        handle.write(encoded)
        temp_path = Path(handle.name)
    try:
        os.replace(temp_path, output)
    finally:
        if temp_path.exists():
            temp_path.unlink()
    return payload


__all__ = [
    "MOS_COLUMNS",
    "V9FeatureBlock",
    "augment_with_mos",
    "build_kma_compact",
    "build_gefs_compact",
    "build_ecmwf_det_compact",
    "build_multisource_interactions",
    "build_v9_bundle",
    "materialize_v9_candidate_target_schema",
    "write_v9_final_feature_schema",
]
