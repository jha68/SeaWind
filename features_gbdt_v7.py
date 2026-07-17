from __future__ import annotations

import argparse
import gc
import hashlib
import io
import json
import os
import tempfile
import threading
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pandas as pd

import external_features_gbdt_v6 as external_v6
from evaluate_source_quality_gbdt_v7 import load_frozen_phase0a_contract
from external_features_gbdt_v6 import (
    build_phase2_feature_block,
    load_contract as load_external_contract,
)
from features_gbdt_v2 import (
    TARGET_COLS,
    aggregate_weather_global_from_prepared,
    aggregate_weather_spatial_from_prepared,
    calendar_features,
    load_raw_data,
    prepare_weather,
)
from validation_gbdt_v3 import canonical_sha256


FORECAST_TIME_COLUMN = "forecast_kst_dtm"
OPEN_METEO_TOKENS = ("open_meteo", "open-meteo", "open meteo", "openmeteo")
ROLE_ALLOWLISTS = {
    "P_gfs_lgb": frozenset({"GFS", "TIME", "STATIC"}),
    "P_ldaps_lgb": frozenset({"LDAPS", "TIME", "STATIC"}),
    "P_gfs_ext_lgb": frozenset({"GFS", "EXTERNAL", "TIME", "STATIC"}),
    "P_ldaps_ext_lgb": frozenset({"LDAPS", "EXTERNAL", "TIME", "STATIC"}),
    "P_ext_only_lgb": frozenset({"EXTERNAL", "TIME", "STATIC"}),
}
ROLE_SOURCES = {
    "P_gfs_lgb": ("GFS",),
    "P_ldaps_lgb": ("LDAPS",),
    "P_gfs_ext_lgb": ("GFS",),
    "P_ldaps_ext_lgb": ("LDAPS",),
    "P_ext_only_lgb": (),
}
EXTERNAL_ROLES = frozenset(
    {"P_gfs_ext_lgb", "P_ldaps_ext_lgb", "P_ext_only_lgb"}
)
SOURCE_BLOCKS = {
    "gefs": ("gefs_mean", "gefs_spread"),
    "kma_safe": ("kma_safe",),
    "ecmwf_det": ("ecmwf_det_g3",),
    "ecmwf_thermo": ("ecmwf_thermo_g3",),
    "ecmwf_enfo": ("ecmwf_enfo_g3",),
}
INDEPENDENCE_FAMILY_BY_SOURCE = {
    "gefs": "NOAA_GFS_FAMILY",
    "kma_safe": "KMA_FAMILY",
    "ecmwf_det": "ECMWF_FAMILY",
    "ecmwf_thermo": "ECMWF_FAMILY",
    "ecmwf_enfo": "ECMWF_FAMILY",
}
MANIFEST_COLUMNS = (
    "role",
    "target",
    "feature",
    "source_lineage",
    "external_source_id",
    "independence_family",
    "dtype",
    "train_missing_rate",
    "test_missing_rate",
    "schema_hash",
)
_EXTERNAL_READ_CACHE_LOCK = threading.RLock()


@dataclass(frozen=True)
class RoleFeatureFrames:
    train: dict[str, pd.DataFrame]
    test: dict[str, pd.DataFrame]
    columns: dict[str, tuple[str, ...]]
    schema_hash: dict[str, str]


@dataclass(frozen=True)
class V7FeatureBundle:
    labels: pd.DataFrame
    sample_keys: pd.DataFrame
    roles: dict[str, RoleFeatureFrames]
    lineage: dict[str, frozenset[str]]
    lineage_manifest: pd.DataFrame


@contextmanager
def _cached_external_source_reads():
    """Reuse each immutable external provider frame during one serial build.

    The V6 block builder owns the safe temporal join but loads the same provider
    CSV once per block. V7 builds are serial; this bounded context replaces only
    that loader under a process lock and restores it even when validation fails.
    """

    with _EXTERNAL_READ_CACHE_LOCK:
        original = external_v6._source_frame
        cache: dict[tuple[int, str], pd.DataFrame] = {}

        def cached(contract: Mapping[str, Any], block_id: str) -> pd.DataFrame:
            source_id = external_v6._source_id(block_id)
            key = (id(contract), source_id)
            if key not in cache:
                cache[key] = original(contract, block_id)
            return cache[key]

        external_v6._source_frame = cached
        try:
            yield
        finally:
            external_v6._source_frame = original


def _reject_open_meteo(value: object, label: str) -> None:
    serialized = str(value).lower()
    if any(token in serialized for token in OPEN_METEO_TOKENS):
        raise ValueError(f"Open-Meteo is forbidden in V7 {label}")


def _normalized_lineage(
    lineage: Mapping[str, Sequence[str] | frozenset[str]],
) -> dict[str, frozenset[str]]:
    normalized: dict[str, frozenset[str]] = {}
    for column, tokens in lineage.items():
        _reject_open_meteo(column, "feature name")
        token_set = frozenset(str(token) for token in tokens)
        if not token_set:
            raise ValueError(f"feature {column} has empty source lineage")
        _reject_open_meteo(token_set, "source lineage")
        normalized[str(column)] = token_set
    return normalized


def validate_role_allowlist(
    columns: Sequence[str],
    lineage: Mapping[str, Sequence[str] | frozenset[str]],
    allowed_lineages: Sequence[str] | frozenset[str],
    eligible_external_sources: set[str] | frozenset[str] | None = None,
) -> None:
    """Validate feature authorization exclusively from explicit lineage metadata."""

    normalized = _normalized_lineage(lineage)
    allowed = {str(token) for token in allowed_lineages}
    eligible = (
        None
        if eligible_external_sources is None
        else {str(source).strip().lower() for source in eligible_external_sources}
    )
    for column in columns:
        if column not in normalized:
            raise ValueError(f"feature {column} lacks source lineage metadata")
        tokens = normalized[column]
        external_tokens = sorted(
            token for token in tokens if token.startswith("EXTERNAL:")
        )
        if "EXTERNAL" in tokens or external_tokens:
            if (
                "EXTERNAL" not in tokens
                or len(external_tokens) != 1
                or tokens != frozenset({"EXTERNAL", external_tokens[0]})
            ):
                raise ValueError(
                    f"feature {column} has ambiguous external lineage; expected "
                    "EXTERNAL plus exactly one EXTERNAL:<source_id>"
                )
            if eligible is None:
                raise ValueError(
                    f"feature {column} external lineage lacks frozen target eligibility"
                )
        unauthorized: list[str] = []
        for token in tokens:
            if token.startswith("EXTERNAL:"):
                source_id = token.split(":", 1)[1].strip().lower()
                if "EXTERNAL" not in allowed:
                    unauthorized.append(token)
                elif eligible is not None and source_id not in eligible:
                    raise ValueError(
                        f"feature {column} uses a non-eligible external source: {source_id}"
                    )
            elif token not in allowed:
                unauthorized.append(token)
        if unauthorized:
            raise ValueError(
                f"feature {column} violates source lineage allowlist: {sorted(unauthorized)}"
            )


def feature_schema_hash(
    frame: pd.DataFrame,
    lineage: Mapping[str, Sequence[str] | frozenset[str]],
) -> str:
    normalized = _normalized_lineage(lineage)
    missing = [column for column in frame.columns if column not in normalized]
    if missing:
        raise ValueError("schema columns lack source lineage: " + ", ".join(missing))
    dtypes = frame.dtypes.astype(str).to_dict()
    payload = [
        {
            "feature": str(column),
            "dtype": dtypes[column],
            "source_lineage": sorted(normalized[column]),
        }
        for column in frame.columns
    ]
    return canonical_sha256(payload)


def _validate_target(target: str) -> str:
    target = str(target)
    if target not in TARGET_COLS:
        raise ValueError(f"Unknown target: {target}")
    return target


def _source_frame_from_prepared(
    prepared: pd.DataFrame,
    source: str,
    turbine_info: pd.DataFrame,
    target: str,
) -> pd.DataFrame:
    source = str(source).upper()
    target = _validate_target(target)
    if source not in {"GFS", "LDAPS"}:
        raise ValueError(f"Unknown source: {source}")
    prefix = source.lower()
    global_frame = aggregate_weather_global_from_prepared(prepared, prefix)
    spatial_frame, _ = aggregate_weather_spatial_from_prepared(
        prepared,
        source,
        prefix,
        target,
        turbine_info,
    )
    if global_frame[FORECAST_TIME_COLUMN].duplicated().any() or spatial_frame[
        FORECAST_TIME_COLUMN
    ].duplicated().any():
        raise ValueError(f"{source}/{target} source aggregation produced duplicate keys")
    frame = global_frame.merge(
        spatial_frame,
        on=FORECAST_TIME_COLUMN,
        how="outer",
        sort=True,
        validate="one_to_one",
    ).sort_values(FORECAST_TIME_COLUMN, kind="stable")
    if frame.columns.duplicated().any():
        raise ValueError(f"{source}/{target} source frame has duplicate columns")
    lineage = {
        column: frozenset({"TIME"})
        if column == FORECAST_TIME_COLUMN
        else frozenset({source})
        for column in frame.columns
    }
    frame = frame.reset_index(drop=True)
    frame.attrs["lineage"] = lineage
    return frame


def build_source_frame(
    raw_source: pd.DataFrame,
    source: str,
    turbine_info: pd.DataFrame,
    target: str,
) -> pd.DataFrame:
    """Build one target frame from exactly one raw NWP source."""

    _reject_open_meteo(source, "source")
    source = str(source).upper()
    if source not in {"GFS", "LDAPS"}:
        raise ValueError(f"Unknown source: {source}")
    required = {
        FORECAST_TIME_COLUMN,
        "data_available_kst_dtm",
        "grid_id",
        "latitude",
        "longitude",
    }
    missing = required.difference(raw_source.columns)
    if missing:
        raise ValueError("raw source is missing columns: " + ", ".join(sorted(missing)))
    _reject_open_meteo(list(raw_source.columns), "raw source columns")
    prepared = prepare_weather(raw_source, source.lower(), interpolate=False)
    return _source_frame_from_prepared(prepared, source, turbine_info, target)


def _selection_for_target(contract: Mapping[str, Any], target: str) -> pd.DataFrame:
    selection = contract.get("source_selection")
    if not isinstance(selection, pd.DataFrame):
        raise ValueError("external contract lacks source_selection DataFrame")
    required = {
        "target",
        "source_id",
        "independence_family",
        "eligible_for_fallback",
    }
    missing = required.difference(selection.columns)
    if missing:
        raise ValueError(
            "source selection is missing columns: " + ", ".join(sorted(missing))
        )
    _reject_open_meteo(selection.astype(str).to_dict("records"), "source selection")
    rows = selection.loc[
        selection["target"].astype(str).eq(target)
        & selection["eligible_for_fallback"].eq(True)
    ].copy()
    rows["source_id"] = rows["source_id"].astype(str).str.strip().str.lower()
    for row in rows.itertuples(index=False):
        source_id = str(row.source_id)
        expected_family = INDEPENDENCE_FAMILY_BY_SOURCE.get(source_id)
        if expected_family is None:
            raise ValueError(f"eligible external source is unknown: {source_id}")
        if str(row.independence_family) != expected_family:
            raise ValueError(
                f"{target}/{source_id} independence family does not match frozen metadata"
            )
    if rows["source_id"].astype(str).str.lower().duplicated().any():
        raise ValueError(f"{target} source selection contains duplicate source IDs")
    return rows.sort_values("source_id", kind="stable").reset_index(drop=True)


def _normalized_forecast_keys(frame: pd.DataFrame, label: str) -> pd.Series:
    if FORECAST_TIME_COLUMN not in frame:
        raise ValueError(f"{label} frame lacks forecast_kst_dtm")
    try:
        keys = pd.to_datetime(frame[FORECAST_TIME_COLUMN], errors="raise")
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} frame has invalid forecast keys") from exc
    keys = keys.reset_index(drop=True)
    if keys.isna().any() or keys.duplicated().any():
        raise ValueError(f"{label} frame contains duplicate or null forecast keys")
    return keys


def _require_exact_ordered_keys(
    reference: pd.DataFrame,
    candidate: pd.DataFrame,
    label: str,
) -> None:
    expected = _normalized_forecast_keys(reference, "reference")
    actual = _normalized_forecast_keys(candidate, label)
    if len(actual) != len(expected) or not actual.equals(expected):
        raise ValueError(f"{label} must have exact ordered forecast keys")


def build_external_frame(
    contract: Mapping[str, Any],
    target: str,
) -> tuple[pd.DataFrame, dict[str, frozenset[str]]]:
    """Materialize eligible external blocks and preserve source/family provenance."""

    target = _validate_target(target)
    _reject_open_meteo({key: value for key, value in contract.items() if key != "base_bundle"}, "contract")
    selection = _selection_for_target(contract, target)
    if target != "kpx_group_3":
        selection = selection.loc[
            ~selection["independence_family"].astype(str).eq("ECMWF_FAMILY")
        ].reset_index(drop=True)
    base_bundle = contract.get("base_bundle")
    if base_bundle is None:
        raise ValueError("external contract lacks base_bundle")
    train_keys = contract.get("train_keys")
    test_keys = contract.get("test_keys")
    if not isinstance(train_keys, pd.DataFrame) or not isinstance(test_keys, pd.DataFrame):
        raise ValueError("external contract lacks train/test key frames")
    for label, keys in (("train", train_keys), ("test", test_keys)):
        if list(keys.columns) != [FORECAST_TIME_COLUMN]:
            raise ValueError(f"{label} external keys must contain only forecast_kst_dtm")
        if keys[FORECAST_TIME_COLUMN].duplicated().any():
            raise ValueError(f"{label} external keys contain duplicates")
    base = getattr(base_bundle, "base", None)
    if base is None:
        raise ValueError("external base bundle lacks base key frames")
    for label, declared, base_keys in (
        ("train", train_keys, getattr(base, "train_df", None)),
        ("test", test_keys, getattr(base, "test_df", None)),
    ):
        if not isinstance(base_keys, pd.DataFrame):
            raise ValueError(f"external base bundle lacks {label} key frame")
        try:
            _require_exact_ordered_keys(declared, base_keys, f"{label} base bundle")
        except ValueError as exc:
            raise ValueError(
                f"{label} base bundle exact ordered forecast keys mismatch"
            ) from exc

    train = train_keys.copy().reset_index(drop=True)
    test = test_keys.copy().reset_index(drop=True)
    lineage: dict[str, frozenset[str]] = {
        FORECAST_TIME_COLUMN: frozenset({"TIME"})
    }
    metadata: list[dict[str, str]] = []
    for row in selection.itertuples(index=False):
        source_id = str(row.source_id).strip().lower()
        family = str(row.independence_family)
        _reject_open_meteo(source_id, "external source")
        block_ids = SOURCE_BLOCKS.get(source_id)
        if block_ids is None:
            raise ValueError(f"eligible external source has no V7 block mapping: {source_id}")
        for block_id in block_ids:
            block = build_phase2_feature_block(base_bundle, block_id, target, contract)
            block_train = block.train.reset_index(drop=True)
            block_test = block.test.reset_index(drop=True)
            if len(block_train) != len(train) or len(block_test) != len(test):
                raise ValueError(f"{source_id}/{block_id} external row count mismatch")
            if list(block_train.columns) != list(block_test.columns):
                raise ValueError(f"{source_id}/{block_id} external schema mismatch")
            for column in block_train.columns:
                output_column = f"v7_ext_{source_id}__{block_id}__{column}"
                if output_column in train:
                    raise ValueError(f"duplicate external feature: {output_column}")
                train[output_column] = block_train[column].to_numpy()
                test[output_column] = block_test[column].to_numpy()
                lineage[output_column] = frozenset(
                    {"EXTERNAL", f"EXTERNAL:{source_id}"}
                )
            metadata.append(
                {
                    "target": target,
                    "source_id": source_id,
                    "independence_family": family,
                    "block_id": block_id,
                }
            )
    train.insert(0, "split", "train")
    test.insert(0, "split", "test")
    frame = pd.concat([train, test], ignore_index=True)
    frame.attrs["lineage"] = lineage
    frame.attrs["external_metadata"] = metadata
    frame.attrs["eligible_external_sources"] = frozenset(
        selection["source_id"].astype(str).str.lower()
    )
    return frame, lineage


def _frame_lineage(frame: pd.DataFrame, label: str) -> dict[str, frozenset[str]]:
    lineage = frame.attrs.get("lineage")
    if not isinstance(lineage, Mapping):
        raise ValueError(f"{label} frame lacks source lineage metadata")
    return _normalized_lineage(lineage)


def _merge_feature_block(
    base: pd.DataFrame,
    block: pd.DataFrame,
    label: str,
) -> pd.DataFrame:
    _require_exact_ordered_keys(base, block, label)
    feature_columns = [column for column in block if column != FORECAST_TIME_COLUMN]
    collisions = sorted(set(feature_columns).intersection(base.columns))
    if collisions:
        raise ValueError(f"{label} feature collision: {collisions}")
    return pd.concat(
        [
            base.reset_index(drop=True),
            block.drop(columns=FORECAST_TIME_COLUMN).reset_index(drop=True),
        ],
        axis=1,
    )


def combine_role_frames(
    role: str,
    target: str,
    source_frames: Mapping[str, pd.DataFrame],
    external_frame: pd.DataFrame | None,
    calendar: pd.DataFrame,
    static: pd.DataFrame | None,
) -> pd.DataFrame:
    """Combine only the frames authorized for one role and validate lineage."""

    target = _validate_target(target)
    if role not in ROLE_ALLOWLISTS:
        raise ValueError(f"Unknown V7 role: {role}")
    if FORECAST_TIME_COLUMN not in calendar:
        raise ValueError("calendar frame lacks forecast_kst_dtm")
    if calendar[FORECAST_TIME_COLUMN].duplicated().any():
        raise ValueError("calendar frame contains duplicate forecast keys")
    calendar_lineage = _frame_lineage(calendar, "calendar")
    combined = calendar.copy()
    lineage = dict(calendar_lineage)

    for source in ROLE_SOURCES[role]:
        frame = source_frames.get(source)
        if frame is None:
            raise ValueError(f"{role}/{target} lacks required {source} source frame")
        source_lineage = _frame_lineage(frame, source)
        combined = _merge_feature_block(combined, frame, source)
        for column, tokens in source_lineage.items():
            if column != FORECAST_TIME_COLUMN:
                lineage[column] = tokens

    if role in EXTERNAL_ROLES:
        if external_frame is None:
            raise ValueError(f"{role}/{target} lacks external frame")
        external_lineage = _frame_lineage(external_frame, "external")
        combined = _merge_feature_block(combined, external_frame, "external")
        for column, tokens in external_lineage.items():
            if column != FORECAST_TIME_COLUMN:
                lineage[column] = tokens

    if static is not None:
        static_lineage = _frame_lineage(static, "static")
        combined = _merge_feature_block(combined, static, "static")
        for column, tokens in static_lineage.items():
            if column != FORECAST_TIME_COLUMN:
                lineage[column] = tokens

    feature_frame = combined.drop(columns=FORECAST_TIME_COLUMN)
    feature_lineage = {column: lineage[column] for column in feature_frame.columns}
    external_sources = {
        token.split(":", 1)[1]
        for tokens in feature_lineage.values()
        for token in tokens
        if token.startswith("EXTERNAL:")
    }
    if target != "kpx_group_3" and any(
        source.startswith("ecmwf") for source in external_sources
    ):
        raise ValueError("ECMWF external features are restricted to kpx_group_3")
    frozen_external_sources: frozenset[str] | None = None
    if role in EXTERNAL_ROLES:
        raw_eligible = external_frame.attrs.get("eligible_external_sources")
        if raw_eligible is None:
            raise ValueError(
                f"{role}/{target} external frame lacks frozen eligible external sources"
            )
        frozen_external_sources = frozenset(
            str(source).strip().lower() for source in raw_eligible
        )
    validate_role_allowlist(
        list(feature_frame.columns),
        feature_lineage,
        ROLE_ALLOWLISTS[role],
        eligible_external_sources=frozen_external_sources,
    )
    feature_frame.attrs["lineage"] = feature_lineage
    if external_frame is not None:
        feature_frame.attrs["external_metadata"] = external_frame.attrs.get(
            "external_metadata", []
        )
        feature_frame.attrs["eligible_external_sources"] = frozen_external_sources
    return feature_frame


def _calendar_frame(timestamps: pd.Series) -> pd.DataFrame:
    values = pd.to_datetime(timestamps).reset_index(drop=True)
    frame = calendar_features(values)
    frame.insert(0, FORECAST_TIME_COLUMN, values)
    frame.attrs["lineage"] = {
        column: frozenset({"TIME"}) for column in frame.columns
    }
    return frame


def _merge_global_lineage(
    destination: dict[str, frozenset[str]],
    source: Mapping[str, frozenset[str]],
) -> None:
    for column, tokens in source.items():
        existing = destination.get(column)
        if existing is not None and existing != tokens:
            raise ValueError(
                f"ambiguous source lineage for feature {column}: {existing} vs {tokens}"
            )
        destination[column] = tokens


def _trusted_external_provenance(
    tokens: Sequence[str] | frozenset[str],
) -> tuple[str, str]:
    token_set = frozenset(str(token) for token in tokens)
    external_tokens = sorted(
        token for token in token_set if token.startswith("EXTERNAL:")
    )
    if "EXTERNAL" not in token_set and not external_tokens:
        return "", ""
    if (
        "EXTERNAL" not in token_set
        or len(external_tokens) != 1
        or token_set != frozenset({"EXTERNAL", external_tokens[0]})
    ):
        raise ValueError("ambiguous external provenance lineage")
    source_id = external_tokens[0].split(":", 1)[1].strip().lower()
    family = INDEPENDENCE_FAMILY_BY_SOURCE.get(source_id)
    if family is None:
        raise ValueError(f"unknown external provenance source: {source_id}")
    return source_id, family


def build_lineage_manifest(
    roles: Mapping[str, RoleFeatureFrames],
    lineage: Mapping[str, frozenset[str]],
    external_metadata: Mapping[str, Mapping[str, str]],
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    normalized = _normalized_lineage(lineage)
    for role in sorted(roles):
        role_frames = roles[role]
        for target in sorted(role_frames.train):
            train = role_frames.train[target]
            test = role_frames.test.get(target)
            if test is None:
                raise ValueError(f"{role}/{target} lacks test features")
            columns = tuple(train.columns)
            if columns != tuple(test.columns) or columns != role_frames.columns.get(target):
                raise ValueError(f"{role}/{target} train/test schema order mismatch")
            dtype_mismatch = [
                column
                for column in columns
                if str(train.dtypes[column]) != str(test.dtypes[column])
            ]
            if dtype_mismatch:
                raise ValueError(
                    f"{role}/{target} train/test dtype mismatch: {dtype_mismatch}"
                )
            schema_hash = feature_schema_hash(train, normalized)
            if role_frames.schema_hash.get(target) != schema_hash:
                raise ValueError(f"{role}/{target} schema hash mismatch")
            train_missing = train.isna().mean()
            test_missing = test.isna().mean()
            train_dtypes = train.dtypes.astype(str)
            for column in columns:
                metadata = external_metadata.get(column, {})
                source_id, family = _trusted_external_provenance(
                    normalized[column]
                )
                if source_id:
                    if (
                        str(metadata.get("source_id", "")).strip().lower()
                        != source_id
                        or str(metadata.get("independence_family", "")) != family
                    ):
                        raise ValueError(
                            f"{role}/{target}/{column} external provenance does not "
                            "match frozen metadata"
                        )
                elif metadata:
                    raise ValueError(
                        f"{role}/{target}/{column} has external metadata without lineage"
                    )
                rows.append(
                    {
                        "role": role,
                        "target": target,
                        "feature": column,
                        "source_lineage": "|".join(sorted(normalized[column])),
                        "external_source_id": source_id,
                        "independence_family": family,
                        "dtype": str(train_dtypes[column]),
                        "train_missing_rate": float(train_missing[column]),
                        "test_missing_rate": float(test_missing[column]),
                        "schema_hash": schema_hash,
                    }
                )
    return pd.DataFrame(rows, columns=MANIFEST_COLUMNS).sort_values(
        ["role", "target", "feature"], kind="stable"
    ).reset_index(drop=True)


def _external_feature_metadata(frame: pd.DataFrame) -> dict[str, dict[str, str]]:
    result: dict[str, dict[str, str]] = {}
    for row in frame.attrs.get("external_metadata", []):
        source_id = str(row["source_id"])
        block_id = str(row["block_id"])
        prefix = f"v7_ext_{source_id}__{block_id}__"
        for column in frame.columns:
            if column.startswith(prefix):
                result[column] = {
                    "source_id": source_id,
                    "independence_family": str(row["independence_family"]),
                }
    return result


def _load_prepared_v7_inputs(data_dir: Path):
    raw = load_raw_data(data_dir)
    labels = raw.train_labels.copy()
    sample = raw.sample_submission.copy()
    turbine_info = raw.turbine_info.copy()
    raw_frames = {
        ("train", "GFS"): raw.gfs_train,
        ("train", "LDAPS"): raw.ldaps_train,
        ("test", "GFS"): raw.gfs_test,
        ("test", "LDAPS"): raw.ldaps_test,
    }
    del raw
    prepared: dict[tuple[str, str], pd.DataFrame] = {}
    for key in (
        ("train", "GFS"),
        ("train", "LDAPS"),
        ("test", "GFS"),
        ("test", "LDAPS"),
    ):
        frame = raw_frames.pop(key)
        prepared[key] = prepare_weather(frame, key[1].lower(), interpolate=False)
        del frame
    gc.collect()
    return labels, sample, turbine_info, prepared


def _lightweight_external_bundle(
    train_keys: pd.DataFrame,
    test_keys: pd.DataFrame,
):
    """Provide only the keys/aligned empty frames used by safe V6 blocks."""

    empty_train = {
        target: pd.DataFrame(index=pd.RangeIndex(len(train_keys)))
        for target in TARGET_COLS
    }
    empty_test = {
        target: pd.DataFrame(index=pd.RangeIndex(len(test_keys)))
        for target in TARGET_COLS
    }
    return SimpleNamespace(
        base=SimpleNamespace(
            train_df=train_keys.copy(),
            test_df=test_keys.copy(),
        ),
        x_train=empty_train,
        x_test=empty_test,
    )


def _split_external_frame(
    frame: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    train = frame.loc[frame["split"].eq("train")].drop(
        columns="split"
    ).reset_index(drop=True)
    test = frame.loc[frame["split"].eq("test")].drop(
        columns="split"
    ).reset_index(drop=True)
    for split_frame in (train, test):
        split_frame.attrs["lineage"] = frame.attrs["lineage"]
        split_frame.attrs["external_metadata"] = frame.attrs[
            "external_metadata"
        ]
        split_frame.attrs["eligible_external_sources"] = frame.attrs[
            "eligible_external_sources"
        ]
    return train, test


def _validate_role_pair(
    role: str,
    target: str,
    train_frame: pd.DataFrame,
    test_frame: pd.DataFrame,
) -> tuple[dict[str, frozenset[str]], str]:
    if list(train_frame.columns) != list(test_frame.columns):
        raise ValueError(f"{role}/{target} train/test schema order mismatch")
    dtype_mismatch = [
        column
        for column in train_frame
        if str(train_frame.dtypes[column]) != str(test_frame.dtypes[column])
    ]
    if dtype_mismatch:
        raise ValueError(
            f"{role}/{target} train/test dtype mismatch: {dtype_mismatch}"
        )
    role_lineage = train_frame.attrs["lineage"]
    if role_lineage != test_frame.attrs["lineage"]:
        raise ValueError(f"{role}/{target} train/test lineage mismatch")
    return role_lineage, feature_schema_hash(train_frame, role_lineage)


def build_v7_feature_bundle(
    data_dir: Path,
    external_contract: Mapping[str, Any],
    source_selection: pd.DataFrame,
) -> V7FeatureBundle:
    """Build every source-pure train/test role and its deterministic lineage manifest."""

    data_dir = Path(data_dir)
    _reject_open_meteo(data_dir, "data path")
    labels, sample, turbine_info, prepared = _load_prepared_v7_inputs(data_dir)
    train_keys = labels.loc[:, [FORECAST_TIME_COLUMN]].reset_index(drop=True)
    test_keys = sample.loc[:, [FORECAST_TIME_COLUMN]].reset_index(drop=True)
    base_bundle = _lightweight_external_bundle(train_keys, test_keys)
    train_calendar = _calendar_frame(train_keys[FORECAST_TIME_COLUMN])
    test_calendar = _calendar_frame(test_keys[FORECAST_TIME_COLUMN])
    source_frames: dict[tuple[str, str, str], pd.DataFrame] = {}
    for split in ("train", "test"):
        for source in ("GFS", "LDAPS"):
            for target in TARGET_COLS:
                source_frames[(split, source, target)] = _source_frame_from_prepared(
                    prepared[(split, source)], source, turbine_info, target
                )

    context = dict(external_contract)
    context.update(
        {
            "source_selection": source_selection.copy(),
            "base_bundle": base_bundle,
            "train_keys": train_keys,
            "test_keys": test_keys,
        }
    )
    with _cached_external_source_reads():
        external_by_target = {
            target: build_external_frame(context, target) for target in TARGET_COLS
        }
    roles: dict[str, RoleFeatureFrames] = {}
    global_lineage: dict[str, frozenset[str]] = {}
    external_metadata: dict[str, dict[str, str]] = {}
    for role in ROLE_ALLOWLISTS:
        role_train: dict[str, pd.DataFrame] = {}
        role_test: dict[str, pd.DataFrame] = {}
        columns: dict[str, tuple[str, ...]] = {}
        hashes: dict[str, str] = {}
        for target in TARGET_COLS:
            external_frame, _ = external_by_target[target]
            train_external, test_external = _split_external_frame(external_frame)
            train_sources = {
                source: source_frames[("train", source, target)]
                for source in ("GFS", "LDAPS")
            }
            test_sources = {
                source: source_frames[("test", source, target)]
                for source in ("GFS", "LDAPS")
            }
            train_frame = combine_role_frames(
                role,
                target,
                train_sources,
                train_external if role in EXTERNAL_ROLES else None,
                train_calendar,
                None,
            )
            test_frame = combine_role_frames(
                role,
                target,
                test_sources,
                test_external if role in EXTERNAL_ROLES else None,
                test_calendar,
                None,
            )
            role_lineage, schema_hash = _validate_role_pair(
                role, target, train_frame, test_frame
            )
            _merge_global_lineage(global_lineage, role_lineage)
            role_train[target] = train_frame
            role_test[target] = test_frame
            columns[target] = tuple(train_frame.columns)
            hashes[target] = schema_hash
            train_frame.attrs.clear()
            test_frame.attrs.clear()
            external_metadata.update(_external_feature_metadata(external_frame))
        roles[role] = RoleFeatureFrames(
            train=role_train,
            test=role_test,
            columns=columns,
            schema_hash=hashes,
        )
    manifest = build_lineage_manifest(roles, global_lineage, external_metadata)
    sample_key_columns = [
        column
        for column in ("forecast_id", FORECAST_TIME_COLUMN)
        if column in sample.columns
    ]
    if FORECAST_TIME_COLUMN not in sample_key_columns:
        raise ValueError("sample submission lacks forecast_kst_dtm")
    return V7FeatureBundle(
        labels=labels,
        sample_keys=sample.loc[:, sample_key_columns].copy(),
        roles=roles,
        lineage=global_lineage,
        lineage_manifest=manifest,
    )


def build_v7_feature_manifest_only(
    data_dir: Path,
    external_contract: Mapping[str, Any],
    source_selection: pd.DataFrame,
) -> pd.DataFrame:
    """Validate and emit lineage rows one target/role at a time.

    Unlike the full Task-5 API, this validate-only path never retains the 15
    role matrices concurrently and never constructs the legacy all-source
    feature bundle.
    """

    data_dir = Path(data_dir)
    _reject_open_meteo(data_dir, "data path")
    labels, sample, turbine_info, prepared = _load_prepared_v7_inputs(data_dir)
    train_keys = labels.loc[:, [FORECAST_TIME_COLUMN]].reset_index(drop=True)
    test_keys = sample.loc[:, [FORECAST_TIME_COLUMN]].reset_index(drop=True)
    train_calendar = _calendar_frame(train_keys[FORECAST_TIME_COLUMN])
    test_calendar = _calendar_frame(test_keys[FORECAST_TIME_COLUMN])
    context = dict(external_contract)
    context.update(
        {
            "source_selection": source_selection.copy(),
            "base_bundle": _lightweight_external_bundle(train_keys, test_keys),
            "train_keys": train_keys,
            "test_keys": test_keys,
        }
    )
    manifest_parts: list[pd.DataFrame] = []
    with _cached_external_source_reads():
        for target in TARGET_COLS:
            train_sources = {
                source: _source_frame_from_prepared(
                    prepared[("train", source)], source, turbine_info, target
                )
                for source in ("GFS", "LDAPS")
            }
            test_sources = {
                source: _source_frame_from_prepared(
                    prepared[("test", source)], source, turbine_info, target
                )
                for source in ("GFS", "LDAPS")
            }
            external_frame, _ = build_external_frame(context, target)
            train_external, test_external = _split_external_frame(external_frame)
            metadata = _external_feature_metadata(external_frame)
            for role in ROLE_ALLOWLISTS:
                train_frame = combine_role_frames(
                    role,
                    target,
                    train_sources,
                    train_external if role in EXTERNAL_ROLES else None,
                    train_calendar,
                    None,
                )
                test_frame = combine_role_frames(
                    role,
                    target,
                    test_sources,
                    test_external if role in EXTERNAL_ROLES else None,
                    test_calendar,
                    None,
                )
                role_lineage, schema_hash = _validate_role_pair(
                    role, target, train_frame, test_frame
                )
                role_frames = RoleFeatureFrames(
                    train={target: train_frame},
                    test={target: test_frame},
                    columns={target: tuple(train_frame.columns)},
                    schema_hash={target: schema_hash},
                )
                manifest_parts.append(
                    build_lineage_manifest(
                        {role: role_frames}, role_lineage, metadata
                    )
                )
                del role_frames, train_frame, test_frame
            del train_sources, test_sources, external_frame
            del train_external, test_external
            gc.collect()
    manifest = pd.concat(manifest_parts, ignore_index=True)
    return manifest.loc[:, MANIFEST_COLUMNS].sort_values(
        ["role", "target", "feature"], kind="stable"
    ).reset_index(drop=True)


def _manifest_bytes(manifest: pd.DataFrame) -> bytes:
    missing = set(MANIFEST_COLUMNS).difference(manifest.columns)
    if missing:
        raise ValueError("lineage manifest is missing columns: " + ", ".join(sorted(missing)))
    canonical = manifest.loc[:, MANIFEST_COLUMNS].copy()
    _reject_open_meteo(canonical.astype(str).to_dict("records"), "lineage manifest")
    if canonical[["role", "target", "feature"]].isna().any().any():
        raise ValueError("lineage manifest contains null identity fields")
    if canonical.duplicated(["role", "target", "feature"]).any():
        raise ValueError("lineage manifest contains duplicate feature rows")
    numeric = ["train_missing_rate", "test_missing_rate"]
    for column in numeric:
        values = pd.to_numeric(canonical[column], errors="coerce")
        if values.isna().any() or (~values.between(0.0, 1.0)).any():
            raise ValueError(f"lineage manifest has invalid {column}")
        canonical[column] = values
    canonical = canonical.sort_values(
        ["role", "target", "feature"], kind="stable"
    ).reset_index(drop=True)
    return canonical.to_csv(index=False, lineterminator="\n").encode("utf-8")


def _validate_manifest_reconciliation(bundle: V7FeatureBundle) -> None:
    manifest = bundle.lineage_manifest
    missing = set(MANIFEST_COLUMNS).difference(manifest.columns)
    if missing:
        raise ValueError("lineage manifest is missing columns: " + ", ".join(sorted(missing)))
    indexed = manifest.set_index(["role", "target", "feature"])
    if not indexed.index.is_unique:
        raise ValueError("lineage manifest contains duplicate feature identities")
    expected_keys: set[tuple[str, str, str]] = set()
    for role, role_frames in bundle.roles.items():
        for target, train in role_frames.train.items():
            test = role_frames.test.get(target)
            if test is None or tuple(train.columns) != tuple(test.columns):
                raise ValueError(f"{role}/{target} manifest reconciliation schema mismatch")
            schema_hash = feature_schema_hash(train, bundle.lineage)
            if role_frames.schema_hash.get(target) != schema_hash:
                raise ValueError(f"{role}/{target} manifest failed to reconcile schema hash")
            train_missing = train.isna().mean()
            test_missing = test.isna().mean()
            train_dtypes = train.dtypes.astype(str)
            for column in train.columns:
                key = (role, target, column)
                expected_keys.add(key)
                if key not in indexed.index:
                    raise ValueError(f"manifest reconciliation is missing {key}")
                row = indexed.loc[key]
                expected_lineage = "|".join(sorted(bundle.lineage[column]))
                if str(row["source_lineage"]) != expected_lineage:
                    raise ValueError(f"manifest lineage does not reconcile for {key}")
                source_id, family = _trusted_external_provenance(
                    bundle.lineage[column]
                )
                if str(row["external_source_id"]) != source_id:
                    raise ValueError(
                        f"manifest external provenance does not reconcile for {key}"
                    )
                if str(row["independence_family"]) != family:
                    raise ValueError(
                        f"manifest independence family does not reconcile for {key}"
                    )
                if str(row["dtype"]) != str(train_dtypes[column]):
                    raise ValueError(f"manifest dtype does not reconcile for {key}")
                if abs(float(row["train_missing_rate"]) - float(train_missing[column])) > 1e-12:
                    raise ValueError(f"manifest train missing rate does not reconcile for {key}")
                if abs(float(row["test_missing_rate"]) - float(test_missing[column])) > 1e-12:
                    raise ValueError(f"manifest test missing rate does not reconcile for {key}")
                if str(row["schema_hash"]) != schema_hash:
                    raise ValueError(f"manifest schema hash does not reconcile for {key}")
    actual_keys = set(indexed.index.tolist())
    if actual_keys != expected_keys:
        raise ValueError("lineage manifest contains rows outside bundle roles")


def write_feature_lineage_manifest(bundle: V7FeatureBundle, path: Path) -> None:
    path = Path(path)
    _reject_open_meteo(path, "output path")
    _reject_open_meteo(
        bundle.lineage_manifest.astype(str).to_dict("records"), "lineage manifest"
    )
    _validate_manifest_reconciliation(bundle)
    _write_manifest_dataframe(bundle.lineage_manifest, path)


def _write_manifest_dataframe(manifest: pd.DataFrame, path: Path) -> None:
    path = Path(path)
    _reject_open_meteo(path, "output path")
    content = _manifest_bytes(manifest)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _validated_source_selection_bytes(
    content: bytes, expected_sha256: str
) -> pd.DataFrame:
    if hashlib.sha256(content).hexdigest() != expected_sha256:
        raise ValueError("source_selection_sha256 does not match artifact bytes")
    selection = pd.read_csv(io.BytesIO(content), encoding="utf-8-sig")
    _reject_open_meteo(selection.astype(str).to_dict("records"), "source selection")
    return selection


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="GBDT V7 source-pure feature lineage")
    parser.add_argument(
        "--contract", default="configs/gbdt_v7_source_quality_contract.json"
    )
    parser.add_argument(
        "--source-selection",
        default="reports/analysis_runs/gbdt_v7_external_source_selection.csv",
    )
    parser.add_argument(
        "--external-contract", default="configs/gbdt_v6_external_data_contract.json"
    )
    parser.add_argument("--data-dir", default="open")
    parser.add_argument(
        "--output",
        default="reports/analysis_runs/gbdt_v7_feature_lineage_manifest.csv",
    )
    parser.add_argument("--validate-only", action="store_true", required=True)
    args = parser.parse_args(argv)
    for label, value in (
        ("contract path", args.contract),
        ("source selection path", args.source_selection),
        ("external contract path", args.external_contract),
        ("data path", args.data_dir),
        ("output path", args.output),
    ):
        _reject_open_meteo(value, label)
    contract_path = Path(args.contract).resolve()
    contract = load_frozen_phase0a_contract(contract_path)
    selection_path = Path(args.source_selection).resolve()
    selection = _validated_source_selection_bytes(
        selection_path.read_bytes(), str(contract.get("source_selection_sha256", ""))
    )
    external_contract = load_external_contract(Path(args.external_contract))
    manifest = build_v7_feature_manifest_only(
        Path(args.data_dir), external_contract, selection
    )
    output = Path(args.output)
    _write_manifest_dataframe(manifest, output)
    print(
        json.dumps(
            {
                "phase": "feature_lineage",
                "validate_only": True,
                "output": str(output),
                "rows": int(len(manifest)),
                "sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
            },
            ensure_ascii=False,
            sort_keys=True,
            allow_nan=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
