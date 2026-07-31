"""Label-embargoed feature context for the local TabM standalone base."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from feature_selection_gbdt import select_feature_frame
from features_gbdt_v2 import TARGET_COLS, build_feature_bundle

from .hashing import (
    ColumnSchema,
    TableSchema,
    canonical_content_hash,
    file_sha256,
)
from .jsonio import canonical_json_bytes
from .tabm_base_contract import TabMBaseConfig

FORBIDDEN_CONTEXT_COLUMNS = frozenset(
    {
        "actual",
        "actual_cf",
        "is_official",
        "residual",
        "abs_error",
        "error_rate",
        *TARGET_COLS,
    }
)


@dataclass(frozen=True)
class TabMFeatureContext:
    train: pd.DataFrame
    test: pd.DataFrame
    feature_columns: tuple[str, ...]
    feature_schema_hash: str
    source_audit: dict[str, Any]


@dataclass(frozen=True)
class AuthorizedTrainingLabelArtifact:
    frame: pd.DataFrame
    manifest: dict[str, Any]


@dataclass(frozen=True)
class AuthorizedInferenceContextArtifact:
    frame: pd.DataFrame
    manifest: dict[str, Any]


AUTHORIZED_LABEL_SCHEMA = TableSchema(
    schema_id="TABM_AUTHORIZED_TRAINING_LABEL_V1",
    key_columns=("target", "forecast_kst_dtm"),
    columns=(
        ColumnSchema("target", "string"),
        ColumnSchema("forecast_kst_dtm", "timestamp_kst"),
        ColumnSchema("actual_cf", "float64"),
        ColumnSchema("is_official", "bool"),
    ),
)

AUTHORIZED_INFERENCE_CONTEXT_SCHEMA = TableSchema(
    schema_id="TABM_AUTHORIZED_INFERENCE_CONTEXT_V1",
    key_columns=(
        "protocol_id",
        "target",
        "fold_id",
        "forecast_kst_dtm",
    ),
    columns=(
        ColumnSchema("protocol_id", "string"),
        ColumnSchema("target", "string"),
        ColumnSchema("fold_id", "string"),
        ColumnSchema("forecast_kst_dtm", "timestamp_kst"),
        ColumnSchema("capacity", "float64"),
    ),
)


def _kst(values: pd.Series) -> pd.Series:
    timestamps = pd.to_datetime(values, errors="raise")
    if timestamps.dt.tz is None:
        return timestamps.dt.tz_localize("Asia/Seoul")
    return timestamps.dt.tz_convert("Asia/Seoul")


def _assert_label_free(frame: pd.DataFrame, label: str) -> None:
    forbidden = sorted(FORBIDDEN_CONTEXT_COLUMNS.intersection(frame.columns))
    if forbidden:
        raise ValueError(f"{label} context contains forbidden labels: {forbidden}")


def build_label_free_feature_context(
    data_root: Path,
    config: TabMBaseConfig,
    *,
    bundle_builder: Callable[..., Any] = build_feature_bundle,
) -> TabMFeatureContext:
    """Build G1 train/test features while reading train timestamps only."""

    bundle = bundle_builder(data_dir=Path(data_root), train_key_only=True)
    target = config.target_scope[0]
    train_features = select_feature_frame(
        bundle.x_train[target], config.feature_family
    ).copy()
    test_features = select_feature_frame(
        bundle.x_test[target], config.feature_family
    ).copy()
    if list(train_features.columns) != list(test_features.columns):
        raise ValueError("label-free train/test feature schema mismatch")
    if train_features.shape[1] != config.raw_value_features:
        raise ValueError(
            "label-free raw feature count mismatch: "
            f"{train_features.shape[1]} != {config.raw_value_features}"
        )
    excluded = set(config.frozen_excluded_features)
    absent_exclusions = sorted(excluded - set(train_features.columns))
    if absent_exclusions:
        raise ValueError(
            f"frozen excluded features are absent: {absent_exclusions}"
        )
    excluded_columns = list(config.frozen_excluded_features)
    train_features = train_features.drop(columns=excluded_columns)
    test_features = test_features.drop(columns=excluded_columns)
    if train_features.shape[1] != config.expected_value_features:
        raise ValueError(
            "label-free feature count mismatch: "
            f"{train_features.shape[1]} != {config.expected_value_features}"
        )
    missing_indicators = set(config.missing_indicator_features)
    unknown = sorted(missing_indicators - set(train_features.columns))
    if unknown:
        raise ValueError(f"missing-indicator allowlist is absent: {unknown}")

    train_keys = bundle.base.train_df.loc[
        :, ["forecast_kst_dtm"]
    ].reset_index(drop=True)
    test_keys = bundle.base.test_df.loc[
        :, ["forecast_kst_dtm"]
    ].reset_index(drop=True)
    if len(train_keys) != len(train_features) or len(test_keys) != len(
        test_features
    ):
        raise ValueError("feature context row-key alignment mismatch")
    train_keys["forecast_kst_dtm"] = _kst(train_keys["forecast_kst_dtm"])
    test_keys["forecast_kst_dtm"] = _kst(test_keys["forecast_kst_dtm"])
    train = pd.concat(
        [train_keys, train_features.reset_index(drop=True)], axis=1
    )
    test = pd.concat(
        [test_keys, test_features.reset_index(drop=True)], axis=1
    )
    _assert_label_free(train, "train")
    _assert_label_free(test, "test")
    if train["forecast_kst_dtm"].duplicated().any():
        raise ValueError("train feature context contains duplicate keys")
    if test["forecast_kst_dtm"].duplicated().any():
        raise ValueError("test feature context contains duplicate keys")
    feature_columns = tuple(str(column) for column in train_features.columns)
    schema_hash = hashlib.sha256(
        canonical_json_bytes(
            {
                "schema_id": "LOCAL_TABM_SPATIAL_G1_CONTEXT_V1",
                "feature_columns": feature_columns,
                "missing_indicator_features": (
                    config.missing_indicator_features
                ),
            }
        )
    ).hexdigest()
    return TabMFeatureContext(
        train=train,
        test=test,
        feature_columns=feature_columns,
        feature_schema_hash=schema_hash,
        source_audit={
            **dict(bundle.audit),
            "raw_feature_count": config.raw_value_features,
            "effective_feature_count": config.expected_value_features,
            "frozen_excluded_features": list(
                config.frozen_excluded_features
            ),
        },
    )


def join_authorized_training_labels(
    feature_context: pd.DataFrame,
    authorized_labels: pd.DataFrame,
    *,
    target: str,
    cutoff: pd.Timestamp,
) -> pd.DataFrame:
    """Join only signed, strictly-prior target labels to label-free features."""

    _assert_label_free(feature_context, "feature")
    required = {"target", "forecast_kst_dtm", "actual_cf", "is_official"}
    missing = sorted(required - set(authorized_labels.columns))
    if missing:
        raise ValueError(f"authorized training labels missing columns: {missing}")
    labels = authorized_labels.loc[
        authorized_labels["target"].astype(str).eq(target),
        ["forecast_kst_dtm", "actual_cf", "is_official"],
    ].copy()
    if labels.empty:
        raise ValueError("authorized training labels are empty")
    labels["forecast_kst_dtm"] = _kst(labels["forecast_kst_dtm"])
    cutoff = pd.Timestamp(cutoff)
    if cutoff.tzinfo is None:
        cutoff = cutoff.tz_localize("Asia/Seoul")
    else:
        cutoff = cutoff.tz_convert("Asia/Seoul")
    if labels["forecast_kst_dtm"].ge(cutoff).any():
        raise ValueError("training labels must be strictly prior to cutoff")
    if labels["forecast_kst_dtm"].duplicated().any():
        raise ValueError("authorized training labels contain duplicate keys")
    context = feature_context.copy()
    context["forecast_kst_dtm"] = _kst(context["forecast_kst_dtm"])
    result = labels.merge(
        context,
        on="forecast_kst_dtm",
        how="left",
        validate="one_to_one",
    )
    if result.loc[:, feature_context.columns.difference(
        ["forecast_kst_dtm"]
    )].isna().all(axis=1).any():
        raise ValueError("authorized label key is absent from feature context")
    return result.sort_values("forecast_kst_dtm").reset_index(drop=True)


def build_authorized_training_labels(
    data_root: Path,
    *,
    target: str,
    stage_id: str,
    cutoff: pd.Timestamp,
    capacity: float,
) -> AuthorizedTrainingLabelArtifact:
    """Evaluator-side issuance of a strictly-prior training-label artifact."""

    if target not in TARGET_COLS:
        raise ValueError(f"unknown target: {target}")
    if not stage_id:
        raise ValueError("stage_id is required")
    if not isinstance(capacity, (int, float)) or float(capacity) <= 0.0:
        raise ValueError("capacity must be positive")
    source_path = Path(data_root) / "train" / "train_labels.csv"
    source = pd.read_csv(
        source_path,
        encoding="utf-8-sig",
        usecols=lambda column: str(column).lstrip("\ufeff")
        in {"kst_dtm", target},
    ).rename(columns={"kst_dtm": "forecast_kst_dtm"})
    if set(source.columns) != {"forecast_kst_dtm", target}:
        raise ValueError("training-label source schema is invalid")
    source["forecast_kst_dtm"] = _kst(source["forecast_kst_dtm"])
    cutoff = pd.Timestamp(cutoff)
    if cutoff.tzinfo is None:
        cutoff = cutoff.tz_localize("Asia/Seoul")
    else:
        cutoff = cutoff.tz_convert("Asia/Seoul")
    eligible = source[target].notna() & source["forecast_kst_dtm"].lt(cutoff)
    selected = source.loc[
        eligible, ["forecast_kst_dtm", target]
    ].copy()
    if selected.empty:
        raise ValueError("strictly-prior training-label artifact is empty")
    actual = pd.to_numeric(selected.pop(target), errors="raise").astype(
        "float64"
    )
    frame = pd.DataFrame(
        {
            "target": target,
            "forecast_kst_dtm": selected["forecast_kst_dtm"],
            "actual_cf": actual / float(capacity),
            "is_official": (actual >= 0.10 * float(capacity)).astype(bool),
        }
    ).sort_values("forecast_kst_dtm", ignore_index=True)
    if frame["forecast_kst_dtm"].ge(cutoff).any():
        raise ValueError("issued training labels are not strictly prior")
    content_hash = canonical_content_hash(frame, AUTHORIZED_LABEL_SCHEMA)
    manifest = {
        "schema_version": "TABM_AUTHORIZED_TRAINING_LABEL_V1",
        "stage_id": stage_id,
        "target": target,
        "cutoff": cutoff.isoformat(),
        "row_count": len(frame),
        "minimum_label_timestamp": frame["forecast_kst_dtm"].min().isoformat(),
        "maximum_label_timestamp": frame["forecast_kst_dtm"].max().isoformat(),
        "label_content_hash": content_hash,
        "source_file_sha256": file_sha256(source_path),
        "current_validation_labels_included": False,
    }
    return AuthorizedTrainingLabelArtifact(frame=frame, manifest=manifest)


def build_inference_context(
    feature_keys: pd.DataFrame,
    *,
    target: str,
    protocol_id: str,
    fold_id: str,
    valid_start: pd.Timestamp,
    valid_end: pd.Timestamp,
    capacity: float,
) -> AuthorizedInferenceContextArtifact:
    """Issue label-free, inference-available keys and capacity for one stage."""

    if target not in TARGET_COLS:
        raise ValueError(f"unknown target: {target}")
    if not protocol_id or not fold_id:
        raise ValueError("protocol_id and fold_id are required")
    if not isinstance(capacity, (int, float)) or float(capacity) <= 0.0:
        raise ValueError("capacity must be positive")
    if "forecast_kst_dtm" not in feature_keys:
        raise ValueError("feature keys lack forecast_kst_dtm")
    leaked = sorted(
        {"actual", "is_official"}.intersection(feature_keys.columns)
    )
    if leaked:
        raise ValueError(f"inference context source contains labels: {leaked}")
    timestamps = _kst(feature_keys["forecast_kst_dtm"])
    start = pd.Timestamp(valid_start)
    end = pd.Timestamp(valid_end)
    start = (
        start.tz_localize("Asia/Seoul")
        if start.tzinfo is None
        else start.tz_convert("Asia/Seoul")
    )
    end = (
        end.tz_localize("Asia/Seoul")
        if end.tzinfo is None
        else end.tz_convert("Asia/Seoul")
    )
    if start >= end:
        raise ValueError("inference context interval is empty")
    mask = timestamps.ge(start) & timestamps.lt(end)
    selected = timestamps.loc[mask].sort_values(ignore_index=True)
    if selected.empty:
        raise ValueError("authorized inference context has no rows")
    if selected.duplicated().any():
        raise ValueError("authorized inference context has duplicate row keys")
    frame = pd.DataFrame(
        {
            "protocol_id": protocol_id,
            "target": target,
            "fold_id": fold_id,
            "forecast_kst_dtm": selected,
            "capacity": float(capacity),
        }
    )
    content_hash = canonical_content_hash(
        frame, AUTHORIZED_INFERENCE_CONTEXT_SCHEMA
    )
    manifest = {
        "schema_version": "TABM_AUTHORIZED_INFERENCE_CONTEXT_V1",
        "capacity_schema_version": "KPX_CAPACITY_STATIC_V1",
        "protocol_id": protocol_id,
        "target": target,
        "fold_id": fold_id,
        "valid_start": start.isoformat(),
        "valid_end": end.isoformat(),
        "row_count": len(frame),
        "capacity_content_hash": content_hash,
        "label_columns_present": False,
    }
    return AuthorizedInferenceContextArtifact(frame=frame, manifest=manifest)


__all__ = [
    "AUTHORIZED_INFERENCE_CONTEXT_SCHEMA",
    "AUTHORIZED_LABEL_SCHEMA",
    "AuthorizedInferenceContextArtifact",
    "AuthorizedTrainingLabelArtifact",
    "TabMFeatureContext",
    "build_authorized_training_labels",
    "build_inference_context",
    "build_label_free_feature_context",
    "join_authorized_training_labels",
]


__all__ = [
    "AuthorizedTrainingLabelArtifact",
    "TabMFeatureContext",
    "build_authorized_training_labels",
    "build_label_free_feature_context",
    "join_authorized_training_labels",
]
