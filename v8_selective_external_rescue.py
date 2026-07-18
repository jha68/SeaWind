from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping

import numpy as np
import pandas as pd

from validation_gbdt_v2 import CAPACITY_KWH


_EXPECTED_CONTRACT: dict[str, Any] = {
    "version": "gbdt_v8_contract_v1",
    "target": "kpx_group_3",
    "fold_schema": "rolling_3fold_v3_frozen",
    "official_cf_min": 0.10,
    "ficr_boundaries": {"full": 0.06, "partial": 0.08},
    "nmae_material_gain": 0.005,
    "strong_error_gain": 0.010,
    "discovery_min_rows": 100,
    "discovery_min_days": 20,
    "discovery_oracle_gain_min": 0.0003,
    "deployment_gain_min": 0.0003,
    "external_incremental_gain_min": 0.0002,
    "availability_capture_drop_block": 0.10,
    "material_opposite": {
        "portfolio": -0.0002,
        "ficr": -0.0004,
        "hard_cohort": -0.0010,
    },
    "policy": {
        "weights": [0.05, 0.10, 0.15, 0.20],
        "caps": [0.10, 0.15, 0.20],
        "coverage": [0.05, 0.10, 0.20],
        "fixed_control": {"weight": 0.10, "cap": 0.15, "coverage": 0.10},
        "f3_policy_count": 1,
    },
    "bootstrap": {"repetitions": 1000, "seed": 20260718},
}

_DIRECT_BLOCKS = (
    "gefs_mean",
    "gefs_spread",
    "kma_safe",
    "ecmwf_det",
    "ecmwf_enfo",
    "ecmwf_det_enfo",
)

_EXPECTED_CATALOG: dict[str, Any] = {
    "version": "gbdt_v8_external_candidate_catalog_v1",
    "target": "kpx_group_3",
    "fold_schema": "rolling_3fold_v3_frozen",
    "direct_blocks": list(_DIRECT_BLOCKS),
    "max_survivors": 2,
}

_FROZEN_CONTRACT_SHA256 = "1827cd6278b937e24fac6dec6114c2b0fc3051b289eb84f96a612032302096b8"
_FROZEN_CATALOG_SHA256 = "2bb6a6427b88e1335db02201677d97c17f2230c60dc32d205830232f425dd98c"
_FICR_FULL_BOUNDARY = float(_EXPECTED_CONTRACT["ficr_boundaries"]["full"])
_FICR_PARTIAL_BOUNDARY = float(_EXPECTED_CONTRACT["ficr_boundaries"]["partial"])
_NMAE_MATERIAL_GAIN = float(_EXPECTED_CONTRACT["nmae_material_gain"])
_STRONG_ERROR_GAIN = float(_EXPECTED_CONTRACT["strong_error_gain"])
_OFFICIAL_CF_MIN = float(_EXPECTED_CONTRACT["official_cf_min"])
_TARGET = str(_EXPECTED_CONTRACT["target"])
_MATCHED_EXTERNAL_RESIDUAL_SOURCE = "matched_external_residual"
_DIRECT_DISCOVERY_EXTERNAL_COLUMNS = {
    "direct_external_error_rate",
    "direct_external_prediction",
    "external_error_rate",
    "external_prediction",
}


@dataclass(frozen=True)
class V8Contract:
    version: str
    target: str
    fold_schema: str
    official_cf_min: float
    ficr_boundaries: Mapping[str, float]
    nmae_material_gain: float
    strong_error_gain: float
    discovery_min_rows: int
    discovery_min_days: int
    discovery_oracle_gain_min: float
    deployment_gain_min: float
    external_incremental_gain_min: float
    availability_capture_drop_block: float
    material_opposite: Mapping[str, float]
    policy: Mapping[str, Any]
    bootstrap: Mapping[str, int]
    config_sha256: str


@dataclass(frozen=True)
class V8CandidateCatalog:
    version: str
    target: str
    fold_schema: str
    direct_blocks: tuple[str, ...]
    max_survivors: int
    catalog_sha256: str


def canonical_payload_sha256(payload: Mapping[str, Any], hash_field: str) -> str:
    canonical = {key: value for key, value in payload.items() if key != hash_field}
    encoded = json.dumps(
        canonical,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _strict_json_type_name(value: Any) -> str:
    if type(value) is dict:
        return "object"
    return type(value).__name__


def _validate_strict_json_types(
    actual: Any,
    expected: Any,
    *,
    label: str,
    path: str = "",
) -> None:
    if type(actual) is not type(expected):
        location = path or "root"
        raise ValueError(
            f"{label} field {location} must be {_strict_json_type_name(expected)}"
        )
    if type(expected) is dict:
        if set(actual) != set(expected):
            raise ValueError(f"{label} does not match the frozen V8 schema")
        for key, expected_value in expected.items():
            child_path = f"{path}.{key}" if path else key
            _validate_strict_json_types(
                actual[key],
                expected_value,
                label=label,
                path=child_path,
            )
    elif type(expected) is list:
        if len(actual) != len(expected):
            raise ValueError(f"{label} does not match the frozen V8 schema")
        for index, (actual_value, expected_value) in enumerate(zip(actual, expected)):
            _validate_strict_json_types(
                actual_value,
                expected_value,
                label=label,
                path=f"{path}[{index}]",
            )


def _deep_freeze(value: Any) -> Any:
    if type(value) is dict:
        return MappingProxyType({key: _deep_freeze(item) for key, item in value.items()})
    if type(value) is list:
        return tuple(_deep_freeze(item) for item in value)
    return value


def _load_frozen_payload(
    path: Path,
    *,
    expected: Mapping[str, Any],
    expected_sha256: str,
    hash_field: str,
    label: str,
) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if type(payload) is not dict:
        raise ValueError(f"{label} must be a JSON object")
    unhashed = {key: value for key, value in payload.items() if key != hash_field}
    _validate_strict_json_types(unhashed, dict(expected), label=label)
    supplied_hash = payload.get(hash_field)
    if type(supplied_hash) is not str or supplied_hash != expected_sha256:
        raise ValueError(f"{label} frozen SHA-256 mismatch")
    if canonical_payload_sha256(payload, hash_field) != expected_sha256:
        raise ValueError(f"{label} canonical SHA-256 mismatch")
    if unhashed != dict(expected):
        raise ValueError(f"{label} does not match the frozen V8 schema")
    return payload


def load_v8_contract(path: Path) -> V8Contract:
    payload = _load_frozen_payload(
        path,
        expected=_EXPECTED_CONTRACT,
        expected_sha256=_FROZEN_CONTRACT_SHA256,
        hash_field="config_sha256",
        label="V8 contract",
    )
    return V8Contract(
        version=payload["version"],
        target=payload["target"],
        fold_schema=payload["fold_schema"],
        official_cf_min=payload["official_cf_min"],
        ficr_boundaries=_deep_freeze(payload["ficr_boundaries"]),
        nmae_material_gain=payload["nmae_material_gain"],
        strong_error_gain=payload["strong_error_gain"],
        discovery_min_rows=payload["discovery_min_rows"],
        discovery_min_days=payload["discovery_min_days"],
        discovery_oracle_gain_min=payload["discovery_oracle_gain_min"],
        deployment_gain_min=payload["deployment_gain_min"],
        external_incremental_gain_min=payload["external_incremental_gain_min"],
        availability_capture_drop_block=payload["availability_capture_drop_block"],
        material_opposite=_deep_freeze(payload["material_opposite"]),
        policy=_deep_freeze(payload["policy"]),
        bootstrap=_deep_freeze(payload["bootstrap"]),
        config_sha256=payload["config_sha256"],
    )


def load_v8_candidate_catalog(path: Path) -> V8CandidateCatalog:
    payload = _load_frozen_payload(
        path,
        expected=_EXPECTED_CATALOG,
        expected_sha256=_FROZEN_CATALOG_SHA256,
        hash_field="catalog_sha256",
        label="V8 candidate catalog",
    )
    return V8CandidateCatalog(
        version=str(payload["version"]),
        target=str(payload["target"]),
        fold_schema=str(payload["fold_schema"]),
        direct_blocks=tuple(str(value) for value in payload["direct_blocks"]),
        max_survivors=int(payload["max_survivors"]),
        catalog_sha256=str(payload["catalog_sha256"]),
    )


def ficr_unit_price(error_rate: pd.Series) -> pd.Series:
    values = pd.to_numeric(error_rate, errors="raise").astype(float)
    if not np.isfinite(values.to_numpy()).all() or (values < 0.0).any():
        raise ValueError("error_rate must contain finite non-negative values")
    unit_price = np.select(
        [
            values.to_numpy() <= _FICR_FULL_BOUNDARY,
            values.to_numpy() <= _FICR_PARTIAL_BOUNDARY,
        ],
        [4, 3],
        default=0,
    )
    return pd.Series(unit_price, index=error_rate.index, dtype="int64")


def _all_rows_equal_non_null(values: pd.Series, expected: str) -> bool:
    return bool(values.notna().all() and values.eq(expected).fillna(False).all())


def _require_g3_target(frame: pd.DataFrame) -> None:
    if "target" not in frame.columns or not _all_rows_equal_non_null(
        frame["target"], _TARGET
    ):
        raise ValueError(f"V8 accepts G3-only frames with target={_TARGET}")


def _capacity(frame: pd.DataFrame) -> pd.Series:
    _require_g3_target(frame)
    if "capacity" in frame.columns:
        values = pd.to_numeric(frame["capacity"], errors="raise").astype(float)
    else:
        values = frame["target"].map(CAPACITY_KWH).astype(float)
    if not np.isfinite(values.to_numpy()).all() or (values <= 0.0).any():
        raise ValueError("capacity must contain finite positive values")
    return values


def _provided_or_computed_error_rate(
    frame: pd.DataFrame,
    *,
    error_columns: tuple[str, ...],
    prediction_columns: tuple[str, ...],
) -> pd.Series:
    for column in error_columns:
        if column in frame.columns:
            values = pd.to_numeric(frame[column], errors="raise").astype(float)
            if not np.isfinite(values.to_numpy()).all() or (values < 0.0).any():
                raise ValueError(f"{column} must contain finite non-negative values")
            return values
    for column in prediction_columns:
        if column in frame.columns:
            if "actual" not in frame.columns:
                raise ValueError("frame must contain actual when error rates are not provided")
            capacity = _capacity(frame)
            prediction = pd.to_numeric(frame[column], errors="raise").astype(float)
            actual = pd.to_numeric(frame["actual"], errors="raise").astype(float)
            if not np.isfinite(prediction.to_numpy()).all() or not np.isfinite(
                actual.to_numpy()
            ).all():
                raise ValueError("actual and prediction must contain finite values")
            clipped = prediction.clip(lower=0.0, upper=capacity)
            return (clipped - actual).abs() / capacity
    expected = [*error_columns, *prediction_columns]
    raise ValueError(f"frame is missing an error or prediction column from {expected}")


def _anchor_error_rate(frame: pd.DataFrame) -> pd.Series:
    return _provided_or_computed_error_rate(
        frame,
        error_columns=("anchor_error_rate",),
        prediction_columns=("anchor_prediction",),
    )


def build_discovery_help_labels(frame: pd.DataFrame) -> pd.DataFrame:
    _require_g3_target(frame)
    anchor_error = _anchor_error_rate(frame)
    external_error = _provided_or_computed_error_rate(
        frame,
        error_columns=("external_error_rate", "direct_external_error_rate"),
        prediction_columns=("external_prediction", "direct_external_prediction"),
    )
    result = frame.copy()
    result["anchor_error_rate"] = anchor_error
    result["direct_external_error_rate"] = external_error
    result["hard_primary"] = anchor_error > _FICR_PARTIAL_BOUNDARY
    result["discovery_error_gain_vs_anchor"] = anchor_error - external_error
    result["discovery_ficr_unit_gain_vs_anchor"] = (
        ficr_unit_price(external_error) - ficr_unit_price(anchor_error)
    )
    result["discovery_help_vs_anchor_ficr_any"] = result["hard_primary"] & (
        result["discovery_ficr_unit_gain_vs_anchor"] > 0
    )
    result["discovery_help_vs_anchor_nmae_material"] = result["hard_primary"] & (
        result["discovery_error_gain_vs_anchor"] >= _NMAE_MATERIAL_GAIN
    )
    result["discovery_help_vs_anchor_strong"] = result["hard_primary"] & (
        result["discovery_error_gain_vs_anchor"] >= _STRONG_ERROR_GAIN
    )
    result["help_label_source"] = "direct_external_forecast"
    result["detector_target_eligible"] = False
    return result


def build_incremental_residual_help_labels(frame: pd.DataFrame) -> pd.DataFrame:
    _require_g3_target(frame)
    direct_aliases = sorted(_DIRECT_DISCOVERY_EXTERNAL_COLUMNS.intersection(frame.columns))
    if direct_aliases:
        raise ValueError(
            "incremental residual labels reject direct discovery alias columns: "
            f"{direct_aliases}"
        )
    if "external_residual_source" not in frame.columns:
        raise ValueError(
            "incremental residual labels require external_residual_source provenance"
        )
    if not _all_rows_equal_non_null(
        frame["external_residual_source"], _MATCHED_EXTERNAL_RESIDUAL_SOURCE
    ):
        raise ValueError(
            "external_residual_source must be matched_external_residual on every row"
        )
    if "help_label_source" in frame.columns and not _all_rows_equal_non_null(
        frame["help_label_source"], _MATCHED_EXTERNAL_RESIDUAL_SOURCE
    ):
        raise ValueError(
            "help_label_source must be matched_external_residual on every row"
        )
    anchor_error = _anchor_error_rate(frame)
    base_error = _provided_or_computed_error_rate(
        frame,
        error_columns=("base_only_residual_error_rate", "base_only_error_rate"),
        prediction_columns=(
            "base_only_residual_prediction",
            "base_only_prediction",
            "matched_base_only_prediction",
        ),
    )
    external_error = _provided_or_computed_error_rate(
        frame,
        error_columns=("external_residual_error_rate",),
        prediction_columns=(
            "external_residual_prediction",
            "matched_external_residual_prediction",
        ),
    )
    result = frame.copy()
    result["anchor_error_rate"] = anchor_error
    result["base_only_residual_error_rate"] = base_error
    result["external_residual_error_rate"] = external_error
    result["hard_primary"] = anchor_error > _FICR_PARTIAL_BOUNDARY
    result["incremental_external_error_gain_vs_base_only"] = base_error - external_error
    result["incremental_ficr_unit_gain"] = (
        ficr_unit_price(external_error) - ficr_unit_price(base_error)
    )
    result["incremental_external_help_vs_base_only_ficr_any"] = result[
        "hard_primary"
    ] & (
        result["incremental_ficr_unit_gain"] > 0
    )
    result["incremental_external_help_vs_base_only_nmae_material"] = result[
        "hard_primary"
    ] & (
        result["incremental_external_error_gain_vs_base_only"] >= _NMAE_MATERIAL_GAIN
    )
    result["incremental_external_help_vs_base_only_strong"] = result[
        "hard_primary"
    ] & (
        result["incremental_external_error_gain_vs_base_only"] >= _STRONG_ERROR_GAIN
    )
    if "actual" in frame.columns:
        actual = pd.to_numeric(frame["actual"], errors="raise").astype(float)
        if not np.isfinite(actual.to_numpy()).all():
            raise ValueError("actual must contain finite values")
        result["incremental_ficr_gain_mass"] = actual * result["incremental_ficr_unit_gain"]
    result["help_label_source"] = _MATCHED_EXTERNAL_RESIDUAL_SOURCE
    result["detector_target_eligible"] = True
    return result


def assert_valid_detector_target(label_name: str, source: str) -> None:
    if source == "direct_external_forecast" or label_name.startswith("discovery_"):
        raise ValueError("direct discovery label cannot be used as a detector target")
    if source != "matched_external_residual":
        raise ValueError("detector target source must be matched_external_residual")


def official_metrics_on_aligned_rows(
    frame: pd.DataFrame, prediction_column: str
) -> dict[str, float]:
    _require_g3_target(frame)
    required = {"actual", prediction_column}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"missing official metric columns: {sorted(missing)}")
    capacity = _capacity(frame)
    actual = pd.to_numeric(frame["actual"], errors="raise").astype(float)
    prediction = pd.to_numeric(frame[prediction_column], errors="raise").astype(float)
    if not np.isfinite(actual.to_numpy()).all() or not np.isfinite(
        prediction.to_numpy()
    ).all():
        raise ValueError("actual and prediction must contain finite values")
    clipped_prediction = prediction.clip(lower=0.0, upper=capacity)
    official_mask = actual >= _OFFICIAL_CF_MIN * capacity
    if not bool(official_mask.any()):
        return {
            "official_eval_rows": 0,
            "official_nmae": float("nan"),
            "official_one_minus_nmae": float("nan"),
            "official_ficr": float("nan"),
            "official_score": float("nan"),
        }
    actual_official = actual.loc[official_mask]
    capacity_official = capacity.loc[official_mask]
    error_rate = (
        (clipped_prediction.loc[official_mask] - actual_official).abs() / capacity_official
    )
    nmae = float(error_rate.mean())
    unit_price = ficr_unit_price(error_rate)
    ficr = float(
        (actual_official * unit_price).sum() / (actual_official * 4.0).sum()
    )
    one_minus_nmae = 1.0 - nmae
    return {
        "official_eval_rows": int(official_mask.sum()),
        "official_nmae": nmae,
        "official_one_minus_nmae": one_minus_nmae,
        "official_ficr": ficr,
        "official_score": 0.5 * one_minus_nmae + 0.5 * ficr,
    }


__all__ = [
    "V8CandidateCatalog",
    "V8Contract",
    "assert_valid_detector_target",
    "build_discovery_help_labels",
    "build_incremental_residual_help_labels",
    "canonical_payload_sha256",
    "ficr_unit_price",
    "load_v8_candidate_catalog",
    "load_v8_contract",
    "official_metrics_on_aligned_rows",
]
