from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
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

_FICR_FULL_BOUNDARY = float(_EXPECTED_CONTRACT["ficr_boundaries"]["full"])
_FICR_PARTIAL_BOUNDARY = float(_EXPECTED_CONTRACT["ficr_boundaries"]["partial"])
_NMAE_MATERIAL_GAIN = float(_EXPECTED_CONTRACT["nmae_material_gain"])
_STRONG_ERROR_GAIN = float(_EXPECTED_CONTRACT["strong_error_gain"])
_OFFICIAL_CF_MIN = float(_EXPECTED_CONTRACT["official_cf_min"])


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


def _load_frozen_payload(
    path: Path,
    *,
    expected: Mapping[str, Any],
    hash_field: str,
    label: str,
) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{label} must be a JSON object")
    supplied_hash = payload.get(hash_field)
    if not isinstance(supplied_hash, str) or supplied_hash != canonical_payload_sha256(
        payload, hash_field
    ):
        raise ValueError(f"{label} canonical SHA-256 mismatch")
    unhashed = {key: value for key, value in payload.items() if key != hash_field}
    if unhashed != dict(expected):
        raise ValueError(f"{label} does not match the frozen V8 schema")
    return payload


def load_v8_contract(path: Path) -> V8Contract:
    payload = _load_frozen_payload(
        path,
        expected=_EXPECTED_CONTRACT,
        hash_field="config_sha256",
        label="V8 contract",
    )
    return V8Contract(**payload)


def load_v8_candidate_catalog(path: Path) -> V8CandidateCatalog:
    payload = _load_frozen_payload(
        path,
        expected=_EXPECTED_CATALOG,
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
    if values.isna().any() or (values < 0.0).any():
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


def _capacity(frame: pd.DataFrame) -> pd.Series:
    if "capacity" in frame.columns:
        values = pd.to_numeric(frame["capacity"], errors="raise").astype(float)
    elif "target" in frame.columns:
        values = frame["target"].map(CAPACITY_KWH).astype(float)
    else:
        raise ValueError("frame must contain capacity or target")
    if values.isna().any() or (values <= 0.0).any():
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
            if values.isna().any() or (values < 0.0).any():
                raise ValueError(f"{column} must contain finite non-negative values")
            return values
    for column in prediction_columns:
        if column in frame.columns:
            if "actual" not in frame.columns:
                raise ValueError("frame must contain actual when error rates are not provided")
            capacity = _capacity(frame)
            prediction = pd.to_numeric(frame[column], errors="raise").astype(float)
            actual = pd.to_numeric(frame["actual"], errors="raise").astype(float)
            if prediction.isna().any() or actual.isna().any():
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
    result["discovery_help_vs_anchor_ficr_any"] = (
        result["discovery_ficr_unit_gain_vs_anchor"] > 0
    )
    result["discovery_help_vs_anchor_nmae_material"] = (
        result["discovery_error_gain_vs_anchor"] >= _NMAE_MATERIAL_GAIN
    )
    result["discovery_help_vs_anchor_strong"] = (
        result["discovery_error_gain_vs_anchor"] >= _STRONG_ERROR_GAIN
    )
    result["help_label_source"] = "direct_external_forecast"
    result["detector_target_eligible"] = False
    return result


def build_incremental_residual_help_labels(frame: pd.DataFrame) -> pd.DataFrame:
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
        error_columns=("external_residual_error_rate", "external_error_rate"),
        prediction_columns=(
            "external_residual_prediction",
            "external_prediction",
            "matched_external_prediction",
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
    result["incremental_external_help_vs_base_only_ficr_any"] = (
        result["incremental_ficr_unit_gain"] > 0
    )
    result["incremental_external_help_vs_base_only_nmae_material"] = (
        result["incremental_external_error_gain_vs_base_only"] >= _NMAE_MATERIAL_GAIN
    )
    result["incremental_external_help_vs_base_only_strong"] = (
        result["incremental_external_error_gain_vs_base_only"] >= _STRONG_ERROR_GAIN
    )
    if "actual" in frame.columns:
        actual = pd.to_numeric(frame["actual"], errors="raise").astype(float)
        result["incremental_ficr_gain_mass"] = actual * result["incremental_ficr_unit_gain"]
    result["help_label_source"] = "matched_external_residual"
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
    required = {"actual", prediction_column}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"missing official metric columns: {sorted(missing)}")
    capacity = _capacity(frame)
    actual = pd.to_numeric(frame["actual"], errors="raise").astype(float)
    prediction = pd.to_numeric(frame[prediction_column], errors="raise").astype(float)
    if actual.isna().any() or prediction.isna().any():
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
