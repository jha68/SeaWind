"""Prediction-provider inventory and fail-closed completeness contracts."""

from __future__ import annotations

import hashlib
import importlib.util
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from .hashing import file_sha256
from .jsonio import canonical_json_bytes


class ProviderStatus(str, Enum):
    AVAILABLE_EXACT = "AVAILABLE_EXACT"
    RECONSTRUCTABLE = "RECONSTRUCTABLE"
    RECONSTRUCTED_APPROXIMATION = "RECONSTRUCTED_APPROXIMATION"
    UNAVAILABLE = "UNAVAILABLE"
    TECHNICAL_FAILED = "TECHNICAL_FAILED"


class UnavailableForComparison(ValueError):
    pass


@dataclass(frozen=True)
class ProviderSpec:
    provider_id: str
    family: str
    priority: int
    required_code_paths: tuple[Path, ...]
    required_config_paths: tuple[Path, ...]
    required_python_modules: tuple[str, ...]
    reconstruction_command: tuple[str, ...]
    exact_artifact_path: Path | None
    exact_manifest_path: Path | None
    artifact_optional: bool
    exact_config_recoverable: bool = True


@dataclass(frozen=True)
class ProviderRequest:
    spec: ProviderSpec
    code_commit: str
    environment_lock_hash: str
    feature_schema_hash: str
    fold_schema_version: str


@dataclass(frozen=True)
class ProviderEvidence:
    provider_id: str
    family: str
    status: ProviderStatus
    execution_status: str
    lineage_type: str
    run_id: str
    code_commit: str
    environment_lock_hash: str
    feature_schema_hash: str
    fold_schema_version: str
    code_hashes: dict[str, str]
    config_hashes: dict[str, str]
    missing_code_paths: tuple[str, ...]
    missing_config_paths: tuple[str, ...]
    missing_python_modules: tuple[str, ...]
    reconstruction_command: tuple[str, ...]
    exact_artifact_path: str | None
    exact_artifact_hash: str | None
    exact_manifest_path: str | None
    exact_manifest_hash: str | None
    reason: str


@dataclass(frozen=True)
class ProviderFailure:
    provider_id: str
    status: ProviderStatus
    execution_status: str
    failure_category: str
    log_hash: str


def _reconstructed_run_id(request: ProviderRequest) -> str:
    payload = {
        "provider_id": request.spec.provider_id,
        "code_commit": request.code_commit,
        "environment_lock_hash": request.environment_lock_hash,
        "feature_schema_hash": request.feature_schema_hash,
        "fold_schema_version": request.fold_schema_version,
        "code_paths": tuple(str(path) for path in request.spec.required_code_paths),
        "config_paths": tuple(
            str(path) for path in request.spec.required_config_paths
        ),
    }
    suffix = hashlib.sha256(canonical_json_bytes(payload)).hexdigest()[:12]
    return f"{request.spec.provider_id}_reconstructed_{suffix}"


def inspect_provider(request: ProviderRequest) -> ProviderEvidence:
    spec = request.spec
    missing_code = tuple(
        str(path) for path in spec.required_code_paths if not path.is_file()
    )
    missing_config = tuple(
        str(path) for path in spec.required_config_paths if not path.is_file()
    )
    missing_modules = tuple(
        module
        for module in spec.required_python_modules
        if importlib.util.find_spec(module) is None
    )
    code_hashes = {
        str(path): file_sha256(path)
        for path in spec.required_code_paths
        if path.is_file()
    }
    config_hashes = {
        str(path): file_sha256(path)
        for path in spec.required_config_paths
        if path.is_file()
    }
    exact_hash: str | None = None
    exact_manifest_hash: str | None = None
    exact_available = (
        spec.exact_artifact_path is not None
        and spec.exact_artifact_path.is_file()
        and spec.exact_manifest_path is not None
        and spec.exact_manifest_path.is_file()
    )
    if exact_available:
        exact_hash = file_sha256(spec.exact_artifact_path)
        exact_manifest_hash = file_sha256(spec.exact_manifest_path)
    if missing_code or missing_config:
        status = ProviderStatus.UNAVAILABLE
        execution_status = "UNAVAILABLE"
        lineage = "UNAVAILABLE"
        reason = "REQUIRED_LOCAL_SOURCE_MISSING"
    elif exact_available:
        status = ProviderStatus.AVAILABLE_EXACT
        execution_status = "CONTRACT_FROZEN"
        lineage = "EXACT_IMPORTED_LOCAL_PROVIDER"
        reason = "SIGNED_LOCAL_ARTIFACT_AVAILABLE"
    elif not spec.reconstruction_command:
        status = ProviderStatus.UNAVAILABLE
        execution_status = "UNAVAILABLE"
        lineage = "UNAVAILABLE"
        reason = "NO_RECONSTRUCTION_ENTRY_POINT"
    elif spec.exact_config_recoverable:
        status = ProviderStatus.RECONSTRUCTABLE
        execution_status = "CONTRACT_FROZEN"
        lineage = "RECONSTRUCTED_PREDICTION_PROVIDER"
        reason = (
            "ENVIRONMENT_PROVISION_REQUIRED"
            if missing_modules
            else "LOCAL_RECONSTRUCTION_READY"
        )
    else:
        status = ProviderStatus.RECONSTRUCTED_APPROXIMATION
        execution_status = "CONTRACT_FROZEN"
        lineage = "RECONSTRUCTED_APPROXIMATION"
        reason = (
            "ENVIRONMENT_AND_EXACT_CONFIG_UNAVAILABLE"
            if missing_modules
            else "EXACT_CONFIG_UNAVAILABLE"
        )
    return ProviderEvidence(
        provider_id=spec.provider_id,
        family=spec.family,
        status=status,
        execution_status=execution_status,
        lineage_type=lineage,
        run_id=_reconstructed_run_id(request),
        code_commit=request.code_commit,
        environment_lock_hash=request.environment_lock_hash,
        feature_schema_hash=request.feature_schema_hash,
        fold_schema_version=request.fold_schema_version,
        code_hashes=code_hashes,
        config_hashes=config_hashes,
        missing_code_paths=missing_code,
        missing_config_paths=missing_config,
        missing_python_modules=missing_modules,
        reconstruction_command=spec.reconstruction_command,
        exact_artifact_path=(
            str(spec.exact_artifact_path)
            if spec.exact_artifact_path is not None
            else None
        ),
        exact_artifact_hash=exact_hash,
        exact_manifest_path=(
            str(spec.exact_manifest_path)
            if spec.exact_manifest_path is not None
            else None
        ),
        exact_manifest_hash=exact_manifest_hash,
        reason=reason,
    )


def classify_runtime_failure(
    *,
    provider_id: str,
    failure_category: str,
    log_hash: str,
) -> ProviderFailure:
    if not provider_id or not failure_category or not log_hash:
        raise ValueError("provider runtime failure evidence is incomplete")
    return ProviderFailure(
        provider_id=provider_id,
        status=ProviderStatus.TECHNICAL_FAILED,
        execution_status="TECHNICAL_FAILED",
        failure_category=failure_category,
        log_hash=log_hash,
    )


def _kst_key(frame: pd.DataFrame) -> pd.DataFrame:
    key = ["target", "fold_id", "forecast_kst_dtm"]
    missing = sorted(set(key) - set(frame.columns))
    if missing:
        raise UnavailableForComparison(f"provider key missing: {missing}")
    normalized = frame.loc[:, key].copy()
    timestamp = pd.to_datetime(
        normalized["forecast_kst_dtm"], errors="raise"
    )
    if timestamp.dt.tz is None:
        timestamp = timestamp.dt.tz_localize("Asia/Seoul")
    else:
        timestamp = timestamp.dt.tz_convert("Asia/Seoul")
    normalized["forecast_kst_dtm"] = timestamp
    return normalized


def audit_provider_completeness(
    prediction: pd.DataFrame,
    expected_keys: pd.DataFrame,
    *,
    validation_label_blind: bool,
    fold_schema_version: str,
    expected_fold_schema_version: str,
) -> None:
    if not validation_label_blind:
        raise UnavailableForComparison(
            "provider training is not validation-label-blind"
        )
    if fold_schema_version != expected_fold_schema_version:
        raise UnavailableForComparison("provider fold schema mismatch")
    if "prediction" not in prediction:
        raise UnavailableForComparison("provider prediction column is missing")
    actual_key = _kst_key(prediction)
    expected_key = _kst_key(expected_keys)
    if actual_key.duplicated().any():
        raise UnavailableForComparison("provider prediction has duplicate key")
    values = pd.to_numeric(prediction["prediction"], errors="coerce").to_numpy(
        dtype=np.float64
    )
    if not np.isfinite(values).all():
        raise UnavailableForComparison("provider prediction is non-finite")
    actual_index = pd.MultiIndex.from_frame(actual_key)
    expected_index = pd.MultiIndex.from_frame(expected_key)
    missing = expected_index.difference(actual_index)
    extra = actual_index.difference(expected_index)
    if len(missing) or len(extra):
        raise UnavailableForComparison(
            f"provider key coverage mismatch: missing={len(missing)}, "
            f"extra={len(extra)}"
        )
