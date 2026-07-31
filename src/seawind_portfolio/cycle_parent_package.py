"""Build an exact inherited-parent package from a sealed prior cycle."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from .hashing import (
    ColumnSchema,
    TableSchema,
    canonical_content_hash,
    file_sha256,
)

PARENT_KEY = ("target", "fold_id", "forecast_kst_dtm")
OOF_COLUMNS = (
    "protocol_id",
    "target",
    "fold_id",
    "forecast_kst_dtm",
    "prediction",
)
TEST_COLUMNS = (*OOF_COLUMNS, "capacity")
OOF_SCHEMA = TableSchema(
    schema_id="CYCLE_PARENT_OOF_V1",
    key_columns=PARENT_KEY,
    columns=(
        ColumnSchema("protocol_id", "string"),
        ColumnSchema("target", "string"),
        ColumnSchema("fold_id", "string"),
        ColumnSchema("forecast_kst_dtm", "timestamp_kst"),
        ColumnSchema("prediction", "float64"),
    ),
)
TEST_SCHEMA = TableSchema(
    schema_id="CYCLE_PARENT_TEST_V1",
    key_columns=PARENT_KEY,
    columns=(
        *OOF_SCHEMA.columns,
        ColumnSchema("capacity", "float64"),
    ),
)


@dataclass(frozen=True)
class CycleParentPackageRequest:
    source_cycle_id: str
    target_cycle_id: str
    expected_policy_id: str
    nested_prediction_paths: tuple[Path, ...]
    test_prediction_path: Path
    policy_path: Path
    decision_path: Path
    full_refit_manifest_path: Path
    full_refit_audit_path: Path
    expected_oof_keys: pd.DataFrame
    output_root: Path
    code_commit: str
    config_hash: str
    environment_lock_hash: str


@dataclass(frozen=True)
class CycleParentPackageResult:
    root: Path
    oof_path: Path
    test_path: Path
    lock_path: Path
    manifest_path: Path
    manifest: dict[str, Any]


def _load_json(path: Path, label: str) -> dict[str, Any]:
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"{label} is unavailable: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{label} must be a JSON object")
    return payload


def _require_nonempty(value: str, label: str) -> str:
    result = str(value).strip()
    if not result:
        raise ValueError(f"{label} is required")
    return result


def _normalized_key(frame: pd.DataFrame) -> pd.DataFrame:
    missing = sorted(set(PARENT_KEY) - set(frame.columns))
    if missing:
        raise ValueError(f"parent prediction is missing keys: {missing}")
    result = frame.loc[:, PARENT_KEY].copy()
    timestamp = pd.to_datetime(result["forecast_kst_dtm"], errors="raise")
    if timestamp.dt.tz is None:
        timestamp = timestamp.dt.tz_localize("Asia/Seoul")
    else:
        timestamp = timestamp.dt.tz_convert("Asia/Seoul")
    result["forecast_kst_dtm"] = timestamp
    if result.duplicated(list(PARENT_KEY)).any():
        raise ValueError("parent prediction contains duplicate keys")
    return result.sort_values(list(PARENT_KEY)).reset_index(drop=True)


def _assert_exact_coverage(
    prediction: pd.DataFrame,
    expected: pd.DataFrame,
) -> None:
    actual_key = _normalized_key(prediction)
    expected_key = _normalized_key(expected)
    if not actual_key.equals(expected_key):
        comparison = expected_key.merge(
            actual_key,
            on=list(PARENT_KEY),
            how="outer",
            indicator=True,
        )
        counts = comparison["_merge"].value_counts().to_dict()
        raise ValueError(
            "parent OOF does not have exact full coverage and fill is "
            f"forbidden: {counts}"
        )


def _prediction_value_column(frame: pd.DataFrame) -> str:
    available = [
        column
        for column in ("final_prediction", "prediction")
        if column in frame.columns
    ]
    if len(available) != 1:
        raise ValueError(
            "parent source must expose exactly one final prediction column"
        )
    return available[0]


def _normalize_oof(paths: tuple[Path, ...]) -> pd.DataFrame:
    if not paths:
        raise ValueError("nested parent prediction paths are required")
    parts: list[pd.DataFrame] = []
    for path in paths:
        path = Path(path)
        if not path.is_file():
            raise ValueError(f"nested parent prediction is unavailable: {path}")
        source = pd.read_parquet(path)
        value_column = _prediction_value_column(source)
        missing = sorted(set(OOF_COLUMNS[:-1]) - set(source.columns))
        if missing:
            raise ValueError(f"nested parent prediction missing columns: {missing}")
        part = source.loc[:, [*OOF_COLUMNS[:-1], value_column]].rename(
            columns={value_column: "prediction"}
        )
        parts.append(part)
    result = pd.concat(parts, ignore_index=True)
    result["prediction"] = pd.to_numeric(
        result["prediction"], errors="raise"
    ).astype("float64")
    _normalized_key(result)
    return result.loc[:, OOF_COLUMNS]


def _normalize_test(path: Path) -> pd.DataFrame:
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"test parent prediction is unavailable: {path}")
    source = pd.read_parquet(path)
    value_column = _prediction_value_column(source)
    required = set(TEST_COLUMNS[:-2]) | {"capacity"}
    missing = sorted(required - set(source.columns))
    if missing:
        raise ValueError(f"test parent prediction missing columns: {missing}")
    result = source.loc[
        :, [*TEST_COLUMNS[:-2], value_column, "capacity"]
    ].rename(columns={value_column: "prediction"})
    result["prediction"] = pd.to_numeric(
        result["prediction"], errors="raise"
    ).astype("float64")
    result["capacity"] = pd.to_numeric(
        result["capacity"], errors="raise"
    ).astype("float64")
    _normalized_key(result)
    return result.loc[:, TEST_COLUMNS]


def _validate_provenance(
    request: CycleParentPackageRequest,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    policy = _load_json(request.policy_path, "candidate policy")
    decision = _load_json(request.decision_path, "Stage 4 decision")
    refit = _load_json(request.full_refit_manifest_path, "full-refit manifest")
    audit = _load_json(request.full_refit_audit_path, "full-refit audit")
    expected_policy = _require_nonempty(
        request.expected_policy_id, "approved policy ID"
    )
    if policy.get("candidate_policy_id") != expected_policy:
        raise ValueError("candidate policy does not match approved policy")
    if policy.get("status") != "SEALED":
        raise ValueError("approved policy is not sealed")
    if decision.get("decision_outcome") != "CYCLE_APPROVED":
        raise ValueError("source Stage 4 decision is not CYCLE_APPROVED")
    if decision.get("next_parent_policy_id") != expected_policy:
        raise ValueError("Stage 4 next parent does not match approved policy")
    if refit.get("source_candidate_policy_id") != expected_policy:
        raise ValueError("full-refit source does not match approved policy")
    if audit.get("source_candidate_policy_id") != expected_policy:
        raise ValueError("full-refit audit does not match approved policy")
    audit_passed = audit.get("passed", audit.get("status") == "PASS")
    if audit_passed is not True:
        raise ValueError("full-refit independent audit did not pass")
    if refit.get("frozen_policy_hash") != policy.get("frozen_policy_hash"):
        raise ValueError("full-refit frozen policy hash mismatch")
    expected_test_hash = refit.get("test_prediction_file_sha256")
    if expected_test_hash != file_sha256(request.test_prediction_path):
        raise ValueError("full-refit test prediction hash mismatch")
    return policy, decision, refit, audit


def build_exact_parent_package(
    request: CycleParentPackageRequest,
) -> CycleParentPackageResult:
    """Create a hash-locked package consumable by ``materialize_parent``."""

    _require_nonempty(request.source_cycle_id, "source cycle ID")
    _require_nonempty(request.target_cycle_id, "target cycle ID")
    code_commit = _require_nonempty(request.code_commit, "code commit")
    config_hash = _require_nonempty(request.config_hash, "config hash")
    environment_hash = _require_nonempty(
        request.environment_lock_hash, "environment lock hash"
    )
    policy, decision, refit, audit = _validate_provenance(request)
    oof = _normalize_oof(request.nested_prediction_paths)
    _assert_exact_coverage(oof, request.expected_oof_keys)
    test = _normalize_test(request.test_prediction_path)

    output_root = Path(request.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    oof_path = output_root / "oof_predictions.parquet"
    test_path = output_root / "test_predictions.parquet"
    lock_path = output_root / "code_config_lock.json"
    manifest_path = output_root / "manifest.json"
    oof.to_parquet(oof_path, index=False)
    test.to_parquet(test_path, index=False)

    source_paths = (
        *request.nested_prediction_paths,
        request.test_prediction_path,
        request.policy_path,
        request.decision_path,
        request.full_refit_manifest_path,
        request.full_refit_audit_path,
    )
    lock = {
        "source_cycle_id": request.source_cycle_id,
        "target_cycle_id": request.target_cycle_id,
        "source_candidate_policy_id": request.expected_policy_id,
        "frozen_policy_hash": policy["frozen_policy_hash"],
        "code_commit": code_commit,
        "config_hash": config_hash,
        "environment_lock_hash": environment_hash,
        "source_file_sha256": {
            str(Path(path)): file_sha256(Path(path)) for path in source_paths
        },
    }
    lock_path.write_text(
        json.dumps(lock, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    files = {
        path.name: file_sha256(path)
        for path in (oof_path, test_path, lock_path)
    }
    content_hashes = {
        oof_path.name: canonical_content_hash(oof, OOF_SCHEMA),
        test_path.name: canonical_content_hash(test, TEST_SCHEMA),
    }
    manifest: dict[str, Any] = {
        "package_id": (
            f"{request.target_cycle_id}_exact_parent_"
            f"{request.expected_policy_id}"
        ),
        "signed": True,
        "source_cycle_id": request.source_cycle_id,
        "target_cycle_id": request.target_cycle_id,
        "source_candidate_policy_id": request.expected_policy_id,
        "source_decision_hash": decision["decision_hash"],
        "frozen_policy_hash": policy["frozen_policy_hash"],
        "source_full_refit_run_id": refit.get("full_refit_run_id"),
        "source_audit_id": audit.get("audit_id"),
        "files": files,
        "canonical_content_hashes": content_hashes,
        "oof_row_count": len(oof),
        "test_row_count": len(test),
    }
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return CycleParentPackageResult(
        root=output_root,
        oof_path=oof_path,
        test_path=test_path,
        lock_path=lock_path,
        manifest_path=manifest_path,
        manifest=manifest,
    )


__all__ = [
    "CycleParentPackageRequest",
    "CycleParentPackageResult",
    "build_exact_parent_package",
]
