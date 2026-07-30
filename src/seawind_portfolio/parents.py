"""Exact-import and artifact-independent reconstructed parent contracts."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import pandas as pd

from .contracts import CandidatePolicyRecord, DecisionOutcome, PolicyStatus
from .hashing import file_sha256
from .jsonio import canonical_json_bytes

PARENT_KEY = ("target", "fold_id", "forecast_kst_dtm")


class ParentLineageType(str, Enum):
    EXACT_IMPORTED = "EXACT_IMPORTED"
    RECONSTRUCTED_EXACT_POLICY = "RECONSTRUCTED_EXACT_POLICY"
    RECONSTRUCTED_APPROXIMATION = "RECONSTRUCTED_APPROXIMATION"


class ParentMaterializationError(RuntimeError):
    def __init__(
        self,
        message: str,
        *,
        outcome: DecisionOutcome = DecisionOutcome.UNAVAILABLE_FOR_COMPARISON,
    ) -> None:
        super().__init__(message)
        self.outcome = outcome


@dataclass(frozen=True)
class ParentRequest:
    cycle_id: str
    expected_oof_keys: pd.DataFrame
    exact_package_root: Path | None
    reconstructed_oof_path: Path | None
    reconstructed_test_path: Path | None
    exact_policy_reconstructible: bool
    code_commit: str
    environment_lock_hash: str
    feature_schema_hash: str
    fold_schema_version: str
    scorer_version: str
    original_run_id: str


@dataclass(frozen=True)
class ParentMaterialization:
    policy: CandidatePolicyRecord
    lineage_type: ParentLineageType
    source_manifest_hash: str
    oof_path: Path
    test_path: Path
    exact_anchor_delta_status: str


def _read_frame(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    raise ParentMaterializationError(f"unsupported prediction file: {path}")


def _normalized_keys(frame: pd.DataFrame) -> pd.DataFrame:
    missing = sorted(set(PARENT_KEY) - set(frame.columns))
    if missing:
        raise ParentMaterializationError(
            f"parent OOF missing key columns: {missing}"
        )
    result = frame.loc[:, PARENT_KEY].copy()
    result["forecast_kst_dtm"] = pd.to_datetime(
        result["forecast_kst_dtm"], errors="raise"
    ).dt.strftime("%Y-%m-%d %H:%M:%S")
    if result.duplicated(list(PARENT_KEY)).any():
        raise ParentMaterializationError("parent OOF has duplicate keys")
    return result.sort_values(list(PARENT_KEY)).reset_index(drop=True)


def _assert_full_coverage(oof: Path, expected: pd.DataFrame) -> None:
    actual_keys = _normalized_keys(_read_frame(oof))
    expected_keys = _normalized_keys(expected)
    if not actual_keys.equals(expected_keys):
        comparison = expected_keys.merge(
            actual_keys,
            on=list(PARENT_KEY),
            how="outer",
            indicator=True,
        )
        counts = comparison["_merge"].value_counts().to_dict()
        raise ParentMaterializationError(
            "UNAVAILABLE_FOR_COMPARISON: parent OOF does not have exact full "
            f"coverage and parent fill is forbidden: {counts}"
        )


def _validate_exact_package(root: Path) -> tuple[Path, Path, str]:
    manifest_path = root / "manifest.json"
    required = {
        "oof_predictions.parquet",
        "test_predictions.parquet",
        "code_config_lock.json",
    }
    if not manifest_path.is_file():
        raise ParentMaterializationError("exact package manifest is missing")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    files = manifest.get("files", {})
    missing = sorted(
        name for name in required if name not in files or not (root / name).is_file()
    )
    if not manifest.get("signed") or missing:
        raise ParentMaterializationError(
            f"exact package is unsigned or incomplete: {missing}"
        )
    for name, expected_hash in files.items():
        path = root / name
        if not path.is_file() or file_sha256(path) != expected_hash:
            raise ParentMaterializationError(
                f"exact package hash mismatch: {name}"
            )
    return (
        root / "oof_predictions.parquet",
        root / "test_predictions.parquet",
        file_sha256(manifest_path),
    )


def materialize_parent(request: ParentRequest) -> ParentMaterialization:
    if request.exact_package_root is not None:
        oof_path, test_path, source_hash = _validate_exact_package(
            Path(request.exact_package_root)
        )
        lineage = ParentLineageType.EXACT_IMPORTED
        exact_delta_status = "AVAILABLE_EXACT_ANCHOR"
    else:
        if (
            request.reconstructed_oof_path is None
            or request.reconstructed_test_path is None
        ):
            raise ParentMaterializationError(
                "no exact package and reconstructed parent artifacts are unavailable"
            )
        oof_path = Path(request.reconstructed_oof_path)
        test_path = Path(request.reconstructed_test_path)
        if not oof_path.is_file() or not test_path.is_file():
            raise ParentMaterializationError(
                "reconstructed parent OOF/test artifact is unavailable"
            )
        lineage = (
            ParentLineageType.RECONSTRUCTED_EXACT_POLICY
            if request.exact_policy_reconstructible
            else ParentLineageType.RECONSTRUCTED_APPROXIMATION
        )
        source_contract = {
            "lineage_type": lineage.value,
            "code_commit": request.code_commit,
            "environment_lock_hash": request.environment_lock_hash,
            "feature_schema_hash": request.feature_schema_hash,
            "fold_schema_version": request.fold_schema_version,
            "scorer_version": request.scorer_version,
            "oof_file_sha256": file_sha256(oof_path),
            "test_file_sha256": file_sha256(test_path),
        }
        source_hash = hashlib.sha256(
            canonical_json_bytes(source_contract)
        ).hexdigest()
        exact_delta_status = "UNAVAILABLE_EXACT_ANCHOR"

    _assert_full_coverage(oof_path, request.expected_oof_keys)
    oof_hash = file_sha256(oof_path)
    test_hash = file_sha256(test_path)
    policy_contract = {
        "cycle_id": request.cycle_id,
        "lineage_type": lineage.value,
        "source_manifest_hash": source_hash,
        "oof_hash": oof_hash,
        "test_hash": test_hash,
        "target_scope": sorted(
            request.expected_oof_keys["target"].astype(str).unique()
        ),
    }
    frozen_policy_hash = hashlib.sha256(
        canonical_json_bytes(policy_contract)
    ).hexdigest()
    policy_id = (
        f"parent_{request.cycle_id}_{lineage.value.lower()}_"
        f"{frozen_policy_hash[:12]}"
    )
    if policy_id == request.original_run_id:
        raise ParentMaterializationError(
            "reconstructed lineage cannot reuse the historical run_id"
        )
    policy = CandidatePolicyRecord(
        candidate_policy_id=policy_id,
        candidate_policy_hash=frozen_policy_hash,
        cycle_id=request.cycle_id,
        hypothesis_id=f"PARENT_{lineage.value}",
        parent_policy_id="IMMUTABLE_V93_BENCHMARK",
        role="CYCLE_PARENT",
        target_scope=tuple(policy_contract["target_scope"]),
        component_artifact_ids=(
            f"oof_{oof_hash[:16]}",
            f"test_{test_hash[:16]}",
        ),
        nested_artifact_ids=(f"oof_{oof_hash[:16]}",),
        dual_protocol_artifact_ids=(),
        diagnostic_artifact_ids=(f"source_manifest_{source_hash[:16]}",),
        seed_aggregation_contract="FROZEN_PARENT_POLICY",
        required_artifact_roles_hash=hashlib.sha256(
            b"PARENT_OOF_AND_TEST"
        ).hexdigest(),
        frozen_policy_hash=frozen_policy_hash,
        comparison_policy_id="IMMUTABLE_V93_BENCHMARK",
        status=PolicyStatus.SEALED,
    )
    return ParentMaterialization(
        policy=policy,
        lineage_type=lineage,
        source_manifest_hash=source_hash,
        oof_path=oof_path,
        test_path=test_path,
        exact_anchor_delta_status=exact_delta_status,
    )

