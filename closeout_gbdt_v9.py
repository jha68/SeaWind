from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from audit_gbdt_v9_sources import FEATURE_ENTRY_COLUMNS, SOURCE_INVENTORY_COLUMNS
from compose_gbdt_v9 import PORTFOLIO_SUMMARY_COLUMNS
from confirm_gbdt_v9 import (
    CONFIRMATION_NAME,
    FROZEN_CONFIRMATION_SEED,
    load_signed_task7_evidence,
    recompute_confirmation_from_task7,
    validate_confirmation_result,
)
from evaluate_gbdt_v9 import (
    _DIAGNOSTIC_FILE_SCHEMAS,
    evaluate_standalone_gate,
    load_forward_selection,
    load_standalone_diagnostics,
)
from features_gbdt_v2 import TARGET_COLS, build_feature_bundle
from features_gbdt_v9 import (
    build_v9_bundle,
    materialize_v9_candidate_target_schema,
)
from gbdt_v9 import (
    V9Contract,
    canonical_sha256,
    load_v9_catalog,
    load_v9_contract,
    load_v9_mos_contract,
)
from mos_gbdt_v9 import MOS_COLUMNS, augment_with_mos, load_mos_artifact
from train_gbdt_v9 import (
    SIGNATURE_FIELDS,
    _load_external_source_frames,
    _signature_hash,
    authorize_c6,
    verify_c6_authorization,
)


ROOT = Path(__file__).resolve().parent
CLOSEOUT_NAME = "gbdt_v9_closeout.md"
CLOSEOUT_MANIFEST_NAME = "gbdt_v9_closeout_manifest.json"
BUDGET_RECONCILIATION_NAME = "gbdt_v9_budget_reconciliation.json"
EXECUTION_AUDIT_NAME = "gbdt_v9_execution_audit.json"
CLOSEOUT_GATE_KEYS = (
    "surface",
    "native_replay",
    "source_fusion",
    "f3_confirmation",
    "portfolio",
    "confirmation",
    "provenance",
)
SELECTED_IDENTITY_FIELDS = (
    "selected_candidate_id",
    "selected_candidate_run_id",
    "selected_parent_id",
    "selected_parent_run_id",
    "candidate_policy",
    "candidate_lineage_sha256",
)
_SURFACE_REPORTS = {"gbdt_v9_surface_decision.json"}
_FORWARD_REPORTS = _SURFACE_REPORTS | {"gbdt_v9_forward_selection.json"}
_STANDALONE_REPORTS = _FORWARD_REPORTS | {
    "gbdt_v9_standalone_summary.json",
    "gbdt_v9_standalone_metrics.csv",
    "gbdt_v9_ficr_migration.csv",
}
_PORTFOLIO_REPORTS = _STANDALONE_REPORTS | {
    "gbdt_v9_portfolio_summary.json",
    "gbdt_v9_portfolio_metrics.csv",
    "gbdt_v9_confirmation.json",
    EXECUTION_AUDIT_NAME,
    BUDGET_RECONCILIATION_NAME,
}
_PROVENANCE_REPORTS = _PORTFOLIO_REPORTS | {
    "gbdt_v9_integrity_audit.json",
    "gbdt_v9_source_inventory.csv",
    "gbdt_v9_feature_inventory.csv",
    "gbdt_v9_submission_provenance.json",
}
PROVENANCE_REQUIRED_FIELDS = (
    "source_location",
    "collection_method",
    "collection_timestamp",
    "availability_issue_evidence",
    "license_terms_evidence",
    "issue_fallback_collection_code",
    "preprocessing_code",
    "environment_lock",
    "raw_or_reconstructible_files",
    "test_feature_artifact",
    "test_feature_schema",
    "selected_candidate_lineage",
    "canonical_sample_test_keys",
    "test_feature_rebuild_recipe",
    "deterministic_test_feature_hash",
)
_SOURCE_FIELDS = PROVENANCE_REQUIRED_FIELDS[:6]
_SHA256 = re.compile(r"[0-9a-f]{64}")
_REBUILD_CODE_PATHS = (
    "features_gbdt_v2.py",
    "features_gbdt_v9.py",
    "train_gbdt_v9.py",
)
_C6_REBUILD_CODE_PATHS = (*_REBUILD_CODE_PATHS, "mos_gbdt_v9.py")
_TASK7_C6_EVIDENCE_FIELDS = {
    "c6_branch_state",
    "c6_authorization_sha256",
    "c6_pipeline_sha256",
    "availability_ablation_sha256",
    "actual_c6_f3_identity_sha256",
    "ablated_signature_sha256",
    "ablated_prediction_sha256",
    "ablated_model_hashes_sha256",
}
_NATIVE_RAW_PATHS = (
    "open/train/train_labels.csv",
    "open/train/gfs_train.csv",
    "open/train/ldaps_train.csv",
    "open/test/gfs_test.csv",
    "open/test/ldaps_test.csv",
    "open/sample_submission.csv",
    "open/info.xlsx",
)


def _jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if pd.isna(value) if not isinstance(value, (list, tuple, dict)) else False:
        return None
    return value.item() if hasattr(value, "item") else value


def _present(value: Any) -> bool:
    if value is None or value is False:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, Mapping):
        return bool(value) and all(_present(item) for item in value.values())
    if isinstance(value, (list, tuple, set)):
        return bool(value) and all(_present(item) for item in value)
    try:
        return not bool(pd.isna(value))
    except (TypeError, ValueError):
        return True


def _valid_collection_timestamp(value: Any) -> bool:
    if not _present(value):
        return False
    try:
        parsed = pd.Timestamp(value)
    except (TypeError, ValueError):
        return False
    return parsed.tzinfo is not None


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _tracked_rebuild_code_hashes(
    root: Path, *, include_mos: bool = False
) -> dict[str, str]:
    rebuild_paths = _C6_REBUILD_CODE_PATHS if include_mos else _REBUILD_CODE_PATHS
    try:
        tracked = subprocess.run(
            ["git", "-C", str(root), "ls-files", "--error-unmatch", *rebuild_paths],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError) as error:
        raise ValueError("internal rebuild tracked code cannot be resolved") from error
    if set(tracked.stdout.splitlines()) != set(rebuild_paths):
        raise ValueError("internal rebuild tracked code set is incomplete")
    hashes: dict[str, str] = {}
    for relative in rebuild_paths:
        path = root / relative
        try:
            committed = subprocess.run(
                ["git", "-C", str(root), "show", f"HEAD:{relative}"],
                check=True,
                capture_output=True,
            ).stdout
        except (OSError, subprocess.CalledProcessError) as error:
            raise ValueError(
                f"internal rebuild tracked code cannot load HEAD:{relative}"
            ) from error
        if not path.is_file() or hashlib.sha256(committed).hexdigest() != _file_sha256(
            path
        ):
            raise ValueError(
                f"internal rebuild tracked code differs from HEAD: {relative}"
            )
        hashes[relative] = _file_sha256(path)
    return hashes


def _has_symlink_component(path: Path, root: Path) -> bool:
    current = root
    try:
        relative = path.relative_to(root)
    except ValueError:
        return True
    for part in relative.parts:
        current /= part
        if current.is_symlink():
            return True
    return False


def _load_json_object(path: Path, label: str) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"{label} is not valid JSON") from error
    if not isinstance(payload, dict):
        raise ValueError(f"{label} must be a JSON object")
    return payload


def _validated_schema(schema: Mapping[str, Any]) -> list[dict[str, Any]]:
    if schema.get("version") != "gbdt_v9_test_feature_schema_v1":
        raise ValueError("test_feature_schema version is invalid")
    if schema.get("config_sha256") != canonical_sha256(schema):
        raise ValueError("test_feature_schema config_sha256 mismatch")
    columns = schema.get("columns")
    if not isinstance(columns, list) or not columns:
        raise ValueError("test_feature_schema columns must be non-empty")
    result: list[dict[str, Any]] = []
    names: list[str] = []
    for column in columns:
        if not isinstance(column, Mapping) or set(column) != {
            "name",
            "dtype",
            "allow_nan",
        }:
            raise ValueError("test_feature_schema column integrity failure")
        name = column.get("name")
        dtype = column.get("dtype")
        allow_nan = column.get("allow_nan")
        if (
            not isinstance(name, str)
            or not name
            or not isinstance(dtype, str)
            or not dtype
            or not isinstance(allow_nan, bool)
        ):
            raise ValueError("test_feature_schema column value is invalid")
        names.append(name)
        result.append(dict(column))
    if len(set(names)) != len(names):
        raise ValueError("test_feature_schema columns must be unique")
    return result


def recompute_test_feature_sha256(
    test_features: pd.DataFrame,
    test_feature_schema: Mapping[str, Any],
) -> str:
    """Hash canonical test features only after enforcing their signed schema."""

    if not isinstance(test_features, pd.DataFrame):
        raise TypeError("test_features must be a pandas DataFrame")
    if not isinstance(test_feature_schema, Mapping):
        raise TypeError("test_feature_schema must be a mapping")
    columns = _validated_schema(test_feature_schema)
    names = [str(column["name"]) for column in columns]
    if list(test_features.columns) != names:
        raise ValueError("test_feature artifact columns do not exactly match schema")
    for column in columns:
        name = str(column["name"])
        series = test_features[name]
        if str(series.dtype) != column["dtype"]:
            raise ValueError(f"test_feature dtype mismatch for {name}")
        if not pd.api.types.is_numeric_dtype(series.dtype):
            raise ValueError(f"test_feature {name} must be numeric")
        values = series.to_numpy(dtype="float64", na_value=np.nan)
        if np.isinf(values).any():
            raise ValueError(f"test_feature {name} must be finite or allowed NaN")
        if not bool(column["allow_nan"]) and np.isnan(values).any():
            raise ValueError(f"test_feature {name} contains disallowed NaN")
    digest = hashlib.sha256()
    digest.update(str(test_feature_schema["config_sha256"]).encode("ascii"))
    digest.update(str(len(test_features)).encode("ascii"))
    row_hashes = pd.util.hash_pandas_object(
        test_features[names], index=False, categorize=True
    )
    digest.update(row_hashes.to_numpy(dtype="uint64", copy=False).tobytes())
    return digest.hexdigest()


def _canonical_evidence_entry(root: Path, path: Path, label: str) -> dict[str, Any]:
    root = Path(root).absolute()
    path = Path(path).absolute()
    if (
        _has_symlink_component(path, root)
        or not path.is_file()
        or path.parent == path
    ):
        raise FileNotFoundError(f"canonical C6 MOS {label} is missing or symlinked")
    try:
        relative = path.relative_to(root).as_posix()
    except ValueError as error:
        raise ValueError(f"canonical C6 MOS {label} is outside repository root") from error
    return {
        "path": relative,
        "sha256": _file_sha256(path),
        "size_bytes": path.stat().st_size,
    }


def _load_c6_json(path: Path, label: str) -> dict[str, Any]:
    payload = _load_json_object(path, label)
    if payload.get("config_sha256") != canonical_sha256(payload):
        raise ValueError(f"{label} self-hash mismatch")
    return payload


def _validated_task7_c6_evidence(value: Any) -> dict[str, Any]:
    if not isinstance(value, Mapping) or set(value) != _TASK7_C6_EVIDENCE_FIELDS:
        raise ValueError("signed Task 7 C6 evidence has an incomplete shape")
    evidence = dict(value)
    if evidence.get("c6_branch_state") != "PROMOTION_ELIGIBLE":
        raise ValueError("signed Task 7 C6 evidence is not PROMOTION_ELIGIBLE")
    for field in _TASK7_C6_EVIDENCE_FIELDS - {"c6_branch_state"}:
        if not isinstance(evidence.get(field), str) or _SHA256.fullmatch(
            str(evidence[field])
        ) is None:
            raise ValueError(f"signed Task 7 C6 evidence has invalid {field}")
    return evidence


def _reconcile_strict_c6_task7_artifact_hashes(
    *,
    root: Path,
    artifact_root: Path,
    c6_output_root: Path,
    authorization: Any,
    descriptive_ablation: Mapping[str, Any],
    signed_task7_c6_evidence: Mapping[str, Any],
) -> dict[str, str]:
    """Rebuild strict Task 6 identities and bind them to signed Task 7."""

    import compose_gbdt_v9 as composer
    import train_gbdt_v9 as trainer

    signed = _validated_task7_c6_evidence(signed_task7_c6_evidence)
    try:
        parent_f3 = trainer._load_signed_parent_f3(authorization)
        actual_f3, identity = composer._load_strict_actual_c6_f3(
            authorization,
            root=Path(root),
            artifact_root=Path(artifact_root),
            c6_output_root=Path(c6_output_root),
        )
        _recomputed_ablation, signature = (
            composer._load_strict_persisted_c6_ablation(
                Path(c6_output_root),
                root=Path(root),
                authorization=authorization,
                parent_f3=parent_f3,
                primary_f3=actual_f3,
                actual_c6_identity=identity,
                descriptive_ablation=descriptive_ablation,
            )
        )
    except Exception as error:
        raise ValueError(
            "current strict Task 6 C6 actual/ablated artifact graph is invalid"
        ) from error
    model_hashes = signature.get("model_sha256") if isinstance(
        signature, Mapping
    ) else None
    if (
        not isinstance(identity, Mapping)
        or identity.get("config_sha256") != canonical_sha256(identity)
        or not isinstance(signature, Mapping)
        or signature.get("config_sha256") != canonical_sha256(signature)
        or not isinstance(signature.get("prediction_sha256"), str)
        or _SHA256.fullmatch(str(signature["prediction_sha256"])) is None
        or not isinstance(model_hashes, Mapping)
        or set(model_hashes) != set(TARGET_COLS)
        or any(
            not isinstance(model_hashes[target], str)
            or _SHA256.fullmatch(str(model_hashes[target])) is None
            for target in TARGET_COLS
        )
    ):
        raise ValueError("current strict Task 6 C6 identity hashes are invalid")
    current = {
        "actual_c6_f3_identity_sha256": str(identity["config_sha256"]),
        "ablated_signature_sha256": str(signature["config_sha256"]),
        "ablated_prediction_sha256": str(signature["prediction_sha256"]),
        "ablated_model_hashes_sha256": canonical_sha256(
            {"model_sha256": dict(model_hashes)}
        ),
    }
    for field, current_hash in current.items():
        if signed.get(field) != current_hash:
            raise ValueError(
                f"current strict Task 6 {field} differs from signed Task 7"
            )
    return current


def _verify_exact_c6_mos_artifact_tree(artifact_root: Path) -> None:
    root = Path(artifact_root)
    if root.is_symlink() or not root.is_dir():
        raise FileNotFoundError("canonical C6 MOS artifact tree is missing or symlinked")
    expected_directories = {
        Path("G12-F3"),
        Path("G3-F3"),
        Path("G12-F3/kpx_group_1"),
        Path("G12-F3/kpx_group_2"),
        Path("G3-F3/kpx_group_3"),
    }
    expected_files = {
        directory / filename
        for directory in expected_directories
        if directory.name in TARGET_COLS
        for filename in ("artifact.json", "model.txt")
    }
    entries = tuple(root.rglob("*"))
    if any(path.is_symlink() for path in entries):
        raise ValueError("canonical C6 MOS artifact tree contains a symlink")
    actual_directories = {
        path.relative_to(root) for path in entries if path.is_dir()
    }
    actual_files = {path.relative_to(root) for path in entries if path.is_file()}
    if (
        actual_directories != expected_directories
        or actual_files != expected_files
        or len(entries) != len(expected_directories) + len(expected_files)
    ):
        raise ValueError("canonical C6 MOS artifact tree has unexpected extra entries")


def _load_c6_mos_artifact_fail_closed(directory: Path, target: str) -> Any:
    try:
        return load_mos_artifact(directory)
    except Exception as error:
        raise ValueError(
            f"canonical C6 MOS artifact structure is invalid for {target}"
        ) from error


def _load_canonical_c6_mos_artifacts(
    root: Path,
    *,
    selected_parent_id: str,
    selected_parent_run_id: str,
    signed_task7_c6_evidence: Mapping[str, Any],
) -> tuple[Any, Any, dict[str, Any], dict[str, Any]]:
    """Load only the canonical authorized Task 6 MOS refits and their lineage."""

    root = Path(root).absolute()
    signed_c6 = _validated_task7_c6_evidence(signed_task7_c6_evidence)
    if selected_parent_id not in {"C4", "C5"}:
        raise ValueError("C6 selected parent must be C4 or C5")
    analysis_root = root / "reports/analysis_runs"
    artifact_root = root / "reports/artifacts"
    selection_path = analysis_root / "gbdt_v9_forward_selection.json"
    surface_path = analysis_root / "gbdt_v9_surface_decision.json"
    for path, label in (
        (selection_path, "forward selection"),
        (surface_path, "surface decision"),
    ):
        if _has_symlink_component(path, root) or not path.is_file():
            raise FileNotFoundError(f"canonical C6 MOS {label} artifact is missing")
    contract = load_v9_contract(root / "configs/gbdt_v9_contract.json")
    catalog = load_v9_catalog(
        root / "configs/gbdt_v9_candidate_catalog.json", contract
    )
    c6_candidate = catalog.by_id("C6")
    parent_candidate = catalog.by_id(selected_parent_id)
    if (
        c6_candidate.run_id != "v9_lgb_full_mos"
        or parent_candidate.run_id != selected_parent_run_id
    ):
        raise ValueError("C6 selected parent/run differs from the frozen catalog")

    authorization = verify_c6_authorization(
        authorize_c6(
            selection_path,
            root=root,
            artifact_root=artifact_root,
            surface_decision=surface_path,
        )
    )
    if authorization.selected_parent_id != selected_parent_id:
        raise PermissionError("C6 MOS authorization differs from selected Task 7 parent")
    if (
        authorization.authorization_sha256
        != signed_c6["c6_authorization_sha256"]
    ):
        raise PermissionError(
            "current C6 MOS authorization differs from signed Task 7 evidence"
        )

    mos_contract = load_v9_mos_contract(root / "configs/gbdt_v9_mos_contract.json")
    if (
        tuple(mos_contract.columns) != MOS_COLUMNS
        or mos_contract.test_prediction_mode != "full_historical_refit"
    ):
        raise ValueError("C6 MOS test refit contract differs from the frozen contract")

    output_root = artifact_root / "gbdt_v9_c6_mos"
    pipeline_path = output_root / "gbdt_v9_c6_pipeline.json"
    pipeline = _load_c6_json(pipeline_path, "canonical C6 MOS pipeline")
    pipeline_fields = {
        "version",
        "candidate_id",
        "run_id",
        "fold_artifacts",
        "authorization_sha256",
        "selected_parent_id",
        "fit_ledger",
        "availability_ablation_sha256",
        "config_sha256",
    }
    if (
        set(pipeline) != pipeline_fields
        or pipeline.get("version") != "gbdt_v9_c6_pipeline_v1"
        or pipeline.get("candidate_id") != "C6"
        or pipeline.get("run_id") != c6_candidate.run_id
        or pipeline.get("fold_artifacts") != len(TARGET_COLS)
        or pipeline.get("authorization_sha256")
        != authorization.authorization_sha256
        or pipeline.get("selected_parent_id") != selected_parent_id
    ):
        raise ValueError("canonical C6 MOS pipeline lineage is stale or invalid")
    if pipeline["config_sha256"] != signed_c6["c6_pipeline_sha256"]:
        raise ValueError("current C6 MOS pipeline differs from signed Task 7 evidence")
    ablation_path = output_root / "gbdt_v9_c6_availability_ablation.json"
    ablation = _load_c6_json(ablation_path, "canonical C6 MOS ablation")
    if pipeline.get("availability_ablation_sha256") != ablation.get(
        "config_sha256"
    ):
        raise ValueError("canonical C6 MOS pipeline ablation binding is stale")
    if (
        ablation["config_sha256"]
        != signed_c6["availability_ablation_sha256"]
    ):
        raise ValueError("current C6 MOS ablation differs from signed Task 7 evidence")
    strict_task6_hashes = _reconcile_strict_c6_task7_artifact_hashes(
        root=root,
        artifact_root=artifact_root,
        c6_output_root=output_root,
        authorization=authorization,
        descriptive_ablation=ablation,
        signed_task7_c6_evidence=signed_c6,
    )

    ledger_path = (
        artifact_root
        / "gbdt_v9_c6_mos_state"
        / authorization.authorization_sha256
        / "fit_ledger.json"
    ).absolute()
    supplied_ledger = pipeline.get("fit_ledger")
    if (
        not isinstance(supplied_ledger, str)
        or not Path(supplied_ledger).is_absolute()
        or Path(supplied_ledger).absolute() != ledger_path
    ):
        raise ValueError("canonical C6 MOS pipeline fit-ledger path is stale")
    ledger_entry = _canonical_evidence_entry(root, ledger_path, "fit ledger")

    artifacts: dict[str, Any] = {}
    artifact_lineage: dict[str, Any] = {}
    _verify_exact_c6_mos_artifact_tree(output_root / "mos_artifacts")
    for target in TARGET_COLS:
        fold_id = "G3-F3" if target == "kpx_group_3" else "G12-F3"
        directory = output_root / "mos_artifacts" / fold_id / target
        artifact_json = directory / "artifact.json"
        model_path = directory / "model.txt"
        artifact_entry = _canonical_evidence_entry(
            root, artifact_json, f"{target} artifact"
        )
        model_entry = _canonical_evidence_entry(root, model_path, f"{target} model")
        artifact = _load_c6_mos_artifact_fail_closed(directory, target)
        if (
            artifact.target != target
            or artifact.outer_fold.fold_id != fold_id
            or artifact.contract_sha256 != mos_contract.config_sha256
            or Path(str(artifact.ledger_path)).absolute() != ledger_path
        ):
            raise ValueError(f"canonical C6 MOS artifact lineage is stale for {target}")
        artifacts[target] = artifact
        artifact_lineage[target] = {
            "fold_id": fold_id,
            "artifact": artifact_entry,
            "model": model_entry,
            "artifact_sha256": artifact.artifact_sha256,
            "model_sha256": artifact.model_sha256,
            "source_binding_sha256": artifact.source_binding_sha256,
            "ledger_reservation_id": artifact.ledger_reservation_id,
            "test_prediction_mode": "full_historical_refit",
        }

    source_manifest = _load_json_object(
        root / "configs/gbdt_v9_feature_manifest.json", "C6 source manifest"
    )
    final_schema = _load_json_object(
        root / "configs/gbdt_v9_final_feature_schema.json", "C6 final schema"
    )
    if (
        source_manifest.get("config_sha256") != canonical_sha256(source_manifest)
        or final_schema.get("config_sha256") != canonical_sha256(final_schema)
    ):
        raise ValueError("canonical C6 MOS source/final-schema manifest is stale")
    lineage: dict[str, Any] = {
        "version": "gbdt_v9_c6_mos_test_lineage_v1",
        "selected_candidate_id": "C6",
        "selected_candidate_run_id": c6_candidate.run_id,
        "selected_parent_id": selected_parent_id,
        "selected_parent_run_id": selected_parent_run_id,
        "authorization_sha256": authorization.authorization_sha256,
        "mos_contract_sha256": mos_contract.config_sha256,
        "source_manifest_sha256": source_manifest.get("config_sha256"),
        "final_schema_sha256": final_schema.get("config_sha256"),
        "mos_columns": list(MOS_COLUMNS),
        "pipeline": _canonical_evidence_entry(root, pipeline_path, "pipeline"),
        "ablation": _canonical_evidence_entry(root, ablation_path, "ablation"),
        "fit_ledger": ledger_entry,
        "artifacts": artifact_lineage,
        "signed_task7_c6_evidence": signed_c6,
        "signed_task7_c6_evidence_sha256": canonical_sha256(signed_c6),
        "strict_task6_artifact_hashes": strict_task6_hashes,
    }
    lineage["config_sha256"] = canonical_sha256(lineage)
    return authorization, mos_contract, artifacts, lineage


def _augment_canonical_c6_test_bundle(
    root: Path,
    bundle: Any,
    *,
    selected_parent_id: str,
    selected_parent_run_id: str,
    signed_task7_c6_evidence: Mapping[str, Any],
) -> tuple[Any, dict[str, Any]]:
    authorization, mos_contract, artifacts, lineage = (
        _load_canonical_c6_mos_artifacts(
            root,
            selected_parent_id=selected_parent_id,
            selected_parent_run_id=selected_parent_run_id,
            signed_task7_c6_evidence=signed_task7_c6_evidence,
        )
    )
    try:
        augmented = augment_with_mos(
            bundle,
            artifacts,
            mos_contract,
            c6_authorization=authorization,
        )
    except Exception as error:
        raise ValueError("canonical C6 MOS augmentation evidence is invalid") from error
    return augmented, lineage


def _c6_target_schema(
    final_schema: Mapping[str, Any],
    parent_id: str,
    target: str,
    mos_contract: Any,
) -> list[dict[str, Any]]:
    declaration = final_schema.get("mos")
    if declaration != {
        "state": "DEFERRED_CONDITIONAL_C6",
        "contract_columns": list(MOS_COLUMNS),
    } or tuple(mos_contract.columns) != MOS_COLUMNS:
        raise ValueError("C6 final schema MOS declaration differs from frozen evidence")
    parent = materialize_v9_candidate_target_schema(final_schema, parent_id, target)
    lineage = list(map(str, mos_contract.feature_sources))
    return [
        *parent,
        *[
            {
                "position": len(parent) + offset,
                "feature": column,
                "dtype": "float64",
                "source_lineage": lineage,
                "block_id": "mos",
            }
            for offset, column in enumerate(MOS_COLUMNS)
        ],
    ]


def _canonical_sample_keys(root: Path) -> pd.DataFrame:
    path = root / "open/sample_submission.csv"
    try:
        sample = pd.read_csv(path, encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError, pd.errors.ParserError) as error:
        raise ValueError("canonical sample/test keys are unavailable") from error
    expected = ["forecast_id", "forecast_kst_dtm", *TARGET_COLS]
    if list(sample.columns) != expected or sample.empty:
        raise ValueError("canonical sample/test keys have invalid schema")
    keys = sample.loc[:, ["forecast_id", "forecast_kst_dtm"]].copy()
    keys["forecast_id"] = keys["forecast_id"].astype(str)
    keys["forecast_kst_dtm"] = pd.to_datetime(
        keys["forecast_kst_dtm"], errors="raise"
    )
    if keys.isna().any().any() or keys.duplicated().any():
        raise ValueError("canonical sample/test keys are null or duplicated")
    return keys


def _canonical_test_surface_sha256(
    keys: pd.DataFrame,
    surfaces: Mapping[str, pd.DataFrame],
    schemas: Mapping[str, Sequence[Mapping[str, Any]]],
    final_schema_sha256: str,
) -> str:
    digest = hashlib.sha256()
    digest.update(final_schema_sha256.encode("ascii"))
    normalized_keys = keys.copy()
    normalized_keys["forecast_kst_dtm"] = normalized_keys[
        "forecast_kst_dtm"
    ].dt.strftime("%Y-%m-%dT%H:%M:%S")
    digest.update(
        pd.util.hash_pandas_object(
            normalized_keys, index=False, categorize=True
        ).to_numpy(dtype="uint64", copy=False).tobytes()
    )
    for target in TARGET_COLS:
        schema = list(schemas[target])
        frame = surfaces[target]
        digest.update(target.encode("ascii"))
        digest.update(canonical_sha256({"schema": schema}).encode("ascii"))
        digest.update(
            pd.util.hash_pandas_object(
                frame, index=False, categorize=True
            ).to_numpy(dtype="uint64", copy=False).tobytes()
        )
    return digest.hexdigest()


def _rebuild_canonical_test_feature_surface(
    root: Path,
    candidate_id: str,
    candidate_run_id: str,
    feature_manifest: Mapping[str, Any],
    final_schema: Mapping[str, Any],
    *,
    selected_parent_id: str | None = None,
    selected_parent_run_id: str | None = None,
    signed_task7_c6_evidence: Mapping[str, Any] | None = None,
) -> tuple[
    dict[str, pd.DataFrame],
    dict[str, list[dict[str, Any]]],
    pd.DataFrame,
    dict[str, Any] | None,
]:
    """Rebuild the selected test surface through the frozen internal pipeline."""

    catalog = load_v9_catalog(
        root / "configs/gbdt_v9_candidate_catalog.json",
        load_v9_contract(root / "configs/gbdt_v9_contract.json"),
    )
    candidate = catalog.by_id(candidate_id)
    if candidate.run_id != candidate_run_id:
        raise ValueError("selected candidate/run differs from frozen catalog")
    rebuild_candidate = candidate
    c6_lineage: dict[str, Any] | None = None
    if candidate_id == "C6":
        if (
            selected_parent_id not in {"C4", "C5"}
            or not isinstance(selected_parent_run_id, str)
            or not selected_parent_run_id
        ):
            raise ValueError("C6 canonical rebuild lacks selected C4/C5 parent lineage")
        rebuild_candidate = catalog.by_id(selected_parent_id)
        if rebuild_candidate.run_id != selected_parent_run_id:
            raise ValueError("C6 selected parent/run differs from frozen catalog")
        mos_contract = load_v9_mos_contract(
            root / "configs/gbdt_v9_mos_contract.json"
        )
        schemas = {
            target: _c6_target_schema(
                final_schema, selected_parent_id, target, mos_contract
            )
            for target in TARGET_COLS
        }
    else:
        schemas = {
            target: materialize_v9_candidate_target_schema(
                final_schema, candidate_id, target
            )
            for target in TARGET_COLS
        }
    native = build_feature_bundle(root / "open")
    source_frames = _load_external_source_frames(root)
    rebuilt = build_v9_bundle(
        native, rebuild_candidate, source_frames, feature_manifest
    )
    if candidate_id == "C6":
        rebuilt, c6_lineage = _augment_canonical_c6_test_bundle(
            root,
            rebuilt,
            selected_parent_id=str(selected_parent_id),
            selected_parent_run_id=str(selected_parent_run_id),
            signed_task7_c6_evidence=_validated_task7_c6_evidence(
                signed_task7_c6_evidence
            ),
        )
    keys = _canonical_sample_keys(root)
    base_keys = rebuilt.base.test_df.loc[
        :, ["forecast_id", "forecast_kst_dtm"]
    ].copy()
    base_keys["forecast_id"] = base_keys["forecast_id"].astype(str)
    base_keys["forecast_kst_dtm"] = pd.to_datetime(
        base_keys["forecast_kst_dtm"], errors="raise"
    )
    if not base_keys.reset_index(drop=True).equals(keys.reset_index(drop=True)):
        raise ValueError("internal rebuild differs from canonical sample/test keys")
    surfaces: dict[str, pd.DataFrame] = {}
    for target in TARGET_COLS:
        schema = schemas[target]
        expected_columns = [str(row["feature"]) for row in schema]
        expected_dtypes = [str(row["dtype"]) for row in schema]
        frame = rebuilt.x_test[target]
        if (
            list(frame.columns) != expected_columns
            or frame.dtypes.astype(str).tolist() != expected_dtypes
            or len(frame) != len(keys)
            or not frame.index.equals(rebuilt.base.test_df.index)
        ):
            raise ValueError(
                f"internal test feature rebuild schema mismatch for {target}"
            )
        numeric = frame.apply(pd.to_numeric, errors="raise")
        values = numeric.to_numpy(dtype=float)
        if np.isinf(values).any():
            raise ValueError(
                f"internal test feature rebuild contains non-finite infinity for {target}"
            )
        non_float_nan = [
            str(row["feature"])
            for row in schema
            if str(row["dtype"]) != "float64"
            and numeric[str(row["feature"])].isna().any()
        ]
        if non_float_nan:
            raise ValueError(
                "internal test feature rebuild has NaN outside the frozen "
                f"float64 native-missing policy: {non_float_nan[:8]}"
            )
        surfaces[target] = frame.reset_index(drop=True)
    return surfaces, schemas, keys, c6_lineage


def _provenance_result(
    *,
    failures: Sequence[str],
    checks: Mapping[str, bool],
    source_count: int,
    contract: V9Contract,
    phase0_sha256: str | None = None,
    inventory_sha256: str | None = None,
    feature_sha256: str | None = None,
    task7_sha256: str | None = None,
    selected_lineage_sha256: str | None = None,
    final_schema_sha256: str | None = None,
    source_manifest_sha256: str | None = None,
    sample_keys_sha256: str | None = None,
    rebuild_recipe_sha256: str | None = None,
    raw_input_binding_sha256: str | None = None,
    c6_mos_lineage_sha256: str | None = None,
) -> dict[str, Any]:
    ordered_failures = list(dict.fromkeys(str(reason) for reason in failures))
    result: dict[str, Any] = {
        "version": "gbdt_v9_submission_provenance_v2",
        "status": "HOLD_PROVENANCE" if ordered_failures else "PASS",
        "source_count": source_count,
        "required_fields": list(PROVENANCE_REQUIRED_FIELDS),
        "checks": {
            field: bool(checks.get(field, False))
            for field in PROVENANCE_REQUIRED_FIELDS
        },
        "failure_reasons": ordered_failures,
        "phase0_audit_sha256": phase0_sha256,
        "source_inventory_file_sha256": inventory_sha256,
        "test_feature_recomputed_sha256": feature_sha256,
        "task7_evidence_sha256": task7_sha256,
        "selected_candidate_lineage_sha256": selected_lineage_sha256,
        "final_feature_schema_sha256": final_schema_sha256,
        "source_manifest_sha256": source_manifest_sha256,
        "sample_test_keys_sha256": sample_keys_sha256,
        "test_feature_rebuild_recipe_sha256": rebuild_recipe_sha256,
        "raw_input_binding_sha256": raw_input_binding_sha256,
        "c6_mos_test_lineage_sha256": c6_mos_lineage_sha256,
        "contract_sha256": contract.config_sha256,
    }
    result["config_sha256"] = canonical_sha256(result)
    return result


def audit_submission_provenance(
    source_inventory: Any,
    artifact_manifest: Mapping[str, Any],
    contract: V9Contract,
) -> dict[str, Any]:
    """Verify the current Phase-0 and submission artifact graph, fail closed."""

    if not isinstance(contract, V9Contract):
        raise TypeError("contract must be a V9Contract")
    if not isinstance(artifact_manifest, Mapping):
        raise TypeError("artifact_manifest must be a mapping")
    failures: list[str] = []
    checks = {field: True for field in PROVENANCE_REQUIRED_FIELDS}
    if not isinstance(source_inventory, (str, os.PathLike, Path)):
        return _provenance_result(
            failures=["source_inventory must be the canonical on-disk Phase0 inventory"],
            checks={field: False for field in PROVENANCE_REQUIRED_FIELDS},
            source_count=0,
            contract=contract,
        )
    inventory_path = Path(source_inventory).absolute()
    if inventory_path.name != "gbdt_v9_source_inventory.csv":
        failures.append("source_inventory path is not canonical")
    try:
        root = inventory_path.parents[2]
    except IndexError:
        root = inventory_path.parent
        failures.append("source_inventory path cannot establish repository root")
    canonical_inventory = root / "reports/analysis_runs/gbdt_v9_source_inventory.csv"
    if inventory_path != canonical_inventory or _has_symlink_component(
        inventory_path, root
    ):
        failures.append("source_inventory path is invalid, unresolved, or symlinked")

    def verify_entry(value: Any, label: str) -> Path | None:
        if not isinstance(value, Mapping):
            failures.append(f"{label} is missing or not an evidence mapping")
            return None
        relative = value.get("path")
        expected_hash = value.get("sha256")
        expected_size = value.get("size_bytes")
        if (
            not isinstance(relative, str)
            or not relative
            or Path(relative).is_absolute()
            or ".." in Path(relative).parts
        ):
            failures.append(f"{label} has an invalid or unresolved evidence path")
            return None
        path = root / relative
        if (
            path.absolute() != path
            or _has_symlink_component(path, root)
            or not path.is_file()
        ):
            failures.append(f"{label} evidence path is missing or symlinked")
            return None
        if not isinstance(expected_hash, str) or _SHA256.fullmatch(expected_hash) is None:
            failures.append(f"{label} has an invalid evidence sha256")
            return None
        if _file_sha256(path) != expected_hash:
            failures.append(f"{label} evidence sha256 mismatch")
            return None
        if not isinstance(expected_size, int) or path.stat().st_size != expected_size:
            failures.append(f"{label} evidence size mismatch")
            return None
        return path

    inventory: pd.DataFrame
    try:
        inventory = pd.read_csv(inventory_path, keep_default_na=False)
    except (OSError, UnicodeDecodeError, pd.errors.ParserError) as error:
        failures.append(f"source_inventory cannot be read: {type(error).__name__}")
        inventory = pd.DataFrame()
    if tuple(inventory.columns) != SOURCE_INVENTORY_COLUMNS:
        failures.append("source_inventory schema integrity failure")
    source_count = len(inventory)
    inventory_sha = _file_sha256(inventory_path) if inventory_path.is_file() else None

    audit_path = root / "reports/analysis_runs/gbdt_v9_integrity_audit.json"
    audit: dict[str, Any] = {}
    feature_inventory = pd.DataFrame()
    feature_manifest: dict[str, Any] = {}
    phase0_sha: str | None = None
    try:
        audit = _load_json_object(audit_path, "Phase0 integrity audit")
        phase0_sha = _file_sha256(audit_path)
    except ValueError as error:
        failures.append(str(error))
    if audit:
        if audit.get("config_sha256") != canonical_sha256(audit):
            failures.append("Phase0 integrity audit config_sha256 mismatch")
        if audit.get("version") != "gbdt_v9_integrity_audit_v1":
            failures.append("Phase0 integrity audit version mismatch")
        if audit.get("status") != "PASS" or audit.get("teacher_blind") is not True:
            failures.append("Phase0 integrity audit status/teacher_blind is not PASS")
        if audit.get("source_rows") != source_count:
            failures.append("Phase0 integrity audit source_rows mismatch")
        required_policy = {
            "external_contract_paths_only": True,
            "sample_timestamp_column_only": True,
            "target_values_read": False,
            "prediction_values_read": False,
            "score_values_read": False,
        }
        if audit.get("read_policy") != required_policy:
            failures.append("Phase0 integrity audit read_policy mismatch")
        artifact_hashes = audit.get("artifact_sha256")
        if not isinstance(artifact_hashes, Mapping):
            failures.append("Phase0 integrity audit artifact_sha256 is invalid")
        else:
            for relative in (
                "configs/gbdt_v9_feature_manifest.json",
                "reports/analysis_runs/gbdt_v9_source_inventory.csv",
                "reports/analysis_runs/gbdt_v9_feature_inventory.csv",
            ):
                path = root / relative
                if not path.is_file() or artifact_hashes.get(relative) != _file_sha256(path):
                    failures.append(f"Phase0 artifact hash mismatch: {relative}")
        feature_inventory_path = (
            root / "reports/analysis_runs/gbdt_v9_feature_inventory.csv"
        )
        try:
            feature_inventory = pd.read_csv(
                feature_inventory_path, keep_default_na=False
            )
            if tuple(feature_inventory.columns) != FEATURE_ENTRY_COLUMNS:
                failures.append("Phase0 feature_inventory schema integrity failure")
            else:
                allowed_count = int(feature_inventory["forbidden_reason"].eq("").sum())
                rejected_count = len(feature_inventory) - allowed_count
                if (
                    audit.get("allowed_feature_count") != allowed_count
                    or audit.get("rejected_feature_count") != rejected_count
                ):
                    failures.append("Phase0 feature_inventory status counts mismatch")
        except (OSError, UnicodeDecodeError, pd.errors.ParserError) as error:
            failures.append(
                f"Phase0 feature_inventory cannot be read: {type(error).__name__}"
            )
        feature_manifest_path = root / "configs/gbdt_v9_feature_manifest.json"
        try:
            feature_manifest = _load_json_object(
                feature_manifest_path, "Phase0 feature manifest"
            )
            if feature_manifest.get("config_sha256") != canonical_sha256(
                feature_manifest
            ):
                failures.append("Phase0 feature manifest config_sha256 mismatch")
            if audit.get("manifest_config_sha256") != feature_manifest.get(
                "config_sha256"
            ):
                failures.append("Phase0 manifest_config_sha256 binding mismatch")
            required_manifest_fields = {
                "version",
                "manifest_kind",
                "source_contract_version",
                "catalog_version",
                "ordering",
                "final_candidate_schema",
                "features",
                "frozen_caps",
                "deferred_blocks",
                "config_sha256",
            }
            if (
                set(feature_manifest) != required_manifest_fields
                or feature_manifest.get("version")
                != "gbdt_v9_feature_manifest_v1"
                or feature_manifest.get("manifest_kind")
                != "SOURCE_ALLOWLIST_MANIFEST"
                or feature_manifest.get("ordering")
                != "native_then_catalog_block_then_lexical_feature"
                or feature_manifest.get("final_candidate_schema")
                != {
                    "state": "REQUIRED_BEFORE_CANDIDATE_METRICS",
                    "separate_self_hash_required": True,
                    "phase0_manifest_mutation_allowed": False,
                }
                or not isinstance(feature_manifest.get("features"), list)
            ):
                failures.append("Phase0 feature manifest schema integrity failure")
            elif tuple(feature_inventory.columns) == FEATURE_ENTRY_COLUMNS:
                expected_features: list[dict[str, Any]] = []
                allowed = feature_inventory.loc[
                    feature_inventory["forbidden_reason"].eq("")
                ]
                for _, row in allowed.iterrows():
                    quality = row["is_quality_flag"]
                    if isinstance(quality, bool):
                        quality_flag = quality
                    elif str(quality).casefold() in {"true", "false"}:
                        quality_flag = str(quality).casefold() == "true"
                    else:
                        failures.append(
                            "Phase0 feature_inventory is_quality_flag is invalid"
                        )
                        quality_flag = False
                    expected_features.append(
                        {
                            "feature": str(row["feature"]),
                            "dtype": str(row["dtype"]),
                            "block_id": str(row["block_id"]),
                            "target_scope": str(row["target_scope"]).split("|"),
                            "source_lineage": str(row["source_lineage"]).split("|"),
                            "is_quality_flag": quality_flag,
                            "forbidden_reason": "",
                        }
                    )
                if feature_manifest.get("features") != expected_features:
                    failures.append(
                        "Phase0 feature manifest features differ from feature_inventory"
                    )
        except ValueError as error:
            failures.append(str(error))

    contract_relative = audit.get("source_contract")
    source_contract: dict[str, Any] = {}
    if not isinstance(contract_relative, str) or Path(contract_relative).is_absolute():
        failures.append("Phase0 source_contract path is invalid")
    else:
        try:
            source_contract = _load_json_object(
                root / contract_relative, "Phase0 source contract"
            )
            if feature_manifest.get("source_contract_version") != source_contract.get(
                "version"
            ):
                failures.append(
                    "Phase0 feature manifest source_contract_version mismatch"
                )
        except ValueError as error:
            failures.append(str(error))

    task7: dict[str, Any] = {}
    selected_candidate: dict[str, Any] = {}
    try:
        task7 = load_signed_task7_evidence(
            root / "reports/analysis_runs", root=root
        )
        selected = task7.get("selected_candidate")
        if (
            not isinstance(selected, Mapping)
            or task7.get("decision", {}).get("status")
            != "PROMOTE_V9_LGB_SLOT"
        ):
            raise ValueError("signed Task 7 has no promoted selected lineage")
        selected_candidate = dict(selected)
    except (
        FileNotFoundError,
        OSError,
        TypeError,
        ValueError,
        PermissionError,
    ) as error:
        failures.append(f"current signed Task 7 evidence is unavailable: {error}")

    final_schema_path = root / "configs/gbdt_v9_final_feature_schema.json"
    final_schema: dict[str, Any] = {}
    try:
        final_schema = _load_json_object(
            final_schema_path, "frozen final feature schema"
        )
        if (
            final_schema.get("version")
            != "gbdt_v9_final_candidate_schema_v1"
            or final_schema.get("manifest_kind") != "FINAL_CANDIDATE_SCHEMA"
            or final_schema.get("gate_state") != "PASS"
            or final_schema.get("config_sha256")
            != canonical_sha256(final_schema)
            or final_schema.get("source_allowlist_manifest_sha256")
            != feature_manifest.get("config_sha256")
        ):
            raise ValueError("frozen final feature schema integrity mismatch")
        if selected_candidate:
            candidate_id = str(selected_candidate["selected_candidate_id"])
            schema_candidate_id = (
                str(selected_candidate["selected_parent_id"])
                if candidate_id == "C6"
                else candidate_id
            )
            for target in TARGET_COLS:
                materialize_v9_candidate_target_schema(
                    final_schema, schema_candidate_id, target
                )
    except (
        FileNotFoundError,
        OSError,
        TypeError,
        ValueError,
        PermissionError,
    ) as error:
        failures.append(f"frozen final feature schema is unavailable: {error}")
        final_schema = {}

    sample_keys: pd.DataFrame | None = None
    try:
        sample_keys = _canonical_sample_keys(root)
    except (OSError, TypeError, ValueError) as error:
        failures.append(f"canonical sample/test keys are unavailable: {error}")

    blocked_tokens = ("BLOCKED_PROVENANCE", "BLOCKED_MOS_CAUSALITY")
    if not inventory.empty:
        for index, row in inventory.iterrows():
            source_id = str(row.get("source_id", index))
            for column in ("provenance_state", "exclusion_reason"):
                value = str(row.get(column, ""))
                for token in blocked_tokens:
                    if token in value:
                        failures.append(f"{source_id} {column} contains {token}")
    eligible_sources = sorted(
        {
            str(value)
            for value in inventory.loc[
                inventory.get("model_scope_state", pd.Series(dtype=str))
                == "MODEL_ELIGIBLE",
                "source_id",
            ].tolist()
        }
    ) if "source_id" in inventory and "model_scope_state" in inventory else []
    availability = audit.get("availability_semantics")
    blocks = source_contract.get("blocks") if isinstance(source_contract, Mapping) else None
    for source_id in eligible_sources:
        semantics = availability.get(source_id) if isinstance(availability, Mapping) else None
        if not isinstance(semantics, Mapping):
            failures.append(f"{source_id} availability semantics are unresolved")
            continue
        expected = None
        if isinstance(blocks, Mapping) and isinstance(blocks.get(source_id), Mapping):
            expected = blocks[source_id].get("availability_evidence")
        observed = set(
            inventory.loc[inventory["source_id"].astype(str) == source_id, "availability_evidence"]
            .astype(str)
            .tolist()
        )
        if semantics.get("contract_evidence") != expected or observed != {str(expected)}:
            failures.append(f"{source_id} availability semantics do not match contract")
        if semantics.get("publication_evidence_verified") is not True:
            failures.append(f"{source_id} publication_evidence_verified is not true")
        if semantics.get("submission_provenance_state") != "PASS":
            failures.append(
                f"{source_id} submission_provenance_state is "
                f"{semantics.get('submission_provenance_state')}"
            )

    if artifact_manifest.get("config_sha256") != canonical_sha256(artifact_manifest):
        failures.append("submission provenance manifest config_sha256 mismatch")
    if artifact_manifest.get("version") != "gbdt_v9_submission_provenance_manifest_v1":
        failures.append("submission provenance manifest version mismatch")
    phase0_entry = verify_entry(
        artifact_manifest.get("phase0_integrity_audit"), "phase0_integrity_audit"
    )
    if phase0_entry is not None and phase0_entry != audit_path:
        failures.append("phase0_integrity_audit does not bind the canonical audit")
    contract_entry = verify_entry(
        artifact_manifest.get("source_contract"), "source_contract"
    )
    expected_contract_path = root / str(contract_relative)
    if contract_entry is not None and contract_entry != expected_contract_path:
        failures.append("source_contract does not bind the Phase0 contract")
    lineage = artifact_manifest.get("selected_candidate_lineage")
    if not selected_candidate or not isinstance(lineage, Mapping) or dict(
        lineage
    ) != selected_candidate:
        checks["selected_candidate_lineage"] = False
        failures.append(
            "selected_candidate_lineage does not match current signed Task 7"
        )
    c6_selected = bool(
        selected_candidate
        and selected_candidate.get("selected_candidate_id") == "C6"
    )
    signed_task7_c6_evidence: dict[str, Any] | None = None
    if c6_selected:
        decision = task7.get("decision")
        candidate_lineage = (
            decision.get("candidate_lineage")
            if isinstance(decision, Mapping)
            else None
        )
        try:
            signed_task7_c6_evidence = _validated_task7_c6_evidence(
                candidate_lineage.get("c6_evidence")
                if isinstance(candidate_lineage, Mapping)
                else None
            )
        except ValueError as error:
            checks["selected_candidate_lineage"] = False
            failures.append(f"signed Task 7 C6 evidence is invalid: {error}")
    claimed_c6_lineage = artifact_manifest.get("c6_mos_test_lineage")
    if c6_selected and (
        not isinstance(claimed_c6_lineage, Mapping)
        or claimed_c6_lineage.get("version")
        != "gbdt_v9_c6_mos_test_lineage_v1"
        or claimed_c6_lineage.get("config_sha256")
        != canonical_sha256(claimed_c6_lineage)
        or claimed_c6_lineage.get("selected_candidate_id") != "C6"
        or claimed_c6_lineage.get("selected_candidate_run_id")
        != selected_candidate.get("selected_candidate_run_id")
        or claimed_c6_lineage.get("selected_parent_id")
        != selected_candidate.get("selected_parent_id")
        or claimed_c6_lineage.get("selected_parent_run_id")
        != selected_candidate.get("selected_parent_run_id")
    ):
        checks["test_feature_rebuild_recipe"] = False
        failures.append(
            "c6_mos_test_lineage is missing, stale, or not bound to signed Task 7"
        )
    sample_entry = verify_entry(
        artifact_manifest.get("canonical_sample_test_keys"),
        "canonical_sample_test_keys",
    )
    canonical_sample_path = root / "open/sample_submission.csv"
    if sample_entry is None or sample_entry != canonical_sample_path:
        checks["canonical_sample_test_keys"] = False
        failures.append(
            "canonical sample/test keys are not bound to open/sample_submission.csv"
        )

    source_evidence = artifact_manifest.get("source_evidence")
    verified_code_paths: set[str] = set()
    for source_id in eligible_sources:
        evidence = source_evidence.get(source_id) if isinstance(source_evidence, Mapping) else None
        if not isinstance(evidence, Mapping):
            for field in _SOURCE_FIELDS:
                checks[field] = False
                failures.append(f"{field} missing for source {source_id}")
            continue
        if not isinstance(evidence.get("source_location"), str) or not evidence[
            "source_location"
        ].strip():
            checks["source_location"] = False
            failures.append(f"source_location missing for source {source_id}")
        collection = verify_entry(
            evidence.get("collection_method"), f"collection_method[{source_id}]"
        )
        if collection is None:
            checks["collection_method"] = False
        else:
            verified_code_paths.add(str(collection.relative_to(root)))
        if not _valid_collection_timestamp(evidence.get("collection_timestamp")):
            checks["collection_timestamp"] = False
            failures.append(f"collection_timestamp invalid for source {source_id}")
        for field in ("availability_issue_evidence", "license_terms_evidence"):
            if verify_entry(evidence.get(field), f"{field}[{source_id}]") is None:
                checks[field] = False
        issue_code = evidence.get("issue_fallback_collection_code")
        if not isinstance(issue_code, list) or not issue_code:
            checks["issue_fallback_collection_code"] = False
            failures.append(f"issue_fallback_collection_code missing for source {source_id}")
        else:
            for index, entry in enumerate(issue_code):
                path = verify_entry(
                    entry, f"issue_fallback_collection_code[{source_id}][{index}]"
                )
                if path is None:
                    checks["issue_fallback_collection_code"] = False
                else:
                    verified_code_paths.add(str(path.relative_to(root)))

    preprocessing = artifact_manifest.get("preprocessing_code")
    if not isinstance(preprocessing, list) or not preprocessing:
        checks["preprocessing_code"] = False
        failures.append("preprocessing_code missing")
    else:
        for index, entry in enumerate(preprocessing):
            path = verify_entry(entry, f"preprocessing_code[{index}]")
            if path is None:
                checks["preprocessing_code"] = False
            else:
                verified_code_paths.add(str(path.relative_to(root)))
    for source_id in eligible_sources:
        block = blocks.get(source_id) if isinstance(blocks, Mapping) else None
        expected_scripts = block.get("expected_scripts") if isinstance(block, Mapping) else None
        if not isinstance(expected_scripts, list) or not expected_scripts:
            failures.append(f"{source_id} expected_scripts contract is unresolved")
            checks["issue_fallback_collection_code"] = False
        else:
            missing_scripts = set(map(str, expected_scripts)) - verified_code_paths
            if missing_scripts:
                failures.append(
                    f"{source_id} expected issue/fallback collection code missing: "
                    f"{sorted(missing_scripts)}"
                )
                checks["issue_fallback_collection_code"] = False

    if verify_entry(artifact_manifest.get("environment_lock"), "environment_lock") is None:
        checks["environment_lock"] = False
    raw_files = artifact_manifest.get("raw_or_reconstructible_files")
    required_raw_groups = {"native", *eligible_sources}
    verified_raw_hashes: dict[str, str] = {}
    verified_raw_paths: dict[str, set[str]] = {}
    if not isinstance(raw_files, Mapping) or set(raw_files) != required_raw_groups:
        checks["raw_or_reconstructible_files"] = False
        failures.append(
            "raw_or_reconstructible_files missing: per-eligible-source "
            "raw/reconstructible coverage is required"
        )
    else:
        for source_id in sorted(required_raw_groups):
            entries = raw_files.get(source_id)
            if not isinstance(entries, list) or not entries:
                checks["raw_or_reconstructible_files"] = False
                failures.append(
                    f"per-eligible-source raw/reconstructible coverage missing for {source_id}"
                )
                continue
            verified_raw_paths[source_id] = set()
            for index, entry in enumerate(entries):
                path = verify_entry(
                    entry,
                    f"raw_or_reconstructible_files[{source_id}][{index}]",
                )
                if path is None:
                    checks["raw_or_reconstructible_files"] = False
                    continue
                relative = str(path.relative_to(root))
                verified_raw_paths[source_id].add(relative)
                verified_raw_hashes[relative] = _file_sha256(path)
        missing_native = set(_NATIVE_RAW_PATHS) - verified_raw_paths.get(
            "native", set()
        )
        if missing_native:
            checks["raw_or_reconstructible_files"] = False
            failures.append(
                "internal test feature rebuild lacks canonical native raw inputs: "
                f"{sorted(missing_native)}"
            )
        for source_id in eligible_sources:
            wide_paths = set(
                inventory.loc[
                    inventory["source_id"].astype(str).eq(source_id), "wide_path"
                ].astype(str)
            )
            if len(wide_paths) != 1 or not wide_paths.issubset(
                verified_raw_paths.get(source_id, set())
            ):
                checks["raw_or_reconstructible_files"] = False
                failures.append(
                    "per-eligible-source raw/reconstructible coverage does not "
                    f"bind canonical inventory path for {source_id}"
                )

    feature_entries = artifact_manifest.get("test_feature_artifact")
    feature_paths: dict[str, Path] = {}
    if not isinstance(feature_entries, Mapping) or set(feature_entries) != set(
        TARGET_COLS
    ):
        checks["test_feature_artifact"] = False
        failures.append(
            "test_feature_artifact must contain exact per-target canonical surfaces"
        )
    else:
        for target in TARGET_COLS:
            path = verify_entry(
                feature_entries[target], f"test_feature_artifact[{target}]"
            )
            if path is None:
                checks["test_feature_artifact"] = False
            else:
                feature_paths[target] = path
    schema_path = verify_entry(
        artifact_manifest.get("test_feature_schema"), "test_feature_schema"
    )
    if schema_path is None or schema_path != final_schema_path:
        checks["test_feature_schema"] = False
        failures.append(
            "test_feature_schema does not bind frozen gbdt_v9_final_feature_schema.json"
        )

    recipe = artifact_manifest.get("test_feature_rebuild_recipe")
    recipe_valid = True
    if not isinstance(recipe, Mapping):
        recipe_valid = False
        failures.append("test_feature_rebuild_recipe is missing")
    else:
        required_recipe_fields = {
            "version",
            "implementation",
            "nan_policy",
            "code_sha256",
            "raw_input_sha256",
            "config_sha256",
        }
        expected_implementation = (
            "INTERNAL_BUILD_SELECTED_PARENT_THEN_AUTHORIZED_FULL_HISTORY_MOS"
            if c6_selected
            else "INTERNAL_BUILD_FEATURE_BUNDLE_THEN_BUILD_V9_BUNDLE"
        )
        expected_rebuild_paths = (
            _C6_REBUILD_CODE_PATHS if c6_selected else _REBUILD_CODE_PATHS
        )
        try:
            expected_code_hashes = _tracked_rebuild_code_hashes(
                root, include_mos=c6_selected
            )
        except ValueError as error:
            expected_code_hashes = {}
            recipe_valid = False
            failures.append(f"internal rebuild tracked code verification failed: {error}")
        if (
            set(recipe) != required_recipe_fields
            or recipe.get("version") != "gbdt_v9_test_feature_rebuild_v1"
            or recipe.get("implementation")
            != expected_implementation
            or recipe.get("nan_policy")
            != "FLOAT64_NATIVE_MISSING_ALLOWED_INFINITY_FORBIDDEN"
            or recipe.get("config_sha256") != canonical_sha256(recipe)
            or recipe.get("code_sha256") != expected_code_hashes
            or set(expected_code_hashes) != set(expected_rebuild_paths)
            or recipe.get("raw_input_sha256") != verified_raw_hashes
        ):
            recipe_valid = False
            failures.append(
                "internal test feature rebuild recipe/code/raw hash binding is invalid"
            )
    if not recipe_valid:
        checks["test_feature_rebuild_recipe"] = False

    recomputed_hash: str | None = None
    rebuilt_c6_lineage: dict[str, Any] | None = None
    rebuild_prerequisites = bool(
        selected_candidate
        and final_schema
        and sample_keys is not None
        and len(feature_paths) == len(TARGET_COLS)
        and schema_path == final_schema_path
        and recipe_valid
        and checks["raw_or_reconstructible_files"]
        and (not c6_selected or isinstance(claimed_c6_lineage, Mapping))
        and (not c6_selected or signed_task7_c6_evidence is not None)
    )
    if rebuild_prerequisites:
        try:
            rebuilt, schemas, rebuilt_keys, rebuilt_c6_lineage = (
                _rebuild_canonical_test_feature_surface(
                root,
                str(selected_candidate["selected_candidate_id"]),
                str(selected_candidate["selected_candidate_run_id"]),
                feature_manifest,
                final_schema,
                selected_parent_id=str(selected_candidate["selected_parent_id"]),
                selected_parent_run_id=str(
                    selected_candidate["selected_parent_run_id"]
                ),
                signed_task7_c6_evidence=signed_task7_c6_evidence,
                )
            )
            if c6_selected and (
                rebuilt_c6_lineage is None
                or dict(claimed_c6_lineage) != rebuilt_c6_lineage
            ):
                raise ValueError(
                    "claimed C6 MOS test lineage differs from canonical Task 6 rebuild"
                )
            if not c6_selected and rebuilt_c6_lineage is not None:
                raise ValueError("non-C6 rebuild unexpectedly returned MOS lineage")
            persisted_surfaces: dict[str, pd.DataFrame] = {}
            for target in TARGET_COLS:
                path = feature_paths[target]
                if path.suffix.casefold() == ".parquet":
                    persisted = pd.read_parquet(path)
                elif path.suffix.casefold() == ".csv":
                    persisted = pd.read_csv(path)
                else:
                    raise ValueError(
                        f"test feature artifact format is unsupported for {target}"
                    )
                expected_columns = [
                    "forecast_id",
                    "forecast_kst_dtm",
                    *[str(row["feature"]) for row in schemas[target]],
                ]
                if list(persisted.columns) != expected_columns:
                    raise ValueError(
                        f"persisted test feature schema mismatch for {target}"
                    )
                persisted["forecast_id"] = persisted["forecast_id"].astype(str)
                persisted["forecast_kst_dtm"] = pd.to_datetime(
                    persisted["forecast_kst_dtm"], errors="raise"
                )
                expected = pd.concat(
                    [rebuilt_keys, rebuilt[target]], axis=1
                ).reset_index(drop=True)
                pd.testing.assert_frame_equal(
                    persisted.reset_index(drop=True),
                    expected,
                    check_dtype=True,
                    check_exact=True,
                )
                persisted_surfaces[target] = rebuilt[target]
            recomputed_hash = _canonical_test_surface_sha256(
                rebuilt_keys,
                persisted_surfaces,
                schemas,
                str(final_schema["config_sha256"]),
            )
        except (
            AssertionError,
            OSError,
            ValueError,
            TypeError,
            pd.errors.ParserError,
        ) as error:
            checks["test_feature_schema"] = False
            checks["test_feature_artifact"] = False
            failures.append(f"internal test feature rebuild validation failed: {error}")
    else:
        failures.append(
            "internal test feature rebuild cannot run from canonical signed inputs"
        )
    claimed_hash = artifact_manifest.get("deterministic_test_feature_hash")
    if (
        not isinstance(claimed_hash, str)
        or _SHA256.fullmatch(claimed_hash) is None
        or recomputed_hash != claimed_hash
    ):
        checks["deterministic_test_feature_hash"] = False
        failures.append(
            "deterministic_test_feature_hash does not match canonical artifact/schema"
        )

    return _provenance_result(
        failures=failures,
        checks=checks,
        source_count=source_count,
        contract=contract,
        phase0_sha256=phase0_sha,
        inventory_sha256=inventory_sha,
        feature_sha256=recomputed_hash,
        task7_sha256=(
            str(task7.get("task7_evidence_sha256")) if task7 else None
        ),
        selected_lineage_sha256=(
            canonical_sha256(selected_candidate) if selected_candidate else None
        ),
        final_schema_sha256=(
            _file_sha256(final_schema_path) if final_schema_path.is_file() else None
        ),
        source_manifest_sha256=(
            _file_sha256(root / "configs/gbdt_v9_feature_manifest.json")
            if (root / "configs/gbdt_v9_feature_manifest.json").is_file()
            else None
        ),
        sample_keys_sha256=(
            _file_sha256(root / "open/sample_submission.csv")
            if (root / "open/sample_submission.csv").is_file()
            else None
        ),
        rebuild_recipe_sha256=(
            str(recipe.get("config_sha256"))
            if isinstance(recipe, Mapping)
            and recipe.get("config_sha256") == canonical_sha256(recipe)
            else None
        ),
        raw_input_binding_sha256=(
            canonical_sha256({"raw_input_sha256": verified_raw_hashes})
            if checks["raw_or_reconstructible_files"]
            else None
        ),
        c6_mos_lineage_sha256=(
            str(rebuilt_c6_lineage.get("config_sha256"))
            if isinstance(rebuilt_c6_lineage, Mapping)
            and rebuilt_c6_lineage.get("config_sha256")
            == canonical_sha256(rebuilt_c6_lineage)
            else None
        ),
    )


def _status(value: Any) -> str:
    if isinstance(value, Mapping):
        return str(value.get("status", ""))
    return str(value) if value is not None else ""


def _required_closeout_report_names(
    terminal_state: str, gates: Mapping[str, str]
) -> set[str]:
    if terminal_state == "CLOSED_NATIVE_REPLAY_FAILED":
        required = set(_SURFACE_REPORTS)
    elif terminal_state == "CLOSED_NO_SOURCE_FUSION_GAIN":
        required = set(_FORWARD_REPORTS)
    elif terminal_state == "CLOSED_NO_F3_CONFIRMATION" and gates.get(
        "f3_confirmation"
    ) != "PASS":
        required = set(_STANDALONE_REPORTS)
    elif terminal_state in {
        "CLOSED_NO_F3_CONFIRMATION",
        "CLOSED_NO_ENSEMBLE_GAIN",
    }:
        required = set(_PORTFOLIO_REPORTS)
    elif terminal_state in {"HOLD_PROVENANCE", "PROMOTE_V9_LGB_SLOT"}:
        required = set(_PROVENANCE_REPORTS)
    else:
        raise ValueError("V9 closeout terminal state has no evidence policy")
    return required


def _required_c6_upstream_hashes(
    root: Path, report_dir: Path, evidence: Mapping[str, Any]
) -> dict[str, str]:
    portfolio = evidence.get("portfolio")
    selected_candidate_id = (
        portfolio.get("selected_candidate_id")
        if isinstance(portfolio, Mapping)
        else None
    )
    if (
        selected_candidate_id != "C6"
        or _status(evidence.get("provenance")) != "PASS"
    ):
        return {}
    artifact_manifest = _read_json(
        report_dir / "gbdt_v9_submission_provenance.json",
        "submission provenance manifest",
    )
    lineage = artifact_manifest.get("c6_mos_test_lineage")
    provenance = evidence.get("provenance")
    if (
        not isinstance(lineage, Mapping)
        or lineage.get("version") != "gbdt_v9_c6_mos_test_lineage_v1"
        or lineage.get("config_sha256") != canonical_sha256(lineage)
        or not isinstance(provenance, Mapping)
        or provenance.get("c6_mos_test_lineage_sha256")
        != lineage.get("config_sha256")
    ):
        raise ValueError("C6 closeout lineage is missing or not canonical")

    entries: dict[str, str] = {}

    def collect(value: Any) -> None:
        if isinstance(value, Mapping):
            if set(value) == {"path", "sha256", "size_bytes"}:
                relative = value.get("path")
                if not isinstance(relative, str) or not relative.startswith(
                    "reports/artifacts/gbdt_v9_c6_"
                ):
                    raise ValueError("C6 closeout artifact path is not canonical")
                path = (root / relative).absolute()
                if (
                    not path.is_file()
                    or _has_symlink_component(path, root)
                    or value.get("sha256") != _file_sha256(path)
                    or value.get("size_bytes") != path.stat().st_size
                ):
                    raise ValueError("C6 closeout artifact binding is stale")
                entries[relative] = str(value["sha256"])
                return
            for item in value.values():
                collect(item)
        elif isinstance(value, (list, tuple)):
            for item in value:
                collect(item)

    collect(lineage)
    expected_fixed = {
        "reports/artifacts/gbdt_v9_c6_mos/gbdt_v9_c6_pipeline.json",
        "reports/artifacts/gbdt_v9_c6_mos/gbdt_v9_c6_availability_ablation.json",
        *{
            "reports/artifacts/gbdt_v9_c6_mos/mos_artifacts/"
            f"{('G3-F3' if target == 'kpx_group_3' else 'G12-F3')}/"
            f"{target}/{name}"
            for target in TARGET_COLS
            for name in ("artifact.json", "model.txt")
        },
    }
    ledger_paths = {
        path
        for path in entries
        if re.fullmatch(
            r"reports/artifacts/gbdt_v9_c6_mos_state/[0-9a-f]{64}/fit_ledger\.json",
            path,
        )
    }
    if set(entries) != expected_fixed | ledger_paths or len(ledger_paths) != 1:
        raise ValueError("C6 closeout required artifact set is incomplete")
    return entries


def _validate_closeout_report_summaries(
    root: Path,
    report_dir: Path,
    required_names: set[str],
    evidence: Mapping[str, Any],
) -> None:
    contract = load_v9_contract(root / "configs/gbdt_v9_contract.json")

    def signed(name: str, version: str) -> dict[str, Any]:
        payload = _read_json(report_dir / name, name)
        if (
            payload.get("version") != version
            or payload.get("config_sha256") != canonical_sha256(payload)
            or payload.get("contract_sha256") != contract.config_sha256
        ):
            raise ValueError(f"required V9 closeout summary is invalid: {name}")
        return payload

    def bound_csv(
        entry: Any, name: str, columns: tuple[str, ...]
    ) -> pd.DataFrame:
        path = report_dir / name
        try:
            rows = pd.read_csv(path)
        except (OSError, UnicodeDecodeError, pd.errors.ParserError) as error:
            raise ValueError(
                f"required V9 closeout CSV is invalid: {name}"
            ) from error
        if (
            not isinstance(entry, Mapping)
            or entry.get("path") != f"reports/analysis_runs/{name}"
            or entry.get("sha256") != _file_sha256(path)
            or entry.get("size_bytes") != path.stat().st_size
            or entry.get("row_count") != len(rows)
            or entry.get("columns") != list(columns)
            or tuple(rows.columns) != columns
        ):
            raise ValueError(f"required V9 closeout file binding is invalid: {name}")
        return rows

    def identity(value: Mapping[str, Any]) -> dict[str, Any]:
        return {field: value.get(field) for field in SELECTED_IDENTITY_FIELDS}

    if "gbdt_v9_standalone_summary.json" in required_names:
        standalone = signed(
            "gbdt_v9_standalone_summary.json",
            "gbdt_v9_standalone_summary_v1",
        )
        files = standalone.get("files")
        if not isinstance(files, Mapping) or set(files) != {
            "gbdt_v9_standalone_metrics.csv",
            "gbdt_v9_ficr_migration.csv",
        }:
            raise ValueError("required V9 standalone file set is invalid")
        if standalone.get("stages") != ["F2", "F3"]:
            raise ValueError("required V9 standalone stage declaration is invalid")
        source_fusion = evidence.get("source_fusion")
        if not isinstance(source_fusion, Mapping) or (
            standalone.get("candidate_id"), standalone.get("candidate_run_id")
        ) != (
            source_fusion.get("selected_candidate_id"),
            source_fusion.get("selected_run_id"),
        ):
            raise ValueError("required V9 standalone candidate identity differs")
        metrics = bound_csv(
            files["gbdt_v9_standalone_metrics.csv"],
            "gbdt_v9_standalone_metrics.csv",
            _DIAGNOSTIC_FILE_SCHEMAS["gbdt_v9_standalone_metrics.csv"],
        )
        migration = bound_csv(
            files["gbdt_v9_ficr_migration.csv"],
            "gbdt_v9_ficr_migration.csv",
            _DIAGNOSTIC_FILE_SCHEMAS["gbdt_v9_ficr_migration.csv"],
        )
        standalone_identity = {
            "candidate_id": standalone.get("candidate_id"),
            "candidate_run_id": standalone.get("candidate_run_id"),
            "control_candidate_id": standalone.get("control_candidate_id"),
            "control_run_id": standalone.get("control_run_id"),
        }

        def filtered_stages(rows: pd.DataFrame) -> set[str]:
            if rows.empty:
                return set()
            mask = pd.Series(True, index=rows.index)
            for field, expected in standalone_identity.items():
                mask &= rows[field].astype(str).eq(str(expected))
            return set(
                rows.loc[mask & rows["stage"].isin({"F2", "F3", "POOLED"}), "stage"]
                .astype(str)
                .tolist()
            )

        if not {"F2", "F3"}.issubset(filtered_stages(metrics)) or not {
            "F2",
            "F3",
        }.issubset(filtered_stages(migration)):
            raise ValueError(
                "required V9 standalone/FICR rows are empty or stage-incomplete"
            )

    if "gbdt_v9_portfolio_summary.json" in required_names:
        portfolio = signed(
            "gbdt_v9_portfolio_summary.json",
            "gbdt_v9_portfolio_summary_v1",
        )
        if portfolio.get("status") != _status(evidence.get("portfolio")):
            raise ValueError("required V9 portfolio state differs from closeout")
        portfolio_evidence = evidence.get("portfolio")
        confirmation = evidence.get("confirmation")
        if not isinstance(portfolio_evidence, Mapping):
            raise ValueError("required V9 portfolio evidence is invalid")
        selected_identity = identity(portfolio_evidence)
        if identity(portfolio) != selected_identity:
            raise ValueError("required V9 portfolio candidate identity differs")
        confirmation_path = report_dir / CONFIRMATION_NAME
        confirmation_artifact = _read_json(confirmation_path, "confirmation")
        if (
            identity(confirmation_artifact) != selected_identity
            or confirmation_artifact.get("task7_evidence_sha256")
            != portfolio_evidence.get("task7_evidence_sha256")
        ):
            raise ValueError("required V9 confirmation candidate lineage differs")
        if (
            isinstance(confirmation, Mapping)
            and confirmation.get("status") != "NOT_RUN"
            and identity(confirmation) != selected_identity
        ):
            raise ValueError("closeout confirmation candidate identity differs")
        portfolio_rows = bound_csv(
            portfolio.get("summary"),
            "gbdt_v9_portfolio_metrics.csv",
            PORTFOLIO_SUMMARY_COLUMNS,
        )
        matching = pd.Series(True, index=portfolio_rows.index)
        for field, expected in selected_identity.items():
            matching &= portfolio_rows[field].astype(str).eq(str(expected))
        if portfolio_rows.empty or not matching.any():
            raise ValueError("required V9 portfolio rows are empty or identity-filtered")

    if BUDGET_RECONCILIATION_NAME in required_names:
        budget = signed(
            BUDGET_RECONCILIATION_NAME,
            "gbdt_v9_budget_reconciliation_v2",
        )
        confirmation_path = report_dir / CONFIRMATION_NAME
        confirmation = (
            _read_json(confirmation_path, "confirmation")
            if confirmation_path.is_file()
            else None
        )
        retained = budget.get("retained_reproducibility")
        actual_lower_bounds = budget.get("actual_execution_lower_bounds")
        if not isinstance(retained, Mapping) or not isinstance(
            actual_lower_bounds, Mapping
        ):
            raise ValueError("required V9 budget sections are invalid")
        generation = retained.get("generation_outer_fits")
        artifact_runs = retained.get("artifact_runs")
        mos = retained.get("mos_auxiliary_prepromotion_fits")
        if (
            not isinstance(generation, Mapping)
            or not isinstance(artifact_runs, Mapping)
            or not isinstance(mos, Mapping)
            or type(generation.get("executed")) is not int
            or type(mos.get("executed")) is not int
            or type(artifact_runs.get("executed")) is not int
            or generation.get("maximum")
            != contract.budgets["generation_outer_fits"]
            or mos.get("maximum")
            != contract.budgets["mos_auxiliary_prepromotion_fits"]
            or artifact_runs.get("maximum") != contract.budgets["artifact_runs"]
            or generation["executed"] > generation["maximum"]
            or mos["executed"] > mos["maximum"]
            or artifact_runs["executed"] > artifact_runs["maximum"]
            or retained.get("catboost_fits") != 0
            or retained.get("xgboost_fits") != 0
        ):
            raise ValueError("required V9 retained budget evidence is invalid")
        audit, audit_binding = _load_execution_audit(
            root,
            report_dir,
            contract,
            retained_generation=generation["executed"],
            retained_mos=mos["executed"],
        )
        expected_actual = _actual_execution_lower_bounds(
            audit,
            contract,
            retained_generation=generation["executed"],
            retained_mos=mos["executed"],
        )
        overrun = any(
            expected_actual[field]["over_budget"]
            for field in (
                "generation_outer_fits",
                "mos_auxiliary_prepromotion_fits",
            )
        )
        expected_status = (
            "FAIL_EXECUTION_BUDGET_OVERRUN"
            if overrun
            else "INCONCLUSIVE_EXECUTION_BUDGET_LOWER_BOUND"
        )
        if (
            budget.get("status") != expected_status
            or budget.get("execution_audit") != audit_binding
            or actual_lower_bounds != expected_actual
        ):
            raise ValueError("required V9 actual execution budget evidence is invalid")
        active = bool(
            confirmation
            and confirmation.get("status") in {"PASS", "HOLD"}
        )
        expected_fits = (
            confirmation.get("outer_fit_count") if active and confirmation else 0
        )
        run_ids = artifact_runs.get("run_ids")
        if (
            not isinstance(run_ids, list)
            or artifact_runs.get("executed") != len(run_ids)
            or budget.get("confirmation_sha256")
            != (confirmation.get("config_sha256") if confirmation else None)
            or generation.get("confirmation_outer_fits") != expected_fits
            or ("v9_confirmation_seed_20260719" in run_ids) is not active
        ):
            raise ValueError("required V9 budget confirmation binding is invalid")


def resolve_v9_terminal_state(
    evidence: Mapping[str, Any], contract: V9Contract
) -> str:
    """Resolve one and only one terminal state with frozen failure precedence."""

    if not isinstance(evidence, Mapping):
        raise TypeError("closeout evidence must be a mapping")
    if not isinstance(contract, V9Contract):
        raise TypeError("contract must be a V9Contract")
    if "RETAIN_C0_TRAINING_SURFACE" in contract.closure_states:
        raise ValueError("RETAIN_C0_TRAINING_SURFACE must remain nonterminal")
    declared = evidence.get("terminal_states")
    declared_state: str | None = None
    if declared is not None and (
        not isinstance(declared, Sequence)
        or isinstance(declared, (str, bytes))
        or len(declared) != 1
    ):
        raise ValueError("closeout evidence must not declare multiple terminal states")
    if declared is not None:
        declared_state = str(declared[0])
        if declared_state not in contract.closure_states:
            raise ValueError("declared terminal state is outside the frozen contract")

    native = _status(evidence.get("native_replay"))
    if native != "PASS":
        state = "CLOSED_NATIVE_REPLAY_FAILED"
    elif _status(evidence.get("source_fusion")) != "PASS":
        state = "CLOSED_NO_SOURCE_FUSION_GAIN"
    elif _status(evidence.get("f3_confirmation")) != "PASS":
        state = "CLOSED_NO_F3_CONFIRMATION"
    else:
        portfolio = _status(evidence.get("portfolio"))
        if portfolio != "PROMOTE_V9_LGB_SLOT":
            state = "CLOSED_NO_ENSEMBLE_GAIN"
        elif _status(evidence.get("confirmation")) != "PASS":
            state = "CLOSED_NO_F3_CONFIRMATION"
        elif _status(evidence.get("provenance")) != "PASS":
            state = "HOLD_PROVENANCE"
        else:
            state = "PROMOTE_V9_LGB_SLOT"
    if state not in contract.closure_states:
        raise ValueError("resolved terminal state is outside the frozen contract")
    if declared_state is not None and declared_state != state:
        raise ValueError("declared terminal state conflicts with resolved evidence")
    return state


def _authorize_recomputed_final_refit(
    evidence: Mapping[str, Any], contract: V9Contract
) -> bool:
    """Apply the pure authorization policy to already canonical evidence."""

    try:
        state = resolve_v9_terminal_state(evidence, contract)
    except (TypeError, ValueError):
        return False
    portfolio = evidence.get("portfolio")
    confirmation = evidence.get("confirmation")
    recomputed_confirmation = evidence.get("confirmation_recomputed")
    provenance = evidence.get("provenance")
    recomputed_provenance = evidence.get("provenance_recomputed")
    if not isinstance(portfolio, Mapping) or not isinstance(confirmation, Mapping):
        return False
    if not isinstance(provenance, Mapping) or not isinstance(
        recomputed_provenance, Mapping
    ):
        return False
    if (
        not isinstance(recomputed_confirmation, Mapping)
        or dict(confirmation) != dict(recomputed_confirmation)
    ):
        return False
    if dict(provenance) != dict(recomputed_provenance):
        return False
    if (
        provenance.get("version") != "gbdt_v9_submission_provenance_v2"
        or provenance.get("failure_reasons") != []
        or provenance.get("checks")
        != {field: True for field in PROVENANCE_REQUIRED_FIELDS}
    ):
        return False
    try:
        validate_confirmation_result(confirmation, contract)
        validate_confirmation_result(recomputed_confirmation, contract)
    except (TypeError, ValueError, PermissionError):
        return False
    if any(
        item.get("config_sha256") != canonical_sha256(item)
        or item.get("contract_sha256") != contract.config_sha256
        for item in (confirmation, provenance)
    ):
        return False
    task7_hash = portfolio.get("task7_evidence_sha256")
    return bool(
        state == "PROMOTE_V9_LGB_SLOT"
        and _status(evidence.get("provenance")) == "PASS"
        and _status(confirmation) == "PASS"
        and isinstance(task7_hash, str)
        and _SHA256.fullmatch(task7_hash) is not None
        and confirmation.get("task7_evidence_sha256") == task7_hash
        and not bool(evidence.get("submission_written", False))
    )


def authorize_final_refit(evidence: Mapping[str, Any]) -> bool:
    """Authorize only evidence independently rebuilt from this module's root."""

    if not isinstance(evidence, Mapping):
        return False
    contract = load_v9_contract(ROOT / "configs/gbdt_v9_contract.json")
    try:
        canonical = load_v9_closeout_evidence(
            ROOT / "reports/analysis_runs", root=ROOT
        )
    except (
        FileNotFoundError,
        OSError,
        TypeError,
        ValueError,
        PermissionError,
    ):
        return False
    if _jsonable(dict(evidence)) != _jsonable(canonical):
        return False
    return _authorize_recomputed_final_refit(canonical, contract)


def _atomic_text(text: str, path: Path) -> None:
    if path.exists():
        raise FileExistsError(f"V9 closeout already exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False
    ) as handle:
        handle.write(text)
        temporary = Path(handle.name)
    try:
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _budget_json(path: Path, label: str) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"invalid V9 {label}") from error
    if not isinstance(payload, dict):
        raise ValueError(f"V9 {label} must be a JSON object")
    return payload


def _load_execution_audit(
    root: Path,
    report_dir: Path,
    contract: V9Contract,
    *,
    retained_generation: int,
    retained_mos: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    path = report_dir / EXECUTION_AUDIT_NAME
    if (
        path.absolute()
        != (root / "reports/analysis_runs" / EXECUTION_AUDIT_NAME).absolute()
        or path.is_symlink()
        or any(parent.is_symlink() for parent in path.parents)
    ):
        raise ValueError("V9 execution audit path contains a symbolic link")
    audit = _budget_json(path, "execution audit")
    expected_fields = {
        "version",
        "scope",
        "count_semantics",
        "contract_sha256",
        "partial_attempts_excluded",
        "retained_completed_fits",
        "discarded_completed_fit_lower_bounds",
        "actual_execution_lower_bounds",
        "evidence_basis",
        "config_sha256",
    }
    count_fields = {
        "generation_outer_fits",
        "mos_auxiliary_prepromotion_fits",
    }
    retained = audit.get("retained_completed_fits")
    discarded = audit.get("discarded_completed_fit_lower_bounds")
    actual = audit.get("actual_execution_lower_bounds")
    evidence_basis = audit.get("evidence_basis")
    if (
        set(audit) != expected_fields
        or audit.get("version") != "gbdt_v9_execution_audit_v1"
        or audit.get("scope") != "TASK10_ALL_EXECUTION_ATTEMPTS"
        or audit.get("count_semantics") != "COMPLETED_FIT_LOWER_BOUND"
        or audit.get("contract_sha256") != contract.config_sha256
        or audit.get("partial_attempts_excluded") is not True
        or audit.get("config_sha256") != canonical_sha256(audit)
        or not isinstance(retained, Mapping)
        or set(retained) != count_fields
        or not isinstance(discarded, Mapping)
        or set(discarded) != count_fields
        or not isinstance(actual, Mapping)
        or set(actual) != count_fields
        or not isinstance(evidence_basis, list)
        or not evidence_basis
        or any(not isinstance(item, str) or not item for item in evidence_basis)
    ):
        raise ValueError("V9 execution audit schema/integrity mismatch")
    values = [
        retained[field]
        for field in count_fields
    ] + [
        discarded[field]
        for field in count_fields
    ] + [
        actual[field]
        for field in count_fields
    ]
    if any(type(value) is not int or value < 0 for value in values):
        raise ValueError("V9 execution audit counts must be non-negative integers")
    if (
        retained["generation_outer_fits"] != retained_generation
        or retained["mos_auxiliary_prepromotion_fits"] != retained_mos
        or any(actual[field] != retained[field] + discarded[field] for field in count_fields)
    ):
        raise ValueError("V9 execution audit does not reconcile retained lower bounds")
    binding = {
        "path": f"reports/analysis_runs/{EXECUTION_AUDIT_NAME}",
        "sha256": _file_sha256(path),
        "size_bytes": path.stat().st_size,
        "config_sha256": audit["config_sha256"],
    }
    return audit, binding


def _actual_execution_lower_bounds(
    audit: Mapping[str, Any],
    contract: V9Contract,
    *,
    retained_generation: int,
    retained_mos: int,
) -> dict[str, Any]:
    discarded = audit["discarded_completed_fit_lower_bounds"]
    actual = audit["actual_execution_lower_bounds"]

    def section(field: str, retained_count: int, maximum: int) -> dict[str, Any]:
        executed_lower_bound = int(actual[field])
        discarded_lower_bound = int(discarded[field])
        return {
            "executed_lower_bound": executed_lower_bound,
            "maximum": maximum,
            "retained_completed": retained_count,
            "discarded_completed_lower_bound": discarded_lower_bound,
            "overrun_lower_bound": max(0, executed_lower_bound - maximum),
            "over_budget": executed_lower_bound > maximum,
        }

    return {
        "count_semantics": audit["count_semantics"],
        "partial_attempts_excluded": audit["partial_attempts_excluded"],
        "generation_outer_fits": section(
            "generation_outer_fits",
            retained_generation,
            contract.budgets["generation_outer_fits"],
        ),
        "mos_auxiliary_prepromotion_fits": section(
            "mos_auxiliary_prepromotion_fits",
            retained_mos,
            contract.budgets["mos_auxiliary_prepromotion_fits"],
        ),
    }


def write_v9_budget_reconciliation(
    root: Path, report_dir: Path
) -> dict[str, Any]:
    """Persist signed counts reconstructed from actual V9 execution evidence."""

    root = Path(root).absolute()
    supplied = Path(report_dir)
    report_dir = (
        supplied.absolute() if supplied.is_absolute() else (root / supplied).absolute()
    )
    if report_dir != (root / "reports/analysis_runs").absolute():
        raise ValueError("V9 budget report directory must be reports/analysis_runs")
    contract = load_v9_contract(root / "configs/gbdt_v9_contract.json")
    catalog = load_v9_catalog(
        root / "configs/gbdt_v9_candidate_catalog.json", contract
    )
    mos_contract = load_v9_mos_contract(root / "configs/gbdt_v9_mos_contract.json")
    by_id = {candidate.candidate_id: candidate for candidate in catalog.candidates}
    artifact_root = root / "reports/artifacts"
    signatures: list[str] = []
    run_ids: set[str] = set()
    seen_partitions: set[tuple[str, str, str]] = set()
    for path in sorted(artifact_root.glob("gbdt_v9_*/**/artifact_signature.json")):
        if path.is_symlink() or any(parent.is_symlink() for parent in path.parents):
            raise ValueError("V9 budget fold signature path contains a symbolic link")
        signature = _budget_json(path, "fold artifact signature")
        if (
            set(signature) != SIGNATURE_FIELDS
            or signature.get("artifact_signature") != _signature_hash(signature)
            or signature.get("contract_sha256") != contract.config_sha256
            or signature.get("catalog_sha256") != catalog.config_sha256
        ):
            raise ValueError("V9 budget fold signature integrity mismatch")
        candidate_id = str(signature.get("candidate_id", ""))
        run_id = str(signature.get("run_id", ""))
        fold_id = str(signature.get("fold_id", ""))
        target = str(signature.get("target", ""))
        candidate = by_id.get(candidate_id)
        if (
            candidate is None
            or candidate.run_id != run_id
            or target not in TARGET_COLS
            or not re.fullmatch(r"G(?:12|3)-F[123]", fold_id)
            or path.parent.name != target
            or path.parent.parent.name != fold_id
            or path.parent.parent.parent.name != f"gbdt_v9_{run_id}"
            or (candidate_id == "C6" and not fold_id.endswith("-F3"))
        ):
            raise ValueError("V9 budget fold signature path/identity mismatch")
        partition = (candidate_id, fold_id, target)
        if partition in seen_partitions:
            raise ValueError("V9 budget contains a duplicate generation outer fit")
        seen_partitions.add(partition)
        signatures.append(str(signature["artifact_signature"]))
        run_ids.add(run_id)

    ablation_paths = sorted(
        artifact_root.glob(
            "gbdt_v9_c6_mos/gbdt_v9_c6_availability_ablated/signature.json"
        )
    )
    if len(ablation_paths) > 1:
        raise ValueError("V9 budget contains multiple C6 ablation signatures")
    ablation_outer_fits = 0
    ablation_sha256: str | None = None
    if ablation_paths:
        ablation = _budget_json(ablation_paths[0], "C6 ablation signature")
        if (
            ablation.get("version") != "gbdt_v9_c6_ablation_variant_v1"
            or ablation.get("variant") != "availability_ablated"
            or ablation.get("contract_sha256") != contract.config_sha256
            or ablation.get("catalog_sha256") != catalog.config_sha256
            or ablation.get("config_sha256") != canonical_sha256(ablation)
        ):
            raise ValueError("V9 C6 ablation budget evidence is invalid")
        ablation_outer_fits = len(TARGET_COLS)
        ablation_sha256 = str(ablation["config_sha256"])
        run_ids.add("v9_lgb_full_mos")

    ledger_paths = sorted(
        artifact_root.glob("gbdt_v9_c6_mos_state/*/fit_ledger.json")
    )
    if len(ledger_paths) > 1:
        raise ValueError("V9 budget contains multiple MOS fit ledgers")
    mos_executed = 0
    ledger_sha256: str | None = None
    reservation_ids: list[str] = []
    if ledger_paths:
        ledger_path = ledger_paths[0]
        ledger = _budget_json(ledger_path, "MOS fit ledger")
        ledger_fields = {
            "version",
            "contract_sha256",
            "max_fits",
            "authorization_sha256",
            "selected_parent_id",
            "reserved_fits",
            "attempts",
            "reservations",
        }
        reservations = ledger.get("reservations")
        if (
            set(ledger) != ledger_fields
            or ledger.get("version") != "gbdt_v9_mos_fit_ledger_v1"
            or ledger.get("contract_sha256") != mos_contract.config_sha256
            or ledger.get("max_fits")
            != contract.budgets["mos_auxiliary_prepromotion_fits"]
            or type(ledger.get("reserved_fits")) is not int
            or type(ledger.get("attempts")) is not int
            or not isinstance(reservations, list)
            or ledger_path.parent.name != ledger.get("authorization_sha256")
        ):
            raise ValueError("V9 MOS fit ledger schema/identity mismatch")
        expected_reservation_fields = {
            "ordinal",
            "target",
            "fold",
            "fit_count",
            "source_binding_sha256",
            "authorization_sha256",
            "selected_parent_id",
            "reservation_id",
        }
        targets: set[str] = set()
        total = 0
        for ordinal, reservation in enumerate(reservations, start=1):
            if not isinstance(reservation, dict):
                raise ValueError("V9 MOS fit reservation must be an object")
            unsigned = dict(reservation)
            reservation_id = unsigned.pop("reservation_id", None)
            if (
                set(reservation) != expected_reservation_fields
                or reservation_id != canonical_sha256(unsigned)
                or reservation.get("ordinal") != ordinal
                or reservation.get("target") not in TARGET_COLS
                or reservation.get("target") in targets
                or reservation.get("fit_count") != 4
                or reservation.get("authorization_sha256")
                != ledger.get("authorization_sha256")
                or reservation.get("selected_parent_id")
                != ledger.get("selected_parent_id")
            ):
                raise ValueError("V9 MOS fit reservation integrity mismatch")
            targets.add(str(reservation["target"]))
            total += int(reservation["fit_count"])
            reservation_ids.append(str(reservation_id))
        if (
            ledger["reserved_fits"] != total
            or ledger["attempts"] < len(reservations)
            or total > contract.budgets["mos_auxiliary_prepromotion_fits"]
        ):
            raise ValueError("V9 MOS fit ledger count reconciliation failed")
        mos_executed = total
        ledger_sha256 = _file_sha256(ledger_path)

    confirmation_path = report_dir / CONFIRMATION_NAME
    confirmation_outer_fits = 0
    confirmation_sha256: str | None = None
    if confirmation_path.is_file():
        confirmation = _budget_json(confirmation_path, "confirmation evidence")
        outer_fit_count = confirmation.get("outer_fit_count")
        if (
            confirmation.get("version") != "gbdt_v9_confirmation_v1"
            or confirmation.get("config_sha256") != canonical_sha256(confirmation)
            or confirmation.get("contract_sha256") != contract.config_sha256
            or type(outer_fit_count) is not int
            or outer_fit_count < 0
            or outer_fit_count > 9
        ):
            raise ValueError("V9 confirmation budget evidence is invalid")
        confirmation_sha256 = str(confirmation["config_sha256"])
        if confirmation.get("status") in {"PASS", "HOLD"}:
            run_ids.add("v9_confirmation_seed_20260719")
            confirmation_outer_fits = outer_fit_count

    generation_outer_fits = (
        len(signatures) + ablation_outer_fits + confirmation_outer_fits
    )
    if (
        len(run_ids) > contract.budgets["artifact_runs"]
        or generation_outer_fits > contract.budgets["generation_outer_fits"]
    ):
        raise ValueError("V9 execution exceeds the frozen run/fit budget")
    execution_audit, execution_audit_binding = _load_execution_audit(
        root,
        report_dir,
        contract,
        retained_generation=generation_outer_fits,
        retained_mos=mos_executed,
    )
    actual_lower_bounds = _actual_execution_lower_bounds(
        execution_audit,
        contract,
        retained_generation=generation_outer_fits,
        retained_mos=mos_executed,
    )
    budget_overrun = any(
        actual_lower_bounds[field]["over_budget"]
        for field in (
            "generation_outer_fits",
            "mos_auxiliary_prepromotion_fits",
        )
    )
    result: dict[str, Any] = {
        "version": "gbdt_v9_budget_reconciliation_v2",
        "status": (
            "FAIL_EXECUTION_BUDGET_OVERRUN"
            if budget_overrun
            else "INCONCLUSIVE_EXECUTION_BUDGET_LOWER_BOUND"
        ),
        "contract_sha256": contract.config_sha256,
        "catalog_sha256": catalog.config_sha256,
        "execution_audit": execution_audit_binding,
        "retained_reproducibility": {
            "artifact_runs": {
                "executed": len(run_ids),
                "maximum": contract.budgets["artifact_runs"],
                "run_ids": sorted(run_ids),
            },
            "generation_outer_fits": {
                "executed": generation_outer_fits,
                "maximum": contract.budgets["generation_outer_fits"],
                "artifact_signatures": sorted(signatures),
                "ablation_outer_fits": ablation_outer_fits,
                "ablation_sha256": ablation_sha256,
                "confirmation_outer_fits": confirmation_outer_fits,
            },
            "mos_auxiliary_prepromotion_fits": {
                "executed": mos_executed,
                "maximum": contract.budgets["mos_auxiliary_prepromotion_fits"],
                "ledger_sha256": ledger_sha256,
                "reservation_ids": reservation_ids,
            },
            "catboost_fits": 0,
            "xgboost_fits": 0,
        },
        "actual_execution_lower_bounds": actual_lower_bounds,
        "confirmation_sha256": confirmation_sha256,
    }
    result["config_sha256"] = canonical_sha256(result)
    output = report_dir / BUDGET_RECONCILIATION_NAME
    if output.exists():
        raise FileExistsError(f"V9 budget reconciliation already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=output.parent, delete=False
    ) as handle:
        handle.write(encoded)
        temporary = Path(handle.name)
    try:
        os.link(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)
    return result


def write_v9_closeout(evidence: Mapping[str, Any], output_path: Path) -> None:
    contract = load_v9_contract(ROOT / "configs/gbdt_v9_contract.json")
    state = resolve_v9_terminal_state(evidence, contract)
    output = Path(output_path)
    if (
        output.suffix.casefold() != ".md"
        or any(
            "submit" in part.casefold() or "submission" in part.casefold()
            for part in output.parts
        )
    ):
        raise ValueError("V9 closeout must be a non-submission markdown path")
    if output.is_symlink() or output.parent.is_symlink():
        raise ValueError("V9 closeout destination contains a symbolic link")
    evidence_hash = canonical_sha256({"evidence": _jsonable(dict(evidence))})
    authorized = authorize_final_refit(evidence)
    text = "\n".join(
        [
            "# GBDT V9 Closeout",
            "",
            f"Terminal state: `{state}`",
            f"Final refit authorized: {'YES' if authorized else 'NO'}",
            "Submission written: NO",
            f"Provenance gate: {_status(evidence.get('provenance')) or 'MISSING'}",
            f"Confirmation gate: {_status(evidence.get('confirmation')) or 'MISSING'}",
            f"Evidence SHA-256: `{evidence_hash}`",
            "",
        ]
    )
    _atomic_text(text, output)


def write_v9_closeout_manifest(
    evidence: Mapping[str, Any],
    *,
    root: Path,
    report_dir: Path,
    closeout_path: Path,
) -> dict[str, Any]:
    """Bind the terminal policy to exact canonical upstream and Markdown bytes."""

    root = Path(root).absolute()
    supplied_report_dir = Path(report_dir)
    report_dir = (
        supplied_report_dir.absolute()
        if supplied_report_dir.is_absolute()
        else (root / supplied_report_dir).absolute()
    )
    closeout_path = Path(closeout_path).absolute()
    expected_report_dir = (root / "reports/analysis_runs").absolute()
    expected_closeout = expected_report_dir / CLOSEOUT_NAME
    if report_dir != expected_report_dir or closeout_path != expected_closeout:
        raise ValueError("V9 closeout manifest paths must be canonical")
    if (
        not closeout_path.is_file()
        or closeout_path.is_symlink()
        or report_dir.is_symlink()
    ):
        raise ValueError("V9 closeout Markdown is missing or unsafe")
    contract = load_v9_contract(root / "configs/gbdt_v9_contract.json")
    canonical_evidence = load_v9_closeout_evidence(report_dir, root=root)
    jsonable_supplied = _jsonable(dict(evidence))
    jsonable_evidence = _jsonable(canonical_evidence)
    if jsonable_supplied != jsonable_evidence:
        raise ValueError("supplied closeout evidence differs from canonical evidence")
    terminal_state = resolve_v9_terminal_state(canonical_evidence, contract)
    gates = {
        key: _status(canonical_evidence.get(key)) or "MISSING"
        for key in CLOSEOUT_GATE_KEYS
    }
    required_names = _required_closeout_report_names(terminal_state, gates)
    _validate_closeout_report_summaries(
        root, report_dir, required_names, canonical_evidence
    )
    upstream: dict[str, str] = {}
    for name in sorted(required_names):
        path = report_dir / name
        if not path.is_file() or path.is_symlink():
            raise FileNotFoundError(
                f"missing required V9 closeout evidence: {path}"
            )
        logical = f"reports/analysis_runs/{name}"
        upstream[logical] = _file_sha256(path)
    upstream.update(
        _required_c6_upstream_hashes(root, report_dir, canonical_evidence)
    )
    manifest: dict[str, Any] = {
        "version": "gbdt_v9_closeout_manifest_v1",
        "terminal_state": terminal_state,
        "final_refit_authorized": authorize_final_refit(canonical_evidence),
        "submission_written": bool(
            canonical_evidence.get("submission_written", False)
        ),
        "gates": gates,
        "contract_sha256": contract.config_sha256,
        "evidence_sha256": canonical_sha256({"evidence": jsonable_evidence}),
        "evidence_components": jsonable_evidence,
        "evidence_component_sha256": {
            key: canonical_sha256({"value": value})
            for key, value in sorted(jsonable_evidence.items())
        },
        "required_upstream_artifacts": sorted(upstream),
        "upstream_artifact_sha256": upstream,
        "closeout_markdown": {
            "path": f"reports/analysis_runs/{CLOSEOUT_NAME}",
            "sha256": _file_sha256(closeout_path),
            "size_bytes": closeout_path.stat().st_size,
        },
    }
    manifest["config_sha256"] = canonical_sha256(manifest)
    output = report_dir / CLOSEOUT_MANIFEST_NAME
    _atomic_text(
        json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n",
        output,
    )
    return manifest


def _read_json(path: Path, label: str) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"invalid {label} JSON") from error
    if not isinstance(payload, dict):
        raise ValueError(f"{label} must be a JSON object")
    return payload


def load_v9_closeout_evidence(
    report_dir: Path, *, root: Path = Path(".")
) -> dict[str, Any]:
    root = Path(root).absolute()
    supplied = Path(report_dir)
    report_dir = (
        supplied.absolute() if supplied.is_absolute() else (root / supplied).absolute()
    )
    if report_dir != (root / "reports/analysis_runs").absolute():
        raise ValueError("closeout report directory must be reports/analysis_runs")
    contract = load_v9_contract(root / "configs/gbdt_v9_contract.json")
    surface_path = report_dir / "gbdt_v9_surface_decision.json"
    if not surface_path.is_file():
        raise FileNotFoundError(f"missing closeout evidence: {surface_path}")
    surface = _read_json(surface_path, "surface decision")
    if (
        surface.get("config_sha256") != canonical_sha256(surface)
        or surface.get("version") != "gbdt_v9_surface_decision_v1"
        or surface.get("contract_sha256") != contract.config_sha256
        or surface.get("fold_schema") != contract.fold_schema
        or not isinstance(surface.get("replay"), Mapping)
    ):
        raise ValueError("surface decision integrity mismatch")
    native_status = (
        "FAIL"
        if surface.get("status") == "CLOSED_NATIVE_REPLAY_FAILED"
        else _status(surface.get("replay"))
    )
    if native_status not in {"PASS", "FAIL"}:
        raise ValueError("surface decision replay status is invalid")
    if native_status == "PASS":
        if (
            surface.get("status")
            not in {"SELECT_C1_TRAINING_SURFACE", "RETAIN_C0_TRAINING_SURFACE"}
            or surface.get("selected_candidate_id") not in {"C0", "C1"}
            or surface.get("selected_run_id")
            not in {"v9_lgb_native_replay", "v9_lgb_official_only_control"}
        ):
            raise ValueError("passing surface decision lineage is invalid")
    elif (
        surface.get("status") != "CLOSED_NATIVE_REPLAY_FAILED"
        or surface.get("selected_candidate_id") is not None
        or surface.get("selected_run_id") is not None
    ):
        raise ValueError("failed replay surface decision is invalid")

    evidence: dict[str, Any] = {
        "surface": {"status": surface.get("status")},
        "native_replay": {"status": native_status},
        "source_fusion": {"status": "NOT_RUN"},
        "f3_confirmation": {"status": "NOT_RUN"},
        "portfolio": {"status": "NOT_RUN"},
        "confirmation": {"status": "NOT_RUN"},
        "provenance": {"status": "NOT_RUN"},
    }
    if native_status != "PASS":
        return evidence

    forward_path = report_dir / "gbdt_v9_forward_selection.json"
    _f2_selection, f3_selection, _stage_access, _forward = load_forward_selection(
        forward_path,
        root=root,
        artifact_root=root / "reports/artifacts",
        surface_decision=surface_path,
    )
    ranking = getattr(f3_selection, "ranking", None)
    if not isinstance(ranking, tuple) or len(ranking) != 1 or len(ranking[0]) != 6:
        raise ValueError("forward selection has invalid source-fusion ranking")
    scorecard = ranking[0]
    if (
        scorecard[0] != getattr(f3_selection, "selected_candidate_id", None)
        or scorecard[0] not in {"C2", "C3", "C4", "C5", "C6"}
    ):
        raise ValueError("forward selection source-fusion lineage mismatch")
    gate = contract.standalone_gate
    source_gates = {
        "pooled_materiality": bool(
            scorecard[1] >= gate["pooled_total_min"]
            or scorecard[2] >= gate["pooled_ficr_alternative_min"]
        ),
        "worst_target": bool(scorecard[3] >= gate["worst_target_min"]),
    }
    evidence["source_fusion"] = {
        "status": "PASS" if all(source_gates.values()) else "FAIL",
        "selected_candidate_id": scorecard[0],
        "selected_run_id": getattr(f3_selection, "selected_run_id", None),
        "ranking_scorecard": list(scorecard),
        "gates": source_gates,
    }
    if evidence["source_fusion"]["status"] != "PASS":
        return evidence

    task7: dict[str, Any] | None
    task7_unavailable: FileNotFoundError | None = None
    try:
        task7 = load_signed_task7_evidence(report_dir, root=root)
    except FileNotFoundError as error:
        task7 = None
        task7_unavailable = error

    if task7 is None:
        diagnostics_dir = report_dir / "gbdt_v9_standalone_diagnostics"
        diagnostics = load_standalone_diagnostics(diagnostics_dir)
        if (
            diagnostics.get("candidate_id")
            != getattr(f3_selection, "selected_candidate_id", None)
            or diagnostics.get("candidate_run_id")
            != getattr(f3_selection, "selected_run_id", None)
        ):
            raise ValueError(
                "standalone diagnostics lineage differs from forward selection"
            )
        rows_path = diagnostics_dir / "gbdt_v9_standalone_rows.csv"
        try:
            rows = pd.read_csv(rows_path)
        except (OSError, UnicodeDecodeError, pd.errors.ParserError) as error:
            raise ValueError("invalid standalone row evidence") from error
        required_columns = (
            "target",
            "fold_id",
            "forecast_kst_dtm",
            "actual",
            "capacity",
            "candidate_prediction",
            "control_prediction",
        )
        if tuple(rows.columns) != required_columns:
            raise ValueError("standalone row evidence schema mismatch")
        rows["forecast_kst_dtm"] = pd.to_datetime(
            rows["forecast_kst_dtm"], errors="raise"
        )

        def partitions(prediction_column: str) -> dict[str, pd.DataFrame]:
            result: dict[str, pd.DataFrame] = {}
            for stage in ("F2", "F3"):
                frame = rows.loc[
                    rows["fold_id"].astype(str).str.endswith(f"-{stage}")
                ].copy()
                frame["prediction"] = frame[prediction_column]
                result[stage] = frame.loc[
                    :,
                    [
                        "target",
                        "fold_id",
                        "forecast_kst_dtm",
                        "actual",
                        "prediction",
                        "capacity",
                    ],
                ]
            return result

        standalone_gate = evaluate_standalone_gate(
            partitions("candidate_prediction"),
            partitions("control_prediction"),
            contract,
        )
        if not isinstance(standalone_gate, Mapping) or _status(
            standalone_gate
        ) not in {"PASS", "FAIL"}:
            raise ValueError("standalone gate result is invalid")
        evidence["f3_confirmation"] = {
            "status": _status(standalone_gate),
            "gate": dict(standalone_gate),
        }
        if evidence["f3_confirmation"]["status"] != "PASS":
            return evidence
        assert task7_unavailable is not None
        raise task7_unavailable

    decision = task7.get("decision")
    selected_candidate = task7.get("selected_candidate")
    task7_hash = task7.get("task7_evidence_sha256")
    standalone_gate = (
        decision.get("standalone_gate") if isinstance(decision, Mapping) else None
    )
    if (
        not isinstance(decision, Mapping)
        or decision.get("status")
        not in {"PROMOTE_V9_LGB_SLOT", "CLOSED_NO_ENSEMBLE_GAIN"}
        or not isinstance(selected_candidate, Mapping)
        or selected_candidate.get("portfolio_status") != decision.get("status")
        or selected_candidate.get("task7_evidence_sha256") != task7_hash
        or not isinstance(task7_hash, str)
        or _SHA256.fullmatch(task7_hash) is None
        or not isinstance(standalone_gate, Mapping)
        or _status(standalone_gate) not in {"PASS", "FAIL"}
    ):
        raise ValueError("Task 7 closeout evidence identity is invalid")
    evidence["f3_confirmation"] = {
        "status": _status(standalone_gate),
        "gate": dict(standalone_gate),
    }
    evidence["portfolio"] = {
        "status": decision.get("status"),
        "task7_evidence_sha256": task7_hash,
    }
    for key in (
        "selected_candidate_id",
        "selected_candidate_run_id",
        "selected_parent_id",
        "selected_parent_run_id",
        "candidate_policy",
        "candidate_lineage_sha256",
    ):
        if key in selected_candidate:
            evidence["portfolio"][key] = selected_candidate[key]
    if evidence["f3_confirmation"]["status"] != "PASS":
        return evidence
    if evidence["portfolio"]["status"] != "PROMOTE_V9_LGB_SLOT":
        confirmation_path = report_dir / CONFIRMATION_NAME
        if not confirmation_path.is_file():
            raise FileNotFoundError(
                f"missing closeout evidence: {confirmation_path}"
            )
        confirmation = _read_json(confirmation_path, "confirmation")
        confirmation_recomputed = recompute_confirmation_from_task7(
            task7,
            seed=FROZEN_CONFIRMATION_SEED,
            contract=contract,
        )
        if (
            confirmation != confirmation_recomputed
            or _status(confirmation) != "NOT_RUN_UPSTREAM_CLOSED"
        ):
            raise ValueError(
                "upstream-closed confirmation differs from current Task 7 evidence"
            )
        evidence["confirmation"] = {
            "status": "NOT_RUN",
            "artifact_status": "NOT_RUN_UPSTREAM_CLOSED",
            "artifact_sha256": confirmation["config_sha256"],
        }
        return evidence

    confirmation_path = report_dir / CONFIRMATION_NAME
    if not confirmation_path.is_file():
        raise FileNotFoundError(f"missing closeout evidence: {confirmation_path}")
    confirmation = _read_json(confirmation_path, "confirmation")
    confirmation_recomputed = recompute_confirmation_from_task7(
        task7,
        seed=FROZEN_CONFIRMATION_SEED,
        contract=contract,
    )
    if confirmation != confirmation_recomputed:
        raise ValueError("confirmation differs from current recomputed Task 7 evidence")
    evidence["confirmation"] = confirmation
    evidence["confirmation_recomputed"] = confirmation_recomputed
    if _status(confirmation) != "PASS":
        return evidence

    inventory_path = report_dir / "gbdt_v9_source_inventory.csv"
    provenance_path = report_dir / "gbdt_v9_submission_provenance.json"
    artifact_manifest = (
        _read_json(provenance_path, "submission provenance manifest")
        if provenance_path.is_file()
        else {}
    )
    provenance = audit_submission_provenance(
        inventory_path, artifact_manifest, contract
    )
    evidence["provenance"] = provenance
    evidence["provenance_recomputed"] = dict(provenance)
    return evidence


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Resolve and write the single terminal GBDT V9 closeout"
    )
    parser.add_argument("--report-dir", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=Path("."))
    args = parser.parse_args(argv)
    evidence = load_v9_closeout_evidence(args.report_dir, root=args.root)
    root = Path(args.root).absolute()
    report_dir = (
        Path(args.report_dir).absolute()
        if Path(args.report_dir).is_absolute()
        else (root / args.report_dir).absolute()
    )
    output = report_dir / CLOSEOUT_NAME
    write_v9_budget_reconciliation(root, report_dir)
    write_v9_closeout(evidence, output)
    write_v9_closeout_manifest(
        evidence,
        root=root,
        report_dir=report_dir,
        closeout_path=output,
    )
    state = resolve_v9_terminal_state(
        evidence,
        load_v9_contract(root / "configs/gbdt_v9_contract.json"),
    )
    print(
        json.dumps(
            {
                "terminal_state": state,
                "final_refit_authorized": authorize_final_refit(evidence),
                "submission_written": False,
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "PROVENANCE_REQUIRED_FIELDS",
    "audit_submission_provenance",
    "authorize_final_refit",
    "load_v9_closeout_evidence",
    "recompute_test_feature_sha256",
    "resolve_v9_terminal_state",
    "write_v9_budget_reconciliation",
    "write_v9_closeout",
    "write_v9_closeout_manifest",
]
