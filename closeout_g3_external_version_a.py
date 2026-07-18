from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Mapping, Sequence, cast

import numpy as np
import pandas as pd


ARTIFACT_MANIFEST_VERSION = "gbdt_g3_version_a_artifact_manifest_v1"
INFORMATION_QUEUE_ORDER = ("cat_only", "xgb_only", "cat_xgb")
TARGET_COLUMNS = ("kpx_group_1", "kpx_group_2", "kpx_group_3")
SAMPLE_SUBMISSION_COLUMNS = (
    "forecast_id",
    "forecast_kst_dtm",
    *TARGET_COLUMNS,
)
FROZEN_CAT_BLOCK_FEATURE_COUNTS = {
    "gefs_mean": 19,
    "gefs_spread": 10,
    "kma_safe": 24,
    "ecmwf_det_g3": 16,
    "ecmwf_enfo_g3": 12,
    "ecmwf_thermo_g3": 4,
}

CANONICAL_ARTIFACT_INVENTORY: tuple[dict[str, str], ...] = (
    {"role": "config_g3_catalog", "path": "configs/gbdt_g3_version_a_catalog.json"},
    {"role": "config_g3_family_transfer_catalog", "path": "configs/gbdt_g3_version_a_family_transfer_catalog.json"},
    {"role": "config_v7_source_quality_contract", "path": "configs/gbdt_v7_source_quality_contract.json"},
    {"role": "config_v7_artifact_manifest", "path": "configs/gbdt_v7_artifact_manifest.json"},
    {"role": "config_v7_expert_catalog", "path": "configs/gbdt_v7_expert_catalog.json"},
    {"role": "config_v7_expert_output_manifest", "path": "configs/gbdt_v7_expert_output_manifest.json"},
    {"role": "config_v7_routing_catalog", "path": "configs/gbdt_v7_routing_catalog.json"},
    {"role": "provenance_v7_source_selection", "path": "reports/analysis_runs/gbdt_v7_external_source_selection.csv"},
    {"role": "provenance_v7_feature_lineage", "path": "reports/analysis_runs/gbdt_v7_feature_lineage_manifest.csv"},
    {"role": "a0_source_scope", "path": "reports/analysis_runs/gbdt_g3_version_a_source_scope.csv"},
    {"role": "a0_colab_local_parity", "path": "reports/analysis_runs/gbdt_g3_version_a_colab_local_parity.csv"},
    {"role": "a1_replay_metrics", "path": "reports/analysis_runs/gbdt_g3_version_a_replay_metrics.csv"},
    {"role": "a1_atomic_manifest", "path": "reports/analysis_runs/gbdt_g3_version_a_atomic_manifest.csv"},
    {"role": "a1_atomic_metrics", "path": "reports/analysis_runs/gbdt_g3_version_a_atomic_metrics.csv"},
    {"role": "a2_package_manifest", "path": "reports/analysis_runs/gbdt_g3_version_a_package_manifest.csv"},
    {"role": "a2_package_metrics", "path": "reports/analysis_runs/gbdt_g3_version_a_package_metrics.csv"},
    {"role": "a2_interaction_manifest", "path": "reports/analysis_runs/gbdt_g3_version_a_interaction_manifest.csv"},
    {"role": "a2_interaction_metrics", "path": "reports/analysis_runs/gbdt_g3_version_a_interaction_metrics.csv"},
    {"role": "a2_forward_selection", "path": "reports/analysis_runs/gbdt_g3_version_a_forward_selection.csv"},
    {"role": "a3_family_manifest", "path": "reports/analysis_runs/gbdt_g3_version_a_family_manifest.csv"},
    {"role": "a3_family_metrics", "path": "reports/analysis_runs/gbdt_g3_version_a_family_metrics.csv"},
    {"role": "a4_composition_metrics", "path": "reports/analysis_runs/gbdt_g3_version_a_composition_metrics.csv"},
    {"role": "a4_distribution_audit", "path": "reports/analysis_runs/gbdt_g3_version_a_distribution_audit.csv"},
    {"role": "a4_decision", "path": "reports/analysis_runs/gbdt_g3_version_a_decision.json"},
    {"role": "a5_confirmation_fit_manifest", "path": "reports/analysis_runs/gbdt_g3_version_a_confirmation_fit_manifest.csv"},
    {"role": "a5_confirmation_metrics", "path": "reports/analysis_runs/gbdt_g3_version_a_confirmation_metrics.csv"},
    {"role": "a5_confirmation_bootstrap", "path": "reports/analysis_runs/gbdt_g3_version_a_confirmation_bootstrap.csv"},
    {"role": "a5_confirmation_distribution", "path": "reports/analysis_runs/gbdt_g3_version_a_confirmation_distribution_audit.csv"},
    {"role": "a5_confirmation_decision", "path": "reports/analysis_runs/gbdt_g3_version_a_confirmation_decision.json"},
)
SUBMISSION_GRADE_ARTIFACT_INVENTORY: tuple[dict[str, str], ...] = (
    {"role": "selected_cat_candidate_config", "path": "reports/artifacts/g3a_cat_diversity/candidate_config.json"},
    {"role": "selected_cat_feature_lineage", "path": "reports/artifacts/g3a_cat_diversity/feature_lineage.csv"},
    {"role": "selected_cat_fold_metrics", "path": "reports/artifacts/g3a_cat_diversity/fold_metrics.csv"},
    {"role": "selected_cat_oof_prediction", "path": "reports/artifacts/g3a_cat_diversity/oof_predictions.parquet"},
    {"role": "selected_cat_test_prediction", "path": "reports/artifacts/g3a_cat_diversity/test_predictions.parquet"},
    {"role": "selected_cat_schema_f2", "path": "reports/artifacts/g3a_cat_diversity/models/feature_schema_F2.csv"},
    {"role": "selected_cat_schema_f3", "path": "reports/artifacts/g3a_cat_diversity/models/feature_schema_F3.csv"},
    {"role": "selected_cat_schema_final", "path": "reports/artifacts/g3a_cat_diversity/models/feature_schema_FINAL.csv"},
    {"role": "selected_cat_model_f1", "path": "reports/artifacts/g3a_cat_diversity/models/kpx_group_3_G3-F1.cbm"},
    {"role": "selected_cat_model_f2", "path": "reports/artifacts/g3a_cat_diversity/models/kpx_group_3_G3-F2.cbm"},
    {"role": "selected_cat_model_f3", "path": "reports/artifacts/g3a_cat_diversity/models/kpx_group_3_G3-F3.cbm"},
    {"role": "selected_cat_model_final", "path": "reports/artifacts/g3a_cat_diversity/models/kpx_group_3_FINAL.cbm"},
    {"role": "a4_anchor_test_prediction", "path": "reports/artifacts/g3a_v3_anchor_test_predictions.parquet"},
    {"role": "a4_composed_oof_prediction", "path": "reports/artifacts/g3a_composition_cat_only_oof_predictions.parquet"},
    {"role": "a4_composed_test_prediction", "path": "reports/artifacts/g3a_composition_cat_only_test_predictions.parquet"},
    {"role": "a4_changed_target_proof", "path": "reports/analysis_runs/gbdt_g3_version_a_a4_changed_target_proof.json"},
    {"role": "a5_confirm_candidate_config", "path": "reports/artifacts/g3a_cat_diversity_confirm_seed_20260718/candidate_config.json"},
    {"role": "a5_confirm_feature_lineage", "path": "reports/artifacts/g3a_cat_diversity_confirm_seed_20260718/feature_lineage.csv"},
    {"role": "a5_confirm_fold_metrics", "path": "reports/artifacts/g3a_cat_diversity_confirm_seed_20260718/fold_metrics.csv"},
    {"role": "a5_confirm_oof_prediction", "path": "reports/artifacts/g3a_cat_diversity_confirm_seed_20260718/oof_predictions.parquet"},
    {"role": "a5_confirm_test_prediction", "path": "reports/artifacts/g3a_cat_diversity_confirm_seed_20260718/test_predictions.parquet"},
    {"role": "a5_confirm_schema_f2", "path": "reports/artifacts/g3a_cat_diversity_confirm_seed_20260718/models/feature_schema_F2.csv"},
    {"role": "a5_confirm_schema_f3", "path": "reports/artifacts/g3a_cat_diversity_confirm_seed_20260718/models/feature_schema_F3.csv"},
    {"role": "a5_confirm_schema_final", "path": "reports/artifacts/g3a_cat_diversity_confirm_seed_20260718/models/feature_schema_FINAL.csv"},
    {"role": "a5_confirm_model_f1", "path": "reports/artifacts/g3a_cat_diversity_confirm_seed_20260718/models/kpx_group_3_G3-F1.cbm"},
    {"role": "a5_confirm_model_f2", "path": "reports/artifacts/g3a_cat_diversity_confirm_seed_20260718/models/kpx_group_3_G3-F2.cbm"},
    {"role": "a5_confirm_model_f3", "path": "reports/artifacts/g3a_cat_diversity_confirm_seed_20260718/models/kpx_group_3_G3-F3.cbm"},
    {"role": "a5_confirm_final_model", "path": "reports/artifacts/g3a_cat_diversity_confirm_seed_20260718/models/kpx_group_3_FINAL.cbm"},
    {"role": "provenance_gefs_inventory", "path": "reports/provenance/g3a_gefs_inventory.json"},
    {"role": "provenance_kma_inventory", "path": "reports/provenance/g3a_kma_inventory.json"},
    {"role": "provenance_ecmwf_inventory", "path": "reports/provenance/g3a_ecmwf_inventory.json"},
    {"role": "provenance_gefs_reconstruction", "path": "reports/provenance/g3a_gefs_reconstruction.json"},
    {"role": "provenance_kma_reconstruction", "path": "reports/provenance/g3a_kma_reconstruction.json"},
    {"role": "provenance_ecmwf_reconstruction", "path": "reports/provenance/g3a_ecmwf_reconstruction.json"},
    {"role": "provenance_reconstruction_script", "path": "scripts/reconstruct_g3a_external_features.py"},
    {"role": "provenance_gefs_license_attribution", "path": "docs/external_data_licenses/gefs_attribution.md"},
    {"role": "provenance_kma_license_attribution", "path": "docs/external_data_licenses/kma_attribution.md"},
    {"role": "provenance_ecmwf_license_attribution", "path": "docs/external_data_licenses/ecmwf_attribution.md"},
    {"role": "a6_authorization_decision", "path": "reports/analysis_runs/gbdt_g3_version_a_authorization_decision.json"},
)
REQUIRED_A0_A5_ROLES = tuple(spec["role"] for spec in CANONICAL_ARTIFACT_INVENTORY)
CANONICAL_LOCAL_PREDICTION_PATHS = {
    "cat_only": "reports/artifacts/g3a_composition_cat_only_test_predictions.parquet",
    "xgb_only": "reports/artifacts/g3a_composition_xgb_only_test_predictions.parquet",
    "cat_xgb": "reports/artifacts/g3a_composition_cat_xgb_test_predictions.parquet",
}

_QUEUE_RANK = {name: rank for rank, name in enumerate(INFORMATION_QUEUE_ORDER)}
_SUBMISSION_FILE_NAMES = {
    name: f"g3a_{name}_submit.csv" for name in INFORMATION_QUEUE_ORDER
}
_OPEN_METEO_TOKENS = ("open_meteo", "open-meteo", "open meteo", "openmeteo")
_CANONICAL_BY_ROLE = {spec["role"]: spec["path"] for spec in CANONICAL_ARTIFACT_INVENTORY}
_SUBMISSION_BY_ROLE = {
    spec["role"]: spec["path"] for spec in SUBMISSION_GRADE_ARTIFACT_INVENTORY
}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def manifest_sha256(manifest: Mapping[str, object]) -> str:
    encoded = json.dumps(
        dict(manifest),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def manifest_evidence_sha256(manifest: Mapping[str, object]) -> str:
    """Hash the immutable evidence graph without the self-referential A6 row."""

    payload = dict(manifest)
    artifacts = payload.get("artifacts")
    if isinstance(artifacts, list):
        payload["artifacts"] = [
            row
            for row in artifacts
            if not isinstance(row, Mapping)
            or row.get("role") != "a6_authorization_decision"
        ]
    return manifest_sha256(payload)


def _contains_open_meteo(value: object) -> bool:
    serialized = json.dumps(value, ensure_ascii=False, default=str).lower()
    return any(token in serialized for token in _OPEN_METEO_TOKENS)


def _reject_open_meteo(value: object, label: str) -> None:
    if _contains_open_meteo(value):
        raise ValueError(f"Open-Meteo is forbidden in G3 Version A {label}")


def _resolve_under_root(root: Path, value: object) -> tuple[str, Path]:
    if not isinstance(value, str) or not value:
        raise ValueError("artifact path must be a non-empty string")
    _reject_open_meteo(value, "artifact path")
    raw = Path(value)
    path = raw.resolve() if raw.is_absolute() else (root / raw).resolve()
    try:
        relative = path.relative_to(root.resolve()).as_posix()
    except ValueError as exc:
        raise ValueError(f"artifact path is outside root: {value}") from exc
    return relative, path


def _schema_fingerprint(frame: pd.DataFrame, prefix: str) -> str:
    payload = json.dumps(
        {
            "columns": [str(column) for column in frame.columns],
            "dtypes": [str(dtype) for dtype in frame.dtypes],
        },
        separators=(",", ":"),
    )
    return f"{prefix}-schema:{hashlib.sha256(payload.encode()).hexdigest()}"


def _read_structured(path: Path) -> object:
    suffix = path.suffix.lower()
    if suffix == ".json":
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"unable to inspect JSON artifact: {path}") from exc
    if suffix == ".csv":
        try:
            return pd.read_csv(path)
        except (OSError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
            raise ValueError(f"unable to inspect CSV artifact: {path}") from exc
    if suffix in {".parquet", ".pq"}:
        try:
            return pd.read_parquet(path)
        except (OSError, ValueError, ImportError) as exc:
            raise ValueError(f"unable to inspect parquet artifact: {path}") from exc
    if suffix in {".cbm", ".bin", ".model"}:
        return path.read_bytes()
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise ValueError(f"unsupported or unreadable artifact: {path}") from exc


def _semantic_open_meteo_check(role: str, structured: object) -> None:
    if role == "config_v7_source_quality_contract":
        if not isinstance(structured, Mapping):
            raise ValueError("source quality contract must be a JSON object")
        if structured.get("open_meteo_forbidden") is not True:
            raise ValueError("source quality contract must forbid Open-Meteo")
        forbidden = structured.get("forbidden_v7_sources")
        if not isinstance(forbidden, list) or not _contains_open_meteo(forbidden):
            raise ValueError("source quality contract must list Open-Meteo as forbidden")
        active = {
            key: value
            for key, value in structured.items()
            if key not in {"open_meteo_forbidden", "forbidden_v7_sources"}
        }
        _reject_open_meteo(active, f"semantic content for {role}")
        return
    if isinstance(structured, pd.DataFrame):
        _reject_open_meteo(list(structured.columns), f"columns for {role}")
        for column in structured.select_dtypes(include=["object", "string"]).columns:
            _reject_open_meteo(
                structured[column].dropna().astype(str).tolist(),
                f"lineage content for {role}",
            )
        return
    _reject_open_meteo(structured, f"semantic content for {role}")


def _inspect_artifact(path: Path, role: str) -> tuple[str, int, object]:
    structured = _read_structured(path)
    _semantic_open_meteo_check(role, structured)
    if isinstance(structured, pd.DataFrame):
        prefix = "parquet" if path.suffix.lower() in {".parquet", ".pq"} else "csv"
        return _schema_fingerprint(structured, prefix), len(structured), structured
    if isinstance(structured, Mapping):
        declared = structured.get("version", structured.get("schema_version"))
        schema = str(declared) if isinstance(declared, str) and declared else "json-object/v1"
        rows = structured.get("rows")
        return schema, len(rows) if isinstance(rows, list) else 1, structured
    if isinstance(structured, list):
        return "json-array/v1", len(structured), structured
    if isinstance(structured, bytes):
        return "binary/v1", 1, structured
    text = cast(str, structured)
    return "text/v1", len(text.splitlines()), text


def _artifact_record(root: Path, spec: Mapping[str, object]) -> dict[str, object]:
    role = spec.get("role")
    if not isinstance(role, str) or not role:
        raise ValueError("artifact role must be a non-empty string")
    _reject_open_meteo(role, "artifact role")
    relative, path = _resolve_under_root(root, spec.get("path"))
    if not path.is_file():
        raise ValueError(f"missing required artifact for {role}: {relative}")
    schema, row_count, _ = _inspect_artifact(path, role)
    return {
        "path": relative,
        "sha256": file_sha256(path),
        "schema_version": schema,
        "row_count": row_count,
        "role": role,
    }


def build_artifact_manifest(
    root: Path,
    *,
    grade: str = "analytical",
    additional_specs: Sequence[Mapping[str, object]] = (),
) -> dict[str, object]:
    root = root.resolve()
    if grade not in {"analytical", "submission"}:
        raise ValueError("manifest grade must be analytical or submission")
    grade_specs = SUBMISSION_GRADE_ARTIFACT_INVENTORY if grade == "submission" else ()
    specs = [*CANONICAL_ARTIFACT_INVENTORY, *grade_specs, *additional_specs]
    records = [_artifact_record(root, spec) for spec in specs]
    roles = [record["role"] for record in records]
    paths = [record["path"] for record in records]
    if len(roles) != len(set(roles)):
        raise ValueError("artifact roles must be unique")
    if len(paths) != len(set(paths)):
        raise ValueError("artifact paths must be unique")
    return {
        "version": ARTIFACT_MANIFEST_VERSION,
        "grade": grade,
        "artifacts": records,
        "open_meteo_forbidden": True,
    }


def _config_references(value: object) -> set[str]:
    references: set[str] = set()
    if isinstance(value, Mapping):
        for nested in value.values():
            references.update(_config_references(nested))
    elif isinstance(value, list):
        for nested in value:
            references.update(_config_references(nested))
    elif isinstance(value, str):
        normalized = value.replace("\\", "/")
        if normalized.startswith("configs/") and normalized.endswith(".json"):
            references.add(normalized)
    return references


def _validate_config_completeness(
    root: Path, records: Sequence[Mapping[str, object]]
) -> None:
    manifested = {cast(str, record["path"]) for record in records}
    references: set[str] = set()
    for record in records:
        path = root / cast(str, record["path"])
        if path.suffix.lower() == ".json":
            references.update(_config_references(_read_structured(path)))
    missing_references = sorted(references.difference(manifested))
    if missing_references:
        raise ValueError(
            "referenced config is absent from manifest: " + ", ".join(missing_references)
        )

    in_scope = {
        path.relative_to(root).as_posix()
        for path in (root / "configs").glob("gbdt_g3_version_a*.json")
        if path.name
        not in {
            "gbdt_g3_version_a_artifact_manifest.json",
            "gbdt_g3_version_a_publication_manifest.json",
        }
    }
    in_scope.update(
        spec["path"]
        for spec in CANONICAL_ARTIFACT_INVENTORY
        if spec["path"].startswith("configs/")
    )
    untracked = sorted(in_scope.difference(manifested))
    if untracked:
        raise ValueError("untracked in-scope config: " + ", ".join(untracked))


def validate_artifact_manifest(
    manifest: Mapping[str, object], root: Path, *, grade: str = "analytical"
) -> None:
    if manifest.get("version") != ARTIFACT_MANIFEST_VERSION:
        raise ValueError(f"manifest version must be {ARTIFACT_MANIFEST_VERSION}")
    if manifest.get("open_meteo_forbidden") is not True:
        raise ValueError("manifest must keep Open-Meteo forbidden")
    if grade not in {"analytical", "submission"}:
        raise ValueError("manifest grade must be analytical or submission")
    raw = manifest.get("artifacts")
    if not isinstance(raw, list) or not all(isinstance(row, Mapping) for row in raw):
        raise ValueError("manifest artifacts must be a list of objects")
    records = cast(list[Mapping[str, object]], raw)
    required_fields = {"path", "sha256", "schema_version", "row_count", "role"}
    if any(set(record) != required_fields for record in records):
        raise ValueError("manifest artifact fields are invalid")
    roles = [record.get("role") for record in records]
    paths = [record.get("path") for record in records]
    if len(roles) != len(set(roles)) or len(paths) != len(set(paths)):
        raise ValueError("manifest artifact paths and roles must be unique")
    missing_roles = sorted(set(REQUIRED_A0_A5_ROLES).difference(roles))
    if missing_roles:
        raise ValueError("manifest missing required artifact roles: " + ", ".join(missing_roles))
    if grade == "submission":
        submission_roles = {spec["role"] for spec in SUBMISSION_GRADE_ARTIFACT_INVENTORY}
        missing_submission = sorted(submission_roles.difference(roles))
        if missing_submission:
            raise ValueError(
                "manifest missing submission-grade artifact roles: "
                + ", ".join(missing_submission)
            )
    if manifest.get("grade") not in {grade, "submission"}:
        raise ValueError(f"manifest grade does not satisfy {grade} validation")
    for role, canonical_path in _CANONICAL_BY_ROLE.items():
        matching = [record for record in records if record.get("role") == role]
        if len(matching) != 1 or matching[0].get("path") != canonical_path:
            raise ValueError(f"canonical path mismatch for required role {role}")
    if grade == "submission":
        for role, canonical_path in _SUBMISSION_BY_ROLE.items():
            matching = [record for record in records if record.get("role") == role]
            if len(matching) != 1 or matching[0].get("path") != canonical_path:
                raise ValueError(f"canonical path mismatch for submission role {role}")

    root = root.resolve()
    for record in records:
        role = record.get("role")
        if not isinstance(role, str) or not role:
            raise ValueError("manifest role must be a string")
        relative, path = _resolve_under_root(root, record.get("path"))
        if relative != record["path"]:
            raise ValueError(f"manifest path is not canonical for {role}")
        if not path.is_file():
            raise ValueError(f"missing required artifact for {role}: {relative}")
        expected_sha = record.get("sha256")
        if not isinstance(expected_sha, str) or file_sha256(path) != expected_sha:
            raise ValueError(f"stale artifact sha256 mismatch for {role}")
        schema, row_count, _ = _inspect_artifact(path, role)
        if record.get("schema_version") != schema:
            raise ValueError(f"schema_version mismatch for {role}")
        if type(record.get("row_count")) is not int or record["row_count"] != row_count:
            raise ValueError(f"row_count mismatch for {role}")
    _validate_config_completeness(root, records)


def _read_manifested_csv(root: Path, role: str) -> pd.DataFrame:
    path = root / _CANONICAL_BY_ROLE[role]
    try:
        return pd.read_csv(path)
    except (OSError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        raise ValueError(f"unable to load manifested {role}") from exc


def _decision_submission_gate(
    a4: Mapping[str, object], a5: Mapping[str, object]
) -> tuple[str, bool]:
    a4_flag = a4.get("submission_authorized")
    a5_flag = a5.get("submission_authorized")
    a4_reason = a4.get("submission_block_reason")
    a5_reason = a5.get("submission_block_reason")
    if type(a4_flag) is not bool or type(a5_flag) is not bool:
        return "BLOCKED_DECISION_GATE_INVALID", False
    if a4_flag is not a5_flag or a4_reason != a5_reason:
        return "BLOCKED_DECISION_GATE_MISMATCH", False
    if a4_flag is False:
        reason = a4_reason if isinstance(a4_reason, str) and a4_reason else "BLOCKED_DECISION_GATE"
        return reason, False
    if a4_reason not in {None, "", "PASS"}:
        return "BLOCKED_DECISION_GATE_CONTRADICTION", False
    return "PASS", True


def derive_closeout_authorization(
    root: Path, manifest: Mapping[str, object]
) -> dict[str, object]:
    """Derive A6 state only from fresh manifested machine-readable artifacts."""

    root = root.resolve()
    validate_artifact_manifest(manifest, root, grade="analytical")
    source_scope = _read_manifested_csv(root, "a0_source_scope")
    source_selection = _read_manifested_csv(root, "provenance_v7_source_selection")
    selection_sources = {"gefs", "kma_safe", "ecmwf_det", "ecmwf_enfo", "ecmwf_thermo"}
    # Thermo is an ECMWF feature block covered by the deterministic ECMWF
    # provider package; it is not a fifth row in the Version A source-scope audit.
    scope_sources_required = {"gefs", "kma_safe", "ecmwf_det", "ecmwf_enfo"}
    selection_g3 = (
        source_selection.loc[
            source_selection["target"].astype(str).eq("kpx_group_3")
            & source_selection["source_id"].astype(str).isin(selection_sources)
        ]
        if {"target", "source_id"}.issubset(source_selection.columns)
        else pd.DataFrame()
    )
    selection_pass = (
        set(selection_g3.get("source_id", pd.Series(dtype=str)).astype(str))
        == selection_sources
        and "cutoff_state" in selection_g3
        and "coverage_state" in selection_g3
        and selection_g3["cutoff_state"].eq("PASS").all()
        and selection_g3["coverage_state"].eq("PASS").all()
    )
    scope_sources = (
        set(source_scope["source_id"].dropna().astype(str))
        if "source_id" in source_scope
        else set()
    )
    if "submission_state" not in source_scope or source_scope.empty:
        provenance_status = "BLOCKED_PROVENANCE_EVIDENCE"
    else:
        states = set(source_scope["submission_state"].dropna().astype(str))
        provenance_status = (
            "PASS"
            if (
                states
                and states.issubset({"PASS", "ELIGIBLE_FOR_SUBMISSION"})
                and scope_sources_required.issubset(scope_sources)
                and selection_pass
            )
            else "BLOCKED_PROVENANCE"
        )

    a4 = _load_canonical_decision(root, "a4_decision")
    a5 = _load_canonical_decision(root, "a5_confirmation_decision")
    decision_gate_status, decisions_authorize = _decision_submission_gate(a4, a5)

    a4_metrics = _read_manifested_csv(root, "a4_composition_metrics")
    selected_a4 = str(a4.get("selected_composition", ""))
    a4_rows = (
        a4_metrics.loc[a4_metrics["composition"].astype(str).eq(selected_a4)]
        if "composition" in a4_metrics
        else pd.DataFrame()
    )
    a4_distribution_status = "BLOCKED_DISTRIBUTION_EVIDENCE"
    if len(a4_rows) == 1:
        row = a4_rows.iloc[0]
        if row.get("gate") == "PASS" and row.get("test_distribution_guard") == "PASS":
            decision_distribution = a4.get("test_distribution")
            selected_distribution = (
                decision_distribution.get(selected_a4)
                if isinstance(decision_distribution, Mapping)
                else None
            )
            if isinstance(selected_distribution, Mapping) and selected_distribution.get("guard") == "PASS":
                a4_distribution_status = "PASS"

    a5_metrics_for_distribution = _read_manifested_csv(
        root, "a5_confirmation_metrics"
    )
    a5_distribution_audit = _read_manifested_csv(
        root, "a5_confirmation_distribution"
    )
    confirmation_runs = {
        str(value) for value in a5.get("confirmation_runs", [])
    } if isinstance(a5.get("confirmation_runs"), list) else set()
    metric_distribution_rows = (
        a5_metrics_for_distribution.loc[
            a5_metrics_for_distribution["run_id"].astype(str).isin(confirmation_runs)
        ]
        if "run_id" in a5_metrics_for_distribution
        else pd.DataFrame()
    )
    decision_distribution = a5.get("test_distribution")
    decision_distribution_pass = bool(
        confirmation_runs
        and isinstance(decision_distribution, Mapping)
        and all(
            isinstance(decision_distribution.get(run_id), Mapping)
            and decision_distribution[run_id].get("guard") == "PASS"
            for run_id in confirmation_runs
        )
    )
    metric_distribution_pass = bool(
        confirmation_runs
        and set(metric_distribution_rows.get("run_id", pd.Series(dtype=str)).astype(str))
        == confirmation_runs
        and "test_distribution_guard" in metric_distribution_rows
        and metric_distribution_rows["test_distribution_guard"].eq("PASS").all()
    )
    audit_test_rows = (
        a5_distribution_audit.loc[
            a5_distribution_audit["composition"].astype(str).isin(confirmation_runs)
            & a5_distribution_audit["split"].astype(str).eq("test")
        ]
        if {"composition", "split"}.issubset(a5_distribution_audit.columns)
        else pd.DataFrame()
    )
    audit_distribution_pass = bool(
        confirmation_runs
        and set(audit_test_rows.get("composition", pd.Series(dtype=str)).astype(str))
        == confirmation_runs
        and "fold_month_guard" in audit_test_rows
        and audit_test_rows["fold_month_guard"].eq("PASS").all()
    )
    explicit_a5_distribution_failure = bool(
        (not metric_distribution_rows.empty)
        and (
            (
                "test_distribution_guard" in metric_distribution_rows
                and (~metric_distribution_rows["test_distribution_guard"].eq("PASS")).any()
            )
            or (
                not audit_test_rows.empty
                and "fold_month_guard" in audit_test_rows
                and (~audit_test_rows["fold_month_guard"].eq("PASS")).any()
            )
        )
    )
    if a4_distribution_status != "PASS":
        distribution_status = a4_distribution_status
    elif decision_distribution_pass and metric_distribution_pass and audit_distribution_pass:
        distribution_status = "PASS"
    elif explicit_a5_distribution_failure:
        distribution_status = "FAIL_A5_CONFIRMATION_DISTRIBUTION"
    else:
        distribution_status = "BLOCKED_A5_DISTRIBUTION_EVIDENCE"

    roles = {
        record.get("role")
        for record in cast(list[Mapping[str, object]], manifest["artifacts"])
    }
    integrity_status = "BLOCKED_MISSING_SUBMISSION_PROOF"
    if (
        a4.get("status") == "A4_COMPLETE"
        and a4.get("final_decision") == "PROMOTE_LOCAL_ONLY"
        and selected_a4 == "cat_only"
        and "cat_only" in a4.get("eligible_candidates", [])
        and "a4_changed_target_proof" in roles
        and "a4_anchor_test_prediction" in roles
        and "a4_composed_test_prediction" in roles
    ):
        try:
            proof = _load_and_verify_proof(
                root,
                manifest,
                {
                    "local_test_prediction_path": _SUBMISSION_BY_ROLE["a4_composed_test_prediction"],
                    "local_test_prediction_sha256": _manifest_record_by_role(manifest, "a4_composed_test_prediction")["sha256"],
                    "anchor_test_prediction_path": _SUBMISSION_BY_ROLE["a4_anchor_test_prediction"],
                    "anchor_test_prediction_sha256": _manifest_record_by_role(manifest, "a4_anchor_test_prediction")["sha256"],
                    "changed_target_proof_path": _SUBMISSION_BY_ROLE["a4_changed_target_proof"],
                    "changed_target_proof_sha256": _manifest_record_by_role(manifest, "a4_changed_target_proof")["sha256"],
                    "_local_prediction_role": "a4_composed_test_prediction",
                    "_anchor_prediction_role": "a4_anchor_test_prediction",
                    "_changed_target_proof_role": "a4_changed_target_proof",
                },
                "cat_only",
            )
            if proof["g1_max_abs_delta"] == 0.0 and proof["g2_max_abs_delta"] == 0.0:
                integrity_status = "PASS"
        except ValueError:
            integrity_status = "BLOCKED_INTEGRITY_PROOF"

    confirmation_status = "HOLD_LOCAL_ONLY"
    if (
        a5.get("status") == "A5_COMPLETE"
        and a5.get("final_decision") == "CONFIRMED_LOCAL_ONLY"
        and a5.get("selected_composition") == "cat_only"
    ):
        metrics = _read_manifested_csv(root, "a5_confirmation_metrics")
        required_runs = set(a5.get("confirmation_runs", []))
        selected = (
            metrics.loc[metrics["run_id"].astype(str).isin(required_runs)]
            if "run_id" in metrics
            else pd.DataFrame()
        )
        if (
            required_runs
            and set(selected.get("run_id", pd.Series(dtype=str)).astype(str)) == required_runs
            and selected["gate"].isin({"PASS", "FAIL_TEST_DISTRIBUTION"}).all()
            and selected["g1_g2_exact_parity"].eq(True).all()  # noqa: E712
        ):
            confirmation_status = "PASS"
        else:
            confirmation_status = "BLOCKED_CONFIRMATION_EVIDENCE"

    submission_grade_status = "BLOCKED_SUBMISSION_GRADE_EVIDENCE"
    try:
        validate_artifact_manifest(manifest, root, grade="submission")
    except ValueError:
        pass
    else:
        submission_grade_status = "PASS"

    derived_states = {
        "provenance": provenance_status,
        "integrity": integrity_status,
        "distribution": distribution_status,
        "confirmation": confirmation_status,
    }
    authorized = (
        all(status == "PASS" for status in derived_states.values())
        and decisions_authorize
        and submission_grade_status == "PASS"
    )
    if authorized:
        final_action = "AUTHORIZE_INFORMATION_SUBMISSION"
    elif provenance_status != "PASS" or decision_gate_status == "BLOCKED_PROVENANCE":
        final_action = "BLOCKED_PROVENANCE"
    else:
        final_action = "HOLD_LOCAL_ONLY"
    return {
        "version": "gbdt_g3_version_a_a6_authorization_v1",
        "provenance_status": provenance_status,
        "integrity_status": integrity_status,
        "distribution_status": distribution_status,
        "confirmation_status": confirmation_status,
        "decision_gate_status": decision_gate_status,
        "submission_grade_status": submission_grade_status,
        "submission_authorized": authorized,
        "final_action": final_action,
        "evidence_manifest_sha256": manifest_evidence_sha256(manifest),
        "a4_decision_sha256": file_sha256(root / _CANONICAL_BY_ROLE["a4_decision"]),
        "a5_decision_sha256": file_sha256(root / _CANONICAL_BY_ROLE["a5_confirmation_decision"]),
        "automatic_upload": False,
    }


def _canonical_prediction_frame(frame: pd.DataFrame, label: str) -> pd.DataFrame:
    required = {"forecast_kst_dtm", *TARGET_COLUMNS}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"{label} missing prediction columns: {', '.join(missing)}")
    result = frame.loc[:, ["forecast_kst_dtm", *TARGET_COLUMNS]].copy()
    result["forecast_kst_dtm"] = pd.to_datetime(
        result["forecast_kst_dtm"], errors="raise"
    ).dt.strftime("%Y-%m-%d %H:%M:%S")
    if result["forecast_kst_dtm"].duplicated().any():
        raise ValueError(f"{label} has duplicate forecast keys")
    for target in TARGET_COLUMNS:
        result[target] = pd.to_numeric(result[target], errors="raise")
        if not np.isfinite(result[target].to_numpy(dtype=float)).all():
            raise ValueError(f"{label} contains non-finite predictions")
    return result.sort_values("forecast_kst_dtm", kind="stable").reset_index(drop=True)


def compute_changed_target_proof(
    anchor: pd.DataFrame, candidate: pd.DataFrame
) -> dict[str, object]:
    left = _canonical_prediction_frame(anchor, "anchor")
    right = _canonical_prediction_frame(candidate, "candidate")
    if left["forecast_kst_dtm"].tolist() != right["forecast_kst_dtm"].tolist():
        raise ValueError("anchor/candidate prediction keys do not match")
    deltas = {
        target: np.abs(
            right[target].to_numpy(dtype=float) - left[target].to_numpy(dtype=float)
        )
        for target in TARGET_COLUMNS
    }
    if np.any(deltas["kpx_group_1"] != 0.0) or np.any(deltas["kpx_group_2"] != 0.0):
        raise ValueError("candidate must preserve G1/G2 exact")
    g3_changed = deltas["kpx_group_3"] > 0.0
    if not np.any(g3_changed):
        raise ValueError("candidate must contain a concrete G3 change")
    return {
        "version": "gbdt_g3_version_a_changed_target_proof_v1",
        "key_column": "forecast_kst_dtm",
        "row_count": len(left),
        "changed_target": "kpx_group_3",
        "g1_max_abs_delta": float(deltas["kpx_group_1"].max(initial=0.0)),
        "g2_max_abs_delta": float(deltas["kpx_group_2"].max(initial=0.0)),
        "g3_changed_row_count": int(g3_changed.sum()),
        "g3_max_abs_delta": float(deltas["kpx_group_3"].max(initial=0.0)),
    }


def _read_prediction_artifact(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise ValueError(f"missing prediction artifact: {path}")
    if path.suffix.lower() in {".parquet", ".pq"}:
        return pd.read_parquet(path)
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    raise ValueError(f"unsupported prediction artifact: {path}")


def _manifest_record_by_role(
    manifest: Mapping[str, object], role: str
) -> Mapping[str, object]:
    records = cast(list[Mapping[str, object]], manifest["artifacts"])
    matching = [record for record in records if record.get("role") == role]
    if len(matching) != 1:
        raise ValueError(f"manifest must contain exactly one {role}")
    return matching[0]


def _finite_delta_mapping(value: object, label: str) -> dict[str, float]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} is required")
    if set(value) != {"total", "one_minus_nmae", "ficr"}:
        raise ValueError(f"{label} must contain total/one_minus_nmae/ficr")
    result: dict[str, float] = {}
    for key, raw in value.items():
        if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not math.isfinite(float(raw)):
            raise ValueError(f"{label}.{key} must be finite")
        result[str(key)] = float(raw)
    return result


def _load_and_verify_proof(
    root: Path,
    manifest: Mapping[str, object],
    evidence: Mapping[str, object],
    candidate_id: str,
) -> dict[str, object]:
    fields = (
        "local_test_prediction_path",
        "local_test_prediction_sha256",
        "anchor_test_prediction_path",
        "anchor_test_prediction_sha256",
        "changed_target_proof_path",
        "changed_target_proof_sha256",
    )
    if any(not isinstance(evidence.get(field), str) or not evidence.get(field) for field in fields):
        raise ValueError(f"{candidate_id} prediction/proof paths and hashes are required")
    role_fields = {
        str(evidence.get("_local_prediction_role", f"candidate_{candidate_id}_local_prediction")): ("local_test_prediction_path", "local_test_prediction_sha256"),
        str(evidence.get("_anchor_prediction_role", f"candidate_{candidate_id}_anchor_prediction")): ("anchor_test_prediction_path", "anchor_test_prediction_sha256"),
        str(evidence.get("_changed_target_proof_role", f"candidate_{candidate_id}_changed_target_proof")): ("changed_target_proof_path", "changed_target_proof_sha256"),
    }
    resolved: dict[str, Path] = {}
    for role, (path_field, sha_field) in role_fields.items():
        record = _manifest_record_by_role(manifest, role)
        if record.get("path") != evidence[path_field]:
            raise ValueError(f"{path_field} is not bound to manifest")
        if record.get("sha256") != evidence[sha_field]:
            raise ValueError(f"{sha_field} is not bound to manifest")
        relative, path = _resolve_under_root(root, evidence[path_field])
        if file_sha256(path) != evidence[sha_field]:
            raise ValueError(f"{sha_field} does not match artifact bytes")
        resolved[path_field] = path

    expected_local = CANONICAL_LOCAL_PREDICTION_PATHS[candidate_id]
    if evidence["local_test_prediction_path"] != expected_local:
        raise ValueError("local_test_prediction_path violates canonical artifact contract")
    anchor = _read_prediction_artifact(resolved["anchor_test_prediction_path"])
    candidate = _read_prediction_artifact(resolved["local_test_prediction_path"])
    computed = compute_changed_target_proof(anchor, candidate)
    proof_path = resolved["changed_target_proof_path"]
    try:
        stored = json.loads(proof_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("changed-target proof artifact is invalid") from exc
    expected_stored = {
        **computed,
        "anchor_prediction_sha256": evidence["anchor_test_prediction_sha256"],
        "candidate_prediction_sha256": evidence["local_test_prediction_sha256"],
    }
    if stored != expected_stored:
        raise ValueError("changed-target proof does not match keyed prediction bytes")
    return expected_stored


def _metric_deltas(row: pd.Series, prefix: str = "portfolio_") -> dict[str, float]:
    columns = {
        "total": f"{prefix}score_delta",
        "one_minus_nmae": f"{prefix}one_minus_nmae_delta",
        "ficr": f"{prefix}ficr_delta",
    }
    result: dict[str, float] = {}
    for metric, column in columns.items():
        value = row.get(column)
        if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
            raise ValueError(f"manifested metric {column} is missing")
        value = float(value)
        if not math.isfinite(value):
            raise ValueError(f"manifested metric {column} is non-finite")
        result[metric] = value
    return result


def derive_information_candidate(
    root: Path,
    manifest: Mapping[str, object],
    candidate_id: str = "cat_only",
) -> dict[str, object]:
    """Derive queue metadata from manifested metrics, config, lineage, and proof."""

    if candidate_id != "cat_only":
        raise ValueError("only the A4/A5 selected Cat-only lineage is derivable")
    root = root.resolve()
    validate_artifact_manifest(manifest, root, grade="analytical")
    config_record = _manifest_record_by_role(manifest, "selected_cat_candidate_config")
    lineage_record = _manifest_record_by_role(manifest, "selected_cat_feature_lineage")
    config = _read_structured(root / cast(str, config_record["path"]))
    if not isinstance(config, Mapping):
        raise ValueError("selected Cat candidate config must be a JSON object")
    candidate = config.get("candidate")
    if not isinstance(candidate, Mapping):
        raise ValueError("selected Cat candidate config is missing candidate")
    if (
        candidate.get("run_id") != "g3a_cat_diversity"
        or candidate.get("family") != "catboost"
        or candidate.get("target") != "kpx_group_3"
    ):
        raise ValueError("selected Cat candidate identity is invalid")
    expected_blocks = set(FROZEN_CAT_BLOCK_FEATURE_COUNTS)
    blocks = candidate.get("blocks_by_stage")
    if (
        not isinstance(blocks, Mapping)
        or set(blocks.get("F3", [])) != expected_blocks
        or set(blocks.get("FINAL", [])) != expected_blocks
        or list(blocks.get("F3", [])) != list(blocks.get("FINAL", []))
    ):
        raise ValueError("selected Cat candidate block roster is invalid")

    lineage = _read_structured(root / cast(str, lineage_record["path"]))
    if not isinstance(lineage, pd.DataFrame):
        raise ValueError("selected Cat feature lineage must be tabular")
    required_lineage = {"run_id", "target", "feature", "block_id", "application_stage"}
    if not required_lineage.issubset(lineage.columns):
        raise ValueError("selected Cat feature lineage schema is incomplete")
    lineage = lineage.loc[
        lineage["run_id"].astype(str).eq("g3a_cat_diversity")
        & lineage["target"].astype(str).eq("kpx_group_3")
    ]
    stage_features: dict[str, list[str]] = {}
    stage_block_counts: dict[str, dict[str, int]] = {}
    for stage in ("F3", "FINAL"):
        stage_rows = lineage.loc[lineage["application_stage"].astype(str).eq(stage)]
        features = sorted(stage_rows["feature"].astype(str).unique())
        if len(stage_rows) != 85 or len(features) != 85:
            raise ValueError("selected Cat feature lineage must contain exact 85-feature stages")
        if set(stage_rows["block_id"].astype(str)) != expected_blocks:
            raise ValueError("selected Cat feature lineage block roster is invalid")
        block_counts = {
            str(block_id): int(count)
            for block_id, count in stage_rows.groupby("block_id", sort=True).size().items()
        }
        if block_counts != FROZEN_CAT_BLOCK_FEATURE_COUNTS:
            raise ValueError("selected Cat per-block feature counts are invalid")
        stage_features[stage] = features
        stage_block_counts[stage] = block_counts
    if stage_features["F3"] != stage_features["FINAL"]:
        raise ValueError("selected Cat F3/FINAL feature lineage differs")

    a4_metrics = _read_manifested_csv(root, "a4_composition_metrics")
    a4_rows = a4_metrics.loc[a4_metrics["composition"].astype(str).eq("cat_only")]
    if len(a4_rows) != 1:
        raise ValueError("manifested A4 Cat-only metric row is not unique")
    a5_metrics = _read_manifested_csv(root, "a5_confirmation_metrics")
    confirm_rows = a5_metrics.loc[a5_metrics["forecast_fit"].eq(True)]  # noqa: E712
    if len(confirm_rows) != 1:
        raise ValueError("manifested A5 forecast-fit metric row is not unique")

    proof_evidence = {
        "local_test_prediction_path": _SUBMISSION_BY_ROLE["a4_composed_test_prediction"],
        "local_test_prediction_sha256": _manifest_record_by_role(manifest, "a4_composed_test_prediction")["sha256"],
        "anchor_test_prediction_path": _SUBMISSION_BY_ROLE["a4_anchor_test_prediction"],
        "anchor_test_prediction_sha256": _manifest_record_by_role(manifest, "a4_anchor_test_prediction")["sha256"],
        "changed_target_proof_path": _SUBMISSION_BY_ROLE["a4_changed_target_proof"],
        "changed_target_proof_sha256": _manifest_record_by_role(manifest, "a4_changed_target_proof")["sha256"],
        "_local_prediction_role": "a4_composed_test_prediction",
        "_anchor_prediction_role": "a4_anchor_test_prediction",
        "_changed_target_proof_role": "a4_changed_target_proof",
    }
    proof = _load_and_verify_proof(root, manifest, proof_evidence, candidate_id)
    return {
        "candidate_id": "cat_only",
        "public_question": "Does the confirmed G3 Cat-only external-data replacement improve public FiCR?",
        "a4_deltas": _metric_deltas(a4_rows.iloc[0]),
        "a5_deltas": _metric_deltas(confirm_rows.iloc[0]),
        "prediction_lineage": {
            "run_id": "g3a_cat_diversity",
            "family": "catboost",
            "target": "kpx_group_3",
            "feature_count": 85,
            "feature_sha256": hashlib.sha256(
                "\n".join(stage_features["FINAL"]).encode("utf-8")
            ).hexdigest(),
            "blocks": sorted(expected_blocks),
            "block_feature_counts": stage_block_counts["FINAL"],
            "candidate_config_sha256": config_record["sha256"],
            "feature_lineage_sha256": lineage_record["sha256"],
        },
        **{
            key: value
            for key, value in proof_evidence.items()
            if not key.startswith("_")
        },
        "changed_target_proof": proof,
        "outcome_actions": {
            "positive": "PROMOTE_TO_TEAM_BENCHMARK",
            "neutral": "RETAIN_LOCAL_DIVERSITY_ONLY",
            "negative": "REJECT_AND_RETAIN_V3",
        },
        "eligible": True,
    }


def build_information_gain_queue(
    root: Path,
    manifest: Mapping[str, object],
    authorization: Mapping[str, object],
) -> list[dict[str, object]]:
    derived = derive_closeout_authorization(root, manifest)
    if dict(authorization) != derived:
        raise ValueError("authorization decision is not derived from fresh artifacts")
    if derived["submission_authorized"] is not True:
        return []
    a4 = _load_canonical_decision(root.resolve(), "a4_decision")
    a5 = _load_canonical_decision(root.resolve(), "a5_confirmation_decision")
    eligible = set(a4.get("eligible_candidates", [])).intersection(
        {str(a5.get("selected_composition", ""))}
    )
    return [
        derive_information_candidate(root, manifest, candidate_id)
        for candidate_id in INFORMATION_QUEUE_ORDER
        if candidate_id in eligible
    ]


def _validate_local_prediction_frame(frame: pd.DataFrame) -> pd.DataFrame:
    return _canonical_prediction_frame(frame, "local test prediction")


def write_local_test_predictions(
    predictions: pd.DataFrame, root: Path, candidate_id: str
) -> Path:
    if candidate_id not in CANONICAL_LOCAL_PREDICTION_PATHS:
        raise ValueError(f"unsupported information candidate: {candidate_id!r}")
    _reject_open_meteo(list(predictions.columns), "local prediction columns")
    canonical = _validate_local_prediction_frame(predictions)
    output = root.resolve() / CANONICAL_LOCAL_PREDICTION_PATHS[candidate_id]
    output.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=output.parent, prefix=f".{output.name}.", suffix=".parquet"
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        canonical.to_parquet(temporary, index=False)
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)
    return output


def _load_canonical_decision(root: Path, role: str) -> dict[str, object]:
    path = root / _CANONICAL_BY_ROLE[role]
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"unable to load {role}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"{role} must be a JSON object")
    return cast(dict[str, object], payload)


def _prepare_submission_frame(
    template: pd.DataFrame, predictions: pd.DataFrame
) -> pd.DataFrame:
    if tuple(template.columns) != SAMPLE_SUBMISSION_COLUMNS:
        raise ValueError("sample template schema must match canonical submission columns")
    if template["forecast_id"].duplicated().any() or template["forecast_kst_dtm"].duplicated().any():
        raise ValueError("sample template keys must be unique")
    local = _canonical_prediction_frame(predictions, "submission candidate")
    template_keys = pd.to_datetime(template["forecast_kst_dtm"], errors="raise").dt.strftime(
        "%Y-%m-%d %H:%M:%S"
    )
    if set(template_keys) != set(local["forecast_kst_dtm"]):
        raise ValueError("sample template keys do not match local predictions")
    indexed = local.set_index("forecast_kst_dtm").reindex(template_keys)
    if indexed.isna().any().any():
        raise ValueError("sample template mapping produced missing predictions")
    result = template.copy()
    for target in TARGET_COLUMNS:
        result[target] = indexed[target].to_numpy(dtype=float)
    return result


def _write_csv_atomically(frame: pd.DataFrame, output: Path) -> Path:
    output.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=output.parent, prefix=f".{output.name}.", suffix=".tmp"
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        frame.to_csv(temporary, index=False)
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)
    return output


def write_submission_candidates(
    closeout_decision: Mapping[str, object],
    manifest: Mapping[str, object],
    root: Path,
    output_dir: Path,
    sample_template_path: Path,
) -> dict[str, Path]:
    root = root.resolve()
    validate_artifact_manifest(manifest, root, grade="analytical")
    authorization = derive_closeout_authorization(root, manifest)
    if authorization["submission_authorized"] is not True:
        raise PermissionError(
            "fresh manifested provenance/integrity/distribution/confirmation "
            f"does not authorize submission: {authorization['final_action']}"
        )
    validate_artifact_manifest(manifest, root, grade="submission")
    manifested_a6 = _read_structured(root / _SUBMISSION_BY_ROLE["a6_authorization_decision"])
    if not isinstance(manifested_a6, Mapping):
        raise ValueError("manifested A6 authorization decision must be an object")
    if dict(closeout_decision) != dict(manifested_a6):
        raise ValueError("caller A6 decision differs from manifested authorization decision")
    for field in (
        "provenance_status",
        "integrity_status",
        "distribution_status",
        "confirmation_status",
        "decision_gate_status",
        "submission_grade_status",
        "submission_authorized",
        "final_action",
        "a4_decision_sha256",
        "a5_decision_sha256",
        "evidence_manifest_sha256",
    ):
        if manifested_a6.get(field) != authorization.get(field):
            raise ValueError(f"manifested A6 authorization field is stale: {field}")
    queue = build_information_gain_queue(root, manifest, authorization)
    if not queue:
        raise PermissionError("validated A4/A5 decisions authorize no information candidate")
    try:
        template = pd.read_csv(sample_template_path)
    except (OSError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        raise ValueError("unable to read sample submission template") from exc
    prepared: list[tuple[str, pd.DataFrame, Path]] = []
    for candidate in queue:
        candidate_id = cast(str, candidate["candidate_id"])
        local_path = root / cast(str, candidate["local_test_prediction_path"])
        submission = _prepare_submission_frame(
            template, _read_prediction_artifact(local_path)
        )
        prepared.append(
            (candidate_id, submission, output_dir / _SUBMISSION_FILE_NAMES[candidate_id])
        )
    return {
        candidate_id: _write_csv_atomically(frame, path)
        for candidate_id, frame, path in prepared
    }


def _write_json_atomically(payload: object, output: Path) -> Path:
    output.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=output.parent, prefix=f".{output.name}.", suffix=".tmp"
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        temporary.write_text(
            json.dumps(
                payload,
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
                allow_nan=False,
            )
            + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)
    return output


def _write_parquet_atomically(frame: pd.DataFrame, output: Path) -> Path:
    output.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=output.parent, prefix=f".{output.name}.", suffix=".parquet"
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        frame.to_parquet(temporary, index=False)
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)
    return output


def run_local_closeout(root: Path) -> dict[str, object]:
    """Materialize the fail-closed A6 audit without creating a submission CSV."""

    root = root.resolve()
    anchor_source = root / "open/gbdt_weighted_ensemble_v3_submit.csv"
    candidate_path = root / CANONICAL_LOCAL_PREDICTION_PATHS["cat_only"]
    if not anchor_source.is_file():
        raise ValueError(f"missing frozen V3 test anchor: {anchor_source}")
    if not candidate_path.is_file():
        raise ValueError(f"missing A4 Cat-only local prediction: {candidate_path}")

    try:
        anchor_source_frame = pd.read_csv(anchor_source)
    except (OSError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        raise ValueError("unable to read frozen V3 test anchor") from exc
    anchor_frame = _canonical_prediction_frame(anchor_source_frame, "V3 test anchor")
    candidate_frame = _read_prediction_artifact(candidate_path)
    anchor_path = root / _SUBMISSION_BY_ROLE["a4_anchor_test_prediction"]
    _write_parquet_atomically(anchor_frame, anchor_path)

    proof = compute_changed_target_proof(anchor_frame, candidate_frame)
    proof.update(
        {
            "anchor_prediction_sha256": file_sha256(anchor_path),
            "candidate_prediction_sha256": file_sha256(candidate_path),
        }
    )
    proof_path = root / _SUBMISSION_BY_ROLE["a4_changed_target_proof"]
    _write_json_atomically(proof, proof_path)

    local_proof_specs = [
        {
            "role": "a4_anchor_test_prediction",
            "path": _SUBMISSION_BY_ROLE["a4_anchor_test_prediction"],
        },
        {
            "role": "a4_composed_test_prediction",
            "path": _SUBMISSION_BY_ROLE["a4_composed_test_prediction"],
        },
        {
            "role": "a4_changed_target_proof",
            "path": _SUBMISSION_BY_ROLE["a4_changed_target_proof"],
        },
    ]
    evidence_manifest = build_artifact_manifest(
        root, additional_specs=local_proof_specs
    )
    authorization = derive_closeout_authorization(root, evidence_manifest)
    authorization_path = root / _SUBMISSION_BY_ROLE["a6_authorization_decision"]
    _write_json_atomically(authorization, authorization_path)

    manifest = build_artifact_manifest(
        root,
        additional_specs=[
            *local_proof_specs,
            {
                "role": "a6_authorization_decision",
                "path": _SUBMISSION_BY_ROLE["a6_authorization_decision"],
            },
        ],
    )
    validate_artifact_manifest(manifest, root, grade="analytical")
    if authorization["evidence_manifest_sha256"] != manifest_evidence_sha256(
        manifest
    ):
        raise ValueError("A6 authorization is not bound to the final evidence manifest")
    information_queue = build_information_gain_queue(root, manifest, authorization)

    submission_block_reason = (
        "PASS"
        if authorization["submission_authorized"] is True
        else "BLOCKED_CONFIRMATION_DISTRIBUTION_AND_PROVENANCE"
    )
    closeout = {
        "version": "gbdt_g3_version_a_a6_closeout_v1",
        "status": "A6_COMPLETE",
        "lifecycle_status": "COMPLETE",
        "final_decision": (
            "CONFIRMED_LOCAL_ONLY"
            if authorization["submission_authorized"] is True
            else "HOLD_LOCAL_ONLY"
        ),
        "selected_composition": (
            "cat_only" if authorization["submission_authorized"] is True else None
        ),
        "submission_authorized": authorization["submission_authorized"],
        "submission_block_reason": submission_block_reason,
        "final_action": authorization["final_action"],
        "authorization": authorization,
        "artifact_manifest_sha256": manifest_sha256(manifest),
        "information_submission": information_queue,
        "information_queue_size": len(information_queue),
        "automatic_upload": False,
        "open_meteo_forbidden": True,
    }
    queue_payload = {
        "version": "gbdt_g3_version_a_information_queue_v1",
        "queue_size": len(information_queue),
        "queue": information_queue,
        "automatic_upload": False,
    }

    publication_paths = {
        "analytical_manifest": "configs/gbdt_g3_version_a_artifact_manifest.json",
        "authorization_decision": (
            "reports/analysis_runs/gbdt_g3_version_a_authorization_decision.json"
        ),
        "terminal_closeout": "reports/analysis_runs/gbdt_g3_version_a_closeout.json",
        "information_queue": (
            "reports/analysis_runs/gbdt_g3_version_a_information_queue.json"
        ),
        "changed_target_proof": (
            "reports/analysis_runs/gbdt_g3_version_a_a4_changed_target_proof.json"
        ),
    }
    _write_json_atomically(manifest, root / publication_paths["analytical_manifest"])
    _write_json_atomically(closeout, root / publication_paths["terminal_closeout"])
    _write_json_atomically(queue_payload, root / publication_paths["information_queue"])
    publication_manifest = {
        "version": "gbdt_g3_version_a_publication_manifest_v1",
        "artifacts": [
            {
                "role": role,
                "path": path,
                "sha256": file_sha256(root / path),
            }
            for role, path in publication_paths.items()
        ],
        "open_meteo_forbidden": True,
    }
    _write_json_atomically(
        publication_manifest,
        root / "configs/gbdt_g3_version_a_publication_manifest.json",
    )
    return {
        "manifest": manifest,
        "publication_manifest": publication_manifest,
        "authorization": authorization,
        "closeout": closeout,
        "information_queue": information_queue,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Close out G3 Version A locally")
    parser.add_argument("--root", type=Path, default=Path("."))
    args = parser.parse_args()
    result = run_local_closeout(args.root)
    closeout = cast(dict[str, object], result["closeout"])
    print(
        "G3 Version A A6:",
        closeout["final_decision"],
        "queue_size=",
        closeout["information_queue_size"],
    )


__all__ = [
    "ARTIFACT_MANIFEST_VERSION",
    "CANONICAL_ARTIFACT_INVENTORY",
    "CANONICAL_LOCAL_PREDICTION_PATHS",
    "INFORMATION_QUEUE_ORDER",
    "REQUIRED_A0_A5_ROLES",
    "build_artifact_manifest",
    "build_information_gain_queue",
    "compute_changed_target_proof",
    "derive_closeout_authorization",
    "derive_information_candidate",
    "file_sha256",
    "manifest_sha256",
    "manifest_evidence_sha256",
    "run_local_closeout",
    "validate_artifact_manifest",
    "write_local_test_predictions",
    "write_submission_candidates",
]


if __name__ == "__main__":
    main()
