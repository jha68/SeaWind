from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import subprocess
from datetime import datetime, timezone
from numbers import Integral, Real
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import pandas as pd


TARGET_COLS = ["kpx_group_1", "kpx_group_2", "kpx_group_3"]
CAPACITY_KWH = {
    "kpx_group_1": 21600,
    "kpx_group_2": 21600,
    "kpx_group_3": 21000,
}
REPORT_DIR = Path("reports")
RUN_DIR = REPORT_DIR / "runs"
ANALYSIS_RUN_DIR = REPORT_DIR / "analysis_runs"
CONFIG_DIR = Path("configs")
DASHBOARD_PATH = REPORT_DIR / "dashboard.html"
MANIFEST_PATH = REPORT_DIR / "results_manifest.json"
OFFICIAL_SCORES_PATH = Path(os.environ.get("OFFICIAL_SCORES_PATH", REPORT_DIR / "official_scores.json"))
DACON_EVAL_URL = "https://dacon.io/competitions/official/236727/overview/evaluation"
FINAL_V3_DIAGNOSTICS_RUN_ID = "gbdt_v3_ensemble_diagnostics"
FINAL_V3_PREDICTION_RUN_ID = "gbdt_weighted_ensemble_v3"
G3_VERSION_A_ANALYSIS_TYPE = "gbdt_g3_version_a"
G3_VERSION_A_CATALOG_NAME = "gbdt_g3_version_a_catalog.json"
G3_VERSION_A_TABLE_ARTIFACTS = {
    "source_scope": "gbdt_g3_version_a_source_scope.csv",
    "replay_metrics": "gbdt_g3_version_a_replay_metrics.csv",
    "atomic_metrics": "gbdt_g3_version_a_atomic_metrics.csv",
    "package_metrics": "gbdt_g3_version_a_package_metrics.csv",
    "forward_selection": "gbdt_g3_version_a_forward_selection.csv",
    "interaction_metrics": "gbdt_g3_version_a_interaction_metrics.csv",
    "family_transfer": "gbdt_g3_version_a_family_metrics.csv",
    "fixed_slot_composition": "gbdt_g3_version_a_composition_metrics.csv",
    "distribution_audit": "gbdt_g3_version_a_distribution_audit.csv",
    "confirmation_metrics": "gbdt_g3_version_a_confirmation_metrics.csv",
    "confirmation_bootstrap": "gbdt_g3_version_a_confirmation_bootstrap.csv",
    "confirmation_distribution": "gbdt_g3_version_a_confirmation_distribution_audit.csv",
}
G3_VERSION_A_DECISION_NAME = "gbdt_g3_version_a_decision.json"
G3_VERSION_A_CONFIRMATION_DECISION_NAME = (
    "gbdt_g3_version_a_confirmation_decision.json"
)
G3_VERSION_A_CLOSEOUT_NAME = "gbdt_g3_version_a_closeout.json"
G3_VERSION_A_PUBLICATION_MANIFEST_NAME = (
    "gbdt_g3_version_a_publication_manifest.json"
)
G3_VERSION_A_REPORT_NAME = "gbdt_g3_version_a_report_ko.md"
V9_ANALYSIS_TYPE = "gbdt_v9_fusion_lifecycle"
V91_ANALYSIS_TYPE = "gbdt_v91_composition_repair"
TABM_V1_ANALYSIS_TYPE = "tabm_v1_integrity_review"
TABM_V1_REPORT_PATH = REPORT_DIR / "tabm_v1_smoke_report_ko.md"
TABM_V11_ANALYSIS_TYPE = "tabm_v11_bounded_review"
TABM_V11_REPORT_PATH = REPORT_DIR / "tabm_v11_bounded_report_ko.md"
V92_TABM_ANALYSIS_TYPE = "gbdt_v92_tabm_reanchor_validation"
V92_TABM_REPORT_PATH = REPORT_DIR / "gbdt_v92_tabm_reanchor_audit_ko.md"
TABICL_V1_ANALYSIS_TYPE = "tabicl_v1_frozen_bounded_evaluation"
TABICL_V1_REPORT_PATH = REPORT_DIR / "tabicl_v1_pilot_report_ko.md"
XRFM_V1_ANALYSIS_TYPE = "xrfm_v1_frozen_bounded_confirmation"
XRFM_V1_REPORT_PATH = REPORT_DIR / "xrfm_v1_report_ko.md"
V9_SUMMARY_ARTIFACTS = {
    "integrity_audit": "gbdt_v9_integrity_audit.json",
    "source_inventory": "gbdt_v9_source_inventory.csv",
    "feature_inventory": "gbdt_v9_feature_inventory.csv",
    "surface_decision": "gbdt_v9_surface_decision.json",
    "standalone_summary": "gbdt_v9_standalone_summary.json",
    "standalone_metrics": "gbdt_v9_standalone_metrics.csv",
    "ficr_migration": "gbdt_v9_ficr_migration.csv",
    "forward_selection": "gbdt_v9_forward_selection.json",
    "portfolio_summary": "gbdt_v9_portfolio_summary.json",
    "portfolio_metrics": "gbdt_v9_portfolio_metrics.csv",
    "execution_audit": "gbdt_v9_execution_audit.json",
    "budget_reconciliation": "gbdt_v9_budget_reconciliation.json",
    "confirmation": "gbdt_v9_confirmation.json",
    "submission_provenance": "gbdt_v9_submission_provenance.json",
    "closeout": "gbdt_v9_closeout.md",
    "closeout_manifest": "gbdt_v9_closeout_manifest.json",
}
V9_COUNT_LIMITS = {
    "artifact_runs": 8,
    "generation_outer_fits": 72,
    "mos_auxiliary_prepromotion_fits": 12,
}
V9_SURFACE_REQUIRED_ARTIFACTS = {"surface_decision"}
V9_FORWARD_REQUIRED_ARTIFACTS = V9_SURFACE_REQUIRED_ARTIFACTS | {
    "forward_selection"
}
V9_STANDALONE_REQUIRED_ARTIFACTS = V9_FORWARD_REQUIRED_ARTIFACTS | {
    "standalone_summary",
    "standalone_metrics",
    "ficr_migration",
}
V9_PORTFOLIO_REQUIRED_ARTIFACTS = V9_STANDALONE_REQUIRED_ARTIFACTS | {
    "portfolio_summary",
    "portfolio_metrics",
    "execution_audit",
    "budget_reconciliation",
    "confirmation",
}
V9_PROMOTION_REQUIRED_ARTIFACTS = V9_PORTFOLIO_REQUIRED_ARTIFACTS | {
    "integrity_audit",
    "source_inventory",
    "feature_inventory",
    "submission_provenance",
}
V9_PROVENANCE_REQUIRED_FIELDS = (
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
V9_SELECTED_IDENTITY_FIELDS = (
    "selected_candidate_id",
    "selected_candidate_run_id",
    "selected_parent_id",
    "selected_parent_run_id",
    "candidate_policy",
    "candidate_lineage_sha256",
)
V9_CLOSURE_STATES = (
    "CLOSED_NATIVE_REPLAY_FAILED",
    "CLOSED_NO_SOURCE_FUSION_GAIN",
    "CLOSED_NO_F3_CONFIRMATION",
    "CLOSED_NO_ENSEMBLE_GAIN",
    "HOLD_PROVENANCE",
    "PROMOTE_V9_LGB_SLOT",
)
V9_SOURCE_INVENTORY_COLUMNS = (
    "source_id",
    "source_family",
    "target",
    "wide_path",
    "row_count",
    "unique_hours",
    "first_target_time",
    "last_target_time",
    "eligible_rows",
    "missing_rows",
    "minimum_cutoff_margin_seconds",
    "availability_evidence",
    "provenance_state",
    "model_scope_state",
    "exclusion_reason",
)
V9_FEATURE_INVENTORY_COLUMNS = (
    "feature",
    "dtype",
    "block_id",
    "target_scope",
    "source_lineage",
    "is_quality_flag",
    "forbidden_reason",
)
V9_STANDALONE_COLUMNS = (
    "candidate_id",
    "candidate_run_id",
    "control_candidate_id",
    "control_run_id",
    "stage",
    "target",
    "official_score_delta",
    "official_ficr_delta",
    "official_one_minus_nmae_delta",
    "official_nmae_delta",
    "prediction_volume_ratio",
    "prediction_volume_abs_shift",
    "official_eval_rows",
)
V9_FICR_MIGRATION_COLUMNS = (
    "candidate_id",
    "candidate_run_id",
    "control_candidate_id",
    "control_run_id",
    "stage",
    "target",
    "before_unit_price",
    "after_unit_price",
    "error_direction",
    "row_count",
    "actual_mass",
    "settlement_delta_numerator",
)
V9_PORTFOLIO_COLUMNS = (
    "scope",
    "name",
    "official_score_delta",
    "official_ficr_delta",
    "official_one_minus_nmae_delta",
    "official_nmae_delta",
    "prediction_volume_ratio",
    "prediction_volume_abs_shift",
    "official_eval_rows",
    "passed",
    "anchor_rows_sha256",
    "candidate_rows_sha256",
    "contract_sha256",
    "closure_reason",
    "portfolio_evaluated",
    "standalone_status",
    "selected_candidate_id",
    "selected_candidate_run_id",
    "selected_parent_id",
    "selected_parent_run_id",
    "candidate_policy",
    "candidate_lineage_sha256",
)


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def slugify(value: str) -> str:
    value = value.lower().strip()
    value = re.sub(r"[^a-z0-9]+", "_", value)
    value = value.strip("_")
    return value or "run"


def finite_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        converted = float(value)
    except (TypeError, ValueError):
        return None
    if converted != converted:
        return None
    return converted


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [json_safe(item) for item in value]
    if isinstance(value, tuple):
        return [json_safe(item) for item in value]
    if isinstance(value, Integral) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, Real) and not isinstance(value, bool):
        converted = float(value)
        return converted if math.isfinite(converted) else None
    return value


def write_strict_json(path: Path, payload: Any) -> Any:
    """Write a dashboard artifact with no non-finite JSON numeric constants."""
    safe_payload = json_safe(payload)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(safe_payload, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    return safe_payload


def _read_dashboard_csv(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig", newline="") as source:
        return [dict(row) for row in csv.DictReader(source)]


def _is_g3_version_a_package_row(row: dict[str, Any]) -> bool:
    descriptors = " ".join(
        str(row.get(key, ""))
        for key in ("run_id", "candidate_kind", "candidate_type", "role", "stage")
    ).upper()
    package_markers = (
        "PACKAGE",
        "FULL_EXT",
        "DET_ENFO",
        "COMMON_PLUS_SELECTED_ECMWF",
        "PHASE A2",
        "PHASE_A2",
    )
    return any(marker in descriptors for marker in package_markers)


def _g3_version_a_report_payload() -> dict[str, str]:
    report_path = REPORT_DIR / G3_VERSION_A_REPORT_NAME
    if not report_path.exists():
        return {}
    report_text = report_path.read_text(encoding="utf-8")
    return {
        "report_path": str(report_path),
        "report_ko_path": str(report_path),
        "report_markdown_ko": report_text,
    }


def _validated_g3_version_a_closeout(
    closeout_path: Path,
) -> tuple[dict[str, Any], str | None]:
    publication_path = CONFIG_DIR / G3_VERSION_A_PUBLICATION_MANIFEST_NAME
    if not closeout_path.exists() and not publication_path.exists():
        return {}, None
    if not closeout_path.exists() or not publication_path.exists():
        return {}, "BLOCKED_INCONSISTENT_CLOSEOUT"
    try:
        publication = json.loads(publication_path.read_text(encoding="utf-8"))
        if publication.get("version") != "gbdt_g3_version_a_publication_manifest_v1":
            raise ValueError("publication manifest version mismatch")
        raw_artifacts = publication.get("artifacts")
        if not isinstance(raw_artifacts, list):
            raise ValueError("publication artifacts must be a list")
        expected = {
            "analytical_manifest": "configs/gbdt_g3_version_a_artifact_manifest.json",
            "authorization_decision": (
                "reports/analysis_runs/gbdt_g3_version_a_authorization_decision.json"
            ),
            "terminal_closeout": (
                "reports/analysis_runs/gbdt_g3_version_a_closeout.json"
            ),
            "information_queue": (
                "reports/analysis_runs/gbdt_g3_version_a_information_queue.json"
            ),
            "changed_target_proof": (
                "reports/analysis_runs/gbdt_g3_version_a_a4_changed_target_proof.json"
            ),
        }
        by_role = {
            row.get("role"): row
            for row in raw_artifacts
            if isinstance(row, dict)
        }
        if set(by_role) != set(expected):
            raise ValueError("publication roles mismatch")
        root = CONFIG_DIR.parent.resolve()
        for role, relative in expected.items():
            row = by_role[role]
            if row.get("path") != relative:
                raise ValueError(f"publication path mismatch: {role}")
            path = (root / relative).resolve()
            path.relative_to(root)
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if row.get("sha256") != digest:
                raise ValueError(f"publication sha256 mismatch: {role}")
        closeout = json.loads(closeout_path.read_text(encoding="utf-8"))
        authorization = json.loads(
            (root / expected["authorization_decision"]).read_text(encoding="utf-8")
        )
        queue = json.loads(
            (root / expected["information_queue"]).read_text(encoding="utf-8")
        )
        if not isinstance(closeout, dict) or closeout.get("authorization") != authorization:
            raise ValueError("closeout authorization is unbound")
        queue_rows = queue.get("queue") if isinstance(queue, dict) else None
        if not isinstance(queue_rows, list):
            raise ValueError("information queue is invalid")
        if (
            closeout.get("information_submission") != queue_rows
            or closeout.get("information_queue_size") != len(queue_rows)
        ):
            raise ValueError("closeout queue is unbound")
        return closeout, None
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return {}, "BLOCKED_INCONSISTENT_CLOSEOUT"


def load_g3_version_a_dashboard_run() -> dict[str, Any]:
    """Build a source-backed G3 Version A dashboard run without fake artifacts."""

    table_paths = {
        key: ANALYSIS_RUN_DIR / filename
        for key, filename in G3_VERSION_A_TABLE_ARTIFACTS.items()
    }
    tables = {key: _read_dashboard_csv(path) for key, path in table_paths.items()}
    atomic_rows = tables.pop("atomic_metrics")
    package_controls = tables.pop("package_metrics")
    interaction_rows = tables.pop("interaction_metrics")
    if package_controls:
        source_attribution = atomic_rows
    else:
        package_controls = [
            row for row in atomic_rows if _is_g3_version_a_package_row(row)
        ]
        source_attribution = [
            row for row in atomic_rows if not _is_g3_version_a_package_row(row)
        ]
    package_controls.extend(interaction_rows)

    a4_decision_path = ANALYSIS_RUN_DIR / G3_VERSION_A_DECISION_NAME
    a5_decision_path = ANALYSIS_RUN_DIR / G3_VERSION_A_CONFIRMATION_DECISION_NAME
    closeout_path = ANALYSIS_RUN_DIR / G3_VERSION_A_CLOSEOUT_NAME

    def load_decision(path: Path) -> dict[str, Any]:
        if not path.exists():
            return {}
        loaded = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(loaded, dict):
            raise ValueError(f"{path} must contain a JSON object")
        return loaded

    a4_decision = load_decision(a4_decision_path)
    a5_decision = load_decision(a5_decision_path)
    closeout, closeout_error = _validated_g3_version_a_closeout(closeout_path)
    if closeout_error:
        closeout = {
            "status": "A6_INCONSISTENT",
            "lifecycle_status": "COMPLETE",
            "final_decision": "BLOCKED_INCONSISTENT_CLOSEOUT",
            "selected_composition": None,
            "submission_authorized": False,
            "submission_block_reason": closeout_error,
            "final_action": closeout_error,
        }
    decision = closeout or a5_decision or a4_decision

    publication_path = CONFIG_DIR / G3_VERSION_A_PUBLICATION_MANIFEST_NAME
    expected_paths = [
        *table_paths.values(),
        a4_decision_path,
        a5_decision_path,
        closeout_path,
        publication_path,
    ]
    available = sum(path.exists() for path in expected_paths)
    catalog_path = CONFIG_DIR / G3_VERSION_A_CATALOG_NAME
    if decision:
        declared_status = str(
            decision.get("lifecycle_status") or decision.get("status") or ""
        ).upper()
        lifecycle_status = (
            declared_status
            if declared_status in {"PLANNED", "RUNNING", "COMPLETE"}
            else "COMPLETE"
        )
    elif catalog_path.exists() or available:
        lifecycle_status = "RUNNING"
    else:
        lifecycle_status = "PLANNED"

    return {
        "run_id": "gbdt_g3_version_a",
        "run_name": "G3 Version A External Upgrade",
        "run_type": "analysis",
        "analysis_type": G3_VERSION_A_ANALYSIS_TYPE,
        "created_at_utc": str(
            decision.get("created_at_utc", "2026-07-18 00:00:00 UTC")
        ),
        "lifecycle_status": lifecycle_status,
        "final_decision": decision.get("final_decision"),
        "selected_composition": decision.get("selected_composition"),
        "source_scope": tables["source_scope"],
        "replay_metrics": tables["replay_metrics"],
        "source_attribution": source_attribution,
        "package_controls": package_controls,
        "forward_selection": tables["forward_selection"],
        "family_transfer": tables["family_transfer"],
        "fixed_slot_composition": tables["fixed_slot_composition"],
        "distribution_audit": tables["distribution_audit"],
        "confirmation_metrics": tables["confirmation_metrics"],
        "confirmation_bootstrap": tables["confirmation_bootstrap"],
        "confirmation_distribution": tables["confirmation_distribution"],
        "a4_decision": a4_decision,
        "a5_decision": a5_decision,
        "decision": decision,
        "artifact_progress": {
            "available": available,
            "expected": len(expected_paths),
            "missing": [str(path) for path in expected_paths if not path.exists()],
        },
        "artifact_paths": {
            key: str(path) for key, path in table_paths.items()
        }
        | {
            "a4_decision": str(a4_decision_path),
            "a5_decision": str(a5_decision_path),
            "closeout": str(closeout_path),
            "publication_manifest": str(publication_path),
            "catalog": str(catalog_path),
        },
        "submission": {
            "eligible": bool(decision.get("submission_authorized", False)),
            "reason": decision.get(
                "submission_block_reason",
                decision.get("submission_reason", "BLOCKED_PROVENANCE"),
            ),
        },
        "information_submission": decision.get("information_submission", []),
    } | _g3_version_a_report_payload()


def _v9_canonical_sha256(payload: dict[str, Any]) -> str:
    unsigned = {key: value for key, value in payload.items() if key != "config_sha256"}
    encoded = json.dumps(
        unsigned,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _v9_file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _v9_is_git_indexed(path: Path) -> bool:
    root = Path(__file__).resolve().parent
    try:
        relative = Path(path).absolute().relative_to(root)
    except ValueError:
        return False
    result = subprocess.run(
        ["git", "ls-files", "--error-unmatch", "--", relative.as_posix()],
        cwd=root,
        check=False,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return result.returncode == 0


def _v9_matches_committed_content(path: Path) -> bool:
    """Require dashboard source bytes to equal both the index and HEAD blobs."""

    root = Path(__file__).resolve().parent
    try:
        relative = Path(path).absolute().relative_to(root).as_posix()
        working_tree = Path(path).read_bytes()
    except (ValueError, OSError):
        return False
    blobs: list[bytes] = []
    for object_name in (f":{relative}", f"HEAD:{relative}"):
        result = subprocess.run(
            ["git", "show", object_name],
            cwd=root,
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        if result.returncode != 0:
            return False
        blobs.append(result.stdout)
    return working_tree == blobs[0] == blobs[1]


def _v9_logical_paths() -> dict[str, Path]:
    return {
        key: ANALYSIS_RUN_DIR / filename
        for key, filename in V9_SUMMARY_ARTIFACTS.items()
    }


def _v9_path_available(
    key: str, path: Path, statuses: dict[str, str]
) -> bool:
    if not path.exists():
        statuses[key] = "not run"
        return False
    if not path.is_file() or path.is_symlink() or ANALYSIS_RUN_DIR.is_symlink():
        statuses[key] = "invalid"
        return False
    if not _v9_is_git_indexed(path):
        statuses[key] = "untracked"
        return False
    if not _v9_matches_committed_content(path):
        statuses[key] = "modified"
        return False
    statuses[key] = "available"
    return True


def _v9_read_signed_json(
    key: str,
    path: Path,
    statuses: dict[str, str],
    *,
    version: str,
    required: set[str],
) -> dict[str, Any]:
    if not _v9_path_available(key, path, statuses):
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        statuses[key] = "invalid"
        return {}
    if (
        not isinstance(payload, dict)
        or payload.get("version") != version
        or not required.issubset(payload)
        or payload.get("config_sha256") != _v9_canonical_sha256(payload)
    ):
        statuses[key] = "invalid"
        return {}
    return payload


def _v9_frozen_context() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    try:
        contract = json.loads(
            (CONFIG_DIR / "gbdt_v9_contract.json").read_text(encoding="utf-8")
        )
        catalog = json.loads(
            (CONFIG_DIR / "gbdt_v9_candidate_catalog.json").read_text(
                encoding="utf-8"
            )
        )
        final_schema = json.loads(
            (CONFIG_DIR / "gbdt_v9_final_feature_schema.json").read_text(
                encoding="utf-8"
            )
        )
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return {}, []
    if not all(isinstance(item, dict) for item in (contract, catalog, final_schema)):
        return {}, []
    candidates = catalog.get("candidates")
    budgets = contract.get("budgets")
    if (
        contract.get("config_sha256") != _v9_canonical_sha256(contract)
        or tuple(contract.get("closure_states", ())) != V9_CLOSURE_STATES
        or budgets != V9_COUNT_LIMITS
        or catalog.get("config_sha256") != _v9_canonical_sha256(catalog)
        or catalog.get("fold_schema") != contract.get("fold_schema")
        or final_schema.get("config_sha256") != _v9_canonical_sha256(final_schema)
        or not isinstance(candidates, list)
        or not all(isinstance(row, dict) for row in candidates)
        or [row.get("candidate_id") for row in candidates]
        != [f"C{index}" for index in range(7)]
        or len({row.get("run_id") for row in candidates}) != 7
    ):
        return {}, []
    return contract | {
        "catalog_sha256": catalog["config_sha256"],
        "final_candidate_schema_sha256": final_schema["config_sha256"],
    }, candidates


def _v9_candidate_pairs(candidates: list[dict[str, Any]]) -> dict[str, str]:
    return {
        str(row["candidate_id"]): str(row["run_id"])
        for row in candidates
        if isinstance(row, dict)
    }


def _v9_valid_identity(
    candidate_id: Any, run_id: Any, candidates: list[dict[str, Any]]
) -> bool:
    return (
        isinstance(candidate_id, str)
        and isinstance(run_id, str)
        and _v9_candidate_pairs(candidates).get(candidate_id) == run_id
    )


def _v9_read_exact_csv(
    key: str,
    path: Path,
    statuses: dict[str, str],
    *,
    columns: tuple[str, ...],
    evidence: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    if not _v9_path_available(key, path, statuses):
        return []
    try:
        with path.open(encoding="utf-8-sig", newline="") as source:
            reader = csv.DictReader(source)
            rows = [dict(row) for row in reader]
            observed_columns = tuple(reader.fieldnames or ())
    except (OSError, UnicodeDecodeError, csv.Error):
        statuses[key] = "invalid"
        return []
    if observed_columns != columns:
        statuses[key] = "invalid"
        return []
    if evidence is not None:
        expected = {
            "path",
            "sha256",
            "size_bytes",
            "row_count",
            "columns",
        }
        logical = f"reports/analysis_runs/{path.name}"
        if (
            not isinstance(evidence, dict)
            or set(evidence) != expected
            or evidence.get("path") != logical
            or evidence.get("sha256") != _v9_file_sha256(path)
            or evidence.get("size_bytes") != path.stat().st_size
            or evidence.get("row_count") != len(rows)
            or evidence.get("columns") != list(columns)
        ):
            statuses[key] = "invalid"
            return []
    return rows


def _v9_content_bound_diagnostic_rows(
    rows: list[dict[str, Any]],
    summary: dict[str, Any],
    candidates: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Discard rows that are not bound to the signed diagnostic lineage."""

    candidate_id = summary.get("candidate_id")
    candidate_run_id = summary.get("candidate_run_id")
    control_candidate_id = summary.get("control_candidate_id")
    control_run_id = summary.get("control_run_id")
    if not (
        _v9_valid_identity(candidate_id, candidate_run_id, candidates)
        and _v9_valid_identity(
            control_candidate_id, control_run_id, candidates[:2]
        )
    ):
        return []
    return [
        row
        for row in rows
        if row.get("candidate_id") == candidate_id
        and row.get("candidate_run_id") == candidate_run_id
        and row.get("control_candidate_id") == control_candidate_id
        and row.get("control_run_id") == control_run_id
        and row.get("stage") in {"F2", "F3", "POOLED"}
    ]


def _v9_content_bound_portfolio_rows(
    rows: list[dict[str, Any]], summary: dict[str, Any]
) -> list[dict[str, Any]]:
    identity_fields = (
        "selected_candidate_id",
        "selected_candidate_run_id",
        "selected_parent_id",
        "selected_parent_run_id",
        "candidate_policy",
        "candidate_lineage_sha256",
    )
    return [
        row
        for row in rows
        if all(
            str(row.get(field, "")) == str(summary.get(field, ""))
            for field in identity_fields
        )
    ]


def _v9_validate_integrity(payload: dict[str, Any]) -> bool:
    exact = {
        "version",
        "status",
        "teacher_blind",
        "source_contract",
        "sample_timestamp_source",
        "source_rows",
        "allowed_feature_count",
        "rejected_feature_count",
        "manifest_config_sha256",
        "availability_semantics",
        "artifact_sha256",
        "read_policy",
        "config_sha256",
    }
    artifact_hashes = payload.get("artifact_sha256")
    read_policy = payload.get("read_policy")
    return bool(
        set(payload) == exact
        and payload.get("status") == "PASS"
        and payload.get("teacher_blind") is True
        and isinstance(artifact_hashes, dict)
        and set(artifact_hashes)
        == {
            "configs/gbdt_v9_feature_manifest.json",
            "reports/analysis_runs/gbdt_v9_source_inventory.csv",
            "reports/analysis_runs/gbdt_v9_feature_inventory.csv",
        }
        and all(
            re.fullmatch(r"[0-9a-f]{64}", str(value)) is not None
            for value in artifact_hashes.values()
        )
        and isinstance(read_policy, dict)
        and read_policy
        == {
            "external_contract_paths_only": True,
            "sample_timestamp_column_only": True,
            "target_values_read": False,
            "prediction_values_read": False,
            "score_values_read": False,
        }
    )


def _v9_validate_surface(
    payload: dict[str, Any], contract: dict[str, Any], candidates: list[dict[str, Any]]
) -> bool:
    status = payload.get("status")
    failed_fields = {
        "version",
        "fold_schema",
        "status",
        "selected_candidate_id",
        "selected_run_id",
        "replay",
        "contract_sha256",
        "config_sha256",
    }
    selected_fields = failed_fields | {
        "selection_partition",
        "metric_combination",
        "metrics",
        "deltas",
        "target_deltas",
        "prediction_volume_ratio",
        "gates",
        "surface_gate",
        "artifact_evidence",
    }
    if (
        payload.get("contract_sha256") != contract.get("config_sha256")
        or payload.get("fold_schema") != contract.get("fold_schema")
        or not isinstance(payload.get("replay"), dict)
    ):
        return False
    if status == "CLOSED_NATIVE_REPLAY_FAILED":
        return (
            set(payload) == failed_fields
            and payload.get("selected_candidate_id") is None
            and payload.get("selected_run_id") is None
            and payload["replay"].get("status") != "PASS"
        )
    return status in {
        "RETAIN_C0_TRAINING_SURFACE",
        "SELECT_C1_TRAINING_SURFACE",
    } and (
        set(payload) == selected_fields
        and payload["replay"].get("status") == "PASS"
        and payload.get("selection_partition") == "F1"
        and payload.get("metric_combination") == "POOLED_CANONICAL_ROWS"
        and payload.get("surface_gate") == contract.get("surface_gate")
        and _v9_valid_identity(
            payload.get("selected_candidate_id"),
            payload.get("selected_run_id"),
            candidates[:2],
        )
    )


def _v9_validate_forward(
    payload: dict[str, Any], contract: dict[str, Any], candidates: list[dict[str, Any]]
) -> bool:
    exact = {
        "version",
        "f2_selection",
        "f3_selection",
        "stage_access",
        "contract_sha256",
        "catalog_sha256",
        "final_candidate_schema_sha256",
        "signed_forward_evidence",
        "config_sha256",
    }
    access = payload.get("stage_access")
    run_ids = [str(row["run_id"]) for row in candidates]
    if (
        set(payload) != exact
        or payload.get("contract_sha256") != contract.get("config_sha256")
        or payload.get("catalog_sha256") != contract.get("catalog_sha256")
        or payload.get("final_candidate_schema_sha256")
        != contract.get("final_candidate_schema_sha256")
        or not isinstance(access, dict)
        or set(access)
        != {
            "catalog_run_ids",
            "f1_selected_run_id",
            "pooled_f1_f2_selected_run_id",
        }
        or access.get("catalog_run_ids") != run_ids
        or access.get("f1_selected_run_id")
        != access.get("pooled_f1_f2_selected_run_id")
    ):
        return False
    for key in ("f2_selection", "f3_selection"):
        selection = payload.get(key)
        if not isinstance(selection, dict) or not _v9_valid_identity(
            selection.get("selected_candidate_id"),
            selection.get("selected_run_id"),
            candidates,
        ):
            return False
    return access.get("f1_selected_run_id") == payload["f2_selection"].get(
        "selected_run_id"
    ) and access.get("pooled_f1_f2_selected_run_id") == payload[
        "f3_selection"
    ].get("selected_run_id")


def _v9_source_fusion_component(
    forward: dict[str, Any], contract: dict[str, Any]
) -> dict[str, Any] | None:
    selection = forward.get("f3_selection")
    ranking = selection.get("ranking") if isinstance(selection, dict) else None
    if (
        not isinstance(ranking, list)
        or len(ranking) != 1
        or not isinstance(ranking[0], list)
        or len(ranking[0]) != 6
    ):
        return None
    scorecard = ranking[0]
    if scorecard[0] != selection.get("selected_candidate_id"):
        return None
    gate = contract.get("standalone_gate")
    if not isinstance(gate, dict):
        return None
    try:
        source_gates = {
            "pooled_materiality": bool(
                float(scorecard[1]) >= float(gate["pooled_total_min"])
                or float(scorecard[2])
                >= float(gate["pooled_ficr_alternative_min"])
            ),
            "worst_target": bool(
                float(scorecard[3]) >= float(gate["worst_target_min"])
            ),
        }
    except (KeyError, TypeError, ValueError):
        return None
    return {
        "status": "PASS" if all(source_gates.values()) else "FAIL",
        "selected_candidate_id": scorecard[0],
        "selected_run_id": selection.get("selected_run_id"),
        "ranking_scorecard": scorecard,
        "gates": source_gates,
    }


def _v9_validate_execution_audit(
    payload: dict[str, Any], contract: dict[str, Any]
) -> bool:
    exact = {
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
    retained = payload.get("retained_completed_fits")
    discarded = payload.get("discarded_completed_fit_lower_bounds")
    actual = payload.get("actual_execution_lower_bounds")
    evidence_basis = payload.get("evidence_basis")
    if (
        set(payload) != exact
        or payload.get("version") != "gbdt_v9_execution_audit_v1"
        or payload.get("scope") != "TASK10_ALL_EXECUTION_ATTEMPTS"
        or payload.get("count_semantics") != "COMPLETED_FIT_LOWER_BOUND"
        or payload.get("contract_sha256") != contract.get("config_sha256")
        or payload.get("partial_attempts_excluded") is not True
        or not isinstance(retained, dict)
        or set(retained) != count_fields
        or not isinstance(discarded, dict)
        or set(discarded) != count_fields
        or not isinstance(actual, dict)
        or set(actual) != count_fields
        or not isinstance(evidence_basis, list)
        or not evidence_basis
        or any(not isinstance(item, str) or not item for item in evidence_basis)
    ):
        return False
    values = [retained[field] for field in count_fields]
    values += [discarded[field] for field in count_fields]
    values += [actual[field] for field in count_fields]
    return all(type(value) is int and value >= 0 for value in values) and all(
        actual[field] == retained[field] + discarded[field]
        for field in count_fields
    )


def _v9_validate_budget(
    payload: dict[str, Any],
    contract: dict[str, Any],
    candidates: list[dict[str, Any]],
    confirmation: dict[str, Any],
    execution_audit: dict[str, Any],
    execution_audit_path: Path,
) -> bool:
    exact = {
        "version",
        "status",
        "contract_sha256",
        "catalog_sha256",
        "execution_audit",
        "retained_reproducibility",
        "actual_execution_lower_bounds",
        "confirmation_sha256",
        "config_sha256",
    }
    retained = payload.get("retained_reproducibility")
    if (
        set(payload) != exact
        or payload.get("version") != "gbdt_v9_budget_reconciliation_v2"
        or payload.get("contract_sha256") != contract.get("config_sha256")
        or payload.get("catalog_sha256") != contract.get("catalog_sha256")
        or not isinstance(retained, dict)
        or set(retained)
        != {
            "artifact_runs",
            "generation_outer_fits",
            "mos_auxiliary_prepromotion_fits",
            "catboost_fits",
            "xgboost_fits",
        }
        or retained.get("catboost_fits") != 0
        or retained.get("xgboost_fits") != 0
        or not execution_audit
        or not _v9_validate_execution_audit(execution_audit, contract)
    ):
        return False
    sections = {
        "artifact_runs": {"executed", "maximum", "run_ids"},
        "generation_outer_fits": {
            "executed",
            "maximum",
            "artifact_signatures",
            "ablation_outer_fits",
            "ablation_sha256",
            "confirmation_outer_fits",
        },
        "mos_auxiliary_prepromotion_fits": {
            "executed",
            "maximum",
            "ledger_sha256",
            "reservation_ids",
        },
    }
    valid_run_ids = {str(row["run_id"]) for row in candidates} | {
        "v9_confirmation_seed_20260719"
    }
    for key, fields in sections.items():
        section = retained.get(key)
        if (
            not isinstance(section, dict)
            or set(section) != fields
            or type(section.get("executed")) is not int
            or section["executed"] < 0
            or section.get("maximum") != V9_COUNT_LIMITS[key]
            or section["executed"] > section["maximum"]
        ):
            return False
    run_ids = retained["artifact_runs"].get("run_ids")
    generation = retained["generation_outer_fits"]
    signatures = generation.get("artifact_signatures")
    ablation_fits = generation.get("ablation_outer_fits")
    ablation_sha256 = generation.get("ablation_sha256")
    confirmation_fits = generation.get("confirmation_outer_fits")
    confirmation_run_id = "v9_confirmation_seed_20260719"
    if confirmation:
        expected_confirmation_sha256 = confirmation.get("config_sha256")
        confirmation_executed = confirmation.get("status") in {"PASS", "HOLD"}
        expected_confirmation_fits = (
            confirmation.get("outer_fit_count") if confirmation_executed else 0
        )
    else:
        expected_confirmation_sha256 = None
        confirmation_executed = False
        expected_confirmation_fits = 0
    mos = retained["mos_auxiliary_prepromotion_fits"]
    reservation_ids = mos.get("reservation_ids")
    ledger_sha256 = mos.get("ledger_sha256")
    audit_binding = payload.get("execution_audit")
    actual_lower_bounds = payload.get("actual_execution_lower_bounds")
    expected_actual = {
        "count_semantics": "COMPLETED_FIT_LOWER_BOUND",
        "partial_attempts_excluded": True,
    }
    for key in ("generation_outer_fits", "mos_auxiliary_prepromotion_fits"):
        retained_count = retained[key]["executed"]
        executed_lower_bound = execution_audit["actual_execution_lower_bounds"][key]
        discarded_lower_bound = execution_audit[
            "discarded_completed_fit_lower_bounds"
        ][key]
        maximum = V9_COUNT_LIMITS[key]
        expected_actual[key] = {
            "executed_lower_bound": executed_lower_bound,
            "maximum": maximum,
            "retained_completed": retained_count,
            "discarded_completed_lower_bound": discarded_lower_bound,
            "overrun_lower_bound": max(0, executed_lower_bound - maximum),
            "over_budget": executed_lower_bound > maximum,
        }
    expected_status = (
        "FAIL_EXECUTION_BUDGET_OVERRUN"
        if any(
            expected_actual[key]["over_budget"]
            for key in ("generation_outer_fits", "mos_auxiliary_prepromotion_fits")
        )
        else "INCONCLUSIVE_EXECUTION_BUDGET_LOWER_BOUND"
    )
    return (
        isinstance(audit_binding, dict)
        and audit_binding
        == {
            "path": "reports/analysis_runs/gbdt_v9_execution_audit.json",
            "sha256": _v9_file_sha256(execution_audit_path),
            "size_bytes": execution_audit_path.stat().st_size,
            "config_sha256": execution_audit.get("config_sha256"),
        }
        and actual_lower_bounds == expected_actual
        and payload.get("status") == expected_status
        and isinstance(run_ids, list)
        and len(run_ids) == len(set(run_ids))
        and run_ids == sorted(run_ids)
        and set(run_ids).issubset(valid_run_ids)
        and retained["artifact_runs"]["executed"] == len(run_ids)
        and payload.get("confirmation_sha256") == expected_confirmation_sha256
        and (confirmation_run_id in run_ids) is confirmation_executed
        and isinstance(signatures, list)
        and len(signatures) == len(set(signatures))
        and all(re.fullmatch(r"[0-9a-f]{64}", str(item)) for item in signatures)
        and ablation_fits in {0, len(TARGET_COLS)}
        and (
            ablation_sha256 is None
            if ablation_fits == 0
            else re.fullmatch(r"[0-9a-f]{64}", str(ablation_sha256)) is not None
        )
        and type(confirmation_fits) is int
        and 0 <= confirmation_fits <= 9
        and confirmation_fits == expected_confirmation_fits
        and generation["executed"]
        == len(signatures) + ablation_fits + confirmation_fits
        and isinstance(reservation_ids, list)
        and len(reservation_ids) == len(set(reservation_ids))
        and all(
            re.fullmatch(r"[0-9a-f]{64}", str(item))
            for item in reservation_ids
        )
        and mos["executed"] == 4 * len(reservation_ids)
        and (
            ledger_sha256 is None
            if not reservation_ids
            else re.fullmatch(r"[0-9a-f]{64}", str(ledger_sha256)) is not None
        )
    )


def _v9_validate_confirmation(
    payload: dict[str, Any], contract: dict[str, Any], candidates: list[dict[str, Any]]
) -> bool:
    exact = {
        "version",
        "status",
        "seed",
        "mode",
        "deterministic_equivalent",
        "outer_fit_count",
        "selected_candidate_id",
        "selected_candidate_run_id",
        "candidate_policy",
        "candidate_lineage_sha256",
        "selected_parent_id",
        "selected_parent_run_id",
        "evaluated_candidate_ids",
        "portfolio_total_delta",
        "ficr_delta",
        "hard_cohort_deltas",
        "worst_hard_cohort_delta",
        "hold_reasons",
        "confirmation_hold",
        "contract_sha256",
        "task7_evidence_sha256",
        "perturbation_evidence_sha256",
        "perturbation",
        "config_sha256",
    }
    outer_fits = payload.get("outer_fit_count")
    status = payload.get("status")
    candidate_id = payload.get("selected_candidate_id")
    not_run_shape = (
        payload.get("mode") == "NOT_RUN"
        and payload.get("deterministic_equivalent") is False
        and outer_fits == 0
        and payload.get("evaluated_candidate_ids") == []
        and payload.get("portfolio_total_delta") is None
        and payload.get("ficr_delta") is None
        and payload.get("hard_cohort_deltas") == {}
        and payload.get("worst_hard_cohort_delta") is None
        and payload.get("hold_reasons") == ["upstream_portfolio_closed"]
        and payload.get("perturbation_evidence_sha256") is None
        and payload.get("perturbation") is None
    )
    return bool(
        set(payload) == exact
        and status in {"PASS", "HOLD", "NOT_RUN_UPSTREAM_CLOSED"}
        and payload.get("seed") == 20260719
        and payload.get("contract_sha256") == contract.get("config_sha256")
        and payload.get("confirmation_hold") == contract.get("confirmation_hold")
        and type(outer_fits) is int
        and 0 <= outer_fits <= 9
        and _v9_valid_identity(
            candidate_id, payload.get("selected_candidate_run_id"), candidates
        )
        and _v9_valid_identity(
            payload.get("selected_parent_id"),
            payload.get("selected_parent_run_id"),
            candidates,
        )
        and isinstance(payload.get("candidate_policy"), str)
        and bool(payload["candidate_policy"])
        and all(
            re.fullmatch(r"[0-9a-f]{64}", str(payload.get(field, "")))
            is not None
            for field in ("candidate_lineage_sha256", "task7_evidence_sha256")
        )
        and payload.get("evaluated_candidate_ids")
        == ([candidate_id] if status in {"PASS", "HOLD"} else [])
        and (status != "NOT_RUN_UPSTREAM_CLOSED" or not_run_shape)
    )


def _v9_candidate_access(
    surface: dict[str, Any],
    forward: dict[str, Any],
    budget: dict[str, Any],
    portfolio_summary: dict[str, Any],
    candidates: list[dict[str, Any]],
) -> list[dict[str, str]]:
    if not any((surface, forward, budget, portfolio_summary)):
        return []
    access = forward.get("stage_access") if isinstance(forward, dict) else None
    f2_run_id = access.get("f1_selected_run_id") if isinstance(access, dict) else None
    f3_run_id = (
        access.get("pooled_f1_f2_selected_run_id")
        if isinstance(access, dict)
        else None
    )
    selected_control = surface.get("selected_run_id")
    retained = budget.get("retained_reproducibility", {})
    executed = retained.get("artifact_runs", {}).get("run_ids", [])
    c6_open = "v9_lgb_full_mos" in executed or portfolio_summary.get(
        "selected_candidate_id"
    ) == "C6"
    rows: list[dict[str, str]] = []
    for candidate in candidates:
        candidate_id = str(candidate["candidate_id"])
        run_id = str(candidate["run_id"])
        if candidate_id in {"C0", "C1"}:
            selected = run_id == selected_control
            role = (
                "TRAINING_SURFACE_CONTROL"
                if selected
                else "SURFACE_CONTROL_CANDIDATE"
            )
            f1_access = "OPEN" if surface else "NOT_RUN"
            f2_access = "OPEN_CONTROL" if selected and forward else "SEALED"
            f3_access = "OPEN_CONTROL" if selected and forward else "SEALED"
        elif candidate_id == "C6":
            role = "CONDITIONAL_MOS"
            f1_access = "NOT_APPLICABLE"
            f2_access = "NOT_APPLICABLE"
            f3_access = "OPEN_CONDITIONAL" if c6_open else "SEALED_CONDITIONAL"
        else:
            role = "SOURCE_FUSION"
            f1_access = "OPEN" if forward else "NOT_RUN"
            f2_access = "OPEN" if run_id == f2_run_id else "SEALED"
            f3_access = "OPEN" if run_id == f3_run_id else "SEALED"
        if f3_access.startswith("OPEN"):
            visible_through = "F3"
        elif f2_access.startswith("OPEN"):
            visible_through = "F2"
        elif f1_access == "OPEN":
            visible_through = "F1"
        else:
            visible_through = "not run"
        rows.append(
            {
                "candidate_id": candidate_id,
                "run_id": run_id,
                "role": role,
                "f1_access": f1_access,
                "f2_access": f2_access,
                "f3_access": f3_access,
                "visible_through": visible_through,
            }
        )
    return rows


def _v9_row_candidate(row: dict[str, Any]) -> str | None:
    for key in (
        "candidate_run_id",
        "selected_candidate_run_id",
        "run_id",
        "selected_run_id",
    ):
        value = row.get(key)
        if isinstance(value, str) and value:
            return value
    return None


def _v9_row_stage(row: dict[str, Any]) -> str:
    values = " ".join(
        str(row.get(key, ""))
        for key in ("stage", "fold", "fold_id", "name", "evaluation_fold")
    ).upper()
    if re.search(r"(?:^|[^A-Z0-9])F3(?:$|[^A-Z0-9])", values):
        return "F3"
    if re.search(r"(?:^|[^A-Z0-9])F2(?:$|[^A-Z0-9])", values):
        return "F2"
    if re.search(r"(?:^|[^A-Z0-9])F1(?:$|[^A-Z0-9])", values):
        return "F1"
    return ""


def _visible_v9_rows(
    rows: list[dict[str, Any]],
    candidate_access: list[dict[str, str]],
    *,
    closeout_complete: bool,
) -> list[dict[str, Any]]:
    open_f3 = {
        row["run_id"]
        for row in candidate_access
        if row.get("f3_access", "").startswith("OPEN")
    }
    visible = []
    for row in rows:
        candidate = _v9_row_candidate(row)
        if _v9_row_stage(row) == "F3":
            if not candidate:
                continue
            if not closeout_complete and candidate not in open_f3:
                continue
        visible.append(row)
    return visible


def _v9_closeout_fields(closeout: str) -> dict[str, str]:
    pattern = re.compile(
        r"\A# GBDT V9 Closeout\r?\n\r?\n"
        r"Terminal state: `([^`]+)`\r?\n"
        r"Final refit authorized: (YES|NO)\r?\n"
        r"Submission written: NO\r?\n"
        r"Provenance gate: ([A-Z0-9_]+)\r?\n"
        r"Confirmation gate: ([A-Z0-9_]+)\r?\n"
        r"Evidence SHA-256: `([0-9a-f]{64})`\r?\n\Z"
    )
    match = pattern.fullmatch(closeout)
    if not match:
        return {}
    state, authorized, provenance, confirmation, evidence_sha256 = match.groups()
    if state not in V9_CLOSURE_STATES:
        return {}
    expected_authorized = "YES" if state == "PROMOTE_V9_LGB_SLOT" else "NO"
    if authorized != expected_authorized:
        return {}
    return {
        "terminal_state": state,
        "final_refit_authorized": authorized,
        "provenance": provenance,
        "confirmation": confirmation,
        "evidence_sha256": evidence_sha256,
    }


def _v9_terminal_state(closeout: str) -> str:
    return _v9_closeout_fields(closeout).get("terminal_state", "not run")


def _v9_resolve_manifest_state(gates: dict[str, str]) -> str:
    if gates["native_replay"] != "PASS":
        return "CLOSED_NATIVE_REPLAY_FAILED"
    if gates["source_fusion"] != "PASS":
        return "CLOSED_NO_SOURCE_FUSION_GAIN"
    if gates["f3_confirmation"] != "PASS":
        return "CLOSED_NO_F3_CONFIRMATION"
    if gates["portfolio"] != "PROMOTE_V9_LGB_SLOT":
        return "CLOSED_NO_ENSEMBLE_GAIN"
    if gates["confirmation"] != "PASS":
        return "CLOSED_NO_F3_CONFIRMATION"
    if gates["provenance"] != "PASS":
        return "HOLD_PROVENANCE"
    return "PROMOTE_V9_LGB_SLOT"


def _v9_required_artifact_keys(
    terminal_state: str, gates: dict[str, str]
) -> set[str]:
    if terminal_state == "CLOSED_NATIVE_REPLAY_FAILED":
        return set(V9_SURFACE_REQUIRED_ARTIFACTS)
    if terminal_state == "CLOSED_NO_SOURCE_FUSION_GAIN":
        return set(V9_FORWARD_REQUIRED_ARTIFACTS)
    if (
        terminal_state == "CLOSED_NO_F3_CONFIRMATION"
        and gates["f3_confirmation"] != "PASS"
    ):
        return set(V9_STANDALONE_REQUIRED_ARTIFACTS)
    if terminal_state in {
        "CLOSED_NO_F3_CONFIRMATION",
        "CLOSED_NO_ENSEMBLE_GAIN",
    }:
        return set(V9_PORTFOLIO_REQUIRED_ARTIFACTS)
    if terminal_state in {"HOLD_PROVENANCE", "PROMOTE_V9_LGB_SLOT"}:
        return set(V9_PROMOTION_REQUIRED_ARTIFACTS)
    return set()


def _v9_c6_required_logical_paths(
    declared: set[str],
    selected_candidate_id: Any,
    *,
    provenance_status: str,
) -> set[str] | None:
    c6_selected = selected_candidate_id == "C6"
    c6_paths = {
        path for path in declared if path.startswith("reports/artifacts/gbdt_v9_c6_")
    }
    if not c6_selected or provenance_status != "PASS":
        return set() if not c6_paths else None
    fixed = {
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
    ledgers = {
        path
        for path in c6_paths
        if re.fullmatch(
            r"reports/artifacts/gbdt_v9_c6_mos_state/[0-9a-f]{64}/fit_ledger\.json",
            path,
        )
    }
    return c6_paths if c6_paths == fixed | ledgers and len(ledgers) == 1 else None


def _v9_manifest_gate_sequence_is_exact(gates: dict[str, str]) -> bool:
    """Require unevaluated downstream gates to remain NOT_RUN."""

    ordered = (
        ("native_replay", "PASS"),
        ("source_fusion", "PASS"),
        ("f3_confirmation", "PASS"),
        ("portfolio", "PROMOTE_V9_LGB_SLOT"),
        ("confirmation", "PASS"),
        ("provenance", "PASS"),
    )
    for index, (key, passing) in enumerate(ordered):
        if gates[key] == passing:
            continue
        return all(gates[later] == "NOT_RUN" for later, _ in ordered[index + 1 :])
    return True


def _v9_validate_closeout_manifest(
    manifest: dict[str, Any],
    *,
    closeout: str,
    paths: dict[str, Path],
    statuses: dict[str, str],
    contract: dict[str, Any],
    surface: dict[str, Any],
    forward: dict[str, Any],
    portfolio_summary: dict[str, Any],
    confirmation: dict[str, Any],
    submission_provenance: dict[str, Any],
) -> bool:
    exact = {
        "version",
        "terminal_state",
        "final_refit_authorized",
        "submission_written",
        "gates",
        "contract_sha256",
        "evidence_sha256",
        "evidence_components",
        "evidence_component_sha256",
        "required_upstream_artifacts",
        "upstream_artifact_sha256",
        "closeout_markdown",
        "config_sha256",
    }
    gate_keys = {
        "surface",
        "native_replay",
        "source_fusion",
        "f3_confirmation",
        "portfolio",
        "confirmation",
        "provenance",
    }
    gates = manifest.get("gates")
    evidence_components = manifest.get("evidence_components")
    state = manifest.get("terminal_state")
    expected_authorization = state == "PROMOTE_V9_LGB_SLOT"
    fields = _v9_closeout_fields(closeout)
    gate_domains = {
        "native_replay": {"PASS", "FAIL"},
        "source_fusion": {"PASS", "FAIL", "NOT_RUN"},
        "f3_confirmation": {"PASS", "FAIL", "NOT_RUN"},
        "portfolio": {
            "PROMOTE_V9_LGB_SLOT",
            "CLOSED_NO_ENSEMBLE_GAIN",
            "NOT_RUN",
        },
        "confirmation": {"PASS", "HOLD", "NOT_RUN_UPSTREAM_CLOSED", "NOT_RUN"},
        "provenance": {"PASS", "HOLD_PROVENANCE", "NOT_RUN"},
    }
    if not isinstance(evidence_components, dict) or not gate_keys.issubset(
        evidence_components
    ):
        return False
    derived_gates = {
        key: str(
            evidence_components[key].get("status", "")
            if isinstance(evidence_components[key], dict)
            else evidence_components[key]
        )
        for key in gate_keys
    }
    if (
        set(manifest) != exact
        or not isinstance(gates, dict)
        or set(gates) != gate_keys
        or gates != derived_gates
        or not all(isinstance(value, str) for value in gates.values())
        or any(gates[key] not in allowed for key, allowed in gate_domains.items())
        or state not in V9_CLOSURE_STATES
        or state != _v9_resolve_manifest_state(gates)
        or not _v9_manifest_gate_sequence_is_exact(gates)
        or type(manifest.get("final_refit_authorized")) is not bool
        or manifest["final_refit_authorized"] is not expected_authorization
        or manifest.get("submission_written") is not False
        or manifest.get("contract_sha256") != contract.get("config_sha256")
        or fields.get("terminal_state") != state
        or fields.get("provenance") != gates["provenance"]
        or fields.get("confirmation") != gates["confirmation"]
        or fields.get("evidence_sha256") != manifest.get("evidence_sha256")
        or manifest.get("evidence_sha256")
        != _v9_canonical_sha256({"evidence": evidence_components})
        or not surface
        or gates["surface"] != surface.get("status")
    ):
        return False
    replay = surface.get("replay")
    native_status = (
        "FAIL"
        if surface.get("status") == "CLOSED_NATIVE_REPLAY_FAILED"
        else replay.get("status") if isinstance(replay, dict) else None
    )
    if gates["native_replay"] != native_status:
        return False
    if gates["source_fusion"] != "NOT_RUN" and (
        not forward
        or evidence_components.get("source_fusion")
        != _v9_source_fusion_component(forward, contract)
    ):
        return False
    portfolio_component = evidence_components.get("portfolio")
    selected_identity: dict[str, Any] = {}
    if gates["portfolio"] != "NOT_RUN":
        if not isinstance(portfolio_component, dict) or not portfolio_summary:
            return False
        selected_identity = {
            field: portfolio_summary.get(field)
            for field in V9_SELECTED_IDENTITY_FIELDS
        }
        task7_sha256 = portfolio_component.get("task7_evidence_sha256")
        if (
            re.fullmatch(r"[0-9a-f]{64}", str(task7_sha256 or "")) is None
            or portfolio_component
            != {
                "status": portfolio_summary.get("status"),
                **selected_identity,
                "task7_evidence_sha256": task7_sha256,
            }
            or not confirmation
            or any(
                confirmation.get(field) != expected
                for field, expected in selected_identity.items()
            )
            or confirmation.get("task7_evidence_sha256") != task7_sha256
        ):
            return False
    confirmation_gate = (
        "NOT_RUN"
        if confirmation.get("status") == "NOT_RUN_UPSTREAM_CLOSED"
        else confirmation.get("status")
    ) if confirmation else "NOT_RUN"
    if gates["f3_confirmation"] != "PASS":
        if (
            gates["confirmation"] != "NOT_RUN"
            or evidence_components.get("confirmation") != {"status": "NOT_RUN"}
        ):
            return False
    elif confirmation:
        if gates["confirmation"] != confirmation_gate:
            return False
        expected_confirmation_component = (
            {
                "status": "NOT_RUN",
                "artifact_status": "NOT_RUN_UPSTREAM_CLOSED",
                "artifact_sha256": confirmation.get("config_sha256"),
            }
            if confirmation_gate == "NOT_RUN"
            else confirmation
        )
        if evidence_components.get("confirmation") != expected_confirmation_component:
            return False
    elif gates["confirmation"] != "NOT_RUN":
        return False
    provenance = evidence_components.get("provenance")
    provenance_exact = {
        "version",
        "status",
        "source_count",
        "required_fields",
        "checks",
        "failure_reasons",
        "phase0_audit_sha256",
        "source_inventory_file_sha256",
        "test_feature_recomputed_sha256",
        "task7_evidence_sha256",
        "selected_candidate_lineage_sha256",
        "final_feature_schema_sha256",
        "source_manifest_sha256",
        "sample_test_keys_sha256",
        "test_feature_rebuild_recipe_sha256",
        "raw_input_binding_sha256",
        "c6_mos_test_lineage_sha256",
        "contract_sha256",
        "config_sha256",
    }
    provenance_sha_fields = {
        "test_feature_recomputed_sha256",
        "task7_evidence_sha256",
        "selected_candidate_lineage_sha256",
        "final_feature_schema_sha256",
        "source_manifest_sha256",
        "sample_test_keys_sha256",
        "test_feature_rebuild_recipe_sha256",
        "raw_input_binding_sha256",
    }
    selected_task7 = {
        **selected_identity,
        "portfolio_status": gates["portfolio"],
        "task7_evidence_sha256": (
            portfolio_component.get("task7_evidence_sha256")
            if isinstance(portfolio_component, dict)
            else None
        ),
    }
    c6_lineage = submission_provenance.get("c6_mos_test_lineage")
    c6_selected = selected_identity.get("selected_candidate_id") == "C6"
    if gates["provenance"] == "PASS" and (
        not isinstance(provenance, dict)
        or set(provenance) != provenance_exact
        or provenance.get("version") != "gbdt_v9_submission_provenance_v2"
        or provenance.get("status") != "PASS"
        or provenance.get("failure_reasons") != []
        or provenance.get("required_fields")
        != list(V9_PROVENANCE_REQUIRED_FIELDS)
        or provenance.get("checks")
        != {field: True for field in V9_PROVENANCE_REQUIRED_FIELDS}
        or provenance.get("contract_sha256") != contract.get("config_sha256")
        or provenance.get("config_sha256") != _v9_canonical_sha256(provenance)
        or statuses.get("integrity_audit") != "available"
        or statuses.get("source_inventory") != "available"
        or provenance.get("phase0_audit_sha256")
        != _v9_file_sha256(paths["integrity_audit"])
        or provenance.get("source_inventory_file_sha256")
        != _v9_file_sha256(paths["source_inventory"])
        or any(
            re.fullmatch(r"[0-9a-f]{64}", str(provenance.get(field, "")))
            is None
            for field in provenance_sha_fields
        )
        or provenance.get("task7_evidence_sha256")
        != portfolio_component.get("task7_evidence_sha256")
        or provenance.get("selected_candidate_lineage_sha256")
        != _v9_canonical_sha256(selected_task7)
        or submission_provenance.get("selected_candidate_lineage")
        != selected_task7
        or (
            c6_selected
            and (
                not isinstance(c6_lineage, dict)
                or c6_lineage.get("version")
                != "gbdt_v9_c6_mos_test_lineage_v1"
                or c6_lineage.get("config_sha256")
                != _v9_canonical_sha256(c6_lineage)
                or any(
                    c6_lineage.get(field) != selected_identity.get(field)
                    for field in (
                        "selected_candidate_id",
                        "selected_candidate_run_id",
                        "selected_parent_id",
                        "selected_parent_run_id",
                    )
                )
                or provenance.get("c6_mos_test_lineage_sha256")
                != c6_lineage.get("config_sha256")
            )
        )
        or (
            not c6_selected
            and provenance.get("c6_mos_test_lineage_sha256") is not None
        )
    ):
        return False

    markdown = manifest.get("closeout_markdown")
    closeout_path = paths["closeout"]
    if (
        not isinstance(markdown, dict)
        or set(markdown) != {"path", "sha256", "size_bytes"}
        or markdown.get("path")
        != "reports/analysis_runs/gbdt_v9_closeout.md"
        or markdown.get("sha256") != _v9_file_sha256(closeout_path)
        or markdown.get("size_bytes") != closeout_path.stat().st_size
    ):
        return False

    upstream = manifest.get("upstream_artifact_sha256")
    required_keys = _v9_required_artifact_keys(str(state), gates)
    base_required_logical = {
        f"reports/analysis_runs/{paths[key].name}" for key in required_keys
    }
    declared_required = manifest.get("required_upstream_artifacts")
    if (
        not isinstance(declared_required, list)
        or declared_required != sorted(set(declared_required))
        or not all(isinstance(path, str) for path in declared_required)
    ):
        return False
    declared_set = set(declared_required)
    c6_required = _v9_c6_required_logical_paths(
        declared_set,
        selected_identity.get("selected_candidate_id"),
        provenance_status=gates["provenance"],
    )
    if (
        not required_keys
        or c6_required is None
        or declared_set != base_required_logical | c6_required
        or any(statuses.get(key) != "available" for key in required_keys)
    ):
        return False
    expected_upstream = {
        f"reports/analysis_runs/{paths[key].name}": _v9_file_sha256(paths[key])
        for key in required_keys
    }
    root = Path(__file__).resolve().parent
    for logical in c6_required:
        artifact_path = root / logical
        if (
            not artifact_path.is_file()
            or artifact_path.is_symlink()
            or any(parent.is_symlink() for parent in artifact_path.parents)
        ):
            return False
        expected_upstream[logical] = _v9_file_sha256(artifact_path)
    if upstream != expected_upstream:
        return False

    components = manifest.get("evidence_component_sha256")
    if (
        not isinstance(components, dict)
        or set(components) != set(evidence_components)
        or components
        != {
            key: _v9_canonical_sha256({"value": value})
            for key, value in sorted(evidence_components.items())
        }
    ):
        return False
    return (
        evidence_components.get("surface")
        == {"status": gates["surface"]}
        and evidence_components.get("native_replay")
        == {"status": gates["native_replay"]}
    )


def load_gbdt_v9_dashboard_run() -> dict[str, Any]:
    """Build the V9 lifecycle exclusively from bounded tracked summaries."""

    paths = _v9_logical_paths()
    statuses = {key: "not run" for key in paths}
    contract, candidates = _v9_frozen_context()
    integrity = _v9_read_signed_json(
        "integrity_audit",
        paths["integrity_audit"],
        statuses,
        version="gbdt_v9_integrity_audit_v1",
        required={"status", "artifact_sha256", "config_sha256"},
    )
    if integrity and not _v9_validate_integrity(integrity):
        statuses["integrity_audit"] = "invalid"
        integrity = {}
    surface = _v9_read_signed_json(
        "surface_decision",
        paths["surface_decision"],
        statuses,
        version="gbdt_v9_surface_decision_v1",
        required={
            "fold_schema",
            "status",
            "selected_candidate_id",
            "selected_run_id",
            "replay",
            "contract_sha256",
            "config_sha256",
        },
    )
    if surface and not _v9_validate_surface(surface, contract, candidates):
        statuses["surface_decision"] = "invalid"
        surface = {}
    forward = _v9_read_signed_json(
        "forward_selection",
        paths["forward_selection"],
        statuses,
        version="gbdt_v9_forward_selection_v2",
        required={"stage_access", "f2_selection", "f3_selection", "config_sha256"},
    )
    if forward and not _v9_validate_forward(forward, contract, candidates):
        statuses["forward_selection"] = "invalid"
        forward = {}
    confirmation = _v9_read_signed_json(
        "confirmation",
        paths["confirmation"],
        statuses,
        version="gbdt_v9_confirmation_v1",
        required={"status", "outer_fit_count", "contract_sha256", "config_sha256"},
    )
    if confirmation and not _v9_validate_confirmation(
        confirmation, contract, candidates
    ):
        statuses["confirmation"] = "invalid"
        confirmation = {}
    standalone_summary = _v9_read_signed_json(
        "standalone_summary",
        paths["standalone_summary"],
        statuses,
        version="gbdt_v9_standalone_summary_v1",
        required={
            "candidate_id",
            "candidate_run_id",
            "control_candidate_id",
            "control_run_id",
            "stages",
            "stage_access",
            "contract_sha256",
            "diagnostic_manifest_sha256",
            "files",
            "config_sha256",
        },
    )
    standalone = []
    migration = []
    if standalone_summary:
        forward_f3 = forward.get("f3_selection")
        source_fusion = _v9_source_fusion_component(forward, contract)
        exact_summary = {
            "version",
            "candidate_id",
            "candidate_run_id",
            "control_candidate_id",
            "control_run_id",
            "stages",
            "stage_access",
            "contract_sha256",
            "diagnostic_manifest_sha256",
            "files",
            "config_sha256",
        }
        valid_summary = (
            set(standalone_summary) == exact_summary
            and standalone_summary.get("contract_sha256")
            == contract.get("config_sha256")
            and standalone_summary.get("stages") == ["F2", "F3"]
            and isinstance(forward_f3, dict)
            and source_fusion is not None
            and (
                standalone_summary.get("candidate_id"),
                standalone_summary.get("candidate_run_id"),
            )
            == (
                forward_f3.get("selected_candidate_id"),
                forward_f3.get("selected_run_id"),
            )
            == (
                source_fusion.get("selected_candidate_id"),
                source_fusion.get("selected_run_id"),
            )
            and _v9_valid_identity(
                standalone_summary.get("candidate_id"),
                standalone_summary.get("candidate_run_id"),
                candidates,
            )
            and _v9_valid_identity(
                standalone_summary.get("control_candidate_id"),
                standalone_summary.get("control_run_id"),
                candidates[:2],
            )
            and standalone_summary.get("stage_access")
            == forward.get("stage_access")
            and isinstance(standalone_summary.get("files"), dict)
            and set(standalone_summary["files"])
            == {
                "gbdt_v9_standalone_metrics.csv",
                "gbdt_v9_ficr_migration.csv",
            }
        )
        if valid_summary:
            standalone = _v9_read_exact_csv(
                "standalone_metrics",
                paths["standalone_metrics"],
                statuses,
                columns=V9_STANDALONE_COLUMNS,
                evidence=standalone_summary["files"][
                    "gbdt_v9_standalone_metrics.csv"
                ],
            )
            migration = _v9_read_exact_csv(
                "ficr_migration",
                paths["ficr_migration"],
                statuses,
                columns=V9_FICR_MIGRATION_COLUMNS,
                evidence=standalone_summary["files"]["gbdt_v9_ficr_migration.csv"],
            )
            standalone = _v9_content_bound_diagnostic_rows(
                standalone, standalone_summary, candidates
            )
            migration = _v9_content_bound_diagnostic_rows(
                migration, standalone_summary, candidates
            )
            metric_stages = {str(row.get("stage")) for row in standalone}
            migration_stages = {str(row.get("stage")) for row in migration}
            if (
                statuses["standalone_metrics"] != "available"
                or statuses["ficr_migration"] != "available"
                or not standalone
                or not migration
                or not {"F2", "F3"}.issubset(metric_stages)
                or not {"F2", "F3"}.issubset(migration_stages)
            ):
                statuses["standalone_summary"] = "invalid"
                if not standalone or not {"F2", "F3"}.issubset(metric_stages):
                    statuses["standalone_metrics"] = "invalid"
                if not migration or not {"F2", "F3"}.issubset(
                    migration_stages
                ):
                    statuses["ficr_migration"] = "invalid"
                standalone = []
                migration = []
        else:
            statuses["standalone_summary"] = "invalid"

    portfolio_summary = _v9_read_signed_json(
        "portfolio_summary",
        paths["portfolio_summary"],
        statuses,
        version="gbdt_v9_portfolio_summary_v1",
        required={
            "status",
            "selected_candidate_id",
            "selected_candidate_run_id",
            "selected_parent_id",
            "selected_parent_run_id",
            "candidate_policy",
            "candidate_lineage_sha256",
            "contract_sha256",
            "summary",
            "rows",
            "config_sha256",
        },
    )
    portfolio = []
    if portfolio_summary:
        exact_portfolio = {
            "version",
            "status",
            "selected_candidate_id",
            "selected_candidate_run_id",
            "selected_parent_id",
            "selected_parent_run_id",
            "candidate_policy",
            "candidate_lineage_sha256",
            "contract_sha256",
            "summary",
            "rows",
            "config_sha256",
        }
        if (
            set(portfolio_summary) == exact_portfolio
            and portfolio_summary.get("contract_sha256")
            == contract.get("config_sha256")
            and _v9_valid_identity(
                portfolio_summary.get("selected_candidate_id"),
                portfolio_summary.get("selected_candidate_run_id"),
                candidates,
            )
            and _v9_valid_identity(
                portfolio_summary.get("selected_parent_id"),
                portfolio_summary.get("selected_parent_run_id"),
                candidates,
            )
            and isinstance(portfolio_summary.get("candidate_policy"), str)
            and bool(portfolio_summary["candidate_policy"])
            and re.fullmatch(
                r"[0-9a-f]{64}",
                str(portfolio_summary.get("candidate_lineage_sha256", "")),
            )
            is not None
        ):
            portfolio = _v9_read_exact_csv(
                "portfolio_metrics",
                paths["portfolio_metrics"],
                statuses,
                columns=V9_PORTFOLIO_COLUMNS,
                evidence=portfolio_summary.get("summary"),
            )
            portfolio = _v9_content_bound_portfolio_rows(
                portfolio, portfolio_summary
            )
            if statuses["portfolio_metrics"] != "available" or not portfolio:
                statuses["portfolio_summary"] = "invalid"
                if not portfolio:
                    statuses["portfolio_metrics"] = "invalid"
                portfolio = []
        else:
            statuses["portfolio_summary"] = "invalid"

    execution_audit = _v9_read_signed_json(
        "execution_audit",
        paths["execution_audit"],
        statuses,
        version="gbdt_v9_execution_audit_v1",
        required={
            "scope",
            "count_semantics",
            "partial_attempts_excluded",
            "retained_completed_fits",
            "discarded_completed_fit_lower_bounds",
            "actual_execution_lower_bounds",
            "evidence_basis",
            "contract_sha256",
            "config_sha256",
        },
    )
    if execution_audit and not _v9_validate_execution_audit(
        execution_audit, contract
    ):
        statuses["execution_audit"] = "invalid"
        execution_audit = {}
    budget = _v9_read_signed_json(
        "budget_reconciliation",
        paths["budget_reconciliation"],
        statuses,
        version="gbdt_v9_budget_reconciliation_v2",
        required={
            "status",
            "execution_audit",
            "retained_reproducibility",
            "actual_execution_lower_bounds",
            "config_sha256",
        },
    )
    if budget and not _v9_validate_budget(
        budget,
        contract,
        candidates,
        confirmation,
        execution_audit,
        paths["execution_audit"],
    ):
        statuses["budget_reconciliation"] = "invalid"
        budget = {}

    artifact_hashes = integrity.get("artifact_sha256")
    for key, columns in (
        ("source_inventory", V9_SOURCE_INVENTORY_COLUMNS),
        ("feature_inventory", V9_FEATURE_INVENTORY_COLUMNS),
    ):
        _v9_read_exact_csv(key, paths[key], statuses, columns=columns)
        logical = f"reports/analysis_runs/{paths[key].name}"
        if statuses[key] == "available" and (
            not isinstance(artifact_hashes, dict)
            or artifact_hashes.get(logical) != _v9_file_sha256(paths[key])
        ):
            statuses[key] = "invalid"

    submission_provenance = _v9_read_signed_json(
        "submission_provenance",
        paths["submission_provenance"],
        statuses,
        version="gbdt_v9_submission_provenance_manifest_v1",
        required={"config_sha256"},
    )

    closeout = ""
    terminal_state = "not run"
    closeout_available = _v9_path_available(
        "closeout", paths["closeout"], statuses
    )
    if closeout_available:
        try:
            closeout = paths["closeout"].read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            statuses["closeout"] = "invalid"
            closeout = ""
    closeout_manifest = _v9_read_signed_json(
        "closeout_manifest",
        paths["closeout_manifest"],
        statuses,
        version="gbdt_v9_closeout_manifest_v1",
        required={
            "terminal_state",
            "final_refit_authorized",
            "submission_written",
            "gates",
            "contract_sha256",
            "evidence_sha256",
            "evidence_components",
            "evidence_component_sha256",
            "required_upstream_artifacts",
            "upstream_artifact_sha256",
            "closeout_markdown",
            "config_sha256",
        },
    )
    if not (
        closeout_available
        and closeout_manifest
        and _v9_validate_closeout_manifest(
            closeout_manifest,
            closeout=closeout,
            paths=paths,
            statuses=statuses,
            contract=contract,
            surface=surface,
            forward=forward,
            portfolio_summary=portfolio_summary,
            confirmation=confirmation,
            submission_provenance=submission_provenance,
        )
    ):
        if closeout_available:
            statuses["closeout"] = "invalid"
        if closeout_manifest:
            statuses["closeout_manifest"] = "invalid"
        closeout = ""
    else:
        terminal_state = str(closeout_manifest["terminal_state"])
    closeout_complete = terminal_state != "not run"
    available_paths = [
        paths[key] for key, status in statuses.items() if status == "available"
    ]
    if closeout_complete:
        lifecycle_status = "COMPLETE"
    elif available_paths:
        lifecycle_status = "RUNNING"
    else:
        lifecycle_status = "NOT_RUN"

    retained_budget = budget.get("retained_reproducibility") if budget else None
    counts: dict[str, dict[str, Any]] = {}
    for key in V9_COUNT_LIMITS:
        section = retained_budget.get(key) if isinstance(retained_budget, dict) else None
        counts[key] = {
            "executed": section["executed"] if isinstance(section, dict) else "not run",
            "maximum": V9_COUNT_LIMITS[key],
            "source": (
                "gbdt_v9_budget_reconciliation.json"
                if isinstance(section, dict)
                else "not run"
            ),
        }

    if available_paths:
        latest = max(path.stat().st_mtime for path in available_paths)
        latest_source = datetime.fromtimestamp(latest, timezone.utc).strftime(
            "%Y-%m-%d %H:%M:%S UTC"
        )
    else:
        latest_source = "not run"
    artifact_status = dict(statuses)
    surface_payload = surface or {
        "status": "not run",
        "selected_candidate_id": None,
        "selected_run_id": None,
    }
    candidate_access = _v9_candidate_access(
        surface, forward, budget, portfolio_summary, candidates
    )
    visible_standalone = _visible_v9_rows(
        standalone, candidate_access, closeout_complete=closeout_complete
    )
    visible_portfolio = _visible_v9_rows(
        portfolio, candidate_access, closeout_complete=closeout_complete
    )
    visible_migration = _visible_v9_rows(
        migration, candidate_access, closeout_complete=closeout_complete
    )
    detailed_report_path = REPORT_DIR / "gbdt_v9_fusion_report_ko.md"
    report_text = closeout
    selected_report_path = paths["closeout"]
    if (
        closeout
        and detailed_report_path.is_file()
        and not detailed_report_path.is_symlink()
    ):
        try:
            detailed_report = detailed_report_path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            detailed_report = ""
        if detailed_report.startswith(
            "# GBDT V9 Feature-Level Multi-NWP Fusion 결과 보고서"
        ):
            report_text = detailed_report
            selected_report_path = detailed_report_path
    report_payload = (
        {
            "report_path": str(selected_report_path),
            "report_ko_path": str(selected_report_path),
            "report_markdown_ko": report_text,
        }
        if closeout
        else {}
    )
    return {
        "run_id": "gbdt_v9_fusion_lifecycle",
        "run_name": "GBDT V9 Feature-Level Multi-NWP Fusion",
        "run_type": "analysis",
        "analysis_type": V9_ANALYSIS_TYPE,
        "created_at_utc": (
            latest_source
            if latest_source != "not run"
            else "2026-07-19 00:00:00 UTC"
        ),
        "lifecycle_status": lifecycle_status,
        "terminal_state": terminal_state,
        "surface_decision": surface_payload,
        "integrity_audit": integrity or {"status": "not run"},
        "forward_selection": forward or {"status": "not run"},
        "confirmation": confirmation or {"status": "not run"},
        "standalone_metrics": visible_standalone,
        "portfolio_metrics": visible_portfolio,
        "ficr_migration": visible_migration,
        "candidate_access": candidate_access,
        "run_fit_counts": counts,
        "budget_status": budget.get("status", "not run") if budget else "not run",
        "actual_execution_lower_bounds": (
            budget.get("actual_execution_lower_bounds", {}) if budget else {}
        ),
        "closeout_markdown": closeout,
        "artifact_status": artifact_status,
        "artifact_sources": {
            **{key: str(path) for key, path in paths.items()},
            "detailed_report": str(detailed_report_path),
        },
        "freshness": {
            "latest_source_updated_at_utc": latest_source,
            "available_source_count": len(available_paths),
            "expected_source_count": len(paths),
            "missing_sources": [
                str(paths[key]) for key, status in statuses.items() if status != "available"
            ],
        },
        "caveats": [
            "Only canonical V9 summary bytes identical to both the Git index and HEAD are dashboard sources.",
            "Signed JSON self-hashes, the terminal closeout manifest, and all bound content hashes must validate.",
            "Missing summaries are shown as not run; V8 and G3 Version A are never fallback evidence.",
            "Local models and row-level Parquet artifacts are intentionally not required.",
            "Unidentified and unselected F3 metric/migration rows remain sealed until terminal closeout.",
        ],
    } | report_payload


def load_gbdt_v91_dashboard_run() -> dict[str, Any]:
    """Load V9.1 only from its bounded CSV/JSON/Markdown closeout evidence."""

    root = CONFIG_DIR.parent.resolve()
    analysis = ANALYSIS_RUN_DIR
    paths = {
        "attribution": analysis / "gbdt_v91_attribution_metrics.csv",
        "migration": analysis / "gbdt_v91_ficr_migration.csv",
        "conditions": analysis / "gbdt_v91_condition_slices.csv",
        "composition": analysis / "gbdt_v91_composition_metrics.csv",
        "sensitivity": analysis / "gbdt_v91_sensitivity_metrics.csv",
        "decision": analysis / "gbdt_v91_decision.json",
        "closeout": analysis / "gbdt_v91_closeout.md",
        "manifest": analysis / "gbdt_v91_closeout_manifest.json",
        "manifest_sha256": analysis / "gbdt_v91_closeout_manifest.sha256",
        "report": REPORT_DIR / "gbdt_v91_composition_repair_report_ko.md",
    }
    required = tuple(paths.values())
    missing = [str(path) for path in required if not path.is_file()]
    manifest_valid = not missing
    manifest: dict[str, Any] = {}
    if manifest_valid:
        try:
            manifest_digest = hashlib.sha256(paths["manifest"].read_bytes()).hexdigest()
            if paths["manifest_sha256"].read_text(encoding="utf-8").strip() != manifest_digest:
                raise ValueError("V9.1 manifest sidecar mismatch")
            manifest = json.loads(paths["manifest"].read_text(encoding="utf-8"))
            if manifest.get("version") != "gbdt_v91_closeout_manifest_v1":
                raise ValueError("V9.1 manifest version mismatch")
            for row in manifest.get("artifacts", []):
                artifact = (root / row["path"]).resolve()
                artifact.relative_to(root)
                if hashlib.sha256(artifact.read_bytes()).hexdigest() != row["sha256"]:
                    raise ValueError("V9.1 manifest artifact mismatch")
        except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
            manifest_valid = False
    decision: dict[str, Any] = {}
    report_text = ""
    if manifest_valid:
        decision = json.loads(paths["decision"].read_text(encoding="utf-8"))
        report_text = paths["report"].read_text(encoding="utf-8")
        if not report_text.startswith(
            "# GBDT V9.1 Zero-Fit Composition Repair 결과 보고서"
        ):
            manifest_valid = False
            report_text = ""
    composition = _read_dashboard_csv(paths["composition"]) if manifest_valid else []
    migration = _read_dashboard_csv(paths["migration"]) if manifest_valid else []
    conditions = _read_dashboard_csv(paths["conditions"]) if manifest_valid else []
    sensitivity = _read_dashboard_csv(paths["sensitivity"]) if manifest_valid else []
    attribution = _read_dashboard_csv(paths["attribution"]) if manifest_valid else []
    latest = (
        datetime.fromtimestamp(
            max(path.stat().st_mtime for path in required), timezone.utc
        ).strftime("%Y-%m-%d %H:%M:%S UTC")
        if manifest_valid
        else "not run"
    )
    axes = decision.get("decision_axes", {}) if decision else {}
    return {
        "run_id": "gbdt_v91_composition_repair",
        "run_name": "GBDT V9.1 Zero-Fit Composition Repair",
        "run_type": "analysis",
        "analysis_type": V91_ANALYSIS_TYPE,
        "created_at_utc": latest if latest != "not run" else "2026-07-20 00:00:00 UTC",
        "lifecycle_status": "COMPLETE" if manifest_valid else "NOT_RUN",
        "terminal_state": (
            manifest.get("terminal_state", "not run") if manifest_valid else "not run"
        ),
        "selected_primary_candidate": (
            decision.get("screen", {}).get("selected_primary_candidate")
            if decision
            else None
        ),
        "predictive_state": decision.get("predictive_state", "not run"),
        "operational_state": decision.get("operational_state", "not run"),
        "provenance_state": decision.get("provenance_state", "not run"),
        "decision_axes": axes,
        "composition_metrics": composition,
        "target_fold_metrics": [
            row for row in composition if row.get("scope_type") == "target_fold"
        ],
        "attribution_metrics": attribution,
        "ficr_migration": [
            row
            for row in migration
            if row.get("scope_type") == "hard_cohort"
            and row.get("scope_value") == "g2_2023_12"
        ],
        "condition_slices": conditions,
        "sensitivity_metrics": sensitivity,
        "artifact_status": {
            "manifest": "available" if manifest_valid else "invalid_or_missing",
            "missing": missing,
        },
        "artifact_sources": {key: str(path) for key, path in paths.items()},
        "report_path": str(paths["report"]) if manifest_valid else None,
        "report_ko_path": str(paths["report"]) if manifest_valid else None,
        "report_markdown_ko": report_text,
        "caveats": [
            "P1-P3 and S1 are exploratory; no independent confirmation is claimed.",
            "C6-minus-C5 evidence exists on F3 only.",
            "KMA provenance remains HOLD and no submission artifact is exposed.",
        ],
    }


def fmt(value: float | None, digits: int = 4) -> str:
    if value is None:
        return "N/A"
    return f"{value:.{digits}f}"


def read_prediction(path: Path) -> pd.DataFrame:
    import pandas as pd

    df = pd.read_csv(path, encoding="utf-8-sig")
    required_cols = ["forecast_id", "forecast_kst_dtm", *TARGET_COLS]
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ValueError(f"{path} is missing required columns: {missing}")
    df = df[required_cols].copy()
    df["forecast_kst_dtm"] = pd.to_datetime(df["forecast_kst_dtm"])
    for target in TARGET_COLS:
        df[target] = pd.to_numeric(df[target], errors="raise")
    return df


def competition_metric_from_arrays(answer: pd.DataFrame, prediction: pd.DataFrame) -> dict[str, Any]:
    import numpy as np

    group_nmae = []
    group_ficr = []
    groups = []

    for target in TARGET_COLS:
        actual = answer[target].to_numpy(dtype=float)
        forecast = prediction[target].to_numpy(dtype=float)
        capacity = CAPACITY_KWH[target]
        valid = actual >= capacity * 0.10

        actual = actual[valid]
        forecast = forecast[valid]

        if len(actual) == 0:
            groups.append(
                {
                    "target": target,
                    "rows": 0,
                    "nmae": None,
                    "one_minus_nmae": None,
                    "ficr": None,
                    "earned_settlement": None,
                    "max_settlement": None,
                }
            )
            continue

        error_rate = np.abs(forecast - actual) / capacity
        nmae = float(np.mean(error_rate))

        unit_price = np.select(
            [error_rate <= 0.06, error_rate <= 0.08],
            [4.0, 3.0],
            default=0.0,
        )
        earned_settlement = float(np.sum(actual * unit_price))
        max_settlement = float(np.sum(actual * 4.0))
        ficr = float(earned_settlement / max_settlement)

        group_nmae.append(nmae)
        group_ficr.append(ficr)
        groups.append(
            {
                "target": target,
                "rows": int(len(actual)),
                "nmae": nmae,
                "one_minus_nmae": float(1 - nmae),
                "ficr": ficr,
                "earned_settlement": earned_settlement,
                "max_settlement": max_settlement,
            }
        )

    if not group_nmae or not group_ficr:
        return {
            "mean_nmae": None,
            "one_minus_nmae": None,
            "ficr": None,
            "score": None,
            "groups": groups,
        }

    one_minus_nmae = float(1 - np.mean(group_nmae))
    ficr = float(np.mean(group_ficr))
    score = float(0.5 * one_minus_nmae + 0.5 * ficr)
    return {
        "mean_nmae": float(np.mean(group_nmae)),
        "one_minus_nmae": one_minus_nmae,
        "ficr": ficr,
        "score": score,
        "groups": groups,
    }


def compute_actual_metrics(prediction: pd.DataFrame, actual_path: Path) -> dict[str, Any]:
    import pandas as pd

    actual = pd.read_csv(actual_path, encoding="utf-8-sig")
    time_col = "forecast_kst_dtm" if "forecast_kst_dtm" in actual.columns else "kst_dtm"
    if time_col not in actual.columns:
        raise ValueError("Actual file must contain forecast_kst_dtm or kst_dtm.")
    missing = [col for col in TARGET_COLS if col not in actual.columns]
    if missing:
        raise ValueError(f"Actual file is missing target columns: {missing}")

    actual = actual[[time_col, *TARGET_COLS]].copy()
    actual[time_col] = pd.to_datetime(actual[time_col])
    merged = prediction.merge(actual, left_on="forecast_kst_dtm", right_on=time_col, suffixes=("_pred", "_true"))

    actual_aligned = pd.DataFrame({target: merged[f"{target}_true"] for target in TARGET_COLS})
    prediction_aligned = pd.DataFrame({target: merged[f"{target}_pred"] for target in TARGET_COLS})
    metrics = competition_metric_from_arrays(actual_aligned, prediction_aligned)

    return {
        "available": True,
        "source": str(actual_path),
        "mean_nmae": metrics["mean_nmae"],
        "one_minus_nmae": metrics["one_minus_nmae"],
        "ficr": metrics["ficr"],
        "score": metrics["score"],
        "groups": metrics["groups"],
        "note": "Matches the public DACON metric formula, including the 10% capacity filter and FICR unit prices.",
    }


def summarize_predictions(df: pd.DataFrame) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    import pandas as pd

    pred = df.copy()
    pred["date"] = pred["forecast_kst_dtm"].dt.date.astype(str)
    pred["month"] = pred["forecast_kst_dtm"].dt.to_period("M").astype(str)
    pred["hour"] = pred["forecast_kst_dtm"].dt.hour
    pred["weekday"] = pred["forecast_kst_dtm"].dt.day_name()
    pred["total"] = pred[TARGET_COLS].sum(axis=1)

    groups: dict[str, Any] = {}
    for target in TARGET_COLS:
        cap = CAPACITY_KWH[target]
        series = pred[target]
        groups[target] = {
            "capacity_kwh": cap,
            "min": finite_float(series.min()),
            "p10": finite_float(series.quantile(0.10)),
            "mean": finite_float(series.mean()),
            "median": finite_float(series.median()),
            "p90": finite_float(series.quantile(0.90)),
            "max": finite_float(series.max()),
            "total_mwh": finite_float(series.sum() / 1000),
            "mean_capacity_factor": finite_float(series.mean() / cap),
            "zero_hours": int((series <= 1e-9).sum()),
            "above_capacity_hours": int((series > cap).sum()),
        }

    peak_idx = pred["total"].idxmax()
    summary = {
        "row_count": int(len(pred)),
        "date_start": pred["forecast_kst_dtm"].min().strftime("%Y-%m-%d %H:%M:%S"),
        "date_end": pred["forecast_kst_dtm"].max().strftime("%Y-%m-%d %H:%M:%S"),
        "groups": groups,
        "portfolio": {
            "total_mwh": finite_float(pred["total"].sum() / 1000),
            "mean_hourly_kwh": finite_float(pred["total"].mean()),
            "max_hourly_kwh": finite_float(pred["total"].max()),
            "peak_time": pred.loc[peak_idx, "forecast_kst_dtm"].strftime("%Y-%m-%d %H:%M:%S"),
            "peak_value_kwh": finite_float(pred.loc[peak_idx, "total"]),
        },
        "quality_checks": {
            "nan_cells": int(pred[TARGET_COLS].isna().sum().sum()),
            "negative_values": int((pred[TARGET_COLS] < 0).sum().sum()),
            "above_capacity_values": int(
                sum((pred[target] > CAPACITY_KWH[target]).sum() for target in TARGET_COLS)
            ),
        },
    }

    daily = pred.groupby("date", as_index=False)[[*TARGET_COLS, "total"]].agg(["mean", "sum"])
    daily.columns = ["date", *[f"{col}_{stat}" for col, stat in daily.columns[1:]]]

    monthly = pred.groupby("month", as_index=False)[[*TARGET_COLS, "total"]].mean()
    hourly = pred.groupby("hour", as_index=False)[[*TARGET_COLS, "total"]].mean()
    weekday_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    weekday = pred.groupby("weekday", as_index=False)[[*TARGET_COLS, "total"]].mean()
    weekday["weekday"] = pd.Categorical(weekday["weekday"], categories=weekday_order, ordered=True)
    weekday = weekday.sort_values("weekday")

    return summary, daily, monthly, hourly.merge(weekday, how="outer") if False else hourly


def load_validation_metrics(path: Path | None) -> dict[str, Any]:
    if path is None or not path.exists():
        return {
            "available": False,
            "note": "Validation metrics were not provided for this run.",
            "targets": [],
            "local_validation_one_minus_nmae": None,
            "local_validation_ficr": None,
            "local_validation_score": None,
        }

    import numpy as np
    import pandas as pd

    df = pd.read_csv(path)
    targets = []
    nmae_values = []
    ficr_values = []
    for _, row in df.iterrows():
        nmae = finite_float(row.get("official_nmae"))
        if nmae is None:
            nmae = finite_float(row.get("normalized_mae"))
        ficr = finite_float(row.get("official_ficr"))
        if nmae is not None:
            nmae_values.append(nmae)
        if ficr is not None:
            ficr_values.append(ficr)
        targets.append(
            {
                "target": str(row.get("target")),
                "train_rows": int(row.get("train_rows", 0)),
                "valid_rows": int(row.get("valid_rows", 0)),
                "official_eval_rows": int(row.get("official_eval_rows", row.get("valid_rows", 0))),
                "best_iteration": int(row.get("best_iteration", 0)),
                "mae": finite_float(row.get("mae")),
                "rmse": finite_float(row.get("rmse")),
                "normalized_mae": finite_float(row.get("normalized_mae")),
                "official_nmae": nmae,
                "one_minus_nmae": None if nmae is None else float(1 - nmae),
                "ficr": ficr,
                "score": score_from_official(None if nmae is None else float(1 - nmae), ficr),
            }
        )

    average_nmae = float(np.mean(nmae_values)) if nmae_values else None
    average_ficr = float(np.mean(ficr_values)) if ficr_values else None
    one_minus_nmae = None if average_nmae is None else float(1 - average_nmae)
    return {
        "available": True,
        "source": str(path),
        "targets": targets,
        "average_normalized_mae": average_nmae,
        "local_validation_one_minus_nmae": one_minus_nmae,
        "local_validation_ficr": average_ficr,
        "local_validation_score": score_from_official(one_minus_nmae, average_ficr),
        "note": (
            "This is a local 2024 holdout summary from the training run. "
            "When official_nmae and official_ficr are present, it uses the same formula as DACON. "
            "It is still not the hidden DACON test score."
        ),
    }


def load_validation_deviation(path: Path | None) -> dict[str, Any]:
    if path is None or not path.exists():
        return {
            "available": False,
            "note": "Validation prediction residuals were not provided for this run.",
            "summary": [],
            "monthly": [],
            "hourly": [],
            "worst_rows": [],
        }

    import pandas as pd

    df = pd.read_csv(path, encoding="utf-8-sig")
    required_cols = ["forecast_kst_dtm", "target", "actual", "prediction", "residual", "abs_error", "error_rate"]
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ValueError(f"{path} is missing validation residual columns: {missing}")

    df["forecast_kst_dtm"] = pd.to_datetime(df["forecast_kst_dtm"])
    df["month"] = df["forecast_kst_dtm"].dt.strftime("%Y-%m")
    df["hour"] = df["forecast_kst_dtm"].dt.hour
    df["signed_error_rate"] = df["residual"] / df["target"].map(CAPACITY_KWH)

    summary = []
    for target, part in df.groupby("target", sort=False):
        summary.append(
            {
                "target": target,
                "rows": int(len(part)),
                "bias_kwh": finite_float(part["residual"].mean()),
                "mae_kwh": finite_float(part["abs_error"].mean()),
                "p50_abs_error_kwh": finite_float(part["abs_error"].quantile(0.50)),
                "p90_abs_error_kwh": finite_float(part["abs_error"].quantile(0.90)),
                "mean_error_rate": finite_float(part["error_rate"].mean()),
                "p90_error_rate": finite_float(part["error_rate"].quantile(0.90)),
                "over_prediction_hours": int((part["residual"] > 0).sum()),
                "under_prediction_hours": int((part["residual"] < 0).sum()),
            }
        )

    monthly = (
        df.groupby(["month", "target"], as_index=False)
        .agg(mae_kwh=("abs_error", "mean"), bias_kwh=("residual", "mean"), mean_error_rate=("error_rate", "mean"))
        .pivot(index="month", columns="target")
    )
    monthly.columns = [f"{target}_{metric}" for metric, target in monthly.columns]
    monthly = monthly.reset_index()

    hourly = (
        df.groupby(["hour", "target"], as_index=False)
        .agg(mae_kwh=("abs_error", "mean"), bias_kwh=("residual", "mean"), mean_error_rate=("error_rate", "mean"))
        .pivot(index="hour", columns="target")
    )
    hourly.columns = [f"{target}_{metric}" for metric, target in hourly.columns]
    hourly = hourly.reset_index()

    worst = df.sort_values("abs_error", ascending=False).head(12).copy()
    worst["forecast_kst_dtm"] = worst["forecast_kst_dtm"].dt.strftime("%Y-%m-%d %H:%M:%S")

    return {
        "available": True,
        "source": str(path),
        "summary": summary,
        "monthly": monthly.to_dict(orient="records"),
        "hourly": hourly.to_dict(orient="records"),
        "worst_rows": worst[
            ["forecast_kst_dtm", "target", "actual", "prediction", "residual", "abs_error", "error_rate"]
        ].to_dict(orient="records"),
        "note": "Residuals are prediction - actual on the local 2024 validation holdout.",
    }


def score_from_official(one_minus_nmae: float | None, ficr: float | None) -> float | None:
    if one_minus_nmae is None or ficr is None:
        return None
    return float(0.5 * one_minus_nmae + 0.5 * ficr)


def empty_official() -> dict[str, Any]:
    return {
        "one_minus_nmae": None,
        "ficr": None,
        "score": None,
        "updated_at_utc": None,
        "source": None,
        "note": "Official values can be entered after DACON submission.",
    }


def load_official_scores() -> dict[str, Any]:
    if not OFFICIAL_SCORES_PATH.exists():
        return {}
    with OFFICIAL_SCORES_PATH.open(encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"{OFFICIAL_SCORES_PATH} must contain a JSON object.")
    return data


def write_official_scores(scores: dict[str, Any]) -> None:
    OFFICIAL_SCORES_PATH.parent.mkdir(parents=True, exist_ok=True)
    OFFICIAL_SCORES_PATH.write_text(
        json.dumps(scores, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )


def normalize_official_score(
    one_minus_nmae: float | None = None,
    ficr: float | None = None,
    score: float | None = None,
    source: str | None = None,
    note: str | None = None,
    updated_at_utc: str | None = None,
) -> dict[str, Any]:
    one_minus_nmae = finite_float(one_minus_nmae)
    ficr = finite_float(ficr)
    score = finite_float(score)
    if score is None:
        score = score_from_official(one_minus_nmae, ficr)
    return {
        "one_minus_nmae": one_minus_nmae,
        "ficr": ficr,
        "score": score,
        "updated_at_utc": updated_at_utc or utc_now().strftime("%Y-%m-%d %H:%M:%S UTC"),
        "source": source or "manual",
        "note": note or "Saved official DACON submission result.",
    }


def save_official_score(
    run_id: str,
    one_minus_nmae: float | None = None,
    ficr: float | None = None,
    score: float | None = None,
    source: str | None = None,
    note: str | None = None,
    rebuild: bool = True,
) -> dict[str, Any]:
    scores = load_official_scores()
    scores[run_id] = normalize_official_score(
        one_minus_nmae=one_minus_nmae,
        ficr=ficr,
        score=score,
        source=source,
        note=note,
    )
    write_official_scores(scores)
    if rebuild:
        build_dashboard()
    return scores[run_id]


def official_for_run(run_id: str, fallback: dict[str, Any] | None = None) -> dict[str, Any]:
    official = empty_official()
    if fallback:
        official.update(fallback)
    stored = load_official_scores().get(run_id)
    if stored:
        official.update(stored)
    return official


def apply_official_scores(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    scores = load_official_scores()
    for run in runs:
        official = empty_official()
        official.update(run.get("official") or {})
        if run.get("run_id") in scores:
            official.update(scores[run["run_id"]])
        run["official"] = official
    return runs


def default_model_description(model_name: str, model_version: str | None = None) -> str:
    if "lightgbm" not in model_name.lower():
        return (
            "Model details were not provided for this run. "
            "Use --model-version and --model-description when creating reports so future runs remain traceable."
        )

    return """This run is the initial LightGBM tabular baseline for the SeaWind wind-power forecasting task. It trains one independent LightGBM regression model per KPX evaluation group (`kpx_group_1`, `kpx_group_2`, `kpx_group_3`) and writes a submission-style hourly prediction file for the hidden test period.

Target group meaning:
- `kpx_group_1`, `kpx_group_2`, and `kpx_group_3` are KPX evaluation groups, not necessarily separate wind-farm site names.
- According to `open/info.xlsx`, group 1 contains six VESTAS V126 turbines from phase 1 of 태백가덕산, with total capacity 21.6 MW.
- Group 2 contains the other six VESTAS V126 turbines from phase 1 of 태백가덕산, with total capacity 21.6 MW.
- Group 3 contains five UNISON U136 turbines from phase 2 across 태백가덕산 and 태백원동, with total capacity 21.0 MW.

Key pipeline details:
- Input labels come from `open/train/train_labels.csv`; forecast inputs come from LDAPS and GFS train/test weather files.
- LDAPS and GFS weather rows are aggregated by `forecast_kst_dtm` using grid-level means, then merged with labels or sample submission timestamps.
- Calendar features are added: month, day, hour, day of week, weekend flag, hour sine/cosine, and month sine/cosine.
- Missing feature values are handled with a median `SimpleImputer` fitted on training features.
- Validation uses a fixed time holdout starting at `2024-01-01 01:00:00`; rows before that are used for validation training and rows at or after that timestamp are used for local validation.
- The local validation score uses the public DACON-style formula when available: only actual generation at or above 10% of group capacity is evaluated, 1-nMAE is capacity-normalized, and FiCR settlement uses 4.0 / 3.0 / 0.0 unit prices at 6% / 8% error thresholds.
- Final submitted models are retrained per target on all available labeled rows using each target's best validation iteration, then predictions are clipped to each group's capacity.

Main LightGBM settings:
- Objective: regression; metric: MAE; boosting: GBDT.
- Initial validation estimators: 3000 with early stopping after 100 rounds.
- Learning rate: 0.03; num_leaves: 63; max_depth: -1; min_child_samples: 40.
- Subsample: 0.9 with subsample_freq 1; colsample_bytree: 0.85.
- Regularization: reg_alpha 0.1, reg_lambda 0.5.
- Random state: 42; force_col_wise enabled; n_jobs: -1.

Artifacts generated by this run:
- Submission: `open/lightgbm_submit.csv`
- Models: `open/lightgbm_models/kpx_group_1.txt`, `kpx_group_2.txt`, `kpx_group_3.txt`
- Preprocessing artifacts: `open/lightgbm_models/imputer.joblib`, `features.csv`
- Validation artifacts: `validation_metrics.csv`, `validation_predictions.csv`
"""


def default_model_description_ko(model_name: str, model_version: str | None = None) -> str:
    if "lightgbm" not in model_name.lower():
        return (
            "이 run의 상세 모델 설명은 별도로 제공되지 않았습니다. "
            "앞으로 report를 만들 때 --model-version과 --model-description을 함께 넣으면 "
            "나중에 어떤 모델 버전의 결과였는지 추적하기 쉽습니다."
        )

    return """이 run은 SeaWind 풍력발전량 예측을 위한 초기 LightGBM tabular baseline입니다. `kpx_group_1`, `kpx_group_2`, `kpx_group_3`별로 독립적인 LightGBM 회귀 모델을 하나씩 학습하고, hidden test 기간에 대한 제출 형식의 시간별 예측 파일을 생성합니다.

타깃 그룹 의미:
- `kpx_group_1`, `kpx_group_2`, `kpx_group_3`는 KPX 평가용 발전기 그룹이며, 반드시 서로 다른 풍력단지명과 1:1로 대응된다는 뜻은 아닙니다.
- `open/info.xlsx` 기준 group 1은 태백가덕산 1단계의 VESTAS V126 터빈 6기로 구성되며 총 설비용량은 21.6 MW입니다.
- group 2는 태백가덕산 1단계의 나머지 VESTAS V126 터빈 6기로 구성되며 총 설비용량은 21.6 MW입니다.
- group 3은 태백가덕산/태백원동 2단계의 UNISON U136 터빈 5기로 구성되며 총 설비용량은 21.0 MW입니다.

주요 학습 파이프라인:
- 라벨은 `open/train/train_labels.csv`, 예보 입력은 LDAPS/GFS train/test weather 파일을 사용합니다.
- LDAPS와 GFS 예보는 `forecast_kst_dtm` 기준으로 grid 평균을 낸 뒤 라벨 또는 sample submission 시간과 병합합니다.
- month, day, hour, day of week, weekend flag, hour/month sine/cosine 등의 시간 feature를 추가합니다.
- 결측 feature는 training feature에 맞춘 median `SimpleImputer`로 처리합니다.
- validation은 random split이 아니라 `2024-01-01 01:00:00` 이후를 holdout으로 두는 시간 기준 split입니다.
- local validation 점수는 공개 DACON 산식과 맞춰 실제 발전량이 설비용량의 10% 이상인 시간만 평가하고, 1-nMAE와 FiCR을 계산합니다.
- 최종 제출 모델은 각 target의 best validation iteration을 사용해 가능한 모든 labeled row로 다시 학습한 뒤, 예측값을 그룹별 설비용량 범위로 clip합니다.

주요 LightGBM 설정:
- Objective: regression, metric: MAE, boosting: GBDT.
- Validation 학습은 최대 3000 estimators와 early stopping 100 rounds를 사용합니다.
- Learning rate: 0.03, num_leaves: 63, max_depth: -1, min_child_samples: 40.
- Subsample: 0.9, colsample_bytree: 0.85.
- Regularization: reg_alpha 0.1, reg_lambda 0.5.
- Random state: 42, force_col_wise enabled, n_jobs: -1.

생성 산출물:
- 제출 파일: `open/lightgbm_submit.csv`
- 모델 파일: `open/lightgbm_models/kpx_group_1.txt`, `kpx_group_2.txt`, `kpx_group_3.txt`
- 전처리 산출물: `open/lightgbm_models/imputer.joblib`, `features.csv`
- validation 산출물: `validation_metrics.csv`, `validation_predictions.csv`
"""


def gbdt_ensemble_description_ko() -> str:
    return """이 run은 요청한 `gbdt_ensemble` 모델 계열입니다. 발전량 원값 대신 capacity factor를 타깃으로 사용하고, KPX 그룹별 개별 모델을 학습한 뒤 shared capacity-factor 모델과 ensemble합니다.

모델 구조:
- 타깃 변환: 각 그룹의 발전량을 `generation_kWh / group_capacity_kWh` 형태의 capacity factor로 변환해 학습합니다.
- 그룹별 모델: `kpx_group_1`, `kpx_group_2`, `kpx_group_3` 각각에 대해 LightGBM L1, LightGBM L2, CatBoost MAE 모델을 독립적으로 학습합니다.
- Shared 모델: `(timestamp, group)` row를 세로로 쌓고 `group_id`, `group_capacity` feature를 추가해 LightGBM L1 shared 모델을 학습합니다.
- 최종 blend: `0.70 * group_model_blend + 0.30 * shared_model`입니다. group blend는 `0.50 * lgb_l1 + 0.25 * lgb_l2 + 0.25 * cat_mae`입니다.

Feature engineering:
- LDAPS/GFS grid 예보를 forecast timestamp 기준으로 mean, std, min, max 집계합니다.
- U/V 성분으로 wind speed magnitude, direction sine/cosine, squared speed, clipped cubed speed, shear feature를 생성합니다.
- 허브고도 근처 proxy로 GFS 80m/100m wind speed와 LDAPS 50m mean wind estimate를 사용합니다.
- 그룹별 권장 LDAPS 근접 grid와 GFS grid 5를 사용해 grid-level wind feature와 근접 grid 통계를 추가합니다.
- LDAPS와 GFS의 풍속 차이/비율 feature를 추가해 예보 불확실성을 반영합니다.
- hour, month, day, day of week, day of year, cyclic encoding, weekend flag 등의 시간 feature를 추가합니다.
- 과거 라벨로 month-hour, day-of-year-hour, month, hour 기반 climatology feature를 만듭니다. 2024 validation에서는 validation leakage를 막기 위해 pre-2024 라벨만 사용합니다.

Validation:
- validation은 random split이 아니라 시간 기준 holdout입니다.
- `2024-01-01 01:00:00` 이전 row로 validation training을 하고, 이후 row로 validation score를 계산합니다.
- group 3은 2022 라벨 결측 기간을 자연스럽게 제외하고 사용 가능한 labeled row만 학습/검증에 사용합니다.
- local validation metric은 공개 DACON 산식처럼 10% capacity filter와 FiCR threshold를 적용합니다.

생성 산출물:
- 제출 파일: `open/gbdt_ensemble_submit.csv`
- 모델 디렉터리: `open/gbdt_ensemble_models`
- validation metrics: `open/gbdt_ensemble_models/validation_metrics.csv`
- validation residuals: `open/gbdt_ensemble_models/validation_predictions.csv`
"""


def lightgbm_regime_description_ko() -> str:
    return """이 run은 기상 데이터 기반 발전기 상태 추정값을 feature로 추가한 LightGBM-only 발전량 예측 모델입니다.

모델 구조:
- 1단계 모델은 GFS/LDAPS 기상 feature만 사용해 발전기 운전 상태 regime 확률을 예측하는 LightGBM multiclass classifier입니다.
- SCADA는 train 기간에서만 regime pseudo-label을 만들기 위해 사용합니다. hidden test 예측 시점에는 SCADA 실측값을 사용하지 않습니다.
- 2단계 모델은 `kpx_group_1`, `kpx_group_2`, `kpx_group_3` 각각에 대해 독립적으로 학습한 LightGBM 회귀 모델입니다.
- 발전량 원값 대신 capacity factor(`generation_kWh / group_capacity_kWh`)를 타깃으로 학습하고, 예측 후 그룹별 설비용량을 곱한 뒤 물리적 상한으로 clip합니다.

Regime feature:
- `regime_proba_low_wind`
- `regime_proba_normal_ramp_up`
- `regime_proba_rated_or_saturated`
- `regime_proba_curtailment_suspected`
- `regime_proba_stopped_or_fault`
- `regime_proba_unstable_or_sensor_abnormal`
- `regime_pred_class_id`, `regime_pred_max_proba`, `regime_pred_entropy`

Validation:
- validation은 random split이 아니라 시간 기준 holdout입니다.
- validation에서는 regime classifier를 `2024-01-01 01:00:00` 이전의 SCADA/기상 겹침 row로만 학습한 뒤, 2024 validation 기간의 regime 확률을 예측합니다.
- 발전량 예측 LightGBM도 같은 기준으로 2024 이전 row를 학습하고 2024 row에서 검증합니다.
- 최종 제출 파일은 regime classifier와 발전량 모델을 사용 가능한 전체 train label 기간으로 다시 학습한 뒤 2025 test weather에 적용해 생성합니다.

Base feature:
- GFS/LDAPS 예보 집계 feature, 풍속 magnitude/direction/speed-power/shear feature, 그룹별 근접 grid feature, LDAPS-GFS 차이 feature, 시간 feature, group id/capacity, historical climatology feature를 사용합니다.

생성 산출물:
- 제출 파일: `open/lightgbm_regime_submit.csv`
- 모델 디렉터리: `open/lightgbm_regime_models`
- validation metrics: `open/lightgbm_regime_models/validation_metrics.csv`
- validation residuals: `open/lightgbm_regime_models/validation_predictions.csv`
"""


def build_model_info(
    model_name: str,
    model_version: str | None = None,
    model_description: str | None = None,
) -> dict[str, Any]:
    return {
        "model_name": model_name,
        "model_version": model_version or "unspecified",
        "description": model_description or default_model_description(model_name, model_version),
    }


def model_description_for_language(run: dict[str, Any], language: str) -> str:
    model_info = run.get("model_info") or build_model_info(run.get("model_name") or run["run_name"])
    if language == "ko":
        model_version = (model_info.get("model_version") or "").lower()
        model_name = (model_info.get("model_name") or run.get("model_name") or run["run_name"]).lower()
        if run.get("run_id") == FINAL_V3_PREDICTION_RUN_ID:
            return model_info.get("description") or default_model_description_ko(
                model_info.get("model_name") or run.get("model_name") or run["run_name"]
            )
        if "gbdt_ensemble" in model_version or run.get("run_id") == "gbdt_ensemble":
            return gbdt_ensemble_description_ko()
        if "lightgbm_regime" in model_version or run.get("run_id") == "lightgbm_regime":
            return lightgbm_regime_description_ko()
        if "lightgbm_time_features" in model_version or run.get("run_id") == "lightgbm_time_features":
            return model_info.get("description") or default_model_description_ko(
                model_info.get("model_name") or run.get("model_name") or run["run_name"]
            )
        if "lightgbm_wind_features" in model_version or run.get("run_id") == "lightgbm_wind_features":
            return model_info.get("description") or default_model_description_ko(
                model_info.get("model_name") or run.get("model_name") or run["run_name"]
            )
        if "lightgbm_high_wind_features" in model_version or run.get("run_id") == "lightgbm_high_wind_features":
            return model_info.get("description") or default_model_description_ko(
                model_info.get("model_name") or run.get("model_name") or run["run_name"]
            )
        if "lightgbm_disagreement_features" in model_version or run.get("run_id") == "lightgbm_disagreement_features":
            return model_info.get("description") or default_model_description_ko(
                model_info.get("model_name") or run.get("model_name") or run["run_name"]
            )
        if "lightgbm_weighted_ensemble" in model_version or run.get("run_id") == "lightgbm_weighted_ensemble":
            return model_info.get("description") or default_model_description_ko(
                model_info.get("model_name") or run.get("model_name") or run["run_name"]
            )
        if "lightgbm" in model_name:
            return default_model_description_ko(model_info.get("model_name") or run.get("model_name") or run["run_name"])
    return model_info.get("description") or "No model description was provided for this run."


def render_model_info_markdown(run: dict[str, Any], language: str = "en") -> str:
    model_info = run.get("model_info") or build_model_info(run.get("model_name") or run["run_name"])
    description = model_description_for_language(run, language)
    if language == "ko":
        return """## 모델 Run 설명

- 모델명: `{model_name}`
- 모델 버전: `{model_version}`
- Run ID: `{run_id}`
- 생성 시각: {created_at}

{description}
""".format(
            model_name=model_info.get("model_name") or run.get("model_name") or run["run_name"],
            model_version=model_info.get("model_version") or "unspecified",
            run_id=run["run_id"],
            created_at=run["created_at_utc"],
            description=description,
        )

    return """## Model Run Description

- Model name: `{model_name}`
- Model version: `{model_version}`
- Run ID: `{run_id}`
- Created at: {created_at}

{description}
""".format(
        model_name=model_info.get("model_name") or run.get("model_name") or run["run_name"],
        model_version=model_info.get("model_version") or "unspecified",
        run_id=run["run_id"],
        created_at=run["created_at_utc"],
        description=description,
    )


def render_markdown_report(run: dict[str, Any]) -> str:
    validation = run["validation"]
    official = run["official"]
    deviation = run.get("validation_deviation") or {"available": False, "summary": [], "worst_rows": []}
    model_description = render_model_info_markdown(run, "en")
    group_rows = []
    for target in TARGET_COLS:
        g = run["prediction_summary"]["groups"][target]
        group_rows.append(
            "| {target} | {mean:.2f} | {max:.2f} | {total:.2f} | {cf:.2%} |".format(
                target=target,
                mean=g["mean"],
                max=g["max"],
                total=g["total_mwh"],
                cf=g["mean_capacity_factor"],
            )
        )

    validation_rows = []
    if validation["available"]:
        for item in validation["targets"]:
            validation_rows.append(
                "| {target} | {rows} | {mae} | {rmse} | {nmae} | {one_minus} | {ficr} |".format(
                    target=item["target"],
                    rows=item.get("official_eval_rows", "N/A"),
                    mae=fmt(item["mae"], 3),
                    rmse=fmt(item["rmse"], 3),
                    nmae=fmt(item.get("official_nmae"), 5),
                    one_minus=fmt(item["one_minus_nmae"], 5),
                    ficr=fmt(item.get("ficr"), 5),
                )
            )
    else:
        validation_rows.append("| N/A | N/A | N/A | N/A | N/A | N/A | N/A |")

    deviation_rows = []
    if deviation.get("available"):
        for item in deviation["summary"]:
            deviation_rows.append(
                "| {target} | {bias} | {mae} | {p90} | {mean_rate} | {over} | {under} |".format(
                    target=item["target"],
                    bias=fmt(item["bias_kwh"], 3),
                    mae=fmt(item["mae_kwh"], 3),
                    p90=fmt(item["p90_abs_error_kwh"], 3),
                    mean_rate=fmt(item["mean_error_rate"], 5),
                    over=item["over_prediction_hours"],
                    under=item["under_prediction_hours"],
                )
            )
    else:
        deviation_rows.append("| N/A | N/A | N/A | N/A | N/A | N/A | N/A |")

    worst_rows = []
    if deviation.get("available"):
        for item in deviation["worst_rows"][:8]:
            worst_rows.append(
                "| {time} | {target} | {actual} | {prediction} | {residual} | {abs_error} |".format(
                    time=item["forecast_kst_dtm"],
                    target=item["target"],
                    actual=fmt(item["actual"], 2),
                    prediction=fmt(item["prediction"], 2),
                    residual=fmt(item["residual"], 2),
                    abs_error=fmt(item["abs_error"], 2),
                )
            )
    else:
        worst_rows.append("| N/A | N/A | N/A | N/A | N/A | N/A |")

    return f"""# {run['run_name']} Result Report

Generated at: {run['created_at_utc']}

{model_description}

## Summary

- Prediction file: `{run['prediction_path']}`
- Rows: {run['prediction_summary']['row_count']}
- Period: {run['prediction_summary']['date_start']} ~ {run['prediction_summary']['date_end']}
- Portfolio total prediction: {run['prediction_summary']['portfolio']['total_mwh']:.2f} MWh
- Peak total hour: {run['prediction_summary']['portfolio']['peak_time']} ({run['prediction_summary']['portfolio']['peak_value_kwh']:.2f} kWh)

## Official Score Status

The hidden test labels are not available locally, so the actual test `1-nMAE` and `FiCR` cannot be calculated before DACON scoring.

Official scoring reference: {DACON_EVAL_URL}

| Metric | Value |
|---|---:|
| Official 1-nMAE | {fmt(official['one_minus_nmae'], 5)} |
| Official FiCR | {fmt(official['ficr'], 5)} |
| Official Score | {fmt(official['score'], 5)} |
| Local validation 1-nMAE | {fmt(validation.get('local_validation_one_minus_nmae'), 5)} |
| Local validation FiCR | {fmt(validation.get('local_validation_ficr'), 5)} |
| Local validation Score | {fmt(validation.get('local_validation_score'), 5)} |

## Prediction Distribution

| Group | Mean kWh | Max kWh | Total MWh | Mean Capacity Factor |
|---|---:|---:|---:|---:|
{chr(10).join(group_rows)}

## Local Validation

| Group | Eval rows | MAE | RMSE | nMAE | 1-nMAE | FiCR |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(validation_rows)}

## Local Validation Deviation

Residual means `prediction - actual` on the local validation holdout.

| Group | Bias kWh | MAE kWh | P90 Abs Error kWh | Mean Error Rate | Over-pred Hours | Under-pred Hours |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(deviation_rows)}

## Largest Validation Deviations

| Time | Group | Actual | Prediction | Residual | Abs Error |
|---|---|---:|---:|---:|---:|
{chr(10).join(worst_rows)}
"""


def render_markdown_report_ko(run: dict[str, Any]) -> str:
    validation = run["validation"]
    official = run["official"]
    deviation = run.get("validation_deviation") or {"available": False, "summary": [], "worst_rows": []}
    model_description = render_model_info_markdown(run, "ko")
    group_rows = []
    for target in TARGET_COLS:
        g = run["prediction_summary"]["groups"][target]
        group_rows.append(
            "| {target} | {mean:.2f} | {max:.2f} | {total:.2f} | {cf:.2%} |".format(
                target=target,
                mean=g["mean"],
                max=g["max"],
                total=g["total_mwh"],
                cf=g["mean_capacity_factor"],
            )
        )

    validation_rows = []
    if validation["available"]:
        for item in validation["targets"]:
            validation_rows.append(
                "| {target} | {rows} | {mae} | {rmse} | {nmae} | {one_minus} | {ficr} |".format(
                    target=item["target"],
                    rows=item.get("official_eval_rows", "N/A"),
                    mae=fmt(item["mae"], 3),
                    rmse=fmt(item["rmse"], 3),
                    nmae=fmt(item.get("official_nmae"), 5),
                    one_minus=fmt(item["one_minus_nmae"], 5),
                    ficr=fmt(item.get("ficr"), 5),
                )
            )
    else:
        validation_rows.append("| N/A | N/A | N/A | N/A | N/A | N/A | N/A |")

    deviation_rows = []
    if deviation.get("available"):
        for item in deviation["summary"]:
            deviation_rows.append(
                "| {target} | {bias} | {mae} | {p90} | {mean_rate} | {over} | {under} |".format(
                    target=item["target"],
                    bias=fmt(item["bias_kwh"], 3),
                    mae=fmt(item["mae_kwh"], 3),
                    p90=fmt(item["p90_abs_error_kwh"], 3),
                    mean_rate=fmt(item["mean_error_rate"], 5),
                    over=item["over_prediction_hours"],
                    under=item["under_prediction_hours"],
                )
            )
    else:
        deviation_rows.append("| N/A | N/A | N/A | N/A | N/A | N/A | N/A |")

    worst_rows = []
    if deviation.get("available"):
        for item in deviation["worst_rows"][:8]:
            worst_rows.append(
                "| {time} | {target} | {actual} | {prediction} | {residual} | {abs_error} |".format(
                    time=item["forecast_kst_dtm"],
                    target=item["target"],
                    actual=fmt(item["actual"], 2),
                    prediction=fmt(item["prediction"], 2),
                    residual=fmt(item["residual"], 2),
                    abs_error=fmt(item["abs_error"], 2),
                )
            )
    else:
        worst_rows.append("| N/A | N/A | N/A | N/A | N/A | N/A |")

    return f"""# {run['run_name']} 결과 보고서

생성 시각: {run['created_at_utc']}

{model_description}

## 요약

- 예측 파일: `{run['prediction_path']}`
- 행 수: {run['prediction_summary']['row_count']}
- 기간: {run['prediction_summary']['date_start']} ~ {run['prediction_summary']['date_end']}
- 전체 예측 발전량 합계: {run['prediction_summary']['portfolio']['total_mwh']:.2f} MWh
- 최대 전체 발전량 시간: {run['prediction_summary']['portfolio']['peak_time']} ({run['prediction_summary']['portfolio']['peak_value_kwh']:.2f} kWh)

## 공식 점수 상태

hidden test 정답은 로컬에 공개되어 있지 않으므로 DACON 채점 전에는 test 기준 실제 `1-nMAE`와 `FiCR`을 계산할 수 없습니다.

공식 평가 산식 참고: {DACON_EVAL_URL}

| 지표 | 값 |
|---|---:|
| Official 1-nMAE | {fmt(official['one_minus_nmae'], 5)} |
| Official FiCR | {fmt(official['ficr'], 5)} |
| Official Score | {fmt(official['score'], 5)} |
| Local validation 1-nMAE | {fmt(validation.get('local_validation_one_minus_nmae'), 5)} |
| Local validation FiCR | {fmt(validation.get('local_validation_ficr'), 5)} |
| Local validation Score | {fmt(validation.get('local_validation_score'), 5)} |

## 예측 분포

| 그룹 | 평균 kWh | 최대 kWh | 총 MWh | 평균 설비 이용률 |
|---|---:|---:|---:|---:|
{chr(10).join(group_rows)}

## Local Validation

| 그룹 | 평가 row | MAE | RMSE | nMAE | 1-nMAE | FiCR |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(validation_rows)}

## Local Validation 편차

잔차는 validation holdout 기준 `예측값 - 실제값`입니다.

| 그룹 | Bias kWh | MAE kWh | P90 절대오차 kWh | 평균 Error Rate | 과대예측 시간 | 과소예측 시간 |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(deviation_rows)}

## Validation 오차가 큰 구간

| 시간 | 그룹 | 실제값 | 예측값 | 잔차 | 절대오차 |
|---|---|---:|---:|---:|---:|
{chr(10).join(worst_rows)}
"""


def write_markdown_report(run: dict[str, Any], path: Path, language: str = "ko") -> str:
    text = render_markdown_report_ko(run)
    path.write_text(text, encoding="utf-8")
    return text


def write_markdown_reports(run: dict[str, Any], legacy_path: Path | None = None) -> dict[str, str]:
    ko_path = REPORT_DIR / f"{run['run_id']}_report_ko.md"
    ko_text = write_markdown_report(run, ko_path, "ko")
    if legacy_path is not None and legacy_path != ko_path and legacy_path.exists():
        legacy_path.unlink()
    run["report_path"] = str(ko_path)
    run["report_ko_path"] = str(ko_path)
    run["report_markdown_ko"] = ko_text
    run["report_markdown"] = ko_text
    run.pop("report_en_path", None)
    run.pop("report_markdown_en", None)
    if isinstance(run.get("artifacts"), dict):
        run["artifacts"].pop("report_en_path", None)
    en_path = REPORT_DIR / f"{run['run_id']}_report_en.md"
    if en_path.exists():
        en_path.unlink()
    return {"ko": ko_text}


def build_dashboard_html(data: dict[str, Any]) -> str:
    data = json_safe(data)
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False)
    payload = payload.replace("</", "<\\/")
    def section_heading(title: str, tip: str, heading_id: str | None = None, tip_id: str | None = None) -> str:
        heading_attr = "" if heading_id is None else f' id="{heading_id}"'
        tip_attr = "" if tip_id is None else f' id="{tip_id}"'
        return (
            '<div class="section-heading">'
            f'<h2{heading_attr}>{title}</h2>'
            f'<button class="tip-button" type="button" aria-expanded="false" aria-label="{title} 설명 보기">?</button>'
            '</div>'
            f'<div class="tip-content" hidden{tip_attr}>{tip}</div>'
        )

    return f"""<!doctype html>
<html lang="ko">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>SeaWind Results Dashboard</title>
  <style>
    :root {{
      --bg: #f7f8fa;
      --panel: #ffffff;
      --text: #1f2933;
      --muted: #697586;
      --line: #d9e2ec;
      --accent: #0f766e;
      --accent-2: #2563eb;
      --accent-3: #b45309;
      --danger: #b42318;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      background: var(--bg);
      color: var(--text);
      font: 14px/1.45 -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    }}
    header {{
      position: sticky;
      top: 0;
      z-index: 10;
      background: rgba(255,255,255,.94);
      border-bottom: 1px solid var(--line);
      backdrop-filter: blur(8px);
    }}
    .topbar {{
      max-width: 1280px;
      margin: 0 auto;
      padding: 14px 20px;
      display: flex;
      gap: 16px;
      align-items: center;
      justify-content: space-between;
    }}
    h1 {{
      margin: 0;
      font-size: 20px;
      font-weight: 700;
      letter-spacing: 0;
    }}
    main {{
      max-width: 1280px;
      margin: 0 auto;
      padding: 20px;
    }}
    select {{
      min-width: 260px;
      max-width: 100%;
      padding: 8px 10px;
      border: 1px solid var(--line);
      border-radius: 6px;
      background: #fff;
      color: var(--text);
    }}
    .score-form {{
      display: grid;
      grid-template-columns: repeat(3, minmax(120px, 1fr)) auto;
      gap: 8px;
      align-items: end;
      margin-bottom: 14px;
      padding: 12px;
      border: 1px solid var(--line);
      border-radius: 8px;
      background: #fbfcfd;
    }}
    .score-form label {{
      display: grid;
      gap: 5px;
      color: var(--muted);
      font-size: 12px;
    }}
    .score-form input {{
      width: 100%;
      padding: 8px 9px;
      border: 1px solid var(--line);
      border-radius: 6px;
      background: #fff;
      color: var(--text);
      font: inherit;
    }}
    .score-form button {{
      padding: 9px 12px;
      border: 0;
      border-radius: 6px;
      background: var(--accent);
      color: #fff;
      font-weight: 700;
      cursor: pointer;
    }}
    .score-form button:disabled {{
      cursor: wait;
      opacity: .7;
    }}
    .save-status {{
      grid-column: 1 / -1;
      min-height: 18px;
      color: var(--muted);
      font-size: 12px;
    }}
    .grid {{
      display: grid;
      gap: 14px;
    }}
    .cards {{
      grid-template-columns: repeat(5, minmax(150px, 1fr));
    }}
    .two {{
      grid-template-columns: minmax(0, 1.15fr) minmax(0, .85fr);
      margin-top: 14px;
    }}
    .wide {{
      margin-top: 14px;
    }}
    .panel, .card {{
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 8px;
    }}
    .card {{
      padding: 14px;
    }}
    .label {{
      color: var(--muted);
      font-size: 12px;
      margin-bottom: 6px;
    }}
    .value {{
      font-size: 22px;
      font-weight: 750;
      white-space: nowrap;
    }}
    .sub {{
      color: var(--muted);
      font-size: 12px;
      margin-top: 4px;
    }}
    .overview-block {{
      margin-bottom: 14px;
    }}
    .overview-block .section-heading {{
      padding: 0 0 10px;
    }}
    .overview-block .tip-content {{
      margin: 0 0 12px;
    }}
    .section-heading {{
      margin: 0;
      padding: 14px 14px 0;
      display: flex;
      align-items: center;
      gap: 8px;
    }}
    .section-heading h2 {{
      margin: 0;
      font-size: 15px;
    }}
    .tip-button {{
      width: 22px;
      height: 22px;
      border: 1px solid var(--line);
      border-radius: 999px;
      background: #fff;
      color: var(--accent-2);
      font-weight: 800;
      line-height: 1;
      cursor: pointer;
    }}
    .tip-button:hover {{
      background: #eef6ff;
      border-color: #bfdbfe;
    }}
    .tip-content {{
      margin: 10px 14px 0;
      padding: 10px 12px;
      border: 1px solid #cfe0f5;
      border-radius: 6px;
      background: #f3f7fc;
      color: #334155;
      font-size: 13px;
    }}
    .panel-body {{
      padding: 12px 14px 14px;
    }}
    .note {{
      padding: 10px 12px;
      background: #eef6f5;
      border: 1px solid #cce7e3;
      border-radius: 6px;
      color: #134e4a;
      margin-bottom: 14px;
    }}
    .context-badge {{
      display: inline-block;
      padding: 2px 7px;
      border: 1px solid #cbd5e1;
      border-radius: 999px;
      background: #f8fafc;
      color: #475569;
      font-size: 11px;
      font-weight: 700;
      letter-spacing: .02em;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 13px;
    }}
    th, td {{
      padding: 8px 6px;
      border-bottom: 1px solid var(--line);
      text-align: right;
      vertical-align: top;
    }}
    th:first-child, td:first-child {{
      text-align: left;
    }}
    th {{
      color: var(--muted);
      font-weight: 650;
      background: #fbfcfd;
    }}
    .chart {{
      min-height: 280px;
    }}
    .bar-chart {{
      min-height: 320px;
    }}
    svg {{
      width: 100%;
      display: block;
    }}
    .chart svg {{
      height: 280px;
    }}
    .bar-chart svg {{
      height: 320px;
    }}
    .legend {{
      display: flex;
      gap: 12px;
      flex-wrap: wrap;
      color: var(--muted);
      font-size: 12px;
      margin-top: 8px;
    }}
    .legend span::before {{
      content: "";
      display: inline-block;
      width: 10px;
      height: 10px;
      border-radius: 2px;
      margin-right: 5px;
      vertical-align: -1px;
      background: var(--c);
    }}
    .empty {{
      color: var(--muted);
      padding: 12px 0;
    }}
    .markdown-report {{
      padding: 4px 2px;
    }}
    .markdown-toolbar {{
      display: flex;
      justify-content: flex-end;
      gap: 8px;
      margin-bottom: 10px;
      flex-wrap: wrap;
    }}
    .markdown-lang-button {{
      padding: 7px 11px;
      border: 1px solid var(--line);
      border-radius: 6px;
      background: #fff;
      color: var(--text);
      font: inherit;
      font-weight: 650;
      cursor: pointer;
    }}
    .markdown-lang-button.active {{
      background: var(--accent);
      border-color: var(--accent);
      color: #fff;
    }}
    .markdown-report h1 {{
      font-size: 19px;
      margin: 2px 0 12px;
    }}
    .markdown-report h2 {{
      padding: 12px 0 6px;
      font-size: 15px;
      border-top: 1px solid var(--line);
      margin-top: 12px;
    }}
    .markdown-report p {{
      margin: 6px 0;
    }}
    .markdown-report ul {{
      margin: 8px 0 10px 18px;
      padding: 0;
    }}
    .markdown-report code {{
      padding: 1px 4px;
      border-radius: 4px;
      background: #eef2f6;
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      font-size: 12px;
    }}
    @media (max-width: 980px) {{
      .cards, .two {{ grid-template-columns: 1fr; }}
      .score-form {{ grid-template-columns: 1fr; }}
      .topbar {{ align-items: stretch; flex-direction: column; }}
      .value {{ font-size: 19px; }}
    }}
  </style>
</head>
<body>
  <header>
    <div class="topbar">
      <h1>SeaWind Results Dashboard</h1>
      <select id="runSelect" aria-label="run selector"></select>
    </div>
  </header>
  <main>
    <div id="predictionView">
    <div id="notice" class="note"></div>
    <section class="overview-block">
      {section_heading("요약 카드", "현재 선택된 run의 핵심 수치를 빠르게 보는 영역입니다. Rows는 제출 파일 행 수와 예측 기간, Total Prediction은 test 기간 전체 예측 발전량 합계, Local Val 1-nMAE는 train 데이터를 나눠 만든 validation 점수, Official Score는 DACON 제출 후 직접 입력한 공식 점수입니다.")}
      <section class="grid cards" id="cards"></section>
    </section>
    <section class="grid two">
      <div class="panel">
        {section_heading("월별 평균 예측 발전량 + Validation MAE", "test 제출 파일의 예측값을 월 단위로 평균낸 값과 validation 구간의 월별 평균 절대오차를 한 그래프에 함께 표시합니다. 실선은 test 예측 발전량, 점선은 validation MAE입니다. total 라인은 제외하고 그룹별 패턴만 보여줍니다.")}
        <div class="panel-body">
          <div id="monthlyChart" class="chart"></div>
          <div class="legend">
            <span style="--c:#0f766e">group 1 pred / MAE 점선</span>
            <span style="--c:#2563eb">group 2 pred / MAE 점선</span>
            <span style="--c:#b45309">group 3 pred / MAE 점선</span>
          </div>
        </div>
      </div>
      <div class="panel">
        {section_heading("시간대별 평균 예측 발전량 + Validation 잔차", "test 제출 파일의 시간대별 평균 예측값과 validation 구간의 시간대별 평균 잔차를 한 그래프에 함께 표시합니다. 실선은 test 예측 발전량, 점선은 validation 잔차입니다. 잔차가 0보다 크면 validation에서 과대예측, 0보다 작으면 과소예측 경향입니다.")}
        <div class="panel-body">
          <div id="hourlyChart" class="chart"></div>
          <div class="legend">
            <span style="--c:#0f766e">group 1 pred / residual 점선</span>
            <span style="--c:#2563eb">group 2 pred / residual 점선</span>
            <span style="--c:#b45309">group 3 pred / residual 점선</span>
          </div>
        </div>
      </div>
    </section>
    <section class="grid two">
      <div class="panel">
        {section_heading("그룹별 예측 요약", "각 kpx_group별 예측값의 평균, P90, 최대값, 총 발전량, 평균 설비 이용률, 0 예측 시간 수를 표로 정리한 영역입니다. Max가 설비용량을 넘지 않는지, Zero hours가 과도하지 않은지, 그룹 간 총량 차이가 너무 큰지 확인합니다.")}
        <div class="panel-body" id="groupSummary"></div>
      </div>
      <div class="panel">
        {section_heading("대회 점수 / 검증 지표", "DACON 공식 점수 입력값과 local validation 점수를 함께 보는 영역입니다. Official 값은 대회 사이트에 제출한 뒤 받은 총점, 1-nMAE, FiCR을 직접 저장하는 값입니다. Local Val 값은 2024년 holdout validation에서 계산한 참고 점수이며 hidden test 점수와 같다고 보장되지는 않습니다.")}
        <div class="panel-body" id="scoreSummary"></div>
      </div>
    </section>
    <section class="grid two">
      <div class="panel">
        {section_heading("Validation 편차 요약", "validation 전체 기간의 편차를 그룹별로 요약합니다. Bias kWh는 평균 잔차라서 방향성을 보여주고, MAE kWh와 P90 Abs Error는 오차 크기를 보여줍니다. Over/Under는 과대예측/과소예측 시간 수로 모델이 한쪽으로 치우치는지 확인하는 데 씁니다.")}
        <div class="panel-body" id="validationDeviationSummary"></div>
      </div>
      <div class="panel">
        {section_heading("Validation 오차 큰 구간", "validation에서 절대오차가 가장 컸던 시간대를 보여줍니다. 실제값, 예측값, 잔차를 함께 확인해서 특정 날짜의 기상 데이터 매칭 문제, 급격한 출력 변동, 비정상적인 실제값 구간 등을 점검할 수 있습니다.")}
        <div class="panel-body" id="validationWorstRows"></div>
      </div>
    </section>
    <section class="panel wide">
      {section_heading("Markdown Report", "현재 run의 요약 보고서를 클릭 없이 바로 보여주는 영역입니다. 대시보드의 주요 수치와 validation 편차 요약을 문서 형태로 정리해 둔 것이며, 제출 전후 결과를 한 화면에서 검토하기 위한 용도입니다.")}
      <div class="panel-body">
        <div id="markdownReport"></div>
      </div>
    </section>
    </div>
    <div id="analysisView" hidden>
      <div id="analysisNotice" class="note"></div>
      <section class="overview-block">
        {section_heading("데이터 분석 요약 카드", "현재 선택된 데이터 분석 run의 핵심 수치를 보여줍니다. SCADA point 수, 시간별 그룹 row 수, SCADA 집계 발전량과 KPX 라벨의 상관, regime이 발전량을 설명하는 정도를 빠르게 확인합니다.")}
        <section class="grid cards" id="analysisCards"></section>
      </section>
      <section class="grid two">
        <div class="panel">
          {section_heading("SCADA 상태 분포", "발전기별 10분 SCADA row를 rule-based regime으로 라벨링한 뒤, 그룹별 상태 비중을 보여줍니다. 특정 그룹에서 정지/고장 의심 또는 센서 이상 비중이 과도한지 확인합니다.", "analysisChart1Title", "analysisChart1Tip")}
          <div class="panel-body">
            <div id="analysisRegimeDistributionChart" class="bar-chart"></div>
          </div>
        </div>
        <div class="panel">
          {section_heading("상태별 평균 발전량", "시간별 dominant regime 기준으로 KPX 실제 발전량 평균을 비교합니다. 상태가 발전량과 직접 관련이 있으면 상태별 평균 capacity factor 차이가 뚜렷하게 나타납니다.", "analysisChart2Title", "analysisChart2Tip")}
          <div class="panel-body">
            <div id="analysisGenerationByRegimeChart" class="bar-chart"></div>
          </div>
        </div>
      </section>
      <section class="grid two">
        <div class="panel">
          {section_heading("상태 비중과 발전량 상관", "각 시간의 regime share와 실제 capacity factor의 상관계수를 그룹별로 보여줍니다. 양수는 해당 상태 비중이 높을수록 발전량이 큰 경향, 음수는 발전량이 낮은 경향입니다.", "analysisChart3Title", "analysisChart3Tip")}
          <div class="panel-body">
            <div id="analysisCorrelationChart" class="bar-chart"></div>
          </div>
        </div>
        <div class="panel">
          {section_heading("SCADA Power Curve", "SCADA 풍속 bin별 median/expected 발전량 비율을 그룹별로 보여줍니다. 이 곡선과 실제 발전량의 잔차를 이용해 출력제한 의심, 정지/고장 의심 같은 상태를 분리합니다.", "analysisChart4Title", "analysisChart4Tip")}
          <div class="panel-body">
            <div id="analysisPowerCurveChart" class="chart"></div>
            <div class="legend" id="analysisChart4Legend">
              <span style="--c:#0f766e">group 1 expected power norm</span>
              <span style="--c:#2563eb">group 2 expected power norm</span>
              <span style="--c:#b45309">group 3 expected power norm</span>
            </div>
          </div>
        </div>
      </section>
      <section class="grid two">
        <div class="panel">
          {section_heading("그룹별 관계 요약", "SCADA 집계 발전량과 KPX 라벨의 상관, dominant regime의 eta squared, 상태별 capacity factor 차이를 그룹별로 정리합니다. eta squared가 높을수록 상태 구분이 발전량 차이를 많이 설명합니다.", "analysisTable1Title", "analysisTable1Tip")}
          <div class="panel-body" id="analysisGroupRelationSummary"></div>
        </div>
        <div class="panel">
          {section_heading("상태별 상세 표", "상태별 시간 수, 평균 발전량, 평균 capacity factor를 표로 정리합니다. 그래프에서 눈에 띄는 상태의 실제 수치를 확인하는 영역입니다.", "analysisTable2Title", "analysisTable2Tip")}
          <div class="panel-body" id="analysisRegimeSummary"></div>
        </div>
      </section>
      <section class="panel wide">
        {section_heading("Data Analysis Markdown Report", "현재 데이터 분석 run의 한국어 보고서를 클릭 없이 바로 보여줍니다. 분석 방법, 정제 기준, 핵심 해석을 문서 형태로 확인합니다.")}
        <div class="panel-body">
          <div id="analysisMarkdownReport"></div>
        </div>
      </section>
    </div>
  </main>
  <script id="dashboard-data" type="application/json">{payload}</script>
  <script>
    let data = JSON.parse(document.getElementById('dashboard-data').textContent);
    let selectedRunId = null;
    const colors = {{
      kpx_group_1: '#0f766e',
      kpx_group_2: '#2563eb',
      kpx_group_3: '#b45309',
      total: '#475569'
    }};
    const targets = ['kpx_group_1', 'kpx_group_2', 'kpx_group_3'];
    const regimeColors = {{
      low_wind: '#64748b',
      normal_ramp_up: '#0f766e',
      rated_or_saturated: '#2563eb',
      curtailment_suspected: '#b45309',
      stopped_or_fault: '#b42318',
      unstable_or_sensor_abnormal: '#7c3aed'
    }};

    function num(value, digits = 2) {{
      if (value === null || value === undefined || Number.isNaN(value)) return 'N/A';
      return Number(value).toLocaleString('ko-KR', {{ maximumFractionDigits: digits, minimumFractionDigits: digits }});
    }}
    function pct(value, digits = 2) {{
      if (value === null || value === undefined || Number.isNaN(value)) return 'N/A';
      return (Number(value) * 100).toLocaleString('ko-KR', {{ maximumFractionDigits: digits, minimumFractionDigits: digits }}) + '%';
    }}
    function esc(value) {{
      return String(value).replace(/[&<>"']/g, m => ({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}}[m]));
    }}
    function inputValue(value) {{
      return value === null || value === undefined || Number.isNaN(value) ? '' : String(value);
    }}
    function parseOptionalFloat(value) {{
      const trimmed = String(value || '').trim();
      if (!trimmed) return null;
      const parsed = Number(trimmed);
      if (!Number.isFinite(parsed)) throw new Error('숫자만 입력할 수 있습니다.');
      return parsed;
    }}
    function table(headers, rows) {{
      return '<table><thead><tr>' + headers.map(h => '<th>' + esc(h) + '</th>').join('') +
        '</tr></thead><tbody>' + rows.map(row => '<tr>' + row.map(v => '<td>' + v + '</td>').join('') + '</tr>').join('') +
        '</tbody></table>';
    }}
    function renderLineChart(el, rows, xKey, series, yLabel, yTickFormatter) {{
      if (!rows.length) {{
        el.innerHTML = '<div class="sub">No chart data</div>';
        return;
      }}
      const width = 840, height = 280, left = 48, right = 16, top = 18, bottom = 42;
      const plotW = width - left - right;
      const plotH = height - top - bottom;
      const seriesValue = (row, key) => {{
        if (row[key] === null || row[key] === undefined || row[key] === '') return null;
        const value = Number(row[key]);
        return Number.isFinite(value) ? value : null;
      }};
      const values = rows.flatMap(r => series.map(s => seriesValue(r, s.key))).filter(v => v !== null);
      const rawMax = Math.max(...values, 1);
      const rawMin = Math.min(...values, 0);
      const pad = Math.max((rawMax - rawMin) * 0.08, 1);
      const maxY = rawMax + pad;
      const minY = rawMin - pad;
      const x = i => left + (rows.length === 1 ? plotW / 2 : i * plotW / (rows.length - 1));
      const y = v => top + (maxY - v) * plotH / (maxY - minY);
      const grid = [0, .25, .5, .75, 1].map(t => {{
        const yy = top + plotH * t;
        const val = maxY - ((maxY - minY) * t);
        const tickLabel = yTickFormatter ? yTickFormatter(val) : Math.round(val/1000) + 'k';
        return `<line x1="${{left}}" y1="${{yy}}" x2="${{width-right}}" y2="${{yy}}" stroke="#d9e2ec"/><text x="${{left-8}}" y="${{yy+4}}" text-anchor="end" fill="#697586" font-size="11">${{esc(tickLabel)}}</text>`;
      }}).join('');
      const zeroLine = minY < 0 && maxY > 0
        ? `<line x1="${{left}}" y1="${{y(0)}}" x2="${{width-right}}" y2="${{y(0)}}" stroke="#94a3b8" stroke-dasharray="4 4"/>`
        : '';
      const paths = series.map(s => {{
        const segments = [];
        let current = [];
        rows.forEach((r, i) => {{
          const value = seriesValue(r, s.key);
          if (value === null) {{
            if (current.length) segments.push(current);
            current = [];
            return;
          }}
          current.push(`${{current.length ? 'L' : 'M'}} ${{x(i).toFixed(1)}} ${{y(value).toFixed(1)}}`);
        }});
        if (current.length) segments.push(current);
        return segments.map(segment => `<path d="${{segment.join(' ')}}" fill="none" stroke="${{s.color}}" stroke-width="${{s.width || 2.2}}" stroke-dasharray="${{s.dash || ''}}" opacity="${{s.opacity || 1}}"/>`).join('');
      }}).join('');
      const ticks = rows.map((r, i) => {{
        if (rows.length > 16 && i % Math.ceil(rows.length / 12) !== 0 && i !== rows.length - 1) return '';
        return `<text x="${{x(i)}}" y="${{height-16}}" text-anchor="middle" fill="#697586" font-size="11">${{esc(r[xKey])}}</text>`;
      }}).join('');
      el.innerHTML = `<svg viewBox="0 0 ${{width}} ${{height}}" role="img" aria-label="${{esc(yLabel)}}">${{grid}}${{zeroLine}}${{paths}}${{ticks}}<line x1="${{left}}" y1="${{top}}" x2="${{left}}" y2="${{height-bottom}}" stroke="#aab7c4"/><line x1="${{left}}" y1="${{height-bottom}}" x2="${{width-right}}" y2="${{height-bottom}}" stroke="#aab7c4"/></svg>`;
    }}
    function renderBarChart(el, rows, labelFn, valueFn, colorFn, valueLabelFn, ariaLabel) {{
      if (!rows.length) {{
        el.innerHTML = '<div class="sub">No chart data</div>';
        return;
      }}
      const width = 840, left = 188, right = 86, top = 18, rowH = 24, bottom = 26;
      const height = Math.max(180, top + bottom + rows.length * rowH);
      const values = rows.map(row => Number(valueFn(row))).filter(value => Number.isFinite(value));
      if (!values.length) {{
        el.innerHTML = '<div class="sub">No numeric chart data</div>';
        return;
      }}
      const rawMin = Math.min(0, ...values);
      const rawMax = Math.max(0, ...values);
      const pad = Math.max((rawMax - rawMin) * 0.08, 0.01);
      const minV = rawMin - pad;
      const maxV = rawMax + pad;
      const plotW = width - left - right;
      const x = value => left + (value - minV) * plotW / (maxV - minV);
      const zeroX = x(0);
      const bars = rows.map((row, idx) => {{
        const value = Number(valueFn(row));
        if (!Number.isFinite(value)) return '';
        const y = top + idx * rowH + 4;
        const barX = Math.min(zeroX, x(value));
        const barW = Math.max(2, Math.abs(x(value) - zeroX));
        const label = labelFn(row);
        const valueLabel = valueLabelFn ? valueLabelFn(value, row) : num(value, 2);
        const textX = value >= 0 ? barX + barW + 5 : barX - 5;
        const textAnchor = value >= 0 ? 'start' : 'end';
        return `<text x="${{left-8}}" y="${{y+12}}" text-anchor="end" fill="#334155" font-size="11">${{esc(label)}}</text><rect x="${{barX.toFixed(1)}}" y="${{y}}" width="${{barW.toFixed(1)}}" height="15" fill="${{colorFn(row)}}" rx="2"/><text x="${{textX.toFixed(1)}}" y="${{y+12}}" text-anchor="${{textAnchor}}" fill="#697586" font-size="11">${{esc(valueLabel)}}</text>`;
      }}).join('');
      el.innerHTML = `<svg viewBox="0 0 ${{width}} ${{height}}" role="img" aria-label="${{esc(ariaLabel || 'bar chart')}}"><line x1="${{zeroX}}" y1="${{top}}" x2="${{zeroX}}" y2="${{height-bottom}}" stroke="#94a3b8" stroke-dasharray="4 4"/>${{bars}}</svg>`;
    }}
    function markdownInline(value) {{
      return esc(value).replace(/`([^`]+)`/g, '<code>$1</code>');
    }}
    function renderMarkdown(markdown) {{
      if (!markdown) return '<div class="empty">Markdown report가 아직 생성되지 않았습니다.</div>';
      const lines = markdown.split(/\\r?\\n/);
      const parts = [];
      for (let i = 0; i < lines.length; i += 1) {{
        const line = lines[i];
        if (!line.trim()) continue;
        if (line.startsWith('# ')) {{
          parts.push('<h1>' + markdownInline(line.slice(2)) + '</h1>');
          continue;
        }}
        if (line.startsWith('## ')) {{
          parts.push('<h2>' + markdownInline(line.slice(3)) + '</h2>');
          continue;
        }}
        if (line.startsWith('- ')) {{
          const items = [];
          while (i < lines.length && lines[i].startsWith('- ')) {{
            items.push('<li>' + markdownInline(lines[i].slice(2)) + '</li>');
            i += 1;
          }}
          i -= 1;
          parts.push('<ul>' + items.join('') + '</ul>');
          continue;
        }}
        if (line.startsWith('|')) {{
          const tableLines = [];
          while (i < lines.length && lines[i].startsWith('|')) {{
            tableLines.push(lines[i]);
            i += 1;
          }}
          i -= 1;
          if (tableLines.length >= 2) {{
            const headers = tableLines[0].split('|').slice(1, -1).map(cell => markdownInline(cell.trim()));
            const rows = tableLines.slice(2).map(row => row.split('|').slice(1, -1).map(cell => markdownInline(cell.trim())));
            parts.push(table(headers, rows));
          }}
          continue;
        }}
        parts.push('<p>' + markdownInline(line) + '</p>');
      }}
      return '<div class="markdown-report">' + parts.join('') + '</div>';
    }}
    function markdownForRun(run) {{
      return run.report_markdown_ko || run.report_markdown;
    }}
    function renderMarkdownReport(run, elementId = 'markdownReport') {{
      const target = document.getElementById(elementId);
      if (target) target.innerHTML = renderMarkdown(markdownForRun(run));
    }}
    function setupTooltips() {{
      document.querySelectorAll('.tip-button').forEach(button => {{
        button.addEventListener('click', () => {{
          const section = button.closest('.panel, .overview-block');
          const tip = section ? section.querySelector('.tip-content') : null;
          if (!tip) return;
          const shouldOpen = tip.hidden;
          tip.hidden = !shouldOpen;
          button.setAttribute('aria-expanded', String(shouldOpen));
        }});
      }});
    }}
    function monthLabel(value, fallbackIndex) {{
      const raw = String(value || '');
      if (/^\\d{{4}}-\\d{{2}}$/.test(raw)) return raw;
      const month = raw.includes('-') ? raw.slice(5, 7) : String(fallbackIndex + 1).padStart(2, '0');
      return `${{month}}월`;
    }}
    function buildMonthlyCombinedRows(run) {{
      const rowsByMonth = new Map();
      const ensure = (label) => {{
        if (!rowsByMonth.has(label)) rowsByMonth.set(label, {{month: label}});
        return rowsByMonth.get(label);
      }};
      (run.monthly || []).forEach((row, idx) => {{
        const out = ensure(monthLabel(row.month, idx));
        targets.forEach(target => {{
          out[`pred_${{target}}`] = row[target];
        }});
      }});
      const deviation = run.validation_deviation || {{}};
      if (deviation.available) {{
        (deviation.monthly || []).forEach((row, idx) => {{
          const out = ensure(monthLabel(row.month, idx));
          targets.forEach(target => {{
            out[`mae_${{target}}`] = row[`${{target}}_mae_kwh`];
          }});
        }});
      }}
      return Array.from(rowsByMonth.values()).sort((a, b) => String(a.month).localeCompare(String(b.month)));
    }}
    function buildHourlyCombinedRows(run) {{
      const rowsByHour = new Map();
      const ensure = (hour) => {{
        const label = String(hour).padStart(2, '0');
        if (!rowsByHour.has(label)) rowsByHour.set(label, {{hour: label}});
        return rowsByHour.get(label);
      }};
      (run.hourly || []).forEach(row => {{
        const out = ensure(row.hour);
        targets.forEach(target => {{
          out[`pred_${{target}}`] = row[target];
        }});
      }});
      const deviation = run.validation_deviation || {{}};
      if (deviation.available) {{
        (deviation.hourly || []).forEach(row => {{
          const out = ensure(row.hour);
          targets.forEach(target => {{
            out[`bias_${{target}}`] = row[`${{target}}_bias_kwh`];
          }});
        }});
      }}
      return Array.from(rowsByHour.values()).sort((a, b) => Number(a.hour) - Number(b.hour));
    }}
    function combinedSeries(prefix, dashed) {{
      return targets.map(target => ({{
        key: `${{prefix}}_${{target}}`,
        color: colors[target],
        dash: dashed ? '5 4' : '',
        width: dashed ? 2 : 2.3,
        opacity: dashed ? .82 : 1
      }}));
    }}
    function renderValidationDeviation(run) {{
      const deviation = run.validation_deviation || {{}};
      const noData = '<div class="empty">Validation residual 파일이 아직 없습니다. 해당 V2/V3 학습 run을 다시 실행하면 생성됩니다.</div>';
      if (!deviation.available) {{
        document.getElementById('validationDeviationSummary').innerHTML = noData;
        document.getElementById('validationWorstRows').innerHTML = noData;
        return;
      }}
      document.getElementById('validationDeviationSummary').innerHTML = table(
        ['Group','Bias kWh','MAE kWh','P90 Abs Error','Mean Error Rate','Over','Under'],
        (deviation.summary || []).map(item => [
          esc(item.target),
          num(item.bias_kwh, 2),
          num(item.mae_kwh, 2),
          num(item.p90_abs_error_kwh, 2),
          pct(item.mean_error_rate, 2),
          num(item.over_prediction_hours, 0),
          num(item.under_prediction_hours, 0)
        ])
      );
      document.getElementById('validationWorstRows').innerHTML = table(
        ['Time','Group','Actual','Prediction','Residual','Abs Error'],
        (deviation.worst_rows || []).slice(0, 8).map(item => [
          esc(item.forecast_kst_dtm),
          esc(item.target),
          num(item.actual, 1),
          num(item.prediction, 1),
          num(item.residual, 1),
          num(item.abs_error, 1)
        ])
      );
    }}
    function showRunView(runType) {{
      const isAnalysis = runType === 'analysis';
      document.getElementById('predictionView').hidden = isAnalysis;
      document.getElementById('analysisView').hidden = !isAnalysis;
    }}
    function cardValue(card) {{
      if (card.format === 'integer') return num(card.value, 0);
      if (card.format === 'number') return num(card.value, 4);
      if (card.format === 'percent') return pct(card.value, 2);
      return esc(card.value);
    }}
    function groupShort(value) {{
      return String(value || '').replace('kpx_group_', 'G');
    }}
    function regimeLabel(row) {{
      return row.regime_ko || row.dominant_regime_ko || row.regime || row.dominant_regime || 'N/A';
    }}
    function buildPowerCurveRows(run) {{
      const rowsByWs = new Map();
      (run.power_curve || []).forEach(row => {{
        const ws = Number(row.ws_bin);
        if (!Number.isFinite(ws)) return;
        const key = ws.toFixed(1);
        if (!rowsByWs.has(key)) rowsByWs.set(key, {{ws_bin: key + 'm/s', ws_value: ws}});
        rowsByWs.get(key)[`expected_${{row.group}}`] = row.expected_power_norm;
      }});
      return Array.from(rowsByWs.values()).sort((a, b) => a.ws_value - b.ws_value);
    }}
    function setAnalysisSectionText(values) {{
      Object.entries(values).forEach(([id, text]) => {{
        const el = document.getElementById(id);
        if (el) el.textContent = text;
      }});
    }}
    function renderConfusionMatrix(run) {{
      const regimes = ['low_wind', 'normal_ramp_up', 'rated_or_saturated', 'curtailment_suspected', 'stopped_or_fault', 'unstable_or_sensor_abnormal'];
      const labels = {{
        low_wind: '저풍속',
        normal_ramp_up: '정상 운전',
        rated_or_saturated: '정격/포화',
        curtailment_suspected: '출력제한',
        stopped_or_fault: '정지/고장',
        unstable_or_sensor_abnormal: '센서 이상'
      }};
      const lookup = new Map((run.confusion_matrix || []).map(row => [`${{row.actual_regime}}|${{row.predicted_regime}}`, row]));
      const rows = regimes.map(actual => [
        esc(labels[actual] || actual),
        ...regimes.map(pred => {{
          const item = lookup.get(`${{actual}}|${{pred}}`);
          if (!item) return '0';
          const value = item.count || 0;
          const share = item.row_share === null || item.row_share === undefined ? '' : ` (${{pct(item.row_share, 0)}})`;
          return `${{num(value, 0)}}${{share}}`;
        }})
      ]);
      return table(['Actual \\ Pred', ...regimes.map(regime => labels[regime] || regime)], rows);
    }}
    function renderScadaRegimeAnalysis(run) {{
      showRunView('analysis');
      setAnalysisSectionText({{
        analysisChart1Title: 'SCADA 상태 분포',
        analysisChart1Tip: '발전기별 10분 SCADA row를 rule-based regime으로 라벨링한 뒤, 그룹별 상태 비중을 보여줍니다. 특정 그룹에서 정지/고장 의심 또는 센서 이상 비중이 과도한지 확인합니다.',
        analysisChart2Title: '상태별 평균 발전량',
        analysisChart2Tip: '시간별 dominant regime 기준으로 KPX 실제 발전량 평균을 비교합니다. 상태가 발전량과 직접 관련이 있으면 상태별 평균 capacity factor 차이가 뚜렷하게 나타납니다.',
        analysisChart3Title: '상태 비중과 발전량 상관',
        analysisChart3Tip: '각 시간의 regime share와 실제 capacity factor의 상관계수를 그룹별로 보여줍니다. 양수는 해당 상태 비중이 높을수록 발전량이 큰 경향, 음수는 발전량이 낮은 경향입니다.',
        analysisChart4Title: 'SCADA Power Curve',
        analysisChart4Tip: 'SCADA 풍속 bin별 median/expected 발전량 비율을 그룹별로 보여줍니다. 이 곡선과 실제 발전량의 잔차를 이용해 출력제한 의심, 정지/고장 의심 같은 상태를 분리합니다.',
        analysisTable1Title: '그룹별 관계 요약',
        analysisTable1Tip: 'SCADA 집계 발전량과 KPX 라벨의 상관, dominant regime의 eta squared, 상태별 capacity factor 차이를 그룹별로 정리합니다. eta squared가 높을수록 상태 구분이 발전량 차이를 많이 설명합니다.',
        analysisTable2Title: '상태별 상세 표',
        analysisTable2Tip: '상태별 시간 수, 평균 발전량, 평균 capacity factor를 표로 정리합니다. 그래프에서 눈에 띄는 상태의 실제 수치를 확인하는 영역입니다.'
      }});
      document.getElementById('analysisChart4Legend').innerHTML = '<span style="--c:#0f766e">group 1 expected power norm</span><span style="--c:#2563eb">group 2 expected power norm</span><span style="--c:#b45309">group 3 expected power norm</span>';
      document.getElementById('analysisNotice').innerHTML = '이 화면은 test 제출 결과가 아니라 train SCADA 데이터 분석 결과입니다. 발전기별 10분 SCADA 상태를 추정하고, 해당 상태가 시간별 KPX 발전량과 얼마나 직접적으로 연결되는지 확인합니다.';
      document.getElementById('analysisCards').innerHTML = (run.summary_cards || []).map(card => (
        `<div class="card"><div class="label">${{esc(card.label)}}</div><div class="value">${{cardValue(card)}}</div><div class="sub">${{esc(card.note || '')}}</div></div>`
      )).join('');

      const distributionRows = (run.regime_distribution || [])
        .filter(row => Number(row.point_share) > 0)
        .sort((a, b) => a.group.localeCompare(b.group) || Number(b.point_share) - Number(a.point_share));
      renderBarChart(
        document.getElementById('analysisRegimeDistributionChart'),
        distributionRows,
        row => `${{groupShort(row.group)}} ${{regimeLabel(row)}}`,
        row => row.point_share,
        row => regimeColors[row.regime] || '#64748b',
        value => pct(value, 1),
        'SCADA regime distribution'
      );

      const generationRows = (run.generation_by_regime || [])
        .filter(row => Number(row.hours) > 0)
        .sort((a, b) => a.group.localeCompare(b.group) || Number(b.mean_capacity_factor) - Number(a.mean_capacity_factor));
      renderBarChart(
        document.getElementById('analysisGenerationByRegimeChart'),
        generationRows,
        row => `${{groupShort(row.group)}} ${{regimeLabel(row)}}`,
        row => row.mean_capacity_factor,
        row => regimeColors[row.regime] || '#64748b',
        value => pct(value, 1),
        'Mean generation by dominant regime'
      );

      const correlationRows = (run.correlation_by_regime || [])
        .filter(row => row.correlation_with_capacity_factor !== null && row.correlation_with_capacity_factor !== undefined)
        .sort((a, b) => a.group.localeCompare(b.group) || Math.abs(Number(b.correlation_with_capacity_factor)) - Math.abs(Number(a.correlation_with_capacity_factor)));
      renderBarChart(
        document.getElementById('analysisCorrelationChart'),
        correlationRows,
        row => `${{groupShort(row.group)}} ${{regimeLabel(row)}}`,
        row => row.correlation_with_capacity_factor,
        row => regimeColors[row.regime] || '#64748b',
        value => num(value, 3),
        'Correlation between regime share and capacity factor'
      );

      renderLineChart(
        document.getElementById('analysisPowerCurveChart'),
        buildPowerCurveRows(run),
        'ws_bin',
        targets.map(target => ({{
          key: `expected_${{target}}`,
          color: colors[target],
          width: 2.3
        }})),
        'SCADA expected power norm by wind speed',
        value => Math.round(value * 100) + '%'
      );

      document.getElementById('analysisGroupRelationSummary').innerHTML = table(
        ['Group','Label hours','SCADA-label corr','Regime eta^2','CF spread','Strongest relation','Corr'],
        (run.group_relation_summary || []).map(row => [
          esc(row.group),
          num(row.hours_with_label, 0),
          num(row.scada_actual_corr, 4),
          num(row.dominant_regime_eta_squared, 4),
          num(row.capacity_factor_spread_by_regime, 4),
          esc(row.strongest_regime_relation_ko || row.strongest_regime_relation || 'N/A'),
          num(row.strongest_regime_corr, 4)
        ])
      );
      document.getElementById('analysisRegimeSummary').innerHTML = table(
        ['Group','Dominant regime','Hours','Mean kWh','Mean CF','Dominant share'],
        generationRows.map(row => [
          esc(row.group),
          esc(regimeLabel(row)),
          num(row.hours, 0),
          num(row.mean_generation_kwh, 1),
          pct(row.mean_capacity_factor, 1),
          pct(row.mean_dominant_regime_share, 1)
        ])
      );
      renderMarkdownReport(run, 'analysisMarkdownReport');
    }}
    function renderWeatherRegimeAnalysis(run) {{
      showRunView('analysis');
      setAnalysisSectionText({{
        analysisChart1Title: 'SCADA vs 기상 예측 상태 분포',
        analysisChart1Tip: '2024 validation 겹침 구간에서 SCADA 기반 상태 비중과 기상 기반 classifier 예측 상태 비중을 그룹별로 비교합니다.',
        analysisChart2Title: '그룹별 상태 일치율',
        analysisChart2Tip: '각 kpx_group별로 기상 기반 예측 상태가 SCADA 기반 상태와 정확히 일치한 비율입니다.',
        analysisChart3Title: '상태별 Recall',
        analysisChart3Tip: 'SCADA 기반 실제 상태별로 classifier가 해당 상태를 얼마나 잘 찾아냈는지 보여줍니다. 저빈도 상태는 accuracy보다 recall/F1을 함께 봐야 합니다.',
        analysisChart4Title: 'Confusion Matrix',
        analysisChart4Tip: '행은 SCADA 기반 상태, 열은 기상 기반 예측 상태입니다. 괄호 안 비율은 해당 실제 상태 row 안에서의 비중입니다.',
        analysisTable1Title: '그룹별 분류 성능',
        analysisTable1Tip: 'Accuracy는 전체 일치율, Balanced accuracy와 Macro F1은 상태별 불균형을 보정해서 보는 지표입니다.',
        analysisTable2Title: '상태별 분류 성능',
        analysisTable2Tip: '각 상태별 precision, recall, F1, 실제 support, 예측 count를 정리합니다.'
      }});
      document.getElementById('analysisChart4Legend').innerHTML = '';
      document.getElementById('analysisNotice').innerHTML = '이 화면은 SCADA와 GFS/LDAPS 기상 데이터가 겹치는 train 기간에서, 기상 데이터만으로 SCADA 기반 발전기 상태 pseudo-label을 얼마나 맞히는지 검증한 결과입니다.';
      document.getElementById('analysisCards').innerHTML = (run.summary_cards || []).map(card => (
        `<div class="card"><div class="label">${{esc(card.label)}}</div><div class="value">${{cardValue(card)}}</div><div class="sub">${{esc(card.note || '')}}</div></div>`
      )).join('');

      const distributionRows = [];
      (run.regime_distribution_comparison || []).forEach(row => {{
        distributionRows.push({{...row, kind: 'SCADA', value: row.actual_share}});
        distributionRows.push({{...row, kind: 'Weather', value: row.predicted_share}});
      }});
      renderBarChart(
        document.getElementById('analysisRegimeDistributionChart'),
        distributionRows.filter(row => Number(row.value) > 0).sort((a, b) => a.group.localeCompare(b.group) || a.regime.localeCompare(b.regime) || a.kind.localeCompare(b.kind)),
        row => `${{groupShort(row.group)}} ${{row.kind}} ${{regimeLabel(row)}}`,
        row => row.value,
        row => row.kind === 'SCADA' ? (regimeColors[row.regime] || '#64748b') : '#94a3b8',
        value => pct(value, 1),
        'SCADA and weather predicted regime distribution'
      );

      renderBarChart(
        document.getElementById('analysisGenerationByRegimeChart'),
        (run.group_metrics || []).sort((a, b) => a.group.localeCompare(b.group)),
        row => groupShort(row.group),
        row => row.accuracy,
        () => '#2563eb',
        value => pct(value, 2),
        'Group regime agreement accuracy'
      );

      renderBarChart(
        document.getElementById('analysisCorrelationChart'),
        (run.class_metrics || []).filter(row => Number(row.support) > 0).sort((a, b) => Number(b.support) - Number(a.support)),
        row => regimeLabel(row),
        row => row.recall,
        row => regimeColors[row.regime] || '#64748b',
        value => pct(value, 2),
        'Regime recall'
      );

      document.getElementById('analysisPowerCurveChart').innerHTML = renderConfusionMatrix(run);
      document.getElementById('analysisGroupRelationSummary').innerHTML = table(
        ['Group','Rows','Accuracy','Balanced Acc','Macro F1','Weighted F1'],
        (run.group_metrics || []).map(row => [
          esc(row.group),
          num(row.rows, 0),
          pct(row.accuracy, 2),
          pct(row.balanced_accuracy, 2),
          num(row.macro_f1, 4),
          num(row.weighted_f1, 4)
        ])
      );
      document.getElementById('analysisRegimeSummary').innerHTML = table(
        ['Regime','Support','Predicted','Precision','Recall','F1'],
        (run.class_metrics || []).map(row => [
          esc(regimeLabel(row)),
          num(row.support, 0),
          num(row.predicted_count, 0),
          num(row.precision, 4),
          num(row.recall, 4),
          num(row.f1, 4)
        ])
      );
      renderMarkdownReport(run, 'analysisMarkdownReport');
    }}
    function renderMonthlyErrorDiagnostics(run) {{
      showRunView('analysis');
      setAnalysisSectionText({{
        analysisChart1Title: '월별 Validation MAE',
        analysisChart1Tip: '기준 prediction run의 2024 validation residual을 월별로 평균낸 MAE입니다. 빨간색은 사용자가 지목한 focus month(1/3/6/12월)입니다.',
        analysisChart2Title: '월별 LDAPS-GFS 불일치',
        analysisChart2Tip: '그룹별 근접 LDAPS 50m 풍속과 GFS 100m 풍속의 절대 차이가 target별 상위 10%에 들어간 시간 비율입니다. 높을수록 예보 모델 간 의견이 자주 갈린 달입니다.',
        analysisChart3Title: '월별 Ramp Event 비율',
        analysisChart3Tip: '풍속 1h/3h 변화 또는 실제 capacity factor 1h/3h 변화가 target별 상위 10%에 들어간 시간 비율입니다. 높을수록 갑작스러운 변화가 많은 달입니다.',
        analysisChart4Title: 'Month x Hour 고오차 구간',
        analysisChart4Tip: 'month-hour-target 조합 중 validation MAE가 가장 큰 구간입니다. 특정 월의 특정 시간대에 오차가 집중되는지 확인합니다.',
        analysisTable1Title: '월별 원인 요약',
        analysisTable1Tip: '월별 MAE, 실제 발전량 분포, 예보 불일치, ramp 비율, SCADA 운영상태 proxy를 한 표에서 비교합니다.',
        analysisTable2Title: 'SCADA 운영상태 Proxy',
        analysisTable2Tip: '월별/그룹별 SCADA 결측/이상치, near-zero 발전, 풍속 충분하지만 발전량 낮은 비율, NWP-SCADA 풍속 괴리 비율입니다.'
      }});
      document.getElementById('analysisChart4Legend').innerHTML = '';
      document.getElementById('analysisNotice').innerHTML = `이 화면은 ${{esc(run.source_prediction_run_id || 'prediction run')}}의 validation MAE가 1/3/6/12월에 높게 나타난 원인을 분해한 데이터 분석 결과입니다. test hidden 정답을 사용하지 않고 2024 validation residual, train weather, train SCADA만 사용합니다.`;
      document.getElementById('analysisCards').innerHTML = (run.summary_cards || []).map(card => (
        `<div class="card"><div class="label">${{esc(card.label)}}</div><div class="value">${{cardValue(card)}}</div><div class="sub">${{esc(card.note || '')}}</div></div>`
      )).join('');

      const monthly = (run.monthly_overall || []).slice().sort((a, b) => Number(a.month) - Number(b.month));
      renderBarChart(
        document.getElementById('analysisRegimeDistributionChart'),
        monthly,
        row => row.month_label || String(row.month).padStart(2, '0'),
        row => row.mae_kwh,
        row => Number(row.is_focus_month) ? '#b42318' : '#2563eb',
        value => num(value, 0),
        'Monthly validation MAE'
      );
      renderBarChart(
        document.getElementById('analysisGenerationByRegimeChart'),
        monthly,
        row => row.month_label || String(row.month).padStart(2, '0'),
        row => row.high_disagreement_share,
        row => Number(row.is_focus_month) ? '#b45309' : '#0f766e',
        value => pct(value, 1),
        'Monthly LDAPS-GFS high disagreement share'
      );
      renderBarChart(
        document.getElementById('analysisCorrelationChart'),
        monthly,
        row => row.month_label || String(row.month).padStart(2, '0'),
        row => row.ramp_event_share,
        row => Number(row.is_focus_month) ? '#b42318' : '#64748b',
        value => pct(value, 1),
        'Monthly ramp event share'
      );
      document.getElementById('analysisPowerCurveChart').innerHTML = table(
        ['Month','Hour','Group','Rows','MAE','Bias','Actual Mean','CF Mean'],
        (run.month_hour_error_top || []).slice(0, 18).map(row => [
          esc(row.month_label || String(row.month).padStart(2, '0')),
          String(row.hour).padStart(2, '0'),
          esc(row.target),
          num(row.rows, 0),
          num(row.mae_kwh, 1),
          num(row.bias_kwh, 1),
          num(row.actual_mean_kwh, 1),
          pct(row.cf_mean, 1)
        ])
      );
      document.getElementById('analysisGroupRelationSummary').innerHTML = table(
        ['Month','MAE','Bias','CF Mean','Low Gen','Middle Gen','Rated','High Disagree','Ramp','SCADA HWLP'],
        monthly.map(row => [
          esc(row.month_label || String(row.month).padStart(2, '0')),
          num(row.mae_kwh, 1),
          num(row.bias_kwh, 1),
          pct(row.cf_mean, 1),
          pct(row.low_generation_share, 1),
          pct(row.middle_generation_share, 1),
          pct(row.rated_generation_share, 1),
          pct(row.high_disagreement_share, 1),
          pct(row.ramp_event_share, 1),
          pct(row.high_wind_low_power_share, 1)
        ])
      );
      const scadaRows = (run.scada_monthly_operations || []).slice().sort((a, b) => Number(b.is_focus_month) - Number(a.is_focus_month) || Number(a.month) - Number(b.month) || String(a.target).localeCompare(String(b.target)));
      document.getElementById('analysisRegimeSummary').innerHTML = table(
        ['Month','Group','Missing/Extreme','Near-zero','High wind low power','Rated','Availability','NWP over','NWP under'],
        scadaRows.map(row => [
          esc(row.month_label || String(row.month).padStart(2, '0')),
          esc(row.target),
          pct(row.missing_or_extreme_share, 1),
          pct(row.near_zero_power_share, 1),
          pct(row.high_wind_low_power_share, 1),
          pct(row.rated_power_share, 1),
          pct(row.availability_proxy, 1),
          pct(row.nwp_over_scada_share, 1),
          pct(row.nwp_under_scada_share, 1)
        ])
      );
      renderMarkdownReport(run, 'analysisMarkdownReport');
    }}
    function renderForecastSourceComparison(run) {{
      showRunView('analysis');
      setAnalysisSectionText({{
        analysisChart1Title: '월별 LDAPS-only vs GFS-only MAE',
        analysisChart1Tip: '2024 validation에서 LDAPS 예보만 사용한 LightGBM과 GFS 예보만 사용한 LightGBM의 월별 MAE를 비교합니다. 낮을수록 실제 발전량에 더 가까운 예측입니다.',
        analysisChart2Title: 'Focus Month별 승자 Margin',
        analysisChart2Tip: '1/2/5/7/12월에서 이긴 예보원의 MAE 우위 폭입니다. 색상은 해당 월 winner를 나타냅니다.',
        analysisChart3Title: '그룹별 Focus Month MAE',
        analysisChart3Tip: '각 KPX group에서 focus month 기준 LDAPS-only와 GFS-only 모델의 평균 MAE를 비교합니다.',
        analysisChart4Title: 'Focus Month x Group 상세',
        analysisChart4Tip: '월별/그룹별로 어느 예보원만 사용했을 때 더 낮은 MAE가 나왔는지 보여줍니다.',
        analysisTable1Title: '월별 Source 비교 요약',
        analysisTable1Tip: '전체 target을 합친 월별 LDAPS-only/GFS-only MAE, bias, winner를 정리합니다.',
        analysisTable2Title: 'Target별 모델 성능',
        analysisTable2Tip: 'source와 KPX group별 전체 validation MAE, focus month MAE, best iteration, feature 수를 보여줍니다.'
      }});
      document.getElementById('analysisChart4Legend').innerHTML = '<span style="--c:#0f766e">LDAPS winner</span><span style="--c:#2563eb">GFS winner</span>';
      document.getElementById('analysisNotice').innerHTML = '이 화면은 LDAPS/GFS 예보 격차가 큰 1/2/5/7/12월에서, 각 예보원만 사용한 LightGBM이 실제 발전량에 얼마나 가까운지 비교한 validation 분석입니다. SCADA, regime feature, hidden test 정답은 사용하지 않습니다.';
      document.getElementById('analysisCards').innerHTML = (run.summary_cards || []).map(card => (
        `<div class="card"><div class="label">${{esc(card.label)}}</div><div class="value">${{cardValue(card)}}</div><div class="sub">${{esc(card.note || '')}}</div></div>`
      )).join('');

      const monthly = (run.monthly_comparison || []).slice().sort((a, b) => Number(a.month) - Number(b.month));
      renderLineChart(
        document.getElementById('analysisRegimeDistributionChart'),
        monthly,
        'month_label',
        [
          {{key: 'ldaps_mae_kwh', color: '#0f766e', width: 2.4}},
          {{key: 'gfs_mae_kwh', color: '#2563eb', width: 2.4}}
        ],
        'Monthly LDAPS-only and GFS-only MAE',
        value => num(value, 0)
      );
      const focusMonthly = monthly.filter(row => Number(row.is_focus_month));
      renderBarChart(
        document.getElementById('analysisGenerationByRegimeChart'),
        focusMonthly,
        row => `${{row.month_label}} ${{row.winner}}`,
        row => row.winner_margin_kwh,
        row => row.winner === 'LDAPS' ? '#0f766e' : '#2563eb',
        value => num(value, 0),
        'Focus month winner margin'
      );

      const targetRows = [];
      (run.target_metrics || []).forEach(row => {{
        targetRows.push({{...row, label: `${{groupShort(row.target)}} ${{row.source === 'ldaps' ? 'LDAPS' : 'GFS'}}`, value: row.focus_mae_kwh}});
      }});
      renderBarChart(
        document.getElementById('analysisCorrelationChart'),
        targetRows.sort((a, b) => String(a.target).localeCompare(String(b.target)) || String(a.source).localeCompare(String(b.source))),
        row => row.label,
        row => row.value,
        row => row.source === 'ldaps' ? '#0f766e' : '#2563eb',
        value => num(value, 0),
        'Target focus-month MAE by source'
      );

      document.getElementById('analysisPowerCurveChart').innerHTML = table(
        ['Month','Group','LDAPS MAE','GFS MAE','Winner','Margin','LDAPS Bias','GFS Bias'],
        (run.focus_month_target_comparison || []).map(row => [
          esc(row.month_label),
          esc(row.target),
          num(row.ldaps_mae_kwh, 1),
          num(row.gfs_mae_kwh, 1),
          esc(row.winner),
          num(row.winner_margin_kwh, 1),
          num(row.ldaps_bias_kwh, 1),
          num(row.gfs_bias_kwh, 1)
        ])
      );
      document.getElementById('analysisGroupRelationSummary').innerHTML = table(
        ['Month','LDAPS MAE','GFS MAE','Winner','Margin','LDAPS Bias','GFS Bias','Rows'],
        monthly.map(row => [
          esc(row.month_label),
          num(row.ldaps_mae_kwh, 1),
          num(row.gfs_mae_kwh, 1),
          esc(row.winner),
          num(row.winner_margin_kwh, 1),
          num(row.ldaps_bias_kwh, 1),
          num(row.gfs_bias_kwh, 1),
          num(row.rows, 0)
        ])
      );
      document.getElementById('analysisRegimeSummary').innerHTML = table(
        ['Source','Group','Train rows','Valid rows','Features','Best iter','MAE','Focus MAE','Bias'],
        (run.target_metrics || []).map(row => [
          esc(row.source === 'ldaps' ? 'LDAPS' : 'GFS'),
          esc(row.target),
          num(row.train_rows, 0),
          num(row.valid_rows, 0),
          num(row.feature_count, 0),
          num(row.best_iteration, 0),
          num(row.mae_kwh, 1),
          num(row.focus_mae_kwh, 1),
          num(row.bias_kwh, 1)
        ])
      );
      renderMarkdownReport(run, 'analysisMarkdownReport');
    }}
    function renderActualGenerationWeatherStats(run) {{
      showRunView('analysis');
      setAnalysisSectionText({{
        analysisChart1Title: '월별 실 발전량',
        analysisChart1Tip: 'train_labels.csv의 실제 KPX 발전량을 월별로 합산한 값입니다. test 예측값이 아니라 학습 기간의 실제 발전량 분포를 확인하는 데이터 분석입니다.',
        analysisChart2Title: '풍속 bin별 평균 발전량',
        analysisChart2Tip: 'SCADA 실측 풍속을 시간 단위로 평균낸 뒤 같은 시각의 실제 발전량과 결합해 풍속 bin별 평균 발전량을 계산했습니다.',
        analysisChart3Title: '풍향별 평균 발전량',
        analysisChart3Tip: 'SCADA 실측 풍향을 sin/cos 원형 평균으로 시간 단위 집계한 뒤 8방위 sector별 평균 발전량을 계산했습니다.',
        analysisChart4Title: '풍속 bin x 그룹 상세',
        analysisChart4Tip: '각 풍속 bin에서 그룹별 row 수, 평균 풍속, 평균 발전량, 총 발전량, 평균 capacity factor를 표로 확인합니다.',
        analysisTable1Title: '월별 그룹별 실 발전량',
        analysisTable1Tip: '월별 총 발전량을 kpx_group별로 분해한 표입니다. 특정 월의 발전량 차이가 어느 그룹에서 크게 발생했는지 확인합니다.',
        analysisTable2Title: '풍향별 그룹별 발전량',
        analysisTable2Tip: '풍향 sector별 발전량을 kpx_group별로 분해한 표입니다. 특정 방향의 바람에서 어떤 그룹의 평균 발전량이 높거나 낮은지 확인합니다.'
      }});
      document.getElementById('analysisChart4Legend').innerHTML = '';
      document.getElementById('analysisNotice').innerHTML = '이 화면은 train 실제 발전량과 SCADA 실측 풍속/풍향을 이용한 데이터 분석 결과입니다. 풍속/풍향 통계는 SCADA가 있는 학습 기간에 한정되며, hidden test 정답이나 test SCADA는 사용하지 않습니다.';
      document.getElementById('analysisCards').innerHTML = (run.summary_cards || []).map(card => (
        `<div class="card"><div class="label">${{esc(card.label)}}</div><div class="value">${{cardValue(card)}}</div><div class="sub">${{esc(card.note || '')}}</div></div>`
      )).join('');

      const monthly = (run.monthly_generation || []).slice().sort((a, b) => Number(a.month) - Number(b.month));
      renderBarChart(
        document.getElementById('analysisRegimeDistributionChart'),
        monthly,
        row => row.month_label || String(row.month).padStart(2, '0'),
        row => row.total_mwh,
        () => '#2563eb',
        value => num(value, 0) + ' MWh',
        'Monthly actual generation'
      );

      const speedOverall = (run.wind_speed_bin_overall || []).filter(row => Number(row.rows) > 0);
      renderBarChart(
        document.getElementById('analysisGenerationByRegimeChart'),
        speedOverall,
        row => `${{row.wind_speed_bin}} m/s`,
        row => row.mean_generation_kwh,
        () => '#0f766e',
        value => num(value, 0) + ' kWh',
        'Generation by SCADA wind speed bin'
      );

      const directionOverall = (run.wind_direction_overall || []).filter(row => Number(row.rows) > 0);
      renderBarChart(
        document.getElementById('analysisCorrelationChart'),
        directionOverall,
        row => `${{row.wind_direction_ko || ''}}(${{row.wind_direction_sector}})`,
        row => row.mean_generation_kwh,
        () => '#b45309',
        value => num(value, 0) + ' kWh',
        'Generation by SCADA wind direction'
      );

      document.getElementById('analysisPowerCurveChart').innerHTML = table(
        ['Wind bin','Group','Rows','Mean wind','Mean kWh','Median kWh','Total MWh','Mean CF'],
        (run.wind_speed_bin_generation || []).filter(row => Number(row.rows) > 0).map(row => [
          esc(`${{row.wind_speed_bin}} m/s`),
          esc(row.group),
          num(row.rows, 0),
          num(row.mean_wind_speed, 2),
          num(row.mean_generation_kwh, 1),
          num(row.median_generation_kwh, 1),
          num(row.total_mwh, 1),
          pct(row.mean_capacity_factor, 1)
        ])
      );

      document.getElementById('analysisGroupRelationSummary').innerHTML = table(
        ['Month','Group','Rows','Total MWh','Mean kWh','Median kWh','Mean CF','Low Gen','Rated'],
        (run.monthly_generation_by_group || []).map(row => [
          esc(row.month_label || String(row.month).padStart(2, '0')),
          esc(row.group),
          num(row.rows, 0),
          num(row.total_mwh, 1),
          num(row.mean_generation_kwh, 1),
          num(row.median_generation_kwh, 1),
          pct(row.mean_capacity_factor, 1),
          pct(row.low_generation_share, 1),
          pct(row.rated_generation_share, 1)
        ])
      );

      document.getElementById('analysisRegimeSummary').innerHTML = table(
        ['Direction','Group','Rows','Mean wind','Mean kWh','Median kWh','Total MWh','Mean CF'],
        (run.wind_direction_generation || []).filter(row => Number(row.rows) > 0).map(row => [
          esc(`${{row.wind_direction_ko || ''}}(${{row.wind_direction_sector}})`),
          esc(row.group),
          num(row.rows, 0),
          num(row.mean_wind_speed, 2),
          num(row.mean_generation_kwh, 1),
          num(row.median_generation_kwh, 1),
          num(row.total_mwh, 1),
          pct(row.mean_capacity_factor, 1)
        ])
      );
      renderMarkdownReport(run, 'analysisMarkdownReport');
    }}
    function renderGbdtValidationAudit(run) {{
      showRunView('analysis');
      const summary = run.summary || {{}};
      setAnalysisSectionText({{
        analysisChart1Title: 'True Holdout Robust Score',
        analysisChart1Tip: '현재 저장된 prediction으로 train/valid window가 맞는 planned fold만 사용해 계산한 robust score입니다. mean(score) - 0.3 * std(score) 기준입니다.',
        analysisChart2Title: '현재 2024 Validation Score',
        analysisChart2Tip: '기존 후보 파일의 2024 full validation score입니다. 지금까지 모델 선택과 ensemble weight 탐색에 반복 사용된 기준이라 과적합 위험이 있습니다.',
        analysisChart3Title: 'Planned Rolling Fold Row 수',
        analysisChart3Tip: 'v2에서 사용할 target별 rolling validation fold의 validation row 수입니다. 빨강은 현재 저장 prediction이 없어 OOF 재학습이 필요한 fold입니다.',
        analysisChart4Title: 'True Holdout 상세 Metric',
        analysisChart4Tip: '현재 저장 prediction으로 true holdout 감사가 가능한 target/window별 score와 MAE입니다.',
        analysisTable1Title: '후보별 검증체계 감사 요약',
        analysisTable1Tip: '후보별 2024 full score와 true holdout robust score를 비교합니다.',
        analysisTable2Title: 'Rolling Fold 계획',
        analysisTable2Tip: 'target별 train/valid 기간, row 수, 현재 prediction 보유 상태를 보여줍니다.'
      }});
      document.getElementById('analysisChart4Legend').innerHTML = '';
      document.getElementById('analysisNotice').innerHTML = '이 화면은 gbdt_weighted_ensemble 업그레이드 1단계 결과입니다. rolling validation fold를 정의하고, 현재 저장된 16개 후보의 2024 validation prediction을 새 검증체계 관점으로 감사합니다. 2023 fold의 진짜 OOF prediction은 아직 없으므로 다음 단계에서 후보 모델 재학습이 필요합니다.';
      document.getElementById('analysisCards').innerHTML = (run.summary_cards || []).map(card => (
        `<div class="card"><div class="label">${{esc(card.label)}}</div><div class="value">${{cardValue(card)}}</div><div class="sub">${{esc(card.note || '')}}</div></div>`
      )).join('');

      const topRobust = (run.candidate_summary || []).slice(0, 12);
      renderBarChart(
        document.getElementById('analysisRegimeDistributionChart'),
        topRobust,
        row => row.candidate,
        row => row.true_holdout_robust_score,
        row => row.candidate === summary.best_true_holdout_candidate ? '#0f766e' : '#2563eb',
        value => num(value, 5),
        'true holdout robust score'
      );

      const topCurrent = [...(run.candidate_summary || [])]
        .sort((a, b) => Number(b.current_2024_mean_score || 0) - Number(a.current_2024_mean_score || 0))
        .slice(0, 12);
      renderBarChart(
        document.getElementById('analysisGenerationByRegimeChart'),
        topCurrent,
        row => row.candidate,
        row => row.current_2024_mean_score,
        row => row.candidate === summary.best_current_2024_candidate ? '#0f766e' : '#64748b',
        value => num(value, 5),
        'current 2024 validation score'
      );

      renderBarChart(
        document.getElementById('analysisCorrelationChart'),
        run.fold_plan || [],
        row => `${{row.fold_id}} ${{String(row.target).replace('kpx_group_', 'g')}}`,
        row => row.valid_rows,
        row => row.current_prediction_status === 'available_true_holdout' ? '#0f766e' : (row.current_prediction_status === 'available_audit_only' ? '#b45309' : '#b42318'),
        value => num(value, 0),
        'planned fold valid rows'
      );

      const detailRows = (run.window_metrics || [])
        .filter(row => row.window_status === 'available_true_holdout')
        .sort((a, b) => Number(b.official_score || 0) - Number(a.official_score || 0))
        .slice(0, 24);
      document.getElementById('analysisPowerCurveChart').innerHTML = table(
        ['Candidate', 'Target', 'Window', 'Score', 'MAE', 'Rows'],
        detailRows.map(row => [
          esc(row.candidate),
          esc(row.target),
          esc(row.window_id),
          num(row.official_score, 5),
          num(row.mae, 1),
          num(row.rows, 0)
        ])
      );

      document.getElementById('analysisGroupRelationSummary').innerHTML = table(
        ['Candidate', '2024 Score', '2024 MAE', 'True Robust', 'True Mean', 'Std'],
        (run.candidate_summary || []).slice(0, 16).map(row => [
          esc(row.candidate),
          num(row.current_2024_mean_score, 5),
          num(row.current_2024_mean_mae, 1),
          num(row.true_holdout_robust_score, 5),
          num(row.true_holdout_mean_score, 5),
          num(row.true_holdout_score_std, 5)
        ])
      );

      document.getElementById('analysisRegimeSummary').innerHTML = table(
        ['Fold', 'Target', 'Train Rows', 'Valid Rows', 'Current Pred Rows', 'Status'],
        (run.fold_plan || []).map(row => [
          esc(row.fold_id),
          esc(row.target),
          num(row.train_rows, 0),
          num(row.valid_rows, 0),
          num(row.current_saved_prediction_rows, 0),
          esc(row.current_prediction_status)
        ])
      );
      renderMarkdownReport(run, 'analysisMarkdownReport');
    }}
    function renderGbdtFeatureBuilderAudit(run) {{
      showRunView('analysis');
      const summary = run.summary || {{}};
      setAnalysisSectionText({{
        analysisChart1Title: 'Target별 Feature 수',
        analysisChart1Tip: 'features_gbdt_v2.py가 kpx_group별로 생성한 train/test feature 수입니다. 세 그룹이 같은 schema를 갖는지 확인합니다.',
        analysisChart2Title: 'Feature Family 구성',
        analysisChart2Tip: 'calendar, LDAPS/GFS global, LDAPS/GFS local spatial, high-wind, disagreement 계열 feature 개수를 보여줍니다.',
        analysisChart3Title: 'Forbidden Feature Check',
        analysisChart3Tip: 'surface_0_lsm, raw latitude/longitude/grid_id/data_available_kst_dtm 같은 제거 대상 컬럼이 최종 feature에 남았는지 확인합니다.',
        analysisChart4Title: 'Hardening Gate',
        analysisChart4Tip: 'schema, duplicate, inf, high-wind missing 처리 같은 Phase 3.5 필수 gate가 통과했는지 확인합니다.',
        analysisTable1Title: 'Target Feature Summary',
        analysisTable1Tip: 'row 수, feature 수, all-NA row, missing cell 수, spatial/global feature 수를 target별로 확인합니다.',
        analysisTable2Title: 'High-Wind Missing Check',
        analysisTable2Tip: 'raw weather 결측이 high-wind flag 0으로 바뀌지 않고 NaN으로 유지되는지 확인합니다.'
      }});
      document.getElementById('analysisChart4Legend').innerHTML = '';
      document.getElementById('analysisNotice').innerHTML = '이 화면은 gbdt_weighted_ensemble 업그레이드 2단계 결과입니다. 공통 feature builder가 feature를 생성할 수 있는지 검증한 smoke test이며, 모델 재학습이나 제출 파일 생성은 아직 수행하지 않았습니다.';
      document.getElementById('analysisCards').innerHTML = (run.summary_cards || []).map(card => (
        `<div class="card"><div class="label">${{esc(card.label)}}</div><div class="value">${{cardValue(card)}}</div><div class="sub">${{esc(card.note || '')}}</div></div>`
      )).join('');

      renderBarChart(
        document.getElementById('analysisRegimeDistributionChart'),
        run.target_feature_summary || [],
        row => String(row.target).replace('kpx_group_', 'g'),
        row => row.feature_count,
        () => '#2563eb',
        value => num(value, 0),
        'feature count by target'
      );

      renderBarChart(
        document.getElementById('analysisGenerationByRegimeChart'),
        run.feature_family_counts || [],
        row => row.family,
        row => row.feature_count,
        row => String(row.family).includes('local') ? '#0f766e' : '#64748b',
        value => num(value, 0),
        'feature family counts'
      );

      renderBarChart(
        document.getElementById('analysisCorrelationChart'),
        run.forbidden_feature_checks || [],
        row => row.check,
        row => row.matched_count,
        row => Number(row.matched_count || 0) === 0 ? '#0f766e' : '#b42318',
        value => num(value, 0),
        'forbidden feature matches'
      );

      document.getElementById('analysisPowerCurveChart').innerHTML = table(
        ['Check', 'Passed', 'Count'],
        (run.hardening_checks || []).map(row => [
          esc(row.check),
          esc(row.passed),
          num(row.count, 0)
        ])
      );

      document.getElementById('analysisGroupRelationSummary').innerHTML = table(
        ['Target', 'Train rows', 'Test rows', 'Features', 'Spatial', 'Global', 'Const', 'Dup dropped', 'Train all-NA', 'Test all-NA', 'Train missing', 'Test missing'],
        (run.target_feature_summary || []).map(row => [
          esc(row.target),
          num(row.train_rows, 0),
          num(row.test_rows, 0),
          num(row.feature_count, 0),
          num(row.spatial_feature_count, 0),
          num(row.global_feature_count, 0),
          num(row.constant_feature_count, 0),
          num(row.exact_duplicate_dropped_count, 0),
          num(row.train_all_na_rows, 0),
          num(row.test_all_na_rows, 0),
          num(row.train_missing_cells, 0),
          num(row.test_missing_cells, 0)
        ])
      );

      document.getElementById('analysisRegimeSummary').innerHTML = table(
        ['Source', 'Wind column', 'Raw missing rows', 'Flag NaN rows', 'Flag zero rows', 'Missing->Zero'],
        (run.high_wind_missing_checks || []).map(row => [
          esc(row.source),
          esc(row.wind_column),
          num(row.raw_missing_rows, 0),
          num(row.flag_nan_rows, 0),
          num(row.flag_zero_rows, 0),
          num(row.missing_to_zero_rows, 0)
        ])
      );
      renderMarkdownReport(run, 'analysisMarkdownReport');
    }}
    function renderGbdtCandidatesV2Audit(run) {{
      showRunView('analysis');
      const summary = run.summary || {{}};
      setAnalysisSectionText({{
        analysisChart1Title: '후보별 Robust Score',
        analysisChart1Tip: 'rolling fold official-style score의 평균에서 0.3 * 표준편차를 뺀 값입니다. 단일 평균 점수보다 fold 안정성을 같이 봅니다.',
        analysisChart2Title: '후보별 평균 Score',
        analysisChart2Tip: '각 후보의 target별 OOF validation score 평균입니다. hidden test 점수가 아니라 local rolling validation 결과입니다.',
        analysisChart3Title: 'Fold별 Score',
        analysisChart3Tip: '후보, target, fold 조합별 score입니다. 특정 fold에서만 좋아진 후보인지 확인합니다.',
        analysisChart4Title: '상위 Fold 상세',
        analysisChart4Tip: 'fold별 score, MAE, best iteration을 표로 확인합니다.',
        analysisTable1Title: '후보 요약',
        analysisTable1Tip: '최소 atomic 후보들의 family, objective, 평균 score, robust score, 평균 MAE를 비교합니다.',
        analysisTable2Title: 'Fold Metric',
        analysisTable2Tip: '각 후보가 rolling validation fold에서 기록한 세부 metric입니다.'
      }});
      document.getElementById('analysisChart4Legend').innerHTML = '';
      document.getElementById('analysisNotice').innerHTML = esc(run.description || 'GBDT v2 후보를 rolling validation 기준으로 비교한 결과입니다. 아직 최종 v2 weighted ensemble은 만들지 않았습니다.');
      document.getElementById('analysisCards').innerHTML = (run.summary_cards || []).map(card => (
        `<div class="card"><div class="label">${{esc(card.label)}}</div><div class="value">${{cardValue(card)}}</div><div class="sub">${{esc(card.note || '')}}</div></div>`
      )).join('');

      const candidates = run.candidate_summary || [];
      renderBarChart(
        document.getElementById('analysisRegimeDistributionChart'),
        candidates,
        row => row.candidate,
        row => row.fold_robust_score ?? row.robust_score,
        row => row.candidate === summary.best_candidate ? '#0f766e' : '#2563eb',
        value => num(value, 5),
        'candidate robust score'
      );

      renderBarChart(
        document.getElementById('analysisGenerationByRegimeChart'),
        candidates,
        row => row.candidate,
        row => row.mean_score,
        row => row.candidate === summary.best_candidate ? '#0f766e' : '#64748b',
        value => num(value, 5),
        'candidate mean score'
      );

      const foldRows = run.fold_metrics || [];
      renderBarChart(
        document.getElementById('analysisCorrelationChart'),
        foldRows,
        row => `${{row.candidate}} ${{String(row.target).replace('kpx_group_', 'g')}} ${{row.fold_id}}`,
        row => row.official_score,
        row => row.candidate === summary.best_candidate ? '#0f766e' : '#64748b',
        value => num(value, 5),
        'fold official-style score'
      );

      const topFolds = [...foldRows]
        .sort((a, b) => Number(b.official_score || 0) - Number(a.official_score || 0))
        .slice(0, 24);
      document.getElementById('analysisPowerCurveChart').innerHTML = table(
        ['Candidate', 'Target', 'Fold', 'Score', 'MAE', 'Best Iter', 'Rows'],
        topFolds.map(row => [
          esc(row.candidate),
          esc(row.target),
          esc(row.fold_id),
          num(row.official_score, 5),
          num(row.mae, 1),
          num(row.best_iteration, 0),
          num(row.valid_rows, 0)
        ])
      );

      document.getElementById('analysisGroupRelationSummary').innerHTML = table(
        ['Candidate', 'Family', 'Feature Set', 'Objective', 'Clip / Weight', 'Mean Score', 'Robust', 'Mean MAE', 'Fold Std', 'G1 Source', 'G2 Source', 'G3 Source'],
        candidates.map(row => [
          esc(row.candidate),
          esc(row.family),
          esc(row.feature_family),
          esc(row.objective),
          esc(row.clip_policy ?? row.weight_kind ?? 'N/A'),
          num(row.mean_score, 5),
          num(row.fold_robust_score ?? row.robust_score, 5),
          num(row.mean_mae, 1),
          num(row.fold_score_std, 5),
          esc(row.g1_source ?? 'N/A'),
          esc(row.g2_source ?? 'N/A'),
          esc(row.g3_source ?? 'N/A')
        ])
      );

      const stoppedGateRows = run.stopped_power_gate || [];
      document.getElementById('analysisRegimeSummary').innerHTML = table(
        ['Candidate', 'Target', 'Fold', 'Train Rows', 'Valid Rows', 'Score', '1-nMAE', 'FiCR', 'MAE'],
        foldRows.map(row => [
          esc(row.candidate),
          esc(row.target),
          esc(row.fold_id),
          num(row.train_rows, 0),
          num(row.valid_rows, 0),
          num(row.official_score, 5),
          num(row.one_minus_nmae, 5),
          num(row.ficr, 5),
          num(row.mae, 1)
        ])
      ) + (stoppedGateRows.length ? (
        '<h2 style="padding:16px 0 6px">Stopped probability gate</h2>' +
        table(
          ['Family', 'Candidate', 'Status', 'Reason', 'Overall gain', 'Group 3 gain', 'ROC-AUC', 'Average Precision', 'Brier'],
          stoppedGateRows.map(row => [
            esc(row.family),
            esc(row.candidate ?? 'N/A'),
            esc(row.status),
            esc(row.reason),
            num(row.overall_gain, 6),
            num(row.group3_gain, 6),
            num(row.classifier_roc_auc, 5),
            num(row.classifier_average_precision, 5),
            num(row.classifier_brier, 5)
          ])
        )
      ) : '');
      renderMarkdownReport(run, 'analysisMarkdownReport');
    }}
    function renderGbdtClippingPolicyAudit(run) {{
      showRunView('analysis');
      const summary = run.summary || {{}};
      setAnalysisSectionText({{
        analysisChart1Title: '후보별 Best Clipping Score',
        analysisChart1Tip: '각 후보에서 capacity, capacity*1.005, capacity*1.01, empirical max 중 가장 좋은 policy의 target 평균 score입니다.',
        analysisChart2Title: 'Capacity 대비 개선폭',
        analysisChart2Tip: '각 후보의 best policy score에서 기존 capacity clipping score를 뺀 값입니다.',
        analysisChart3Title: '정책별 평균 Score',
        analysisChart3Tip: 'candidate-policy 조합별 target 평균 score입니다. 특정 후보에서만 좋은 정책인지 확인합니다.',
        analysisChart4Title: '상위 정책 상세',
        analysisChart4Tip: 'candidate-policy 조합별 score, robust score, MAE를 표로 확인합니다.',
        analysisTable1Title: '후보별 Clipping 요약',
        analysisTable1Tip: '후보별 best policy와 기존 capacity clipping 대비 개선폭입니다.',
        analysisTable2Title: 'Fold별 Clipping Metric',
        analysisTable2Tip: 'target/fold/policy별 official-style metric입니다.'
      }});
      document.getElementById('analysisChart4Legend').innerHTML = '';
      document.getElementById('analysisNotice').innerHTML = '이 화면은 gbdt_weighted_ensemble 업그레이드 Phase 4.5 결과입니다. Phase 4 후보의 raw OOF prediction을 재사용해 clipping 상한 정책만 바꿔 비교했습니다.';
      document.getElementById('analysisCards').innerHTML = (run.summary_cards || []).map(card => (
        `<div class="card"><div class="label">${{esc(card.label)}}</div><div class="value">${{cardValue(card)}}</div><div class="sub">${{esc(card.note || '')}}</div></div>`
      )).join('');

      const candidates = run.candidate_policy_summary || [];
      renderBarChart(
        document.getElementById('analysisRegimeDistributionChart'),
        candidates,
        row => row.candidate,
        row => row.best_score,
        row => row.candidate === summary.best_candidate ? '#0f766e' : '#2563eb',
        value => num(value, 5),
        'best clipping score by candidate'
      );

      renderBarChart(
        document.getElementById('analysisGenerationByRegimeChart'),
        candidates,
        row => row.candidate,
        row => row.delta_vs_capacity,
        row => Number(row.delta_vs_capacity || 0) >= 0 ? '#0f766e' : '#b42318',
        value => num(value, 6),
        'delta vs capacity clipping'
      );

      const policies = run.policy_summary || [];
      renderBarChart(
        document.getElementById('analysisCorrelationChart'),
        policies,
        row => `${{row.candidate}} ${{row.policy}}`,
        row => row.mean_score,
        row => row.policy === 'capacity' ? '#64748b' : '#2563eb',
        value => num(value, 5),
        'candidate policy mean score'
      );

      const topPolicies = [...policies]
        .sort((a, b) => Number(b.mean_score || 0) - Number(a.mean_score || 0))
        .slice(0, 30);
      document.getElementById('analysisPowerCurveChart').innerHTML = table(
        ['Candidate', 'Policy', 'Mean Score', 'Robust', 'Mean MAE', 'Fold Std'],
        topPolicies.map(row => [
          esc(row.candidate),
          esc(row.policy),
          num(row.mean_score, 5),
          num(row.fold_robust_score, 5),
          num(row.mean_mae, 1),
          num(row.fold_score_std, 5)
        ])
      );

      document.getElementById('analysisGroupRelationSummary').innerHTML = table(
        ['Candidate', 'Family', 'Feature Set', 'Best Policy', 'Best Score', 'Capacity Score', 'Delta', 'Best MAE', 'Best Robust'],
        candidates.map(row => [
          esc(row.candidate),
          esc(row.family),
          esc(row.feature_family),
          esc(row.best_policy),
          num(row.best_score, 5),
          num(row.capacity_score, 5),
          num(row.delta_vs_capacity, 6),
          num(row.best_mean_mae, 1),
          num(row.best_robust_score, 5)
        ])
      );

      const foldRows = run.fold_policy_metrics || [];
      document.getElementById('analysisRegimeSummary').innerHTML = table(
        ['Candidate', 'Target', 'Fold', 'Policy', 'Upper', 'Score', '1-nMAE', 'FiCR', 'MAE'],
        foldRows.slice(0, 400).map(row => [
          esc(row.candidate),
          esc(row.target),
          esc(row.fold_id),
          esc(row.policy),
          num(row.upper_bound, 1),
          num(row.official_score, 5),
          num(row.one_minus_nmae, 5),
          num(row.ficr, 5),
          num(row.mae, 1)
        ])
      );
      renderMarkdownReport(run, 'analysisMarkdownReport');
    }}
    function renderGbdtV3EnsembleDiagnostics(run) {{
      showRunView('analysis');
      const diagnostics = run.diagnostics || {{}};
      const conditions = diagnostics.condition_gate || [];
      const pool = diagnostics.pool_selection || [];
      document.getElementById('analysisNotice').innerHTML = esc(
        run.description || 'Frozen rolling OOF ensemble diagnostics.'
      );
      document.getElementById('analysisCards').innerHTML = (run.summary_cards || []).map(card => (
        `<div class="card"><div class="label">${{esc(card.label)}}</div><div class="value">${{esc(card.value)}}</div><div class="sub">${{esc(card.detail || '')}}</div></div>`
      )).join('');
      document.getElementById('analysisRegimeDistributionChart').innerHTML = table(
        ['Condition', 'Winner', 'Loser', 'Eligible', 'Reason'],
        conditions.slice(0, 200).map(row => [
          esc(row.condition), esc(row.winner), esc(row.loser), esc(row.eligible), esc(row.reason)
        ])
      );
      document.getElementById('analysisGenerationByRegimeChart').innerHTML = table(
        ['Candidate', 'Family', 'Selected', 'Reason'],
        pool.map(row => [esc(row.candidate), esc(row.family), esc(row.selected), esc(row.reason)])
      );
      document.getElementById('analysisCorrelationChart').innerHTML = '';
      document.getElementById('analysisPowerCurveChart').innerHTML = '';
      document.getElementById('analysisGroupRelationSummary').innerHTML = '';
      document.getElementById('analysisRegimeSummary').innerHTML = '';
      renderMarkdownReport(run, 'analysisMarkdownReport');
    }}
    function renderGbdtV4Phase4Confirmatory(run) {{
      showRunView('analysis');
      const candidates = run.candidates || [];
      const queue = run.submit_queue || [];
      setAnalysisSectionText({{
        analysisChart1Title: 'Full OOF Robust Delta',
        analysisChart1Tip: 'V3 ensemble에서 target 하나의 source만 교체한 뒤 해당 target robust score 변화입니다.',
        analysisChart2Title: 'LOFO Meta Robust Delta',
        analysisChart2Tip: '각 held-out temporal fold를 제외한 두 fold에서 source를 선택하고 고정 평가한 selection-bias guard입니다.',
        analysisChart3Title: '최근 Fold F3 Delta',
        analysisChart3Tip: '시간상 가장 최근 validation fold의 official-style score 변화입니다.',
        analysisChart4Title: 'Phase 4 Submit-ready Queue',
        analysisChart4Tip: 'Core gate, 단일 target/factor, hash 차이와 decision value를 모두 통과한 실제 제출 대기 run입니다.',
        analysisTable1Title: 'Confirmatory 후보 상세',
        analysisTable1Tip: 'source 교체, LOFO 안정성, 예측량 이동과 제출 판정을 함께 비교합니다.',
        analysisTable2Title: 'FiCR 경계 이동',
        analysisTable2Tip: '공식 평가 row에서 6%·8% 오차 경계 안팎으로 이동한 row 수입니다.'
      }});
      document.getElementById('analysisChart4Legend').innerHTML = '';
      document.getElementById('analysisNotice').innerHTML = 'Atomic 후보 성능이 아니라 V3 ensemble 내부의 한계 기여를 검증한 Phase 4 정보형 제출 화면입니다.';
      document.getElementById('analysisCards').innerHTML = [
        ['Evaluated', num(run.candidate_count, 0), 'single-target confirmations'],
        ['Submit-ready', num(run.submit_ready_count, 0), 'core/meta/hash gate PASS'],
        ['Hold', num(Number(run.candidate_count || 0) - Number(run.submit_ready_count || 0), 0), 'do not submit'],
        ['Next Run', esc(queue[0]?.run_id || 'N/A'), 'actual score pending']
      ].map(card => `<div class="card"><div class="label">${{card[0]}}</div><div class="value">${{card[1]}}</div><div class="sub">${{card[2]}}</div></div>`).join('');

      renderBarChart(
        document.getElementById('analysisRegimeDistributionChart'),
        candidates,
        row => String(row.target).replace('kpx_group_', 'g'),
        row => row.full_target_balanced_robust_delta,
        row => row.submit_readiness === 'READY' ? '#0f766e' : '#b42318',
        value => num(value, 6),
        'full OOF target robust delta'
      );
      renderBarChart(
        document.getElementById('analysisGenerationByRegimeChart'),
        candidates,
        row => String(row.target).replace('kpx_group_', 'g'),
        row => row.meta_target_balanced_robust_delta,
        row => row.submit_readiness === 'READY' ? '#0f766e' : '#b42318',
        value => num(value, 6),
        'LOFO meta robust delta'
      );
      renderBarChart(
        document.getElementById('analysisCorrelationChart'),
        candidates,
        row => String(row.target).replace('kpx_group_', 'g'),
        row => row.f3_delta,
        row => Number(row.f3_delta || 0) >= 0 ? '#0f766e' : '#b42318',
        value => num(value, 6),
        'latest fold delta'
      );

      document.getElementById('analysisPowerCurveChart').innerHTML = table(
        ['Priority', 'Run', 'Target', 'Question', 'Meta Delta', 'Status'],
        queue.map(row => [
          num(row.submission_priority, 0),
          esc(row.run_id),
          esc(row.target),
          esc(row.question),
          num(row.meta_target_balanced_robust_delta, 6),
          esc(row.submit_readiness)
        ])
      );
      document.getElementById('analysisGroupRelationSummary').innerHTML = table(
        ['Run', 'Target', 'Removed', 'Added', 'Full Δ', 'Meta Δ', '+Folds', 'F3 Δ', 'Target Move', 'Core', 'Submit'],
        candidates.map(row => [
          esc(row.run_id),
          esc(row.target),
          esc(row.removed_source),
          esc(row.added_source),
          num(row.full_target_balanced_robust_delta, 6),
          num(row.meta_target_balanced_robust_delta, 6),
          num(row.positive_heldout_temporal_folds, 0),
          num(row.f3_delta, 6),
          pct(row.test_target_total_movement),
          esc(row.core_gate),
          esc(row.submit_readiness)
        ])
      );
      document.getElementById('analysisRegimeSummary').innerHTML = table(
        ['Run', 'Official Rows', '→6%', 'Away 6%', '→8%', 'Away 8%', 'Prediction Corr'],
        candidates.map(row => {{
          const migration = row.ficr_class_migration || {{}};
          return [
            esc(row.run_id),
            num(migration.official_rows, 0),
            num(migration.to_within_6, 0),
            num(migration.away_from_within_6, 0),
            num(migration.to_within_8, 0),
            num(migration.away_from_within_8, 0),
            num(row.prediction_correlation, 6)
          ];
        }})
      );
      renderMarkdownReport(run, 'analysisMarkdownReport');
    }}
    function renderGbdtV4Phase5Gate(run) {{
      showRunView('analysis');
      const candidates = run.candidates || [];
      const thresholds = run.thresholds || {{}};
      setAnalysisSectionText({{
        analysisChart1Title: 'Actual-score 승격 기준',
        analysisChart1Tip: 'V4 계획서에서 동결한 방향 신호, champion 자격, 변경 제외 경계입니다.',
        analysisChart2Title: 'Phase 4 READY 실제 결과',
        analysisChart2Tip: '실제 제출 total과 V3 parent 대비 delta가 기록되어야 다음 weight search가 열립니다.',
        analysisChart3Title: '1-nMAE · FiCR 분해',
        analysisChart3Tip: '총점 변화가 어느 평가 항목에서 발생했는지 분리해 public 신호를 해석합니다.',
        analysisChart4Title: 'Phase 5 다음 동작',
        analysisChart4Tip: '현재 gate 상태에서 허용된 다음 작업만 표시합니다.',
        analysisTable1Title: '승격 판정 상세',
        analysisTable1Tip: 'Actual 점수와 core/meta gate를 함께 적용한 후보별 상태입니다.',
        analysisTable2Title: '생성 차단 상태',
        analysisTable2Tip: '실제 근거 없이 final submission이나 weights가 생성되지 않았는지 확인합니다.'
      }});
      document.getElementById('analysisChart4Legend').innerHTML = '';
      document.getElementById('analysisNotice').innerHTML = esc(run.description || 'Phase 5 actual-score promotion gate.');
      document.getElementById('analysisCards').innerHTML = [
        ['Phase 5', esc(run.phase5_status), 'actual + meta gate'],
        ['Weight Search', run.active_ensemble_weight_search ? 'OPEN' : 'CLOSED', 'constrained search permission'],
        ['Composition', esc(run.composition_check_status), 'same-parent additivity check'],
        ['Final Submit', run.final_submission_path ? 'CREATED' : 'NOT CREATED', 'guarded output']
      ].map(card => `<div class="card"><div class="label">${{card[0]}}</div><div class="value">${{card[1]}}</div><div class="sub">${{card[2]}}</div></div>`).join('');

      document.getElementById('analysisRegimeDistributionChart').innerHTML = table(
        ['Gate', 'Actual total Δ', 'Action'],
        [
          ['Direction signal', num(thresholds.direction_signal, 4), 'open constrained search after core PASS'],
          ['Champion eligible', num(thresholds.champion_eligible, 4), 'allow V4 champion evaluation after core PASS'],
          ['Reject change', num(thresholds.reject_change, 4), 'exclude source change']
        ]
      );
      document.getElementById('analysisGenerationByRegimeChart').innerHTML = table(
        ['Run', 'Submission', 'Actual Total', 'Actual Δ', 'Status'],
        candidates.map(row => [
          esc(row.run_id),
          esc(row.submission_id),
          row.actual_total_score == null ? '대기' : num(row.actual_total_score, 10),
          row.actual_total_delta == null ? '대기' : num(row.actual_total_delta, 10),
          esc(row.actual_status)
        ])
      );
      document.getElementById('analysisCorrelationChart').innerHTML = table(
        ['Run', '1-nMAE', '1-nMAE Δ', 'FiCR', 'FiCR Δ'],
        candidates.map(row => [
          esc(row.run_id),
          row.actual_one_minus_nmae == null ? '대기' : num(row.actual_one_minus_nmae, 10),
          row.actual_one_minus_nmae_delta == null ? '대기' : num(row.actual_one_minus_nmae_delta, 10),
          row.actual_ficr == null ? '대기' : num(row.actual_ficr, 10),
          row.actual_ficr_delta == null ? '대기' : num(row.actual_ficr_delta, 10)
        ])
      );
      document.getElementById('analysisPowerCurveChart').innerHTML = table(
        ['Current status', 'Allowed next action'],
        [[esc(run.phase5_status), esc(run.next_action)]]
      );
      document.getElementById('analysisGroupRelationSummary').innerHTML = table(
        ['Run', 'Target', 'Factor', 'Core', 'Actual decision', 'Weight search', 'Champion'],
        candidates.map(row => [
          esc(row.run_id),
          esc(row.target),
          esc(row.changed_factor),
          esc(row.core_gate),
          esc(row.actual_status),
          row.weight_search_allowed ? 'OPEN' : 'CLOSED',
          row.champion_eligible ? 'ELIGIBLE' : 'NO'
        ])
      );
      const artifacts = run.artifacts || {{}};
      document.getElementById('analysisRegimeSummary').innerHTML = table(
        ['Artifact', 'Value'],
        [
          ['Registry', esc(artifacts.registry_path)],
          ['Weight path', esc(artifacts.weight_path || 'not created')],
          ['Submission path', esc(artifacts.submission_path || 'not created')],
          ['Final submission', esc(run.final_submission_path || 'not created')]
        ]
      );
      renderMarkdownReport(run, 'analysisMarkdownReport');
    }}
    function renderGbdtV4CoreCloseout(run) {{
      showRunView('analysis');
      const candidates = run.candidate_decisions || [];
      const thresholds = run.thresholds || {{}};
      setAnalysisSectionText({{
        analysisChart1Title: 'V4 Core 종료 결정',
        analysisChart1Tip: '고정된 실제 제출 승격 기준과 최종 core 상태를 함께 표시합니다.',
        analysisChart2Title: 'Champion · 확인 실험 비교',
        analysisChart2Tip: '유지된 V3 champion과 최고 V4 확인 실험의 실제 총점 및 delta를 비교합니다.',
        analysisChart3Title: '승격 기준 대비 Actual Delta',
        analysisChart3Tip: '확인 실험의 실제 점수 변화가 방향 신호와 champion 기준에 도달했는지 확인합니다.',
        analysisChart4Title: '종료 후 허용 상태',
        analysisChart4Tip: '승격 후보가 없을 때 composition, weights, prediction 및 제출 파일이 생성되지 않았는지 보여줍니다.',
        analysisTable1Title: 'Core 종료 근거',
        analysisTable1Tip: '후보별 실제 판정과 search 권한을 고정된 의사결정 기록으로 확인합니다.',
        analysisTable2Title: '최종 Artifact 상태',
        analysisTable2Tip: '추천 V3 산출물과 생성하지 않은 V4 산출물을 명시적으로 구분합니다.'
      }});
      document.getElementById('analysisChart4Legend').innerHTML = '';
      document.getElementById('analysisNotice').innerHTML = esc(run.description || 'GBDT V4 core terminal decision.');
      document.getElementById('analysisCards').innerHTML = [
        ['Core', esc(run.core_status), 'terminal state'],
        ['Promotion', esc(run.promotion_decision), esc(run.recommended_run_id)],
        ['Composition', esc(run.composition_check_status), 'no promoted component'],
        ['V4 Prediction', esc(run.v4_prediction_status), 'guarded output']
      ].map(card => `<div class="card"><div class="label">${{card[0]}}</div><div class="value">${{card[1]}}</div><div class="sub">${{card[2]}}</div></div>`).join('');

      document.getElementById('analysisRegimeDistributionChart').innerHTML = table(
        ['Decision', 'Value', 'Meaning'],
        [
          ['Core status', esc(run.core_status), 'V4 core 종료 완료'],
          ['Promotion', esc(run.promotion_decision), '기존 V3 champion 유지'],
          ['Recommended run', esc(run.recommended_run_id), num(run.recommended_actual_total_score, 10)]
        ]
      );
      document.getElementById('analysisGenerationByRegimeChart').innerHTML = table(
        ['Run', 'Actual Total', 'V3 대비 Δ', 'Decision'],
        [
          [esc(run.recommended_run_id), num(run.recommended_actual_total_score, 10), num(0, 10), 'RETAINED'],
          [esc(run.best_confirmatory_run_id), num(run.best_confirmatory_actual_total_score, 10), num(run.best_confirmatory_actual_total_delta, 10), 'NOT PROMOTED']
        ]
      );
      document.getElementById('analysisCorrelationChart').innerHTML = table(
        ['Measure', 'Value'],
        [
          ['Actual delta', num(run.best_confirmatory_actual_total_delta, 10)],
          ['Direction signal', num(thresholds.direction_signal, 10)],
          ['Champion threshold', num(thresholds.champion_eligible, 10)]
        ]
      );
      document.getElementById('analysisPowerCurveChart').innerHTML = table(
        ['Output', 'Status', 'Reason'],
        [
          ['Composition', esc(run.composition_check_status), esc(run.composition_check_reason)],
          ['V4 prediction', esc(run.v4_prediction_status), esc(run.v4_prediction_reason)],
          ['Next research', 'DEFERRED', esc(run.next_research)]
        ]
      );
      document.getElementById('analysisGroupRelationSummary').innerHTML = table(
        ['Run', 'Target', 'Factor', 'Actual total', 'Actual Δ', 'Status', 'Weight search'],
        candidates.map(row => [
          esc(row.run_id),
          esc(row.target),
          esc(row.changed_factor),
          num(row.actual_total_score, 10),
          num(row.actual_total_delta, 10),
          esc(row.actual_status),
          row.weight_search_allowed ? 'OPEN' : 'CLOSED'
        ])
      );
      const artifacts = run.artifacts || {{}};
      document.getElementById('analysisRegimeSummary').innerHTML = table(
        ['Artifact', 'Value'],
        [
          ['Recommended submission', esc(artifacts.recommended_submission_path)],
          ['V4 weights', esc(run.weight_path || 'not created by gate')],
          ['V4 submission', esc(run.final_submission_path || 'not created by gate')],
          ['Phase 5 gate', esc(artifacts.phase5_gate_path)]
        ]
      );
      renderMarkdownReport(run, 'analysisMarkdownReport');
    }}
    function renderGbdtMonthlyResidualDiagnosticsV4(run) {{
      showRunView('analysis');
      const quality = run.data_quality || {{}};
      const context = run.context_audit || {{}};
      const findings = run.verified_findings || {{}};
      const yearly = findings.yearly_peak_consensus || [];
      const calendar = findings.calendar_peak_consensus || [];
      const anchorDrivers = findings.anchor_peak_drivers || [];
      const corePeaks = run.core_peak_detail || [];
      const artifacts = run.artifacts || {{}};
      const artifactLink = path => path
        ? `<a href="../${{esc(path)}}" target="_blank" rel="noopener">${{esc(path)}}</a>`
        : 'N/A';

      setAnalysisSectionText({{
        analysisChart1Title: '연도별 Peak Month Consensus',
        analysisChart1Tip: '각 target·연도에서 MAE가 가장 높은 YYYY-MM을 run 단위로 집계합니다. 행 수가 아니라 호환 run 수가 분모입니다.',
        analysisChart2Title: 'V3 전체 YYYY-MM Validation MAE',
        analysisChart2Tip: 'V3 anchor의 월별 validation MAE를 연도를 보존해 표시합니다. 서로 다른 연도의 같은 달을 합치지 않습니다.',
        analysisChart3Title: 'V3 Peak Month 제외 민감도',
        analysisChart3Tip: '연도별 peak 월의 원 MAE와 상위 5개 고오차 일자·stopped proxy 제외 후 MAE를 비교합니다.',
        analysisChart4Title: 'Family 잔차 상관과 중복 Cluster',
        analysisChart4Tip: 'target별 family pair 잔차 상관과 0.995 이상 near-duplicate cluster 수를 함께 봅니다. 높은 상관의 run을 독립 증거로 과대계상하지 않습니다.',
        analysisTable1Title: 'Core 4 Peak Driver 비교',
        analysisTable1Tip: 'V3 ensemble과 CatBoost·LightGBM·XGBoost 핵심 후보의 연도별 peak, 상위 5일 기여, 발전량 구성/구간 내부 효과를 비교합니다.',
        analysisTable2Title: '상위 오류 일자와 상세 Artifact',
        analysisTable2Tip: 'Core 4의 target별 상위 오류 일자와 전체 60개 run 상세 CSV 경로입니다.'
      }});
      document.getElementById('analysisChart4Legend').innerHTML = '';
      const yearlySummary = yearly.map(row => `${{row.target}} ${{row.scope_value}}→${{row.peak_year_month}}`).join(' · ');
      document.getElementById('analysisNotice').innerHTML =
        `${{esc(run.description || '')}}<br><strong>검증된 연도별 peak:</strong> ${{esc(yearlySummary)}}`;
      document.getElementById('analysisCards').innerHTML = [
        ['Compatible Runs', num(quality.compatible_run_count, 0), `${{num(quality.pooled_source_rows, 0)}} pooled rows`],
        ['Canonical OOF', num(quality.canonical_oof_rows, 0), `${{esc(quality.status)}} · excluded ${{num(quality.excluded_run_count, 0)}}`],
        ['Stopped Context', (context.stopped || {{}}).available ? 'READY' : 'UNAVAILABLE', `${{num((context.stopped || {{}}).matched_rows, 0)}} matched`],
        ['Weather Context', (context.weather || {{}}).available ? 'READY' : 'UNAVAILABLE', `${{num((context.weather || {{}}).missing_scada_rows, 0)}} missing SCADA rows`]
      ].map(card => `<div class="card"><div class="label">${{card[0]}}</div><div class="value">${{card[1]}}</div><div class="sub">${{card[2]}}</div></div>`).join('');

      renderBarChart(
        document.getElementById('analysisRegimeDistributionChart'),
        yearly,
        row => `${{row.target.replace('kpx_group_', 'G')}} ${{row.scope_value}} · ${{row.peak_year_month}}`,
        row => row.share,
        row => colors[row.target] || colors.total,
        value => pct(value, 0),
        'yearly peak month consensus share'
      );

      const monthMap = new Map();
      (run.anchor_year_month || []).forEach(row => {{
        if (!monthMap.has(row.year_month)) monthMap.set(row.year_month, {{year_month: row.year_month}});
        monthMap.get(row.year_month)[row.target] = row.mae;
      }});
      const anchorMonthly = Array.from(monthMap.values()).sort((a, b) => String(a.year_month).localeCompare(String(b.year_month)));
      renderLineChart(
        document.getElementById('analysisGenerationByRegimeChart'),
        anchorMonthly,
        'year_month',
        targets.map(target => ({{key: target, color: colors[target]}})),
        'V3 validation MAE by YYYY-MM'
      );
      document.getElementById('analysisGenerationByRegimeChart').innerHTML +=
        '<div class="legend"><span style="--c:#0f766e">G1 MAE</span><span style="--c:#2563eb">G2 MAE</span><span style="--c:#b45309">G3 MAE</span></div>';

      const sensitivityRows = anchorDrivers.map(row => ({{
        label: `${{row.target.replace('kpx_group_', 'G')}} ${{row.year_month}}`,
        raw_mae: row.mae,
        excluding_top5: row.mae_excluding_top5_days,
        excluding_stopped: row.mae_excluding_stopped
      }}));
      renderLineChart(
        document.getElementById('analysisCorrelationChart'),
        sensitivityRows,
        'label',
        [
          {{key: 'raw_mae', color: '#0f172a'}},
          {{key: 'excluding_top5', color: '#dc2626', dash: '5 4'}},
          {{key: 'excluding_stopped', color: '#2563eb', dash: '2 3'}}
        ],
        'peak month MAE sensitivity'
      );
      document.getElementById('analysisCorrelationChart').innerHTML +=
        '<div class="legend"><span style="--c:#0f172a">Raw MAE</span><span style="--c:#dc2626">상위 5일 제외</span><span style="--c:#2563eb">Stopped 제외</span></div>';

      const correlationRows = (run.family_correlation || [])
        .slice()
        .sort((a, b) => Number(a.median_correlation) - Number(b.median_correlation))
        .slice(0, 12)
        .map(row => [
          esc(row.target.replace('kpx_group_', 'G')),
          esc(row.family_pair),
          num(row.median_correlation, 4),
          num(row.pair_count, 0),
          'family pair'
        ]);
      const clusterCounts = {{}};
      (run.cluster_representatives || []).forEach(row => {{
        clusterCounts[row.target] = (clusterCounts[row.target] || 0) + 1;
      }});
      targets.forEach(target => correlationRows.push([
        esc(target.replace('kpx_group_', 'G')),
        '0.995 cluster representatives',
        '-',
        num(clusterCounts[target] || 0, 0),
        'near-duplicate audit'
      ]));
      document.getElementById('analysisPowerCurveChart').innerHTML = table(
        ['Target', 'Family pair / audit', 'Median corr', 'Count', 'Type'],
        correlationRows
      );

      document.getElementById('analysisGroupRelationSummary').innerHTML = table(
        ['Run', 'Target', 'Peak', 'MAE', 'Top 5 days', 'Composition', 'Within-bin'],
        corePeaks.map(row => {{
          const observed = Number(row.observed_mae_delta);
          const compositionShare = Number.isFinite(observed) && Math.abs(observed) > 1e-12
            ? Number(row.composition_effect) / observed
            : null;
          const withinShare = Number.isFinite(observed) && Math.abs(observed) > 1e-12
            ? Number(row.within_bin_effect) / observed
            : null;
          return [
            esc(row.run_id),
            esc(row.target),
            esc(row.year_month),
            num(row.mae, 1),
            pct(row.top5_day_error_contribution, 1),
            pct(compositionShare, 1),
            pct(withinShare, 1)
          ];
        }})
      );

      const detailRows = (run.core_top_days || [])
        .slice()
        .sort((a, b) => Number(b.daily_abs_error) - Number(a.daily_abs_error))
        .slice(0, 15)
        .map(row => [
          esc(`${{row.run_id}} · ${{row.target}}`),
          esc(row.date),
          `${{num(row.daily_abs_error, 1)}} kWh abs error`
        ]);
      Object.entries(artifacts).filter(([name]) => name.endsWith('_path')).forEach(([name, path]) => {{
        detailRows.push(['Artifact', esc(name), artifactLink(path)]);
      }});
      document.getElementById('analysisRegimeSummary').innerHTML = table(
        ['Run / Type', 'Date / Artifact', 'Value / Path'],
        detailRows
      );
      renderMarkdownReport(run, 'analysisMarkdownReport');
    }}
    function renderGbdtV5Phase02Review(run) {{
      showRunView('analysis');
      setAnalysisSectionText({{
        analysisChart1Title: 'Official vs all-row peak',
        analysisChart1Tip: '일반 MAE peak와 official-row NMAE peak를 같은 연도·그룹에서 비교합니다. YYYY-MM을 보존합니다.',
        analysisChart2Title: 'Directional boundary / cap recovery',
        analysisChart2Tip: '3% capacity cap에서 oracle FiCR gain 중 cross-fitted cheap policy가 회수한 비율입니다.',
        analysisChart3Title: 'Detector operating points',
        analysisChart3Tip: 'Forward held-out block의 최소 AUC입니다. high-wind proxy는 탐지 진단만 통과했으며 correction 후보 승격을 뜻하지 않습니다.',
        analysisChart4Title: 'FiCR migration',
        analysisChart4Tip: '3% oracle cap에서 0→3, 0→4, 3→4로 이동 가능한 행 수입니다. 실제 deployable gain이 아닌 상한 진단입니다.',
        analysisTable1Title: 'Cheap vs oracle / conditional diversity',
        analysisTable1Tip: 'Cheap policy의 oracle 회수율과 near-8 구간에서 family residual/class divergence를 함께 봅니다.',
        analysisTable2Title: 'Public lineage / dual benchmark',
        analysisTable2Tip: 'Revision 3 actual delta, CLOSED_BY_ACTUAL 범위, public 독립 lineage 수와 재개 조건을 보여줍니다.'
      }});
      document.getElementById('analysisChart4Legend').innerHTML = '<span style="--c:#2563eb">0→3</span><span style="--c:#0f766e">0→4</span><span style="--c:#b45309">3→4</span>';
      const quality = run.data_quality || {{}};
      const gates = run.phase_gates || [];
      const phase2 = gates.find(row => row.phase === 'Phase 2') || {{}};
      document.getElementById('analysisNotice').innerHTML = `Phase 0~2 완료. Official-only 재계산은 raw OOF ${{num(quality.compatible_raw_oof_run_count, 0)}}/${{num(quality.discovered_run_count, 0)}}개를 사용했습니다. ${{esc(phase2.note || '')}} Public 결과는 독립 lineage 부족으로 warning-only이며 Phase 3 forecast 학습은 시작하지 않았습니다.`;
      const cards = [
        {{label: 'Phase 상태', value: run.status, note: 'strict hypothesis freeze'}},
        {{label: 'Official OOF', value: quality.canonical_oof_rows, note: `${{num(quality.compatible_raw_oof_run_count, 0)}} compatible runs`}},
        {{label: 'Phase 3 허용', value: (run.run_budget || {{}}).phase3_authorized_training_runs, note: 'complex_allowed + cheap_only'}},
        {{label: 'Public effective', value: (run.public_alignment || {{}}).effective_independent_count, note: `${{(run.public_alignment || {{}}).raw_scored_count || 0}} scored submissions`}},
        {{label: 'Forecast 학습', value: (run.run_budget || {{}}).forecast_model_training_runs, note: 'Phase 0~2'}},
      ];
      document.getElementById('analysisCards').innerHTML = cards.map(card => (
        `<div class="card"><div class="label">${{esc(card.label)}}</div><div class="value">${{esc(card.value)}}</div><div class="sub">${{esc(card.note || '')}}</div></div>`
      )).join('');

      renderBarChart(
        document.getElementById('analysisRegimeDistributionChart'),
        run.official_vs_all_peaks || [],
        row => `${{groupShort(row.target)}} ${{row.year}} ${{row.all_row_peak}}→${{row.official_peak}}`,
        row => row.official_nmae,
        row => row.all_row_peak === row.official_peak ? '#0f766e' : '#b45309',
        value => pct(value, 1),
        'Official NMAE at official peak month'
      );
      renderBarChart(
        document.getElementById('analysisGenerationByRegimeChart'),
        run.cap_recovery || [],
        row => groupShort(row.target),
        row => row.capture_ratio,
        row => Number(row.capture_ratio) >= 0.8 ? '#0f766e' : '#b42318',
        value => pct(value, 1),
        'Cross-fitted cheap policy / oracle gain at 3% cap'
      );
      renderBarChart(
        document.getElementById('analysisCorrelationChart'),
        run.detector_operating_points || [],
        row => row.branch,
        row => row.min_auc,
        row => String(row.status).includes('strong_pass') ? '#0f766e' : (row.status === 'exploratory_only' ? '#b45309' : '#64748b'),
        value => num(value, 3),
        'Minimum forward held-out ROC-AUC'
      );
      document.getElementById('analysisPowerCurveChart').innerHTML = table(
        ['Group', 'Cap', '0→3 rows', '0→4 rows', '3→4 rows', 'Oracle FiCR Δ'],
        (run.ficr_migration || []).map(row => [
          esc(row.target), pct(row.cap, 0), num(row.zero_to_three_rows, 0), num(row.zero_to_four_rows, 0),
          num(row.three_to_four_rows, 0), num(row.oracle_ficr_delta, 5)
        ])
      );

      const diversity = Object.fromEntries((run.conditional_diversity || []).map(row => [row.target, row]));
      document.getElementById('analysisGroupRelationSummary').innerHTML = table(
        ['Group', 'Oracle', 'Best cheap', 'Capture', 'All corr', 'Near-8 corr', 'Near-8 class disagree'],
        (run.cheap_policy_bounds || []).map(row => {{
          const peer = diversity[row.target] || {{}};
          return [
            esc(row.target), num(row.oracle_gain, 5), num(Math.max(row.constant_gain || 0, row.linear_gain || 0), 5), pct(row.cheap_capture, 1),
            num(peer.all_official_min_residual_corr, 3), num(peer.near_8_min_residual_corr, 3), pct(peer.near_8_max_weighted_class_disagreement, 1)
          ];
        }})
      );

      const publicRows = (run.revision3_actual_deltas || []).map(row => [
        esc(row.run_id), esc(row.target), num(row.total_delta, 7), num(row.one_minus_nmae_delta, 7), num(row.ficr_delta, 7), esc(row.decision)
      ]);
      const closureRows = (run.actual_closures || []).map(row => [
        esc(row.hypothesis_id), esc(row.status), esc(row.scope), '', '', esc(`Reopen: ${{row.reopening_rule}}`)
      ]);
      const benchmark = (run.dual_benchmark || {{}}).team_leaderboard_benchmark || {{}};
      publicRows.push(['Team benchmark', esc(benchmark.run_id), num(benchmark.public_total_score, 10), '', '', esc(benchmark.status)]);
      publicRows.push(['Effective lineages', num((run.public_alignment || {{}}).effective_independent_count, 0), '', '', '', esc((run.public_alignment || {{}}).public_usage)]);
      Object.entries(run.artifacts || {{}}).forEach(([name, path]) => {{
        publicRows.push(['Artifact', esc(name), artifactLink(path), '', '', '']);
      }});
      document.getElementById('analysisRegimeSummary').innerHTML = table(
        ['Run / hypothesis', 'Target / status', 'Total Δ / scope', '1-nMAE Δ', 'FiCR Δ', 'Decision / reopening rule'],
        [...publicRows, ...closureRows]
      );
      renderMarkdownReport(run, 'analysisMarkdownReport');
    }}
    function renderGbdtV51Phase2BReview(run) {{
      showRunView('analysis');
      setAnalysisSectionText({{
        analysisChart1Title: 'Official peak catalog',
        analysisChart1Tip: 'Target·연도별 nMAE 최대, FiCR 최소, total-score 최소 월을 YYYY-MM 단위로 분리합니다.',
        analysisChart2Title: 'Candidate vs controls',
        analysisChart2Tip: 'Forward outer validation에서 high-wind candidate와 global constant, 동일 예산 random control의 official score delta를 비교합니다.',
        analysisChart3Title: 'Action cohort guard',
        analysisChart3Tip: 'Score-primary와 별도 FiCR-secondary 월에서 candidate가 만든 최악 official score delta입니다.',
        analysisChart4Title: 'Source artifacts',
        analysisChart4Tip: 'V5.1 freeze와 집계 CSV, 한국어 보고서의 재현 가능한 원본 경로입니다.',
        analysisTable1Title: 'Peak actionability',
        analysisTable1Tip: '공식 평가 row와 actual mass가 충분한 action cohort의 bias, high-wind overlap, family winner를 표시합니다.',
        analysisTable2Title: 'High-wind reopening decision',
        analysisTable2Tip: '두 forward fold의 방향·materiality·migration·global-control 우위·action cohort guard를 합친 최종 판정입니다.'
      }});
      document.getElementById('analysisChart4Legend').innerHTML = '';
      const disagreement = run.official_metric_disagreement || {{}};
      const gateCounts = run.gate_counts || {{}};
      const budget = run.run_budget || {{}};
      const summary = run.high_wind_actionability || [];
      document.getElementById('analysisNotice').innerHTML = `V5.1 Phase 2B는 공식 score/FiCR peak를 재정렬하고 high-wind detector correction을 forward-nested OOF에서 검증했습니다. Phase 3 허가 slot은 ${{num(run.phase3_authorized_slots, 0)}}개이며 신규 제출 파일은 생성하지 않았습니다.`;
      document.getElementById('analysisCards').innerHTML = [
        ['공식 지표 Peak 불일치', num(disagreement.cells_with_different_peak_months, 0), `${{num(disagreement.target_year_cells, 0)}} target-year cells`],
        ['High-wind Gate', `${{num(gateCounts.open_for_phase3 || 0, 0)}} OPEN`, `${{num(gateCounts.diagnostic_only || 0, 0)}} diagnostic only`],
        ['Phase 3 Slot', num(run.phase3_authorized_slots, 0), 'maximum 3 target slots'],
        ['Forecast 학습', num(budget.forecast_training_runs, 0), 'Phase 2B analysis only'],
        ['Parent V5 Freeze', String(run.parent_v5_freeze_sha256 || '').slice(0, 12), 'SHA256 unchanged']
      ].map(card => `<div class="card"><div class="label">${{esc(card[0])}}</div><div class="value">${{esc(card[1])}}</div><div class="sub">${{esc(card[2])}}</div></div>`).join('');

      renderBarChart(
        document.getElementById('analysisRegimeDistributionChart'),
        run.official_peak_catalog || [],
        row => `${{groupShort(row.target)}} ${{row.year_month}} ${{String(row.criterion).replace('_peak', '')}}`,
        row => row.official_score,
        row => row.criterion === 'score_peak' ? '#b42318' : (row.criterion === 'ficr_peak' ? '#b45309' : '#2563eb'),
        value => num(value, 5),
        'Official total score at each independently selected peak'
      );
      renderBarChart(
        document.getElementById('analysisGenerationByRegimeChart'),
        (run.nested_policy_evidence || []).filter(row => row.evaluation_kind !== 'no_correction'),
        row => `${{groupShort(row.target)}} ${{row.valid_block}} ${{row.evaluation_kind}}`,
        row => row.official_score_gain,
        row => row.evaluation_kind === 'candidate' ? '#2563eb' : (row.evaluation_kind === 'global_constant' ? '#0f766e' : '#94a3b8'),
        value => num(value, 6),
        'Forward held-out official score delta'
      );
      renderBarChart(
        document.getElementById('analysisCorrelationChart'),
        summary,
        row => groupShort(row.target),
        row => row.worst_action_cohort_score_gain,
        row => Number(row.worst_action_cohort_score_gain) >= -0.002 ? '#0f766e' : '#b42318',
        value => num(value, 6),
        'Worst action-cohort score delta; guard = -0.002'
      );

      const artifactLinkV51 = path => {{
        const value = String(path || '');
        const href = value.startsWith('../') ? value.slice(3) : `analysis_runs/${{value}}`;
        return `<a href="${{esc(href)}}" target="_blank" rel="noopener">${{esc(value)}}</a>`;
      }};
      document.getElementById('analysisPowerCurveChart').innerHTML = table(
        ['Artifact', 'Path'],
        (run.artifacts || []).map((path, index) => [`Source ${{index + 1}}`, artifactLinkV51(path)])
      );
      document.getElementById('analysisGroupRelationSummary').innerHTML = table(
        ['Group', 'YYYY-MM', 'Role', 'Rows', 'Year mass', 'Bias', 'High-wind loss', 'Family winner', 'Class disagree'],
        (run.peak_actionability || []).map(row => [
          esc(groupShort(row.target)), esc(row.year_month), esc(row.role), num(row.official_rows, 0),
          pct(row.target_year_mass_share, 1), pct(row.capacity_normalized_bias, 1),
          pct(row.high_wind_ficr_loss_share, 1), esc(row.family_winner), pct(row.family_class_disagreement, 1)
        ])
      );
      document.getElementById('analysisRegimeSummary').innerHTML = table(
        ['Group', 'Detector', 'Directions', 'Mean score Δ', 'Mean FiCR Δ', 'Worst fold', 'Global 대비', 'Action guard', 'Status'],
        summary.map(row => [
          esc(groupShort(row.target)), esc(row.prior_detector_status), esc(row.fold_directions),
          num(row.mean_score_gain, 6), num(row.mean_ficr_gain, 6), num(row.worst_score_gain, 6),
          num(row.control_score_advantage, 6), num(row.worst_action_cohort_score_gain, 6), esc(row.status)
        ])
      );
      renderMarkdownReport(run, 'analysisMarkdownReport');
    }}
    function renderGbdtV7SourceQuality(run) {{
      showRunView('analysis');
      const coverage = run.raw_coverage || [];
      const sourceAvailability = run.source_availability_summary || [];
      const evaluationCoverage = run.evaluation_coverage || [];
      const readiness = run.consensus_readiness || {{}};
      const sources = run.fallback_usability || [];
      setAnalysisSectionText({{
        analysisChart1Title: 'Fallback source eligibility',
        analysisChart1Tip: 'Fallback usable과 independent consensus ready를 분리해 표시합니다.',
        analysisChart2Title: 'Raw missing/degraded coverage',
        analysisChart2Tip: 'Teacher-blind Phase 0A source state와 route coverage입니다.',
        analysisChart3Title: 'F2/F3 confirmatory samples',
        analysisChart3Tip: 'Natural missingness 승격에 사용할 수 있는 forward confirmatory 표본입니다.',
        analysisChart4Title: 'Submission provenance',
        analysisChart4Tip: '외부데이터 provenance와 promotion gate가 모두 통과하기 전에는 제출이 차단됩니다.',
        analysisTable1Title: 'Source selection',
        analysisTable1Tip: 'Fallback usability와 consensus eligibility는 서로 다른 계약입니다.',
        analysisTable2Title: 'Target route evidence',
        analysisTable2Tip: 'Target별 missing route 상태와 F2/F3 표본을 확인합니다.'
      }});
      document.getElementById('analysisChart4Legend').innerHTML = '';
      document.getElementById('analysisNotice').innerHTML =
        'V7 Phase 0는 actual을 보지 않고 source contract를 동결한 뒤, 별도 Phase 0B에서 자연 결측 표본만 평가했습니다.';
      const readyCount = Object.values(readiness).filter(row => row?.state === 'READY').length;
      document.getElementById('analysisCards').innerHTML = [
        ['Fallback usable', sources.filter(row => row.eligible_for_fallback === true).length, 'source entries'],
        ['Consensus ready', readyCount, `${{Object.keys(readiness).length}} targets`],
        ['Route cells', coverage.length, 'target × missing route'],
        ['Submission', run.submission?.eligible ? 'ELIGIBLE' : 'BLOCKED', run.submission?.reason || 'provenance gate']
      ].map(card => `<div class="card"><div class="label">${{esc(card[0])}}</div><div class="value">${{esc(card[1])}}</div><div class="sub">${{esc(card[2])}}</div></div>`).join('');
      document.getElementById('analysisRegimeDistributionChart').innerHTML = table(
        ['Source', 'Fallback usable', 'Consensus ready'],
        sources.map(row => [esc(row.source_id), esc(row.eligible_for_fallback), esc(row.eligible_for_consensus)])
      );
      document.getElementById('analysisGenerationByRegimeChart').innerHTML = table(
        ['Target', 'Source', 'Split', 'Raw state', 'Rows'],
        sourceAvailability.map(row => [esc(row.target), esc(row.source), esc(row.split), esc(row.source_state), num(row.row_count, 0)])
      );
      document.getElementById('analysisCorrelationChart').innerHTML = table(
        ['Target', 'Route', 'Fold', 'Month', 'Official rows', 'Days', 'Actual mass'],
        evaluationCoverage.map(row => [esc(row.target), esc(row.route), esc(row.fold), esc(row.year_month), num(row.official_rows, 0), num(row.distinct_days, 0), num(row.actual_mass, 2)])
      );
      document.getElementById('analysisPowerCurveChart').innerHTML = table(
        ['Manifest', 'Submission'],
        [[esc(run.provenance?.manifest_path), esc(run.submission?.reason)] ]
      );
      document.getElementById('analysisGroupRelationSummary').innerHTML = table(
        ['Source', 'Fallback', 'Consensus'],
        sources.map(row => [esc(row.source_id), esc(row.eligible_for_fallback), esc(row.eligible_for_consensus)])
      );
      document.getElementById('analysisRegimeSummary').innerHTML = table(
        ['Target', 'Route', 'Status', 'F2', 'F3'],
        coverage.map(row => [esc(row.target), esc(row.route), esc(row.status), num(row.F2?.rows, 0), num(row.F3?.rows, 0)])
      );
      renderMarkdownReport(run, 'analysisMarkdownReport');
    }}
    function renderGbdtV7SourceExperts(run) {{
      showRunView('analysis');
      const roles = run.role_metrics || [];
      const budget = run.model_fit_budget || {{}};
      setAnalysisSectionText({{
        analysisChart1Title: 'Role scope', analysisChart1Tip: 'Source-pure LightGBM role별 target scope입니다.',
        analysisChart2Title: 'Descriptive metrics', analysisChart2Tip: '전체 성능은 descriptive이며 route-specific 성능이 fallback 판정의 primary입니다.',
        analysisChart3Title: 'Route-specific metrics', analysisChart3Tip: '해당 source가 필요한 slice의 지표입니다.',
        analysisChart4Title: 'Exact fit budget', analysisChart4Tip: 'Artifact run, outer-fold fit, final refit 수를 분리합니다.',
        analysisTable1Title: 'Expert roles', analysisTable1Tip: 'Full ensemble과 single-family prediction을 직접 blend하지 않습니다.',
        analysisTable2Title: 'Feature lineage', analysisTable2Tip: 'Role-target-feature source lineage의 재현 계약입니다.'
      }});
      document.getElementById('analysisChart4Legend').innerHTML = '';
      document.getElementById('analysisNotice').innerHTML = 'V7 Phase 1 source expert는 기존 ensemble의 LightGBM slot만 대체할 수 있습니다.';
      document.getElementById('analysisCards').innerHTML = [
        ['Roles', roles.length, 'source experts'],
        ['Artifact runs', budget.artifact_runs_total ?? budget.planned_fits ?? 0, 'exact budget'],
        ['Outer fits', budget.outer_fold_fits ?? budget.executed_fits ?? 0, 'rolling folds'],
        ['Submission', run.submission?.eligible ? 'ELIGIBLE' : 'BLOCKED', run.submission?.reason || 'provenance gate']
      ].map(card => `<div class="card"><div class="label">${{esc(card[0])}}</div><div class="value">${{esc(card[1])}}</div><div class="sub">${{esc(card[2])}}</div></div>`).join('');
      const roleRows = roles.map(row => [esc(row.role), esc((row.target_scope || []).join(', ')), esc(row.family || 'lightgbm'), esc(row.objective || '')]);
      document.getElementById('analysisRegimeDistributionChart').innerHTML = table(['Role', 'Targets', 'Family', 'Objective'], roleRows);
      document.getElementById('analysisGenerationByRegimeChart').innerHTML = table(
        ['Role', 'Descriptive official metrics', 'Fold training metrics'],
        roles.map(row => [
          esc(row.role),
          esc(JSON.stringify(row.descriptive_metrics || {{}})),
          esc(JSON.stringify(row.training_metrics || []))
        ])
      );
      document.getElementById('analysisCorrelationChart').innerHTML = table(['Role', 'Route-specific'], roles.map(row => [esc(row.role), esc(JSON.stringify(row.route_specific_metrics || {{}}))]));
      document.getElementById('analysisPowerCurveChart').innerHTML = table(['Budget field', 'Value'], Object.entries(budget).map(([key, value]) => [esc(key), num(value, 0)]));
      document.getElementById('analysisGroupRelationSummary').innerHTML = table(['Role', 'Targets'], roles.map(row => [esc(row.role), esc((row.target_scope || []).join(', '))]));
      document.getElementById('analysisRegimeSummary').innerHTML = table(['Role', 'Status'], roles.map(row => [esc(row.role), esc(row.state || 'READY')]));
      renderMarkdownReport(run, 'analysisMarkdownReport');
    }}
    function renderGbdtV7RoutingDecision(run) {{
      showRunView('analysis');
      const natural = run.natural_evidence || [];
      const synthetic = run.synthetic_evidence || [];
      const arbitration = run.arbitration_audit || [];
      const pooled = run.pooled_delta || [];
      const coverageShift = run.coverage_shift || [];
      const selectedPolicies = run.selected_policies || [];
      const guards = run.promotion_guards || [];
      setAnalysisSectionText({{
        analysisChart1Title: 'Natural fallback evidence', analysisChart1Tip: '자연 결측과 synthetic stress는 별도 evidence로 유지합니다.',
        analysisChart2Title: 'Synthetic outage stress', analysisChart2Tip: 'Masked V3 baseline 대비 fallback 안전성 진단입니다.',
        analysisChart3Title: 'Arbitration no-op audit', analysisChart3Tip: 'Independent consensus 부족·low confidence·small gap 이유를 표시합니다.',
        analysisChart4Title: 'Forward-nested selection', analysisChart4Tip: 'F1→F2, F1+F2→F3 선택 계약과 pooled delta입니다.',
        analysisTable1Title: 'Promotion guards', analysisTable1Tip: 'Worst target, hard cohort, volume, coverage, cap, simplex guard입니다.',
        analysisTable2Title: 'Final decision', analysisTable2Tip: 'RETAIN_V3, SAFETY_ONLY 또는 local-only promotion 상태입니다.'
      }});
      document.getElementById('analysisChart4Legend').innerHTML = '';
      document.getElementById('analysisNotice').innerHTML = `V7 routing 최종 결정: <strong>${{esc(run.final_decision)}}</strong>. 제출은 provenance와 promotion gate가 모두 통과할 때만 열립니다.`;
      document.getElementById('analysisCards').innerHTML = [
        ['Decision', run.final_decision || 'RETAIN_V3', 'forward-nested result'],
        ['Natural', natural[0]?.status || 'N/A', `${{natural.length}} rows`],
        ['Synthetic', synthetic[0]?.status || 'N/A', `${{synthetic.length}} rows`],
        ['Submission', run.submission?.eligible ? 'ELIGIBLE' : 'BLOCKED', run.submission?.reason || 'provenance gate']
      ].map(card => `<div class="card"><div class="label">${{esc(card[0])}}</div><div class="value">${{esc(card[1])}}</div><div class="sub">${{esc(card[2])}}</div></div>`).join('');
      document.getElementById('analysisRegimeDistributionChart').innerHTML = table(['Target', 'Route', 'Status', 'F2 rows', 'F3 rows'], natural.map(row => [esc(row.target), esc(row.route), esc(row.status), num(row.F2_rows, 0), num(row.F3_rows, 0)]));
      document.getElementById('analysisGenerationByRegimeChart').innerHTML = table(['Target', 'Fold', 'Source', 'Status', 'Score Δ', 'FiCR Δ'], synthetic.map(row => [esc(row.target), esc(row.fold_id), esc(row.masked_source), esc(row.status), num(row.official_delta, 6), num(row.ficr_delta, 6)]));
      document.getElementById('analysisCorrelationChart').innerHTML = table(['Target', 'Status', 'Reason', 'Applied'], arbitration.map(row => [esc(row.target), esc(row.status), esc(row.no_op_reason), esc(row.arbitration_applied)]));
      document.getElementById('analysisPowerCurveChart').innerHTML = table(
        ['Evidence', 'Path', 'Value'],
        [
          ...Object.entries(run.forward_selection || {{}}).map(([key, value]) => ['selection contract', key, Array.isArray(value) ? value.join(', ') : value]),
          ...selectedPolicies.map(row => ['selected policy', row.path, row.selected_policy]),
          ...pooled.map(row => ['pooled delta', row.path, JSON.stringify(row.value)])
        ].map(row => row.map(esc))
      );
      document.getElementById('analysisGroupRelationSummary').innerHTML = table(
        ['Guard type', 'Path', 'Value'],
        [
          ...guards.map(row => ['promotion guard', row.path, JSON.stringify(row.value)]),
          ...coverageShift.map(row => ['coverage shift', row.path, JSON.stringify(row.value)])
        ].map(row => row.map(esc))
      );
      document.getElementById('analysisRegimeSummary').innerHTML = table(
        ['Final decision', 'Selected policies', 'Submission', 'Manifest'],
        [[esc(run.final_decision), esc(selectedPolicies.map(row => row.selected_policy).join(', ') || 'N/A'), esc(run.submission?.reason), esc(run.provenance?.manifest_path)]]
      );
      renderMarkdownReport(run, 'analysisMarkdownReport');
    }}
    function renderGbdtV91CompositionRepair(run) {{
      showRunView('analysis');
      const composition = run.composition_metrics || [];
      const pooled = composition.filter(row => row.scope_type === 'pooled_confirmatory');
      const targetFold = run.target_fold_metrics || [];
      const migration = run.ficr_migration || [];
      const conditions = (run.condition_slices || []).filter(row => row.support_state === 'SUPPORTED');
      const sensitivity = run.sensitivity_metrics || [];
      const axes = run.decision_axes || {{}};
      setAnalysisSectionText({{
        analysisChart1Title: 'P0–P3 pooled F2+F3 delta',
        analysisChart1Tip: '저장된 동일 OOF 행을 이용한 zero-fit composition 결과입니다.',
        analysisChart2Title: 'Target × Fold delta',
        analysisChart2Tip: 'C5/C6 효과의 fold별 부호 불안정성을 숨기지 않습니다.',
        analysisChart3Title: 'G2 2023-12 FiCR migration',
        analysisChart3Tip: 'C6 MOS가 아니라 C5 interaction에 대한 actual-weighted 이동입니다.',
        analysisChart4Title: 'Inference-safe condition slices',
        analysisChart4Tip: '조건 slice는 descriptive이며 routing에는 사용하지 않습니다.',
        analysisTable1Title: 'Three-axis V9.2 decision',
        analysisTable1Tip: 'Interaction, MOS, G2 repair를 독립적으로 표시합니다.',
        analysisTable2Title: 'S1 G3 MOS-off sensitivity',
        analysisTable2Tip: 'Primary P0–P3 selection에 참여하지 않는 post-hoc sensitivity입니다.'
      }});
      document.getElementById('analysisNotice').innerHTML =
        'V9.1은 forecast/model fit 0회입니다. C6-minus-C5는 F3에만 존재하며 모든 결과는 exploratory-only입니다.';
      document.getElementById('analysisCards').innerHTML = [
        ['Lifecycle', run.terminal_state || 'not run', 'exploratory only'],
        ['Selected', run.selected_primary_candidate || 'none', 'primary frozen catalog'],
        ['Operational', run.operational_state || 'not run', 'zero-fit budget'],
        ['Provenance', run.provenance_state || 'not run', 'submission blocked']
      ].map(card => `<div class="card"><div class="label">${{esc(card[0])}}</div><div class="value">${{esc(card[1])}}</div><div class="sub">${{esc(card[2])}}</div></div>`).join('');
      renderBarChart(
        document.getElementById('analysisRegimeDistributionChart'),
        pooled,
        row => row.candidate_id,
        row => Number(row.official_score_delta),
        row => row.candidate_id === run.selected_primary_candidate ? '#0f766e' : '#2563eb',
        value => num(value, 6),
        'Official score delta vs P0'
      );
      document.getElementById('analysisGenerationByRegimeChart').innerHTML = table(
        ['Candidate', 'Target/Fold', 'Total Δ', 'FiCR Δ', '1-nMAE Δ'],
        targetFold.map(row => [
          esc(row.candidate_id), esc(row.scope_value), num(row.official_score_delta, 6),
          num(row.official_ficr_delta, 6), num(row.official_one_minus_nmae_delta, 6)
        ])
      );
      document.getElementById('analysisCorrelationChart').innerHTML = table(
        ['Migration', 'Rows', 'Actual mass', 'FiCR contribution'],
        migration.map(row => [
          esc(row.migration), num(row.row_count, 0), num(row.actual_generation_sum, 2),
          num(row.ficr_delta_contribution, 6)
        ])
      );
      document.getElementById('analysisPowerCurveChart').innerHTML = table(
        ['Condition', 'Value', 'Rows', 'Mass share', 'Total Δ', 'FiCR Δ'],
        conditions.slice(0, 20).map(row => [
          esc(row.condition_name), esc(row.condition_value), num(row.row_count, 0),
          pct(row.actual_mass_fraction, 1), num(row.official_score_delta, 6),
          num(row.official_ficr_delta, 6)
        ])
      );
      document.getElementById('analysisGroupRelationSummary').innerHTML = table(
        ['Axis', 'State'],
        [
          ['Interaction', axes.interaction_transfer_state || 'not run'],
          ['MOS', axes.mos_transfer_state || 'not run'],
          ['G2 repair', axes.g2_repair_state || 'not run'],
          ['Recommendation', axes.v92_transfer_recommendation || 'not run']
        ].map(row => [esc(row[0]), esc(row[1])])
      );
      document.getElementById('analysisRegimeSummary').innerHTML = table(
        ['Candidate', 'Baseline', 'Scope', 'Total Δ', 'FiCR Δ', 'Selection eligible'],
        sensitivity.filter(row => row.scope_type === 'all' || row.scope_value === 'kpx_group_3:F3').map(row => [
          esc(row.candidate_id), esc(row.comparison_baseline), esc(row.scope_value),
          num(row.official_score_delta, 6), num(row.official_ficr_delta, 6),
          esc(row.selection_eligible)
        ])
      );
      renderMarkdownReport(run, 'analysisMarkdownReport');
    }}
    function renderGbdtV9Lifecycle(run) {{
      showRunView('analysis');
      const status = run.lifecycle_status || 'NOT_RUN';
      const terminal = run.terminal_state || 'not run';
      const surface = run.surface_decision || {{status: 'not run'}};
      const freshness = run.freshness || {{}};
      const recordTable = (rows, preferredKeys) => {{
        if (!rows.length) return '<div class="sub">not run</div>';
        const present = new Set(rows.flatMap(row => Object.keys(row || {{}})));
        const keys = [
          ...preferredKeys.filter(key => present.has(key)),
          ...[...present].filter(key => !preferredKeys.includes(key)).sort()
        ].slice(0, 12);
        return table(
          keys.map(key => key.replaceAll('_', ' ')),
          rows.map(row => keys.map(key => {{
            const value = row?.[key];
            return esc(value && typeof value === 'object' ? JSON.stringify(value) : (value ?? ''));
          }}))
        );
      }};
      const statusRows = Object.entries(run.artifact_status || {{}}).map(([artifact, value]) => ({{artifact, status: value}}));
      const countRows = Object.entries(run.run_fit_counts || {{}}).map(([name, value]) => ({{
        name,
        executed: value?.executed ?? 'not run',
        maximum: value?.maximum ?? 'not run',
        source: value?.source ?? 'not run'
      }}));
      const executionBounds = run.actual_execution_lower_bounds || {{}};
      const lowerBoundRows = ['generation_outer_fits', 'mos_auxiliary_prepromotion_fits']
        .filter(name => executionBounds[name])
        .map(name => ({{name, ...executionBounds[name]}}));
      const surfaceChartRows = Object.entries(surface.target_deltas || {{}})
        .map(([name, value]) => ({{name, value: Number(value)}}));
      const standaloneChartRows = (run.standalone_metrics || [])
        .filter(row => String(row.target) === 'ALL')
        .map(row => ({{
          name: `${{row.stage}} ALL`,
          value: Number(row.official_score_delta)
        }}));
      const portfolioChartRows = (run.portfolio_metrics || [])
        .filter(row => ['FOLD', 'POOLED', 'TARGET'].includes(String(row.scope)))
        .map(row => ({{
          name: `${{row.scope}} · ${{row.name}}`,
          value: Number(row.official_score_delta)
        }}));
      const hardCohortChartRows = (run.portfolio_metrics || [])
        .filter(row => String(row.scope) === 'HARD_COHORT')
        .map(row => ({{
          name: String(row.name),
          value: Number(row.official_score_delta)
        }}));
      const deltaColor = row => Number(row.value) >= 0 ? '#0f766e' : '#b91c1c';
      const deltaLabel = value => `${{value >= 0 ? '+' : ''}}${{Number(value).toFixed(6)}}`;
      setAnalysisSectionText({{
        analysisChart1Title: 'C1 vs C0 target score delta',
        analysisChart1Tip: 'F1 official-only surface의 target별 total score 변화입니다. G3 하락 때문에 C0 native surface를 유지했습니다.',
        analysisChart2Title: 'C5 standalone score delta',
        analysisChart2Tip: 'Full-interaction LightGBM의 F2, F3, pooled 전체 official score 변화입니다.',
        analysisChart3Title: 'C6 fixed-slot portfolio delta',
        analysisChart3Tip: 'V3 LightGBM slot을 C6 full-MOS로 교체했을 때 fold, pooled, target별 변화입니다.',
        analysisChart4Title: 'C6 hard-cohort guard delta',
        analysisChart4Tip: '사전 동결된 hard cohort별 official score 변화입니다. 음수 bar는 promotion guard 악화를 뜻합니다.',
        analysisTable1Title: 'Candidate access stage',
        analysisTable1Tip: 'F1 is discovery, F2 is first validation, and only the frozen pooled F1+F2 selection may open F3.',
        analysisTable2Title: 'Budget evidence',
        analysisTable2Tip: 'Retained reproducibility is separate from audited actual-execution lower bounds; frozen maxima are 8 / 72 / 12.'
      }});
      document.getElementById('analysisChart4Legend').innerHTML =
        '<span style="color:#0f766e">■ 개선</span> · <span style="color:#b91c1c">■ 악화</span>';
      document.getElementById('analysisNotice').innerHTML =
        `<strong>GBDT V9 Feature-Level Multi-NWP Fusion</strong> — ` +
        `Lifecycle status: <strong>${{esc(status)}}</strong>. ` +
        `Terminal state: <strong>${{esc(terminal)}}</strong>. ` +
        `Latest tracked summary: ${{esc(freshness.latest_source_updated_at_utc || 'not run')}}.`;
      document.getElementById('analysisCards').innerHTML = [
        ['Lifecycle status', status, 'artifact-driven'],
        ['Training surface', surface.status || 'not run', surface.selected_run_id || 'not run'],
        ['Standalone rows', (run.standalone_metrics || []).length || 'not run', 'tracked summary rows'],
        ['Portfolio rows', (run.portfolio_metrics || []).length || 'not run', 'tracked summary rows'],
        ['Terminal state', terminal, 'signed closeout + derived report'],
        ['Freshness', freshness.latest_source_updated_at_utc || 'not run', `${{freshness.available_source_count || 0}}/${{freshness.expected_source_count || 0}} sources`]
      ].map(card => `<div class="card"><div class="label">${{esc(card[0])}}</div><div class="value">${{esc(card[1])}}</div><div class="sub">${{esc(card[2])}}</div></div>`).join('');
      renderBarChart(document.getElementById('analysisRegimeDistributionChart'),
        surfaceChartRows, row => row.name, row => row.value, deltaColor, deltaLabel,
        'C1 vs C0 target score delta');
      renderBarChart(document.getElementById('analysisGenerationByRegimeChart'),
        standaloneChartRows, row => row.name, row => row.value, deltaColor, deltaLabel,
        'C5 standalone score delta');
      renderBarChart(document.getElementById('analysisCorrelationChart'),
        portfolioChartRows, row => row.name, row => row.value, deltaColor, deltaLabel,
        'C6 fixed-slot portfolio delta');
      renderBarChart(document.getElementById('analysisPowerCurveChart'),
        hardCohortChartRows, row => row.name, row => row.value, deltaColor, deltaLabel,
        'C6 hard-cohort guard delta');
      document.getElementById('analysisGroupRelationSummary').innerHTML = recordTable(
        run.candidate_access || [],
        ['run_id', 'f1_access', 'f2_access', 'f3_access', 'visible_through']
      );
      document.getElementById('analysisRegimeSummary').innerHTML =
        recordTable(countRows, ['name', 'executed', 'maximum', 'source']) +
        '<h2 style="padding:16px 0 6px">Actual execution lower bounds</h2>' +
        `<div class="sub">Budget status: ${{esc(run.budget_status || 'not run')}}. ` +
        `Partial attempts excluded: ${{esc(executionBounds.partial_attempts_excluded ?? 'not run')}}. ` +
        'All audited execution counts are lower bounds.</div>' +
        recordTable(lowerBoundRows, ['name', 'executed_lower_bound', 'maximum', 'retained_completed', 'discarded_completed_lower_bound', 'overrun_lower_bound', 'over_budget']) +
        '<h2 style="padding:16px 0 6px">Freshness and caveats</h2>' +
        recordTable(statusRows, ['artifact', 'status']) +
        '<ul>' + (run.caveats || []).map(item => `<li>${{esc(item)}}</li>`).join('') + '</ul>';
      renderMarkdownReport(run, 'analysisMarkdownReport');
    }}
    function renderG3VersionA(run) {{
      showRunView('analysis');
      const replay = run.replay_metrics || [];
      const attribution = (run.source_attribution || []).length
        ? run.source_attribution
        : (run.source_scope || []);
      const packages = run.package_controls || [];
      const forward = run.forward_selection || [];
      const family = run.family_transfer || [];
      const composition = run.fixed_slot_composition || [];
      const confirmation = run.confirmation_metrics || [];
      const finalEvidence = [
        ...composition.map(row => ({{stage: 'A4 composition', ...row}})),
        ...confirmation.map(row => ({{stage: 'A5 confirmation', ...row}}))
      ];
      const progress = run.artifact_progress || {{available: 0, expected: 0}};
      const status = run.lifecycle_status || 'PLANNED';
      const recordTable = (rows, preferredKeys) => {{
        if (!rows.length) {{
          return `<div class="sub">${{esc(status)}} — result artifact not available yet</div>`;
        }}
        const present = new Set(rows.flatMap(row => Object.keys(row || {{}})));
        const keys = [
          ...preferredKeys.filter(key => present.has(key)),
          ...[...present].filter(key => !preferredKeys.includes(key)).sort()
        ].slice(0, 10);
        const cells = rows.map(row => keys.map(key => {{
          const value = row?.[key];
          return esc(value && typeof value === 'object' ? JSON.stringify(value) : (value ?? ''));
        }}));
        return table(keys.map(key => key.replaceAll('_', ' ')), cells);
      }};

      setAnalysisSectionText({{
        analysisChart1Title: 'G3 Version A replay',
        analysisChart1Tip: 'LGB/Cat/XGB native replay의 EXACT_REPLAY 또는 COMPATIBILITY_REPLAY 상태를 확인합니다.',
        analysisChart2Title: 'source attribution',
        analysisChart2Tip: 'GEFS mean/spread, KMA-safe, ECMWF det/ENFO/thermo 원자 block의 동일-key delta입니다.',
        analysisChart3Title: 'package controls',
        analysisChart3Tip: 'Common external, DET+ENFO, full package와 forward-selected interaction을 atomic evidence와 분리합니다.',
        analysisChart4Title: 'forward-selection',
        analysisChart4Tip: 'F1→F2, pooled F1+F2→F3, full OOF→FINAL 선택 history와 schema를 표시합니다.',
        analysisTable1Title: 'family transfer',
        analysisTable1Tip: 'LGB survivor를 CatBoost/XGBoost frozen incumbent에 이전한 component·slot evidence입니다.',
        analysisTable2Title: 'fixed-slot composition',
        analysisTable2Tip: 'LGB-only, Cat-only, forward-nested Cat+LGB와 조건부 weight search의 frozen-slot 결과입니다.'
      }});
      document.getElementById('analysisChart4Legend').innerHTML = '';
      document.getElementById('analysisNotice').innerHTML =
        `G3 Version A status: <strong>${{esc(status)}}</strong>. ` +
        `Source-backed artifacts ${{num(progress.available, 0)}}/${{num(progress.expected, 0)}}. ` +
        `Final decision: ${{esc(run.final_decision || 'pending')}}. ` +
        `information submission: ${{esc(run.submission?.reason || 'final gate pending')}}.`;
      document.getElementById('analysisCards').innerHTML = [
        ['Lifecycle', status, run.final_decision || 'artifact-driven scaffold'],
        ['Replay', replay.length, 'native family checks'],
        ['Atomic attribution', attribution.length, 'source blocks'],
        ['Package controls', packages.length, 'predefined interactions'],
        ['Forward selections', forward.length, 'history-only decisions'],
        ['A5 confirmation', confirmation.length, run.final_decision || 'pending'],
        ['information submission', run.submission?.eligible ? 'AUTHORIZED' : 'BLOCKED', run.submission?.reason || 'final gate']
      ].map(card => `<div class="card"><div class="label">${{esc(card[0])}}</div><div class="value">${{esc(card[1])}}</div><div class="sub">${{esc(card[2])}}</div></div>`).join('');

      document.getElementById('analysisRegimeDistributionChart').innerHTML = recordTable(
        replay,
        ['family', 'run_id', 'replay_status', 'prediction_correlation', 'official_score_abs_delta', 'volume_shift_abs']
      );
      document.getElementById('analysisGenerationByRegimeChart').innerHTML = recordTable(
        attribution,
        ['run_id', 'source_block', 'blocks', 'official_score_delta', 'ficr_delta', 'f2_score_delta', 'f3_score_delta', 'gate']
      );
      document.getElementById('analysisCorrelationChart').innerHTML = recordTable(
        packages,
        ['run_id', 'candidate_kind', 'blocks', 'official_score_delta', 'ficr_delta', 'gate']
      );
      document.getElementById('analysisPowerCurveChart').innerHTML = recordTable(
        forward,
        ['evaluation_fold', 'selection_folds', 'selected_block', 'schema_hash', 'official_score_delta', 'ficr_delta']
      );
      document.getElementById('analysisGroupRelationSummary').innerHTML = recordTable(
        family,
        ['family', 'run_id', 'survivor_role', 'replay_status', 'component_delta', 'fixed_slot_delta', 'gate']
      );
      document.getElementById('analysisRegimeSummary').innerHTML = recordTable(
        finalEvidence,
        ['stage', 'composition', 'candidate_id', 'run_id', 'portfolio_score_delta', 'portfolio_ficr_delta', 'portfolio_one_minus_nmae_delta', 'g3_score_delta', 'f2_portfolio_score_delta', 'f3_portfolio_score_delta', 'bootstrap_score_positive_rate', 'gate']
      );
      renderMarkdownReport(run, 'analysisMarkdownReport');
    }}
    function renderGbdtV6Phase4A(run) {{
      showRunView('analysis');
      const decisions = run.decisions || [];
      const summary = run.summary || {{}};
      setAnalysisSectionText({{
        analysisChart1Title: 'External detector mean ROC-AUC',
        analysisChart1Tip: '동일 label·fold에서 V5 feature + ECMWF detector의 held-out 평균 AUC입니다.',
        analysisChart2Title: 'Paired Capture Delta',
        analysisChart2Tip: '상위 10% correction budget에서 external detector와 base detector의 actual-weighted FiCR loss capture 차이입니다.',
        analysisChart3Title: 'Bootstrap lower bound',
        analysisChart3Tip: '동일 held-out 날짜를 1,000회 block bootstrap한 paired capture delta의 95% 하한입니다.',
        analysisChart4Title: 'Phase 4A branch gate',
        analysisChart4Tip: 'AUC, PR lift, fold별 capture, paired uncertainty를 모두 적용한 동결 판정입니다.',
        analysisTable1Title: 'Paired detector 상세',
        analysisTable1Tip: 'ENFO/deterministic × over/under cap2 네 branch의 핵심 지표입니다.',
        analysisTable2Title: 'Bootstrap 95% CI',
        analysisTable2Tip: '유효 반복 수와 평균·하한·상한을 확인합니다.'
      }});
      document.getElementById('analysisChart4Legend').innerHTML = '';
      document.getElementById('analysisNotice').innerHTML = 'G3 FiCR 회복 가능 실패를 외부 ECMWF feature로 안정적으로 탐지할 수 있는지 paired forward OOF로 검증한 V6 Phase 4A 결과입니다.';
      document.getElementById('analysisCards').innerHTML = [
        ['Branches', num(summary.branch_count, 0), 'frozen detector pairs'],
        ['Strong pass', num(summary.strong_pass_count, 0), 'all operational gates'],
        ['Phase 5', esc(summary.phase5_status), 'conditional composition permission'],
        ['Submission', summary.submission_authorized ? 'OPEN' : 'BLOCKED', 'external provenance gate']
      ].map(card => `<div class="card"><div class="label">${{card[0]}}</div><div class="value">${{card[1]}}</div><div class="sub">${{card[2]}}</div></div>`).join('');

      renderBarChart(
        document.getElementById('analysisRegimeDistributionChart'),
        decisions,
        row => row.branch_id,
        row => row.external_mean_roc_auc,
        row => row.decision === 'STRONG_PASS' ? '#0f766e' : '#b42318',
        value => num(value, 4),
        'external detector mean ROC-AUC'
      );
      renderBarChart(
        document.getElementById('analysisGenerationByRegimeChart'),
        decisions,
        row => row.branch_id,
        row => row.mean_capture_delta,
        row => Number(row.mean_capture_delta || 0) > 0 ? '#0f766e' : '#b42318',
        value => num(value, 4),
        'Paired Capture Delta'
      );
      renderBarChart(
        document.getElementById('analysisCorrelationChart'),
        decisions,
        row => row.branch_id,
        row => row.paired_bootstrap?.lower_95,
        row => Number(row.paired_bootstrap?.lower_95 || 0) > 0 ? '#0f766e' : '#b42318',
        value => num(value, 4),
        'paired bootstrap 95% lower bound'
      );
      document.getElementById('analysisPowerCurveChart').innerHTML = table(
        ['Branch', 'Source', 'Direction', 'Cap', 'Decision', 'Phase 5'],
        decisions.map(row => [
          esc(row.branch_id), esc(row.source_id), esc(row.direction), pct(row.cap_fraction, 0),
          esc(row.decision), row.decision === 'STRONG_PASS' ? 'OPEN' : 'CLOSED'
        ])
      );
      document.getElementById('analysisGroupRelationSummary').innerHTML = table(
        ['Branch', 'Ext AUC', 'Base AUC', 'Δ AUC', 'F2 Δ capture', 'F3 Δ capture', 'Rows', 'Decision'],
        decisions.map(row => [
          esc(row.branch_id), num(row.external_mean_roc_auc, 4), num(row.base_mean_roc_auc, 4),
          num(row.mean_auc_delta, 4), num(row.capture_delta_by_fold?.['G3-F2'], 4),
          num(row.capture_delta_by_fold?.['G3-F3'], 4), num(row.eligible_oof_rows, 0), esc(row.decision)
        ])
      );
      document.getElementById('analysisRegimeSummary').innerHTML = table(
        ['Branch', 'Valid draws', 'Mean Δ', 'Lower 95%', 'Upper 95%', 'External min PR lift'],
        decisions.map(row => [
          esc(row.branch_id), num(row.paired_bootstrap?.valid_repetitions, 0),
          num(row.paired_bootstrap?.mean_delta, 4), num(row.paired_bootstrap?.lower_95, 4),
          num(row.paired_bootstrap?.upper_95, 4), num(row.external_min_pr_auc_lift, 3)
        ])
      );
      renderMarkdownReport(run, 'analysisMarkdownReport');
    }}
    function renderGbdtV6CoreCloseout(run) {{
      showRunView('analysis');
      const counts = run.survivor_counts || {{}};
      const actual = run.recommended_actual || {{}};
      const context = run.dashboard_context || {{}};
      const teamBenchmark = context.team_benchmark || {{}};
      const analysisLinks = context.analysis_links || {{}};
      const hypotheses = Array.isArray(run.v7_handoff_hypotheses)
        ? run.v7_handoff_hypotheses.slice(0, 3)
        : [];
      const displayText = (value, fallback = 'N/A') =>
        value === null || value === undefined || value === '' ? fallback : String(value);
      const coreDecision = run.core_status && run.promotion_decision
        ? `${{displayText(run.core_status)}} / ${{displayText(run.promotion_decision)}}`
        : 'COMPLETE / RETAIN_V3';
      const provenanceStatus = displayText(run.provenance_status, 'BLOCKED');
      const predictionStatus = displayText(run.v6_prediction_status, 'NOT_CREATED');
      const provenanceBadge = provenanceStatus.startsWith('BLOCKED')
        ? 'BLOCKED'
        : provenanceStatus;
      const submitBadge = predictionStatus.startsWith('NOT_CREATED')
        ? 'NOT_CREATED'
        : predictionStatus;

      setAnalysisSectionText({{
        analysisChart1Title: 'Phase 0~6 timeline',
        analysisChart1Tip: 'Phase 0~4A는 실행 완료 상태이며 Phase 5~6은 gate에 의해 열리지 않은 상태입니다.',
        analysisChart2Title: 'V3 actual score',
        analysisChart2Tip: '최종 추천 anchor의 실제 제출 total, 1-nMAE, FiCR입니다.',
        analysisChart3Title: 'Team benchmark context',
        analysisChart3Tip: 'Team benchmark는 승격 gate가 아닌 context-only metadata입니다.',
        analysisChart4Title: 'V7 handoff hypotheses',
        analysisChart4Tip: 'V6 closeout이 허용한 세 가지 후속 검증 가설만 표시합니다.',
        analysisTable1Title: 'Phase 2~4A analysis links',
        analysisTable1Tip: '후보별 상세 evidence는 기존 analysis run에서 확인하며 closeout에 중복하지 않습니다.',
        analysisTable2Title: 'V6 final artifact state',
        analysisTable2Tip: 'Gate에 따라 생성하지 않은 prediction, submission, weights를 명시합니다.'
      }});
      document.getElementById('analysisChart4Legend').innerHTML = '';
      document.getElementById('analysisNotice').innerHTML =
        `GBDT V6 core closeout: <strong>${{esc(coreDecision)}}</strong>. ` +
        `Phase 5와 V6 제출은 strong external regime과 provenance gate에 의해 열리지 않았습니다.`;

      const cards = [
        {{label: 'Core', value: coreDecision, note: 'terminal decision'}},
        {{label: 'Recommendation', value: displayText(run.recommended_run_id), note: 'retained V3 anchor'}},
        {{label: 'Phase 2 direct', value: num(counts.phase2_direct, 0), note: 'promotion survivors'}},
        {{label: 'Phase 4A strong pass', value: num(counts.phase4a_strong, 0), note: 'detector branches'}},
        {{label: 'Phase 5', value: displayText(run.phase5_status), note: 'composition gate'}},
        {{label: 'Provenance / V6 submit', value: `${{provenanceBadge}} / ${{submitBadge}}`, note: 'submission eligibility'}}
      ];
      document.getElementById('analysisCards').innerHTML = cards.map(card =>
        `<div class="card"><div class="label">${{esc(card.label)}}</div><div class="value">${{esc(card.value)}}</div><div class="sub">${{esc(card.note)}}</div></div>`
      ).join('');

      const timeline = [
        {{phase: '0', status: `${{displayText(run.core_status)}} / ${{provenanceStatus}}`, evidence: 'local analysis complete; submission provenance blocked'}},
        {{phase: '1', status: 'COMPLETE', evidence: 'integration and control parity complete'}},
        {{phase: '2', status: 'CLOSED', evidence: `${{num(counts.phase2_direct, 0)}} direct promotion survivors`}},
        {{phase: '3A', status: 'COMPLETE', evidence: `${{num(counts.phase3a_conditional, 0)}} conditional-only survivors`}},
        {{phase: '4A', status: 'CLOSED', evidence: `${{num(counts.phase4a_strong, 0)}} strong detector passes`}},
        {{phase: '5', status: displayText(run.phase5_status), evidence: 'not opened by gate'}},
        {{phase: '6', status: displayText(run.phase6_status), evidence: 'no survivor and provenance blocked'}}
      ];
      document.getElementById('analysisRegimeDistributionChart').innerHTML = table(
        ['Phase', 'Status', 'Evidence'],
        timeline.map(row => [esc(row.phase), esc(row.status), esc(row.evidence)])
      );

      document.getElementById('analysisGenerationByRegimeChart').innerHTML = table(
        ['Recommended run', 'Total', '1-nMAE', 'FiCR'],
        [[
          esc(displayText(run.recommended_run_id)),
          num(actual.total, 10),
          num(actual.one_minus_nmae, 10),
          num(actual.ficr, 10)
        ]]
      );

      const benchmarkRun = displayText(teamBenchmark.run_id, 'artifact unavailable');
      const benchmarkDetail = teamBenchmark.public_total === null || teamBenchmark.public_total === undefined
        ? 'artifact unavailable — prediction diversity and exact score evidence cannot be verified'
        : `metadata public total ${{num(teamBenchmark.public_total, 10)}}; artifact unavailable`;
      document.getElementById('analysisCorrelationChart').innerHTML = table(
        ['Benchmark', 'Role', 'Artifact context'],
        [[
          esc(benchmarkRun),
          '<span class="context-badge">context-only</span>',
          esc(benchmarkDetail)
        ]]
      );

      document.getElementById('analysisPowerCurveChart').innerHTML = table(
        ['#', 'V7 handoff hypothesis'],
        hypotheses.map((hypothesis, index) => [num(index + 1, 0), esc(hypothesis)])
      );

      function safeAnalysisHref(value, fallback) {{
        const raw = displayText(value, fallback);
        const basename = raw
          .replace(/^\\.\\.\\/reports\\/analysis_runs\\//, '')
          .replace(/^reports\\/analysis_runs\\//, '')
          .replace(/^analysis_runs\\//, '');
        return /^[A-Za-z0-9._-]+\\.json$/.test(basename)
          ? `analysis_runs/${{basename}}`
          : null;
      }}
      const sourceLinks = [
        {{phase: 'Phase 2', path: analysisLinks.phase2, fallback: 'gbdt_v6_phase2_review.json'}},
        {{phase: 'Phase 3A', path: analysisLinks.phase3a, fallback: 'gbdt_v6_phase3a_review.json'}},
        {{phase: 'Phase 4A', path: analysisLinks.phase4a, fallback: 'gbdt_v6_phase4a_review.json'}}
      ];
      document.getElementById('analysisGroupRelationSummary').innerHTML = table(
        ['Phase', 'Existing analysis run'],
        sourceLinks.map(row => {{
          const href = safeAnalysisHref(row.path, row.fallback);
          return [
            esc(row.phase),
            href
              ? `<a href="${{esc(href)}}" target="_blank" rel="noopener">${{esc(href)}}</a>`
              : 'artifact unavailable'
          ];
        }})
      );

      document.getElementById('analysisRegimeSummary').innerHTML = table(
        ['Output', 'Status', 'Path'],
        [
          ['V6 prediction', esc(predictionStatus), esc(displayText(run.final_submission_path, 'null'))],
          ['Final submission', esc(submitBadge), esc(displayText(run.final_submission_path, 'null'))],
          ['Final weights', run.weight_path ? 'CREATED' : 'NOT_CREATED', esc(displayText(run.weight_path, 'null'))]
        ]
      );
      renderMarkdownReport(run, 'analysisMarkdownReport');
    }}
    function renderTabmV1Integrity(run) {{
      showRunView('analysis');
      const robustRows = run.robust_metrics || [];
      const foldRows = run.fold_metrics || [];
      const blendRows = foldRows.filter(row => row.candidate === 'V3 70% + TabM 30%');
      const pooledRows = run.pooled_metrics || [];
      const decision = run.decision || {{}};
      setAnalysisSectionText({{
        analysisChart1Title: '3-Fold Robust Score',
        analysisChart1Tip: 'V3 계약과 같은 fold mean - 0.3 × fold std입니다. TabM standalone은 calibration guard 때문에 승격 대상이 아니며, 동결 30% blend를 핵심 비교로 봅니다.',
        analysisChart2Title: '동결 30% Blend Fold Delta',
        analysisChart2Tip: 'F1에서 정한 V3 70% + TabM 30% weight를 F2와 F3에서 바꾸지 않고 평가한 score delta입니다.',
        analysisChart3Title: 'Pooled Official-style Score',
        analysisChart3Tip: 'G1 F1~F3 OOF row를 합친 pooled score입니다. fold robust와 함께 방향성만 판단하며 hidden test 점수는 아닙니다.',
        analysisChart4Title: '무결성 Gate',
        analysisChart4Tip: 'feature-family 적용, label/OOF key 정렬, artifact hash, 입력 차원과 submission 차단을 확인합니다.',
        analysisTable1Title: 'Fold별 V3 · TabM · Blend',
        analysisTable1Tip: '공식 산식 score, 1-nMAE, FiCR, 전체 MAE, V3 대비 score와 prediction volume 변화를 비교합니다.',
        analysisTable2Title: '전처리 Schema',
        analysisTable2Tip: 'outer-train 전체 non-finite feature 제거 후 modeled feature와 고정 missing indicator 차원을 fold별로 표시합니다.'
      }});
      document.getElementById('analysisChart4Legend').innerHTML = '';
      document.getElementById('analysisNotice').innerHTML =
        `${{esc(run.description || '')}}<br><strong>현재 incumbent:</strong> ${{esc(decision.incumbent_run_id || 'gbdt_weighted_ensemble_v3')}} · <strong>다음 단계:</strong> ${{esc(decision.next_action || '별도 meta-validation')}}`;
      document.getElementById('analysisCards').innerHTML = (run.summary_cards || []).map(card => (
        `<div class="card"><div class="label">${{esc(card.label)}}</div><div class="value">${{cardValue(card)}}</div><div class="sub">${{esc(card.note || '')}}</div></div>`
      )).join('');

      renderBarChart(
        document.getElementById('analysisRegimeDistributionChart'),
        robustRows,
        row => row.candidate,
        row => row.robust_score,
        row => row.candidate === 'V3 70% + TabM 30%' ? '#0f766e' : (row.candidate === 'TabM' ? '#2563eb' : '#64748b'),
        value => num(value, 6),
        'TabM V1 robust score comparison'
      );
      renderBarChart(
        document.getElementById('analysisGenerationByRegimeChart'),
        blendRows,
        row => row.fold_id,
        row => row.score_delta_vs_v3,
        row => Number(row.score_delta_vs_v3) >= 0 ? '#0f766e' : '#b42318',
        value => num(value, 6),
        'frozen blend score delta by fold'
      );
      renderBarChart(
        document.getElementById('analysisCorrelationChart'),
        pooledRows,
        row => row.candidate,
        row => row.official_score,
        row => row.candidate === 'V3 70% + TabM 30%' ? '#0f766e' : (row.candidate === 'TabM' ? '#2563eb' : '#64748b'),
        value => num(value, 6),
        'pooled official style score'
      );
      document.getElementById('analysisPowerCurveChart').innerHTML = table(
        ['Check', 'Status', 'Detail'],
        (run.integrity_checks || []).map(row => [
          esc(row.check),
          row.status === 'PASS' ? '<span class="context-badge">PASS</span>' : esc(row.status),
          esc(row.detail)
        ])
      );
      document.getElementById('analysisGroupRelationSummary').innerHTML = table(
        ['Fold', 'Candidate', 'Score', '1-nMAE', 'FiCR', 'MAE kWh', 'Score Δ', 'Volume Δ'],
        foldRows.map(row => [
          esc(row.fold_id),
          esc(row.candidate),
          num(row.official_score, 6),
          num(row.one_minus_nmae, 6),
          num(row.ficr, 6),
          num(row.mae_kwh, 2),
          num(row.score_delta_vs_v3, 6),
          pct(row.volume_ratio_vs_v3, 3)
        ])
      );
      document.getElementById('analysisRegimeSummary').innerHTML = table(
        ['Fold', 'Selected', 'Dropped', 'Modeled', 'Inner dim', 'Outer dim', 'Inner all-NaN', 'Valid-only missing'],
        (run.preprocessing || []).map(row => [
          esc(row.fold_id),
          num(row.selected_feature_count, 0),
          num(row.dropped_all_nonfinite_count, 0),
          num(row.modeled_feature_count, 0),
          num(row.inner_input_dim, 0),
          num(row.outer_input_dim, 0),
          num(row.inner_all_nan_count, 0),
          num(row.validation_only_missing_count, 0)
        ])
      );
      renderMarkdownReport(run, 'analysisMarkdownReport');
    }}
    function renderTabmV11Bounded(run) {{
      showRunView('analysis');
      const robustRows = run.robust_metrics || [];
      const foldRows = run.fold_metrics || [];
      const pooledRows = run.pooled_metrics || [];
      const correctionRows = run.correction_diagnostics || [];
      const decision = run.decision || {{}};
      const primaryId = decision.primary_candidate_id || 'bounded_l030_c008_primary';
      const primaryRows = foldRows.filter(row => row.candidate === primaryId);
      setAnalysisSectionText({{
        analysisChart1Title: 'G1 Robust Score',
        analysisChart1Tip: '저장 OOF를 zero-fit으로 재조합한 G1 discovery입니다. Frozen G2 확인 실패로 현재 후보는 closeout됐습니다.',
        analysisChart2Title: 'Primary Bounded Fold Delta',
        analysisChart2Tip: 'λ=.30, c=.08을 세 fold에 동일하게 적용한 V3 대비 score delta입니다.',
        analysisChart3Title: 'Pooled Official-style Score',
        analysisChart3Tip: 'G1 F1~F3 OOF pooled 결과입니다. G2 confirmation은 별도 artifact와 Markdown closeout에 기록했습니다.',
        analysisChart4Title: 'Zero-fit 무결성 Gate',
        analysisChart4Tip: '입력 bounds, clipping 순서, primary/shadow 역할과 submission 차단을 검증합니다.',
        analysisTable1Title: 'Fold별 Bounded Portfolio',
        analysisTable1Tip: 'V3, TabM, unbounded, primary c=.08, shadow c=.06을 같은 공식 산식으로 비교합니다.',
        analysisTable2Title: 'Correction Bound 적용률',
        analysisTable2Tip: 'TabM−V3 raw delta가 target capacity 기준 c를 넘어서 제한된 row 비율입니다.'
      }});
      document.getElementById('analysisChart4Legend').innerHTML = '';
      document.getElementById('analysisNotice').innerHTML =
        `${{esc(run.description || '')}}<br><strong>현재 incumbent:</strong> ${{esc(decision.incumbent_run_id || 'gbdt_weighted_ensemble_v3')}} · <strong>판정:</strong> ${{esc(decision.next_action || 'closed without promotion')}}`;
      document.getElementById('analysisCards').innerHTML = (run.summary_cards || []).map(card => (
        `<div class="card"><div class="label">${{esc(card.label)}}</div><div class="value">${{cardValue(card)}}</div><div class="sub">${{esc(card.note || '')}}</div></div>`
      )).join('');

      renderBarChart(
        document.getElementById('analysisRegimeDistributionChart'),
        robustRows,
        row => row.candidate_label || row.candidate,
        row => row.robust_score,
        row => row.candidate === primaryId ? '#0f766e' : (row.candidate === 'v3' ? '#64748b' : '#2563eb'),
        value => num(value, 6),
        'TabM V1.1 bounded robust score comparison'
      );
      renderBarChart(
        document.getElementById('analysisGenerationByRegimeChart'),
        primaryRows,
        row => row.fold_id,
        row => row.score_delta_vs_v3,
        row => Number(row.score_delta_vs_v3) >= 0 ? '#0f766e' : '#b42318',
        value => num(value, 6),
        'primary bounded score delta by fold'
      );
      renderBarChart(
        document.getElementById('analysisCorrelationChart'),
        pooledRows,
        row => row.candidate_label || row.candidate,
        row => row.official_score,
        row => row.candidate === primaryId ? '#0f766e' : (row.candidate === 'v3' ? '#64748b' : '#2563eb'),
        value => num(value, 6),
        'pooled official style score'
      );
      document.getElementById('analysisPowerCurveChart').innerHTML = table(
        ['Check', 'Status', 'Detail'],
        (run.integrity_checks || []).map(row => [
          esc(row.check),
          row.status === 'PASS' ? '<span class="context-badge">PASS</span>' : esc(row.status),
          esc(row.detail)
        ])
      );
      document.getElementById('analysisGroupRelationSummary').innerHTML = table(
        ['Fold', 'Candidate', 'Score', '1-nMAE', 'FiCR', 'MAE kWh', 'Score Δ', 'Volume Δ'],
        foldRows.map(row => [
          esc(row.fold_id),
          esc(row.candidate_label || row.candidate),
          num(row.official_score, 6),
          num(row.official_one_minus_nmae, 6),
          num(row.official_ficr, 6),
          num(row.mae_kwh, 2),
          num(row.score_delta_vs_v3, 6),
          pct(row.volume_ratio_vs_v3, 3)
        ])
      );
      document.getElementById('analysisRegimeSummary').innerHTML = table(
        ['Fold', 'Candidate', 'Bounded rows', 'Bounded %', 'Mean raw Δ', 'Mean |raw Δ|'],
        correctionRows.map(row => [
          esc(row.fold_id),
          esc(row.candidate),
          num(row.bounded_row_count, 0),
          pct(row.bounded_row_fraction, 3),
          num(row.raw_delta_mean_kwh, 2),
          num(row.raw_delta_abs_mean_kwh, 2)
        ])
      );
      renderMarkdownReport(run, 'analysisMarkdownReport');
    }}
    function renderV92TabmReanchor(run) {{
      showRunView('analysis');
      const foldRows = run.fold_metrics || [];
      const portfolioRows = foldRows.filter(row => row.scope === 'portfolio');
      const g1Rows = foldRows.filter(row => row.scope === 'g1');
      const portfolioBootstrap = (run.bootstrap || []).filter(row => row.scope === 'portfolio');
      const decision = run.decision || {{}};
      const submission = run.submission || {{}};
      setAnalysisSectionText({{
        analysisChart1Title: 'V9.2 대비 Portfolio Δ',
        analysisChart1Tip: 'V9.2 Basic75/C6-25를 anchor로 두고 G1에만 TabM λ=.30, c=.08 재보정을 적용한 official-style Total Δ입니다.',
        analysisChart2Title: 'V9.2 대비 G1 Δ',
        analysisChart2Tip: '동일 correction의 G1 target score 증분입니다. F1/F2 모두 양수인지 확인합니다.',
        analysisChart3Title: 'Day-block Bootstrap P(Δ>0)',
        analysisChart3Tip: '각 fold 안에서 날짜 block을 paired sampling한 5,000회 bootstrap 양수 확률입니다.',
        analysisChart4Title: '무결성·Confirmation Gate',
        analysisChart4Tip: 'OOF 방향, bootstrap, 제출 schema, untouched target parity와 F3 가용성을 분리해 표시합니다.',
        analysisTable1Title: 'Fold·Scope 상세',
        analysisTable1Tip: 'V9.2 대비 Total/FiCR/1-nMAE 증분과 V3 대비 절대 위치, bootstrap 하위 10%를 함께 봅니다.',
        analysisTable2Title: 'G1 월별 안정성',
        analysisTable2Tip: 'F1/F2의 12개 calendar month에서 V9.2 대비 G1 Total Δ를 표시합니다.'
      }});
      document.getElementById('analysisChart4Legend').innerHTML = '';
      document.getElementById('analysisNotice').innerHTML =
        `${{esc(run.description || '')}}<br><strong>Anchor:</strong> ${{esc(run.anchor_run_id || 'gbdt_v92_lb_cat_blend_basic075_c6025')}} · <strong>Submission:</strong> ${{esc(submission.status || 'not ready')}} · <strong>판정:</strong> ${{esc(decision.validation_state || run.status || '')}}`;
      document.getElementById('analysisCards').innerHTML = (run.summary_cards || []).map(card => (
        `<div class="card"><div class="label">${{esc(card.label)}}</div><div class="value">${{cardValue(card)}}</div><div class="sub">${{esc(card.note || '')}}</div></div>`
      )).join('');

      renderBarChart(
        document.getElementById('analysisRegimeDistributionChart'),
        portfolioRows,
        row => row.fold,
        row => row.total_delta,
        row => Number(row.total_delta) >= 0 ? '#0f766e' : '#b42318',
        value => num(value, 6),
        'portfolio Total Δ vs V9.2'
      );
      renderBarChart(
        document.getElementById('analysisGenerationByRegimeChart'),
        g1Rows,
        row => row.fold,
        row => row.total_delta,
        row => Number(row.total_delta) >= 0 ? '#2563eb' : '#b42318',
        value => num(value, 6),
        'G1 Total Δ vs V9.2'
      );
      renderBarChart(
        document.getElementById('analysisCorrelationChart'),
        portfolioBootstrap,
        row => row.fold,
        row => row.positive_probability,
        row => Number(row.q10) >= 0 ? '#0f766e' : '#b45309',
        value => pct(value, 1),
        'paired day-block bootstrap positive probability'
      );
      document.getElementById('analysisPowerCurveChart').innerHTML = table(
        ['Check', 'Status', 'Detail'],
        (run.integrity_checks || []).map(row => [
          esc(row.check),
          row.status === 'PASS' ? '<span class="context-badge">PASS</span>' : esc(row.status),
          esc(row.detail)
        ])
      );
      document.getElementById('analysisGroupRelationSummary').innerHTML = table(
        ['Fold', 'Scope', 'Anchor', 'Candidate', 'Total Δ', 'FiCR Δ', '1-nMAE Δ', 'vs V3', 'Bootstrap q10', 'P(Δ>0)'],
        foldRows.map(row => [
          esc(row.fold),
          esc(row.scope),
          num(row.anchor_score, 6),
          num(row.candidate_score, 6),
          num(row.total_delta, 6),
          num(row.ficr_delta, 6),
          num(row.one_minus_nmae_delta, 6),
          num(row.candidate_delta_vs_v3, 6),
          num(row.bootstrap_q10, 6),
          pct(row.bootstrap_positive_probability, 1)
        ])
      );
      document.getElementById('analysisRegimeSummary').innerHTML = table(
        ['Fold', 'Month', 'Anchor', 'Candidate', 'Total Δ', 'FiCR Δ', '1-nMAE Δ', 'Rows'],
        (run.monthly_metrics || []).map(row => [
          esc(row.fold),
          esc(row.year_month),
          num(row.anchor_score, 6),
          num(row.candidate_score, 6),
          num(row.total_delta, 6),
          num(row.ficr_delta, 6),
          num(row.one_minus_nmae_delta, 6),
          num(row.official_eval_rows, 0)
        ])
      );
      renderMarkdownReport(run, 'analysisMarkdownReport');
    }}
    function renderTabiclV1Pilot(run) {{
      showRunView('analysis');
      const modelFamily = run.analysis_type === 'xrfm_v1_frozen_bounded_confirmation' ? 'xRFM' : 'TabICL';
      const candidateRows = run.candidate_metrics || [];
      const primaryRows = run.results || [];
      const resourceRows = run.resource_metrics || [];
      const correctionRows = run.correction_diagnostics || [];
      const decision = run.decision || {{}};
      const isXrfm = modelFamily === 'xRFM';
      setAnalysisSectionText({{
        analysisChart1Title: `V3 vs ${{modelFamily}} Candidate Score`,
        analysisChart1Tip: isXrfm ? 'G1-F1과 G3 F1/F2/F3에서 incumbent V3, standalone, 사전 동결 bounded primary를 비교합니다.' : 'G1-F1과 독립 G3-F1에서 incumbent V3, standalone, unbounded, 사전 동결 bounded primary를 비교합니다.',
        analysisChart2Title: 'Primary Bounded Delta',
        analysisChart2Tip: 'mean correction에 λ=.30, capacity cap=.08을 고정 적용한 V3 대비 official score delta입니다.',
        analysisChart3Title: 'Peak GPU Reserved Memory',
        analysisChart3Tip: isXrfm ? 'score-blind scale smoke와 선택된 outer/confirmation fit에서 측정한 CUDA reserved memory입니다.' : '단독 scale smoke와 pilot에서 측정한 CUDA reserved memory입니다. Full shadow는 estimator 1 진단값입니다.',
        analysisChart4Title: '무결성·승격 Gate',
        analysisChart4Tip: 'feature 역할, 2단계 smoke, 명시적 offload, 재현성, 독립 G3 gate, submission 차단을 검증합니다.',
        analysisTable1Title: 'Target/Fold Candidate 비교',
        analysisTable1Tip: isXrfm ? '시간 분리 selection 뒤 target별로 고정한 xRFM 후보와 bounded correction을 표시합니다.' : 'Primary 판단에 사용한 mean 후보만 표시합니다. Full feature는 결과와 무관하게 diagnostic-only입니다.',
        analysisTable2Title: 'Correction·FiCR 진단',
        analysisTable2Tip: 'correction cap 적용률, V3 상관 및 FiCR 0원↔3·4원 경계 이동을 함께 표시합니다.'
      }});
      document.getElementById('analysisChart4Legend').innerHTML = '';
      document.getElementById('analysisNotice').innerHTML =
        `${{esc(run.description || '')}}<br><strong>현재 incumbent:</strong> ${{esc(decision.incumbent_run_id || 'gbdt_weighted_ensemble_v3')}} · <strong>판정:</strong> ${{esc(decision.terminal_state || run.status || 'CLOSED_NO_PROMOTION_NO_SUBMISSION')}}`;
      document.getElementById('analysisCards').innerHTML = (run.summary_cards || []).map(card => (
        `<div class="card"><div class="label">${{esc(card.label)}}</div><div class="value">${{cardValue(card)}}</div><div class="sub">${{esc(card.note || '')}}</div></div>`
      )).join('');

      renderBarChart(
        document.getElementById('analysisRegimeDistributionChart'),
        candidateRows,
        row => `${{row.fold_id}} · ${{row.candidate_label || row.candidate}}`,
        row => row.official_score,
        row => row.candidate === 'v3' ? '#64748b' : (row.selection_role === 'promotion_decision' ? '#0f766e' : '#2563eb'),
        value => num(value, 6),
        `V3 and ${{modelFamily}} candidate official scores`
      );
      renderBarChart(
        document.getElementById('analysisGenerationByRegimeChart'),
        primaryRows,
        row => row.fold_id,
        row => row.bounded_delta_vs_v3,
        row => Number(row.bounded_delta_vs_v3) >= 0 ? '#0f766e' : '#b42318',
        value => num(value, 6),
        `${{modelFamily}} primary bounded score delta by target fold`
      );
      renderBarChart(
        document.getElementById('analysisCorrelationChart'),
        resourceRows,
        row => row.label || row.run_id,
        row => row.cuda_peak_reserved_gib,
        row => row.feature_role === 'diagnostic_only' ? '#b45309' : (row.stage === 'pilot' ? '#0f766e' : '#2563eb'),
        value => `${{num(value, 2)}} GiB`,
        `${{modelFamily}} peak CUDA reserved memory by run`
      );
      document.getElementById('analysisPowerCurveChart').innerHTML = table(
        ['Check', 'Status', 'Detail'],
        (run.integrity_checks || []).map(row => [
          esc(row.check),
          row.status === 'PASS' ? '<span class="context-badge">PASS</span>' : esc(row.status),
          esc(row.detail)
        ])
      );
      document.getElementById('analysisGroupRelationSummary').innerHTML = table(
        ['Target', 'Fold', 'Candidate', 'Score', 'Score Δ', 'Role', 'Estimators'],
        candidateRows.map(row => [
          esc(row.target),
          esc(row.fold_id),
          esc(row.candidate_label || row.candidate),
          num(row.official_score, 6),
          num(row.score_delta_vs_v3, 6),
          esc(row.selection_role),
          row.n_estimators == null ? '—' : num(row.n_estimators, 0)
        ])
      );
      document.getElementById('analysisRegimeSummary').innerHTML = table(
        ['Target', 'Fold', 'Cap %', 'Pred corr', 'Residual corr', '0→4', '0→3', '4→0', '3→0'],
        correctionRows.map(row => [
          esc(row.target),
          esc(row.fold_id),
          pct(row.primary_cap_row_fraction, 3),
          num(row.prediction_correlation_with_v3, 6),
          num(row.residual_correlation_with_v3, 6),
          num(row.transition_0_to_4, 0),
          num(row.transition_0_to_3, 0),
          num(row.transition_4_to_0, 0),
          num(row.transition_3_to_0, 0)
        ])
      );
      renderMarkdownReport(run, 'analysisMarkdownReport');
    }}
    function renderAnalysis(run) {{
      if (run.analysis_type === 'gbdt_v6_core_closeout') {{
        renderGbdtV6CoreCloseout(run);
        return;
      }}
      if (run.analysis_type === 'tabicl_v1_frozen_bounded_evaluation' || run.analysis_type === 'xrfm_v1_frozen_bounded_confirmation') {{
        renderTabiclV1Pilot(run);
      }} else if (run.analysis_type === 'gbdt_v92_tabm_reanchor_validation') {{
        renderV92TabmReanchor(run);
      }} else if (run.analysis_type === 'tabm_v11_bounded_review') {{
        renderTabmV11Bounded(run);
      }} else if (run.analysis_type === 'tabm_v1_integrity_review') {{
        renderTabmV1Integrity(run);
      }} else if (run.analysis_type === 'gbdt_v91_composition_repair') {{
        renderGbdtV91CompositionRepair(run);
      }} else if (run.analysis_type === 'gbdt_v9_fusion_lifecycle') {{
        renderGbdtV9Lifecycle(run);
      }} else if (run.analysis_type === 'gbdt_v7_source_quality') {{
        renderGbdtV7SourceQuality(run);
      }} else if (run.analysis_type === 'gbdt_v7_source_experts') {{
        renderGbdtV7SourceExperts(run);
      }} else if (run.analysis_type === 'gbdt_v7_routing_decision') {{
        renderGbdtV7RoutingDecision(run);
      }} else if (run.analysis_type === 'gbdt_g3_version_a') {{
        renderG3VersionA(run);
      }} else if (run.analysis_type === 'gbdt_v3_ensemble_diagnostics') {{
        renderGbdtV3EnsembleDiagnostics(run);
      }} else if (run.analysis_type === 'gbdt_v6_phase4a_review') {{
        renderGbdtV6Phase4A(run);
      }} else if (run.analysis_type === 'gbdt_v5_phase0_2_review') {{
        renderGbdtV5Phase02Review(run);
      }} else if (run.analysis_type === 'gbdt_v51_phase2b_review') {{
        renderGbdtV51Phase2BReview(run);
      }} else if (run.analysis_type === 'gbdt_monthly_residual_diagnostics_v4') {{
        renderGbdtMonthlyResidualDiagnosticsV4(run);
      }} else if (run.analysis_type === 'gbdt_v4_phase4_confirmatory') {{
        renderGbdtV4Phase4Confirmatory(run);
      }} else if (run.analysis_type === 'gbdt_v4_phase5_gate') {{
        renderGbdtV4Phase5Gate(run);
      }} else if (run.analysis_type === 'gbdt_v4_core_closeout') {{
        renderGbdtV4CoreCloseout(run);
      }} else if (run.analysis_type === 'weather_regime_classifier') {{
        renderWeatherRegimeAnalysis(run);
      }} else if (run.analysis_type === 'monthly_error_diagnostics') {{
        renderMonthlyErrorDiagnostics(run);
      }} else if (run.analysis_type === 'forecast_source_comparison') {{
        renderForecastSourceComparison(run);
      }} else if (run.analysis_type === 'gbdt_validation_audit') {{
        renderGbdtValidationAudit(run);
      }} else if (run.analysis_type === 'gbdt_feature_builder_v2_audit') {{
        renderGbdtFeatureBuilderAudit(run);
      }} else if (run.analysis_type === 'gbdt_candidates_v2_audit') {{
        renderGbdtCandidatesV2Audit(run);
      }} else if (run.analysis_type === 'gbdt_clipping_policy_v2_audit') {{
        renderGbdtClippingPolicyAudit(run);
      }} else if (run.analysis_type === 'actual_generation_weather_stats') {{
        renderActualGenerationWeatherStats(run);
      }} else {{
        renderScadaRegimeAnalysis(run);
      }}
    }}
    function renderPrediction(run) {{
      showRunView('prediction');
      document.getElementById('notice').innerHTML = 'test 실제 발전량은 공개되지 않았기 때문에 test의 실제 1-nMAE와 FiCR은 로컬에서 계산할 수 없습니다. 이 대시보드는 예측 분포, local validation, DACON 제출 후 기록한 공식 점수를 함께 관리합니다.';
      const ps = run.prediction_summary;
      const val = run.validation;
      const official = run.official;
      document.getElementById('cards').innerHTML = [
        ['Run', esc(run.run_name), esc(run.created_at_utc)],
        ['Rows', num(ps.row_count, 0), `${{esc(ps.date_start)}} ~ ${{esc(ps.date_end)}}`],
        ['Total Prediction', num(ps.portfolio.total_mwh, 1) + ' MWh', '2025 test period'],
        ['Local Val 1-nMAE', num(val.local_validation_one_minus_nmae, 5), 'holdout proxy'],
        ['Official Score', num(official.score, 5), 'after DACON submission']
      ].map(c => `<div class="card"><div class="label">${{c[0]}}</div><div class="value">${{c[1]}}</div><div class="sub">${{c[2]}}</div></div>`).join('');

      const monthlySeries = combinedSeries('pred', false);
      if ((run.validation_deviation || {{}}).available) monthlySeries.push(...combinedSeries('mae', true));
      renderLineChart(
        document.getElementById('monthlyChart'),
        buildMonthlyCombinedRows(run),
        'month',
        monthlySeries,
        'monthly mean generation and validation MAE'
      );
      const hourlySeries = combinedSeries('pred', false);
      if ((run.validation_deviation || {{}}).available) hourlySeries.push(...combinedSeries('bias', true));
      renderLineChart(
        document.getElementById('hourlyChart'),
        buildHourlyCombinedRows(run),
        'hour',
        hourlySeries,
        'hourly mean generation and validation residual'
      );
      renderValidationDeviation(run);

      const valRows = val.targets.map(t => [esc(t.target), num(t.mae, 3), num(t.rmse, 3), num(t.official_nmae, 5), num(t.one_minus_nmae, 5), num(t.ficr, 5), num(t.official_eval_rows, 0)]);
      document.getElementById('groupSummary').innerHTML =
        table(
        ['Group','Mean kWh','P90 kWh','Max kWh','Total MWh','Mean CF','Zero hours'],
        targets.map(t => {{
          const g = ps.groups[t];
          return [esc(t), num(g.mean), num(g.p90), num(g.max), num(g.total_mwh, 1), pct(g.mean_capacity_factor), num(g.zero_hours, 0)];
        }})
        ) +
        '<h2 style="padding:16px 0 6px">Validation by group</h2>' +
        table(['Group','MAE','RMSE','nMAE','1-nMAE','FiCR','Eval rows'], valRows);
      const scoreRows = [
        ['Official 1-nMAE', num(official.one_minus_nmae, 5), 'DACON 제출 후 입력'],
        ['Official FiCR', num(official.ficr, 5), 'DACON 제출 후 입력'],
        ['Official Score', num(official.score, 5), '0.5 x 1-nMAE + 0.5 x FiCR'],
        ['Local Val 1-nMAE', num(val.local_validation_one_minus_nmae, 5), '2024 holdout, 공식 필터 기준'],
        ['Local Val FiCR', num(val.local_validation_ficr, 5), '2024 holdout, 공식 정산 단가 기준'],
        ['Local Val Score', num(val.local_validation_score, 5), '0.5 x 1-nMAE + 0.5 x FiCR']
      ];
      const officialForm = `
        <div class="score-form">
          <label>공식 1-nMAE
            <input id="officialOneMinusNmae" inputmode="decimal" placeholder="예: 0.87111" value="${{esc(inputValue(official.one_minus_nmae))}}">
          </label>
          <label>공식 FiCR
            <input id="officialFicr" inputmode="decimal" placeholder="예: 0.42009" value="${{esc(inputValue(official.ficr))}}">
          </label>
          <label>공식 총점
            <input id="officialScore" inputmode="decimal" placeholder="자동 계산 가능" value="${{esc(inputValue(official.score))}}">
          </label>
          <button id="saveOfficialScore" type="button">저장</button>
          <div class="save-status" id="officialSaveStatus">${{official.updated_at_utc ? '저장됨: ' + esc(official.updated_at_utc) : 'DACON 제출 결과를 입력하고 저장하세요. 총점은 비워두면 1-nMAE와 FiCR로 계산됩니다.'}}</div>
        </div>`;
      document.getElementById('scoreSummary').innerHTML =
        officialForm +
        table(['Metric','Value','Note'], scoreRows);
      document.getElementById('saveOfficialScore').addEventListener('click', () => saveOfficialScore(run));
      renderMarkdownReport(run);
    }}
    function renderRunOptions() {{
      const select = document.getElementById('runSelect');
      select.innerHTML = '';
      data.runs.forEach((run, idx) => {{
        const option = document.createElement('option');
        option.value = String(idx);
        const typeLabel = run.run_type === 'analysis' ? 'Data Analysis' : 'Prediction';
        option.textContent = `[${{typeLabel}}] ${{run.run_name}} (${{run.run_id}})`;
        if (run.run_id === selectedRunId) option.selected = true;
        select.appendChild(option);
      }});
      if (!selectedRunId && data.runs.length) selectedRunId = data.runs[0].run_id;
    }}
    function renderSelectedRun() {{
      if (!data.runs.length) return;
      const selected = data.runs.find(run => run.run_id === selectedRunId) || data.runs[0];
      selectedRunId = selected.run_id;
      const select = document.getElementById('runSelect');
      const idx = data.runs.findIndex(run => run.run_id === selectedRunId);
      if (idx >= 0) select.value = String(idx);
      if (selected.analysis_type === 'gbdt_v6_core_closeout' || selected.run_type === 'analysis') {{
        renderAnalysis(selected);
      }} else {{
        renderPrediction(selected);
      }}
    }}
    async function loadLatestData() {{
      try {{
        const response = await fetch('/api/results', {{headers: {{'Accept': 'application/json'}}}});
        if (response.ok) data = await response.json();
      }} catch (error) {{
        // Static file mode: use embedded data.
      }}
      renderRunOptions();
      renderSelectedRun();
    }}
    async function saveOfficialScore(run) {{
      const status = document.getElementById('officialSaveStatus');
      const button = document.getElementById('saveOfficialScore');
      try {{
        const oneMinusNmae = parseOptionalFloat(document.getElementById('officialOneMinusNmae').value);
        const ficr = parseOptionalFloat(document.getElementById('officialFicr').value);
        const score = parseOptionalFloat(document.getElementById('officialScore').value);
        status.textContent = '저장 중...';
        button.disabled = true;
        const response = await fetch(`/api/runs/${{encodeURIComponent(run.run_id)}}/official`, {{
          method: 'POST',
          headers: {{'Content-Type': 'application/json', 'Accept': 'application/json'}},
          body: JSON.stringify({{one_minus_nmae: oneMinusNmae, ficr, score}})
        }});
        const payload = await response.json();
        if (!response.ok) throw new Error(payload.error || '저장 실패');
        data = payload;
        selectedRunId = run.run_id;
        renderRunOptions();
        renderSelectedRun();
      }} catch (error) {{
        status.textContent = `저장 실패: ${{error.message}}`;
      }} finally {{
        button.disabled = false;
      }}
    }}
    document.getElementById('runSelect').addEventListener('change', event => {{
      selectedRunId = data.runs[Number(event.target.value)].run_id;
      renderSelectedRun();
    }});
    setupTooltips();
    loadLatestData();
  </script>
</body>
</html>
"""


def analysis_report_path(run: dict[str, Any]) -> Path | None:
    """Return an explicitly declared Korean analysis report path when present."""
    declared = run.get("report_ko_path") or run.get("report_path")
    if not declared and isinstance(run.get("artifacts"), dict):
        declared = run["artifacts"].get("report_ko_path") or run["artifacts"].get(
            "report_path"
        )
    if declared:
        path = Path(str(declared))
        if path.suffix == ".md":
            return path
    if run.get("run_id") == FINAL_V3_DIAGNOSTICS_RUN_ID:
        return None
    return REPORT_DIR / f"{run['run_id']}_report_ko.md"


def hydrate_dashboard_analysis_report(
    run: dict[str, Any], ko_path: Path | None
) -> dict[str, Any]:
    """Bind selected dashboard runs to their canonical physical Markdown."""
    analysis_type = run.get("analysis_type")
    if analysis_type not in {
        TABM_V1_ANALYSIS_TYPE,
        TABM_V11_ANALYSIS_TYPE,
        V92_TABM_ANALYSIS_TYPE,
        TABICL_V1_ANALYSIS_TYPE,
        XRFM_V1_ANALYSIS_TYPE,
    }:
        return run
    canonical_reports = {
        TABM_V1_ANALYSIS_TYPE: (
            TABM_V1_REPORT_PATH,
            "# TabM V1 Spatial Full 무결성 보강 및 3-fold 결과",
        ),
        TABM_V11_ANALYSIS_TYPE: (
            TABM_V11_REPORT_PATH,
            "# TabM V1.1 Bounded Correction G1 Retrospective",
        ),
        V92_TABM_ANALYSIS_TYPE: (
            V92_TABM_REPORT_PATH,
            "# V9.2 + TabM G1 재기준 보정 검증",
        ),
        TABICL_V1_ANALYSIS_TYPE: (
            TABICL_V1_REPORT_PATH,
            "# TabICLv2 V1 Pilot 결과",
        ),
        XRFM_V1_ANALYSIS_TYPE: (
            XRFM_V1_REPORT_PATH,
            "# xRFM V1 실험 결과",
        ),
    }
    expected_path, expected_heading = canonical_reports[analysis_type]
    if ko_path != expected_path:
        raise ValueError("dashboard analysis report path is not canonical")
    report_text = expected_path.read_text(encoding="utf-8")
    if not report_text.startswith(expected_heading):
        raise ValueError("dashboard analysis report heading is invalid")
    hydrated = dict(run)
    hydrated["report_markdown_ko"] = report_text
    return hydrated


def build_dashboard() -> None:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    ANALYSIS_RUN_DIR.mkdir(parents=True, exist_ok=True)
    prediction_runs = []
    for path in sorted(RUN_DIR.glob("*.json"), reverse=True):
        with path.open(encoding="utf-8") as f:
            run = json.load(f)
        if run.get("run_type") == "analysis" or run.get("analysis_type"):
            # Review/decision artifacts belong exclusively to analysis_runs.
            # A misplaced copy must never be exposed as a prediction run.
            continue
        run.setdefault("run_type", "prediction")
        prediction_runs.append(run)
    prediction_runs = apply_official_scores(prediction_runs)
    for run in prediction_runs:
        legacy_report_path = REPORT_DIR / f"{run['run_id']}_report.md"
        write_markdown_reports(run, legacy_report_path)
        run = json_safe(run)
        run_path = RUN_DIR / f"{run['run_id']}.json"
        if run_path.exists():
            run_path.write_text(json.dumps(run, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")

    analysis_runs = []
    for path in sorted(ANALYSIS_RUN_DIR.glob("*.json"), reverse=True):
        with path.open(encoding="utf-8") as f:
            run = json.load(f)
        # V5 stores metric contracts and freeze manifests beside dashboard runs.
        # They remain linked artifacts and must not be treated as selectable runs.
        if not run.get("run_id") or not run.get("analysis_type"):
            continue
        run.setdefault("run_type", "analysis")
        ko_path = analysis_report_path(run)
        legacy_report_path = REPORT_DIR / f"{run['run_id']}_report.md"
        if legacy_report_path.exists():
            legacy_report_path.unlink()
        report_text = run.get("report_markdown_ko") or run.get("report_markdown")
        if ko_path is None:
            run.pop("report_path", None)
            run.pop("report_ko_path", None)
            if isinstance(run.get("artifacts"), dict):
                run["artifacts"].pop("report_path", None)
                run["artifacts"].pop("report_ko_path", None)
        else:
            run["report_path"] = str(ko_path)
            run["report_ko_path"] = str(ko_path)
            if isinstance(run.get("artifacts"), dict):
                run["artifacts"]["report_path"] = str(ko_path)
                run["artifacts"]["report_ko_path"] = str(ko_path)
            if report_text and not ko_path.exists():
                ko_path.write_text(report_text, encoding="utf-8")
        run.pop("report_markdown_en", None)
        run.pop("report_en_path", None)
        if isinstance(run.get("artifacts"), dict):
            run["artifacts"].pop("report_en_path", None)
        en_path = REPORT_DIR / f"{run['run_id']}_report_en.md"
        if en_path.exists():
            en_path.unlink()
        run = json_safe(run)
        path.write_text(json.dumps(run, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        run = hydrate_dashboard_analysis_report(run, ko_path)
        analysis_runs.append(run)

    # V9 is always rebuilt from its bounded summary allowlist. A generic JSON
    # copy must never shadow current lifecycle state or resurrect legacy data.
    analysis_runs = [
        run for run in analysis_runs if run.get("analysis_type") != V9_ANALYSIS_TYPE
    ]
    analysis_runs.append(load_gbdt_v9_dashboard_run())

    analysis_runs = [
        run for run in analysis_runs if run.get("analysis_type") != V91_ANALYSIS_TYPE
    ]
    analysis_runs.append(load_gbdt_v91_dashboard_run())

    if not any(
        run.get("analysis_type") == G3_VERSION_A_ANALYSIS_TYPE
        for run in analysis_runs
    ):
        analysis_runs.append(load_g3_version_a_dashboard_run())

    runs = [*prediction_runs, *analysis_runs]
    runs.sort(key=lambda run: run.get("created_at_utc", ""), reverse=True)

    # Markdown is already persisted as a standalone report. Keeping duplicate
    # prediction or long analysis markdown in the embedded manifest adds
    # hundreds of kilobytes without powering any chart. Small analysis notes
    # remain inline; longer reports stay available through their report paths.
    dashboard_runs: list[dict[str, Any]] = []
    for run in runs:
        compact = dict(run)
        compact.pop("report_markdown", None)
        if compact.get("run_type") == "prediction":
            compact.pop("report_markdown_ko", None)
        elif (
            compact.get("analysis_type")
            not in {
                TABM_V1_ANALYSIS_TYPE,
                TABM_V11_ANALYSIS_TYPE,
                V92_TABM_ANALYSIS_TYPE,
                TABICL_V1_ANALYSIS_TYPE,
                XRFM_V1_ANALYSIS_TYPE,
            }
            and len(compact.get("report_markdown_ko", "")) > 4_000
        ):
            compact.pop("report_markdown_ko", None)
        dashboard_runs.append(compact)

    data = {
        "generated_at_utc": utc_now().strftime("%Y-%m-%d %H:%M:%S UTC"),
        "dacon_evaluation_url": DACON_EVAL_URL,
        "official_scores_path": str(OFFICIAL_SCORES_PATH),
        "runs": dashboard_runs,
    }
    data = json_safe(data)
    MANIFEST_PATH.write_text(
        json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False),
        encoding="utf-8",
    )
    DASHBOARD_PATH.write_text(build_dashboard_html(data), encoding="utf-8")


def create_run_report(
    run_name: str,
    prediction_path: Path,
    validation_metrics_path: Path | None = None,
    validation_predictions_path: Path | None = None,
    run_id: str | None = None,
    model_name: str | None = None,
    model_version: str | None = None,
    model_description: str | None = None,
    actual_path: Path | None = None,
    official_one_minus_nmae: float | None = None,
    official_ficr: float | None = None,
    official_score: float | None = None,
) -> dict[str, Any]:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    RUN_DIR.mkdir(parents=True, exist_ok=True)

    created_at = utc_now()
    run_id = run_id or f"{slugify(run_name)}_{created_at.strftime('%Y%m%d_%H%M%S')}"

    prediction = read_prediction(prediction_path)
    summary, daily, monthly, hourly = summarize_predictions(prediction)
    validation = load_validation_metrics(validation_metrics_path)
    if validation_predictions_path is None and validation_metrics_path is not None:
        candidate = validation_metrics_path.parent / "validation_predictions.csv"
        if candidate.exists():
            validation_predictions_path = candidate
    validation_deviation = load_validation_deviation(validation_predictions_path)
    actual_metrics = (
        compute_actual_metrics(prediction, actual_path)
        if actual_path is not None
        else {
            "available": False,
            "source": None,
            "mean_nmae": None,
            "one_minus_nmae": None,
            "ficr": None,
            "score": None,
            "groups": [],
            "note": "No actual labels were provided. Hidden test labels are not available locally.",
        }
    )

    provided_official = any(
        value is not None for value in [official_one_minus_nmae, official_ficr, official_score]
    )
    if provided_official:
        official = save_official_score(
            run_id,
            one_minus_nmae=official_one_minus_nmae,
            ficr=official_ficr,
            score=official_score,
            source="report_results.py",
            rebuild=False,
        )
    else:
        official = official_for_run(run_id)

    daily_path = RUN_DIR / f"{run_id}_daily.csv"
    monthly_path = RUN_DIR / f"{run_id}_monthly.csv"
    hourly_path = RUN_DIR / f"{run_id}_hourly.csv"
    run_json_path = RUN_DIR / f"{run_id}.json"
    report_path = REPORT_DIR / f"{run_id}_report_ko.md"

    daily.to_csv(daily_path, index=False, encoding="utf-8-sig")
    monthly.to_csv(monthly_path, index=False, encoding="utf-8-sig")
    hourly.to_csv(hourly_path, index=False, encoding="utf-8-sig")

    run = {
        "run_id": run_id,
        "run_name": run_name,
        "run_type": "prediction",
        "model_name": model_name or run_name,
        "model_info": build_model_info(model_name or run_name, model_version, model_description),
        "created_at_utc": created_at.strftime("%Y-%m-%d %H:%M:%S UTC"),
        "prediction_path": str(prediction_path),
        "validation_metrics_path": None if validation_metrics_path is None else str(validation_metrics_path),
        "validation_predictions_path": (
            None if validation_predictions_path is None else str(validation_predictions_path)
        ),
        "prediction_summary": summary,
        "validation": validation,
        "validation_deviation": validation_deviation,
        "actual_metrics": actual_metrics,
        "official": official,
        "monthly": monthly.to_dict(orient="records"),
        "hourly": hourly.to_dict(orient="records"),
        "run_json_path": str(run_json_path),
        "report_path": str(report_path),
        "daily_csv_path": str(daily_path),
        "monthly_csv_path": str(monthly_path),
        "hourly_csv_path": str(hourly_path),
    }

    write_markdown_reports(run, report_path)
    run = json_safe(run)
    run_json_path.write_text(json.dumps(run, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    build_dashboard()

    return run


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create SeaWind prediction report and dashboard artifacts.")
    parser.add_argument("--dashboard-only", action="store_true", help="Rebuild the dashboard from existing prediction and analysis artifacts.")
    parser.add_argument("--run-name", help="Human-readable run name.")
    parser.add_argument("--prediction", type=Path, help="Submission-style prediction CSV.")
    parser.add_argument("--validation-metrics", type=Path, help="Optional validation_metrics.csv.")
    parser.add_argument("--validation-predictions", type=Path, help="Optional validation_predictions.csv.")
    parser.add_argument("--run-id", help="Stable run id. Existing run with the same id is overwritten.")
    parser.add_argument("--model-name", help="Model name shown in the dashboard.")
    parser.add_argument("--model-version", help="Model version shown in the markdown report.")
    parser.add_argument("--model-description", help="Detailed model description shown above Summary in the report.")
    parser.add_argument("--actual", type=Path, help="Optional actual labels CSV for local 1-nMAE calculation.")
    parser.add_argument("--official-one-minus-nmae", type=float, help="Official DACON 1-nMAE after submission.")
    parser.add_argument("--official-ficr", type=float, help="Official DACON FiCR after submission.")
    parser.add_argument("--official-score", type=float, help="Official DACON total score after submission.")
    args = parser.parse_args(argv)
    if not args.dashboard_only:
        missing = [
            flag
            for flag, value in (
                ("--run-name", args.run_name),
                ("--prediction", args.prediction),
            )
            if value is None
        ]
        if missing:
            parser.error("missing required arguments: " + ", ".join(missing))
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.dashboard_only:
        build_dashboard()
        print(f"Updated dashboard: {DASHBOARD_PATH}")
        return
    run = create_run_report(
        run_name=args.run_name,
        prediction_path=args.prediction,
        validation_metrics_path=args.validation_metrics,
        validation_predictions_path=args.validation_predictions,
        run_id=args.run_id,
        model_name=args.model_name,
        model_version=args.model_version,
        model_description=args.model_description,
        actual_path=args.actual,
        official_one_minus_nmae=args.official_one_minus_nmae,
        official_ficr=args.official_ficr,
        official_score=args.official_score,
    )
    print(f"Created report: {run['report_path']}")
    print(f"Updated dashboard: {DASHBOARD_PATH}")


if __name__ == "__main__":
    main()
