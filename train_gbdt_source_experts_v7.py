from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import tempfile
from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from features_gbdt_v2 import CAPACITY_KWH, TARGET_COLS
from features_gbdt_v7 import (
    INDEPENDENCE_FAMILY_BY_SOURCE,
    MANIFEST_COLUMNS,
    ROLE_ALLOWLISTS,
    V7FeatureBundle,
    build_v7_feature_bundle,
    feature_schema_hash,
    validate_role_allowlist,
)
from external_features_gbdt_v6 import load_contract as load_external_contract
from evaluate_source_quality_gbdt_v7 import load_frozen_phase0a_contract
from train_gbdt_backbone_v3 import actual_model_objective, objective_matches
from train_gbdt_candidates_v2 import best_iteration, clip_kwh, coerce_numeric_frame
from train_gbdt_weight_sweep_v3 import (
    WeightSweepSpec,
    fit_fold_weights,
    fit_weighted_model,
)
from validation_gbdt_v3 import (
    FOLD_SCHEMA_VERSION,
    assert_oof_keys,
    canonical_sha256,
    expected_oof_keys,
    oof_key_fingerprint,
    rolling_fold_definitions,
)
from weights_gbdt_v3 import WeightPolicy


CATALOG_VERSION = "gbdt_v7_expert_catalog_v1"
SEED_VERSION = "gbdt_v7_expert_catalog_seed_v1"
ANCHOR_ARTIFACT_ROOT = Path("open")
V3_ANCHOR_OOF_KEY_FINGERPRINT = (
    "25382f80b81c835dbfedf4713ce8375014cc9598d4cc74159db2d42c18dce100"
)
READY = "READY"
BLOCKED_SOURCE_UNAVAILABLE = "BLOCKED_SOURCE_UNAVAILABLE"
FORECAST_TIME_COLUMN = "forecast_kst_dtm"
OOF_COLUMNS = (
    "target",
    "fold_id",
    FORECAST_TIME_COLUMN,
    "actual",
    "prediction",
    "capacity",
)
LOCAL_TEST_COLUMNS = (FORECAST_TIME_COLUMN, *TARGET_COLS)
HEX_SHA256 = re.compile(r"^[0-9a-f]{64}$")
OPEN_METEO_TOKENS = ("open_meteo", "open-meteo", "open meteo", "openmeteo")


def _reject_open_meteo(value: object, label: str) -> None:
    serialized = str(value).lower()
    if any(token in serialized for token in OPEN_METEO_TOKENS):
        raise ValueError(f"Open-Meteo is forbidden in V7 {label}")


def _read_json(path: Path) -> dict[str, Any]:
    path = Path(path)
    _reject_open_meteo(path, "path")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path} must contain a JSON object")
    _reject_open_meteo(payload, "JSON")
    return payload


def _expected_seed() -> dict[str, Any]:
    return {
        "version": SEED_VERSION,
        "anchor_lgb_run_id": "lgb_spatial_l1_mixed_a225_b025_v3",
        "fold_schema": FOLD_SCHEMA_VERSION,
        "family": "lightgbm",
        "objective": "regression_l1",
        "max_estimators": 1400,
        "learning_rate": 0.035,
        "weight_policy": {"kind": "mixed", "alpha": 2.25, "beta": 0.25},
        "roles": [
            {"run_id": "gbdt_v7_gfs_lgb", "role": "P_gfs_lgb"},
            {"run_id": "gbdt_v7_ldaps_lgb", "role": "P_ldaps_lgb"},
            {"run_id": "gbdt_v7_gfs_ext_lgb", "role": "P_gfs_ext_lgb"},
            {"run_id": "gbdt_v7_ldaps_ext_lgb", "role": "P_ldaps_ext_lgb"},
            {"run_id": "gbdt_v7_ext_only_lgb", "role": "P_ext_only_lgb"},
        ],
        "local_test_artifact_name": "test_predictions.parquet",
        "submission_output_allowed": False,
    }


def load_expert_catalog_seed(path: Path) -> dict[str, Any]:
    """Load the frozen Task-5 seed and reject any semantic drift."""

    payload = _read_json(Path(path))
    if payload != _expected_seed():
        raise ValueError("V7 expert catalog seed does not match the frozen contract")
    roles = payload["roles"]
    run_ids = [str(row["run_id"]) for row in roles]
    role_names = [str(row["role"]) for row in roles]
    if len(run_ids) != len(set(run_ids)) or len(role_names) != len(set(role_names)):
        raise ValueError("V7 expert catalog seed contains duplicate run/role IDs")
    if "P_both_lgb" in role_names:
        raise ValueError("P_both_lgb is a reused anchor role, not a new candidate")
    return deepcopy(payload)


def _anchor_paths(run_id: str) -> tuple[Path, Path]:
    model_dir = Path(ANCHOR_ARTIFACT_ROOT) / f"{run_id}_models"
    return model_dir / "candidate_config.json", model_dir / "oof_predictions.csv"


def _validate_anchor_contract(
    seed: Mapping[str, Any],
) -> tuple[str, pd.DataFrame]:
    run_id = str(seed["anchor_lgb_run_id"])
    config_path, oof_path = _anchor_paths(run_id)
    if not config_path.is_file() or not oof_path.is_file():
        raise FileNotFoundError(
            f"Missing V3 anchor config/OOF artifacts for {run_id}"
        )
    config = _read_json(config_path)
    candidate = config.get("candidate")
    if not isinstance(candidate, Mapping):
        raise ValueError("V3 anchor config lacks candidate contract")
    expected_candidate = {
        "run_id": run_id,
        "family": seed["family"],
        "objective": seed["objective"],
        "max_estimators": seed["max_estimators"],
        "learning_rate": seed["learning_rate"],
        "policy": seed["weight_policy"],
    }
    mismatches = {
        key: (candidate.get(key), expected)
        for key, expected in expected_candidate.items()
        if candidate.get(key) != expected
    }
    if mismatches:
        raise ValueError(f"V3 anchor candidate contract mismatch: {mismatches}")
    if config.get("fold_schema_version") != seed["fold_schema"]:
        raise ValueError("V3 anchor fold schema contract mismatch")
    declared = str(config.get("oof_key_fingerprint", ""))
    if declared != V3_ANCHOR_OOF_KEY_FINGERPRINT:
        raise ValueError("V3 anchor OOF key fingerprint contract mismatch")
    oof = pd.read_csv(oof_path, encoding="utf-8-sig")
    required = ["target", "fold_id", FORECAST_TIME_COLUMN]
    if not set(required).issubset(oof.columns):
        raise ValueError("V3 anchor OOF lacks key columns")
    if oof.duplicated(required).any():
        raise ValueError("V3 anchor OOF contains duplicate keys")
    actual = oof_key_fingerprint(oof)
    if actual != declared:
        raise ValueError("V3 anchor OOF key fingerprint does not match artifact bytes")
    return actual, oof.loc[:, required].copy()


def _planned_fit_budget(role_count: int) -> dict[str, int]:
    target_role_count = role_count * len(TARGET_COLS)
    source_outer = target_role_count * 3
    replay_outer = len(rolling_fold_definitions())
    return {
        "artifact_runs_total": role_count + 1,
        "reused_anchor_roles": 1,
        "reused_anchor_artifact_runs": 0,
        "new_source_expert_roles": role_count,
        "masked_replay_controls": 1,
        "source_expert_outer_fold_fits": source_outer,
        "masked_replay_outer_fold_fits": replay_outer,
        "outer_fold_fits": source_outer + replay_outer,
        "source_expert_final_refits": target_role_count,
        "masked_replay_final_refits": 0,
        "final_refits": target_role_count,
    }


def _validate_phase0_budget(
    phase0_decision: Mapping[str, Any], seed: Mapping[str, Any]
) -> dict[str, int]:
    roles = [str(row["role"]) for row in seed["roles"]]
    role_budget = phase0_decision.get("phase1_role_budget")
    if not isinstance(role_budget, Mapping):
        raise ValueError("Phase 0 decision lacks phase1 role budget")
    if role_budget.get("reused_zero_run_roles") != ["P_both_lgb"]:
        raise ValueError("Phase 0 reused anchor role budget mismatch")
    if role_budget.get("new_source_expert_roles") != roles:
        raise ValueError("Phase 0 new source expert role budget mismatch")
    if role_budget.get("masked_replay_control_roles") != [
        "P_both_masked_replay_control"
    ]:
        raise ValueError("Phase 0 masked replay role budget mismatch")
    expected = _planned_fit_budget(len(roles))
    actual = phase0_decision.get("fit_budget")
    if actual != expected:
        raise ValueError(
            f"Phase 0 fit budget mismatch: expected={expected}, actual={actual}"
        )
    return expected


def _normalized_boolean(series: pd.Series, label: str) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.astype(bool)
    mapped = series.astype(str).str.strip().str.lower().map(
        {"true": True, "false": False}
    )
    if mapped.isna().any():
        raise ValueError(f"{label} must contain strict booleans")
    return mapped.astype(bool)


def _validated_selection(source_selection: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(source_selection, pd.DataFrame):
        raise ValueError("source_selection must be a DataFrame")
    required = {
        "target",
        "source_id",
        "independence_family",
        "eligible_for_fallback",
    }
    missing = required.difference(source_selection.columns)
    if missing:
        raise ValueError(
            "source selection is missing columns: " + ", ".join(sorted(missing))
        )
    selection = source_selection.copy()
    _reject_open_meteo(selection.astype(str).to_dict("records"), "source selection")
    selection["target"] = selection["target"].astype(str)
    selection["source_id"] = (
        selection["source_id"].astype(str).str.strip().str.lower()
    )
    selection["independence_family"] = selection["independence_family"].astype(str)
    selection["eligible_for_fallback"] = _normalized_boolean(
        selection["eligible_for_fallback"], "eligible_for_fallback"
    )
    if not set(selection["target"]).issubset(TARGET_COLS):
        raise ValueError("source selection contains an unknown target")
    if selection.duplicated(["target", "source_id"]).any():
        raise ValueError("source selection contains duplicate target/source rows")
    for row in selection.loc[selection["eligible_for_fallback"]].itertuples(
        index=False
    ):
        expected_family = INDEPENDENCE_FAMILY_BY_SOURCE.get(str(row.source_id))
        if expected_family is None:
            raise ValueError(f"eligible source is unsupported: {row.source_id}")
        if str(row.independence_family) != expected_family:
            raise ValueError(
                f"eligible source family mismatch: {row.target}/{row.source_id}"
            )
    return selection


def _clean_optional_text(value: object) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    text = str(value).strip()
    return "" if text.lower() == "nan" else text


def _validated_manifest(
    feature_manifest: pd.DataFrame,
    eligible_by_target: Mapping[str, set[str]],
) -> pd.DataFrame:
    if not isinstance(feature_manifest, pd.DataFrame):
        raise ValueError("feature_manifest must be a DataFrame")
    columns = set(feature_manifest.columns)
    expected_columns = set(MANIFEST_COLUMNS)
    if columns != expected_columns:
        raise ValueError(
            "feature manifest requires exact canonical columns; "
            f"missing={sorted(expected_columns - columns)}, "
            f"extra={sorted(columns - expected_columns)}"
        )
    manifest = feature_manifest.loc[:, MANIFEST_COLUMNS].copy()
    _reject_open_meteo(manifest.astype(str).to_dict("records"), "feature manifest")
    identity = ["role", "target", "feature"]
    if manifest[identity].isna().any().any():
        raise ValueError("feature manifest contains null identity fields")
    if manifest.duplicated(identity).any():
        raise ValueError("feature manifest contains duplicate role/target/features")
    if not set(manifest["role"].astype(str)).issubset(ROLE_ALLOWLISTS):
        raise ValueError("feature manifest contains an unknown role")
    if not set(manifest["target"].astype(str)).issubset(TARGET_COLS):
        raise ValueError("feature manifest contains an unknown target")

    pair_hash_counts = manifest.groupby(["role", "target"])[
        "schema_hash"
    ].nunique(dropna=False)
    if (pair_hash_counts != 1).any():
        raise ValueError("feature manifest role/target schema hash mismatch")
    if not manifest["schema_hash"].astype(str).map(HEX_SHA256.fullmatch).map(bool).all():
        raise ValueError("feature manifest contains an invalid schema hash")

    for row in manifest.itertuples(index=False):
        role = str(row.role)
        target = str(row.target)
        tokens = frozenset(
            token.strip()
            for token in str(row.source_lineage).split("|")
            if token.strip()
        )
        if not tokens:
            raise ValueError(f"{role}/{target}/{row.feature} has empty lineage")
        allowed = ROLE_ALLOWLISTS[role]
        external_tokens = sorted(
            token for token in tokens if token.startswith("EXTERNAL:")
        )
        unauthorized = {
            token
            for token in tokens
            if not token.startswith("EXTERNAL:") and token not in allowed
        }
        if unauthorized:
            raise ValueError(
                f"{role}/{target}/{row.feature} violates role lineage allowlist"
            )
        source_id = _clean_optional_text(row.external_source_id).lower()
        family = _clean_optional_text(row.independence_family)
        if external_tokens or "EXTERNAL" in tokens:
            if (
                "EXTERNAL" not in tokens
                or len(external_tokens) != 1
                or tokens != frozenset({"EXTERNAL", external_tokens[0]})
            ):
                raise ValueError("feature manifest has ambiguous external lineage")
            lineage_source = external_tokens[0].split(":", 1)[1].strip().lower()
            expected_family = INDEPENDENCE_FAMILY_BY_SOURCE.get(lineage_source)
            if source_id != lineage_source or family != expected_family:
                raise ValueError("feature manifest external provenance mismatch")
            if lineage_source not in eligible_by_target.get(target, set()):
                raise ValueError(
                    f"feature manifest source is not eligible for {target}: {lineage_source}"
                )
            if family == "ECMWF_FAMILY" and target != "kpx_group_3":
                raise ValueError("ECMWF features are restricted to kpx_group_3")
        elif source_id or family:
            raise ValueError("non-external feature has external provenance metadata")
    return manifest


def feature_lineage_content_sha256(feature_manifest: pd.DataFrame) -> str:
    """Hash every canonical lineage field so publication cannot rebaseline drift."""

    columns = set(feature_manifest.columns)
    expected_columns = set(MANIFEST_COLUMNS)
    if columns != expected_columns:
        raise ValueError(
            "feature lineage hash requires exact canonical columns; "
            f"missing={sorted(expected_columns - columns)}, "
            f"extra={sorted(columns - expected_columns)}"
        )
    canonical = feature_manifest.loc[:, MANIFEST_COLUMNS].copy().sort_values(
        ["role", "target", "feature"], kind="stable"
    )
    if canonical.duplicated(["role", "target", "feature"]).any():
        raise ValueError("feature lineage hash contains duplicate feature identities")
    text_columns = [
        column
        for column in MANIFEST_COLUMNS
        if column not in {"train_missing_rate", "test_missing_rate"}
    ]
    for column in text_columns:
        canonical[column] = canonical[column].map(_clean_optional_text)
    for column in ("train_missing_rate", "test_missing_rate"):
        values = pd.to_numeric(canonical[column], errors="coerce")
        if values.isna().any() or (~values.between(0.0, 1.0)).any():
            raise ValueError(f"feature lineage hash has invalid {column}")
        canonical[column] = values.astype(float)
    return canonical_sha256(canonical.reset_index(drop=True).to_dict("records"))


def _target_pair_contract(
    role: str, target: str, manifest: pd.DataFrame
) -> tuple[str, str | None, list[str]]:
    pair = manifest.loc[
        manifest["role"].astype(str).eq(role)
        & manifest["target"].astype(str).eq(target)
    ]
    if pair.empty:
        return BLOCKED_SOURCE_UNAVAILABLE, None, []
    lineage_tokens = {
        token.strip()
        for lineage in pair["source_lineage"].astype(str)
        for token in lineage.split("|")
        if token.strip()
    }
    required_primary = None
    if role.startswith("P_gfs"):
        required_primary = "GFS"
    elif role.startswith("P_ldaps"):
        required_primary = "LDAPS"
    requires_external = "ext" in role
    external_sources = sorted(
        {
            _clean_optional_text(value).lower()
            for value in pair["external_source_id"]
            if _clean_optional_text(value)
        }
    )
    if required_primary is not None and required_primary not in lineage_tokens:
        return BLOCKED_SOURCE_UNAVAILABLE, None, external_sources
    if requires_external and not external_sources:
        return BLOCKED_SOURCE_UNAVAILABLE, None, []
    return READY, str(pair["schema_hash"].iloc[0]), external_sources


def _artifact_paths(run_id: str) -> dict[str, str]:
    run_dir = Path("reports/artifacts") / run_id
    return {
        "oof": str(run_dir / "oof_predictions.parquet"),
        "metrics": str(run_dir / "fold_metrics.csv"),
        "lineage": str(run_dir / "feature_lineage.csv"),
        "config": str(run_dir / "candidate_config.json"),
        "test": str(run_dir / "test_predictions.parquet"),
        "models": str(run_dir / "models"),
    }


def _executable_fit_budget(
    candidates: Sequence[Mapping[str, Any]], planned: Mapping[str, int]
) -> dict[str, int]:
    active_candidates = sum(bool(row["target_scope"]) for row in candidates)
    active_target_roles = sum(len(row["target_scope"]) for row in candidates)
    source_outer = active_target_roles * 3
    result = {
        "artifact_runs_total": active_candidates
        + int(planned["masked_replay_controls"]),
        "reused_anchor_roles": int(planned["reused_anchor_roles"]),
        "reused_anchor_artifact_runs": int(
            planned["reused_anchor_artifact_runs"]
        ),
        "new_source_expert_roles": active_candidates,
        "masked_replay_controls": int(planned["masked_replay_controls"]),
        "source_expert_outer_fold_fits": source_outer,
        "masked_replay_outer_fold_fits": int(
            planned["masked_replay_outer_fold_fits"]
        ),
        "outer_fold_fits": source_outer
        + int(planned["masked_replay_outer_fold_fits"]),
        "source_expert_final_refits": active_target_roles,
        "masked_replay_final_refits": int(
            planned["masked_replay_final_refits"]
        ),
        "final_refits": active_target_roles
        + int(planned["masked_replay_final_refits"]),
    }
    for key, value in result.items():
        if value > int(planned[key]):
            raise ValueError(f"Executable catalog exceeds Phase 0 fit budget: {key}")
    return result


def finalize_expert_catalog(
    seed: Mapping[str, Any],
    phase0_decision: Mapping[str, Any],
    source_selection: pd.DataFrame,
    feature_manifest: pd.DataFrame,
) -> dict[str, Any]:
    """Finalize five source experts without using natural-evidence readiness."""

    if dict(seed) != _expected_seed():
        raise ValueError("V7 expert seed does not match the frozen contract")
    if not isinstance(phase0_decision, Mapping):
        raise ValueError("phase0_decision must be a mapping")
    _reject_open_meteo(phase0_decision, "Phase 0 decision")
    planned_budget = _validate_phase0_budget(phase0_decision, seed)
    anchor_oof_fingerprint, anchor_oof_keys = _validate_anchor_contract(seed)
    selection = _validated_selection(source_selection)
    eligible_by_target = {
        target: set(
            selection.loc[
                selection["target"].eq(target)
                & selection["eligible_for_fallback"],
                "source_id",
            ].astype(str)
        )
        for target in TARGET_COLS
    }
    manifest = _validated_manifest(feature_manifest, eligible_by_target)

    candidates: list[dict[str, Any]] = []
    for seed_row in seed["roles"]:
        run_id = str(seed_row["run_id"])
        role = str(seed_row["role"])
        target_status: dict[str, str] = {}
        feature_hashes: dict[str, str] = {}
        external_sources: dict[str, list[str]] = {}
        target_scope: list[str] = []
        for target in TARGET_COLS:
            status, schema_hash, pair_sources = _target_pair_contract(
                role, target, manifest
            )
            target_status[target] = status
            external_sources[target] = pair_sources
            if status == READY:
                if schema_hash is None:
                    raise ValueError(f"{role}/{target} READY without schema hash")
                target_scope.append(target)
                feature_hashes[target] = schema_hash
        scope_oof_keys = anchor_oof_keys.loc[
            anchor_oof_keys["target"].astype(str).isin(target_scope)
        ]
        scope_oof_fingerprint = oof_key_fingerprint(scope_oof_keys)
        candidates.append(
            {
                "run_id": run_id,
                "role": role,
                "family": seed["family"],
                "objective": seed["objective"],
                "max_estimators": seed["max_estimators"],
                "learning_rate": seed["learning_rate"],
                "weight_policy": deepcopy(seed["weight_policy"]),
                "target_scope": target_scope,
                "target_status": target_status,
                "blocked_targets": [
                    target
                    for target in TARGET_COLS
                    if target_status[target] == BLOCKED_SOURCE_UNAVAILABLE
                ],
                "feature_schema_hashes": feature_hashes,
                "external_sources": external_sources,
                "anchor_oof_key_fingerprint": anchor_oof_fingerprint,
                "scope_oof_key_fingerprint": scope_oof_fingerprint,
                "local_test_artifact_name": seed["local_test_artifact_name"],
                "submission_output_allowed": False,
                "artifact_paths": _artifact_paths(run_id),
            }
        )
    if "P_both_lgb" in {str(row["role"]) for row in candidates}:
        raise ValueError("P_both_lgb must not be a new source candidate")
    fit_budget = _executable_fit_budget(candidates, planned_budget)
    catalog: dict[str, Any] = {
        "version": CATALOG_VERSION,
        "seed_version": seed["version"],
        "anchor_lgb_run_id": seed["anchor_lgb_run_id"],
        "anchor_oof_key_fingerprint": anchor_oof_fingerprint,
        "fold_schema": seed["fold_schema"],
        "candidates": candidates,
        "fit_budget": fit_budget,
        "planned_fit_budget": dict(planned_budget),
        "feature_lineage_content_sha256": feature_lineage_content_sha256(
            manifest
        ),
        "local_test_artifact_name": seed["local_test_artifact_name"],
        "submission_output_allowed": False,
        "state": (
            "READY"
            if any(row["target_scope"] for row in candidates)
            else "CLOSED_NO_USABLE_FALLBACK_SOURCE"
        ),
    }
    catalog["catalog_sha256"] = canonical_sha256(catalog)
    return catalog


def source_expert_spec(catalog_row: Mapping[str, Any]) -> WeightSweepSpec:
    if str(catalog_row.get("role", "")) not in ROLE_ALLOWLISTS:
        raise ValueError("Unknown V7 source expert role")
    if str(catalog_row.get("family", "")) != "lightgbm":
        raise ValueError("V7 source experts must use LightGBM")
    if str(catalog_row.get("objective", "")) != "regression_l1":
        raise ValueError("V7 source experts must use regression_l1")
    policy = catalog_row.get("weight_policy")
    if policy != {"kind": "mixed", "alpha": 2.25, "beta": 0.25}:
        raise ValueError("V7 source experts require mixed A2.25/B0.25 weights")
    if int(catalog_row.get("max_estimators", -1)) != 1400:
        raise ValueError("V7 source experts require max_estimators=1400")
    if not math.isclose(
        float(catalog_row.get("learning_rate", math.nan)), 0.035
    ):
        raise ValueError("V7 source experts require learning_rate=0.035")
    run_id = str(catalog_row.get("run_id", ""))
    if not run_id:
        raise ValueError("V7 source expert lacks run_id")
    return WeightSweepSpec(
        run_id=run_id,
        run_name=f"GBDT V7 source expert {catalog_row['role']}",
        family="lightgbm",
        objective="regression_l1",
        feature_family=str(catalog_row["role"]),
        max_estimators=1400,
        learning_rate=0.035,
        policy=WeightPolicy(kind="mixed", alpha=2.25, beta=0.25),
    )


def write_local_test_predictions(
    frame: pd.DataFrame,
    path: Path,
    *,
    parquet_writer_fn: Callable[[pd.DataFrame, Path], None] | None = None,
) -> None:
    writer = parquet_writer_fn or _default_parquet_writer
    _write_local_test_predictions_with(frame, path, writer)


def fold_model_path(models_dir: Path, target: str, fold_id: str) -> Path:
    if target not in TARGET_COLS:
        raise ValueError(f"Unknown target for fold model: {target}")
    valid_fold_ids = {
        fold.fold_id
        for fold in rolling_fold_definitions()
        if fold.target == target
    }
    if fold_id not in valid_fold_ids:
        raise ValueError(f"Unknown fold for {target}: {fold_id}")
    return Path(models_dir) / f"{target}_{fold_id}.txt"


def final_model_path(models_dir: Path, target: str) -> Path:
    if target not in TARGET_COLS:
        raise ValueError(f"Unknown target for final model: {target}")
    return Path(models_dir) / f"{target}_final.txt"


def _save_lightgbm_model(model: Any, path: Path) -> None:
    if path.suffix != ".txt":
        raise ValueError("V7 LightGBM models must use .txt")
    booster = getattr(model, "booster_", None)
    if booster is None or not callable(getattr(booster, "save_model", None)):
        raise ValueError("trained LightGBM model lacks a saveable booster")
    path.parent.mkdir(parents=True, exist_ok=True)
    booster.save_model(str(path))


def _default_parquet_writer(frame: pd.DataFrame, path: Path) -> None:
    frame.to_parquet(path, index=False)


def _write_local_test_predictions_with(
    frame: pd.DataFrame,
    path: Path,
    parquet_writer_fn: Callable[[pd.DataFrame, Path], None],
) -> None:
    """Apply the public schema gate, with injectable serialization for tests."""

    path = Path(path)
    _reject_open_meteo(path, "test prediction path")
    if path.name != "test_predictions.parquet":
        raise ValueError("local predictions must be named test_predictions.parquet")
    if list(frame.columns) != list(LOCAL_TEST_COLUMNS):
        raise ValueError(
            "local test schema must be forecast_kst_dtm and exactly three targets; "
            "actual is forbidden"
        )
    normalized = frame.copy()
    normalized[FORECAST_TIME_COLUMN] = pd.to_datetime(
        normalized[FORECAST_TIME_COLUMN], errors="raise"
    )
    if normalized[FORECAST_TIME_COLUMN].isna().any() or normalized[
        FORECAST_TIME_COLUMN
    ].duplicated().any():
        raise ValueError("local test predictions contain invalid forecast keys")
    for target in TARGET_COLS:
        values = pd.to_numeric(normalized[target], errors="coerce")
        if (values.notna() & ~np.isfinite(values)).any():
            raise ValueError(f"local test predictions contain invalid {target}")
        normalized[target] = values
    path.parent.mkdir(parents=True, exist_ok=True)
    parquet_writer_fn(normalized, path)


def _manifest_external_provenance(
    tokens: frozenset[str],
) -> tuple[str, str]:
    external_tokens = sorted(
        token for token in tokens if token.startswith("EXTERNAL:")
    )
    if not external_tokens and "EXTERNAL" not in tokens:
        return "", ""
    if (
        "EXTERNAL" not in tokens
        or len(external_tokens) != 1
        or tokens != frozenset({"EXTERNAL", external_tokens[0]})
    ):
        raise ValueError("bundle has ambiguous external lineage")
    source_id = external_tokens[0].split(":", 1)[1].strip().lower()
    family = INDEPENDENCE_FAMILY_BY_SOURCE.get(source_id)
    if family is None:
        raise ValueError(f"bundle has unknown external source lineage: {source_id}")
    return source_id, family


def _reconcile_manifest_pair(
    *,
    role: str,
    target: str,
    train: pd.DataFrame,
    test: pd.DataFrame,
    role_frames: Any,
    bundle_lineage: Mapping[str, Any],
    manifest: pd.DataFrame,
    catalog_row: Mapping[str, Any],
    schema_hash: str,
) -> None:
    columns = tuple(train.columns)
    if role_frames.columns.get(target) != columns:
        raise ValueError(f"{role}/{target} declared feature column order mismatch")
    pair = manifest.loc[
        manifest["role"].astype(str).eq(role)
        & manifest["target"].astype(str).eq(target)
    ].copy()
    if pair["feature"].astype(str).duplicated().any():
        raise ValueError(f"{role}/{target} lineage manifest has duplicate features")
    if set(pair["feature"].astype(str)) != set(columns) or len(pair) != len(columns):
        raise ValueError(f"{role}/{target} lineage manifest feature set mismatch")

    actual_lineage: dict[str, frozenset[str]] = {}
    for column in columns:
        raw_tokens = bundle_lineage.get(column)
        if raw_tokens is None:
            raise ValueError(f"{role}/{target}/{column} lacks bundle lineage")
        tokens = frozenset(str(token) for token in raw_tokens)
        if not tokens:
            raise ValueError(f"{role}/{target}/{column} has empty bundle lineage")
        actual_lineage[column] = tokens

    declared_external = catalog_row.get("external_sources", {})
    if declared_external is not None and not isinstance(declared_external, Mapping):
        raise ValueError("catalog external source contract must be a mapping")
    eligible_sources = set(
        str(source).strip().lower()
        for source in (declared_external or {}).get(target, [])
    )
    validate_role_allowlist(
        list(columns),
        actual_lineage,
        ROLE_ALLOWLISTS[role],
        eligible_external_sources=(
            eligible_sources if "EXTERNAL" in ROLE_ALLOWLISTS[role] else None
        ),
    )

    actual_external_sources: set[str] = set()
    indexed = pair.set_index(pair["feature"].astype(str), drop=False)
    for column in columns:
        row = indexed.loc[column]
        if isinstance(row, pd.DataFrame):
            raise ValueError(f"{role}/{target}/{column} has duplicate manifest rows")
        tokens = actual_lineage[column]
        expected_lineage = "|".join(sorted(tokens))
        if str(row["source_lineage"]) != expected_lineage:
            raise ValueError(f"{role}/{target}/{column} manifest lineage mismatch")
        if str(row["dtype"]) != str(train.dtypes[column]) or str(
            train.dtypes[column]
        ) != str(test.dtypes[column]):
            raise ValueError(f"{role}/{target}/{column} manifest dtype mismatch")
        if str(row["schema_hash"]) != schema_hash:
            raise ValueError(f"{role}/{target}/{column} manifest schema hash mismatch")
        source_id, family = _manifest_external_provenance(tokens)
        if source_id:
            actual_external_sources.add(source_id)
            if family == "ECMWF_FAMILY" and target != "kpx_group_3":
                raise ValueError("ECMWF features are restricted to kpx_group_3")
        if (
            _clean_optional_text(row["external_source_id"]).lower() != source_id
            or _clean_optional_text(row["independence_family"]) != family
        ):
            raise ValueError(
                f"{role}/{target}/{column} manifest source/family provenance mismatch"
            )
    if declared_external and actual_external_sources != eligible_sources:
        raise ValueError(f"{role}/{target} catalog/manifest external provenance mismatch")


def _validated_training_context(
    catalog_row: Mapping[str, Any],
    feature_bundle: V7FeatureBundle,
    expected_anchor_oof_fingerprint: str,
) -> tuple[
    WeightSweepSpec,
    list[str],
    pd.DataFrame,
    Any,
    pd.DataFrame,
    pd.DataFrame,
]:
    spec = source_expert_spec(catalog_row)
    if (
        catalog_row.get("anchor_oof_key_fingerprint")
        != expected_anchor_oof_fingerprint
    ):
        raise ValueError("source expert catalog does not use the expected anchor OOF keys")
    declared_paths = catalog_row.get("artifact_paths")
    if declared_paths is not None and declared_paths != _artifact_paths(spec.run_id):
        raise ValueError("source expert artifact path contract mismatch")
    if catalog_row.get("submission_output_allowed") is not False:
        raise ValueError("V7 source expert submission output must be disabled")
    if catalog_row.get("local_test_artifact_name") != "test_predictions.parquet":
        raise ValueError("V7 local test artifact contract mismatch")
    target_scope = [str(target) for target in catalog_row.get("target_scope", [])]
    if target_scope != [target for target in TARGET_COLS if target in target_scope]:
        raise ValueError("V7 target scope must be a unique canonical-order subset")
    if not target_scope:
        raise ValueError("source expert has no READY target-role pairs")
    statuses = catalog_row.get("target_status")
    if not isinstance(statuses, Mapping) or any(
        statuses.get(target) != READY for target in target_scope
    ):
        raise ValueError("source expert target scope contains a blocked target")
    role = str(catalog_row["role"])
    roles = getattr(feature_bundle, "roles", None)
    if not isinstance(roles, Mapping) or role not in roles:
        raise ValueError(f"feature bundle lacks role: {role}")
    role_frames = roles[role]
    labels = getattr(feature_bundle, "labels", None)
    sample_keys = getattr(feature_bundle, "sample_keys", None)
    lineage = getattr(feature_bundle, "lineage", None)
    manifest = getattr(feature_bundle, "lineage_manifest", None)
    if not isinstance(labels, pd.DataFrame) or not {
        FORECAST_TIME_COLUMN,
        *TARGET_COLS,
    }.issubset(labels.columns):
        raise ValueError("feature bundle labels have invalid schema")
    if not isinstance(sample_keys, pd.DataFrame) or FORECAST_TIME_COLUMN not in sample_keys:
        raise ValueError("feature bundle sample keys have invalid schema")
    if not isinstance(lineage, Mapping) or not isinstance(manifest, pd.DataFrame):
        raise ValueError("feature bundle lacks lineage contracts")
    missing_manifest_columns = set(MANIFEST_COLUMNS).difference(manifest.columns)
    if missing_manifest_columns:
        raise ValueError(
            "feature bundle manifest is missing columns: "
            + ", ".join(sorted(missing_manifest_columns))
        )
    labels = labels.loc[:, [FORECAST_TIME_COLUMN, *TARGET_COLS]].copy()
    labels[FORECAST_TIME_COLUMN] = pd.to_datetime(
        labels[FORECAST_TIME_COLUMN], errors="raise"
    )
    if labels[FORECAST_TIME_COLUMN].isna().any() or labels[
        FORECAST_TIME_COLUMN
    ].duplicated().any():
        raise ValueError("training labels contain invalid forecast keys")
    sample = sample_keys.loc[:, [FORECAST_TIME_COLUMN]].copy()
    sample[FORECAST_TIME_COLUMN] = pd.to_datetime(
        sample[FORECAST_TIME_COLUMN], errors="raise"
    )
    if sample[FORECAST_TIME_COLUMN].isna().any() or sample[
        FORECAST_TIME_COLUMN
    ].duplicated().any():
        raise ValueError("sample keys contain invalid forecast keys")
    declared_hashes = catalog_row.get("feature_schema_hashes")
    if not isinstance(declared_hashes, Mapping) or set(declared_hashes) != set(
        target_scope
    ):
        raise ValueError("catalog feature schema hash target scope mismatch")
    for target in target_scope:
        train = role_frames.train.get(target)
        test = role_frames.test.get(target)
        if not isinstance(train, pd.DataFrame) or not isinstance(test, pd.DataFrame):
            raise ValueError(f"feature bundle lacks {role}/{target} matrices")
        if len(train) != len(labels) or len(test) != len(sample):
            raise ValueError(f"{role}/{target} feature row count mismatch")
        if tuple(train.columns) != tuple(test.columns):
            raise ValueError(f"{role}/{target} train/test schema order mismatch")
        if any(str(train.dtypes[c]) != str(test.dtypes[c]) for c in train.columns):
            raise ValueError(f"{role}/{target} train/test dtype mismatch")
        actual_hash = feature_schema_hash(train, lineage)
        bundle_hash = role_frames.schema_hash.get(target)
        if actual_hash != bundle_hash or actual_hash != declared_hashes.get(target):
            raise ValueError(f"{role}/{target} feature schema hash mismatch")
        _reconcile_manifest_pair(
            role=role,
            target=target,
            train=train,
            test=test,
            role_frames=role_frames,
            bundle_lineage=lineage,
            manifest=manifest,
            catalog_row=catalog_row,
            schema_hash=actual_hash,
        )
    full_expected = expected_oof_keys(labels)
    if oof_key_fingerprint(full_expected) != expected_anchor_oof_fingerprint:
        raise ValueError("feature bundle full OOF keys differ from anchor contract")
    expected = full_expected.loc[
        full_expected["target"].isin(target_scope)
    ].reset_index(drop=True)
    expected_scope_fingerprint = oof_key_fingerprint(expected)
    if (
        catalog_row.get("scope_oof_key_fingerprint")
        != expected_scope_fingerprint
    ):
        raise ValueError("source expert OOF key fingerprint differs from anchor contract")
    return spec, target_scope, labels, role_frames, sample, expected


def _train_source_expert_in_directory(
    catalog_row: Mapping[str, Any],
    feature_bundle: V7FeatureBundle,
    run_dir: Path,
    *,
    fit_model_fn: Callable[..., Any] = fit_weighted_model,
    fit_weights_fn: Callable[..., tuple[np.ndarray, np.ndarray, float]] = fit_fold_weights,
    model_saver_fn: Callable[[Any, Path], None] = _save_lightgbm_model,
    parquet_writer_fn: Callable[[pd.DataFrame, Path], None] = _default_parquet_writer,
    expected_anchor_oof_fingerprint: str = V3_ANCHOR_OOF_KEY_FINGERPRINT,
) -> dict[str, Any]:
    """Train one catalog row with injectable compute/serialization boundaries.

    Catalog, feature, objective, OOF, naming, and output-schema validation remain
    mandatory even when lightweight fit or I/O doubles are injected.
    """

    (
        spec,
        target_scope,
        labels,
        role_frames,
        sample,
        expected_keys,
    ) = _validated_training_context(
        catalog_row, feature_bundle, expected_anchor_oof_fingerprint
    )
    if not all(
        callable(fn)
        for fn in (
            fit_model_fn,
            fit_weights_fn,
            model_saver_fn,
            parquet_writer_fn,
        )
    ):
        raise TypeError("trainer injection points must be callable")
    run_dir = Path(run_dir)
    if run_dir.exists() and any(run_dir.iterdir()):
        raise FileExistsError(f"source expert run directory is not empty: {run_dir}")
    paths = {
        "oof": run_dir / "oof_predictions.parquet",
        "metrics": run_dir / "fold_metrics.csv",
        "lineage": run_dir / "feature_lineage.csv",
        "config": run_dir / "candidate_config.json",
        "test": run_dir / "test_predictions.parquet",
        "models": run_dir / "models",
    }
    run_dir.mkdir(parents=True, exist_ok=True)
    paths["models"].mkdir()
    oof_parts: list[pd.DataFrame] = []
    metric_rows: list[dict[str, Any]] = []
    final_predictions = sample.copy()
    final_iterations: dict[str, int] = {}
    actual_objectives: dict[str, str] = {}

    for target in target_scope:
        x_train = coerce_numeric_frame(role_frames.train[target])
        x_test = coerce_numeric_frame(role_frames.test[target].loc[:, x_train.columns])
        iterations: list[int] = []
        for fold in [
            item for item in rolling_fold_definitions() if item.target == target
        ]:
            train_mask = (
                labels[target].notna()
                & labels[FORECAST_TIME_COLUMN].ge(fold.train_start)
                & labels[FORECAST_TIME_COLUMN].lt(fold.train_end)
            )
            valid_mask = (
                labels[target].notna()
                & labels[FORECAST_TIME_COLUMN].ge(fold.valid_start)
                & labels[FORECAST_TIME_COLUMN].lt(fold.valid_end)
            )
            if not train_mask.any() or not valid_mask.any():
                raise ValueError(f"{target}/{fold.fold_id} has an empty fit/valid fold")
            y_fit = labels.loc[train_mask, target]
            y_valid = labels.loc[valid_mask, target]
            fit_weights, valid_weights, normalization = fit_weights_fn(
                y_fit, y_valid, target, spec.policy
            )
            model = fit_model_fn(
                spec=spec,
                target=target,
                x_fit=x_train.loc[train_mask],
                y_fit=y_fit / CAPACITY_KWH[target],
                x_valid=x_train.loc[valid_mask],
                y_valid=y_valid / CAPACITY_KWH[target],
                n_estimators=spec.max_estimators,
                early_stopping=True,
                sample_weight_fit=fit_weights,
                sample_weight_valid=valid_weights,
            )
            actual_objective = actual_model_objective(model, spec.family)
            if not objective_matches(spec.objective, actual_objective, spec.family):
                raise ValueError(
                    f"{target}/{fold.fold_id} objective mismatch: {actual_objective}"
                )
            actual_objectives[target] = actual_objective
            iteration = best_iteration(model, spec.max_estimators)
            iterations.append(iteration)
            prediction_cf = np.asarray(
                model.predict(x_train.loc[valid_mask]), dtype=float
            )
            if prediction_cf.shape != (int(valid_mask.sum()),) or not np.isfinite(
                prediction_cf
            ).all():
                raise ValueError(f"{target}/{fold.fold_id} produced invalid predictions")
            prediction = clip_kwh(
                prediction_cf * CAPACITY_KWH[target], target, "capacity"
            )
            actual = y_valid.to_numpy(dtype=float)
            oof_parts.append(
                pd.DataFrame(
                    {
                        "target": target,
                        "fold_id": fold.fold_id,
                        FORECAST_TIME_COLUMN: labels.loc[
                            valid_mask, FORECAST_TIME_COLUMN
                        ].to_numpy(),
                        "actual": actual,
                        "prediction": prediction,
                        "capacity": float(CAPACITY_KWH[target]),
                    }
                )
            )
            metric_rows.append(
                {
                    "run_id": spec.run_id,
                    "target": target,
                    "fold_id": fold.fold_id,
                    "train_rows": int(train_mask.sum()),
                    "valid_rows": int(valid_mask.sum()),
                    "best_iteration": int(iteration),
                    "weight_kind": spec.policy.kind,
                    "weight_alpha": spec.policy.alpha,
                    "weight_beta": spec.policy.beta,
                    "train_weight_normalization_mean": float(normalization),
                    "mae_kwh": float(np.mean(np.abs(prediction - actual))),
                    "weighted_eval_mae_cf": float(
                        np.average(
                            np.abs(
                                prediction_cf
                                - actual / float(CAPACITY_KWH[target])
                            ),
                            weights=valid_weights,
                        )
                    ),
                }
            )
            model_saver_fn(
                model, fold_model_path(paths["models"], target, fold.fold_id)
            )

        final_iteration = max(80, int(np.median(iterations)))
        final_iterations[target] = final_iteration
        full_mask = labels[target].notna()
        y_full = labels.loc[full_mask, target]
        final_weights, _, _ = fit_weights_fn(
            y_full, y_full, target, spec.policy
        )
        final_model = fit_model_fn(
            spec=spec,
            target=target,
            x_fit=x_train.loc[full_mask],
            y_fit=y_full / CAPACITY_KWH[target],
            x_valid=None,
            y_valid=None,
            n_estimators=final_iteration,
            early_stopping=False,
            sample_weight_fit=final_weights,
            sample_weight_valid=None,
        )
        final_objective = actual_model_objective(final_model, spec.family)
        if not objective_matches(spec.objective, final_objective, spec.family):
            raise ValueError(f"{target} final objective mismatch: {final_objective}")
        test_cf = np.asarray(final_model.predict(x_test), dtype=float)
        if test_cf.shape != (len(x_test),) or not np.isfinite(test_cf).all():
            raise ValueError(f"{target} final model produced invalid predictions")
        final_predictions[target] = clip_kwh(
            test_cf * CAPACITY_KWH[target], target, "capacity"
        )
        model_saver_fn(final_model, final_model_path(paths["models"], target))

    for target in TARGET_COLS:
        if target not in final_predictions:
            final_predictions[target] = np.nan
    final_predictions = final_predictions.loc[:, LOCAL_TEST_COLUMNS]
    oof = pd.concat(oof_parts, ignore_index=True).loc[:, OOF_COLUMNS]
    oof = oof.sort_values(
        ["target", "fold_id", FORECAST_TIME_COLUMN], kind="stable"
    ).reset_index(drop=True)
    assert_oof_keys(oof, expected_keys)
    actual_fingerprint = oof_key_fingerprint(oof)
    if actual_fingerprint != catalog_row["scope_oof_key_fingerprint"]:
        raise ValueError("trained source expert OOF key fingerprint mismatch")
    parquet_writer_fn(oof, paths["oof"])
    pd.DataFrame(metric_rows).to_csv(paths["metrics"], index=False)
    role = str(catalog_row["role"])
    lineage = feature_bundle.lineage_manifest.loc[
        feature_bundle.lineage_manifest["role"].astype(str).eq(role)
        & feature_bundle.lineage_manifest["target"].astype(str).isin(target_scope),
        MANIFEST_COLUMNS,
    ].sort_values(["role", "target", "feature"], kind="stable")
    lineage.to_csv(paths["lineage"], index=False)
    _write_local_test_predictions_with(
        final_predictions, paths["test"], parquet_writer_fn
    )
    config = {
        "version": CATALOG_VERSION,
        "run_id": spec.run_id,
        "role": role,
        "family": spec.family,
        "objective": spec.objective,
        "max_estimators": spec.max_estimators,
        "learning_rate": spec.learning_rate,
        "weight_policy": deepcopy(catalog_row["weight_policy"]),
        "target_scope": target_scope,
        "feature_schema_hashes": deepcopy(catalog_row["feature_schema_hashes"]),
        "fold_schema": FOLD_SCHEMA_VERSION,
        "anchor_oof_key_fingerprint": catalog_row[
            "anchor_oof_key_fingerprint"
        ],
        "scope_oof_key_fingerprint": actual_fingerprint,
        "actual_model_objectives": actual_objectives,
        "final_n_estimators": final_iterations,
        "fit_budget": {
            "artifact_runs": 1,
            "outer_fold_fits": len(target_scope) * 3,
            "final_refits": len(target_scope),
        },
        "submission_output_allowed": False,
        "local_test_artifact_name": "test_predictions.parquet",
    }
    paths["config"].write_text(
        json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return {
        "run_id": spec.run_id,
        "role": role,
        "target_scope": target_scope,
        "paths": {key: str(value) for key, value in paths.items()},
        "fit_budget": config["fit_budget"],
    }


def _run_artifact_paths(run_dir: Path) -> dict[str, Path]:
    return {
        "oof": run_dir / "oof_predictions.parquet",
        "metrics": run_dir / "fold_metrics.csv",
        "lineage": run_dir / "feature_lineage.csv",
        "config": run_dir / "candidate_config.json",
        "test": run_dir / "test_predictions.parquet",
        "models": run_dir / "models",
    }


def _validate_staged_run(
    run_dir: Path,
    catalog_row: Mapping[str, Any],
    target_scope: Sequence[str],
) -> None:
    paths = _run_artifact_paths(run_dir)
    expected_entries = {path.name for path in paths.values()}
    actual_entries = {path.name for path in run_dir.iterdir()}
    if actual_entries != expected_entries:
        raise ValueError("staged source expert has an invalid artifact set")
    for key in ("oof", "metrics", "lineage", "config", "test"):
        if not paths[key].is_file() or paths[key].stat().st_size == 0:
            raise ValueError(f"staged source expert lacks a valid {key} artifact")
    if not paths["models"].is_dir():
        raise ValueError("staged source expert lacks models directory")
    expected_models = {
        fold_model_path(paths["models"], target, fold.fold_id).name
        for target in target_scope
        for fold in rolling_fold_definitions()
        if fold.target == target
    } | {
        final_model_path(paths["models"], target).name for target in target_scope
    }
    actual_models = {
        path.name for path in paths["models"].iterdir() if path.is_file()
    }
    if actual_models != expected_models:
        raise ValueError("staged source expert model artifact set mismatch")
    if any(not path.stat().st_size for path in paths["models"].iterdir()):
        raise ValueError("staged source expert contains an empty model")
    metrics = pd.read_csv(paths["metrics"], encoding="utf-8-sig")
    if len(metrics) != len(target_scope) * 3:
        raise ValueError("staged source expert fold metric count mismatch")
    lineage = pd.read_csv(paths["lineage"], encoding="utf-8-sig")
    if lineage.empty or not set(MANIFEST_COLUMNS).issubset(lineage.columns):
        raise ValueError("staged source expert lineage artifact mismatch")
    config = _read_json(paths["config"])
    if (
        config.get("run_id") != catalog_row.get("run_id")
        or config.get("role") != catalog_row.get("role")
        or config.get("target_scope") != list(target_scope)
        or config.get("anchor_oof_key_fingerprint")
        != catalog_row.get("anchor_oof_key_fingerprint")
        or config.get("scope_oof_key_fingerprint")
        != catalog_row.get("scope_oof_key_fingerprint")
    ):
        raise ValueError("staged source expert config contract mismatch")
    forbidden = [
        path
        for path in run_dir.rglob("*.csv")
        if path.name == "submission.csv" or path.name.endswith("_submit.csv")
    ]
    if forbidden:
        raise ValueError("staged source expert contains submission output")


def train_source_expert(
    catalog_row: Mapping[str, Any],
    feature_bundle: V7FeatureBundle,
    output_root: Path,
    *,
    fit_model_fn: Callable[..., Any] = fit_weighted_model,
    fit_weights_fn: Callable[..., tuple[np.ndarray, np.ndarray, float]] = fit_fold_weights,
    model_saver_fn: Callable[[Any, Path], None] = _save_lightgbm_model,
    parquet_writer_fn: Callable[[pd.DataFrame, Path], None] = _default_parquet_writer,
    expected_anchor_oof_fingerprint: str = V3_ANCHOR_OOF_KEY_FINGERPRINT,
) -> dict[str, Any]:
    """Stage one complete source-expert run and atomically publish it."""

    spec, target_scope, *_ = _validated_training_context(
        catalog_row, feature_bundle, expected_anchor_oof_fingerprint
    )
    if not all(
        callable(fn)
        for fn in (
            fit_model_fn,
            fit_weights_fn,
            model_saver_fn,
            parquet_writer_fn,
        )
    ):
        raise TypeError("trainer injection points must be callable")
    output_root = Path(output_root)
    _reject_open_meteo(output_root, "training output root")
    artifact_root = output_root / "reports/artifacts"
    canonical_run_dir = artifact_root / spec.run_id
    if canonical_run_dir.exists():
        raise FileExistsError(
            f"source expert run directory already exists: {canonical_run_dir}"
        )
    artifact_root.mkdir(parents=True, exist_ok=True)
    staging_run_dir = Path(
        tempfile.mkdtemp(
            prefix=f".{spec.run_id}.", suffix=".tmp", dir=artifact_root
        )
    )
    try:
        result = _train_source_expert_in_directory(
            catalog_row,
            feature_bundle,
            staging_run_dir,
            fit_model_fn=fit_model_fn,
            fit_weights_fn=fit_weights_fn,
            model_saver_fn=model_saver_fn,
            parquet_writer_fn=parquet_writer_fn,
            expected_anchor_oof_fingerprint=expected_anchor_oof_fingerprint,
        )
        _validate_staged_run(staging_run_dir, catalog_row, target_scope)
        if canonical_run_dir.exists():
            raise FileExistsError(
                f"source expert run directory appeared during staging: {canonical_run_dir}"
            )
        os.replace(staging_run_dir, canonical_run_dir)
    except BaseException:
        shutil.rmtree(staging_run_dir, ignore_errors=True)
        raise
    canonical_paths = _run_artifact_paths(canonical_run_dir)
    result["paths"] = {
        key: str(value) for key, value in canonical_paths.items()
    }
    return result


def _write_catalog(catalog: Mapping[str, Any], path: Path) -> None:
    path = Path(path)
    _reject_open_meteo(path, "catalog output path")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(catalog, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Finalize/train GBDT V7 source experts")
    parser.add_argument("--catalog")
    parser.add_argument("--contract")
    parser.add_argument("--external-contract")
    parser.add_argument("--data-dir", default="open")
    parser.add_argument("--output-root", default=".")
    parser.add_argument(
        "--roles",
        help="Optional comma-separated execution subset from the frozen catalog.",
    )
    parser.add_argument("--phase0-decision")
    parser.add_argument("--source-selection")
    parser.add_argument("--feature-lineage")
    parser.add_argument("--catalog-seed")
    parser.add_argument("--output-catalog")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if args.catalog:
        for label, value in vars(args).items():
            if isinstance(value, str):
                _reject_open_meteo(value, f"CLI {label}")
        catalog = _read_json(Path(args.catalog))
        catalog_without_hash = deepcopy(catalog)
        declared_catalog_sha256 = catalog_without_hash.pop("catalog_sha256", None)
        if declared_catalog_sha256 != canonical_sha256(catalog_without_hash):
            raise ValueError("V7 expert execution catalog SHA256 mismatch")
        if catalog.get("version") != CATALOG_VERSION:
            raise ValueError("V7 expert execution catalog version is invalid")
        if catalog.get("submission_output_allowed") is not False:
            raise ValueError("V7 source expert submission output must remain disabled")
        candidates = catalog.get("candidates")
        if not isinstance(candidates, list):
            raise ValueError("V7 expert execution catalog lacks candidates")
        if any(not isinstance(row, Mapping) for row in candidates):
            raise ValueError("V7 expert execution catalog contains an invalid candidate")
        requested_roles: set[str] | None = None
        if args.roles:
            requested = [role.strip() for role in args.roles.split(",") if role.strip()]
            if not requested or len(requested) != len(set(requested)):
                raise ValueError("--roles must contain unique non-empty role names")
            catalog_roles = {str(row.get("role", "")) for row in candidates}
            unknown = sorted(set(requested).difference(catalog_roles))
            if unknown:
                raise ValueError(f"--roles are absent from frozen catalog: {unknown}")
            requested_roles = set(requested)
        active = [
            row
            for row in candidates
            if bool(row.get("target_scope"))
            and (
                requested_roles is None
                or str(row.get("role", "")) in requested_roles
            )
        ]
        if not active:
            print(
                json.dumps(
                    {
                        "version": CATALOG_VERSION,
                        "state": (
                            "CLOSED_NO_USABLE_FALLBACK_SOURCE"
                            if requested_roles is None
                            else "CLOSED_NO_SELECTED_ACTIVE_ROLE"
                        ),
                        "trained_run_ids": [],
                    },
                    ensure_ascii=False,
                    sort_keys=True,
                    allow_nan=False,
                )
            )
            return 0
        required_training = {
            "--contract": args.contract,
            "--source-selection": args.source_selection,
            "--external-contract": args.external_contract,
        }
        missing_training = [
            flag for flag, value in required_training.items() if not value
        ]
        if missing_training:
            parser.error(
                "training mode missing required arguments: "
                + ", ".join(missing_training)
            )
        contract = load_frozen_phase0a_contract(Path(args.contract))
        source_selection_path = Path(args.source_selection)
        actual_selection_sha256 = hashlib.sha256(
            source_selection_path.read_bytes()
        ).hexdigest()
        if contract.get("source_selection_sha256") != actual_selection_sha256:
            raise ValueError("V7 source selection SHA256 mismatch")
        selection = pd.read_csv(source_selection_path, encoding="utf-8-sig")
        external_contract = load_external_contract(Path(args.external_contract))
        bundle = build_v7_feature_bundle(
            Path(args.data_dir), external_contract, selection
        )
        actual_lineage_sha256 = feature_lineage_content_sha256(
            bundle.lineage_manifest
        )
        if catalog.get("feature_lineage_content_sha256") != actual_lineage_sha256:
            raise ValueError("V7 execution feature lineage content SHA256 mismatch")
        results = [
            train_source_expert(
                row,
                bundle,
                Path(args.output_root),
                expected_anchor_oof_fingerprint=str(
                    catalog.get(
                        "anchor_oof_key_fingerprint",
                        V3_ANCHOR_OOF_KEY_FINGERPRINT,
                    )
                ),
            )
            for row in active
        ]
        print(
            json.dumps(
                {
                    "version": CATALOG_VERSION,
                    "state": "TRAINED",
                    "trained_run_ids": [str(row["run_id"]) for row in results],
                    "results": results,
                },
                ensure_ascii=False,
                sort_keys=True,
                allow_nan=False,
            )
        )
        return 0
    required = {
        "--phase0-decision": args.phase0_decision,
        "--feature-lineage": args.feature_lineage,
        "--catalog-seed": args.catalog_seed,
        "--output-catalog": args.output_catalog,
    }
    missing = [flag for flag, value in required.items() if not value]
    if missing:
        parser.error("missing required arguments: " + ", ".join(missing))
    for label, value in vars(args).items():
        if isinstance(value, str):
            _reject_open_meteo(value, f"CLI {label}")
    phase0_path = Path(args.phase0_decision)
    selection_path = (
        Path(args.source_selection)
        if args.source_selection
        else phase0_path.with_name("gbdt_v7_external_source_selection.csv")
    )
    catalog = finalize_expert_catalog(
        load_expert_catalog_seed(Path(args.catalog_seed)),
        _read_json(phase0_path),
        pd.read_csv(selection_path, encoding="utf-8-sig"),
        pd.read_csv(Path(args.feature_lineage), encoding="utf-8-sig"),
    )
    if args.dry_run:
        print(json.dumps(catalog, ensure_ascii=False, indent=2))
        return 0
    _write_catalog(catalog, Path(args.output_catalog))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "BLOCKED_SOURCE_UNAVAILABLE",
    "final_model_path",
    "fit_fold_weights",
    "finalize_expert_catalog",
    "fold_model_path",
    "load_expert_catalog_seed",
    "main",
    "rolling_fold_definitions",
    "source_expert_spec",
    "train_source_expert",
    "write_local_test_predictions",
]
