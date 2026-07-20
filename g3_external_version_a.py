from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

import pandas as pd

from external_features_gbdt_v6 import augment_bundle_with_block
from features_gbdt_v2 import FeatureBundle


CATALOG_VERSION = "gbdt_g3_version_a_catalog_v1"
TARGET = "kpx_group_3"
FOLD_SCHEMA = "rolling_3fold_v3_frozen"
OPEN_METEO_TOKENS = ("open_meteo", "open-meteo", "open meteo", "openmeteo")

EXPECTED_ANCHORS = {
    "lightgbm": "lgb_spatial_l1_mixed_a225_b025_v3",
    "catboost": "cat_g3_genw_a275_v3",
    "xgboost": "xgb_g3_genw_a275_v3",
}
EXPECTED_SLOT_WEIGHTS = {"catboost": 0.60, "xgboost": 0.35, "lightgbm": 0.05}
EXPECTED_NATIVE_REPLAYS = [
    {"run_id": "g3a_lgb_native_replay", "family": "lightgbm", "blocks": []},
    {"run_id": "g3a_cat_native_replay", "family": "catboost", "blocks": []},
    {"run_id": "g3a_xgb_native_replay", "family": "xgboost", "blocks": []},
]
EXPECTED_ATOMIC_CANDIDATES = [
    {
        "run_id": "g3a_lgb_both_gefs_mean",
        "family": "lightgbm",
        "blocks": ["gefs_mean"],
    },
    {
        "run_id": "g3a_lgb_both_gefs_spread",
        "family": "lightgbm",
        "blocks": ["gefs_spread"],
    },
    {
        "run_id": "g3a_lgb_both_kma_safe",
        "family": "lightgbm",
        "blocks": ["kma_safe"],
    },
    {
        "run_id": "g3a_lgb_both_ecmwf_det",
        "family": "lightgbm",
        "blocks": ["ecmwf_det_g3"],
    },
    {
        "run_id": "g3a_lgb_both_ecmwf_enfo",
        "family": "lightgbm",
        "blocks": ["ecmwf_enfo_g3"],
    },
    {
        "run_id": "g3a_lgb_both_ecmwf_thermo",
        "family": "lightgbm",
        "blocks": ["ecmwf_thermo_g3"],
    },
]
EXPECTED_PACKAGE_CANDIDATES = [
    {
        "run_id": "g3a_lgb_both_common_external_package_control",
        "family": "lightgbm",
        "blocks": ["gefs_mean", "gefs_spread", "kma_safe"],
    },
    {
        "run_id": "g3a_lgb_both_ecmwf_det_enfo",
        "family": "lightgbm",
        "blocks": ["ecmwf_det_g3", "ecmwf_enfo_g3"],
    },
    {
        "run_id": "g3a_lgb_both_full_ext",
        "family": "lightgbm",
        "blocks": [
            "gefs_mean",
            "gefs_spread",
            "kma_safe",
            "ecmwf_det_g3",
            "ecmwf_enfo_g3",
            "ecmwf_thermo_g3",
        ],
    },
]
EXPECTED_THRESHOLDS: dict[str, Any] = {
    "exact_replay_prediction_correlation_min": 0.999999,
    "exact_replay_mean_abs_prediction_delta_kwh_max": 0.000001,
    "exact_replay_p99_abs_prediction_delta_kwh_max": 0.00001,
    "exact_replay_max_abs_prediction_delta_kwh_max": 0.0001,
    "exact_replay_score_abs_delta_max": 0.000000000001,
    "compatibility_replay_prediction_correlation_min": 0.999,
    "compatibility_replay_mean_abs_delta_capacity_fraction_max": 0.001,
    "compatibility_replay_p99_abs_delta_capacity_fraction_max": 0.005,
    "compatibility_replay_max_abs_delta_capacity_fraction_max": 0.02,
    "compatibility_replay_score_abs_delta_max": 0.0005,
    "component_score_delta_min": 0.001,
    "fixed_slot_score_delta_min": {
        "catboost": 0.0003,
        "xgboost": 0.0003,
        "lightgbm": 0.0001,
    },
    "hard_cohort_delta_min": -0.002,
    "volume_shift_abs_max": 0.05,
}
EXPECTED_HARD_COHORTS = [
    {"id": "g3_2023_11", "kind": "year_month", "value": "2023-11"},
    {"id": "g3_2024_01", "kind": "year_month", "value": "2024-01"},
    {"id": "g3_2024_12", "kind": "year_month", "value": "2024-12"},
    {
        "id": "g3_anchor_high_output",
        "kind": "anchor_predicted_cf",
        "lower": 0.70,
    },
    {
        "id": "g3_native_gap_q90",
        "kind": "history_quantile",
        "feature": "gfs_ldaps_physical_gap",
        "quantile": 0.90,
    },
]
SOURCE_BLOCKS = {
    "gefs": ("gefs_mean", "gefs_spread"),
    "kma_safe": ("kma_safe",),
    "ecmwf_det": ("ecmwf_det_g3",),
    "ecmwf_enfo": ("ecmwf_enfo_g3",),
    "ecmwf_thermo": ("ecmwf_thermo_g3",),
}
BLOCK_METADATA = {
    "gefs_mean": {
        "source_id": "gefs",
        "independence_family": "NOAA_GFS_FAMILY",
    },
    "gefs_spread": {
        "source_id": "gefs",
        "independence_family": "NOAA_GFS_FAMILY",
    },
    "kma_safe": {
        "source_id": "kma_safe",
        "independence_family": "KMA_FAMILY",
    },
    "ecmwf_det_g3": {
        "source_id": "ecmwf_det",
        "independence_family": "ECMWF_FAMILY",
    },
    "ecmwf_enfo_g3": {
        "source_id": "ecmwf_enfo",
        "independence_family": "ECMWF_FAMILY",
    },
    "ecmwf_thermo_g3": {
        "source_id": "ecmwf_thermo",
        "independence_family": "ECMWF_FAMILY",
    },
}
LINEAGE_COLUMNS = (
    "run_id",
    "target",
    "feature",
    "block_id",
    "source_id",
    "independence_family",
    "source_lineage",
    "dtype",
)
ECMWF_SHARED_FEATURES = ("v6_ecmwf_available",)
COMMON_BLOCKS = ("gefs_mean", "gefs_spread", "kma_safe")
INTERACTION_HISTORY_FOLDS = {
    "F2": "F1",
    "F3": "F1|F2",
    "FINAL": "F1|F2|F3",
}
INTERACTION_ECMWF_BLOCKS = frozenset(
    {"ecmwf_det_g3", "ecmwf_enfo_g3", "ecmwf_thermo_g3"}
)


@dataclass(frozen=True)
class G3ACandidate:
    run_id: str
    family: str
    blocks: tuple[str, ...]
    target: str = TARGET


@dataclass(frozen=True)
class G3ACatalog:
    atomic_candidates: tuple[G3ACandidate, ...]
    package_candidates: tuple[G3ACandidate, ...]
    native_replays: Mapping[str, G3ACandidate]
    slot_weights: Mapping[str, float]
    thresholds: Mapping[str, Any]

    @property
    def by_run_id(self) -> dict[str, G3ACandidate]:
        rows = (
            *self.atomic_candidates,
            *self.package_candidates,
            *self.native_replays.values(),
        )
        return {candidate.run_id: candidate for candidate in rows}


def catalog_sha256(payload: Mapping[str, Any]) -> str:
    canonical = dict(payload)
    canonical.pop("catalog_sha256", None)
    encoded = json.dumps(
        canonical,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _candidate(row: Mapping[str, Any]) -> G3ACandidate:
    return G3ACandidate(
        run_id=str(row["run_id"]),
        family=str(row["family"]),
        blocks=tuple(str(block) for block in row["blocks"]),
    )


def _validate_catalog_payload(payload: Mapping[str, Any]) -> None:
    serialized = json.dumps(payload, ensure_ascii=False, sort_keys=True).lower()
    if any(token in serialized for token in OPEN_METEO_TOKENS):
        raise ValueError("Open-Meteo is forbidden in G3 Version A")
    expected_keys = {
        "version",
        "target",
        "fold_schema",
        "anchors",
        "native_replays",
        "slot_weights",
        "atomic_candidates",
        "package_candidates",
        "thresholds",
        "hard_cohorts",
        "catalog_sha256",
    }
    if set(payload) != expected_keys:
        raise ValueError("G3 Version A catalog fields do not match the frozen schema")
    expected_hash = payload.get("catalog_sha256")
    if not isinstance(expected_hash, str) or expected_hash != catalog_sha256(payload):
        raise ValueError("G3 Version A catalog SHA256 mismatch")
    if payload.get("version") != CATALOG_VERSION:
        raise ValueError("G3 Version A catalog version mismatch")
    if payload.get("target") != TARGET:
        raise ValueError("G3 Version A catalog must remain G3-only")
    if payload.get("fold_schema") != FOLD_SCHEMA:
        raise ValueError("G3 Version A fold schema mismatch")
    if payload.get("anchors") != EXPECTED_ANCHORS:
        raise ValueError("G3 Version A anchor contract mismatch")
    if payload.get("slot_weights") != EXPECTED_SLOT_WEIGHTS:
        raise ValueError("G3 Version A slot weights mismatch")
    if payload.get("native_replays") != EXPECTED_NATIVE_REPLAYS:
        raise ValueError("G3 Version A native replay topology mismatch")
    if payload.get("atomic_candidates") != EXPECTED_ATOMIC_CANDIDATES:
        raise ValueError("G3 Version A atomic candidate topology mismatch")
    if payload.get("package_candidates") != EXPECTED_PACKAGE_CANDIDATES:
        raise ValueError("G3 Version A package candidate topology mismatch")
    if payload.get("thresholds") != EXPECTED_THRESHOLDS:
        raise ValueError("G3 Version A thresholds mismatch")
    if payload.get("hard_cohorts") != EXPECTED_HARD_COHORTS:
        raise ValueError("G3 Version A hard cohort contract mismatch")


def load_g3a_catalog(path: Path) -> G3ACatalog:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("G3 Version A catalog must be a JSON object")
    _validate_catalog_payload(payload)
    native = tuple(_candidate(row) for row in payload["native_replays"])
    result = G3ACatalog(
        atomic_candidates=tuple(
            _candidate(row) for row in payload["atomic_candidates"]
        ),
        package_candidates=tuple(
            _candidate(row) for row in payload["package_candidates"]
        ),
        native_replays=MappingProxyType(
            {candidate.family: candidate for candidate in native}
        ),
        slot_weights=MappingProxyType(dict(payload["slot_weights"])),
        thresholds=MappingProxyType(dict(payload["thresholds"])),
    )
    if len(result.by_run_id) != 12:
        raise ValueError("G3 Version A catalog contains duplicate run IDs")
    return result


def reconcile_source_scope(
    selection: pd.DataFrame,
    block_scopes: Mapping[str, Sequence[str]],
    *,
    source_audit: pd.DataFrame | None = None,
) -> pd.DataFrame:
    if not isinstance(selection, pd.DataFrame):
        raise TypeError("selection must be a DataFrame")
    required = {
        "target",
        "source_id",
        "coverage_state",
        "cutoff_state",
    }
    missing = sorted(required.difference(selection.columns))
    if missing:
        raise ValueError(f"source selection is missing columns: {missing}")
    result = selection.copy(deep=True)
    if "exclusion_reason" in result:
        result["routing_exclusion_reason"] = result["exclusion_reason"]
    base_available = result["coverage_state"].eq("PASS") & result[
        "cutoff_state"
    ].eq("PASS")
    provenance_pass = (
        result["provenance_state"].eq("PASS")
        if "provenance_state" in result
        else pd.Series(False, index=result.index, dtype=bool)
    )
    coordinate_supported = (
        result["target_coordinate_supported"].eq(True)
        if "target_coordinate_supported" in result
        else pd.Series(False, index=result.index, dtype=bool)
    )
    result["source_available_for_target"] = (
        base_available & provenance_pass & coordinate_supported
    )
    implemented: list[bool] = []
    reasons: list[str | None] = []
    for target, source in zip(result["target"], result["source_id"], strict=True):
        blocks = SOURCE_BLOCKS.get(str(source), ())
        implemented.append(
            any(str(target) in block_scopes.get(block, ()) for block in blocks)
        )
        reasons.append(None if blocks else "SOURCE_NOT_IN_G3A_MODEL_CATALOG")
    result["feature_implemented_for_target"] = implemented
    submission_allowed = pd.Series(True, index=result.index, dtype=bool)
    local_allowed: pd.Series | None = None
    if source_audit is not None:
        if not isinstance(source_audit, pd.DataFrame):
            raise TypeError("source_audit must be a DataFrame")
        audit_required = {"source_id", "local_state", "submission_state"}
        audit_missing = sorted(audit_required.difference(source_audit.columns))
        if audit_missing:
            raise ValueError(f"source audit is missing columns: {audit_missing}")
        if source_audit["source_id"].astype(str).duplicated().any():
            raise ValueError("source audit contains duplicate source_id")
        audit = source_audit.set_index(source_audit["source_id"].astype(str))
        source_ids = result["source_id"].astype(str)
        result["local_state"] = source_ids.map(audit["local_state"])
        result["submission_state"] = source_ids.map(audit["submission_state"])
        local_allowed = result["local_state"].eq(
            "ELIGIBLE_FOR_LOCAL_EXPERIMENT"
        )
        submission_allowed = result["submission_state"].eq(
            "ELIGIBLE_FOR_SUBMISSION"
        )
    result["eligible_for_model"] = (
        result["source_available_for_target"]
        & result["feature_implemented_for_target"]
        & submission_allowed
    )
    result["eligible_for_local_model"] = (
        result["eligible_for_model"]
        if local_allowed is None
        else base_available & result["feature_implemented_for_target"] & local_allowed
    )
    result["exclusion_reason"] = reasons
    return result


def interaction_fold_plan(
    selection: pd.DataFrame,
) -> dict[str, tuple[str, ...]]:
    if not isinstance(selection, pd.DataFrame):
        raise TypeError("selection must be a DataFrame")
    required = {"evaluation_fold", "history_folds", "selected_block"}
    missing = sorted(required.difference(selection.columns))
    if missing:
        raise ValueError(f"interaction selection is missing columns: {missing}")
    if selection.empty:
        raise ValueError("interaction selection must not be empty")
    result: dict[str, tuple[str, ...]] = {}
    for fold_id, expected_history in INTERACTION_HISTORY_FOLDS.items():
        rows = selection.loc[selection["evaluation_fold"].eq(fold_id)]
        if len(rows) != 1:
            raise ValueError(
                f"{fold_id} must have exactly one frozen interaction selection"
            )
        row = rows.iloc[0]
        history = row["history_folds"]
        if pd.isna(history) or str(history) != expected_history:
            raise ValueError(
                f"{fold_id} history_folds must equal {expected_history}"
            )
        block = row["selected_block"]
        if pd.isna(block) or str(block) not in INTERACTION_ECMWF_BLOCKS:
            raise ValueError(
                f"{fold_id} selected ECMWF block is empty or unauthorized"
            )
        result[fold_id] = (*COMMON_BLOCKS, str(block))
    return result


def clone_feature_bundle(bundle: FeatureBundle) -> FeatureBundle:
    train_targets = set(bundle.x_train)
    if set(bundle.x_test) != train_targets or set(bundle.feature_columns) != train_targets:
        raise ValueError("FeatureBundle target dictionaries do not align")
    return FeatureBundle(
        base=bundle.base,
        x_train={target: frame.copy(deep=True) for target, frame in bundle.x_train.items()},
        x_test={target: frame.copy(deep=True) for target, frame in bundle.x_test.items()},
        feature_columns={
            target: list(columns) for target, columns in bundle.feature_columns.items()
        },
        audit=deepcopy(bundle.audit),
    )


def _frame_fingerprint(frame: pd.DataFrame) -> str:
    digest = hashlib.sha256()
    schema = json.dumps(
        {
            "columns": [str(column) for column in frame.columns],
            "dtypes": [str(dtype) for dtype in frame.dtypes],
            "attrs": frame.attrs,
        },
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    digest.update(schema)
    digest.update(pd.util.hash_pandas_object(frame, index=True).values.tobytes())
    return digest.hexdigest()


def fingerprint_bundle(bundle: FeatureBundle) -> str:
    payload: dict[str, Any] = {
        "x_train": {
            target: _frame_fingerprint(bundle.x_train[target])
            for target in sorted(bundle.x_train)
        },
        "x_test": {
            target: _frame_fingerprint(bundle.x_test[target])
            for target in sorted(bundle.x_test)
        },
        "feature_columns": {
            target: [str(column) for column in bundle.feature_columns[target]]
            for target in sorted(bundle.feature_columns)
        },
        "audit": bundle.audit,
    }
    for name in ("train_df", "test_df", "spatial_metadata"):
        frame = getattr(bundle.base, name, None)
        if isinstance(frame, pd.DataFrame):
            payload[f"base_{name}"] = _frame_fingerprint(frame)
    for name in ("train_spatial", "test_spatial"):
        frames = getattr(bundle.base, name, None)
        if isinstance(frames, Mapping):
            payload[f"base_{name}"] = {
                str(target): _frame_fingerprint(frame)
                for target, frame in sorted(frames.items())
            }
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _drop_shared_ecmwf_features(
    bundle: FeatureBundle,
) -> tuple[FeatureBundle, dict[str, tuple[pd.Series, pd.Series]]]:
    working = clone_feature_bundle(bundle)
    saved: dict[str, tuple[pd.Series, pd.Series]] = {}
    for feature in ECMWF_SHARED_FEATURES:
        if feature not in working.x_train[TARGET]:
            continue
        if feature not in working.x_test[TARGET]:
            raise ValueError(f"shared ECMWF feature lacks test counterpart: {feature}")
        saved[feature] = (
            working.x_train[TARGET][feature].copy(),
            working.x_test[TARGET][feature].copy(),
        )
        working.x_train[TARGET] = working.x_train[TARGET].drop(columns=feature)
        working.x_test[TARGET] = working.x_test[TARGET].drop(columns=feature)
        working.feature_columns[TARGET] = [
            column
            for column in working.feature_columns[TARGET]
            if column != feature
        ]
    return working, saved


def _augment_candidate_block(
    bundle: FeatureBundle,
    block_id: str,
    contract: Mapping[str, Any],
) -> FeatureBundle:
    if block_id.startswith("ecmwf_"):
        working, saved = _drop_shared_ecmwf_features(bundle)
    else:
        working, saved = bundle, {}
    result = augment_bundle_with_block(working, block_id, (TARGET,), contract)
    for feature, (train_before, test_before) in saved.items():
        if feature not in result.x_train[TARGET] or feature not in result.x_test[TARGET]:
            raise ValueError(f"shared ECMWF feature was not rebuilt: {feature}")
        if not train_before.equals(result.x_train[TARGET][feature]) or not test_before.equals(
            result.x_test[TARGET][feature]
        ):
            raise ValueError(f"shared ECMWF availability collision: {feature}")
    return result


def build_g3a_bundle(
    base_bundle: FeatureBundle,
    candidate: G3ACandidate,
    contract: Mapping[str, Any],
) -> FeatureBundle:
    if candidate.target != TARGET:
        raise ValueError("G3 Version A candidates must be G3-only")
    unauthorized = [block for block in candidate.blocks if block not in BLOCK_METADATA]
    if unauthorized:
        raise ValueError(f"G3 Version A candidate has unauthorized blocks: {unauthorized}")
    result = clone_feature_bundle(base_bundle)
    lineage: list[dict[str, Any]] = []
    block_audits: list[dict[str, Any]] = []
    for block_id in candidate.blocks:
        before = tuple(result.x_train[TARGET].columns)
        result = _augment_candidate_block(result, block_id, contract)
        after = tuple(result.x_train[TARGET].columns)
        if after != tuple(result.x_test[TARGET].columns):
            raise ValueError(f"{block_id}/{TARGET} train/test feature schema mismatch")
        if len(after) != len(set(after)):
            raise ValueError(f"{block_id}/{TARGET} created duplicate feature columns")
        added = [feature for feature in after if feature not in before]
        if not added:
            raise ValueError(f"{block_id}/{TARGET} added no disjoint features")
        metadata = BLOCK_METADATA[block_id]
        source_id = str(metadata["source_id"])
        for feature in added:
            lineage.append(
                {
                    "run_id": candidate.run_id,
                    "target": TARGET,
                    "feature": str(feature),
                    "block_id": block_id,
                    "source_id": source_id,
                    "independence_family": str(metadata["independence_family"]),
                    "source_lineage": f"EXTERNAL|EXTERNAL:{source_id}",
                    "dtype": str(result.x_train[TARGET][feature].dtype),
                }
            )
        block_audits.extend(deepcopy(result.audit.get("v6_external_blocks", [])))
    columns = tuple(result.x_train[TARGET].columns)
    if not any(name.startswith("gfs_") for name in columns):
        raise ValueError("GFS lineage was removed from a both-source candidate")
    if not any(name.startswith("ldaps_") for name in columns):
        raise ValueError("LDAPS lineage was removed from a both-source candidate")
    audit = deepcopy(result.audit)
    audit["v6_external_blocks"] = block_audits
    audit["g3a_feature_lineage"] = lineage
    audit["g3a_candidate"] = {
        "run_id": candidate.run_id,
        "target": candidate.target,
        "blocks": list(candidate.blocks),
    }
    return FeatureBundle(
        base=result.base,
        x_train=result.x_train,
        x_test=result.x_test,
        feature_columns=result.feature_columns,
        audit=audit,
    )


def feature_lineage_rows(
    bundle: FeatureBundle,
    candidate: G3ACandidate,
) -> pd.DataFrame:
    raw = bundle.audit.get("g3a_feature_lineage")
    if not isinstance(raw, list):
        raise ValueError("G3 Version A bundle lacks explicit feature lineage")
    frame = pd.DataFrame(raw, columns=LINEAGE_COLUMNS)
    if candidate.blocks and frame.empty:
        raise ValueError("G3 Version A external candidate has empty feature lineage")
    if not frame.empty:
        if set(frame["run_id"].astype(str)) != {candidate.run_id}:
            raise ValueError("G3 Version A lineage run ID mismatch")
        if set(frame["target"].astype(str)) != {candidate.target}:
            raise ValueError("G3 Version A lineage target mismatch")
        if not set(frame["block_id"].astype(str)).issubset(set(candidate.blocks)):
            raise ValueError("G3 Version A lineage block mismatch")
        missing = sorted(
            set(frame["feature"].astype(str)).difference(
                bundle.x_train[candidate.target].columns
            )
        )
        if missing:
            raise ValueError(f"G3 Version A lineage features are absent: {missing}")
    return frame


__all__ = [
    "COMMON_BLOCKS",
    "G3ACandidate",
    "G3ACatalog",
    "build_g3a_bundle",
    "catalog_sha256",
    "clone_feature_bundle",
    "feature_lineage_rows",
    "fingerprint_bundle",
    "interaction_fold_plan",
    "load_g3a_catalog",
    "reconcile_source_scope",
]
