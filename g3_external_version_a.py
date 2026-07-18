from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

import pandas as pd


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
) -> pd.DataFrame:
    if not isinstance(selection, pd.DataFrame):
        raise TypeError("selection must be a DataFrame")
    required = {
        "target",
        "source_id",
        "coverage_state",
        "cutoff_state",
        "provenance_state",
        "target_coordinate_supported",
    }
    missing = sorted(required.difference(selection.columns))
    if missing:
        raise ValueError(f"source selection is missing columns: {missing}")
    result = selection.copy(deep=True)
    result["source_available_for_target"] = (
        result["coverage_state"].eq("PASS")
        & result["cutoff_state"].eq("PASS")
        & result["provenance_state"].eq("PASS")
        & result["target_coordinate_supported"].eq(True)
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
    result["eligible_for_model"] = (
        result["source_available_for_target"]
        & result["feature_implemented_for_target"]
    )
    result["exclusion_reason"] = reasons
    return result


__all__ = [
    "G3ACandidate",
    "G3ACatalog",
    "catalog_sha256",
    "load_g3a_catalog",
    "reconcile_source_scope",
]
