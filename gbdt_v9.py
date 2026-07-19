from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping


_TARGETS = ("kpx_group_1", "kpx_group_2", "kpx_group_3")
_STAGES = ("F1", "F2", "F3")
_RUN_ID_PATTERN = re.compile(r"[a-z0-9][a-z0-9_-]*")

_EXPECTED_CONTRACT: dict[str, Any] = {
    "version": "gbdt_v9_contract_v1",
    "fold_schema": "rolling_3fold_v3_frozen",
    "cutoff": {
        "timezone": "Asia/Seoul",
        "operational_hour": 14,
        "day_offset": -1,
        "strict": True,
    },
    "surface_gate": {
        "total_min": 0.0003,
        "ficr_min": 0.0,
        "one_minus_nmae_min": -0.0003,
        "worst_target_min": -0.001,
        "volume_abs_max": 0.05,
    },
    "standalone_gate": {
        "f2_total_min": 0.0,
        "f3_total_min": 0.0,
        "pooled_total_min": 0.0005,
        "pooled_ficr_alternative_min": 0.001,
        "per_fold_ficr_min": -0.0006,
        "worst_target_min": -0.001,
        "volume_abs_max": 0.05,
    },
    "portfolio_gate": {
        "f2_total_min": 0.0,
        "f3_total_min": 0.0,
        "pooled_total_min": 0.0003,
        "pooled_ficr_min": 0.0,
        "worst_target_min": -0.0005,
        "worst_hard_cohort_min": -0.001,
        "volume_abs_max": 0.05,
    },
    "confirmation_hold": {
        "portfolio_total_max": -0.0002,
        "ficr_max": -0.0004,
        "worst_hard_cohort_max": -0.001,
    },
    "feature_caps": {
        "kma_compact": 96,
        "gefs": 48,
        "ecmwf_det": 36,
        "interaction": 64,
        "mos": 6,
    },
    "budgets": {
        "artifact_runs": 8,
        "generation_outer_fits": 72,
        "mos_auxiliary_prepromotion_fits": 12,
    },
    "closure_states": [
        "CLOSED_NATIVE_REPLAY_FAILED",
        "CLOSED_NO_SOURCE_FUSION_GAIN",
        "CLOSED_NO_F3_CONFIRMATION",
        "CLOSED_NO_ENSEMBLE_GAIN",
        "HOLD_PROVENANCE",
        "PROMOTE_V9_LGB_SLOT",
    ],
}

_CANDIDATE_KEYS = frozenset(
    {
        "candidate_id",
        "run_id",
        "status",
        "blocks",
        "target_blocks",
        "conditional_parents",
    }
)
_THRESHOLD_FIELDS = (
    "surface_gate",
    "standalone_gate",
    "portfolio_gate",
    "confirmation_hold",
)


@dataclass(frozen=True)
class V9Contract:
    version: str
    fold_schema: str
    cutoff: Mapping[str, Any]
    surface_gate: Mapping[str, float]
    standalone_gate: Mapping[str, float]
    portfolio_gate: Mapping[str, float]
    confirmation_hold: Mapping[str, float]
    feature_caps: Mapping[str, int]
    budgets: Mapping[str, int]
    closure_states: tuple[str, ...]
    config_sha256: str


@dataclass(frozen=True)
class V9Candidate:
    candidate_id: str
    run_id: str
    status: str
    blocks: tuple[str, ...]
    target_blocks: Mapping[str, tuple[str, ...]]
    conditional_parents: tuple[str, ...]


@dataclass(frozen=True)
class V9Catalog:
    version: str
    fold_schema: str
    candidates: tuple[V9Candidate, ...]
    config_sha256: str

    def by_id(self, candidate_id: str) -> V9Candidate:
        matches = tuple(
            candidate
            for candidate in self.candidates
            if candidate.run_id == candidate_id
            or candidate.candidate_id == candidate_id
        )
        if len(matches) != 1:
            raise KeyError(f"unknown V9 candidate ID: {candidate_id}")
        return matches[0]


@dataclass(frozen=True)
class StageAccess:
    catalog_run_ids: tuple[str, ...]
    f1_selected_run_id: str | None = None
    pooled_f1_f2_selected_run_id: str | None = None

    def __post_init__(self) -> None:
        run_ids = tuple(self.catalog_run_ids)
        if not run_ids:
            raise ValueError("at least one catalog run ID is required")
        for run_id in run_ids:
            _require_catalog_run_id(run_id)
        if len(run_ids) != len(set(run_ids)):
            raise ValueError("catalog run IDs must be unique")
        object.__setattr__(self, "catalog_run_ids", run_ids)
        for label, selected in (
            ("F1 selection", self.f1_selected_run_id),
            ("pooled F1+F2 selection", self.pooled_f1_f2_selected_run_id),
        ):
            if selected is None:
                continue
            _require_catalog_run_id(selected)
            if selected not in run_ids:
                raise ValueError(f"{label} must be a frozen catalog run ID")


def canonical_sha256(payload: Mapping[str, Any]) -> str:
    if not isinstance(payload, Mapping):
        raise TypeError("canonical payload must be a mapping")
    canonical = {
        key: value for key, value in payload.items() if key != "config_sha256"
    }
    encoded = json.dumps(
        canonical,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _deep_freeze(value: Any) -> Any:
    if type(value) is dict:
        return MappingProxyType(
            {key: _deep_freeze(item) for key, item in value.items()}
        )
    if type(value) is list:
        return tuple(_deep_freeze(item) for item in value)
    return value


def _load_json_object(path: Path, *, label: str) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if type(payload) is not dict:
        raise ValueError(f"{label} must be a JSON object")
    return payload


def _require_exact_keys(
    payload: Mapping[str, Any], expected: set[str] | frozenset[str], *, label: str
) -> None:
    actual = set(payload)
    unknown = sorted(actual - set(expected))
    missing = sorted(set(expected) - actual)
    if unknown:
        raise ValueError(f"{label} contains unknown keys: {unknown}")
    if missing:
        raise ValueError(f"{label} is missing keys: {missing}")


def _validate_types(actual: Any, expected: Any, *, label: str, path: str = "") -> None:
    if type(actual) is not type(expected):
        location = path or "root"
        raise ValueError(
            f"{label} field {location} must be {type(expected).__name__}"
        )
    if type(expected) is dict:
        _require_exact_keys(
            actual,
            set(expected),
            label=f"{label} field {path or 'root'}",
        )
        for key, expected_value in expected.items():
            child = f"{path}.{key}" if path else key
            _validate_types(actual[key], expected_value, label=label, path=child)
    elif type(expected) is list:
        if len(actual) != len(expected):
            raise ValueError(f"{label} field {path} has the wrong length")
        for index, (actual_value, expected_value) in enumerate(zip(actual, expected)):
            _validate_types(
                actual_value,
                expected_value,
                label=label,
                path=f"{path}[{index}]",
            )


def _validate_self_hash(payload: Mapping[str, Any], *, label: str) -> None:
    supplied = payload.get("config_sha256")
    if type(supplied) is not str or supplied != canonical_sha256(payload):
        raise ValueError(f"{label} canonical SHA-256 mismatch")


def load_v9_contract(path: Path) -> V9Contract:
    payload = _load_json_object(path, label="V9 contract")
    _require_exact_keys(
        payload,
        set(_EXPECTED_CONTRACT) | {"config_sha256"},
        label="V9 contract",
    )
    for field in _THRESHOLD_FIELDS:
        value = payload.get(field)
        if type(value) is not dict:
            raise ValueError(f"V9 contract {field} must be a JSON object")
        _require_exact_keys(
            value,
            set(_EXPECTED_CONTRACT[field]),
            label=f"V9 contract {field}",
        )
    unhashed = {
        key: value for key, value in payload.items() if key != "config_sha256"
    }
    _validate_types(unhashed, _EXPECTED_CONTRACT, label="V9 contract")
    _validate_self_hash(payload, label="V9 contract")
    if unhashed != _EXPECTED_CONTRACT:
        raise ValueError("V9 contract does not match frozen V9 values")
    return V9Contract(
        version=payload["version"],
        fold_schema=payload["fold_schema"],
        cutoff=_deep_freeze(payload["cutoff"]),
        surface_gate=_deep_freeze(payload["surface_gate"]),
        standalone_gate=_deep_freeze(payload["standalone_gate"]),
        portfolio_gate=_deep_freeze(payload["portfolio_gate"]),
        confirmation_hold=_deep_freeze(payload["confirmation_hold"]),
        feature_caps=_deep_freeze(payload["feature_caps"]),
        budgets=_deep_freeze(payload["budgets"]),
        closure_states=tuple(payload["closure_states"]),
        config_sha256=payload["config_sha256"],
    )


def _contains_forbidden_source_token(value: Any) -> bool:
    if type(value) is str:
        normalized = re.sub(r"[^a-z0-9]+", "", value.casefold())
        return "openmeteo" in normalized
    if type(value) is list:
        return any(_contains_forbidden_source_token(item) for item in value)
    if type(value) is dict:
        return any(
            _contains_forbidden_source_token(key)
            or _contains_forbidden_source_token(item)
            for key, item in value.items()
        )
    return False


def _validate_candidate_shape(payload: Mapping[str, Any], *, index: int) -> None:
    label = f"V9 candidate {index}"
    _require_exact_keys(payload, _CANDIDATE_KEYS, label=label)
    for key in ("candidate_id", "run_id", "status"):
        if type(payload[key]) is not str:
            raise ValueError(f"{label} {key} must be str")
    _require_catalog_run_id(payload["run_id"])
    for key in ("blocks", "conditional_parents"):
        if type(payload[key]) is not list or any(
            type(value) is not str for value in payload[key]
        ):
            raise ValueError(f"{label} {key} must be a list of strings")
    target_blocks = payload["target_blocks"]
    if type(target_blocks) is not dict:
        raise ValueError(f"{label} target_blocks must be a JSON object")
    _require_exact_keys(
        target_blocks,
        set(_TARGETS),
        label=f"{label} target_blocks",
    )
    for target, blocks in target_blocks.items():
        if type(blocks) is not list or any(
            type(block) is not str for block in blocks
        ):
            raise ValueError(
                f"{label} target_blocks.{target} must be a list of strings"
            )


def _expected_catalog() -> dict[str, Any]:
    return {
        "version": "gbdt_v9_candidate_catalog_v1",
        "fold_schema": "rolling_3fold_v3_frozen",
        "candidates": [
            {
                "candidate_id": "C0",
                "run_id": "v9_lgb_native_replay",
                "status": "control",
                "blocks": [],
                "target_blocks": {target: [] for target in _TARGETS},
                "conditional_parents": [],
            },
            {
                "candidate_id": "C1",
                "run_id": "v9_lgb_official_only_control",
                "status": "surface_control",
                "blocks": [],
                "target_blocks": {target: [] for target in _TARGETS},
                "conditional_parents": [],
            },
            {
                "candidate_id": "C2",
                "run_id": "v9_lgb_kma_compact",
                "status": "predeclared",
                "blocks": ["kma_compact"],
                "target_blocks": {target: ["kma_compact"] for target in _TARGETS},
                "conditional_parents": [],
            },
            {
                "candidate_id": "C3",
                "run_id": "v9_lgb_kma_gefs",
                "status": "predeclared",
                "blocks": ["kma_compact", "gefs"],
                "target_blocks": {
                    target: ["kma_compact", "gefs"] for target in _TARGETS
                },
                "conditional_parents": [],
            },
            {
                "candidate_id": "C4",
                "run_id": "v9_lgb_full_source",
                "status": "predeclared",
                "blocks": ["kma_compact", "gefs", "ecmwf_det"],
                "target_blocks": {
                    "kpx_group_1": ["kma_compact", "gefs"],
                    "kpx_group_2": ["kma_compact", "gefs"],
                    "kpx_group_3": ["kma_compact", "gefs", "ecmwf_det"],
                },
                "conditional_parents": [],
            },
            {
                "candidate_id": "C5",
                "run_id": "v9_lgb_full_interaction",
                "status": "predeclared",
                "blocks": ["kma_compact", "gefs", "ecmwf_det", "interaction"],
                "target_blocks": {
                    "kpx_group_1": ["kma_compact", "gefs", "interaction"],
                    "kpx_group_2": ["kma_compact", "gefs", "interaction"],
                    "kpx_group_3": [
                        "kma_compact",
                        "gefs",
                        "ecmwf_det",
                        "interaction",
                    ],
                },
                "conditional_parents": [],
            },
            {
                "candidate_id": "C6",
                "run_id": "v9_lgb_full_mos",
                "status": "conditional",
                "blocks": ["mos"],
                "target_blocks": {target: ["mos"] for target in _TARGETS},
                "conditional_parents": [
                    "v9_lgb_full_source",
                    "v9_lgb_full_interaction",
                ],
            },
        ],
    }


def load_v9_catalog(path: Path, contract: V9Contract) -> V9Catalog:
    if not isinstance(contract, V9Contract):
        raise TypeError("contract must be a loaded V9Contract")
    payload = _load_json_object(path, label="V9 candidate catalog")
    _require_exact_keys(
        payload,
        {"version", "fold_schema", "candidates", "config_sha256"},
        label="V9 candidate catalog",
    )
    candidates_payload = payload["candidates"]
    if type(candidates_payload) is not list:
        raise ValueError("V9 candidate catalog candidates must be a list")
    for index, candidate_payload in enumerate(candidates_payload):
        if type(candidate_payload) is not dict:
            raise ValueError(f"V9 candidate {index} must be a JSON object")
        _validate_candidate_shape(candidate_payload, index=index)
    if _contains_forbidden_source_token(payload):
        raise ValueError("V9 candidate catalog contains a forbidden source token")
    _validate_self_hash(payload, label="V9 candidate catalog")
    unhashed = {
        key: value for key, value in payload.items() if key != "config_sha256"
    }
    expected = _expected_catalog()
    if unhashed != expected:
        raise ValueError("V9 candidate catalog does not match frozen V9 values")
    if payload["fold_schema"] != contract.fold_schema:
        raise ValueError("V9 catalog fold schema does not match the V9 contract")
    candidates = tuple(
        V9Candidate(
            candidate_id=item["candidate_id"],
            run_id=item["run_id"],
            status=item["status"],
            blocks=tuple(item["blocks"]),
            target_blocks=MappingProxyType(
                {
                    target: tuple(blocks)
                    for target, blocks in item["target_blocks"].items()
                }
            ),
            conditional_parents=tuple(item["conditional_parents"]),
        )
        for item in candidates_payload
    )
    return V9Catalog(
        version=payload["version"],
        fold_schema=payload["fold_schema"],
        candidates=candidates,
        config_sha256=payload["config_sha256"],
    )


def _require_catalog_run_id(value: Any) -> str:
    if type(value) is not str or _RUN_ID_PATTERN.fullmatch(value) is None:
        raise ValueError("catalog run ID must be a path-free lowercase identifier")
    return value


def allowed_metric_partitions(
    stage: str, selection: StageAccess
) -> frozenset[tuple[str, str]]:
    if type(stage) is not str or stage not in _STAGES:
        raise ValueError(f"unsupported stage: {stage!r}")
    if not isinstance(selection, StageAccess):
        raise TypeError("selection must be StageAccess, not an artifact path")
    if stage == "F1":
        return frozenset((run_id, "F1") for run_id in selection.catalog_run_ids)
    if stage == "F2":
        if selection.f1_selected_run_id is None:
            raise ValueError("F2 selection is not frozen")
        return frozenset({(selection.f1_selected_run_id, "F2")})
    if selection.pooled_f1_f2_selected_run_id is None:
        raise ValueError("F3 selection is not frozen")
    return frozenset({(selection.pooled_f1_f2_selected_run_id, "F3")})


def assert_stage_access(
    candidate_id: str,
    fold_id: str,
    allowed: frozenset[tuple[str, str]],
) -> None:
    _require_catalog_run_id(candidate_id)
    if type(fold_id) is not str or fold_id not in _STAGES:
        raise ValueError(f"unsupported stage: {fold_id!r}")
    if type(allowed) is not frozenset:
        raise TypeError("allowed partitions must be a frozen StageAccess result")
    if (candidate_id, fold_id) not in allowed:
        raise PermissionError(
            f"metric partition is sealed: candidate={candidate_id}, fold={fold_id}"
        )


__all__ = [
    "StageAccess",
    "V9Candidate",
    "V9Catalog",
    "V9Contract",
    "allowed_metric_partitions",
    "assert_stage_access",
    "canonical_sha256",
    "load_v9_catalog",
    "load_v9_contract",
]
