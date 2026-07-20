from __future__ import annotations

import ast
import hashlib
import json
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping


_CONTRACT_SHA256 = "188f946e4eedcbf7a09793efaf30240aa296ef3a2af7ce0dcaf3a6ea3d8b716e"
_CATALOG_SHA256 = "5f9179612331e3806a656d814c11826709a86ce1c34b58eb7b8ab74ad5338511"
_MANIFEST_SHA256 = "afb0a339de3e0412519651a06d27d514c7cb61d46d8740ed306409b110a9e5c4"
_TARGETS = ("kpx_group_1", "kpx_group_2", "kpx_group_3")
_STAGES = ("F1", "F2", "F3")
_FORBIDDEN_MODEL_MODULES = frozenset({"lightgbm", "catboost", "xgboost"})


class V91Status(str, Enum):
    PASS = "PASS"
    BLOCKED_MISSING = "BLOCKED_MISSING"
    BLOCKED_AMBIGUOUS_ARTIFACT = "BLOCKED_AMBIGUOUS_ARTIFACT"
    BLOCKED_MISSING_OR_MISMATCHED_V9_ARTIFACT = (
        "BLOCKED_MISSING_OR_MISMATCHED_V9_ARTIFACT"
    )
    BLOCKED_RECONSTRUCTION_PARITY = "BLOCKED_RECONSTRUCTION_PARITY"
    FAIL_UNAUTHORIZED_FIT = "FAIL_UNAUTHORIZED_FIT"


@dataclass(frozen=True)
class V91Contract:
    version: str
    fold_schema: str
    source_hashes: Mapping[str, str]
    row_universe: Mapping[str, Any]
    source_partitions: Mapping[str, tuple[str, ...]]
    lgb_slot_weights: Mapping[str, float]
    parity_gate: Mapping[str, Any]
    budgets: Mapping[str, int]
    condition_slice_reporting: Mapping[str, Any]
    exploratory_screen: Mapping[str, float]
    routing_gate: Mapping[str, Mapping[str, Any]]
    config_sha256: str


@dataclass(frozen=True)
class V91Candidate:
    candidate_id: str
    g1_policy: str
    g2_policy: str
    g3_policy: str
    g2_lambda: float | None
    g2_lgb_delta_cap_capacity: float | None
    effective_portfolio_delta_cap_capacity: float | None


@dataclass(frozen=True)
class ArtifactIdentity:
    logical_role: str
    source: str
    fold_id: str | None
    partition_id: str | None
    target: str | None
    expected_sha256: str
    expected_row_count: int
    expected_basename: str
    allowed_relative_patterns: tuple[str, ...]


def canonical_sha256(payload: Mapping[str, Any]) -> str:
    if not isinstance(payload, Mapping):
        raise TypeError("canonical payload must be a mapping")
    canonical = {key: value for key, value in payload.items() if key != "config_sha256"}
    encoded = json.dumps(
        canonical,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _deep_freeze(value: Any) -> Any:
    if type(value) is dict:
        return MappingProxyType({key: _deep_freeze(item) for key, item in value.items()})
    if type(value) is list:
        return tuple(_deep_freeze(item) for item in value)
    return value


def _load_object(path: Path, *, label: str) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if type(payload) is not dict:
        raise ValueError(f"{label} must be a JSON object")
    return payload


def _require_exact_keys(
    payload: Mapping[str, Any], expected: set[str], *, label: str
) -> None:
    actual = set(payload)
    unknown = sorted(actual - expected)
    missing = sorted(expected - actual)
    if unknown:
        raise ValueError(f"{label} contains unknown keys: {unknown}")
    if missing:
        raise ValueError(f"{label} is missing keys: {missing}")


def _validate_hash(payload: Mapping[str, Any], expected: str, *, label: str) -> None:
    supplied = payload.get("config_sha256")
    if supplied != canonical_sha256(payload):
        raise ValueError(f"{label} canonical SHA-256 mismatch")
    if supplied != expected:
        raise ValueError(f"{label} does not match the frozen V9.1 identity")


def load_v91_contract(path: Path) -> V91Contract:
    payload = _load_object(path, label="V9.1 contract")
    expected_keys = {
        "version",
        "fold_schema",
        "source_hashes",
        "row_universe",
        "source_partitions",
        "lgb_slot_weights",
        "parity_gate",
        "budgets",
        "condition_slice_reporting",
        "exploratory_screen",
        "routing_gate",
        "config_sha256",
    }
    _require_exact_keys(payload, expected_keys, label="V9.1 contract")
    _validate_hash(payload, _CONTRACT_SHA256, label="V9.1 contract")
    if payload["version"] != "gbdt_v91_contract_v1":
        raise ValueError("unexpected V9.1 contract version")
    if payload["fold_schema"] != "rolling_3fold_v3_frozen":
        raise ValueError("unexpected V9.1 fold schema")
    if payload["row_universe"]["expected_row_count"] != 48_265:
        raise ValueError("unexpected V9.1 row universe")
    if payload["budgets"] != {
        "forecast_runs": 0,
        "generation_fits": 0,
        "mos_fits": 0,
        "detector_fits": 0,
        "deterministic_policies": 4,
        "diagnostic_sensitivities": 1,
    }:
        raise ValueError("V9.1 budgets are not zero-fit")
    return V91Contract(
        version=payload["version"],
        fold_schema=payload["fold_schema"],
        source_hashes=_deep_freeze(payload["source_hashes"]),
        row_universe=_deep_freeze(payload["row_universe"]),
        source_partitions=_deep_freeze(payload["source_partitions"]),
        lgb_slot_weights=_deep_freeze(payload["lgb_slot_weights"]),
        parity_gate=_deep_freeze(payload["parity_gate"]),
        budgets=_deep_freeze(payload["budgets"]),
        condition_slice_reporting=_deep_freeze(payload["condition_slice_reporting"]),
        exploratory_screen=_deep_freeze(payload["exploratory_screen"]),
        routing_gate=_deep_freeze(payload["routing_gate"]),
        config_sha256=payload["config_sha256"],
    )


def load_v91_catalog(path: Path, contract: V91Contract) -> tuple[V91Candidate, ...]:
    if not isinstance(contract, V91Contract):
        raise TypeError("contract must be a V91Contract")
    payload = _load_object(path, label="V9.1 candidate catalog")
    _require_exact_keys(
        payload,
        {"version", "contract_version", "candidates", "config_sha256"},
        label="V9.1 candidate catalog",
    )
    _validate_hash(payload, _CATALOG_SHA256, label="V9.1 candidate catalog")
    if payload["contract_version"] != contract.version:
        raise ValueError("V9.1 catalog contract version mismatch")
    candidate_keys = {
        "candidate_id",
        "g1_policy",
        "g2_policy",
        "g3_policy",
        "g2_lambda",
        "g2_lgb_delta_cap_capacity",
        "effective_portfolio_delta_cap_capacity",
    }
    candidates: list[V91Candidate] = []
    for raw in payload["candidates"]:
        if type(raw) is not dict:
            raise ValueError("V9.1 candidate must be an object")
        _require_exact_keys(raw, candidate_keys, label="V9.1 candidate")
        candidates.append(V91Candidate(**raw))
    if [candidate.candidate_id for candidate in candidates] != ["P0", "P1", "P2", "P3"]:
        raise ValueError("V9.1 candidate order must be P0-P3")
    p3 = candidates[3]
    if (
        p3.g2_lgb_delta_cap_capacity != 0.01
        or p3.effective_portfolio_delta_cap_capacity != 0.005
    ):
        raise ValueError("V9.1 P3 cap contract mismatch")
    return tuple(candidates)


def load_artifact_manifest(
    path: Path, contract: V91Contract
) -> Mapping[str, ArtifactIdentity]:
    if not isinstance(contract, V91Contract):
        raise TypeError("contract must be a V91Contract")
    payload = _load_object(path, label="V9.1 artifact manifest")
    _require_exact_keys(
        payload,
        {"version", "contract_version", "artifacts", "config_sha256"},
        label="V9.1 artifact manifest",
    )
    _validate_hash(payload, _MANIFEST_SHA256, label="V9.1 artifact manifest")
    if payload["contract_version"] != contract.version:
        raise ValueError("V9.1 manifest contract version mismatch")
    artifact_keys = {
        "logical_role",
        "source",
        "fold_id",
        "partition_id",
        "target",
        "expected_sha256",
        "expected_row_count",
        "expected_basename",
        "allowed_relative_patterns",
    }
    result: dict[str, ArtifactIdentity] = {}
    for raw in payload["artifacts"]:
        if type(raw) is not dict:
            raise ValueError("V9.1 artifact must be an object")
        _require_exact_keys(raw, artifact_keys, label="V9.1 artifact")
        identity = ArtifactIdentity(
            **{**raw, "allowed_relative_patterns": tuple(raw["allowed_relative_patterns"])}
        )
        if identity.logical_role in result:
            raise ValueError("duplicate V9.1 artifact role")
        if not identity.allowed_relative_patterns:
            raise ValueError("artifact allowed_relative_patterns cannot be empty")
        if identity.source in {"C5", "C6"}:
            if identity.target not in _TARGETS or identity.fold_id not in _STAGES:
                raise ValueError("invalid V9.1 prediction artifact scope")
        result[identity.logical_role] = identity
    return MappingProxyType(result)


def assert_zero_fit_module(module_path: Path) -> None:
    path = Path(module_path)
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in _FORBIDDEN_MODEL_MODULES:
                    raise ValueError(f"forbidden model import: {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            module = (node.module or "").split(".")[0]
            if module in _FORBIDDEN_MODEL_MODULES:
                raise ValueError(f"forbidden model import: {node.module}")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute) and node.func.attr == "fit":
                raise ValueError("model fit calls are forbidden in V9.1")
            output_call = (
                isinstance(node.func, ast.Name) and node.func.id == "Path"
            ) or (
                isinstance(node.func, ast.Attribute)
                and node.func.attr
                in {"open", "to_csv", "write_csv", "write_text", "write_bytes"}
            )
            if output_call:
                literal_arguments = [
                    argument.value
                    for argument in node.args
                    if isinstance(argument, ast.Constant)
                    and isinstance(argument.value, str)
                ]
                if any(
                    "_submit.csv" in value.lower()
                    or value.lower().endswith("submission.csv")
                    for value in literal_arguments
                ):
                    raise ValueError("submission outputs are forbidden in V9.1")


def write_analysis_ledger(path: Path, event: Mapping[str, Any]) -> None:
    if not isinstance(event, Mapping):
        raise TypeError("analysis event must be a mapping")
    if event.get("event_type") == "fit_started":
        raise ValueError("fit_started is forbidden by the V9.1 zero-fit contract")
    output = Path(path)
    if "_submit.csv" in output.name.lower() or output.name.lower() == "submission.csv":
        raise ValueError("submission output is forbidden")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("a", encoding="utf-8") as sink:
        sink.write(json.dumps(dict(event), ensure_ascii=False, sort_keys=True) + "\n")


__all__ = [
    "ArtifactIdentity",
    "V91Candidate",
    "V91Contract",
    "V91Status",
    "assert_zero_fit_module",
    "canonical_sha256",
    "load_artifact_manifest",
    "load_v91_catalog",
    "load_v91_contract",
    "write_analysis_ledger",
]
