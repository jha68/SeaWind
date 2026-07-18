from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any


EXPECTED_RESIDUAL_CONTRACT_SHA256 = (
    "84e716f29a90673df70386a0b2b4cc58742a60438c28fe1ccdea84534d1f5d9f"
)


@dataclass(frozen=True)
class ResidualContract:
    version: str
    target: str
    capacity_kwh: float
    fold_schema: str
    training_label: str
    native_feature_columns: tuple[str, ...]
    prediction_context_columns: tuple[str, ...]
    prediction_context_artifacts: Mapping[str, str]
    external_candidates: tuple[str, ...]
    external_blocks: Mapping[str, tuple[str, ...]]
    external_lineage_artifacts: Mapping[str, str]
    excluded_features: tuple[str, ...]
    model_parameters: Mapping[str, object]
    weight_policy: Mapping[str, object]
    stage_history: Mapping[str, tuple[str, ...]]
    stage_prediction_fold: Mapping[str, str | None]
    stage_expected_rows: Mapping[str, Mapping[str, int]]
    stage_states: Mapping[str, str]
    final_state: str
    run_ids: tuple[str, ...]
    artifact_run_budget: int
    fit_budget: int
    contract_sha256: str

    @property
    def f1_state(self) -> str:
        return self.stage_states["F1"]


def residual_contract_sha256(payload: Mapping[str, Any]) -> str:
    canonical = dict(payload)
    canonical.pop("contract_sha256", None)
    encoded = json.dumps(
        canonical,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _require_exact_type(value: object, expected: type, label: str) -> None:
    if type(value) is not expected:
        raise ValueError(f"residual contract {label} has the wrong JSON type")


def _require_string_list(payload: Mapping[str, Any], field: str) -> list[str]:
    value = payload.get(field)
    _require_exact_type(value, list, field)
    if not all(type(item) is str and item for item in value):
        raise ValueError(f"residual contract {field} must be a non-null string list")
    return value


def _validate_residual_contract_payload(payload: Mapping[str, Any]) -> None:
    expected_fields = {
        "version",
        "target",
        "capacity_kwh",
        "fold_schema",
        "training_label",
        "native_feature_columns",
        "prediction_context_columns",
        "prediction_context_artifacts",
        "external_candidates",
        "external_blocks",
        "external_lineage_artifacts",
        "excluded_features",
        "model_parameters",
        "weight_policy",
        "stages",
        "final_state",
        "run_ids",
        "artifact_run_budget",
        "fit_budget",
        "contract_sha256",
    }
    if set(payload) != expected_fields:
        raise ValueError("residual contract fields do not match the frozen schema")
    for field in (
        "version",
        "target",
        "fold_schema",
        "training_label",
        "final_state",
        "contract_sha256",
    ):
        _require_exact_type(payload.get(field), str, field)
    _require_exact_type(payload.get("capacity_kwh"), float, "capacity_kwh")
    for field in ("artifact_run_budget", "fit_budget"):
        _require_exact_type(payload.get(field), int, field)
    for field in (
        "native_feature_columns",
        "prediction_context_columns",
        "external_candidates",
        "excluded_features",
        "run_ids",
    ):
        _require_string_list(payload, field)
    for field in (
        "prediction_context_artifacts",
        "external_blocks",
        "external_lineage_artifacts",
        "model_parameters",
        "weight_policy",
        "stages",
    ):
        _require_exact_type(payload.get(field), dict, field)

    if payload["contract_sha256"] != residual_contract_sha256(payload):
        raise ValueError("residual contract SHA256 mismatch")
    if payload["contract_sha256"] != EXPECTED_RESIDUAL_CONTRACT_SHA256:
        raise ValueError("residual contract does not match the pinned payload")

    stages = payload["stages"]
    if set(stages) != {"F1", "F2", "F3"}:
        raise ValueError("residual contract stages must be exactly F1/F2/F3")
    for stage, row in stages.items():
        _require_exact_type(row, dict, f"stages.{stage}")
        if set(row) != {
            "state",
            "history_folds",
            "prediction_fold",
            "expected_fit_rows",
            "expected_prediction_rows",
        }:
            raise ValueError(f"residual contract stage {stage} schema mismatch")
        _require_exact_type(row["state"], str, f"stages.{stage}.state")
        _require_exact_type(
            row["history_folds"], list, f"stages.{stage}.history_folds"
        )
        if not all(type(value) is str for value in row["history_folds"]):
            raise ValueError(f"residual contract stage {stage} history is invalid")
        if row["prediction_fold"] is not None:
            _require_exact_type(
                row["prediction_fold"], str, f"stages.{stage}.prediction_fold"
            )
        for field in ("expected_fit_rows", "expected_prediction_rows"):
            _require_exact_type(row[field], int, f"stages.{stage}.{field}")


def load_residual_contract(path: Path) -> ResidualContract:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if type(payload) is not dict:
        raise ValueError("residual contract must be a JSON object")
    _validate_residual_contract_payload(payload)

    stages = payload["stages"]
    expected_rows = {
        stage: MappingProxyType(
            {
                "fit": int(row["expected_fit_rows"]),
                "prediction": int(row["expected_prediction_rows"]),
            }
        )
        for stage, row in stages.items()
    }
    return ResidualContract(
        version=payload["version"],
        target=payload["target"],
        capacity_kwh=payload["capacity_kwh"],
        fold_schema=payload["fold_schema"],
        training_label=payload["training_label"],
        native_feature_columns=tuple(payload["native_feature_columns"]),
        prediction_context_columns=tuple(payload["prediction_context_columns"]),
        prediction_context_artifacts=MappingProxyType(
            dict(payload["prediction_context_artifacts"])
        ),
        external_candidates=tuple(payload["external_candidates"]),
        external_blocks=MappingProxyType(
            {
                key: tuple(value)
                for key, value in payload["external_blocks"].items()
            }
        ),
        external_lineage_artifacts=MappingProxyType(
            dict(payload["external_lineage_artifacts"])
        ),
        excluded_features=tuple(payload["excluded_features"]),
        model_parameters=MappingProxyType(dict(payload["model_parameters"])),
        weight_policy=MappingProxyType(dict(payload["weight_policy"])),
        stage_history=MappingProxyType(
            {
                stage: tuple(row["history_folds"])
                for stage, row in stages.items()
            }
        ),
        stage_prediction_fold=MappingProxyType(
            {stage: row["prediction_fold"] for stage, row in stages.items()}
        ),
        stage_expected_rows=MappingProxyType(expected_rows),
        stage_states=MappingProxyType(
            {stage: row["state"] for stage, row in stages.items()}
        ),
        final_state=payload["final_state"],
        run_ids=tuple(payload["run_ids"]),
        artifact_run_budget=payload["artifact_run_budget"],
        fit_budget=payload["fit_budget"],
        contract_sha256=payload["contract_sha256"],
    )


__all__ = [
    "EXPECTED_RESIDUAL_CONTRACT_SHA256",
    "ResidualContract",
    "load_residual_contract",
    "residual_contract_sha256",
]
