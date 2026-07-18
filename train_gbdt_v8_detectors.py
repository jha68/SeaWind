from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping, Sequence


EXPECTED_DETECTOR_CATALOG_SHA256 = (
    "af0c311dd6156eb84bd784c7b5234c74fb6ecd5d5577c3c4997290ca4163c113"
)


@dataclass(frozen=True)
class DetectorCatalog:
    version: str
    target: str
    capacity_kwh: float
    selected_external_candidate: str
    residual_contract_sha256: str
    phase2_selection_sha256: str
    primary_target: str
    help_label_source: str
    selection_train: tuple[str, str]
    selection_valid: tuple[str, str]
    confirmation: tuple[str, str]
    native_features: tuple[str, ...]
    external_physical_features: tuple[str, ...]
    external_prediction_features: tuple[str, ...]
    availability_ablation_features: tuple[str, ...]
    forbidden_feature_tokens: tuple[str, ...]
    families: Mapping[str, Mapping[str, object]]
    predicted_hard_control_state: str
    logistic_parameters: Mapping[str, object]
    shallow_lgb_parameters: Mapping[str, object]
    calibration: Mapping[str, object]
    operating_budgets: tuple[float, ...]
    gates: Mapping[str, object]
    selection_tie_break: tuple[str, ...]
    ranking_contract: Mapping[str, object]
    availability_ablation: Mapping[str, object]
    artifact_run_ceiling: int
    f3_prediction_state_if_floor_fails: str
    catalog_sha256: str

    @property
    def external_primary_features(self) -> tuple[str, ...]:
        return (
            *self.native_features,
            *self.external_physical_features,
            *self.external_prediction_features,
        )


def detector_catalog_sha256(payload: Mapping[str, Any]) -> str:
    canonical = dict(payload)
    canonical.pop("catalog_sha256", None)
    encoded = json.dumps(
        canonical,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _string_tuple(value: object, field: str) -> tuple[str, ...]:
    if type(value) is not list or not all(type(item) is str and item for item in value):
        raise ValueError(f"detector catalog {field} must be a non-null string list")
    return tuple(value)


def _window(payload: Mapping[str, Any], field: str) -> tuple[str, str]:
    value = payload.get(field)
    values = _string_tuple(value, f"chronology.{field}")
    if len(values) != 2 or values[0] >= values[1]:
        raise ValueError(f"detector catalog chronology.{field} is invalid")
    return values[0], values[1]


def load_detector_catalog(path: Path) -> DetectorCatalog:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if type(payload) is not dict:
        raise ValueError("detector catalog must be a JSON object")
    observed = detector_catalog_sha256(payload)
    if payload.get("catalog_sha256") != observed:
        raise ValueError("detector catalog SHA256 mismatch")
    if observed != EXPECTED_DETECTOR_CATALOG_SHA256:
        raise ValueError("detector catalog does not match pinned payload")
    chronology = payload.get("chronology")
    if type(chronology) is not dict:
        raise ValueError("detector catalog chronology is invalid")
    families = payload.get("families")
    if type(families) is not dict or tuple(families) != (
        "factorized_logistic",
        "factorized_shallow_lgb",
        "joint_logistic",
        "joint_shallow_lgb",
    ):
        raise ValueError("detector catalog primary families differ from frozen order")
    predicted_hard = payload.get("predicted_hard_control")
    if type(predicted_hard) is not dict:
        raise ValueError("detector catalog predicted-hard control is invalid")
    return DetectorCatalog(
        version=str(payload["version"]),
        target=str(payload["target"]),
        capacity_kwh=float(payload["capacity_kwh"]),
        selected_external_candidate=str(payload["selected_external_candidate"]),
        residual_contract_sha256=str(payload["residual_contract_sha256"]),
        phase2_selection_sha256=str(payload["phase2_selection_sha256"]),
        primary_target=str(payload["primary_target"]),
        help_label_source=str(payload["help_label_source"]),
        selection_train=_window(chronology, "selection_train"),
        selection_valid=_window(chronology, "selection_valid"),
        confirmation=_window(chronology, "confirmation"),
        native_features=_string_tuple(payload.get("native_features"), "native_features"),
        external_physical_features=_string_tuple(payload.get("external_physical_features"), "external_physical_features"),
        external_prediction_features=_string_tuple(payload.get("external_prediction_features"), "external_prediction_features"),
        availability_ablation_features=_string_tuple(payload.get("availability_ablation_features"), "availability_ablation_features"),
        forbidden_feature_tokens=_string_tuple(payload.get("forbidden_feature_tokens"), "forbidden_feature_tokens"),
        families=MappingProxyType({key: MappingProxyType(dict(value)) for key, value in families.items()}),
        predicted_hard_control_state=str(predicted_hard["state"]),
        logistic_parameters=MappingProxyType(dict(payload["logistic_parameters"])),
        shallow_lgb_parameters=MappingProxyType(dict(payload["shallow_lgb_parameters"])),
        calibration=MappingProxyType(dict(payload["calibration"])),
        operating_budgets=tuple(float(value) for value in payload["operating_budgets"]),
        gates=MappingProxyType(dict(payload["gates"])),
        selection_tie_break=_string_tuple(payload.get("selection_tie_break"), "selection_tie_break"),
        ranking_contract=MappingProxyType(dict(payload["ranking_contract"])),
        availability_ablation=MappingProxyType(dict(payload["availability_ablation"])),
        artifact_run_ceiling=int(payload["artifact_run_ceiling"]),
        f3_prediction_state_if_floor_fails=str(payload["f3_prediction_state_if_floor_fails"]),
        catalog_sha256=str(payload["catalog_sha256"]),
    )


def _validate_feature_names(columns: Sequence[str], forbidden: Sequence[str]) -> tuple[str, ...]:
    values = tuple(str(column) for column in columns)
    if len(values) != len(set(values)):
        raise ValueError("detector feature schema contains duplicates")
    for column in values:
        lowered = column.lower()
        if any(token in lowered for token in forbidden):
            raise ValueError(f"forbidden detector feature: {column}")
    return values


def native_detector_features(columns: Sequence[str]) -> tuple[str, ...]:
    catalog = load_detector_catalog(
        Path(__file__).resolve().parent / "configs" / "gbdt_v8_detector_catalog.json"
    )
    values = _validate_feature_names(columns, catalog.forbidden_feature_tokens)
    if values != catalog.native_features:
        raise ValueError("native detector schema differs from frozen exact allowlist")
    return values


def external_detector_features(
    columns: Sequence[str], include_availability: bool
) -> tuple[str, ...]:
    catalog = load_detector_catalog(
        Path(__file__).resolve().parent / "configs" / "gbdt_v8_detector_catalog.json"
    )
    values = _validate_feature_names(columns, catalog.forbidden_feature_tokens)
    expected = catalog.external_primary_features
    if include_availability:
        expected = (*expected, *catalog.availability_ablation_features)
    if values != expected:
        raise ValueError("external detector schema differs from frozen exact allowlist")
    return values
