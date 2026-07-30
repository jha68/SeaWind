"""Frozen configuration and source-integrity checks for the phase specialist."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import pandas as pd

from .hashing import file_sha256
from .jsonio import atomic_write_json


class PhaseUnavailableError(RuntimeError):
    """The GEFS phase hypothesis cannot enter the current cycle."""


@dataclass(frozen=True)
class PhaseConfig:
    lineage_id: str
    lineage_type: str
    shifts: tuple[int, ...]
    phase_weight: float
    logistic_c: float
    solver: str
    prior_source_days: int
    edge_policy: str
    positive_shift_semantics: str
    negative_shift_semantics: str
    gefs_columns: Mapping[str, str]
    raw_gfs_fallback: str
    gate_calibration_id: str
    fold_schema_version: str
    parent_policy_hash: str
    operational_day_schema_version: str
    seed_aggregation_contract: str
    action_minimum_gain: float
    action_label_tie_tolerance: float
    minimum_official_rows_per_day: int
    raw: Mapping[str, object]


def _resolve(path: str, base: Path) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else base / candidate


def _gate_value(
    gates: Mapping[str, object],
    name: str,
) -> object:
    if name in gates:
        return gates[name]
    phase = gates.get("phase_action_contract")
    if isinstance(phase, Mapping) and name in phase:
        return phase[name]
    raise ValueError(f"gate calibration missing phase field: {name}")


def _passed_zero_violation_audit(
    payload: Mapping[str, object],
    *,
    audit_name: str,
) -> None:
    if payload.get("status") != "pass":
        raise PhaseUnavailableError(f"{audit_name} audit is not PASS")
    violations = payload.get("violation_counts")
    if not isinstance(violations, Mapping) or any(
        int(value) != 0 for value in violations.values()
    ):
        raise PhaseUnavailableError(
            f"{audit_name} audit contains nonzero violations"
        )


def build_gefs_source_manifest(
    source_path: Path,
    leakage_audit_path: Path,
    calendar_audit_path: Path,
    output_path: Path,
    *,
    columns: Mapping[str, str],
) -> dict[str, object]:
    source_path = Path(source_path)
    leakage_audit_path = Path(leakage_audit_path)
    calendar_audit_path = Path(calendar_audit_path)
    source_columns = set(pd.read_csv(source_path, nrows=0).columns)
    required = {
        "forecast_kst_dtm",
        "gefs_forecast_cutoff_kst_dtm",
        "gefs_source_available_kst_dtm",
        *columns.values(),
    }
    missing = sorted(required - source_columns)
    if missing:
        raise PhaseUnavailableError(
            f"GEFS source is missing required columns: {missing}"
        )
    leakage = json.loads(leakage_audit_path.read_text(encoding="utf-8"))
    calendar = json.loads(calendar_audit_path.read_text(encoding="utf-8"))
    _passed_zero_violation_audit(leakage, audit_name="GEFS leakage")
    _passed_zero_violation_audit(calendar, audit_name="GEFS calendar")
    future_exclusions = int(
        leakage["violation_counts"].get("source_at_or_after_cutoff", 0)
    )
    payload: dict[str, object] = {
        "source_kind": "GEFS_ENSEMBLE_MEAN",
        "columns": {str(key): str(value) for key, value in columns.items()},
        "timestamp_column": "forecast_kst_dtm",
        "cutoff_column": "gefs_forecast_cutoff_kst_dtm",
        "availability_column": "gefs_source_available_kst_dtm",
        "cutoff_provenance_verified": True,
        "future_cycle_exclusion_count": future_exclusions,
        "source_file_sha256": file_sha256(source_path),
        "leakage_audit_sha256": file_sha256(leakage_audit_path),
        "calendar_audit_sha256": file_sha256(calendar_audit_path),
        "requested_operational_calendar": calendar.get(
            "requested_operational_calendar"
        ),
        "sealed": True,
    }
    atomic_write_json(Path(output_path), payload)
    return payload


def load_phase_config(
    path: Path,
    gate_calibration: Path,
    *,
    expected_parent_policy_hash: str | None = None,
    expected_fold_schema_version: str | None = None,
) -> PhaseConfig:
    path = Path(path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    gates = json.loads(Path(gate_calibration).read_text(encoding="utf-8"))
    if not gates.get("sealed", False):
        raise ValueError("gate calibration must be sealed")
    if gates.get("calibration_id") != raw.get("gate_calibration_id"):
        raise ValueError("gate calibration ID does not match phase contract")
    if expected_parent_policy_hash is not None and raw.get(
        "parent_policy_hash"
    ) != expected_parent_policy_hash:
        raise ValueError("parent policy hash does not match phase contract")
    if expected_fold_schema_version is not None and raw.get(
        "fold_schema_version"
    ) != expected_fold_schema_version:
        raise ValueError("fold schema version does not match phase contract")

    operational_path = _resolve(
        str(raw["operational_day_audit_path"]), path.parent
    )
    operational = json.loads(operational_path.read_text(encoding="utf-8"))
    if (
        not operational.get("sealed")
        or not operational.get("parity")
        or operational.get("schema_version")
        != raw.get("operational_day_schema_version")
    ):
        raise ValueError("operational-day parity audit is not a sealed PASS")

    source_path = _resolve(str(raw["gefs_source_manifest_path"]), path.parent)
    source = json.loads(source_path.read_text(encoding="utf-8"))
    required_columns = {
        str(target): str(column)
        for target, column in raw["gefs_columns"].items()
    }
    source_columns = {
        str(target): str(column)
        for target, column in source.get("columns", {}).items()
    }
    if (
        source.get("source_kind") != "GEFS_ENSEMBLE_MEAN"
        or source_columns != required_columns
        or not source.get("cutoff_provenance_verified")
        or int(source.get("future_cycle_exclusion_count", -1)) < 0
    ):
        raise PhaseUnavailableError(
            "GEFS ensemble-mean columns and cutoff provenance are required"
        )
    if raw.get("raw_gfs_fallback") != "FORBIDDEN":
        raise ValueError("raw deterministic GFS fallback must remain forbidden")

    frozen = {
        "shifts": (-2, -1, 0, 1, 2),
        "phase_weight": 0.5,
        "logistic_c": 0.25,
        "solver": "lbfgs",
        "prior_source_days": 60,
        "edge_policy": "ANCHOR_IDENTITY_FILL",
        "positive_shift_semantics": "PROFILE_DELAY",
        "negative_shift_semantics": "PROFILE_ADVANCE",
        "seed_aggregation_contract": "NONE",
    }
    normalized_shifts = tuple(int(value) for value in raw["shifts"])
    actual_values = {**raw, "shifts": normalized_shifts}
    for name, expected in frozen.items():
        if actual_values.get(name) != expected:
            raise ValueError(
                f"phase v1 frozen hyperparameter mismatch: {name}"
            )
    return PhaseConfig(
        lineage_id=str(raw["lineage_id"]),
        lineage_type=str(raw["lineage_type"]),
        shifts=normalized_shifts,
        phase_weight=float(raw["phase_weight"]),
        logistic_c=float(raw["logistic_c"]),
        solver=str(raw["solver"]),
        prior_source_days=int(raw["prior_source_days"]),
        edge_policy=str(raw["edge_policy"]),
        positive_shift_semantics=str(raw["positive_shift_semantics"]),
        negative_shift_semantics=str(raw["negative_shift_semantics"]),
        gefs_columns=required_columns,
        raw_gfs_fallback=str(raw["raw_gfs_fallback"]),
        gate_calibration_id=str(raw["gate_calibration_id"]),
        fold_schema_version=str(raw["fold_schema_version"]),
        parent_policy_hash=str(raw["parent_policy_hash"]),
        operational_day_schema_version=str(
            raw["operational_day_schema_version"]
        ),
        seed_aggregation_contract=str(raw["seed_aggregation_contract"]),
        action_minimum_gain=float(_gate_value(gates, "action_minimum_gain")),
        action_label_tie_tolerance=float(
            _gate_value(gates, "action_label_tie_tolerance")
        ),
        minimum_official_rows_per_day=int(
            _gate_value(gates, "minimum_phase_official_rows_per_day")
        ),
        raw=raw,
    )
