"""Frozen contract for the Cycle 2 bounded G1 residual adapter."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping


RESIDUAL_SCHEMA_VERSION = "G1_SMALL_RESIDUAL_STATE_V1"
RESIDUAL_VARIANTS = (
    "R1_LINEAR_RIDGE",
    "R2_BAYESIAN_RIDGE",
    "R3_ADDITIVE_SPLINE_RIDGE",
)
PARENT_STATE_FEATURES = (
    "parent_cf",
    "parent_delta_1h_cf",
    "parent_delta_2h_cf",
    "parent_curvature_cf",
    "operational_day_boundary_1h",
    "operational_day_boundary_2h",
)
CALENDAR_FEATURES = (
    "hour_sin",
    "hour_cos",
    "dayofyear_sin",
    "dayofyear_cos",
    "month_sin",
    "month_cos",
)
WEATHER_FEATURES = (
    "gfs_wind_speed_10m",
    "ldaps_wind_speed_10m",
    "gfs_gust_surface",
    "ldaps_wind_speed_50m_max",
    "ldaps_wind_speed_50m_min",
    "wind_speed_10m_difference",
    "wind_vector_10m_distance",
)
FEATURE_ORDER = (
    *PARENT_STATE_FEATURES,
    *CALENDAR_FEATURES,
    *WEATHER_FEATURES,
    *(f"{feature}_missing" for feature in WEATHER_FEATURES),
)
SPLINE_FEATURES = (
    "parent_cf",
    "parent_delta_1h_cf",
    "parent_delta_2h_cf",
    "parent_curvature_cf",
    *WEATHER_FEATURES,
)
FORBIDDEN_FEATURE_TOKENS = (
    "actual",
    "residual",
    "error_rate",
    "ficr",
    "is_official",
    "phase",
    "g3_adapter",
)


@dataclass(frozen=True)
class ResidualAdapterConfig:
    lineage_id: str
    lineage_type: str
    input_schema_version: str
    primary_target: str
    shadow_targets: tuple[str, ...]
    shadow_authority: str
    variants: tuple[str, ...]
    correction_cap_cf: float
    minimum_history_rows: int
    minimum_history_days: int
    ridge_alpha: float
    spline_knots: int
    spline_degree: int
    seed_aggregation_contract: str
    team_artifact_dependency: str
    upstream_module_state: str
    monotonic_constraint_contract: str
    sample_weight_contract: str
    parent_state_features: tuple[str, ...]
    calendar_features: tuple[str, ...]
    weather_features: tuple[str, ...]
    missing_indicator_features: tuple[str, ...]
    spline_features: tuple[str, ...]
    feature_order: tuple[str, ...]
    raw: Mapping[str, object]


def load_cycle_parent_policy_id(
    cycle_record_path: Path,
    *,
    expected_cycle_id: str,
) -> str:
    record = json.loads(Path(cycle_record_path).read_text(encoding="utf-8"))
    if record.get("cycle_id") != expected_cycle_id:
        raise ValueError("residual contract received the wrong cycle registry")
    policy_id = str(record.get("frozen_parent_policy_id", ""))
    if not policy_id:
        raise ValueError("frozen cycle parent policy ID is missing")
    return policy_id


def _tuple(raw: Mapping[str, object], key: str) -> tuple[str, ...]:
    value = raw[key]
    if not isinstance(value, list):
        raise ValueError(f"residual contract {key} must be a list")
    return tuple(str(item) for item in value)


def load_residual_adapter_config(path: Path) -> ResidualAdapterConfig:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if raw.get("input_schema_version") != RESIDUAL_SCHEMA_VERSION:
        raise ValueError("residual input schema version changed")
    variants = _tuple(raw, "variants")
    if variants != RESIDUAL_VARIANTS:
        raise ValueError("residual variant catalog changed")
    if float(raw.get("correction_cap_cf", -1.0)) != 0.025:
        raise ValueError("residual correction cap changed")
    if raw.get("primary_target") != "kpx_group_1":
        raise ValueError("residual primary target changed")
    shadow_targets = _tuple(raw, "shadow_targets")
    if (
        shadow_targets != ("kpx_group_2",)
        or raw.get("shadow_authority")
        != "CONDITIONAL_SHADOW_NO_PARENT_AUTHORITY"
    ):
        raise ValueError("residual shadow target or authority changed")
    if raw.get("team_artifact_dependency") != "FORBIDDEN":
        raise ValueError("team artifact dependency must remain forbidden")
    if raw.get("upstream_module_state") != "FROZEN_PARENT_ONLY":
        raise ValueError("only the frozen parent upstream state is authorized")
    if (
        raw.get("monotonic_constraint_contract")
        != "NONE_NO_FROZEN_DIRECTION"
    ):
        raise ValueError("residual monotonic constraint contract changed")
    if (
        raw.get("sample_weight_contract")
        != "HALF_UNIFORM_HALF_ACTUAL_CF_CLIPPED_0P5_2P0"
    ):
        raise ValueError("residual sample-weight contract changed")

    parent = _tuple(raw, "parent_state_features")
    calendar = _tuple(raw, "calendar_features")
    weather = _tuple(raw, "weather_features")
    features = _tuple(raw, "feature_order")
    splines = _tuple(raw, "spline_features")
    if parent != PARENT_STATE_FEATURES:
        raise ValueError("residual parent-state feature order changed")
    if calendar != CALENDAR_FEATURES:
        raise ValueError("residual calendar feature order changed")
    if weather != WEATHER_FEATURES:
        raise ValueError("residual weather feature order changed")
    if features != FEATURE_ORDER:
        for feature in features:
            lowered = feature.lower()
            if any(token in lowered for token in FORBIDDEN_FEATURE_TOKENS):
                raise ValueError(f"forbidden residual feature: {feature}")
        raise ValueError("residual feature order changed")
    for feature in features:
        lowered = feature.lower()
        if any(token in lowered for token in FORBIDDEN_FEATURE_TOKENS):
            raise ValueError(f"forbidden residual feature: {feature}")
    if splines != SPLINE_FEATURES:
        raise ValueError("residual spline feature order changed")
    if (
        int(raw["minimum_history_rows"]) != 168
        or int(raw["minimum_history_days"]) != 7
    ):
        raise ValueError("residual structural support threshold changed")
    if (
        float(raw["ridge_alpha"]) != 10.0
        or int(raw["spline_knots"]) != 5
        or int(raw["spline_degree"]) != 2
    ):
        raise ValueError("residual model hyperparameters changed")
    if raw.get("seed_aggregation_contract") != "DETERMINISTIC_SINGLE_FIT":
        raise ValueError("residual seed contract changed")
    missing = tuple(f"{feature}_missing" for feature in weather)
    return ResidualAdapterConfig(
        lineage_id=str(raw["lineage_id"]),
        lineage_type=str(raw["lineage_type"]),
        input_schema_version=str(raw["input_schema_version"]),
        primary_target=str(raw["primary_target"]),
        shadow_targets=shadow_targets,
        shadow_authority=str(raw["shadow_authority"]),
        variants=variants,
        correction_cap_cf=float(raw["correction_cap_cf"]),
        minimum_history_rows=int(raw["minimum_history_rows"]),
        minimum_history_days=int(raw["minimum_history_days"]),
        ridge_alpha=float(raw["ridge_alpha"]),
        spline_knots=int(raw["spline_knots"]),
        spline_degree=int(raw["spline_degree"]),
        seed_aggregation_contract=str(raw["seed_aggregation_contract"]),
        team_artifact_dependency=str(raw["team_artifact_dependency"]),
        upstream_module_state=str(raw["upstream_module_state"]),
        monotonic_constraint_contract=str(
            raw["monotonic_constraint_contract"]
        ),
        sample_weight_contract=str(raw["sample_weight_contract"]),
        parent_state_features=parent,
        calendar_features=calendar,
        weather_features=weather,
        missing_indicator_features=missing,
        spline_features=splines,
        feature_order=features,
        raw=raw,
    )
