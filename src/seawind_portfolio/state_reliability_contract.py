"""Frozen contract for Cycle 4 G1 state reliability."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping


STATE_RELIABILITY_FEATURES = (
    "base_correction_cf",
    "abs_base_correction_cf",
    "parent_cf",
    "parent_delta_1h_cf",
    "parent_delta_2h_cf",
    "parent_curvature_cf",
    "hour_sin",
    "hour_cos",
    "month_sin",
    "month_cos",
    "gfs_wind_speed_10m",
    "ldaps_wind_speed_10m",
    "gfs_gust_surface",
    "wind_speed_10m_difference",
    "wind_vector_10m_distance",
    "correction_x_parent_cf",
    "correction_x_month_sin",
    "correction_x_month_cos",
    "correction_x_wind_speed_difference",
    "correction_x_gfs_wind_speed",
)


@dataclass(frozen=True)
class StateReliabilityConfig:
    hypothesis_id: str
    lineage_id: str
    primary_target: str
    identity_targets: tuple[str, ...]
    team_artifact_dependency: str
    base_component_variant: str
    base_component_status: str
    base_correction_cap_cf: float
    input_schema_version: str
    feature_order: tuple[str, ...]
    benefit_label_tolerance: float
    model_family: str
    logistic_c: float
    logistic_solver: str
    logistic_max_iter: int
    minimum_history_rows: int
    minimum_history_operational_days: int
    screen_complete_days: int
    minimum_discovery_days: int
    seed_aggregation_contract: str
    same_lineage_cap_or_weight_grid: str
    raw: Mapping[str, object]


def load_state_reliability_config(path: Path) -> StateReliabilityConfig:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if raw.get("hypothesis_id") != "T2_F_G1_STATE_RELIABILITY":
        raise ValueError("state reliability hypothesis changed")
    if raw.get("lineage_id") != "G1_STATE_RELIABILITY_LOGISTIC_V1":
        raise ValueError("state reliability lineage changed")
    if raw.get("primary_target") != "kpx_group_1":
        raise ValueError("state reliability target changed")
    identity = tuple(str(value) for value in raw["identity_targets"])
    if identity != ("kpx_group_2", "kpx_group_3"):
        raise ValueError("state reliability identity targets changed")
    if raw.get("team_artifact_dependency") != "FORBIDDEN":
        raise ValueError("team artifact dependency must remain forbidden")
    if (
        raw.get("base_component_variant") != "R2_BAYESIAN_RIDGE"
        or raw.get("base_component_status")
        != "REJECTED_COMPONENT_NOT_PARENT"
        or float(raw.get("base_correction_cap_cf", -1.0)) != 0.025
    ):
        raise ValueError("state reliability base component changed")
    features = tuple(str(value) for value in raw["feature_order"])
    if (
        raw.get("input_schema_version")
        != "G1_STATE_RELIABILITY_INPUT_V1"
        or features != STATE_RELIABILITY_FEATURES
    ):
        raise ValueError("state reliability feature schema changed")
    if (
        raw.get("benefit_label_formula")
        != "ABS_ERROR_FULL_CORRECTION_STRICTLY_BETTER_THAN_IDENTITY"
        or float(raw["benefit_label_tolerance"]) != 2e-13
        or raw.get("reliability_formula")
        != "CLIP_TWO_TIMES_BENEFIT_PROBABILITY_MINUS_ONE_ZERO_ONE"
    ):
        raise ValueError("state reliability label or mapping changed")
    if (
        raw.get("model_family") != "L2_LOGISTIC_REGRESSION"
        or float(raw["logistic_c"]) != 1.0
        or raw.get("logistic_solver") != "lbfgs"
        or int(raw["logistic_max_iter"]) != 500
        or raw.get("class_weight") != "NONE"
        or raw.get("imputation") != "TRAINING_MEDIAN"
        or raw.get("standardization")
        != "TRAINING_POPULATION_STANDARD_SCALER"
    ):
        raise ValueError("state reliability logistic contract changed")
    if (
        int(raw["minimum_history_rows"]) != 336
        or int(raw["minimum_history_operational_days"]) != 14
        or raw.get("insufficient_support_policy")
        != "EXACT_IDENTITY_Q_ZERO"
        or tuple(float(value) for value in raw["reliability_bounds"])
        != (0.0, 1.0)
    ):
        raise ValueError("state reliability support contract changed")
    if (
        int(raw["screen_complete_days"]) != 30
        or int(raw["minimum_discovery_days"]) != 30
        or raw.get("seed_aggregation_contract")
        != "DETERMINISTIC_SINGLE_FIT"
        or raw.get("same_lineage_cap_or_weight_grid") != "FORBIDDEN"
    ):
        raise ValueError("state reliability selection contract changed")
    return StateReliabilityConfig(
        hypothesis_id=str(raw["hypothesis_id"]),
        lineage_id=str(raw["lineage_id"]),
        primary_target=str(raw["primary_target"]),
        identity_targets=identity,
        team_artifact_dependency=str(raw["team_artifact_dependency"]),
        base_component_variant=str(raw["base_component_variant"]),
        base_component_status=str(raw["base_component_status"]),
        base_correction_cap_cf=float(raw["base_correction_cap_cf"]),
        input_schema_version=str(raw["input_schema_version"]),
        feature_order=features,
        benefit_label_tolerance=float(raw["benefit_label_tolerance"]),
        model_family=str(raw["model_family"]),
        logistic_c=float(raw["logistic_c"]),
        logistic_solver=str(raw["logistic_solver"]),
        logistic_max_iter=int(raw["logistic_max_iter"]),
        minimum_history_rows=int(raw["minimum_history_rows"]),
        minimum_history_operational_days=int(
            raw["minimum_history_operational_days"]
        ),
        screen_complete_days=int(raw["screen_complete_days"]),
        minimum_discovery_days=int(raw["minimum_discovery_days"]),
        seed_aggregation_contract=str(raw["seed_aggregation_contract"]),
        same_lineage_cap_or_weight_grid=str(
            raw["same_lineage_cap_or_weight_grid"]
        ),
        raw=raw,
    )
