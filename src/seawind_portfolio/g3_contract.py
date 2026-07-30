"""Frozen contract for the artifact-independent semantic G3 adapter."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping


G3_INPUT_SCHEMA_VERSION = "G3_COMPACT_STATIC_65_V3"


@dataclass(frozen=True)
class G3AdapterConfig:
    lineage_id: str
    lineage_type: str
    input_schema_version: str
    source_input_dimension: int
    calendar_features: tuple[str, ...]
    weather_features: tuple[str, ...]
    static_features: tuple[str, ...]
    missing_indicator_features: tuple[str, ...]
    minimum_source_complete_days_per_group: int
    minimum_source_rows_per_group: int
    minimum_adapter_rows_floor: int
    source_seeds_f1: tuple[int, ...]
    source_seeds_confirmation: tuple[int, ...]
    seed_aggregation_contract: str
    correction_cap_cf: float
    prior_mean: float
    component_state_schema: str
    available_component_columns: tuple[str, ...]
    raw: Mapping[str, object]


def load_g3_adapter_config(path: Path) -> G3AdapterConfig:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    calendar = tuple(str(value) for value in raw["calendar_features"])
    weather = tuple(str(value) for value in raw["weather_features"])
    static = tuple(str(value) for value in raw["static_features"])
    missing = tuple(f"{value}_missing" for value in weather)
    if raw.get("input_schema_version") != G3_INPUT_SCHEMA_VERSION:
        raise ValueError("G3 input schema version is not frozen V3")
    if "group_id_is_g3" in static:
        raise ValueError("group_id_is_g3 is untrained and forbidden")
    if static != (
        "group_id_is_g1",
        "group_id_is_g2",
        "normalized_group_latitude",
        "normalized_group_longitude",
        "normalized_capacity",
    ):
        raise ValueError("G3 static feature order changed")
    expected_dimension = len(calendar) + len(weather) + len(static) + len(missing)
    if len(calendar) != 6 or len(weather) != 27 or expected_dimension != 65:
        raise ValueError("G3 semantic input must be 6+27+5+27=65")
    if int(raw["source_input_dimension"]) != expected_dimension:
        raise ValueError("G3 source input dimension does not match schema")
    minimum_days = int(raw["minimum_source_complete_days_per_group"])
    structural_rows = max(minimum_days * 24, 20 * expected_dimension)
    if int(raw["minimum_source_rows_per_group"]) != structural_rows:
        raise ValueError("G3 source structural support threshold changed")
    if raw.get("raw_team_artifact_dependency") != "FORBIDDEN":
        raise ValueError("team G3 artifacts must remain forbidden")
    if raw.get("lineage_type") != "NEW_EXPERIMENTAL_LINEAGE":
        raise ValueError("G3 adapter must remain a new experimental lineage")
    state = raw.get("component_state_contract")
    if not isinstance(state, Mapping):
        raise ValueError("G3 component-state inventory contract is missing")
    available = tuple(str(value) for value in state["available_columns"])
    if (
        state.get("schema_id") != "PARENT_ONLY_AVAILABLE_STATE_V1"
        or available != ("parent_cf",)
        or state.get("proxy_substitution") != "FORBIDDEN"
    ):
        raise ValueError("G3 available component-state contract changed")
    return G3AdapterConfig(
        lineage_id=str(raw["lineage_id"]),
        lineage_type=str(raw["lineage_type"]),
        input_schema_version=str(raw["input_schema_version"]),
        source_input_dimension=expected_dimension,
        calendar_features=calendar,
        weather_features=weather,
        static_features=static,
        missing_indicator_features=missing,
        minimum_source_complete_days_per_group=minimum_days,
        minimum_source_rows_per_group=structural_rows,
        minimum_adapter_rows_floor=int(raw["minimum_adapter_rows_floor"]),
        source_seeds_f1=tuple(int(value) for value in raw["source_seeds_f1"]),
        source_seeds_confirmation=tuple(
            int(value) for value in raw["source_seeds_confirmation"]
        ),
        seed_aggregation_contract=str(raw["seed_aggregation_contract"]),
        correction_cap_cf=float(raw["correction_cap_cf"]),
        prior_mean=float(raw["prior_mean"]),
        component_state_schema=str(state["schema_id"]),
        available_component_columns=available,
        raw=raw,
    )
