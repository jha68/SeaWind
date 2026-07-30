"""Frozen Cycle 3 seasonal reliability-shrinkage contract."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping


SEASON_MONTHS = {
    "DJF": (12, 1, 2),
    "MAM": (3, 4, 5),
    "JJA": (6, 7, 8),
    "SON": (9, 10, 11),
}


def season_for_month(month: int) -> str:
    if month < 1 or month > 12:
        raise ValueError("month must be in 1..12")
    for season, months in SEASON_MONTHS.items():
        if month in months:
            return season
    raise AssertionError("frozen season mapping is incomplete")


@dataclass(frozen=True)
class ReliabilityConfig:
    hypothesis_id: str
    lineage_id: str
    primary_target: str
    identity_targets: tuple[str, ...]
    team_artifact_dependency: str
    base_component_lineage: str
    base_component_variant: str
    base_component_status: str
    base_correction_cap_cf: float
    season_order: tuple[str, ...]
    prior_reliability: float
    prior_equivalent_rows: int
    minimum_season_official_rows: int
    minimum_season_operational_days: int
    insufficient_support_policy: str
    reliability_bounds: tuple[float, float]
    screen_complete_days: int
    minimum_discovery_days: int
    seed_aggregation_contract: str
    same_lineage_cap_or_weight_grid: str
    raw: Mapping[str, object]

    @property
    def prior_precision(self) -> float:
        return self.prior_equivalent_rows * self.base_correction_cap_cf**2


def load_reliability_config(path: Path) -> ReliabilityConfig:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if raw.get("hypothesis_id") != (
        "T2_E_G1_SEASONAL_RELIABILITY_SHRINKAGE"
    ):
        raise ValueError("reliability hypothesis ID changed")
    if raw.get("lineage_id") != "G1_SEASONAL_RELIABILITY_SHRINKAGE_V1":
        raise ValueError("reliability lineage changed")
    if raw.get("primary_target") != "kpx_group_1":
        raise ValueError("reliability primary target changed")
    identity = tuple(str(value) for value in raw["identity_targets"])
    if identity != ("kpx_group_2", "kpx_group_3"):
        raise ValueError("reliability identity scope changed")
    if raw.get("team_artifact_dependency") != "FORBIDDEN":
        raise ValueError("team artifact dependency must remain forbidden")
    if (
        raw.get("base_component_variant") != "R2_BAYESIAN_RIDGE"
        or raw.get("base_component_status")
        != "REJECTED_COMPONENT_NOT_PARENT"
        or float(raw.get("base_correction_cap_cf", -1.0)) != 0.025
    ):
        raise ValueError("reliability base component contract changed")
    season_order = tuple(str(value) for value in raw["season_order"])
    if season_order != ("DJF", "MAM", "JJA", "SON"):
        raise ValueError("reliability season order changed")
    mapped = {
        str(season): tuple(int(month) for month in months)
        for season, months in raw["season_months"].items()
    }
    if mapped != SEASON_MONTHS:
        raise ValueError("reliability season mapping changed")
    if (
        float(raw["prior_reliability"]) != 0.5
        or int(raw["prior_equivalent_rows"]) != 168
        or int(raw["minimum_season_official_rows"]) != 168
        or int(raw["minimum_season_operational_days"]) != 7
    ):
        raise ValueError("reliability prior or support contract changed")
    if (
        raw.get("insufficient_support_policy")
        != "EXACT_IDENTITY_Q_ZERO"
        or tuple(float(value) for value in raw["reliability_bounds"])
        != (0.0, 1.0)
    ):
        raise ValueError("reliability fallback or bounds changed")
    if (
        raw.get("reliability_formula")
        != "RIDGE_CLOSED_FORM_ZERO_TO_ONE"
        or raw.get("seed_aggregation_contract")
        != "DETERMINISTIC_CLOSED_FORM"
        or raw.get("same_lineage_cap_or_weight_grid") != "FORBIDDEN"
    ):
        raise ValueError("reliability procedure changed")
    if (
        int(raw["screen_complete_days"]) != 30
        or int(raw["minimum_discovery_days"]) != 30
    ):
        raise ValueError("reliability F1 split changed")
    return ReliabilityConfig(
        hypothesis_id=str(raw["hypothesis_id"]),
        lineage_id=str(raw["lineage_id"]),
        primary_target=str(raw["primary_target"]),
        identity_targets=identity,
        team_artifact_dependency=str(raw["team_artifact_dependency"]),
        base_component_lineage=str(raw["base_component_lineage"]),
        base_component_variant=str(raw["base_component_variant"]),
        base_component_status=str(raw["base_component_status"]),
        base_correction_cap_cf=float(raw["base_correction_cap_cf"]),
        season_order=season_order,
        prior_reliability=float(raw["prior_reliability"]),
        prior_equivalent_rows=int(raw["prior_equivalent_rows"]),
        minimum_season_official_rows=int(
            raw["minimum_season_official_rows"]
        ),
        minimum_season_operational_days=int(
            raw["minimum_season_operational_days"]
        ),
        insufficient_support_policy=str(raw["insufficient_support_policy"]),
        reliability_bounds=tuple(
            float(value) for value in raw["reliability_bounds"]
        ),
        screen_complete_days=int(raw["screen_complete_days"]),
        minimum_discovery_days=int(raw["minimum_discovery_days"]),
        seed_aggregation_contract=str(raw["seed_aggregation_contract"]),
        same_lineage_cap_or_weight_grid=str(
            raw["same_lineage_cap_or_weight_grid"]
        ),
        raw=raw,
    )
