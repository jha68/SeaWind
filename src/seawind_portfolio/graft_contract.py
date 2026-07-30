"""Frozen contract for the artifact-independent G1 diversity graft."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping


@dataclass(frozen=True)
class G1GraftContract:
    schema_version: str
    lineage_id: str
    artifact_independent: bool
    target_scope: tuple[str, ...]
    weights: tuple[float, ...]
    fold_schema_version: str
    seed_aggregation_contract: str
    provider_priority: tuple[str, ...]
    providers: tuple[Mapping[str, object], ...]


def load_g1_graft_contract(path: Path) -> G1GraftContract:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if raw.get("schema_version") != "PORTFOLIO_T1_G1_GRAFT_V1":
        raise ValueError("G1 graft schema version changed")
    if (
        raw.get("artifact_independent") is not True
        or raw.get("team_artifact_dependency") != "FORBIDDEN"
    ):
        raise ValueError("G1 graft must remain artifact-independent")
    weights = tuple(float(value) for value in raw["weights"])
    if weights != (0.1, 0.2, 0.3):
        raise ValueError("G1 graft weight grid changed")
    target_scope = tuple(str(value) for value in raw["target_scope"])
    if target_scope != ("kpx_group_1",):
        raise ValueError("G1 graft target scope changed")
    priority = tuple(str(value) for value in raw["provider_priority"])
    providers = tuple(raw["providers"])
    provider_ids = tuple(str(item["provider_id"]) for item in providers)
    if priority != provider_ids or len(priority) != len(set(priority)):
        raise ValueError("G1 provider priority and provider registry differ")
    if any(item.get("artifact_optional") is not True for item in providers):
        raise ValueError("G1 provider artifact cannot be required")
    return G1GraftContract(
        schema_version=str(raw["schema_version"]),
        lineage_id=str(raw["lineage_id"]),
        artifact_independent=True,
        target_scope=target_scope,
        weights=weights,
        fold_schema_version=str(raw["fold_schema_version"]),
        seed_aggregation_contract=str(raw["seed_aggregation_contract"]),
        provider_priority=priority,
        providers=providers,
    )
