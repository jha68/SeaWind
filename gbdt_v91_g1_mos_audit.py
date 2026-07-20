from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

from gbdt_v9 import canonical_sha256
from mos_gbdt_v9 import MOS_COLUMNS


TARGETS = ("kpx_group_1", "kpx_group_2", "kpx_group_3")


@dataclass(frozen=True)
class MOSSourceAssignment:
    mode: str
    fold_id: str | None


@dataclass(frozen=True)
class G1MOSAuditContract:
    version: str
    consumer_target: str
    consumer_folds: tuple[str, ...]
    mos_columns: tuple[str, ...]
    source_map: Mapping[str, Mapping[str, MOSSourceAssignment]]
    mos_fit_budget: int
    generation_fit_budget: int
    selection_eligible: bool
    state: str
    config_sha256: str


def _exact_keys(payload: Mapping[str, object], expected: set[str], label: str) -> None:
    if set(payload) != expected:
        raise ValueError(f"{label} keys differ from the frozen contract")


def load_g1_mos_audit_contract(path: Path) -> G1MOSAuditContract:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if type(payload) is not dict:
        raise ValueError("G1 MOS audit contract must be an object")
    _exact_keys(
        payload,
        {
            "version",
            "consumer_target",
            "consumer_folds",
            "mos_columns",
            "source_map",
            "budgets",
            "fold_positive_rule",
            "selection_eligible",
            "state",
            "config_sha256",
        },
        "contract",
    )
    if payload["config_sha256"] != canonical_sha256(payload):
        raise ValueError("G1 MOS audit contract hash mismatch")
    _exact_keys(
        payload["budgets"],
        {
            "mos_auxiliary_fits",
            "generation_fits",
            "final_refits",
            "test_predictions",
            "submissions",
        },
        "budget",
    )
    _exact_keys(
        payload["fold_positive_rule"],
        {"official_score_delta_strict_min", "official_ficr_delta_strict_min"},
        "fold positive rule",
    )
    source_payload = payload["source_map"]
    if type(source_payload) is not dict or set(source_payload) != {"G12-F1", "G12-F2"}:
        raise ValueError("source map folds differ from the frozen contract")
    parsed: dict[str, Mapping[str, MOSSourceAssignment]] = {}
    for consumer_fold, assignments in source_payload.items():
        if type(assignments) is not dict or set(assignments) != set(TARGETS):
            raise ValueError("source map target keys differ from the frozen contract")
        target_map: dict[str, MOSSourceAssignment] = {}
        for target, raw in assignments.items():
            if type(raw) is not dict:
                raise ValueError("source assignment must be an object")
            _exact_keys(raw, {"mode", "fold_id"}, "source assignment")
            mode = raw["mode"]
            fold_id = raw["fold_id"]
            if mode not in {"model", "missing"}:
                raise ValueError("source assignment mode is invalid")
            if mode == "model" and not isinstance(fold_id, str):
                raise ValueError("model source assignment requires a fold")
            if mode == "missing" and fold_id is not None:
                raise ValueError("missing source assignment cannot name a fold")
            target_map[str(target)] = MOSSourceAssignment(str(mode), fold_id)
        parsed[str(consumer_fold)] = MappingProxyType(target_map)
    if parsed["G12-F1"]["kpx_group_3"] != MOSSourceAssignment("missing", None):
        raise ValueError("G1 F1 G3 MOS must remain unavailable")
    if parsed["G12-F2"]["kpx_group_3"] != MOSSourceAssignment("model", "G3-F1"):
        raise ValueError("G1 F2 G3 MOS must use G3-F1")
    budgets = payload["budgets"]
    if budgets != {
        "mos_auxiliary_fits": 20,
        "generation_fits": 2,
        "final_refits": 0,
        "test_predictions": 0,
        "submissions": 0,
    }:
        raise ValueError("G1 MOS audit budgets differ from 20+2 diagnostic fits")
    if (
        payload["version"] != "gbdt_v91_g1_mos_audit_contract_v1"
        or payload["consumer_target"] != "kpx_group_1"
        or payload["consumer_folds"] != ["G12-F1", "G12-F2"]
        or tuple(payload["mos_columns"]) != MOS_COLUMNS
        or payload["fold_positive_rule"]
        != {
            "official_score_delta_strict_min": 0.0,
            "official_ficr_delta_strict_min": 0.0,
        }
        or payload["selection_eligible"] is not False
        or payload["state"] != "DIAGNOSTIC_ONLY"
    ):
        raise ValueError("G1 MOS audit frozen fields differ")
    return G1MOSAuditContract(
        version=str(payload["version"]),
        consumer_target=str(payload["consumer_target"]),
        consumer_folds=tuple(map(str, payload["consumer_folds"])),
        mos_columns=tuple(map(str, payload["mos_columns"])),
        source_map=MappingProxyType(parsed),
        mos_fit_budget=int(budgets["mos_auxiliary_fits"]),
        generation_fit_budget=int(budgets["generation_fits"]),
        selection_eligible=bool(payload["selection_eligible"]),
        state=str(payload["state"]),
        config_sha256=str(payload["config_sha256"]),
    )


def source_assignments(
    contract: G1MOSAuditContract, consumer_fold: str
) -> Mapping[str, MOSSourceAssignment]:
    if not isinstance(contract, G1MOSAuditContract):
        raise TypeError("contract must be a G1MOSAuditContract")
    try:
        return contract.source_map[str(consumer_fold)]
    except KeyError as error:
        raise ValueError(f"unsupported G1 consumer fold: {consumer_fold}") from error
