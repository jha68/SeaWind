from __future__ import annotations

import json
from pathlib import Path

import pytest

from gbdt_v91_g1_mos_audit import (
    load_g1_mos_audit_contract,
    source_assignments,
)
from gbdt_v9 import canonical_sha256
from mos_gbdt_v9 import MOS_COLUMNS


ROOT = Path(__file__).resolve().parents[1]
CONTRACT_PATH = ROOT / "configs/gbdt_v91_g1_mos_audit_contract.json"


def test_contract_freezes_leakage_safe_source_map() -> None:
    contract = load_g1_mos_audit_contract(CONTRACT_PATH)
    assert contract.mos_columns == MOS_COLUMNS
    assert contract.mos_fit_budget == 20
    assert contract.generation_fit_budget == 2
    assert contract.selection_eligible is False
    assert source_assignments(contract, "G12-F1")["kpx_group_3"].mode == "missing"
    assert source_assignments(contract, "G12-F2")["kpx_group_3"].fold_id == "G3-F1"


def test_contract_rejects_unknown_rehashed_key(tmp_path: Path) -> None:
    payload = json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))
    payload["unexpected"] = True
    payload["config_sha256"] = canonical_sha256(payload)
    path = tmp_path / "contract.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="keys"):
        load_g1_mos_audit_contract(path)


def test_contract_rejects_leaky_g3_f1_assignment(tmp_path: Path) -> None:
    payload = json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))
    payload["source_map"]["G12-F1"]["kpx_group_3"] = {
        "mode": "model",
        "fold_id": "G3-F1",
    }
    payload["config_sha256"] = canonical_sha256(payload)
    path = tmp_path / "contract.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="G1 F1 G3"):
        load_g1_mos_audit_contract(path)
