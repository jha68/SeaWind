from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from gbdt_v92 import (
    canonical_sha256,
    complete_fit,
    load_family_manifest,
    load_portfolio_contract,
    load_v92_catalog,
    load_v92_contract,
    reserve_fit,
    resolve_signed_artifact,
)


ROOT = Path(__file__).resolve().parents[1]
CONTRACT_PATH = ROOT / "configs/gbdt_v92_contract.json"
CATALOG_PATH = ROOT / "configs/gbdt_v92_candidate_catalog.json"
FAMILY_PATH = ROOT / "configs/gbdt_v92_family_manifest.json"
PORTFOLIO_PATH = ROOT / "configs/gbdt_v92_portfolio_contract.json"


def test_primary_scope_and_budgets_are_g1_only() -> None:
    contract = load_v92_contract(CONTRACT_PATH)
    assert contract.primary_targets == ("kpx_group_1",)
    assert contract.generation_fit_budget == 17
    assert contract.mos_rebuild_fit_budget == 20
    assert contract.lambda_grid == (0.25, 0.5, 1.0)
    assert contract.chronology["F3"] == "accept_reject_family_package_with_f1_lambda"


def test_catalog_contains_three_way_family_contrasts_and_seed_ids() -> None:
    contract = load_v92_contract(CONTRACT_PATH)
    rows = load_v92_catalog(CATALOG_PATH, contract)
    run_ids = {row.run_id for row in rows}
    assert {
        "v92_cat_g1_native_replay",
        "v92_xgb_g1_native_replay",
        "v92_cat_g1_c5_interaction",
        "v92_cat_g1_c6_full_mos",
        "v92_xgb_g1_c5_interaction",
        "v92_xgb_g1_c6_full_mos",
        "v92_cat_g1_c5_interaction_seed137",
        "v92_cat_g1_c6_full_mos_seed137",
        "v92_xgb_g1_c5_interaction_seed137",
        "v92_xgb_g1_c6_full_mos_seed137",
    } == run_ids


def test_family_and_portfolio_contracts_match_weights() -> None:
    contract = load_v92_contract(CONTRACT_PATH)
    families = load_family_manifest(FAMILY_PATH, contract)
    portfolio = load_portfolio_contract(PORTFOLIO_PATH, contract)
    assert families["catboost"].portfolio_weight == 0.7
    assert families["xgboost"].portfolio_weight == 0.1
    assert dict(portfolio.family_weights) == {"catboost": 0.7, "xgboost": 0.1}
    assert portfolio.simultaneous_replacement_allowed is False


def test_contract_rejects_unknown_key_even_with_valid_hash(tmp_path: Path) -> None:
    payload = json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))
    payload["unexpected"] = True
    payload["config_sha256"] = canonical_sha256(payload)
    path = tmp_path / "contract.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="unknown keys"):
        load_v92_contract(path)


def test_seed_ledger_allows_one_run_id_and_two_fold_fits(tmp_path: Path) -> None:
    ledger = tmp_path / "ledger.json"
    run_id = "v92_cat_g1_c6_full_mos_seed137"
    f2 = reserve_fit(ledger, run_id, "F2", 137)
    f3 = reserve_fit(ledger, run_id, "F3", 137)
    complete_fit(ledger, f2, "f2-signature")
    complete_fit(ledger, f3, "f3-signature")
    payload = json.loads(ledger.read_text(encoding="utf-8"))
    assert len({row["run_id"] for row in payload["reservations"]}) == 1
    assert sum(row["status"] == "COMPLETED" for row in payload["reservations"]) == 2
    with pytest.raises(ValueError, match="duplicate"):
        reserve_fit(ledger, run_id, "F3", 137)


def test_seed_ledger_rejects_second_package_run(tmp_path: Path) -> None:
    ledger = tmp_path / "ledger.json"
    reserve_fit(ledger, "v92_cat_g1_c5_interaction_seed137", "F2", 137)
    with pytest.raises(ValueError, match="one-run/two-fit"):
        reserve_fit(ledger, "v92_cat_g1_c6_full_mos_seed137", "F3", 137)


def _write_manifest(root: Path, sha256: str) -> None:
    payload = {
        "version": "test",
        "artifacts": {
            "role": {
                "relative_path": "nested/artifact.bin",
                "basename": "artifact.bin",
                "sha256": sha256,
            }
        },
    }
    payload["config_sha256"] = canonical_sha256(payload)
    config = root / "configs"
    config.mkdir(parents=True)
    (config / "gbdt_v92_artifact_manifest.json").write_text(
        json.dumps(payload), encoding="utf-8"
    )


def test_artifact_resolver_prefers_canonical_data_root(tmp_path: Path) -> None:
    checkout = tmp_path / "checkout"
    data = tmp_path / "data"
    content = b"signed"
    digest = hashlib.sha256(content).hexdigest()
    _write_manifest(checkout, digest)
    for root in (checkout, data):
        path = root / "nested/artifact.bin"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    assert resolve_signed_artifact(checkout, data, "role") == data / "nested/artifact.bin"


def test_artifact_resolver_rejects_conflicting_copy(tmp_path: Path) -> None:
    checkout = tmp_path / "checkout"
    data = tmp_path / "data"
    digest = hashlib.sha256(b"signed").hexdigest()
    _write_manifest(checkout, digest)
    checkout_path = checkout / "nested/artifact.bin"
    checkout_path.parent.mkdir(parents=True)
    checkout_path.write_bytes(b"signed")
    data_path = data / "nested/artifact.bin"
    data_path.parent.mkdir(parents=True)
    data_path.write_bytes(b"conflict")
    with pytest.raises(ValueError, match="hash conflict"):
        resolve_signed_artifact(checkout, data, "role")
