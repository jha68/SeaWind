from __future__ import annotations

import json
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from gbdt_v91 import (
    V91Status,
    assert_zero_fit_module,
    canonical_sha256,
    load_artifact_manifest,
    load_v91_catalog,
    load_v91_contract,
    write_analysis_ledger,
)


ROOT = Path(__file__).resolve().parents[1]
CONTRACT_PATH = ROOT / "configs/gbdt_v91_contract.json"
CATALOG_PATH = ROOT / "configs/gbdt_v91_candidate_catalog.json"
MANIFEST_PATH = ROOT / "configs/gbdt_v91_artifact_manifest.json"


def _payload(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.mark.parametrize("path", [CONTRACT_PATH, CATALOG_PATH, MANIFEST_PATH])
def test_every_v91_config_has_valid_canonical_self_hash(path: Path) -> None:
    payload = _payload(path)
    assert payload["config_sha256"] == canonical_sha256(payload)


def test_contract_freezes_zero_fit_row_universe_and_routing() -> None:
    contract = load_v91_contract(CONTRACT_PATH)

    assert contract.version == "gbdt_v91_contract_v1"
    assert contract.fold_schema == "rolling_3fold_v3_frozen"
    assert dict(contract.budgets) == {
        "forecast_runs": 0,
        "generation_fits": 0,
        "mos_fits": 0,
        "detector_fits": 0,
        "deterministic_policies": 4,
        "diagnostic_sensitivities": 1,
    }
    assert contract.row_universe["expected_row_count"] == 48_265
    assert contract.row_universe["official_filter_applied"] is False
    assert tuple(contract.row_universe["unique_key"]) == (
        "fold_id",
        "target",
        "forecast_kst_dtm",
    )
    assert contract.condition_slice_reporting == {
        "minimum_rows": 30,
        "minimum_actual_mass_fraction": 0.005,
        "small_slice_state": "DESCRIPTIVE_LOW_SUPPORT",
        "eligible_for_routing": False,
    }
    assert contract.routing_gate["mos_globally_harmful"] == {
        "combination": "ANY",
        "f3_total_max": -0.0003,
        "f3_ficr_max": -0.0006,
    }
    assert contract.routing_gate["mos_target_scope_regression"] == {
        "combination": "ANY",
        "worst_target_f3_total_max": -0.0005,
        "worst_target_f3_ficr_max": -0.001,
    }
    assert "mos_materially_harmful" not in contract.routing_gate
    assert contract.routing_gate["chronology_not_applicable"] == {
        "C6_MINUS_C5": ("g2_2023_12",)
    }
    assert contract.source_partitions == {
        "C5": ("F1", "F2", "F3"),
        "C6": ("F3",),
    }

    with pytest.raises(FrozenInstanceError):
        contract.version = "changed"
    with pytest.raises(TypeError):
        contract.budgets["forecast_runs"] = 1


def test_candidate_catalog_contains_exactly_p0_to_p3() -> None:
    contract = load_v91_contract(CONTRACT_PATH)
    catalog = load_v91_catalog(CATALOG_PATH, contract)

    assert [candidate.candidate_id for candidate in catalog] == [
        "P0",
        "P1",
        "P2",
        "P3",
    ]
    assert catalog[1].g2_policy == "incumbent"
    assert catalog[2].g2_lambda == 0.25
    assert catalog[3].g2_policy == "cap_lgb_component_delta"
    assert catalog[3].g2_lgb_delta_cap_capacity == 0.01
    assert catalog[3].effective_portfolio_delta_cap_capacity == 0.005


def test_artifact_manifest_freezes_hashes_and_partition_coverage() -> None:
    contract = load_v91_contract(CONTRACT_PATH)
    manifest = load_artifact_manifest(MANIFEST_PATH, contract)

    assert manifest["portfolio_rows"].expected_sha256 == (
        "8a1c3f65ac33d0d730a732fe85348fc3376f03ac8d110f3c24021fae7266268b"
    )
    c5 = [item for item in manifest.values() if item.source == "C5"]
    c6 = [item for item in manifest.values() if item.source == "C6"]
    assert len(c5) == 9
    assert len(c6) == 3
    assert {item.fold_id for item in c5} == {"F1", "F2", "F3"}
    assert {item.fold_id for item in c6} == {"F3"}
    assert all(item.allowed_relative_patterns for item in manifest.values())


def test_loader_rejects_unknown_key_even_when_rehashed(tmp_path: Path) -> None:
    payload = _payload(CONTRACT_PATH)
    payload["unexpected"] = True
    payload["config_sha256"] = canonical_sha256(payload)
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="unknown keys"):
        load_v91_contract(path)


@pytest.mark.parametrize(
    "source",
    [
        "import lightgbm\n",
        "import catboost\n",
        "import xgboost\n",
        "model.fit(rows)\n",
        "Path('candidate_submit.csv').write_text('x')\n",
    ],
)
def test_zero_fit_guard_rejects_training_and_submission_code(
    source: str, tmp_path: Path
) -> None:
    module = tmp_path / "bad.py"
    module.write_text(source, encoding="utf-8")
    with pytest.raises(ValueError):
        assert_zero_fit_module(module)


def test_analysis_ledger_rejects_fit_event(tmp_path: Path) -> None:
    path = tmp_path / "ledger.jsonl"
    with pytest.raises(ValueError, match="fit_started"):
        write_analysis_ledger(path, {"event_type": "fit_started"})
    assert not path.exists()


def test_zero_fit_guard_accepts_its_own_guard_module() -> None:
    assert_zero_fit_module(ROOT / "gbdt_v91.py")


def test_status_values_are_exact() -> None:
    assert {status.value for status in V91Status} == {
        "PASS",
        "BLOCKED_MISSING",
        "BLOCKED_AMBIGUOUS_ARTIFACT",
        "BLOCKED_MISSING_OR_MISMATCHED_V9_ARTIFACT",
        "BLOCKED_RECONSTRUCTION_PARITY",
        "FAIL_UNAUTHORIZED_FIT",
    }
