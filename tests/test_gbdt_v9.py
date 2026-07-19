from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from gbdt_v9 import (
    StageAccess,
    allowed_metric_partitions,
    assert_stage_access,
    canonical_sha256,
    load_v9_catalog,
    load_v9_contract,
    load_v9_mos_contract,
    load_v9_portfolio_contract,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "configs"
CONTRACT_PATH = CONFIG_DIR / "gbdt_v9_contract.json"
CATALOG_PATH = CONFIG_DIR / "gbdt_v9_candidate_catalog.json"
MOS_PATH = CONFIG_DIR / "gbdt_v9_mos_contract.json"
PORTFOLIO_PATH = CONFIG_DIR / "gbdt_v9_portfolio_contract.json"

RUN_IDS = (
    "v9_lgb_native_replay",
    "v9_lgb_official_only_control",
    "v9_lgb_kma_compact",
    "v9_lgb_kma_gefs",
    "v9_lgb_full_source",
    "v9_lgb_full_interaction",
    "v9_lgb_full_mos",
)


def _payload(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_payload(path: Path, payload: dict[str, object]) -> None:
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_contract_freezes_exact_thresholds_caps_budget_and_terminal_states() -> None:
    contract = load_v9_contract(CONTRACT_PATH)

    assert contract.fold_schema == "rolling_3fold_v3_frozen"
    assert contract.cutoff == {
        "timezone": "Asia/Seoul",
        "operational_hour": 14,
        "day_offset": -1,
        "strict": True,
    }
    assert contract.surface_gate == {
        "total_min": 0.0003,
        "ficr_min": 0.0,
        "one_minus_nmae_min": -0.0003,
        "worst_target_min": -0.001,
        "volume_abs_max": 0.05,
    }
    assert contract.standalone_gate == {
        "f2_total_min": 0.0,
        "f3_total_min": 0.0,
        "pooled_total_min": 0.0005,
        "pooled_ficr_alternative_min": 0.001,
        "per_fold_ficr_min": -0.0006,
        "worst_target_min": -0.001,
        "volume_abs_max": 0.05,
    }
    assert contract.portfolio_gate == {
        "f2_total_min": 0.0,
        "f3_total_min": 0.0,
        "pooled_total_min": 0.0003,
        "pooled_ficr_min": 0.0,
        "worst_target_min": -0.0005,
        "worst_hard_cohort_min": -0.001,
        "volume_abs_max": 0.05,
    }
    assert contract.confirmation_hold == {
        "portfolio_total_max": -0.0002,
        "ficr_max": -0.0004,
        "worst_hard_cohort_max": -0.001,
    }
    assert contract.feature_caps == {
        "kma_compact": 96,
        "gefs": 48,
        "ecmwf_det": 36,
        "interaction": 64,
        "mos": 6,
    }
    assert contract.budgets == {
        "artifact_runs": 8,
        "generation_outer_fits": 72,
        "mos_auxiliary_prepromotion_fits": 12,
    }
    assert contract.closure_states == (
        "CLOSED_NATIVE_REPLAY_FAILED",
        "CLOSED_NO_SOURCE_FUSION_GAIN",
        "CLOSED_NO_F3_CONFIRMATION",
        "CLOSED_NO_ENSEMBLE_GAIN",
        "HOLD_PROVENANCE",
        "PROMOTE_V9_LGB_SLOT",
    )
    assert len(contract.closure_states) == len(set(contract.closure_states))
    assert "RETAIN_C0_TRAINING_SURFACE" not in contract.closure_states


def test_loaded_contract_is_deeply_immutable() -> None:
    contract = load_v9_contract(CONTRACT_PATH)

    with pytest.raises(FrozenInstanceError):
        contract.fold_schema = "changed"
    with pytest.raises(TypeError):
        contract.surface_gate["total_min"] = 0.0


@pytest.mark.parametrize(
    "path",
    [CONTRACT_PATH, CATALOG_PATH, MOS_PATH, PORTFOLIO_PATH],
)
def test_every_v9_config_has_a_valid_canonical_self_hash(path: Path) -> None:
    payload = _payload(path)
    assert payload["config_sha256"] == canonical_sha256(payload)


def test_contract_loader_rejects_stale_self_hash(tmp_path: Path) -> None:
    payload = _payload(CONTRACT_PATH)
    payload["budgets"]["artifact_runs"] = 9
    path = tmp_path / "tampered-contract.json"
    _write_payload(path, payload)

    with pytest.raises(ValueError, match="canonical SHA-256"):
        load_v9_contract(path)


def test_contract_loader_rejects_unknown_threshold_key_even_when_rehashed(
    tmp_path: Path,
) -> None:
    payload = _payload(CONTRACT_PATH)
    payload["standalone_gate"]["pooled_totla_min"] = 0.0005
    payload["config_sha256"] = canonical_sha256(payload)
    path = tmp_path / "misspelled-threshold.json"
    _write_payload(path, payload)

    with pytest.raises(ValueError, match="standalone_gate.*unknown keys"):
        load_v9_contract(path)


def test_catalog_freezes_exact_cumulative_candidates() -> None:
    contract = load_v9_contract(CONTRACT_PATH)
    catalog = load_v9_catalog(CATALOG_PATH, contract)

    assert [candidate.run_id for candidate in catalog.candidates] == list(RUN_IDS)
    assert catalog.by_id("v9_lgb_kma_gefs").blocks == ("kma_compact", "gefs")
    assert catalog.by_id("v9_lgb_full_source").target_blocks[
        "kpx_group_3"
    ] == ("kma_compact", "gefs", "ecmwf_det")
    assert "ecmwf_det" not in catalog.by_id(
        "v9_lgb_full_source"
    ).target_blocks["kpx_group_1"]


def test_catalog_freezes_c6_as_conditional_on_c4_or_c5() -> None:
    contract = load_v9_contract(CONTRACT_PATH)
    candidate = load_v9_catalog(CATALOG_PATH, contract).by_id("v9_lgb_full_mos")

    assert candidate.status == "conditional"
    assert candidate.blocks == ("mos",)
    assert candidate.conditional_parents == (
        "v9_lgb_full_source",
        "v9_lgb_full_interaction",
    )


def test_catalog_loader_rejects_stale_self_hash(tmp_path: Path) -> None:
    payload = _payload(CATALOG_PATH)
    payload["candidates"][2]["run_id"] = "changed"
    path = tmp_path / "tampered-catalog.json"
    _write_payload(path, payload)

    contract = load_v9_contract(CONTRACT_PATH)
    with pytest.raises(ValueError, match="canonical SHA-256"):
        load_v9_catalog(path, contract)


def test_catalog_loader_rejects_unknown_candidate_key_even_when_rehashed(
    tmp_path: Path,
) -> None:
    payload = _payload(CATALOG_PATH)
    payload["candidates"][0]["statsu"] = "predeclared"
    payload["config_sha256"] = canonical_sha256(payload)
    path = tmp_path / "misspelled-candidate-key.json"
    _write_payload(path, payload)

    contract = load_v9_contract(CONTRACT_PATH)
    with pytest.raises(ValueError, match="candidate.*unknown keys"):
        load_v9_catalog(path, contract)


def test_catalog_loader_rejects_forbidden_open_meteo_token_even_when_rehashed(
    tmp_path: Path,
) -> None:
    payload = _payload(CATALOG_PATH)
    payload["candidates"][2]["blocks"] = ["kma_compact", "Open-Meteo"]
    payload["config_sha256"] = canonical_sha256(payload)
    path = tmp_path / "forbidden-source.json"
    _write_payload(path, payload)

    contract = load_v9_contract(CONTRACT_PATH)
    with pytest.raises(ValueError, match="forbidden source token"):
        load_v9_catalog(path, contract)


def test_catalog_candidates_are_deeply_immutable() -> None:
    contract = load_v9_contract(CONTRACT_PATH)
    catalog = load_v9_catalog(CATALOG_PATH, contract)
    candidate = catalog.by_id("v9_lgb_full_source")

    with pytest.raises(FrozenInstanceError):
        candidate.status = "changed"
    with pytest.raises(TypeError):
        candidate.target_blocks["kpx_group_3"] = ()


def test_mos_contract_freezes_exact_six_columns() -> None:
    payload = _payload(MOS_PATH)

    assert payload["columns"] == [
        "mos_kpx_group_1_wind_speed_pred",
        "mos_kpx_group_1_wind_speed_missing",
        "mos_kpx_group_2_wind_speed_pred",
        "mos_kpx_group_2_wind_speed_missing",
        "mos_kpx_group_3_wind_speed_pred",
        "mos_kpx_group_3_wind_speed_missing",
    ]
    assert payload["max_auxiliary_prepromotion_fits"] == 12
    assert payload["opening_gate"] == {
        "pooled_f1_f2_total_min": 0.0005,
        "ficr_min": 0.0,
        "worst_target_min": -0.0005,
        "source_availability_required": True,
        "chronology_audit_required": True,
    }

    contract = load_v9_mos_contract(MOS_PATH)
    assert contract.columns == tuple(payload["columns"])
    assert contract.train_prediction_mode == "inner_prequential_oof"
    assert contract.model_parameters["learning_rate"] == 0.03
    with pytest.raises(TypeError):
        contract.opening_gate["ficr_min"] = -1.0


@pytest.mark.parametrize(
    ("field_group", "mutate"),
    [
        (
            "chronology",
            lambda payload: payload.__setitem__(
                "train_prediction_mode", "ordinary_in_sample"
            ),
        ),
        (
            "model",
            lambda payload: payload["model_parameters"].__setitem__(
                "learning_rate", 0.04
            ),
        ),
        (
            "gate",
            lambda payload: payload["opening_gate"].__setitem__(
                "pooled_f1_f2_total_min", 0.0004
            ),
        ),
    ],
)
def test_mos_loader_rejects_rehashed_frozen_field_changes(
    tmp_path: Path,
    field_group: str,
    mutate: Callable[[dict[str, object]], None],
) -> None:
    payload = _payload(MOS_PATH)
    mutate(payload)
    payload["config_sha256"] = canonical_sha256(payload)
    path = tmp_path / f"mutated-{field_group}.json"
    _write_payload(path, payload)

    with pytest.raises(ValueError, match="does not match frozen V9 values"):
        load_v9_mos_contract(path)


def test_mos_loader_rejects_unknown_nested_key_even_when_rehashed(
    tmp_path: Path,
) -> None:
    payload = _payload(MOS_PATH)
    payload["model_parameters"]["num_leaf"] = 15
    payload["config_sha256"] = canonical_sha256(payload)
    path = tmp_path / "unknown-mos-key.json"
    _write_payload(path, payload)

    with pytest.raises(ValueError, match="model_parameters.*unknown keys"):
        load_v9_mos_contract(path)


def test_portfolio_contract_freezes_v3_lgb_slot_weights() -> None:
    payload = _payload(PORTFOLIO_PATH)

    assert payload["anchor_run_id"] == "gbdt_weighted_ensemble_v3"
    assert payload["anchor_test_path"] == "open/gbdt_weighted_ensemble_v3_submit.csv"
    assert payload["incumbent_lgb_run_id"] == (
        "lgb_spatial_l1_mixed_a225_b025_v3"
    )
    assert payload["lgb_slot_weights"] == {
        "kpx_group_1": 0.2,
        "kpx_group_2": 0.5,
        "kpx_group_3": 0.05,
    }
    assert payload["renormalization_allowed"] is False
    assert payload["components"] == {
        "cat_group3_target_composed_v3": {
            "family": "catboost",
            "oof_path": "open/cat_group3_target_composed_v3_models/oof_predictions.csv",
            "test_path": "open/cat_group3_target_composed_v3_submit.csv",
        },
        "xgb_group3_target_composed_v3": {
            "family": "xgboost",
            "oof_path": "open/xgb_group3_target_composed_v3_models/oof_predictions.csv",
            "test_path": "open/xgb_group3_target_composed_v3_submit.csv",
        },
        "lgb_group3_target_composed_v3": {
            "family": "lightgbm",
            "oof_path": "open/lgb_group3_target_composed_v3_models/oof_predictions.csv",
            "test_path": "open/lgb_group3_target_composed_v3_submit.csv",
        },
        "lgb_spatial_l1_mixed_a225_b025_v3": {
            "family": "lightgbm",
            "oof_path": (
                "open/lgb_spatial_l1_mixed_a225_b025_v3_models/"
                "oof_predictions.csv"
            ),
            "test_path": "open/lgb_spatial_l1_mixed_a225_b025_v3_submit.csv",
        },
    }
    assert payload["target_weights"] == {
        "kpx_group_1": {
            "cat_group3_target_composed_v3": 0.7,
            "xgb_group3_target_composed_v3": 0.1,
            "lgb_group3_target_composed_v3": 0.0,
            "lgb_spatial_l1_mixed_a225_b025_v3": 0.2,
        },
        "kpx_group_2": {
            "cat_group3_target_composed_v3": 0.25,
            "xgb_group3_target_composed_v3": 0.25,
            "lgb_group3_target_composed_v3": 0.0,
            "lgb_spatial_l1_mixed_a225_b025_v3": 0.5,
        },
        "kpx_group_3": {
            "cat_group3_target_composed_v3": 0.6,
            "xgb_group3_target_composed_v3": 0.35,
            "lgb_group3_target_composed_v3": 0.0,
            "lgb_spatial_l1_mixed_a225_b025_v3": 0.05,
        },
    }

    contract = load_v9_portfolio_contract(PORTFOLIO_PATH)
    assert contract.components == payload["components"]
    assert contract.target_weights == payload["target_weights"]
    with pytest.raises(TypeError):
        contract.target_weights["kpx_group_1"][
            "cat_group3_target_composed_v3"
        ] = 0.0


@pytest.mark.parametrize(
    ("field_group", "mutate"),
    [
        (
            "anchor-path",
            lambda payload: payload.__setitem__(
                "anchor_oof_path", "reports/alternate.csv"
            ),
        ),
        (
            "component-path",
            lambda payload: payload["components"][
                "cat_group3_target_composed_v3"
            ].__setitem__("oof_path", "open/alternate.csv"),
        ),
        (
            "weight",
            lambda payload: payload["target_weights"][
                "kpx_group_1"
            ].__setitem__("cat_group3_target_composed_v3", 0.6),
        ),
    ],
)
def test_portfolio_loader_rejects_rehashed_frozen_field_changes(
    tmp_path: Path,
    field_group: str,
    mutate: Callable[[dict[str, object]], None],
) -> None:
    payload = _payload(PORTFOLIO_PATH)
    mutate(payload)
    payload["config_sha256"] = canonical_sha256(payload)
    path = tmp_path / f"mutated-{field_group}.json"
    _write_payload(path, payload)

    with pytest.raises(ValueError, match="does not match frozen V9 values"):
        load_v9_portfolio_contract(path)


def test_portfolio_loader_rejects_unknown_component_key_even_when_rehashed(
    tmp_path: Path,
) -> None:
    payload = _payload(PORTFOLIO_PATH)
    payload["components"]["cat_group3_target_composed_v3"]["checksum"] = "x"
    payload["config_sha256"] = canonical_sha256(payload)
    path = tmp_path / "unknown-portfolio-key.json"
    _write_payload(path, payload)

    with pytest.raises(ValueError, match="components.*unknown keys"):
        load_v9_portfolio_contract(path)


def _stage_access() -> StageAccess:
    return StageAccess(
        catalog_run_ids=RUN_IDS,
        f1_selected_run_id="v9_lgb_full_source",
        pooled_f1_f2_selected_run_id="v9_lgb_full_source",
    )


def test_stage_access_exposes_only_forward_selected_metric_partitions() -> None:
    selection = _stage_access()

    assert allowed_metric_partitions("F1", selection) == frozenset(
        (run_id, "F1") for run_id in RUN_IDS
    )
    assert allowed_metric_partitions("F2", selection) == frozenset(
        {("v9_lgb_full_source", "F2")}
    )
    assert allowed_metric_partitions("F3", selection) == frozenset(
        {("v9_lgb_full_source", "F3")}
    )


def test_f3_access_is_denied_for_every_unselected_candidate() -> None:
    allowed = allowed_metric_partitions("F3", _stage_access())

    assert_stage_access("v9_lgb_full_source", "F3", allowed)
    for run_id in set(RUN_IDS) - {"v9_lgb_full_source"}:
        with pytest.raises(PermissionError, match="metric partition is sealed"):
            assert_stage_access(run_id, "F3", allowed)


def test_stage_access_rejects_f3_lineage_that_did_not_receive_f2_access() -> None:
    with pytest.raises(ValueError, match="F3 selection must equal the F2 candidate"):
        StageAccess(
            catalog_run_ids=RUN_IDS,
            f1_selected_run_id="v9_lgb_full_source",
            pooled_f1_f2_selected_run_id="v9_lgb_full_interaction",
        )


def test_stage_access_rejects_invented_path_free_catalog_id() -> None:
    with pytest.raises(ValueError, match="exact frozen V9 catalog"):
        StageAccess(catalog_run_ids=RUN_IDS + ("v9_lgb_invented",))


def test_stage_access_rejects_catalog_order_mismatch() -> None:
    with pytest.raises(ValueError, match="exact frozen V9 catalog"):
        StageAccess(catalog_run_ids=tuple(reversed(RUN_IDS)))


def test_stage_access_fails_closed_for_missing_selection_and_paths() -> None:
    missing = StageAccess(catalog_run_ids=RUN_IDS)
    with pytest.raises(ValueError, match="F2 selection is not frozen"):
        allowed_metric_partitions("F2", missing)
    with pytest.raises(ValueError, match="unsupported stage"):
        allowed_metric_partitions("test", _stage_access())
    with pytest.raises((TypeError, ValueError), match="catalog run ID"):
        StageAccess(catalog_run_ids=(Path("/tmp/bypass.json"),))
    with pytest.raises(ValueError, match="catalog run ID"):
        StageAccess(catalog_run_ids=("../bypass",))
