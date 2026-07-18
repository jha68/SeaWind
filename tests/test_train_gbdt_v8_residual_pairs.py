from __future__ import annotations

import json
from pathlib import Path

import pytest

from train_gbdt_v8_residual_pairs import (
    EXPECTED_RESIDUAL_CONTRACT_SHA256,
    ResidualContract,
    load_residual_contract,
    residual_contract_sha256,
)


ROOT = Path(__file__).resolve().parents[1]
CONTRACT_PATH = ROOT / "configs" / "gbdt_v8_residual_contract.json"

EXPECTED_NATIVE_FEATURES = (
    "hour_sin",
    "hour_cos",
    "month_sin",
    "month_cos",
    "doy_sin",
    "doy_cos",
    "is_winter",
    "gfs_local_ws10_dw",
    "gfs_local_ws80_dw",
    "gfs_local_ws100_dw",
    "gfs_local_wd100_sin_dw",
    "gfs_local_wd100_cos_dw",
    "gfs_local_shear_100_80_dw",
    "gfs_local_surface_0_gust_dw",
    "gfs_local_air_density_proxy_dw",
    "gfs_local_wind_power_density_proxy_dw",
    "ldaps_local_ws10_dw",
    "ldaps_local_ws50_dw",
    "ldaps_local_wd50_sin_dw",
    "ldaps_local_wd50_cos_dw",
    "ldaps_local_shear_50_10_dw",
    "ldaps_local_wind_component_spread_50_dw",
    "ldaps_local_surface_0_sp_dw",
    "ldaps_local_meanSea_0_prmsl_dw",
    "ldaps_local_etc_0_blh_dw",
    "ldaps_local_air_density_proxy_dw",
    "ldaps_local_wind_power_density_proxy_dw",
    "gfs_ldaps_ws_diff",
    "gfs_ldaps_ws_abs_diff",
    "gfs_ldaps_ws_ratio",
    "gfs_ldaps_ws_p90_diff",
    "gfs_ldaps_ws_p90_abs_diff",
    "gfs_ldaps_ws_p90_ratio",
    "gfs_ldaps_ws_max_diff",
    "gfs_ldaps_ws_max_abs_diff",
    "gfs_ldaps_ws_max_ratio",
    "gfs_ldaps_u_diff",
    "gfs_ldaps_v_diff",
    "gfs_ldaps_vector_diff",
    "gfs_ldaps_direction_diff",
    "forecast_disagreement_index",
)

EXPECTED_CONTEXT_FEATURES = (
    "anchor_prediction_cf",
    "cat_prediction_cf",
    "xgb_prediction_cf",
    "lgb_prediction_cf",
    "family_mean_cf",
    "family_std_cf",
    "family_range_cf",
    "cat_minus_xgb_cf",
    "cat_minus_lgb_cf",
    "xgb_minus_lgb_cf",
    "anchor_minus_family_mean_cf",
)

EXPECTED_MODEL_PARAMETERS = {
    "objective": "regression_l1",
    "metric": "l1",
    "boosting_type": "gbdt",
    "n_estimators": 200,
    "learning_rate": 0.03,
    "num_leaves": 15,
    "max_depth": 4,
    "min_child_samples": 96,
    "min_split_gain": 0.0,
    "subsample": 0.90,
    "subsample_freq": 1,
    "colsample_bytree": 0.75,
    "reg_alpha": 0.10,
    "reg_lambda": 4.0,
    "max_bin": 127,
    "random_state": 42,
    "deterministic": True,
    "force_col_wise": True,
    "n_jobs": 4,
    "verbosity": -1,
}


def test_residual_contract_is_exact_and_hash_pinned() -> None:
    contract = load_residual_contract(CONTRACT_PATH)

    assert isinstance(contract, ResidualContract)
    assert contract.version == "gbdt_v8_residual_contract_v1"
    assert contract.target == "kpx_group_3"
    assert contract.capacity_kwh == 21_000.0
    assert contract.fold_schema == "rolling_3fold_v3_frozen"
    assert contract.native_feature_columns == EXPECTED_NATIVE_FEATURES
    assert contract.prediction_context_columns == EXPECTED_CONTEXT_FEATURES
    assert dict(contract.model_parameters) == EXPECTED_MODEL_PARAMETERS
    assert dict(contract.weight_policy) == {
        "kind": "mixed",
        "alpha": 2.25,
        "beta": 0.25,
    }
    assert contract.external_candidates == (
        "ecmwf_det",
        "ecmwf_det_enfo",
    )
    assert contract.excluded_features == (
        "v6_ecmwf_available",
        "stopped_probability_v2",
    )
    assert contract.run_ids == (
        "v8_g3_residual_base_only_seed42",
        "v8_g3_residual_ext_ecmwf_det_seed42",
        "v8_g3_residual_ext_ecmwf_det_enfo_seed42",
    )
    assert contract.stage_history == {
        "F1": (),
        "F2": ("G3-F1",),
        "F3": ("G3-F1", "G3-F2"),
    }
    assert contract.stage_prediction_fold == {
        "F1": None,
        "F2": "G3-F2",
        "F3": "G3-F3",
    }
    assert contract.stage_expected_rows == {
        "F1": {"fit": 0, "prediction": 0},
        "F2": {"fit": 4416, "prediction": 4368},
        "F3": {"fit": 8784, "prediction": 4410},
    }
    assert contract.f1_state == "UNAVAILABLE_NO_PRE_F1_OOF_CONTEXT"
    assert contract.final_state == "DISABLED_UNTIL_PHASE4_PROMOTION"
    assert contract.artifact_run_budget == 3
    assert contract.fit_budget == 6
    assert contract.contract_sha256 == EXPECTED_RESIDUAL_CONTRACT_SHA256

    payload = json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))
    assert residual_contract_sha256(payload) == EXPECTED_RESIDUAL_CONTRACT_SHA256


@pytest.mark.parametrize(
    ("field", "replacement"),
    [
        ("capacity_kwh", 20_999.0),
        ("native_feature_columns", list(reversed(EXPECTED_NATIVE_FEATURES))),
        ("prediction_context_columns", list(reversed(EXPECTED_CONTEXT_FEATURES))),
        ("artifact_run_budget", 4),
        ("fit_budget", 7),
    ],
)
def test_residual_contract_rejects_tampering(
    tmp_path: Path, field: str, replacement: object
) -> None:
    payload = json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))
    payload[field] = replacement
    payload["contract_sha256"] = residual_contract_sha256(payload)
    path = tmp_path / "contract.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="contract"):
        load_residual_contract(path)


def test_residual_contract_nested_values_are_immutable() -> None:
    contract = load_residual_contract(CONTRACT_PATH)

    with pytest.raises(TypeError):
        contract.model_parameters["n_estimators"] = 1  # type: ignore[index]
    with pytest.raises(TypeError):
        contract.weight_policy["alpha"] = 0.0  # type: ignore[index]
    with pytest.raises(TypeError):
        contract.stage_history["F2"] = ()  # type: ignore[index]
    with pytest.raises(TypeError):
        contract.stage_expected_rows["F2"]["fit"] = 1  # type: ignore[index]


def test_residual_contract_rejects_nullable_or_wrong_exact_json_types(
    tmp_path: Path,
) -> None:
    for field, replacement in (
        ("target", None),
        ("artifact_run_budget", True),
        ("native_feature_columns", {"features": list(EXPECTED_NATIVE_FEATURES)}),
    ):
        payload = json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))
        payload[field] = replacement
        payload["contract_sha256"] = residual_contract_sha256(payload)
        path = tmp_path / f"{field}.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(ValueError, match="contract"):
            load_residual_contract(path)
