from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import train_gbdt_v8_residual_pairs as residual_training
from train_gbdt_v8_residual_pairs import (
    EXPECTED_RESIDUAL_CONTRACT_SHA256,
    ResidualCandidate,
    ResidualContract,
    build_prediction_context,
    build_residual_feature_lineage,
    fit_residual_stage,
    load_residual_contract,
    persist_residual_candidate,
    residual_feature_columns,
    residual_contract_sha256,
    run_residual_batch,
    stage_training_weights,
    train_residual_candidate,
    validate_survivors,
    verify_residual_execution_contract,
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


def _bundle_with_external_lineage() -> SimpleNamespace:
    contract = load_residual_contract(CONTRACT_PATH)
    external = (
        "v6_ecmwf_det_u10",
        "v6_ecmwf_det_v10",
        "v6_ecmwf_available",
        "v6_ecmwf_enfo_u10",
    )
    columns = (
        *contract.native_feature_columns,
        *contract.prediction_context_columns,
        *external,
    )
    frame = pd.DataFrame(
        {column: pd.Series([1.0, 2.0], dtype="float64") for column in columns}
    )
    lineage = [
        {
            "run_id": "synthetic",
            "target": "kpx_group_3",
            "feature": "v6_ecmwf_det_u10",
            "block_id": "ecmwf_det_g3",
            "source_id": "ecmwf_det",
            "independence_family": "ECMWF_FAMILY",
            "source_lineage": "EXTERNAL|EXTERNAL:ecmwf_det",
            "dtype": "float64",
        },
        {
            "run_id": "synthetic",
            "target": "kpx_group_3",
            "feature": "v6_ecmwf_det_v10",
            "block_id": "ecmwf_det_g3",
            "source_id": "ecmwf_det",
            "independence_family": "ECMWF_FAMILY",
            "source_lineage": "EXTERNAL|EXTERNAL:ecmwf_det",
            "dtype": "float64",
        },
        {
            "run_id": "synthetic",
            "target": "kpx_group_3",
            "feature": "v6_ecmwf_available",
            "block_id": "ecmwf_det_g3",
            "source_id": "ecmwf_det",
            "independence_family": "ECMWF_FAMILY",
            "source_lineage": "EXTERNAL|EXTERNAL:ecmwf_det",
            "dtype": "float64",
        },
        {
            "run_id": "synthetic",
            "target": "kpx_group_3",
            "feature": "v6_ecmwf_enfo_u10",
            "block_id": "ecmwf_enfo_g3",
            "source_id": "ecmwf_enfo",
            "independence_family": "ECMWF_FAMILY",
            "source_lineage": "EXTERNAL|EXTERNAL:ecmwf_enfo",
            "dtype": "float64",
        },
    ]
    return SimpleNamespace(
        x_train={"kpx_group_3": frame},
        x_test={"kpx_group_3": frame.copy()},
        audit={"g3a_feature_lineage": lineage},
    )


def test_residual_feature_columns_preserve_matched_prefix_and_frozen_delta() -> None:
    bundle = _bundle_with_external_lineage()
    contract = load_residual_contract(CONTRACT_PATH)

    base = residual_feature_columns(bundle, ())
    det = residual_feature_columns(bundle, ("ecmwf_det_g3",))
    det_enfo = residual_feature_columns(
        bundle, ("ecmwf_det_g3", "ecmwf_enfo_g3")
    )

    assert base == (
        *contract.native_feature_columns,
        *contract.prediction_context_columns,
    )
    assert det[: len(base)] == base
    assert det_enfo[: len(base)] == base
    assert det[len(base) :] == (
        "v6_ecmwf_det_u10",
        "v6_ecmwf_det_v10",
    )
    assert det_enfo[len(base) :] == (
        "v6_ecmwf_det_u10",
        "v6_ecmwf_det_v10",
        "v6_ecmwf_enfo_u10",
    )
    assert "v6_ecmwf_available" not in det_enfo

    with pytest.raises(ValueError, match="frozen external"):
        residual_feature_columns(bundle, ("ecmwf_thermo_g3",))


def test_base_lineage_is_external_free_and_external_delta_is_explicit() -> None:
    bundle = _bundle_with_external_lineage()
    base = build_residual_feature_lineage(bundle, ())
    external = build_residual_feature_lineage(bundle, ("ecmwf_det_g3",))

    assert set(base["source_lineage"].str.split("|").explode()) <= {
        "GFS",
        "LDAPS",
        "PREDICTION_CONTEXT",
        "TIME",
        "STATIC",
    }
    assert not base["source_lineage"].str.contains("EXTERNAL").any()
    delta = external.loc[~external["feature"].isin(base["feature"])]
    assert tuple(delta["feature"]) == (
        "v6_ecmwf_det_u10",
        "v6_ecmwf_det_v10",
    )
    assert set(delta["block_id"]) == {"ecmwf_det_g3"}
    assert set(delta["source_lineage"]) == {
        "EXTERNAL|EXTERNAL:ecmwf_det"
    }


OOF_KEYS = ("target", "fold_id", "forecast_kst_dtm")


def _write_prediction_artifacts(root: Path, *, mismatch: str | None = None) -> None:
    contract = load_residual_contract(CONTRACT_PATH)
    rows = []
    for fold, start, count in (
        ("G3-F1", "2023-07-01", 4),
        ("G3-F2", "2024-01-01", 3),
        ("G3-F3", "2024-07-01", 2),
    ):
        for index, timestamp in enumerate(pd.date_range(start, periods=count, freq="h")):
            rows.append(
                {
                    "target": "kpx_group_3",
                    "fold_id": fold,
                    "forecast_kst_dtm": timestamp,
                    "actual": 8_000.0 + index,
                    "prediction": 7_500.0 + index,
                }
            )
    anchor = pd.DataFrame(rows)
    for role, relative in contract.prediction_context_artifacts.items():
        frame = anchor.copy()
        frame["prediction"] += {
            "anchor": 0.0,
            "cat": 100.0,
            "xgb": -100.0,
            "lgb": 50.0,
        }[role]
        if mismatch == role:
            frame.loc[0, "actual"] += 1.0
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(path, index=False)


def test_prediction_context_uses_exact_aligned_keys_actuals_and_definitions(
    tmp_path: Path,
) -> None:
    _write_prediction_artifacts(tmp_path)
    contract = load_residual_contract(CONTRACT_PATH)

    context = build_prediction_context(tmp_path, contract)

    assert tuple(context.columns) == (
        *OOF_KEYS,
        "actual",
        *contract.prediction_context_columns,
    )
    assert len(context) == 9
    expected_components = np.array([7_600.0, 7_400.0, 7_550.0]) / 21_000.0
    assert context.loc[0, "family_mean_cf"] == pytest.approx(
        expected_components.mean()
    )
    assert context.loc[0, "family_std_cf"] == pytest.approx(
        expected_components.std(ddof=0)
    )
    assert context.loc[0, "family_range_cf"] == pytest.approx(
        expected_components.max() - expected_components.min()
    )
    assert context.loc[0, "cat_minus_xgb_cf"] == pytest.approx(200.0 / 21_000.0)
    assert context.loc[0, "anchor_minus_family_mean_cf"] == pytest.approx(
        7_500.0 / 21_000.0 - expected_components.mean()
    )

    _write_prediction_artifacts(tmp_path, mismatch="xgb")
    with pytest.raises(ValueError, match="actual"):
        build_prediction_context(tmp_path, contract)


def test_prediction_context_selects_g3_from_full_anchor_and_lgb_artifacts(
    tmp_path: Path,
) -> None:
    _write_prediction_artifacts(tmp_path)
    contract = load_residual_contract(CONTRACT_PATH)
    for role in ("anchor", "lgb"):
        path = tmp_path / contract.prediction_context_artifacts[role]
        frame = pd.read_csv(path)
        extra = frame.iloc[[0]].assign(
            target="kpx_group_1",
            fold_id="G12-F1",
        )
        pd.concat([frame, extra], ignore_index=True).to_csv(path, index=False)

    context = build_prediction_context(tmp_path, contract)

    assert len(context) == 9
    assert set(context["target"]) == {"kpx_group_3"}


def _synthetic_stage_frame(stage: str) -> tuple[pd.DataFrame, tuple[str, ...]]:
    contract = load_residual_contract(CONTRACT_PATH)
    rng = np.random.default_rng(20260718)
    features = contract.native_feature_columns + contract.prediction_context_columns
    if stage == "F2":
        fold_rows = (("G3-F1", "2023-07-01", 180), ("G3-F2", "2024-01-01", 24))
    else:
        fold_rows = (
            ("G3-F1", "2023-07-01", 100),
            ("G3-F2", "2024-01-01", 100),
            ("G3-F3", "2024-07-01", 24),
        )
    rows: list[dict[str, object]] = []
    for fold, start, count in fold_rows:
        for position, timestamp in enumerate(pd.date_range(start, periods=count, freq="h")):
            row: dict[str, object] = {
                "target": "kpx_group_3",
                "fold_id": fold,
                "forecast_kst_dtm": timestamp,
                "actual": 8_000.0 + position * 2.0,
                "anchor_prediction": 7_600.0 + position,
            }
            for index, feature in enumerate(features):
                row[feature] = float(rng.normal(loc=index / 100.0, scale=0.1))
            rows.append(row)
    return pd.DataFrame(rows), features


@pytest.mark.parametrize("stage", ["F2", "F3"])
def test_validation_actual_mutation_cannot_change_stage_prediction(stage: str) -> None:
    frame, features = _synthetic_stage_frame(stage)
    contract = load_residual_contract(CONTRACT_PATH)

    first = fit_residual_stage(
        frame, features, stage, contract, enforce_expected_rows=False
    )
    mutated = frame.copy()
    valid_fold = contract.stage_prediction_fold[stage]
    mutated.loc[mutated["fold_id"].eq(valid_fold), "actual"] += 9_999.0
    second = fit_residual_stage(
        mutated, features, stage, contract, enforce_expected_rows=False
    )

    assert np.array_equal(
        first.predictions["delta_cf_raw"].to_numpy(),
        second.predictions["delta_cf_raw"].to_numpy(),
    )
    assert np.array_equal(
        first.predictions["prediction"].to_numpy(),
        second.predictions["prediction"].to_numpy(),
    )
    assert first.metadata["early_stopping"] is False
    assert first.metadata["n_estimators"] == 200
    assert float(first.metadata["model_fit_elapsed_seconds"]) >= 0.0
    assert float(first.metadata["prediction_elapsed_seconds"]) >= 0.0
    assert first.metadata["history_folds"] == list(contract.stage_history[stage])
    assert first.metadata["prediction_fold"] == valid_fold
    assert first.metadata["fit_max_timestamp"] < first.metadata[
        "prediction_min_timestamp"
    ]


def test_f1_is_explicitly_unavailable_and_final_is_disabled() -> None:
    frame, features = _synthetic_stage_frame("F2")
    contract = load_residual_contract(CONTRACT_PATH)

    result = fit_residual_stage(
        frame, features, "F1", contract, enforce_expected_rows=False
    )

    assert result.model is None
    assert result.predictions.empty
    assert result.metadata == {
        "stage": "F1",
        "state": "UNAVAILABLE_NO_PRE_F1_OOF_CONTEXT",
        "fit_rows": 0,
        "prediction_rows": 0,
        "promotable": False,
    }
    with pytest.raises(ValueError, match="FINAL.*disabled"):
        fit_residual_stage(
            frame, features, "FINAL", contract, enforce_expected_rows=False
        )


def test_training_weights_are_history_only_deterministic_and_byte_identical() -> None:
    frame, _ = _synthetic_stage_frame("F3")
    contract = load_residual_contract(CONTRACT_PATH)

    first = stage_training_weights(frame, "F3", contract)
    mutated = frame.copy()
    mutated.loc[mutated["fold_id"].eq("G3-F3"), "actual"] = 99_999.0
    second = stage_training_weights(mutated, "F3", contract)

    assert first.dtype == np.dtype("float64")
    assert first.tobytes() == second.tobytes()
    assert len(first) == 200


@pytest.mark.parametrize("stage", ["F2", "F3"])
def test_stage_fit_is_invariant_to_input_row_order(stage: str) -> None:
    frame, features = _synthetic_stage_frame(stage)
    contract = load_residual_contract(CONTRACT_PATH)

    ordered = fit_residual_stage(
        frame, features, stage, contract, enforce_expected_rows=False
    )
    shuffled = fit_residual_stage(
        frame.sample(frac=1.0, random_state=42).reset_index(drop=True),
        features,
        stage,
        contract,
        enforce_expected_rows=False,
    )

    assert ordered.metadata["weight_sha256"] == shuffled.metadata["weight_sha256"]
    assert ordered.metadata["training_row_fingerprint"] == shuffled.metadata[
        "training_row_fingerprint"
    ]
    assert np.array_equal(
        ordered.predictions["delta_cf_raw"].to_numpy(),
        shuffled.predictions["delta_cf_raw"].to_numpy(),
    )


def test_consumed_feature_fingerprint_is_order_stable_and_value_sensitive() -> None:
    frame, features = _synthetic_stage_frame("F3")

    original = residual_training.consumed_feature_matrix_sha256(frame, features)
    shuffled = residual_training.consumed_feature_matrix_sha256(
        frame.sample(frac=1.0, random_state=42).reset_index(drop=True), features
    )
    mutated = frame.copy()
    mutated.loc[0, features[0]] += 1.0

    assert original == shuffled
    assert original != residual_training.consumed_feature_matrix_sha256(
        mutated, features
    )


def test_survivors_are_exactly_the_committed_phase1a_pair(tmp_path: Path) -> None:
    path = tmp_path / "survivors.json"
    path.write_text(
        json.dumps(
            {
                "phase1a": {
                    "selection": {
                        "selection_fold": "G3-F1",
                        "survivor_cap": 2,
                        "survivors": ["ecmwf_det", "ecmwf_det_enfo"],
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    contract = load_residual_contract(CONTRACT_PATH)

    candidates = validate_survivors(path, contract)

    assert candidates == (
        ResidualCandidate("v8_g3_residual_base_only_seed42", ()),
        ResidualCandidate(
            "v8_g3_residual_ext_ecmwf_det_seed42", ("ecmwf_det_g3",)
        ),
        ResidualCandidate(
            "v8_g3_residual_ext_ecmwf_det_enfo_seed42",
            ("ecmwf_det_g3", "ecmwf_enfo_g3"),
        ),
    )

    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["phase1a"]["selection"]["survivors"].reverse()
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="survivors"):
        validate_survivors(path, contract)


def _copy_residual_contract(root: Path) -> None:
    path = root / "configs" / "gbdt_v8_residual_contract.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(CONTRACT_PATH.read_bytes())


def test_train_residual_candidate_f1_writes_explicit_unavailable_status(
    tmp_path: Path,
) -> None:
    _copy_residual_contract(tmp_path)
    candidate = ResidualCandidate("v8_g3_residual_base_only_seed42", ())

    paths = train_residual_candidate(candidate, "F1", tmp_path)

    assert set(paths) == {"root", "stage_status"}
    status = json.loads(paths["stage_status"].read_text(encoding="utf-8"))
    assert status == {
        "stage": "F1",
        "state": "UNAVAILABLE_NO_PRE_F1_OOF_CONTEXT",
        "fit_rows": 0,
        "prediction_rows": 0,
        "promotable": False,
    }
    assert not list(paths["root"].rglob("*.txt"))
    assert not list(paths["root"].rglob("*_submit.csv"))

    with pytest.raises(ValueError, match="FINAL.*disabled"):
        train_residual_candidate(candidate, "FINAL", tmp_path)


def test_persisted_candidate_contains_f2_f3_models_predictions_and_provenance(
    tmp_path: Path,
) -> None:
    contract = load_residual_contract(CONTRACT_PATH)
    candidate = ResidualCandidate("v8_g3_residual_base_only_seed42", ())
    f2_frame, features = _synthetic_stage_frame("F2")
    f3_frame, _ = _synthetic_stage_frame("F3")
    f2 = fit_residual_stage(
        f2_frame, features, "F2", contract, enforce_expected_rows=False
    )
    f3 = fit_residual_stage(
        f3_frame, features, "F3", contract, enforce_expected_rows=False
    )
    lineage = pd.DataFrame(
        {
            "target": contract.target,
            "feature": features,
            "block_id": "",
            "source_id": "",
            "independence_family": "",
            "source_lineage": [
                "PREDICTION_CONTEXT" for _ in features
            ],
            "dtype": "float64",
        }
    )

    paths = persist_residual_candidate(
        tmp_path,
        candidate,
        features,
        lineage,
        {"F2": f2, "F3": f3},
        contract,
        input_hashes={"anchor": "a" * 64},
    )

    assert paths["oof"].is_file()
    assert paths["config"].is_file()
    assert paths["lineage"].is_file()
    assert paths["metrics"].is_file()
    assert (paths["models"] / "kpx_group_3_F2.txt").is_file()
    assert (paths["models"] / "kpx_group_3_F3.txt").is_file()
    assert not list(paths["root"].rglob("*FINAL*"))
    assert not list(paths["root"].rglob("*_submit.csv"))
    oof = pd.read_parquet(paths["oof"])
    assert set(oof["fold_id"]) == {"G3-F2", "G3-F3"}
    assert "delta_cf_raw" in oof
    assert "corrected_prediction_raw" in oof
    assert oof["prediction"].between(0.0, 21_000.0).all()
    config = json.loads(paths["config"].read_text(encoding="utf-8"))
    assert config["contract_sha256"] == EXPECTED_RESIDUAL_CONTRACT_SHA256
    assert config["final_state"] == "DISABLED_UNTIL_PHASE4_PROMOTION"
    assert config["fit_count"] == 2
    assert config["artifact_run_count"] == 1
    assert config["input_hashes"] == {"anchor": "a" * 64}
    assert config["environment_fingerprint"]
    assert config["feature_schema_hash"]
    assert config["native_context_schema_hash"]
    assert config["stage_metadata"]["F2"]["weight_sha256"]
    assert config["stage_metadata"]["F3"]["weight_sha256"]


def test_run_batch_executes_exactly_three_runs_and_six_f2_f3_fits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _copy_residual_contract(tmp_path)
    survivors = tmp_path / "survivors.json"
    survivors.write_text(
        json.dumps(
            {
                "phase1a": {
                    "selection": {
                        "selection_fold": "G3-F1",
                        "survivor_cap": 2,
                        "survivors": ["ecmwf_det", "ecmwf_det_enfo"],
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    fit_calls: list[tuple[str, str]] = []
    persisted_input_hashes: list[dict[str, str]] = []

    monkeypatch.setattr(
        residual_training,
        "build_prediction_context",
        lambda root, contract: pd.DataFrame(),
    )
    monkeypatch.setattr(
        residual_training,
        "build_base_feature_bundle",
        lambda root: SimpleNamespace(),
    )
    monkeypatch.setattr(
        residual_training,
        "residual_input_hashes",
        lambda root, contract, survivors_path: {},
    )

    def fake_prepare(root, bundle, context, candidate, contract):
        residual_training._ACTIVE_TEST_RUN_ID = candidate.run_id
        frame, features = _synthetic_stage_frame("F3")
        lineage = pd.DataFrame({"feature": features})
        return frame, features, lineage

    monkeypatch.setattr(
        residual_training, "prepare_residual_candidate_frame", fake_prepare
    )

    def fake_fit(frame, features, stage, contract, **kwargs):
        fit_calls.append((residual_training._ACTIVE_TEST_RUN_ID, stage))
        predictions = pd.DataFrame(
            {
                "target": ["kpx_group_3"],
                "fold_id": [f"G3-{stage}"],
                "forecast_kst_dtm": [pd.Timestamp("2024-01-01")],
                "actual": [1.0],
                "anchor_prediction": [1.0],
                "delta_cf_raw": [0.0],
                "corrected_prediction_raw": [1.0],
                "prediction": [1.0],
                "was_clipped": [False],
            }
        )
        return residual_training.ResidualStageFit(
            None, predictions, {"stage": stage, "weight_sha256": "w"}
        )

    monkeypatch.setattr(residual_training, "fit_residual_stage", fake_fit)

    def fake_persist(root, candidate, *args, **kwargs):
        persisted_input_hashes.append(dict(kwargs["input_hashes"]))
        artifact = root / "reports" / "artifacts" / candidate.run_id
        artifact.mkdir(parents=True, exist_ok=True)
        config = artifact / "candidate_config.json"
        config.write_text("{}", encoding="utf-8")
        oof = artifact / "oof_predictions.parquet"
        metrics = artifact / "fold_metrics.csv"
        lineage = artifact / "feature_lineage.csv"
        models = artifact / "models"
        models.mkdir(exist_ok=True)
        oof.write_bytes(b"oof")
        metrics.write_text("metric\n", encoding="utf-8")
        lineage.write_text("feature\n", encoding="utf-8")
        return {
            "root": artifact,
            "config": config,
            "oof": oof,
            "metrics": metrics,
            "lineage": lineage,
            "models": models,
        }

    monkeypatch.setattr(
        residual_training, "persist_residual_candidate", fake_persist
    )
    residual_training._ACTIVE_TEST_RUN_ID = ""

    rows = run_residual_batch(tmp_path, survivors)

    assert len(rows) == 3
    assert [row["run_id"] for row in rows] == [
        "v8_g3_residual_base_only_seed42",
        "v8_g3_residual_ext_ecmwf_det_seed42",
        "v8_g3_residual_ext_ecmwf_det_enfo_seed42",
    ]
    assert fit_calls == [
        ("v8_g3_residual_base_only_seed42", "F2"),
        ("v8_g3_residual_base_only_seed42", "F3"),
        ("v8_g3_residual_ext_ecmwf_det_seed42", "F2"),
        ("v8_g3_residual_ext_ecmwf_det_seed42", "F3"),
        ("v8_g3_residual_ext_ecmwf_det_enfo_seed42", "F2"),
        ("v8_g3_residual_ext_ecmwf_det_enfo_seed42", "F3"),
    ]
    assert len(persisted_input_hashes) == 3
    assert all(
        len(item["consumed_residual_frame_sha256"]) == 64
        for item in persisted_input_hashes
    )
    manifest = json.loads(
        (
            tmp_path
            / "reports"
            / "analysis_runs"
            / "gbdt_v8_residual_pair_manifest.json"
        ).read_text(encoding="utf-8")
    )
    assert manifest["artifact_run_count"] == 3
    assert manifest["fit_count"] == 6
    assert manifest["f1_state"] == "UNAVAILABLE_NO_PRE_F1_OOF_CONTEXT"
    assert manifest["final_state"] == "DISABLED_UNTIL_PHASE4_PROMOTION"


def test_execution_contract_consumes_exact_residual_and_candidate_hashes() -> None:
    verified = verify_residual_execution_contract(
        ROOT,
        EXPECTED_RESIDUAL_CONTRACT_SHA256,
        "2bb6a6427b88e1335db02201677d97c17f2230c60dc32d205830232f425dd98c",
    )

    assert verified == {
        "residual_contract_sha256": EXPECTED_RESIDUAL_CONTRACT_SHA256,
        "candidate_catalog_sha256": (
            "2bb6a6427b88e1335db02201677d97c17f2230c60dc32d205830232f425dd98c"
        ),
    }
    with pytest.raises(ValueError, match="catalog hash"):
        verify_residual_execution_contract(
            ROOT,
            EXPECTED_RESIDUAL_CONTRACT_SHA256,
            "0" * 64,
        )
