import json
from dataclasses import FrozenInstanceError, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import train_gbdt_group3_v3 as group3
from features_gbdt_v2 import CAPACITY_KWH, TARGET_COLS
from train_gbdt_candidates_v2 import target_hyperparams
from train_gbdt_group3_v3 import (
    assert_target_oof_keys,
    append_stopped_features,
    build_target_arg_parser,
    compose_family_candidate,
    conditional_stopped_candidates,
    create_group3_summary,
    expected_target_oof_keys,
    load_target_result,
    phase2_target_specs,
    select_target_specs,
    stopped_power_gate,
    target_artifact_paths,
    target_signature_payload,
    train_stopped_candidate,
    train_target_candidate,
)
from validation_gbdt_v3 import (
    FOLD_SCHEMA_VERSION,
    canonical_sha256,
    fold_schema_fingerprint,
    oof_key_fingerprint,
)


def fake_spec(alpha=2.25, profile="default"):
    return replace(
        phase2_target_specs()[3],
        alpha=alpha,
        regularization_profile=profile,
    )


def stopped_metrics(robust, g1=.590, g2=.580, g3=.570):
    return {
        "robust_score": robust,
        "target_robust": {
            "kpx_group_1": g1,
            "kpx_group_2": g2,
            "kpx_group_3": g3,
        },
    }


def test_stopped_gate_passes_on_overall_gain():
    decision = stopped_power_gate(
        base=stopped_metrics(robust=.580, g3=.570),
        stopped=stopped_metrics(robust=.5806, g3=.5702),
    )

    assert decision["pass"] is True
    assert decision["overall_gain"] == pytest.approx(.0006)
    assert decision["overall_gate_pass"] is True
    assert decision["other_target_guard_pass"] is True


def test_stopped_gate_passes_on_group3_gain_with_other_target_guard():
    decision = stopped_power_gate(
        base=stopped_metrics(robust=.580, g1=.590, g2=.580, g3=.570),
        stopped=stopped_metrics(robust=.5801, g1=.5892, g2=.5795, g3=.5711),
    )

    assert decision["pass"] is True
    assert decision["group3_gain"] == pytest.approx(.0011)
    assert decision["group3_gate_pass"] is True
    assert decision["other_target_deltas"]["kpx_group_1"] == pytest.approx(-.0008)


def test_stopped_gate_rejects_other_target_drop():
    decision = stopped_power_gate(
        base=stopped_metrics(robust=.580, g1=.590, g2=.580, g3=.570),
        stopped=stopped_metrics(robust=.581, g1=.5888, g2=.580, g3=.571),
    )

    assert decision["pass"] is False
    assert decision["other_target_guard_pass"] is False
    assert decision["reason"] == "other_target_drop_exceeds_0.001"


def test_stopped_gate_thresholds_are_inclusive_at_decimal_boundaries():
    decision = stopped_power_gate(
        base=stopped_metrics(robust=.5800, g1=.5900, g2=.5800, g3=.5700),
        stopped=stopped_metrics(robust=.5805, g1=.5890, g2=.5790, g3=.5700),
    )

    assert decision["pass"] is True
    assert decision["overall_gate_pass"] is True
    assert decision["other_target_guard_pass"] is True


def test_stopped_features_append_exact_columns_and_preserve_index():
    base = pd.DataFrame({"wind": [4.0, 8.0]}, index=[2, 7])
    probability = pd.Series([.25, .75], index=[2, 7])
    fallback = pd.Series([False, True], index=[2, 7])

    joined = append_stopped_features(base, probability, fallback)

    assert list(joined.columns) == [
        "wind",
        "p_stopped",
        "p_stopped_prior_fallback",
    ]
    assert joined.index.equals(base.index)
    assert joined["p_stopped"].tolist() == [.25, .75]
    assert joined["p_stopped_prior_fallback"].tolist() == [0.0, 1.0]


def test_stopped_features_reject_index_or_schema_mismatch():
    base = pd.DataFrame({"wind": [4.0, 8.0]}, index=[2, 7])

    with pytest.raises(ValueError, match="index mismatch"):
        append_stopped_features(
            base,
            pd.Series([.25, .75], index=[7, 2]),
            pd.Series([False, True], index=[2, 7]),
        )
    with pytest.raises(ValueError, match="already contains"):
        append_stopped_features(
            base.assign(p_stopped=0.0),
            pd.Series([.25, .75], index=[2, 7]),
            pd.Series([False, True], index=[2, 7]),
        )


def test_conditional_stopped_candidates_run_lightgbm_first_and_gate_other_families():
    assert conditional_stopped_candidates(lightgbm_gate_pass=False) == [
        ("lightgbm", "lgb_spatial_l1_genw_stopped_v3")
    ]
    assert conditional_stopped_candidates(lightgbm_gate_pass=True) == [
        ("lightgbm", "lgb_spatial_l1_genw_stopped_v3"),
        ("catboost", "cat_spatial_mae_genw_stopped_v3"),
        ("xgboost", "xgb_spatial_abs_genw_stopped_v3"),
    ]


def labels_fixture():
    return pd.DataFrame(
        {
            "forecast_kst_dtm": pd.to_datetime(
                ["2023-01-01", "2023-07-01", "2024-01-01", "2024-07-01"]
            ),
            "kpx_group_3": [10.0, 20.0, 30.0, 40.0],
        }
    )


def training_labels_fixture():
    timestamps = pd.to_datetime(
        ["2022-01-01", "2023-01-01", "2023-07-01", "2024-01-01", "2024-07-01"]
    )
    fractions = np.linspace(0.2, 0.6, len(timestamps))
    return pd.DataFrame(
        {
            "forecast_kst_dtm": timestamps,
            **{
                target: fractions * CAPACITY_KWH[target]
                for target in TARGET_COLS
            },
        }
    )


def tiny_bundle():
    labels = training_labels_fixture()
    return SimpleNamespace(
        base=SimpleNamespace(
            train_df=labels,
            test_df=pd.DataFrame(
                {
                    "forecast_id": [101, 102],
                    "forecast_kst_dtm": pd.to_datetime(
                        ["2025-01-01 00:00:00", "2025-01-01 01:00:00"]
                    ),
                }
            ),
        ),
        x_train={
            target: pd.DataFrame({"wind": np.arange(len(labels), dtype=float)})
            for target in TARGET_COLS
        },
        x_test={
            target: pd.DataFrame({"wind": [5.0, 6.0]})
            for target in TARGET_COLS
        },
    )


def tiny_stopped_bundle(bundle):
    labels = bundle.base.train_df
    fold_train = {}
    fold_valid = {}
    fold_train_flags = {}
    fold_valid_flags = {}
    for fold in group3.rolling_fold_definitions():
        train_mask, valid_mask = group3.fold_masks(labels, fold)
        key = (fold.target, fold.fold_id)
        fold_train[key] = pd.Series(.2, index=labels.index[train_mask])
        fold_valid[key] = pd.Series(.8, index=labels.index[valid_mask])
        fold_train_flags[key] = pd.Series(False, index=labels.index[train_mask])
        fold_valid_flags[key] = pd.Series(True, index=labels.index[valid_mask])
    return SimpleNamespace(
        fold_train=fold_train,
        fold_valid=fold_valid,
        final_train={
            target: pd.Series(.4, index=labels.index[labels[target].notna()])
            for target in TARGET_COLS
        },
        test={
            target: pd.Series(.6, index=bundle.base.test_df.index)
            for target in TARGET_COLS
        },
        fold_train_prior_fallback=fold_train_flags,
        fold_valid_prior_fallback=fold_valid_flags,
        final_train_prior_fallback={
            target: pd.Series(False, index=labels.index[labels[target].notna()])
            for target in TARGET_COLS
        },
        test_prior_fallback={
            target: pd.Series(True, index=bundle.base.test_df.index)
            for target in TARGET_COLS
        },
        cache_signature="stopped-cache-v3",
    )


def tiny_selected_specs():
    anchor = phase2_target_specs()[0]
    return {
        target: replace(
            anchor,
            run_id=f"source-{target}",
            target=target,
            feature_family="spatial_full",
            max_estimators=20,
        )
        for target in TARGET_COLS
    }


class FakeBooster:
    params = {"objective": "regression_l1"}

    def save_model(self, path):
        Path(path).write_text("fake model", encoding="utf-8")


class FakeWeightedModel:
    best_iteration_ = 12
    booster_ = FakeBooster()

    def predict(self, frame):
        return np.full(len(frame), 0.5, dtype=float)


def test_train_stopped_candidate_uses_fold_specific_features_and_strict_cache_signature(
    tmp_path,
    monkeypatch,
):
    bundle = tiny_bundle()
    probability_bundle = tiny_stopped_bundle(bundle)
    fit_calls = []

    def fake_fit_weighted_model(**kwargs):
        fit_calls.append(kwargs)
        return FakeWeightedModel()

    monkeypatch.setattr(group3, "fit_weighted_model", fake_fit_weighted_model)

    result = train_stopped_candidate(
        tiny_selected_specs(),
        bundle,
        probability_bundle,
        tmp_path,
    )

    assert len(fit_calls) == 12
    assert {call["target"] for call in fit_calls} == set(TARGET_COLS)
    for call in fit_calls:
        assert list(call["x_fit"].columns) == [
            "wind",
            "p_stopped",
            "p_stopped_prior_fallback",
        ]
        expected_probability = .2 if call["early_stopping"] else .4
        assert call["x_fit"]["p_stopped"].eq(expected_probability).all()
        if call["early_stopping"]:
            assert call["x_valid"]["p_stopped"].eq(.8).all()
            assert call["x_valid"]["p_stopped_prior_fallback"].eq(1.0).all()

    config = result["config"]
    assert config["probability_cache_signature"] == "stopped-cache-v3"
    assert set(config["base_feature_schema_hashes"]) == set(TARGET_COLS)
    assert set(config["augmented_feature_schema_hashes"]) == set(TARGET_COLS)
    assert all(
        config["base_feature_schema_hashes"][target]
        != config["augmented_feature_schema_hashes"][target]
        for target in TARGET_COLS
    )
    expected_fold_keys = {
        f"{fold.target}|{fold.fold_id}"
        for fold in group3.rolling_fold_definitions()
    }
    assert set(config["fold_feature_schema_hashes"]) == expected_fold_keys
    assert len(config["fold_feature_schema_hashes"]) == 9
    assert config["feature_counts"] == {target: 3 for target in TARGET_COLS}
    assert all(
        schema[-2:] == ["p_stopped", "p_stopped_prior_fallback"]
        for schema in config["feature_schemas"].values()
    )
    assert set(config["fold_actual_objectives"]) == expected_fold_keys
    assert len(config["fold_actual_objectives"]) == 9
    assert config["final_actual_objectives"] == {
        target: "regression_l1" for target in TARGET_COLS
    }
    assert result["oof"]["target"].nunique() == 3
    assert result["test_predictions"][TARGET_COLS].notna().all().all()

    reused = train_stopped_candidate(
        tiny_selected_specs(),
        bundle,
        probability_bundle,
        tmp_path,
    )
    assert reused["reused"] is True
    assert len(fit_calls) == 12


@pytest.mark.parametrize(
    "tampered_field",
    [
        "probability_cache_signature",
        "augmented_feature_schema_hashes",
        "training_code_hashes",
        "fold_schema_version",
    ],
)
def test_stopped_candidate_rebuilds_when_stored_signature_payload_is_tampered(
    tmp_path,
    monkeypatch,
    tampered_field,
):
    bundle = tiny_bundle()
    probability_bundle = tiny_stopped_bundle(bundle)
    fit_calls = []

    def fake_fit_weighted_model(**kwargs):
        fit_calls.append(kwargs)
        return FakeWeightedModel()

    monkeypatch.setattr(group3, "fit_weighted_model", fake_fit_weighted_model)
    first = train_stopped_candidate(
        tiny_selected_specs(), bundle, probability_bundle, tmp_path
    )
    config_path = Path(first["paths"]["config"])
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if tampered_field == "augmented_feature_schema_hashes":
        config[tampered_field]["kpx_group_1"] = "tampered"
    elif tampered_field == "training_code_hashes":
        code_path = sorted(config[tampered_field])[0]
        config[tampered_field][code_path] = "tampered"
    else:
        config[tampered_field] = "tampered"
    config_path.write_text(json.dumps(config), encoding="utf-8")

    rebuilt = train_stopped_candidate(
        tiny_selected_specs(), bundle, probability_bundle, tmp_path
    )

    assert rebuilt["reused"] is False
    assert len(fit_calls) == 24


def test_phase2_grid_has_only_predeclared_group3_settings():
    specs = phase2_target_specs()
    keyed = {(s.family, s.target, s.feature_family, s.alpha, s.regularization_profile) for s in specs}
    assert ("lightgbm", "kpx_group_3", "spatial_full_hardened", 1.75, "default") in keyed
    assert ("lightgbm", "kpx_group_3", "spatial_full_hardened", 2.75, "default") in keyed
    assert ("lightgbm", "kpx_group_3", "spatial_full_hardened", 2.25, "g3_stronger") in keyed
    assert ("lightgbm", "kpx_group_3", "spatial_full_hardened", 2.25, "g3_stronger_lambda") in keyed
    assert ("catboost", "kpx_group_3", "spatial_full", 1.75, "default") in keyed
    assert ("catboost", "kpx_group_3", "spatial_full", 2.75, "default") in keyed
    assert ("xgboost", "kpx_group_3", "spatial_full", 1.75, "default") in keyed
    assert ("xgboost", "kpx_group_3", "spatial_full", 2.75, "default") in keyed
    assert len(specs) == 11


def test_g3_stronger_lambda_changes_only_lambda():
    stronger = target_hyperparams("kpx_group_3", "lightgbm", "g3_stronger")
    lambda_only = target_hyperparams("kpx_group_3", "lightgbm", "g3_stronger_lambda")
    assert lambda_only == {**stronger, "reg_lambda": 6.0}


def test_phase2_grid_freezes_target_scope_and_family_backbones():
    specs = phase2_target_specs()

    assert len({spec.run_id for spec in specs}) == 11
    assert {
        (spec.family, spec.target, spec.feature_family, spec.alpha)
        for spec in specs
        if spec.target == "kpx_group_1"
    } == {
        ("lightgbm", "kpx_group_1", "spatial_full", 2.25),
        ("catboost", "kpx_group_1", "spatial_full_hardened", 2.25),
        ("xgboost", "kpx_group_1", "spatial_full_hardened", 2.25),
    }
    assert all(spec.target in {"kpx_group_1", "kpx_group_3"} for spec in specs)


def test_target_spec_is_immutable_and_exposes_generation_policy():
    spec = phase2_target_specs()[0]

    assert spec.policy.kind == "generation"
    assert spec.policy.alpha == spec.alpha
    with pytest.raises(FrozenInstanceError):
        spec.alpha = 9.0


def test_target_artifact_paths_are_isolated_by_candidate(tmp_path):
    spec = phase2_target_specs()[0]

    paths = target_artifact_paths(spec, tmp_path)

    assert paths == {
        "model_dir": tmp_path / f"{spec.run_id}_models",
        "oof": tmp_path / f"{spec.run_id}_models" / "oof_predictions.csv",
        "fold_metrics": tmp_path / f"{spec.run_id}_models" / "fold_metrics.csv",
        "test_raw_predictions": tmp_path / f"{spec.run_id}_models" / "test_raw_predictions.csv",
        "test_predictions": tmp_path / f"{spec.run_id}_models" / "test_predictions.csv",
        "feature_schema": tmp_path / f"{spec.run_id}_models" / "feature_schema.csv",
        "config": tmp_path / f"{spec.run_id}_models" / "candidate_config.json",
    }
    assert all(isinstance(path, Path) for path in paths.values())


def test_target_signature_changes_with_alpha_profile_and_feature_hash():
    base = target_signature_payload(fake_spec(alpha=2.25), "feature-a")
    assert canonical_sha256(base) != canonical_sha256(
        target_signature_payload(fake_spec(alpha=2.75), "feature-a")
    )
    assert canonical_sha256(base) != canonical_sha256(
        target_signature_payload(fake_spec(profile="g3_stronger"), "feature-a")
    )
    assert canonical_sha256(base) != canonical_sha256(
        target_signature_payload(fake_spec(alpha=2.25), "feature-b")
    )


def test_target_oof_keys_must_match_expected_target_fold_rows():
    expected = expected_target_oof_keys(labels_fixture(), "kpx_group_3")
    assert_target_oof_keys(expected.copy(), expected)
    with pytest.raises(ValueError, match="target OOF key mismatch"):
        assert_target_oof_keys(expected.iloc[:-1].copy(), expected)


def test_target_signature_payload_freezes_strict_artifact_inputs():
    payload = target_signature_payload(
        fake_spec(),
        "feature-a",
        feature_count=3,
        full_oof_fingerprint="full-oof",
        target_oof_fingerprint="target-oof",
    )

    assert payload["fold_schema_version"] == FOLD_SCHEMA_VERSION
    assert payload["fold_schema_fingerprint"] == fold_schema_fingerprint()
    assert payload["full_oof_key_fingerprint"] == "full-oof"
    assert payload["target_oof_key_fingerprint"] == "target-oof"
    assert payload["feature_hash"] == "feature-a"
    assert payload["feature_count"] == 3
    assert payload["alpha"] == 2.25
    assert payload["regularization_profile"] == "default"
    assert payload["software_versions"]
    assert payload["training_code_hashes"]


def test_target_oof_keys_reject_duplicates_and_unexpected_keys():
    expected = expected_target_oof_keys(labels_fixture(), "kpx_group_3")
    duplicate = pd.concat([expected, expected.iloc[[0]]], ignore_index=True)
    unexpected = expected.copy()
    unexpected.loc[0, "fold_id"] = "unexpected"

    with pytest.raises(ValueError, match="target OOF key mismatch"):
        assert_target_oof_keys(duplicate, expected)
    with pytest.raises(ValueError, match="target OOF key mismatch"):
        assert_target_oof_keys(unexpected, expected)


def test_train_target_candidate_writes_strict_target_only_artifacts_and_reuses_cache(
    tmp_path,
    monkeypatch,
):
    spec = replace(
        fake_spec(),
        feature_family="spatial_full",
        max_estimators=20,
    )
    fit_calls = []

    def fake_fit_weighted_model(**kwargs):
        fit_calls.append(kwargs)
        return FakeWeightedModel()

    monkeypatch.setattr(group3, "fit_weighted_model", fake_fit_weighted_model)

    result = train_target_candidate(spec, tiny_bundle(), tmp_path)
    paths = target_artifact_paths(spec, tmp_path)

    assert len(fit_calls) == 4
    assert {call["target"] for call in fit_calls} == {spec.target}
    assert [call["early_stopping"] for call in fit_calls] == [True, True, True, False]
    assert all(call["sample_weight_fit"].mean() == pytest.approx(1.0) for call in fit_calls)
    assert all(paths[key].exists() for key in paths if key != "model_dir")
    assert (paths["model_dir"] / f"{spec.target}.txt").exists()

    oof = pd.read_csv(paths["oof"], encoding="utf-8-sig")
    fold_metrics = pd.read_csv(paths["fold_metrics"], encoding="utf-8-sig")
    test_predictions = pd.read_csv(paths["test_predictions"], encoding="utf-8-sig")
    config = json.loads(paths["config"].read_text(encoding="utf-8"))
    expected_keys = expected_target_oof_keys(training_labels_fixture(), spec.target)

    assert_target_oof_keys(oof, expected_keys)
    assert set(oof["target"]) == {spec.target}
    assert set(fold_metrics["fold_id"]) == {"G3-F1", "G3-F2", "G3-F3"}
    assert "weighted_eval_mae_cf" in fold_metrics
    assert "official_score" in fold_metrics
    assert list(test_predictions.columns) == ["forecast_id", "forecast_kst_dtm", spec.target]
    assert test_predictions[spec.target].between(0, CAPACITY_KWH[spec.target]).all()
    assert config["actual_objective"] == spec.objective
    assert config["weighted_early_stopping"] is True
    assert config["unweighted_official_metrics"] is True
    assert config["full_oof_key_fingerprint"]
    assert config["target_oof_key_fingerprint"]
    assert result["reused"] is False

    reused = train_target_candidate(spec, tiny_bundle(), tmp_path)
    assert reused["reused"] is True
    assert len(fit_calls) == 4


def test_load_target_result_requires_external_artifact_expectations(tmp_path):
    spec = fake_spec()

    with pytest.raises(TypeError):
        load_target_result(spec, target_artifact_paths(spec, tmp_path))


def test_load_target_result_rejects_self_consistent_truncated_oof(tmp_path, monkeypatch):
    spec = replace(fake_spec(), feature_family="spatial_full", max_estimators=20)
    monkeypatch.setattr(group3, "fit_weighted_model", lambda **kwargs: FakeWeightedModel())
    result = train_target_candidate(spec, tiny_bundle(), tmp_path)
    paths = target_artifact_paths(spec, tmp_path)
    expected_keys = expected_target_oof_keys(training_labels_fixture(), spec.target)
    expected_signature = result["config"]["artifact_signature"]
    expected_full_fingerprint = result["config"]["full_oof_key_fingerprint"]

    truncated = result["oof"].iloc[:-1].copy()
    truncated.to_csv(paths["oof"], index=False, encoding="utf-8-sig")
    config = json.loads(paths["config"].read_text(encoding="utf-8"))
    config["target_oof_key_fingerprint"] = oof_key_fingerprint(truncated)
    mutated_payload = target_signature_payload(
        spec,
        config["feature_hash"],
        feature_count=config["feature_count"],
        full_oof_fingerprint=config["full_oof_key_fingerprint"],
        target_oof_fingerprint=config["target_oof_key_fingerprint"],
    )
    config["artifact_signature"] = canonical_sha256(mutated_payload)
    paths["config"].write_text(json.dumps(config), encoding="utf-8")

    with pytest.raises(ValueError, match="artifact signature mismatch|target OOF key mismatch"):
        load_target_result(
            spec,
            paths,
            expected_keys=expected_keys,
            expected_signature=expected_signature,
            expected_full_oof_fingerprint=expected_full_fingerprint,
        )


@pytest.mark.parametrize(
    ("field", "bad_value", "error"),
    [
        ("candidate", {"run_id": "wrong"}, "candidate config mismatch"),
        ("artifact_signature", "wrong", "artifact signature mismatch"),
        ("fold_schema_version", "wrong", "fold schema version mismatch"),
        ("fold_schema_fingerprint", "wrong", "fold schema fingerprint mismatch"),
        ("full_oof_key_fingerprint", "wrong", "full OOF fingerprint mismatch"),
        ("target_oof_key_fingerprint", "wrong", "target OOF fingerprint mismatch"),
    ],
)
def test_load_target_result_rejects_wrong_strict_config_identity(
    tmp_path,
    monkeypatch,
    field,
    bad_value,
    error,
):
    spec = replace(fake_spec(), feature_family="spatial_full", max_estimators=20)
    monkeypatch.setattr(group3, "fit_weighted_model", lambda **kwargs: FakeWeightedModel())
    result = train_target_candidate(spec, tiny_bundle(), tmp_path)
    paths = target_artifact_paths(spec, tmp_path)
    config = json.loads(paths["config"].read_text(encoding="utf-8"))
    expected_signature = config["artifact_signature"]
    expected_full_fingerprint = config["full_oof_key_fingerprint"]
    config[field] = bad_value
    paths["config"].write_text(json.dumps(config), encoding="utf-8")

    with pytest.raises(ValueError, match=error):
        load_target_result(
            spec,
            paths,
            expected_keys=expected_target_oof_keys(training_labels_fixture(), spec.target),
            expected_signature=expected_signature,
            expected_full_oof_fingerprint=expected_full_fingerprint,
        )


def test_target_cli_selects_declared_candidates_and_rejects_unknown_ids(tmp_path):
    parser = build_target_arg_parser()
    args = parser.parse_args(
        [
            "--mode",
            "train",
            "--candidates",
            "lgb_g1_basic_genw_a225_v3,lgb_g3_genw_a175_v3",
            "--output-root",
            str(tmp_path),
        ]
    )

    selected = select_target_specs(args.candidates)
    assert args.mode == "train"
    assert args.output_root == str(tmp_path)
    assert [spec.run_id for spec in selected] == [
        "lgb_g1_basic_genw_a225_v3",
        "lgb_g3_genw_a175_v3",
    ]
    with pytest.raises(ValueError, match="Unknown target candidates"):
        select_target_specs("not-a-candidate")


def test_target_cli_selects_families_and_intersects_explicit_candidates():
    parser = build_target_arg_parser()
    args = parser.parse_args(
        [
            "--mode",
            "train",
            "--candidates",
            "xgb_g3_genw_a175_v3,cat_g3_genw_a175_v3,lgb_g3_genw_a175_v3",
            "--families",
            "lightgbm,xgboost",
        ]
    )

    selected = select_target_specs(args.candidates, args.families)
    assert [spec.run_id for spec in selected] == [
        "xgb_g3_genw_a175_v3",
        "lgb_g3_genw_a175_v3",
    ]
    assert all(spec.family in {"lightgbm", "xgboost"} for spec in selected)


def test_target_cli_family_selection_rejects_unknown_and_empty_intersections():
    with pytest.raises(ValueError, match="Unknown target families"):
        select_target_specs(families="random-forest")
    with pytest.raises(ValueError, match="No target candidates selected"):
        select_target_specs("cat_g3_genw_a175_v3", "lightgbm")


def test_target_cli_family_only_selection_uses_catalog_order():
    selected = select_target_specs(families="xgboost")

    assert [spec.run_id for spec in selected] == [
        "xgb_g1_hardened_genw_a225_v3",
        "xgb_g3_genw_a175_v3",
        "xgb_g3_genw_a275_v3",
    ]


def composition_oof() -> pd.DataFrame:
    rows = []
    for target_index, target in enumerate(TARGET_COLS, start=1):
        for fold_index in range(1, 4):
            actual = 1000.0 + target_index * 100.0 + fold_index
            rows.append(
                {
                    "target": target,
                    "fold_id": f"G{target_index}-F{fold_index}",
                    "forecast_kst_dtm": pd.Timestamp("2024-01-01")
                    + pd.Timedelta(hours=target_index * 10 + fold_index),
                    "actual": actual,
                    "prediction": actual - 10.0,
                    "prediction_raw": actual - 10.0,
                    "prediction_cf_raw": 0.5,
                    "residual": -10.0,
                    "abs_error": 10.0,
                    "error_rate": 0.01,
                    "is_official_eval": True,
                    "month": 1,
                    "hour": fold_index,
                }
            )
    return pd.DataFrame(rows)


def composition_fold_metrics(run_id: str, scores: dict[str, float]) -> pd.DataFrame:
    rows = []
    for target_index, target in enumerate(TARGET_COLS, start=1):
        for fold_index in range(1, 4):
            score = scores[target] + (fold_index - 2) * 0.001
            rows.append(
                {
                    "candidate": run_id,
                    "target": target,
                    "fold_id": f"G{target_index}-F{fold_index}",
                    "train_rows": 10,
                    "valid_rows": 1,
                    "best_iteration": 12,
                    "one_minus_nmae": score + 0.2,
                    "ficr": score - 0.2,
                    "official_one_minus_nmae": score + 0.2,
                    "official_ficr": score - 0.2,
                    "official_score": score,
                    "mae": 10.0,
                }
            )
    return pd.DataFrame(rows)


def anchor_signature_config(family: str, full_fingerprint: str) -> dict:
    prefix = {"lightgbm": "lgb", "catboost": "cat", "xgboost": "xgb"}[family]
    run_id = {
        "lightgbm": "lgb_spatial_l1_genw_a225_v3",
        "catboost": "cat_spatial_mae_genw_a225_v3",
        "xgboost": "xgb_spatial_abs_genw_a225_v3",
    }[family]
    payload = {
        "candidate": {
            "run_id": run_id,
            "family": family,
            "policy": {"kind": "generation", "alpha": 2.25, "beta": None},
        },
        "fold_schema_version": FOLD_SCHEMA_VERSION,
        "fold_schema_fingerprint": fold_schema_fingerprint(),
        "feature_schema_hashes": {
            target: canonical_sha256([f"{prefix}_{target}_feature"])
            for target in TARGET_COLS
        },
        "feature_counts": {target: 1 for target in TARGET_COLS},
        "random_state": 42,
        "software_versions": {"fixture": "1"},
        "training_code_hashes": {"fixture.py": "abc"},
    }
    return {
        **payload,
        "artifact_signature": canonical_sha256(payload),
        "run_id": run_id,
        "oof_key_fingerprint": full_fingerprint,
    }


def anchor_fixture(family: str = "lightgbm") -> dict:
    oof = composition_oof()
    fingerprint = oof_key_fingerprint(oof)
    config = anchor_signature_config(family, fingerprint)
    run_id = config["run_id"]
    return {
        "run_id": run_id,
        "family": family,
        "oof": oof,
        "fold_metrics": composition_fold_metrics(
            run_id,
            {target: 0.60 for target in TARGET_COLS},
        ),
        "test_predictions": pd.DataFrame(
            {
                "forecast_id": [1, 2],
                "forecast_kst_dtm": pd.to_datetime(["2025-01-01", "2025-01-02"]),
                **{target: [100.0, 200.0] for target in TARGET_COLS},
            }
        ),
        "config": config,
        "feature_schemas": {
            target: [f"lgb_{target}_feature"] for target in TARGET_COLS
        },
    }


def target_fixture(
    target: str = "kpx_group_3",
    score: float = 0.62,
    oof_fingerprint: str | None = None,
) -> dict:
    spec = next(
        spec
        for spec in phase2_target_specs()
        if spec.family == "lightgbm" and spec.target == target
    )
    anchor = anchor_fixture()
    full_fingerprint = (
        anchor["config"]["oof_key_fingerprint"]
        if oof_fingerprint is None
        else oof_fingerprint
    )
    oof = anchor["oof"].loc[lambda frame: frame["target"].eq(target)].copy()
    feature_schema = [f"target_{target}_feature"]
    payload = target_signature_payload(
        spec,
        canonical_sha256(feature_schema),
        feature_count=1,
        full_oof_fingerprint=full_fingerprint,
        target_oof_fingerprint=oof_key_fingerprint(oof),
    )
    config = {**payload, "artifact_signature": canonical_sha256(payload)}
    return {
        "spec": spec,
        "oof": oof,
        "fold_metrics": composition_fold_metrics(
            spec.run_id,
            {candidate_target: score for candidate_target in TARGET_COLS},
        ).loc[lambda frame: frame["target"].eq(target)].copy(),
        "test_predictions": anchor["test_predictions"].loc[
            :, ["forecast_id", "forecast_kst_dtm", target]
        ].assign(**{target: [300.0, 400.0]}),
        "config": config,
        "feature_schema": feature_schema,
    }


def test_composition_rejects_fingerprint_mismatch(tmp_path, monkeypatch):
    anchor = anchor_fixture()
    monkeypatch.setattr(
        group3,
        "FROZEN_FULL_OOF_KEY_FINGERPRINT",
        anchor["config"]["oof_key_fingerprint"],
    )

    with pytest.raises(ValueError, match="OOF fingerprint mismatch"):
        compose_family_candidate(
            anchor,
            [target_fixture(oof_fingerprint="wrong")],
            tmp_path,
        )


def test_composition_selects_target_sources_without_retraining_and_writes_metadata(
    tmp_path,
    monkeypatch,
):
    anchor = anchor_fixture()
    monkeypatch.setattr(
        group3,
        "FROZEN_FULL_OOF_KEY_FINGERPRINT",
        anchor["config"]["oof_key_fingerprint"],
    )
    g1 = target_fixture("kpx_group_1", score=0.61)
    g3 = target_fixture("kpx_group_3", score=0.62)

    result = compose_family_candidate(anchor, [g1, g3], tmp_path)

    assert result["selected_source_runs"] == {
        "kpx_group_1": g1["spec"].run_id,
        "kpx_group_2": anchor["run_id"],
        "kpx_group_3": g3["spec"].run_id,
    }
    assert result["test_predictions"]["kpx_group_1"].tolist() == [300.0, 400.0]
    assert result["test_predictions"]["kpx_group_2"].tolist() == [100.0, 200.0]
    assert result["test_predictions"]["kpx_group_3"].tolist() == [300.0, 400.0]
    assert len(result["oof"]) == len(anchor["oof"])
    assert result["config"]["unchanged_targets_retrained"] is False
    assert Path(result["paths"]["submit"]).exists()
    assert Path(result["paths"]["config"]).exists()


def test_composition_rejects_schema_signature_or_timestamp_mismatch(tmp_path, monkeypatch):
    anchor = anchor_fixture()
    monkeypatch.setattr(
        group3,
        "FROZEN_FULL_OOF_KEY_FINGERPRINT",
        anchor["config"]["oof_key_fingerprint"],
    )
    bad_schema = target_fixture()
    bad_schema["feature_schema"] = ["tampered"]
    with pytest.raises(ValueError, match="feature schema fingerprint mismatch"):
        compose_family_candidate(anchor, [bad_schema], tmp_path)

    bad_signature = target_fixture()
    bad_signature["config"]["artifact_signature"] = "tampered"
    with pytest.raises(ValueError, match="artifact signature mismatch"):
        compose_family_candidate(anchor, [bad_signature], tmp_path)

    bad_time = target_fixture()
    bad_time["oof"].loc[bad_time["oof"].index[0], "forecast_kst_dtm"] += pd.Timedelta(hours=1)
    with pytest.raises(ValueError, match="OOF key mismatch"):
        compose_family_candidate(anchor, [bad_time], tmp_path)


def family_result_fixtures() -> list[dict]:
    return [
        {
            "run_id": f"{family}_group3_composed_v3",
            "family": family,
            "mean_score": 0.60 + index * 0.001,
            "robust_score": 0.59 + index * 0.001,
            "fold_score_std": 0.01,
            "mean_one_minus_nmae": 0.86,
            "mean_ficr": 0.34,
            "mean_mae": 2100.0,
            "anchor_run_id": f"{family}_anchor_v3",
            "anchor_robust_score": 0.58,
            "robust_delta": 0.01 + index * 0.001,
            "selected_source_runs": {
                target: f"{family}_{target}_source_v3" for target in TARGET_COLS
            },
            "target_robust": {target: 0.57 + index * 0.001 for target in TARGET_COLS},
            "fold_metrics": composition_fold_metrics(
                f"{family}_group3_composed_v3",
                {target: 0.60 for target in TARGET_COLS},
            ),
            "paths": {
                "submit": f"open/{family}_group3_composed_v3_submit.csv",
                "oof": f"open/{family}_group3_composed_v3_models/oof_predictions.csv",
            },
        }
        for index, family in enumerate(("lightgbm", "catboost", "xgboost"))
    ]


def stopped_result_fixture() -> list[dict]:
    return [
        {
            "family": family,
            "candidate": f"{family}_stopped_v3",
            "status": "PASS" if family == "lightgbm" else "SKIP",
            "pass": family == "lightgbm",
            "reason": "overall_gain" if family == "lightgbm" else "lightgbm_gate_not_passed",
            "overall_gain": 0.0006 if family == "lightgbm" else None,
            "group3_gain": 0.0002 if family == "lightgbm" else None,
        }
        for family in ("lightgbm", "catboost", "xgboost")
    ]


def test_group3_analysis_payload_has_dashboard_contract_and_strict_outputs(tmp_path):
    run = create_group3_summary(
        family_results=family_result_fixtures(),
        stopped_results=stopped_result_fixture(),
        report_dir=tmp_path,
    )

    assert run["run_id"] == "gbdt_v3_group3_analysis"
    assert run["run_name"] == "GBDT V3 Phase 2 Group 3 최적화"
    assert run["analysis_type"] == "gbdt_candidates_v2_audit"
    assert len(run["candidate_summary"]) == 3
    assert run["summary"]["family_count"] == 3
    assert {card["label"] for card in run["summary_cards"]} == {
        "Families",
        "Best",
        "Best Robust",
        "Stopped Gate",
    }
    expected_paths = [
        tmp_path / "analysis_runs/gbdt_v3_group3_summary.csv",
        tmp_path / "analysis_runs/gbdt_v3_group3_target_robust.csv",
        tmp_path / "analysis_runs/gbdt_v3_stopped_power_gate.csv",
        tmp_path / "analysis_runs/gbdt_v3_group3_analysis.json",
        tmp_path / "gbdt_v3_group3_report_ko.md",
    ]
    assert all(path.exists() for path in expected_paths)
    raw_json = expected_paths[3].read_text(encoding="utf-8")
    parsed = json.loads(
        raw_json,
        parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)),
    )
    assert parsed["run_name"] == run["run_name"]
    assert "NaN" not in raw_json and "Infinity" not in raw_json
    assert "Group 3" in expected_paths[4].read_text(encoding="utf-8")
