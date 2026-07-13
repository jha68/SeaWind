import copy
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
    COMPOSED_CANDIDATE_IDS,
    FROZEN_FULL_OOF_KEY_FINGERPRINT,
    PHASE1_ANCHOR_IDS,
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


@pytest.mark.parametrize("mode", ["train", "stopped", "summary"])
def test_phase2_cli_parser_supports_all_execution_modes(mode):
    args = build_target_arg_parser().parse_args(["--mode", mode])

    assert args.mode == mode


@pytest.mark.parametrize(
    ("mode", "runner_name"),
    [
        ("train", "run_train_mode"),
        ("stopped", "run_stopped_mode"),
        ("summary", "run_summary_mode"),
    ],
)
def test_phase2_cli_main_dispatches_to_selected_mode(monkeypatch, tmp_path, mode, runner_name):
    calls = []
    for name in ("run_train_mode", "run_stopped_mode", "run_summary_mode"):
        monkeypatch.setattr(
            group3,
            name,
            lambda args, selected=name: calls.append((selected, args.mode, args.output_root)),
            raising=False,
        )

    group3.main(["--mode", mode, "--output-root", str(tmp_path)])

    assert calls == [(runner_name, mode, str(tmp_path))]


def test_stopped_orchestration_skips_catboost_and_xgboost_when_lgb_gate_fails(
    monkeypatch,
    tmp_path,
):
    family_results = family_result_fixtures()
    probability_bundle = SimpleNamespace(
        classifier_metrics=pd.DataFrame(
            {"roc_auc": [0.8], "average_precision": [0.2], "brier": [0.03]}
        )
    )
    calls = []

    def runner(family, selected_specs, base_result, bundle, probabilities, output_root):
        calls.append(family)
        return {"family": family, "fold_metrics": base_result["fold_metrics"].copy()}

    monkeypatch.setattr(group3, "load_or_train_stopped_candidate", runner, raising=False)
    rows, _ = group3.orchestrate_stopped_candidates(
        family_results,
        bundle=object(),
        probability_bundle=probability_bundle,
        output_root=tmp_path,
    )

    assert calls == ["lightgbm"]
    assert [row["status"] for row in rows] == ["FAIL", "SKIP", "SKIP"]
    assert rows[1]["reason"] == group3.STOPPED_CONDITIONAL_SKIP_REASON


def test_stopped_orchestration_runs_all_families_only_after_lgb_gate_passes(
    monkeypatch,
    tmp_path,
):
    family_results = family_result_fixtures()
    probability_bundle = SimpleNamespace(
        classifier_metrics=pd.DataFrame(
            {"roc_auc": [0.8], "average_precision": [0.2], "brier": [0.03]}
        )
    )
    calls = []

    def runner(family, selected_specs, base_result, bundle, probabilities, output_root):
        calls.append(family)
        folds = base_result["fold_metrics"].copy()
        folds["official_score"] += 0.001
        return {"family": family, "fold_metrics": folds}

    monkeypatch.setattr(group3, "load_or_train_stopped_candidate", runner, raising=False)
    rows, _ = group3.orchestrate_stopped_candidates(
        family_results,
        bundle=object(),
        probability_bundle=probability_bundle,
        output_root=tmp_path,
    )

    assert calls == ["lightgbm", "catboost", "xgboost"]
    assert [row["status"] for row in rows] == ["PASS", "PASS", "PASS"]


def test_explicit_lightgbm_stopped_subset_does_not_run_catboost_or_xgboost(
    monkeypatch,
    tmp_path,
):
    family_results = family_result_fixtures()
    probability_bundle = SimpleNamespace(
        classifier_metrics=pd.DataFrame(
            {"roc_auc": [0.8], "average_precision": [0.2], "brier": [0.03]}
        ),
        cache_signature="cache-v3",
    )
    calls = []

    def runner(family, selected_specs, base_result, bundle, probabilities, output_root):
        calls.append(family)
        folds = base_result["fold_metrics"].copy()
        folds["official_score"] += 0.001
        return {"family": family, "fold_metrics": folds}

    monkeypatch.setattr(group3, "load_or_train_stopped_candidate", runner)
    rows, _ = group3.orchestrate_stopped_candidates(
        family_results,
        bundle=object(),
        probability_bundle=probability_bundle,
        output_root=tmp_path,
        requested_families=("lightgbm",),
    )

    assert calls == ["lightgbm"]
    assert [(row["family"], row["status"]) for row in rows] == [
        ("lightgbm", "PASS")
    ]


def test_explicit_catboost_subset_strict_loads_lgb_then_skips_without_training(
    monkeypatch,
    tmp_path,
):
    family_results = family_result_fixtures()
    probability_bundle = SimpleNamespace(
        classifier_metrics=pd.DataFrame(
            {"roc_auc": [0.8], "average_precision": [0.2], "brier": [0.03]}
        ),
        cache_signature="cache-v3",
    )
    loaded = []
    trained = []

    def existing(family, selected_specs, base_result, output_root, cache_signature):
        loaded.append((family, cache_signature))
        return {"family": family, "fold_metrics": base_result["fold_metrics"].copy()}

    monkeypatch.setattr(group3, "load_existing_stopped_candidate", existing)
    monkeypatch.setattr(
        group3,
        "load_or_train_stopped_candidate",
        lambda family, *args: trained.append(family),
    )
    rows, _ = group3.orchestrate_stopped_candidates(
        family_results,
        bundle=object(),
        probability_bundle=probability_bundle,
        output_root=tmp_path,
        requested_families=("catboost",),
    )

    assert loaded == [("lightgbm", "cache-v3")]
    assert trained == []
    assert [(row["family"], row["status"]) for row in rows] == [
        ("catboost", "SKIP")
    ]


def test_stopped_family_filter_is_validated_and_ordered():
    assert group3.select_stopped_families(None) is None
    assert group3.select_stopped_families("xgboost,lightgbm,xgboost") == (
        "lightgbm",
        "xgboost",
    )
    with pytest.raises(ValueError, match="Unknown target families"):
        group3.select_stopped_families("random-forest")


def test_multiple_stopped_family_subset_runs_in_lgb_first_deterministic_order(
    monkeypatch,
    tmp_path,
):
    family_results = family_result_fixtures()
    probability_bundle = SimpleNamespace(
        classifier_metrics=pd.DataFrame(
            {"roc_auc": [0.8], "average_precision": [0.2], "brier": [0.03]}
        ),
        cache_signature="cache-v3",
    )
    calls = []

    def runner(family, selected_specs, base_result, bundle, probabilities, output_root):
        calls.append(family)
        folds = base_result["fold_metrics"].copy()
        folds["official_score"] += 0.001
        return {"family": family, "fold_metrics": folds}

    monkeypatch.setattr(group3, "load_or_train_stopped_candidate", runner)
    rows, _ = group3.orchestrate_stopped_candidates(
        family_results,
        bundle=object(),
        probability_bundle=probability_bundle,
        output_root=tmp_path,
        requested_families=("xgboost", "lightgbm"),
    )

    assert calls == ["lightgbm", "xgboost"]
    assert [row["family"] for row in rows] == ["lightgbm", "xgboost"]


def test_run_stopped_mode_propagates_explicit_family_subset(monkeypatch, tmp_path):
    captured = []
    args = SimpleNamespace(
        mode="stopped",
        candidates=None,
        families="xgboost,lightgbm",
        output_root=str(tmp_path),
    )
    probability_bundle = SimpleNamespace(cache_signature="cache-v3")
    monkeypatch.setattr(group3, "load_phase2_family_results", lambda root: ["families"])
    monkeypatch.setattr(group3, "build_feature_bundle", lambda *args, **kwargs: object())
    monkeypatch.setattr(
        group3, "load_or_build_probability_bundle", lambda bundle, root: probability_bundle
    )
    monkeypatch.setattr(
        group3,
        "orchestrate_stopped_candidates",
        lambda family_results, bundle, probability_bundle, output_root, requested_families: (
            captured.append(requested_families) or [],
            {},
        ),
    )

    group3.run_stopped_mode(args)

    assert captured == [("lightgbm", "xgboost")]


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
            actual = CAPACITY_KWH[target] * 0.50
            prediction = actual - CAPACITY_KWH[target] * 0.07
            fold_prefix = "G3" if target == "kpx_group_3" else "G12"
            timestamp = pd.Timestamp("2024-01-01") + pd.Timedelta(
                hours=target_index * 10 + fold_index
            )
            rows.append(
                {
                    "fold_id": f"{fold_prefix}-F{fold_index}",
                    "forecast_kst_dtm": timestamp,
                    "target": target,
                    "actual": actual,
                    "prediction": prediction,
                    "prediction_raw": prediction,
                    "prediction_cf_raw": prediction / CAPACITY_KWH[target],
                    "residual": prediction - actual,
                    "abs_error": abs(prediction - actual),
                    "error_rate": abs(prediction - actual) / CAPACITY_KWH[target],
                    "is_official_eval": True,
                    "month": timestamp.month,
                    "hour": timestamp.hour,
                }
            )
    return pd.DataFrame(rows)


def composition_fold_metrics(run_id: str, oof: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (target, fold_id), part in oof.groupby(["target", "fold_id"], sort=False):
        metrics = group3.metrics_from_predictions(target, part)
        rows.append(
            {
                "candidate": run_id,
                "target": target,
                "fold_id": fold_id,
                "train_rows": 10,
                "valid_rows": len(part),
                "best_iteration": 12,
                "one_minus_nmae": metrics["official_one_minus_nmae"],
                "ficr": metrics["official_ficr"],
                **metrics,
            }
        )
    return pd.DataFrame(rows)


def expected_anchor_candidate(family: str) -> dict:
    settings = {
        "lightgbm": (
            "lgb_spatial_l1_genw_a225_v3",
            "LightGBM spatial_l1 Generation Weight A2.25 V3",
            "regression_l1",
            "spatial_full_hardened",
            1400,
            0.035,
        ),
        "catboost": (
            "cat_spatial_mae_genw_a225_v3",
            "CatBoost spatial_mae Generation Weight A2.25 V3",
            "MAE",
            "spatial_full",
            900,
            0.04,
        ),
        "xgboost": (
            "xgb_spatial_abs_genw_a225_v3",
            "XGBoost spatial_abs Generation Weight A2.25 V3",
            "reg:absoluteerror",
            "spatial_full",
            1000,
            0.04,
        ),
    }
    run_id, run_name, objective, feature_family, estimators, learning_rate = settings[family]
    return {
        "run_id": run_id,
        "run_name": run_name,
        "family": family,
        "objective": objective,
        "feature_family": feature_family,
        "max_estimators": estimators,
        "learning_rate": learning_rate,
        "policy": {"kind": "generation", "alpha": 2.25, "beta": None},
        "reference_run_id": None,
        "regularization_profile": "default",
        "clip_policy": "capacity",
    }


def anchor_signature_config(family: str, full_fingerprint: str) -> dict:
    prefix = {"lightgbm": "lgb", "catboost": "cat", "xgboost": "xgb"}[family]
    candidate = expected_anchor_candidate(family)
    run_id = candidate["run_id"]
    payload = {
        "candidate": candidate,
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
    prefix = {"lightgbm": "lgb", "catboost": "cat", "xgboost": "xgb"}[family]
    return {
        "run_id": run_id,
        "family": family,
        "oof": oof,
        "fold_metrics": composition_fold_metrics(run_id, oof),
        "test_predictions": pd.DataFrame(
            {
                "forecast_id": [1, 2],
                "forecast_kst_dtm": pd.to_datetime(["2025-01-01", "2025-01-02"]),
                **{target: [100.0, 200.0] for target in TARGET_COLS},
            }
        ),
        "config": config,
        "feature_schemas": {
            target: [f"{prefix}_{target}_feature"]
            for target in TARGET_COLS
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
    prediction = oof["actual"] - CAPACITY_KWH[target] * (0.05 if score > 0.60 else 0.08)
    oof["prediction"] = prediction
    oof["prediction_raw"] = prediction
    oof["prediction_cf_raw"] = prediction / CAPACITY_KWH[target]
    oof["residual"] = prediction - oof["actual"]
    oof["abs_error"] = oof["residual"].abs()
    oof["error_rate"] = oof["abs_error"] / CAPACITY_KWH[target]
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
        "fold_metrics": composition_fold_metrics(spec.run_id, oof),
        "test_predictions": anchor["test_predictions"].loc[
            :, ["forecast_id", "forecast_kst_dtm", target]
        ].assign(**{target: [300.0, 400.0]}),
        "config": config,
        "feature_schema": feature_schema,
    }


def resign_anchor_config(anchor: dict) -> None:
    payload = {
        field: anchor["config"][field]
        for field in group3.ANCHOR_SIGNATURE_FIELDS
    }
    anchor["config"]["artifact_signature"] = canonical_sha256(payload)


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


def test_composition_rejects_self_consistent_wrong_signed_anchor_candidate(
    tmp_path,
    monkeypatch,
):
    anchor = anchor_fixture()
    monkeypatch.setattr(
        group3,
        "FROZEN_FULL_OOF_KEY_FINGERPRINT",
        anchor["config"]["oof_key_fingerprint"],
    )
    anchor["config"]["candidate"]["family"] = "xgboost"
    resign_anchor_config(anchor)

    with pytest.raises(ValueError, match="anchor candidate spec mismatch"):
        compose_family_candidate(anchor, [], tmp_path)


@pytest.mark.parametrize(
    ("tamper", "error"),
    [
        ("missing_oof_column", "canonical OOF columns"),
        ("nan_oof_prediction", "non-finite OOF"),
        ("clipped_out_of_bounds", "clipped OOF prediction outside capacity"),
        ("duplicate_fold_metric", "fold metric identity"),
        ("wrong_fold_candidate", "fold metric candidate mismatch"),
        ("skewed_official_score", "fold metric recomputation mismatch"),
    ],
)
def test_composition_rejects_untrusted_anchor_prediction_and_metric_evidence(
    tmp_path,
    monkeypatch,
    tamper,
    error,
):
    anchor = anchor_fixture()
    monkeypatch.setattr(
        group3,
        "FROZEN_FULL_OOF_KEY_FINGERPRINT",
        anchor["config"]["oof_key_fingerprint"],
    )
    if tamper == "missing_oof_column":
        anchor["oof"] = anchor["oof"].drop(columns="prediction_raw")
    elif tamper == "nan_oof_prediction":
        anchor["oof"].loc[0, "prediction"] = np.nan
    elif tamper == "clipped_out_of_bounds":
        target = anchor["oof"].loc[0, "target"]
        capacity = CAPACITY_KWH[target]
        prediction = capacity + 1.0
        actual = anchor["oof"].loc[0, "actual"]
        anchor["oof"].loc[0, "prediction"] = prediction
        anchor["oof"].loc[0, "prediction_raw"] = prediction
        anchor["oof"].loc[0, "prediction_cf_raw"] = prediction / capacity
        anchor["oof"].loc[0, "residual"] = prediction - actual
        anchor["oof"].loc[0, "abs_error"] = abs(prediction - actual)
        anchor["oof"].loc[0, "error_rate"] = abs(prediction - actual) / capacity
    elif tamper == "duplicate_fold_metric":
        anchor["fold_metrics"] = pd.concat(
            [anchor["fold_metrics"], anchor["fold_metrics"].iloc[[0]]],
            ignore_index=True,
        )
    elif tamper == "wrong_fold_candidate":
        anchor["fold_metrics"].loc[0, "candidate"] = "wrong"
    else:
        anchor["fold_metrics"].loc[0, "official_score"] += 0.1

    with pytest.raises(ValueError, match=error):
        compose_family_candidate(anchor, [], tmp_path)


def test_composition_allows_unbounded_raw_oof_when_clipped_prediction_is_bounded(
    tmp_path,
    monkeypatch,
):
    anchor = anchor_fixture()
    monkeypatch.setattr(
        group3,
        "FROZEN_FULL_OOF_KEY_FINGERPRINT",
        anchor["config"]["oof_key_fingerprint"],
    )
    target = anchor["oof"].loc[0, "target"]
    capacity = CAPACITY_KWH[target]
    anchor["oof"].loc[0, "prediction_raw"] = capacity * 1.2
    anchor["oof"].loc[0, "prediction_cf_raw"] = 1.2

    result = compose_family_candidate(anchor, [], tmp_path)

    assert result["oof"].loc[0, "prediction_raw"] > capacity
    assert result["oof"].loc[0, "prediction"] <= capacity


@pytest.mark.parametrize(
    ("tamper", "error"),
    [
        ("nan_actual", "non-finite OOF"),
        ("duplicate_fold_metric", "fold metric identity"),
        ("wrong_fold_candidate", "fold metric candidate mismatch"),
        ("nan_metric", "non-finite fold metric"),
        ("skewed_official_score", "fold metric recomputation mismatch"),
    ],
)
def test_composition_rejects_untrusted_target_prediction_and_metric_evidence(
    tmp_path,
    monkeypatch,
    tamper,
    error,
):
    anchor = anchor_fixture()
    monkeypatch.setattr(
        group3,
        "FROZEN_FULL_OOF_KEY_FINGERPRINT",
        anchor["config"]["oof_key_fingerprint"],
    )
    target = target_fixture()
    if tamper == "nan_actual":
        target["oof"].loc[target["oof"].index[0], "actual"] = np.nan
    elif tamper == "duplicate_fold_metric":
        target["fold_metrics"] = pd.concat(
            [target["fold_metrics"], target["fold_metrics"].iloc[[0]]],
            ignore_index=True,
        )
    elif tamper == "wrong_fold_candidate":
        target["fold_metrics"].loc[target["fold_metrics"].index[0], "candidate"] = "wrong"
    elif tamper == "nan_metric":
        target["fold_metrics"].loc[
            target["fold_metrics"].index[0], "official_ficr"
        ] = np.nan
    else:
        target["fold_metrics"].loc[
            target["fold_metrics"].index[0], "official_score"
        ] += 0.1

    with pytest.raises(ValueError, match=error):
        compose_family_candidate(anchor, [target], tmp_path)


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
    results = []
    for index, family in enumerate(("lightgbm", "catboost", "xgboost")):
        run_id = COMPOSED_CANDIDATE_IDS[family]
        anchor_id = PHASE1_ANCHOR_IDS[family]
        target_specs = [spec for spec in phase2_target_specs() if spec.family == family]
        selected_sources = {
            "kpx_group_1": next(
                spec.run_id for spec in target_specs if spec.target == "kpx_group_1"
            ),
            "kpx_group_2": anchor_id,
            "kpx_group_3": next(
                spec.run_id for spec in target_specs if spec.target == "kpx_group_3"
            ),
        }
        source_artifacts = {
            target: {
                "run_id": source,
                "artifact_signature": f"signature-{family}-{target}",
                "feature_schema_hash": f"schema-{family}-{target}",
            }
            for target, source in selected_sources.items()
        }
        oof = composition_oof()
        folds = composition_fold_metrics(run_id, oof)
        folds["source_run_id"] = folds["target"].map(selected_sources)
        composed_robust = group3.robust_score(folds["official_score"])
        anchor_robust = composed_robust - 0.01
        target_robust = {
            target: group3.robust_score(
                folds.loc[folds["target"].eq(target), "official_score"]
            )
            for target in TARGET_COLS
        }
        config_payload = {
            "run_id": run_id,
            "family": family,
            "anchor_run_id": anchor_id,
            "anchor_robust_score": anchor_robust,
            "fold_schema_version": FOLD_SCHEMA_VERSION,
            "fold_schema_fingerprint": fold_schema_fingerprint(),
            "full_oof_key_fingerprint": FROZEN_FULL_OOF_KEY_FINGERPRINT,
            "selected_source_runs": selected_sources,
            "source_artifacts": source_artifacts,
            "selection_target_robust": {
                target: {source: 0.57 + index * 0.001}
                for target, source in selected_sources.items()
                if target != "kpx_group_2"
            },
            "unchanged_targets_retrained": False,
        }
        config = {
            **config_payload,
            "artifact_signature": canonical_sha256(config_payload),
            "created_at_utc": "2026-07-13 00:00:00 UTC",
        }
        results.append(
            {
                "run_id": run_id,
                "family": family,
                "mean_score": float(folds["official_score"].mean()),
                "robust_score": composed_robust,
                "fold_score_std": float(folds["official_score"].std(ddof=0)),
                "mean_one_minus_nmae": float(
                    folds["official_one_minus_nmae"].mean()
                ),
                "mean_ficr": float(folds["official_ficr"].mean()),
                "mean_mae": float(folds["mae"].mean()),
                "anchor_run_id": anchor_id,
                "anchor_robust_score": anchor_robust,
                "robust_delta": composed_robust - anchor_robust,
                "selected_source_runs": selected_sources,
                "target_robust": target_robust,
                "fold_metrics": folds,
                "config": config,
                "paths": {
                    "submit": f"open/{family}_group3_composed_v3_submit.csv",
                    "oof": f"open/{family}_group3_composed_v3_models/oof_predictions.csv",
                },
            }
        )
    return results


def stopped_result_fixture() -> list[dict]:
    return [
        {
            "family": family,
            "candidate": group3.STOPPED_CANDIDATE_IDS[family],
            "status": status,
            "pass": status == "PASS",
            "reason": reason,
            "overall_gain": overall_gain,
            "group3_gain": group3_gain,
            "other_target_guard_pass": True,
            "classifier_roc_auc": 0.83,
            "classifier_average_precision": 0.72,
            "classifier_brier": 0.16,
        }
        for family, status, reason, overall_gain, group3_gain in (
            ("lightgbm", "PASS", "overall_gain", 0.0006, 0.0002),
            ("catboost", "FAIL", "insufficient_overall_and_group3_gain", 0.0001, 0.0002),
            ("xgboost", "PASS", "group3_gain", 0.0002, 0.0011),
        )
    ]


def resign_composed_config(result: dict) -> None:
    fields = (
        "run_id",
        "family",
        "anchor_run_id",
        "anchor_robust_score",
        "fold_schema_version",
        "fold_schema_fingerprint",
        "full_oof_key_fingerprint",
        "selected_source_runs",
        "source_artifacts",
        "selection_target_robust",
        "unchanged_targets_retrained",
    )
    payload = {field: result["config"][field] for field in fields}
    result["config"]["artifact_signature"] = canonical_sha256(payload)


@pytest.mark.parametrize(
    ("tamper", "error"),
    [
        ("wrong_run", "composed candidate id mismatch"),
        ("wrong_anchor", "anchor id mismatch"),
        ("wrong_g2", "Group 2 source must be Phase 1 anchor"),
        ("bad_signature", "composed artifact signature mismatch"),
        ("missing_source_metadata", "source artifact metadata mismatch"),
        ("missing_fold", "composed fold metric identity"),
        ("duplicate_fold", "composed fold metric identity"),
        ("wrong_fold_source", "composed fold source mismatch"),
        ("skewed_robust", "composed metric mismatch"),
        ("tampered_anchor_score_and_delta", "signed anchor robust mismatch"),
    ],
)
def test_group3_summary_rejects_untrusted_composed_family_evidence(
    tmp_path,
    tamper,
    error,
):
    results = copy.deepcopy(family_result_fixtures())
    result = results[0]
    if tamper == "wrong_run":
        result["run_id"] = "wrong_v3"
    elif tamper == "wrong_anchor":
        result["anchor_run_id"] = "wrong_anchor_v3"
    elif tamper == "wrong_g2":
        result["selected_source_runs"]["kpx_group_2"] = "wrong_g2_v3"
        result["config"]["selected_source_runs"]["kpx_group_2"] = "wrong_g2_v3"
        result["config"]["source_artifacts"]["kpx_group_2"]["run_id"] = "wrong_g2_v3"
        resign_composed_config(result)
    elif tamper == "bad_signature":
        result["config"]["artifact_signature"] = "tampered"
    elif tamper == "missing_source_metadata":
        result["config"]["source_artifacts"].pop("kpx_group_3")
        resign_composed_config(result)
    elif tamper == "missing_fold":
        result["fold_metrics"] = result["fold_metrics"].iloc[:-1].copy()
    elif tamper == "skewed_robust":
        result["robust_score"] += 0.1
    elif tamper == "wrong_fold_source":
        result["fold_metrics"].loc[0, "source_run_id"] = "wrong_source_v3"
    elif tamper == "tampered_anchor_score_and_delta":
        result["anchor_robust_score"] += 0.1
        result["robust_delta"] -= 0.1
    else:
        result["fold_metrics"] = pd.concat(
            [result["fold_metrics"], result["fold_metrics"].iloc[[0]]],
            ignore_index=True,
        )

    with pytest.raises(ValueError, match=error):
        create_group3_summary(results, stopped_result_fixture(), tmp_path)


@pytest.mark.parametrize(
    ("tamper", "error"),
    [
        ("duplicate_family", "unique stopped gate rows"),
        ("missing_family", "stopped gate rows for all families"),
        ("unknown_family", "unknown stopped gate family"),
        ("nan_gain", "finite stopped gate evidence"),
        ("pass_status_mismatch", "stopped pass/status mismatch"),
        ("conditional_skip_mismatch", "conditional stopped status mismatch"),
        ("nan_classifier_metric", "finite stopped classifier evidence"),
        ("wrong_reason", "stopped gate reason mismatch"),
    ],
)
def test_group3_summary_rejects_invalid_stopped_gate_evidence(
    tmp_path,
    tamper,
    error,
):
    stopped = copy.deepcopy(stopped_result_fixture())
    if tamper == "duplicate_family":
        stopped.append(copy.deepcopy(stopped[0]))
    elif tamper == "missing_family":
        stopped.pop()
    elif tamper == "unknown_family":
        stopped[2]["family"] = "random_forest"
    elif tamper == "nan_gain":
        stopped[0]["overall_gain"] = np.nan
    elif tamper == "pass_status_mismatch":
        stopped[0]["pass"] = False
    elif tamper == "conditional_skip_mismatch":
        stopped[1]["status"] = "SKIP"
        stopped[1]["pass"] = False
        stopped[1]["reason"] = "lightgbm_gate_not_passed"
    else:
        if tamper == "nan_classifier_metric":
            stopped[0]["classifier_average_precision"] = np.nan
        else:
            stopped[0]["reason"] = "group3_gain"

    with pytest.raises(ValueError, match=error):
        create_group3_summary(family_result_fixtures(), stopped, tmp_path)


def stopped_failed_result_fixture() -> list[dict]:
    rows = copy.deepcopy(stopped_result_fixture())
    rows[0].update(
        {
            "status": "FAIL",
            "pass": False,
            "reason": "insufficient_overall_and_group3_gain",
            "overall_gain": 0.0001,
            "group3_gain": 0.0002,
        }
    )
    for row in rows[1:]:
        row.update(
            {
                "status": "SKIP",
                "pass": False,
                "reason": "lightgbm_gate_not_passed",
                "overall_gain": 0.0,
                "group3_gain": 0.0,
            }
        )
    return rows


def test_group3_summary_preserves_failed_lightgbm_stopped_decision(tmp_path):
    run = create_group3_summary(
        family_result_fixtures(),
        stopped_failed_result_fixture(),
        tmp_path,
    )

    assert run["summary"]["stopped_gate_decision"] == "FAIL"
    stopped_card = next(
        card for card in run["summary_cards"] if card["label"] == "Stopped Gate"
    )
    assert stopped_card["value"] == "FAIL"
    assert "stopped probability gate: `FAIL`" in run["report_markdown_ko"]


def test_group3_summary_rejects_wrong_conditional_skip_reason(tmp_path):
    stopped = stopped_failed_result_fixture()
    stopped[1]["reason"] = "insufficient_overall_and_group3_gain"

    with pytest.raises(ValueError, match="conditional stopped reason mismatch"):
        create_group3_summary(family_result_fixtures(), stopped, tmp_path)


def test_group3_analysis_payload_has_dashboard_contract_and_strict_outputs(tmp_path):
    run = create_group3_summary(
        family_results=family_result_fixtures(),
        stopped_results=stopped_result_fixture(),
        report_dir=tmp_path,
    )

    assert run["run_id"] == "gbdt_v3_group3_analysis"
    assert run["run_name"] == "GBDT V3 Phase 2 Group 3 최적화"
    assert run["analysis_type"] == "gbdt_candidates_v2_audit"
    assert run["summary"]["cutout_decision"] == "EXCLUDED"
    assert run["cutout_decision"]["valid_fold_count"] == 0
    assert "cutout probability: `EXCLUDED`" in run["report_markdown_ko"]
    assert len(run["candidate_summary"]) == 3
    assert run["summary"]["family_count"] == 3
    assert {card["label"] for card in run["summary_cards"]} == {
        "Families",
        "Best",
        "Best Robust",
        "Stopped Gate",
        "Cutout",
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
    report = expected_paths[4].read_text(encoding="utf-8")
    assert "Group 3" in report
    assert "ROC-AUC" in report and "Average Precision" in report and "Brier" in report
    stopped_csv = pd.read_csv(expected_paths[2], encoding="utf-8-sig")
    assert {
        "classifier_roc_auc",
        "classifier_average_precision",
        "classifier_brier",
    }.issubset(stopped_csv.columns)
    assert len(parsed["stopped_power_gate"]) == 3
