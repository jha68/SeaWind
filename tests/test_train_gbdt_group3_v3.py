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
    build_target_arg_parser,
    expected_target_oof_keys,
    load_target_result,
    phase2_target_specs,
    select_target_specs,
    target_artifact_paths,
    target_signature_payload,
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
    target = "kpx_group_3"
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
        x_train={target: pd.DataFrame({"wind": np.arange(len(labels), dtype=float)})},
        x_test={target: pd.DataFrame({"wind": [5.0, 6.0]})},
    )


class FakeBooster:
    params = {"objective": "regression_l1"}

    def save_model(self, path):
        Path(path).write_text("fake model", encoding="utf-8")


class FakeWeightedModel:
    best_iteration_ = 12
    booster_ = FakeBooster()

    def predict(self, frame):
        return np.full(len(frame), 0.5, dtype=float)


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
