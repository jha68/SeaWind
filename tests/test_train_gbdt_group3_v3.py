from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from train_gbdt_candidates_v2 import target_hyperparams
from train_gbdt_group3_v3 import phase2_target_specs, target_artifact_paths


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
