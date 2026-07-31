from __future__ import annotations

import json
from pathlib import Path

import pytest

from seawind_portfolio.tabm_base_contract import load_tabm_base_config

CONFIG = Path("configs/portfolio_t3_local_tabm_standalone_v1.json")


def test_cycle5_tabm_contract_is_single_baram_gpu_standalone_policy() -> None:
    config = load_tabm_base_config(CONFIG)

    assert config.hypothesis_id == "T3_A_LOCAL_TABM_STANDALONE_BASE"
    assert config.lineage_id == "LOCAL_TABM_SPATIAL_G1_STANDALONE_V1"
    assert config.role == "BASE"
    assert config.target_scope == ("kpx_group_1",)
    assert config.identity_targets == ("kpx_group_2", "kpx_group_3")
    assert config.feature_family == "spatial_full"
    assert config.raw_value_features == 1323
    assert config.expected_value_features == 1320
    assert config.frozen_excluded_features == (
        "ldaps_ws10_high_wind_conditional_excess_mean_18",
        "ldaps_ws10_cutout_risk_score_18",
        "ldaps_ws10_high_wind_conditional_excess_mean_20",
    )
    assert len(config.missing_indicator_features) == 40
    assert (config.k, config.n_blocks, config.d_block) == (16, 2, 256)
    assert config.seeds == (42,)
    assert config.seed_aggregation_contract == "DETERMINISTIC_SEED_42"
    assert config.execution_backend == "BARAM_GPU_RUNNER"
    assert config.device == "cuda"
    assert config.gpu_id == 1
    assert config.torch_num_threads == 8
    assert config.deterministic_algorithms is True
    assert config.mixed_precision is True
    assert config.parent_as_feature is False
    assert config.residual_target is False
    assert config.blend_weight is None


def test_cycle5_tabm_contract_freezes_training_and_discovery_axes() -> None:
    config = load_tabm_base_config(CONFIG)

    assert config.alpha == pytest.approx(2.25)
    assert config.learning_rate == pytest.approx(0.001)
    assert config.weight_decay == pytest.approx(0.0001)
    assert config.max_epochs == 80
    assert config.min_epochs == 10
    assert config.patience == 12
    assert config.inner_valid_days == 60
    assert config.screen_complete_days == 30
    assert config.minimum_discovery_days == 30
    assert config.diagnostic_graft_weights == (0.1, 0.2, 0.3)
    assert config.diagnostic_grafts_selection_eligible is False


def test_cycle5_contract_rejects_team_artifact_path(tmp_path: Path) -> None:
    payload = json.loads(CONFIG.read_text(encoding="utf-8"))
    payload["source_artifact_paths"] = [
        "/config/gpu/results/hajunseo_tabm/model.pt"
    ]
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="team artifact"):
        load_tabm_base_config(path)


def test_cycle5_contract_rejects_parameter_grid(tmp_path: Path) -> None:
    payload = json.loads(CONFIG.read_text(encoding="utf-8"))
    payload["model"]["d_block"] = [128, 256]
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="d_block"):
        load_tabm_base_config(path)


def test_cycle5_contract_rejects_blend_or_residual_target(tmp_path: Path) -> None:
    payload = json.loads(CONFIG.read_text(encoding="utf-8"))
    payload["standalone_policy"]["blend_weight"] = 0.2
    payload["standalone_policy"]["residual_target"] = True
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="standalone"):
        load_tabm_base_config(path)
