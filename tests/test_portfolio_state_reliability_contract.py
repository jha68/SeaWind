from pathlib import Path

import pytest

from seawind_portfolio.state_reliability_contract import (
    STATE_RELIABILITY_FEATURES,
    load_state_reliability_config,
)


CONFIG_PATH = Path("configs/portfolio_t2_g1_state_reliability_v1.json")


def test_state_reliability_contract_is_single_model_and_artifact_independent():
    config = load_state_reliability_config(CONFIG_PATH)

    assert config.team_artifact_dependency == "FORBIDDEN"
    assert config.feature_order == STATE_RELIABILITY_FEATURES
    assert config.model_family == "L2_LOGISTIC_REGRESSION"
    assert config.same_lineage_cap_or_weight_grid == "FORBIDDEN"


def test_state_reliability_contract_rejects_model_grid(tmp_path):
    payload = CONFIG_PATH.read_text(encoding="utf-8").replace(
        '"logistic_c": 1.0',
        '"logistic_c": 0.5',
    )
    path = tmp_path / "changed.json"
    path.write_text(payload, encoding="utf-8")

    with pytest.raises(ValueError, match="logistic"):
        load_state_reliability_config(path)
