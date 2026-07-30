from __future__ import annotations

import json

import pytest

from seawind_portfolio.graft_contract import load_g1_graft_contract


def test_graft_contract_freezes_weights_priority_and_artifact_independence() -> None:
    contract = load_g1_graft_contract(
        "configs/portfolio_t1_g1_graft_v1.json"
    )

    assert contract.weights == (0.1, 0.2, 0.3)
    assert contract.target_scope == ("kpx_group_1",)
    assert contract.artifact_independent
    assert contract.provider_priority == (
        "bounded_tabm_g1",
        "residual_tabr_g1",
        "catboost_g1",
        "xgboost_g1",
        "lightgbm_g1",
    )


def test_graft_contract_rejects_public_tuning_or_required_team_artifact(
    tmp_path,
) -> None:
    source = json.loads(
        open(
            "configs/portfolio_t1_g1_graft_v1.json",
            encoding="utf-8",
        ).read()
    )
    source["weights"] = [0.1, 0.2, 0.25]
    broken_weight = tmp_path / "weight.json"
    broken_weight.write_text(json.dumps(source), encoding="utf-8")
    with pytest.raises(ValueError, match="weight"):
        load_g1_graft_contract(broken_weight)

    source["weights"] = [0.1, 0.2, 0.3]
    source["artifact_independent"] = False
    broken_artifact = tmp_path / "artifact.json"
    broken_artifact.write_text(json.dumps(source), encoding="utf-8")
    with pytest.raises(ValueError, match="artifact"):
        load_g1_graft_contract(broken_artifact)
