from __future__ import annotations

from pathlib import Path

import pytest

from seawind_portfolio.reliability_contract import (
    load_reliability_config,
    season_for_month,
)


CONFIG_PATH = Path(
    "configs/portfolio_t2_g1_seasonal_reliability_v1.json"
)


def test_reliability_contract_freezes_one_artifact_independent_policy() -> None:
    config = load_reliability_config(CONFIG_PATH)

    assert config.primary_target == "kpx_group_1"
    assert config.base_component_variant == "R2_BAYESIAN_RIDGE"
    assert config.base_correction_cap_cf == 0.025
    assert config.prior_reliability == 0.5
    assert config.prior_equivalent_rows == 168
    assert config.minimum_season_official_rows == 168
    assert config.minimum_season_operational_days == 7
    assert config.team_artifact_dependency == "FORBIDDEN"
    assert config.same_lineage_cap_or_weight_grid == "FORBIDDEN"


def test_season_mapping_is_complete_and_unambiguous() -> None:
    assert [season_for_month(month) for month in range(1, 13)] == [
        "DJF",
        "DJF",
        "MAM",
        "MAM",
        "MAM",
        "JJA",
        "JJA",
        "JJA",
        "SON",
        "SON",
        "SON",
        "DJF",
    ]


def test_contract_rejects_cap_or_support_mutation(tmp_path: Path) -> None:
    payload = CONFIG_PATH.read_text(encoding="utf-8")
    for old, new in (("0.025", "0.02"), ("168", "120")):
        path = tmp_path / f"bad_{new}.json"
        path.write_text(payload.replace(old, new, 1), encoding="utf-8")
        with pytest.raises(ValueError):
            load_reliability_config(path)
