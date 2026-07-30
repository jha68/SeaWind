from __future__ import annotations

import json
from pathlib import Path

import pytest

from seawind_portfolio.g3_contract import (
    G3_INPUT_SCHEMA_VERSION,
    load_g3_adapter_config,
)


def test_g3_config_freezes_65_input_new_lineage() -> None:
    config = load_g3_adapter_config(
        Path("configs/portfolio_t1_g3_adapter_v3.json")
    )

    assert config.lineage_id == "EXP140_INSPIRED_SEMANTIC_G3_ADAPTER"
    assert config.lineage_type == "NEW_EXPERIMENTAL_LINEAGE"
    assert config.source_input_dimension == 65
    assert config.input_schema_version == G3_INPUT_SCHEMA_VERSION
    assert config.minimum_source_rows_per_group == 1440
    assert config.minimum_source_complete_days_per_group == 60
    assert config.source_seeds_f1 == (42,)
    assert config.source_seeds_confirmation == (17, 42, 73)
    assert config.seed_aggregation_contract == "MEAN_17_42_73"
    assert config.component_state_schema == "PARENT_ONLY_AVAILABLE_STATE_V1"
    assert config.available_component_columns == ("parent_cf",)


def test_g3_contract_has_no_team_exp140_artifact_dependency() -> None:
    payload = json.loads(
        Path("configs/portfolio_t1_g3_adapter_v3.json").read_text(
            encoding="utf-8"
        )
    )
    serialized = json.dumps(payload, ensure_ascii=False).lower()

    assert "exp140_oof" not in serialized
    assert "1478" not in serialized
    assert "team_embedding" not in serialized
    assert "739" not in serialized


def test_g3_config_rejects_untrained_g3_one_hot(tmp_path: Path) -> None:
    source = Path("configs/portfolio_t1_g3_adapter_v3.json")
    payload = json.loads(source.read_text(encoding="utf-8"))
    payload["static_features"].append("group_id_is_g3")
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="group_id_is_g3"):
        load_g3_adapter_config(path)
