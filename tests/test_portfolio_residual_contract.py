from __future__ import annotations

import json
from pathlib import Path

import pytest

from initialize_portfolio_cycle2 import initialize_cycle2
from seawind_portfolio.residual_contract import (
    RESIDUAL_SCHEMA_VERSION,
    load_cycle_parent_policy_id,
    load_residual_adapter_config,
)


CONFIG = Path("configs/portfolio_t2_g1_residual_v1.json")


def test_residual_contract_freezes_primary_shadow_and_small_models() -> None:
    config = load_residual_adapter_config(CONFIG)

    assert config.lineage_id == "T2_B_G1_SMALL_RESIDUAL_ADAPTER_V1"
    assert config.input_schema_version == RESIDUAL_SCHEMA_VERSION
    assert config.primary_target == "kpx_group_1"
    assert config.shadow_targets == ("kpx_group_2",)
    assert config.shadow_authority == "CONDITIONAL_SHADOW_NO_PARENT_AUTHORITY"
    assert config.variants == (
        "R1_LINEAR_RIDGE",
        "R2_BAYESIAN_RIDGE",
        "R3_ADDITIVE_SPLINE_RIDGE",
    )
    assert config.correction_cap_cf == 0.025
    assert config.minimum_history_rows == 168
    assert config.minimum_history_days == 7
    assert config.ridge_alpha == 10.0
    assert config.spline_knots == 5
    assert config.spline_degree == 2
    assert config.seed_aggregation_contract == "DETERMINISTIC_SINGLE_FIT"
    assert config.team_artifact_dependency == "FORBIDDEN"
    assert config.monotonic_constraint_contract == "NONE_NO_FROZEN_DIRECTION"


def test_residual_feature_contract_contains_only_authorized_state() -> None:
    config = load_residual_adapter_config(CONFIG)

    assert config.feature_order == (
        "parent_cf",
        "parent_delta_1h_cf",
        "parent_delta_2h_cf",
        "parent_curvature_cf",
        "operational_day_boundary_1h",
        "operational_day_boundary_2h",
        "hour_sin",
        "hour_cos",
        "dayofyear_sin",
        "dayofyear_cos",
        "month_sin",
        "month_cos",
        "gfs_wind_speed_10m",
        "ldaps_wind_speed_10m",
        "gfs_gust_surface",
        "ldaps_wind_speed_50m_max",
        "ldaps_wind_speed_50m_min",
        "wind_speed_10m_difference",
        "wind_vector_10m_distance",
        "gfs_wind_speed_10m_missing",
        "ldaps_wind_speed_10m_missing",
        "gfs_gust_surface_missing",
        "ldaps_wind_speed_50m_max_missing",
        "ldaps_wind_speed_50m_min_missing",
        "wind_speed_10m_difference_missing",
        "wind_vector_10m_distance_missing",
    )
    serialized = json.dumps(config.raw, sort_keys=True).lower()
    for forbidden in (
        "phase_entropy",
        "phase_delta",
        "g3_adapter_state",
        "actual_feature",
        "ficr_feature",
        "validation_residual",
        "team_oof",
    ):
        assert forbidden not in serialized


@pytest.mark.parametrize(
    "forbidden_feature",
    (
        "phase_entropy",
        "phase_delta",
        "g3_adapter_state",
        "actual",
        "residual",
        "error_rate",
        "ficr",
        "is_official",
    ),
)
def test_residual_contract_rejects_forbidden_feature(
    tmp_path: Path,
    forbidden_feature: str,
) -> None:
    payload = json.loads(CONFIG.read_text(encoding="utf-8"))
    payload["feature_order"].append(forbidden_feature)
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="forbidden residual feature"):
        load_residual_adapter_config(path)


def test_residual_contract_rejects_parent_authority_for_shadow(
    tmp_path: Path,
) -> None:
    payload = json.loads(CONFIG.read_text(encoding="utf-8"))
    payload["shadow_authority"] = "CAN_CHANGE_PARENT"
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="shadow"):
        load_residual_adapter_config(path)


def test_residual_contract_rejects_cap_or_variant_search(
    tmp_path: Path,
) -> None:
    payload = json.loads(CONFIG.read_text(encoding="utf-8"))
    payload["correction_cap_cf"] = 0.03
    payload["variants"].append("R4_RESULT_DRIVEN")
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="variant|cap"):
        load_residual_adapter_config(path)


def test_cycle2_initialization_inherits_sealed_cycle1_parent(
    tmp_path: Path,
) -> None:
    initialized = initialize_cycle2(
        blueprint=Path("configs/portfolio_cycle2_blueprint.json"),
        gate_calibration=Path(
            "reports/portfolio/calibration_v1/gate_calibration.json"
        ),
        previous_cycle_close=Path(
            "reports/portfolio/cycle_001/cycle_close_record.json"
        ),
        output_root=tmp_path / "cycle_002",
        data_root=Path("/config/workspace/SeaWind/open"),
        local_artifact_root=Path.cwd(),
    )

    assert initialized.cycle.cycle_id == "cycle_002"
    assert initialized.cycle.eligible_hypothesis_ids == (
        "T2_B_G1_SMALL_RESIDUAL_ADAPTER",
    )
    assert initialized.parent.oof_path == (
        Path.cwd()
        / "reports/artifacts/gbdt_weighted_ensemble_v3/oof_predictions.csv"
    )
    assert initialized.parent.test_path == Path(
        "/config/workspace/SeaWind/open/gbdt_weighted_ensemble_v3_submit.csv"
    )
    assert initialized.parent.policy.parent_policy_id == (
        "parent_cycle_001_reconstructed_approximation_5b0b1ab9811f"
    )


def test_candidate_uses_current_cycle_parent_alias(tmp_path: Path) -> None:
    path = tmp_path / "cycle.json"
    path.write_text(
        json.dumps(
            {
                "cycle_id": "cycle_002",
                "frozen_parent_policy_id": (
                    "parent_cycle_002_reconstructed_approximation_exact"
                ),
            }
        ),
        encoding="utf-8",
    )

    assert load_cycle_parent_policy_id(path, expected_cycle_id="cycle_002") == (
        "parent_cycle_002_reconstructed_approximation_exact"
    )
