from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from seawind_portfolio.phase_contract import (
    PhaseUnavailableError,
    build_gefs_source_manifest,
    load_phase_config,
)


def artifacts(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    gates = tmp_path / "gates.json"
    gates.write_text(
        json.dumps(
            {
                "calibration_id": "PORTFOLIO_GATE_CALIBRATION_V1",
                "action_minimum_gain": 0.0025,
                "action_label_tie_tolerance": 1e-12,
                "minimum_phase_official_rows_per_day": 3,
                "sealed": True,
            }
        ),
        encoding="utf-8",
    )
    operational = tmp_path / "operational.json"
    operational.write_text(
        json.dumps(
            {
                "parity": True,
                "schema_version": "KST_0100_TO_NEXT_0000_V1",
                "sealed": True,
            }
        ),
        encoding="utf-8",
    )
    source = tmp_path / "source.json"
    source.write_text(
        json.dumps(
            {
                "columns": {
                    "kpx_group_1": "gefs_geavg_wind_speed_10_g1",
                    "kpx_group_2": "gefs_geavg_wind_speed_10_g2",
                    "kpx_group_3": "gefs_geavg_wind_speed_10_g3",
                },
                "cutoff_provenance_verified": True,
                "future_cycle_exclusion_count": 0,
                "source_kind": "GEFS_ENSEMBLE_MEAN",
            }
        ),
        encoding="utf-8",
    )
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps(
            {
                "lineage_id": "EXP117_INSPIRED_GEFS_PHASE_RECONSTRUCTION",
                "lineage_type": "NEW_EXPERIMENTAL_LINEAGE",
                "shifts": [-2, -1, 0, 1, 2],
                "phase_weight": 0.5,
                "logistic_c": 0.25,
                "solver": "lbfgs",
                "prior_source_days": 60,
                "edge_policy": "ANCHOR_IDENTITY_FILL",
                "positive_shift_semantics": "PROFILE_DELAY",
                "negative_shift_semantics": "PROFILE_ADVANCE",
                "gefs_columns": {
                    "kpx_group_1": "gefs_geavg_wind_speed_10_g1",
                    "kpx_group_2": "gefs_geavg_wind_speed_10_g2",
                    "kpx_group_3": "gefs_geavg_wind_speed_10_g3",
                },
                "raw_gfs_fallback": "FORBIDDEN",
                "gate_calibration_id": "PORTFOLIO_GATE_CALIBRATION_V1",
                "fold_schema_version": "rolling_3fold_v3_frozen",
                "parent_policy_hash": "parent-hash",
                "operational_day_schema_version": "KST_0100_TO_NEXT_0000_V1",
                "operational_day_audit_path": str(operational),
                "gefs_source_manifest_path": str(source),
                "seed_aggregation_contract": "NONE",
            }
        ),
        encoding="utf-8",
    )
    return config, gates, operational, source


def test_phase_contract_has_no_team_artifact_dependency(tmp_path: Path) -> None:
    config_path, gates, _, _ = artifacts(tmp_path)
    config = load_phase_config(config_path, gates)
    serialized = json.dumps(config.raw, ensure_ascii=False).lower()
    forbidden = (
        "exp117_oof",
        "exp117_model",
        "team_prediction",
        "compact_day_bundle",
        "external_submission",
    )
    assert all(token not in serialized for token in forbidden)


def test_phase_v1_hyperparameters_and_shift_sign_are_frozen(tmp_path: Path) -> None:
    config_path, gates, _, _ = artifacts(tmp_path)
    config = load_phase_config(config_path, gates)

    assert config.shifts == (-2, -1, 0, 1, 2)
    assert config.phase_weight == 0.5
    assert config.logistic_c == 0.25
    assert config.solver == "lbfgs"
    assert config.prior_source_days == 60
    assert config.edge_policy == "ANCHOR_IDENTITY_FILL"
    assert config.positive_shift_semantics == "PROFILE_DELAY"
    assert config.negative_shift_semantics == "PROFILE_ADVANCE"
    assert config.seed_aggregation_contract == "NONE"


def test_gefs_source_is_required_and_raw_gfs_cannot_substitute(
    tmp_path: Path,
) -> None:
    config_path, gates, _, source = artifacts(tmp_path)
    payload = json.loads(source.read_text(encoding="utf-8"))
    payload["source_kind"] = "GFS_DETERMINISTIC"
    source.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(PhaseUnavailableError, match="GEFS"):
        load_phase_config(config_path, gates)


def test_operational_day_parity_and_gate_seal_are_required(tmp_path: Path) -> None:
    config_path, gates, operational, _ = artifacts(tmp_path)
    payload = json.loads(operational.read_text(encoding="utf-8"))
    payload["parity"] = False
    operational.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="operational"):
        load_phase_config(config_path, gates)

    config_path, gates, _, _ = artifacts(tmp_path / "second")
    payload = json.loads(gates.read_text(encoding="utf-8"))
    payload["sealed"] = False
    gates.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="calibration"):
        load_phase_config(config_path, gates)


def test_parent_and_fold_contract_can_be_checked_at_freeze(tmp_path: Path) -> None:
    config_path, gates, _, _ = artifacts(tmp_path)
    with pytest.raises(ValueError, match="parent"):
        load_phase_config(
            config_path,
            gates,
            expected_parent_policy_hash="different",
        )
    with pytest.raises(ValueError, match="fold"):
        load_phase_config(
            config_path,
            gates,
            expected_fold_schema_version="different",
        )


def test_gefs_source_manifest_requires_passed_cutoff_and_calendar_audits(
    tmp_path: Path,
) -> None:
    source = tmp_path / "gefs.csv"
    pd.DataFrame(
        {
            "forecast_kst_dtm": ["2025-01-01 01:00:00"],
            "gefs_geavg_wind_speed_10_g1": [4.0],
            "gefs_geavg_wind_speed_10_g2": [5.0],
            "gefs_geavg_wind_speed_10_g3": [6.0],
            "gefs_forecast_cutoff_kst_dtm": ["2024-12-31 14:00:00"],
            "gefs_source_available_kst_dtm": ["2024-12-31 13:00:00"],
        }
    ).to_csv(source, index=False)
    leakage = tmp_path / "leakage.json"
    leakage.write_text(
        json.dumps(
            {
                "status": "pass",
                "violation_counts": {
                    "source_at_or_after_cutoff": 0,
                    "duplicate_target_hours": 0,
                },
            }
        ),
        encoding="utf-8",
    )
    calendar = tmp_path / "calendar.json"
    calendar.write_text(
        json.dumps(
            {
                "status": "pass",
                "requested_operational_calendar": {
                    "start": "2022-01-01",
                    "end": "2025-12-31",
                    "target_hours": 35064,
                },
                "violation_counts": {
                    "missing_target_hours": 0,
                    "source_at_or_after_cutoff": 0,
                },
            }
        ),
        encoding="utf-8",
    )
    output = tmp_path / "manifest.json"

    manifest = build_gefs_source_manifest(
        source,
        leakage,
        calendar,
        output,
        columns={
            "kpx_group_1": "gefs_geavg_wind_speed_10_g1",
            "kpx_group_2": "gefs_geavg_wind_speed_10_g2",
            "kpx_group_3": "gefs_geavg_wind_speed_10_g3",
        },
    )

    assert manifest["source_kind"] == "GEFS_ENSEMBLE_MEAN"
    assert manifest["cutoff_provenance_verified"] is True
    assert manifest["future_cycle_exclusion_count"] == 0
    assert manifest["sealed"] is True
    assert output.is_file()
