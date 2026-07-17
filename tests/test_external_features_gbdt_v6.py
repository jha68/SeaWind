from __future__ import annotations

import json
import warnings
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from external_features_gbdt_v6 import (
    _ecmwf_enfo_features,
    augment_bundle_with_block,
    build_phase2_feature_block,
    build_terrain_direction_features,
    join_external_blocks,
    load_contract,
    normalize_kst_timestamp,
    phase2_source_columns,
    stable_schema_hash,
    validate_block_catalog,
    validate_phase2_block_request,
)


def test_open_meteo_is_rejected_from_catalog() -> None:
    payload = {
        "blocks": {
            "open_meteo_history": {
                "columns": ["temperature_2m"],
            }
        }
    }

    with pytest.raises(ValueError, match="Open-Meteo"):
        validate_block_catalog(payload)


def test_open_meteo_is_rejected_from_nested_lineage_text() -> None:
    payload = {
        "blocks": {
            "safe_name": {
                "lineage": "derived from OPEN-METEO archive",
            }
        }
    }

    with pytest.raises(ValueError, match="Open-Meteo"):
        validate_block_catalog(payload)


def test_normalize_kst_timestamp_converts_aware_values_then_drops_timezone() -> None:
    source = pd.Series(pd.to_datetime(["2025-01-01T00:00:00+00:00"]))

    result = normalize_kst_timestamp(source)

    assert str(result.dtype) == "datetime64[us]"
    assert result.iloc[0] == pd.Timestamp("2025-01-01 09:00:00")


def test_normalize_kst_timestamp_treats_naive_values_as_kst() -> None:
    source = pd.Series(["2025-01-01 09:00:00"])

    result = normalize_kst_timestamp(source)

    assert result.iloc[0] == pd.Timestamp("2025-01-01 09:00:00")


def test_empty_join_preserves_base_exactly() -> None:
    base = pd.DataFrame(
        {
            "forecast_kst_dtm": pd.date_range(
                "2025-01-01", periods=3, freq="h"
            ),
            "x": [1, 2, 3],
        }
    )

    joined, audit = join_external_blocks(base, [])

    pd.testing.assert_frame_equal(joined, base)
    assert audit.to_dict("records") == [
        {
            "block_index": -1,
            "base_rows": 3,
            "joined_rows": 3,
            "added_feature_count": 0,
            "missing_cell_count": 0,
            "status": "pass",
        }
    ]


def test_dynamic_join_preserves_base_order() -> None:
    base = pd.DataFrame(
        {
            "forecast_kst_dtm": pd.to_datetime(
                ["2025-01-01 02:00", "2025-01-01 01:00"]
            ),
            "x": [2, 1],
        }
    )
    block = pd.DataFrame(
        {
            "forecast_kst_dtm": [
                "2025-01-01 01:00",
                "2025-01-01 02:00",
            ],
            "external_value": [10.0, 20.0],
        }
    )

    joined, audit = join_external_blocks(base, [block])

    assert joined["x"].tolist() == [2, 1]
    assert joined["external_value"].tolist() == [20.0, 10.0]
    assert audit.iloc[0]["status"] == "pass"


def test_dynamic_join_rejects_duplicate_time() -> None:
    base = pd.DataFrame(
        {
            "forecast_kst_dtm": pd.to_datetime(
                ["2025-01-01 00:00", "2025-01-01 01:00"]
            )
        }
    )
    block = pd.DataFrame(
        {
            "forecast_kst_dtm": ["2025-01-01", "2025-01-01"],
            "v": [1.0, 2.0],
        }
    )

    with pytest.raises(ValueError, match="duplicate"):
        join_external_blocks(base, [block])


def test_dynamic_join_rejects_feature_name_collision() -> None:
    base = pd.DataFrame(
        {
            "forecast_kst_dtm": pd.to_datetime(["2025-01-01"]),
            "x": [1.0],
        }
    )
    block = pd.DataFrame(
        {
            "forecast_kst_dtm": ["2025-01-01"],
            "x": [2.0],
        }
    )

    with pytest.raises(ValueError, match="collision"):
        join_external_blocks(base, [block])


def test_schema_hash_is_deterministic_and_order_sensitive() -> None:
    first = stable_schema_hash(["a", "b"])

    assert first == stable_schema_hash(["a", "b"])
    assert first != stable_schema_hash(["b", "a"])


def test_load_contract_validates_catalog_and_records_source_path(
    tmp_path: Path,
) -> None:
    path = tmp_path / "contract.json"
    path.write_text(
        json.dumps(
            {
                "version": "gbdt_v6_external_data_contract_v1",
                "external_root": "data/external",
                "blocks": {},
            }
        ),
        encoding="utf-8",
    )

    result = load_contract(path)

    assert result["contract_path"] == str(path.resolve())
    assert result["version"] == "gbdt_v6_external_data_contract_v1"


def test_station_mos_block_is_never_buildable() -> None:
    with pytest.raises(ValueError, match="BLOCKED_MOS_CAUSALITY"):
        validate_phase2_block_request("station_mos_compact", "kpx_group_1")


def test_gefs_spread_selector_contains_no_mean_columns() -> None:
    columns = [
        "forecast_kst_dtm",
        "gefs_geavg_u10_g1",
        "gefs_gespr_u10_g1",
        "gefs_gespr_component_magnitude_10_g1",
        "gefs_selected_issue_kst_dtm",
    ]

    selected = phase2_source_columns("gefs_spread", "kpx_group_1", columns)

    assert selected == (
        "gefs_gespr_u10_g1",
        "gefs_gespr_component_magnitude_10_g1",
    )
    assert not any("geavg" in column for column in selected)


def test_ecmwf_thermo_selector_excludes_deterministic_and_enfo() -> None:
    columns = [
        "forecast_kst_dtm",
        "ecmwf_ifs_u10_g3",
        "ecmwf_ifs_t2m_g3",
        "ecmwf_ifs_sp_g3",
        "ecmwf_ifs_t850_g3",
        "ecmwf_ifs_r850_g3",
        "ecmwf_enfo_u10_cf_g3",
        "ecmwf_ifs_selected_issue_kst_dtm",
    ]

    selected = phase2_source_columns(
        "ecmwf_thermo_g3", "kpx_group_3", columns
    )

    assert selected == (
        "ecmwf_ifs_t2m_g3",
        "ecmwf_ifs_sp_g3",
        "ecmwf_ifs_t850_g3",
        "ecmwf_ifs_r850_g3",
    )


def test_terrain_block_has_exactly_56_forecast_direction_features() -> None:
    rows = []
    metrics = [
        "upwind_elevation_delta_m_mean",
        "upwind_elevation_delta_m_std",
        "upwind_elevation_delta_m_p90",
        "upwind_elevation_delta_m_max",
        "upwind_slope_deg_mean",
        "upwind_slope_deg_std",
        "upwind_slope_deg_p90",
        "upwind_slope_deg_max",
        "upwind_cover_tree_cover_fraction",
        "upwind_cover_grassland_fraction",
        "upwind_cover_cropland_fraction",
        "upwind_cover_built_up_fraction",
        "upwind_cover_bare_sparse_fraction",
        "upwind_cover_water_fraction",
    ]
    for radius in (1000, 3000, 5000, 10000):
        for sector in range(16):
            rows.append(
                {
                    "kpx_group": 1,
                    "sector_index": sector,
                    "sector_center_deg": sector * 22.5,
                    "radius_m": radius,
                    **{metric: float(sector + radius) for metric in metrics},
                }
            )
    terrain = pd.DataFrame(rows)
    direction_sin = pd.Series([0.0, 1.0])
    direction_cos = pd.Series([1.0, 0.0])

    result = build_terrain_direction_features(
        terrain, "kpx_group_1", direction_sin, direction_cos
    )

    assert result.shape == (2, 56)
    assert result.columns.is_unique
    assert not result.isna().any().any()


def _tiny_bundle() -> SimpleNamespace:
    train_times = pd.to_datetime(["2024-01-01 00:00", "2024-01-01 01:00"])
    test_times = pd.to_datetime(["2025-01-01 00:00"])
    base_train = pd.DataFrame(
        {
            "forecast_kst_dtm": train_times,
            "kpx_group_1": [1.0, 2.0],
            "kpx_group_2": [1.0, 2.0],
            "kpx_group_3": [1.0, 2.0],
        }
    )
    base_test = pd.DataFrame({"forecast_kst_dtm": test_times})
    base_features_train = pd.DataFrame(
        {
            "base_feature": [1.0, 2.0],
            "gfs_heightAboveGround_10_10u_mean": [1.0, 1.0],
            "gfs_heightAboveGround_10_10v_mean": [0.0, 0.0],
            "ldaps_heightAboveGround_10_10u_mean": [0.5, 0.5],
            "ldaps_heightAboveGround_10_10v_mean": [0.0, 0.0],
            "gfs_local_wd100_sin_dw": [0.0, 1.0],
            "gfs_local_wd100_cos_dw": [1.0, 0.0],
        }
    )
    base_features_test = base_features_train.iloc[[0]].reset_index(drop=True)
    targets = ("kpx_group_1", "kpx_group_2", "kpx_group_3")
    return SimpleNamespace(
        base=SimpleNamespace(train_df=base_train, test_df=base_test),
        x_train={target: base_features_train.copy() for target in targets},
        x_test={target: base_features_test.copy() for target in targets},
        feature_columns={target: list(base_features_train.columns) for target in targets},
        audit={},
    )


def _tiny_gefs_contract(tmp_path: Path) -> dict[str, object]:
    external = tmp_path / "external"
    external.mkdir()
    pd.DataFrame(
        {
            "forecast_kst_dtm": [
                "2024-01-01 00:00",
                "2024-01-01 01:00",
                "2025-01-01 00:00",
            ],
            "gefs_geavg_gust_surface_g1": [5.0, 6.0, 7.0],
            "gefs_geavg_u10_g1": [3.0, 4.0, 5.0],
            "gefs_geavg_v10_g1": [4.0, 3.0, 0.0],
            "gefs_geavg_u925_g1": [4.0, 5.0, 6.0],
            "gefs_geavg_v925_g1": [4.0, 3.0, 0.0],
            "gefs_geavg_u850_g1": [5.0, 6.0, 7.0],
            "gefs_geavg_v850_g1": [4.0, 3.0, 0.0],
            "gefs_geavg_wind_speed_10_g1": [5.0, 5.0, 5.0],
            "gefs_geavg_wind_direction_10_g1": [10.0, 20.0, 30.0],
            "gefs_geavg_wind_speed_925_g1": [5.7, 5.8, 6.0],
            "gefs_geavg_wind_direction_925_g1": [15.0, 25.0, 35.0],
            "gefs_geavg_wind_speed_850_g1": [6.4, 6.7, 7.0],
            "gefs_geavg_wind_direction_850_g1": [20.0, 30.0, 40.0],
            "gefs_selected_issue_kst_dtm": ["x", "x", "x"],
        }
    ).to_csv(external / "gefs.csv", index=False)
    return {
        "external_root": str(external),
        "blocks": {"gefs": {"wide": "gefs.csv"}},
    }


def test_build_gefs_mean_block_exposes_derived_features_not_metadata(
    tmp_path: Path,
) -> None:
    block = build_phase2_feature_block(
        _tiny_bundle(),
        "gefs_mean",
        "kpx_group_1",
        _tiny_gefs_contract(tmp_path),
    )

    assert len(block.train) == 2
    assert len(block.test) == 1
    assert block.availability_train.all()
    assert "v6_gefs_mean_shear_925_minus_10" in block.feature_columns
    assert "v6_gefs_mean_direction_10_sin" in block.feature_columns
    assert not any("issue" in column for column in block.feature_columns)


def test_augment_bundle_changes_only_target_scope(tmp_path: Path) -> None:
    bundle = _tiny_bundle()
    original_g2 = bundle.x_train["kpx_group_2"].copy()

    result = augment_bundle_with_block(
        bundle,
        "gefs_mean",
        ("kpx_group_1",),
        _tiny_gefs_contract(tmp_path),
    )

    assert result.x_train["kpx_group_1"].shape[1] > bundle.x_train["kpx_group_1"].shape[1]
    pd.testing.assert_frame_equal(result.x_train["kpx_group_2"], original_g2)
    pd.testing.assert_frame_equal(bundle.x_train["kpx_group_2"], original_g2)


def test_ecmwf_enfo_all_missing_history_emits_no_runtime_warning() -> None:
    raw = pd.DataFrame(
        {
            f"ecmwf_enfo_{component}10_{member}_g3": [float("nan")]
            for member in ("cf", "pf1", "pf2")
            for component in ("u", "v")
        }
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = _ecmwf_enfo_features(raw)

    assert not [item for item in caught if item.category is RuntimeWarning]
    assert result.isna().all().all()
