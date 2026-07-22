from __future__ import annotations

import pytest

from feature_selection_gbdt import feature_family_blocks, feature_family_columns


def test_neural_compact_v1_selects_fixed_domain_blocks_in_source_order() -> None:
    columns = [
        "month",
        "ldaps_forecast_horizon_h",
        "gfs_ws100_mean",
        "ldaps_ws50_p90",
        "gfs_local_nearest3_ws100_std",
        "gfs_local_grid2_ws100",
        "gfs_ldaps_vector_diff",
        "g1_gfs_ws100_cutout_risk_18",
        "gfs_ws100_mean_x_daytime_10_19",
        "ldaps_surface_0_SNOM_mean",
        "g1_gfs_ws100_cutout_risk_20",
    ]

    selected = feature_family_columns(columns, "neural_compact_v1")
    blocks = feature_family_blocks(columns, "neural_compact_v1")

    assert selected == columns[:-2]
    assert list(blocks) == selected
    assert set(blocks.values()) == {
        "base_time",
        "source_summary",
        "spatial_summary",
        "raw_nwp_core",
        "forecast_disagreement",
        "high_low_wind_regime",
        "limited_interactions",
    }


def test_neural_compact_v1_rejects_empty_schema() -> None:
    with pytest.raises(ValueError, match="selected no columns"):
        feature_family_columns(["unrelated"], "neural_compact_v1")
