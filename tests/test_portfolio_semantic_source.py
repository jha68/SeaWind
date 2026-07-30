from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from seawind_portfolio.semantic_source import (
    AvailabilityError,
    audit_source_availability,
    build_group_static_features,
    build_semantic_registry,
    compute_idw_geometry,
)


ALLOWLIST = Path("configs/portfolio_t1_g3_semantic_allowlist_v3.json")


def test_groups_align_by_semantic_key_not_raw_name() -> None:
    registry = build_semantic_registry(ALLOWLIST)
    feature = registry["gfs.group.wind_speed_10m"]

    assert feature.unit == "m/s"
    assert feature.spatial_role == "group_inverse_distance_weighted"
    assert set(feature.group_scope) == {
        "kpx_group_1",
        "kpx_group_2",
        "kpx_group_3",
    }
    assert feature.raw_columns == (
        "heightAboveGround_10_10u",
        "heightAboveGround_10_10v",
    )


def test_semantic_allowlist_rejects_labels_predictions_and_grid_id(
    tmp_path: Path,
) -> None:
    payload = json.loads(ALLOWLIST.read_text(encoding="utf-8"))
    for forbidden in ("actual", "residual", "prediction", "grid_id"):
        broken = json.loads(json.dumps(payload))
        broken["features"][0]["raw_columns"] = [forbidden]
        path = tmp_path / f"{forbidden}.json"
        path.write_text(json.dumps(broken), encoding="utf-8")
        with pytest.raises(ValueError, match="forbidden"):
            build_semantic_registry(path)


def test_static_schema_has_no_g3_flag_and_uses_authorized_metadata() -> None:
    metadata = pd.DataFrame(
        {
            "target": ["kpx_group_1", "kpx_group_2", "kpx_group_3"],
            "latitude": [37.0, 36.0, 35.0],
            "longitude": [128.0, 127.0, 126.0],
            "capacity": [21_600.0, 21_600.0, 21_000.0],
        }
    )

    static, manifest = build_group_static_features(metadata)

    assert "group_id_is_g3" not in static
    assert static.loc["kpx_group_1", "group_id_is_g1"] == 1.0
    assert static.loc["kpx_group_2", "group_id_is_g2"] == 1.0
    assert static.loc["kpx_group_3", ["group_id_is_g1", "group_id_is_g2"]].sum() == 0.0
    assert np.isfinite(static.to_numpy()).all()
    assert manifest["source"] == "AUTHORIZED_INFERENCE_CONTEXT"


def test_static_schema_rejects_missing_or_nonfinite_metadata() -> None:
    metadata = pd.DataFrame(
        {
            "target": ["kpx_group_1", "kpx_group_2", "kpx_group_3"],
            "latitude": [37.0, np.nan, 35.0],
            "longitude": [128.0, 127.0, 126.0],
            "capacity": [21_600.0, 21_600.0, 21_000.0],
        }
    )

    with pytest.raises(ValueError, match="static"):
        build_group_static_features(metadata)


def test_availability_rejects_future_or_post_cutoff_source() -> None:
    future = pd.DataFrame(
        {
            "forecast_kst_dtm": ["2024-01-02 01:00:00"],
            "data_available_kst_dtm": ["2024-01-02 02:00:00"],
        }
    )
    with pytest.raises(AvailabilityError, match="forecast"):
        audit_source_availability(future)

    post_cutoff = pd.DataFrame(
        {
            "forecast_kst_dtm": ["2024-01-02 01:00:00"],
            "data_available_kst_dtm": ["2024-01-01 15:00:00"],
        }
    )
    with pytest.raises(AvailabilityError, match="cutoff"):
        audit_source_availability(post_cutoff)


def test_idw_geometry_is_nonnegative_normalized_and_stable() -> None:
    weather = pd.DataFrame(
        {
            "grid_id": [1, 2, 3],
            "latitude": [37.0, 37.2, 36.8],
            "longitude": [128.0, 128.2, 127.8],
        }
    )
    groups = pd.DataFrame(
        {
            "target": ["kpx_group_1", "kpx_group_2", "kpx_group_3"],
            "latitude": [37.05, 37.1, 36.9],
            "longitude": [128.05, 128.1, 127.9],
            "capacity": [21_600.0, 21_600.0, 21_000.0],
        }
    )

    first = compute_idw_geometry(weather, groups, source_model="GFS")
    second = compute_idw_geometry(
        weather.sample(frac=1.0, random_state=7),
        groups,
        source_model="GFS",
    )

    assert (first.weights["weight"] >= 0.0).all()
    assert first.weights.groupby("target")["weight"].sum().to_numpy() == pytest.approx(
        np.ones(3)
    )
    assert first.geometry_hash == second.geometry_hash
