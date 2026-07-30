from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from seawind_portfolio.residual_contract import load_residual_adapter_config
from seawind_portfolio.residual_state import build_residual_state


CONFIG = load_residual_adapter_config(
    Path("configs/portfolio_t2_g1_residual_v1.json")
)


def _parent() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "target": ["kpx_group_1"] * 4,
            "fold_id": ["G12-F1"] * 4,
            "forecast_kst_dtm": pd.to_datetime(
                [
                    "2023-01-01 01:00",
                    "2023-01-01 02:00",
                    "2023-01-01 03:00",
                    "2023-01-02 01:00",
                ]
            ).tz_localize("Asia/Seoul"),
            "prediction": [10.0, 12.0, 15.0, 20.0],
        }
    )


def _context() -> pd.DataFrame:
    parent = _parent()
    return pd.DataFrame(
        {
            "protocol_id": ["nested"] * len(parent),
            "target": parent["target"],
            "fold_id": parent["fold_id"],
            "forecast_kst_dtm": parent["forecast_kst_dtm"],
            "capacity": [100.0] * len(parent),
        }
    )


def _semantic() -> pd.DataFrame:
    parent = _parent()
    rows = pd.DataFrame(
        {
            "target": parent["target"],
            "forecast_kst_dtm": parent["forecast_kst_dtm"],
        }
    )
    for feature in CONFIG.calendar_features:
        rows[feature] = 0.0
    for feature in CONFIG.weather_features:
        rows[feature] = 1.0
        rows[f"{feature}_missing"] = 0.0
    return rows


def test_state_deltas_never_cross_operational_day_boundary() -> None:
    state = build_residual_state(
        _parent(),
        _context(),
        _semantic(),
        CONFIG,
        protocol_id="nested",
    )

    np.testing.assert_allclose(
        state["parent_cf"],
        [0.10, 0.12, 0.15, 0.20],
        atol=0.0,
        rtol=0.0,
    )
    np.testing.assert_allclose(
        state["parent_delta_1h_cf"],
        [0.0, 0.02, 0.03, 0.0],
        atol=1e-15,
        rtol=0.0,
    )
    np.testing.assert_allclose(
        state["parent_delta_2h_cf"],
        [0.0, 0.0, 0.05, 0.0],
        atol=1e-15,
        rtol=0.0,
    )
    np.testing.assert_allclose(
        state["parent_curvature_cf"],
        [0.0, 0.0, 0.01, 0.0],
        atol=1e-15,
        rtol=0.0,
    )
    assert state["operational_day_boundary_1h"].tolist() == [1.0, 0.0, 0.0, 1.0]
    assert state["operational_day_boundary_2h"].tolist() == [1.0, 1.0, 0.0, 1.0]


def test_state_preserves_missing_weather_for_training_only_imputation() -> None:
    semantic = _semantic()
    semantic.loc[1, "gfs_gust_surface"] = np.nan
    semantic.loc[1, "gfs_gust_surface_missing"] = 1.0

    state = build_residual_state(
        _parent(),
        _context(),
        semantic,
        CONFIG,
        protocol_id="nested",
    )

    assert np.isnan(state.loc[1, "gfs_gust_surface"])
    assert state.loc[1, "gfs_gust_surface_missing"] == 1.0


def test_state_rejects_label_bearing_parent_input() -> None:
    parent = _parent()
    parent["actual"] = 10.0

    with pytest.raises(ValueError, match="label"):
        build_residual_state(
            parent,
            _context(),
            _semantic(),
            CONFIG,
            protocol_id="nested",
        )


def test_state_requires_exact_semantic_key_coverage() -> None:
    semantic = _semantic().iloc[:-1].copy()

    with pytest.raises(ValueError, match="coverage"):
        build_residual_state(
            _parent(),
            _context(),
            semantic,
            CONFIG,
            protocol_id="nested",
        )


def test_state_accepts_semantic_history_superset() -> None:
    semantic = _semantic()
    extra = semantic.iloc[[0]].copy()
    extra["forecast_kst_dtm"] = pd.Timestamp(
        "2022-12-31 01:00",
        tz="Asia/Seoul",
    )
    semantic = pd.concat([extra, semantic], ignore_index=True)

    state = build_residual_state(
        _parent(),
        _context(),
        semantic,
        CONFIG,
        protocol_id="nested",
    )

    assert len(state) == len(_parent())
    assert state["forecast_kst_dtm"].min() == pd.Timestamp(
        "2023-01-01 01:00",
        tz="Asia/Seoul",
    )


def test_state_contains_only_label_free_authorized_columns() -> None:
    state = build_residual_state(
        _parent(),
        _context(),
        _semantic(),
        CONFIG,
        protocol_id="nested",
    )

    assert set(
        (
            "protocol_id",
            "target",
            "fold_id",
            "forecast_kst_dtm",
            "capacity",
            "anchor_prediction",
            "operational_day_id",
            *CONFIG.feature_order,
        )
    ) == set(state.columns)
    assert {"actual", "is_official", "residual", "ficr"}.isdisjoint(state.columns)
