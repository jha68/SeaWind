from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from seawind_portfolio.residual_contract import load_residual_adapter_config
from seawind_portfolio.state_reliability_contract import (
    load_state_reliability_config,
)
from seawind_portfolio.state_reliability_refit import (
    build_full_refit_labels,
    build_test_residual_state,
    run_locked_state_reliability_refit,
)


STATE_CONFIG = replace(
    load_state_reliability_config(
        Path("configs/portfolio_t2_g1_state_reliability_v1.json")
    ),
    minimum_history_rows=24,
    minimum_history_operational_days=1,
)
RESIDUAL_CONFIG = replace(
    load_residual_adapter_config(
        Path("configs/portfolio_t2_g1_residual_v1.json")
    ),
    minimum_history_rows=24,
    minimum_history_days=1,
)
CAPACITIES = {
    "kpx_group_1": 100.0,
    "kpx_group_2": 120.0,
    "kpx_group_3": 110.0,
}


def _semantic(split: str, timestamps: pd.DatetimeIndex) -> pd.DataFrame:
    parts: list[pd.DataFrame] = []
    for target in CAPACITIES:
        hour = timestamps.hour.to_numpy()
        month = timestamps.month.to_numpy()
        part = pd.DataFrame(
            {
                "split": split,
                "target": target,
                "forecast_kst_dtm": timestamps,
                "hour_sin": np.sin(2.0 * np.pi * hour / 24.0),
                "hour_cos": np.cos(2.0 * np.pi * hour / 24.0),
                "dayofyear_sin": 0.0,
                "dayofyear_cos": 1.0,
                "month_sin": np.sin(2.0 * np.pi * (month - 1) / 12.0),
                "month_cos": np.cos(2.0 * np.pi * (month - 1) / 12.0),
                "gfs_wind_speed_10m": 3.0 + hour / 24.0,
                "ldaps_wind_speed_10m": 5.0 + hour / 24.0,
                "gfs_gust_surface": 7.0 + hour / 24.0,
                "ldaps_wind_speed_50m_max": 9.0,
                "ldaps_wind_speed_50m_min": 6.0,
                "wind_speed_10m_difference": -2.0,
                "wind_vector_10m_distance": 3.0,
            }
        )
        for feature in RESIDUAL_CONFIG.missing_indicator_features:
            part[feature] = 0.0
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def _history() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    timestamps = pd.date_range(
        "2024-01-01 01:00",
        periods=24 * 4,
        freq="h",
        tz="Asia/Seoul",
    )
    parent_rows: list[pd.DataFrame] = []
    component_rows: list[pd.DataFrame] = []
    actual_rows: list[pd.DataFrame] = []
    for target, capacity in CAPACITIES.items():
        fold_id = (
            "G3-F1" if target == "kpx_group_3" else "G12-F1"
        )
        phase = np.arange(len(timestamps), dtype=np.float64)
        anchor = capacity * (0.35 + 0.05 * np.sin(phase / 5.0))
        actual = anchor.copy()
        if target == "kpx_group_1":
            residual_pattern = np.array([0.018, -0.012, -0.018, 0.012])
            actual = anchor + capacity * residual_pattern[
                np.arange(len(timestamps)) % 4
            ]
        parent_rows.append(
            pd.DataFrame(
                {
                    "target": target,
                    "fold_id": fold_id,
                    "forecast_kst_dtm": timestamps,
                    "prediction": anchor,
                }
            )
        )
        actual_rows.append(
            pd.DataFrame(
                {
                    "target": target,
                    "fold_id": fold_id,
                    "forecast_kst_dtm": timestamps,
                    "actual": actual,
                }
            )
        )
        correction = (
            capacity
            * np.where(np.arange(len(timestamps)) % 2 == 0, 0.015, -0.010)
            if target == "kpx_group_1"
            else np.zeros(len(timestamps))
        )
        component_rows.append(
            pd.DataFrame(
                {
                    "protocol_id": "nested",
                    "target": target,
                    "fold_id": fold_id,
                    "forecast_kst_dtm": timestamps,
                    "anchor_prediction": anchor,
                    "raw_correction": correction,
                    "bounded_correction": correction,
                    "effective_correction": correction,
                    "preclip_prediction": anchor + correction,
                    "final_prediction": anchor + correction,
                    "clipping_delta": 0.0,
                }
            )
        )
    return (
        pd.concat(parent_rows, ignore_index=True),
        pd.concat(actual_rows, ignore_index=True),
        pd.concat(component_rows, ignore_index=True),
    )


def test_locked_refit_uses_cross_fitted_evidence_and_preserves_identity():
    parent, actual, component = _history()
    semantic_train = _semantic(
        "train",
        pd.DatetimeIndex(parent["forecast_kst_dtm"].unique()),
    )
    labels = build_full_refit_labels(actual, CAPACITIES, "kpx_group_1")
    from seawind_portfolio.residual_state import build_residual_state

    history_context = parent.loc[
        :, ["target", "fold_id", "forecast_kst_dtm"]
    ].copy()
    history_context.insert(0, "protocol_id", "nested")
    history_context["capacity"] = history_context["target"].map(CAPACITIES)
    history_state = build_residual_state(
        parent,
        history_context,
        semantic_train.drop(columns="split"),
        RESIDUAL_CONFIG,
        protocol_id="nested",
    )

    test_timestamps = pd.date_range(
        "2025-01-01 01:00",
        periods=24,
        freq="h",
        tz="Asia/Seoul",
    )
    sample = pd.DataFrame(
        {
            "forecast_id": [f"forecast_{index:04d}" for index in range(1, 25)],
            "forecast_kst_dtm": test_timestamps.tz_localize(None),
            "kpx_group_1": 35.0,
            "kpx_group_2": 42.0,
            "kpx_group_3": 38.5,
        }
    )
    test_state = build_test_residual_state(
        sample,
        _semantic("test", test_timestamps),
        CAPACITIES,
        RESIDUAL_CONFIG,
    )
    candidate, reliability, diagnostics, _, _ = (
        run_locked_state_reliability_refit(
        history_state=history_state,
        full_history_labels=labels,
        cross_fitted_base_component=component,
        test_state=test_state,
        residual_config=RESIDUAL_CONFIG,
        reliability_config=STATE_CONFIG,
        )
    )

    assert diagnostics["reliability_training_source"] == (
        "CROSS_FITTED_OOF_BASE_COMPONENT"
    )
    assert diagnostics["full_refit_base_variant"] == "R2_BAYESIAN_RIDGE"
    assert diagnostics["reliability_max"] <= 1.0
    assert diagnostics["reliability_min"] >= 0.0
    assert reliability["reliability"].between(0.0, 1.0).all()
    for target in ("kpx_group_2", "kpx_group_3"):
        rows = candidate.loc[candidate["target"].eq(target)]
        assert np.array_equal(
            rows["final_prediction"].to_numpy(),
            rows["anchor_prediction"].to_numpy(),
        )


def test_full_refit_label_artifact_is_primary_only_and_official():
    _, actual, _ = _history()
    labels = build_full_refit_labels(actual, CAPACITIES, "kpx_group_1")

    assert set(labels["target"]) == {"kpx_group_1"}
    assert labels["is_official"].all()
    assert "actual" not in labels.columns
    assert labels["actual_cf"].between(0.0, 1.0).all()
