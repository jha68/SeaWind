from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from seawind_portfolio.state_reliability_confirmation import (
    run_state_reliability_confirmation_stage,
)
from seawind_portfolio.state_reliability_contract import (
    load_state_reliability_config,
)


CONFIG = load_state_reliability_config(
    Path("configs/portfolio_t2_g1_state_reliability_v1.json")
)


def _selection() -> dict[str, object]:
    return {
        "status": "SURVIVOR_FROZEN",
        "candidate_policy_id": "P1",
        "frozen_policy_hash": "abc",
        "target_scope": ["kpx_group_1"],
        "base_component_variant": "R2_BAYESIAN_RIDGE",
        "input_schema_version": "G1_STATE_RELIABILITY_INPUT_V1",
        "feature_order": list(CONFIG.feature_order),
        "benefit_label_tolerance": 2e-13,
        "reliability_formula": (
            "CLIP_TWO_TIMES_BENEFIT_PROBABILITY_MINUS_ONE_ZERO_ONE"
        ),
        "model_family": "L2_LOGISTIC_REGRESSION",
        "logistic_c": 1.0,
        "minimum_history_rows": 336,
        "minimum_history_operational_days": 14,
        "correction_cap_cf": 0.025,
    }


def _data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    timestamp = pd.date_range(
        "2023-01-01 01:00",
        periods=24 * 20,
        freq="h",
        tz="Asia/Seoul",
    )
    correction = np.where(np.arange(len(timestamp)) % 2 == 0, 2.0, -2.0)
    component = pd.DataFrame(
        {
            "protocol_id": "nested",
            "target": "kpx_group_1",
            "fold_id": "G12-F1",
            "forecast_kst_dtm": timestamp,
            "anchor_prediction": 30.0,
            "raw_correction": correction,
            "bounded_correction": correction,
            "effective_correction": correction,
            "preclip_prediction": 30.0 + correction,
            "final_prediction": 30.0 + correction,
            "clipping_delta": 0.0,
        }
    )
    context = pd.DataFrame(
        {
            "protocol_id": "nested",
            "target": "kpx_group_1",
            "fold_id": "G12-F1",
            "forecast_kst_dtm": timestamp,
            "capacity": 100.0,
            "operational_day_id": (
                timestamp - pd.Timedelta(hours=1)
            ).strftime("%Y-%m-%d"),
            "parent_cf": 0.3,
            "parent_delta_1h_cf": 0.0,
            "parent_delta_2h_cf": 0.0,
            "parent_curvature_cf": 0.0,
            "hour_sin": np.sin(2 * np.pi * timestamp.hour / 24),
            "hour_cos": np.cos(2 * np.pi * timestamp.hour / 24),
            "month_sin": 0.0,
            "month_cos": 1.0,
            "gfs_wind_speed_10m": 3.0,
            "ldaps_wind_speed_10m": 5.0,
            "gfs_gust_surface": 7.0,
            "wind_speed_10m_difference": -2.0,
            "wind_vector_10m_distance": 3.0,
        }
    )
    labels = component.loc[
        :,
        ["protocol_id", "target", "fold_id", "forecast_kst_dtm"],
    ].copy()
    labels["actual_cf"] = np.where(
        np.arange(len(labels)) % 4 < 2,
        0.32,
        0.28,
    )
    labels["is_official"] = True
    return component, context, labels


def test_confirmation_uses_only_authorized_history_and_frozen_policy():
    component, context, labels = _data()
    current = component.iloc[:24].copy()
    current["fold_id"] = "G12-F2"
    current["forecast_kst_dtm"] = pd.date_range(
        "2023-07-01 01:00",
        periods=24,
        freq="h",
        tz="Asia/Seoul",
    )
    current_context = context.iloc[:24].copy()
    current_context["fold_id"] = "G12-F2"
    current_context["forecast_kst_dtm"] = current["forecast_kst_dtm"]

    prediction, diagnostic = run_state_reliability_confirmation_stage(
        component,
        context,
        labels,
        current,
        current_context,
        CONFIG,
        _selection(),
        stage_id="F2",
    )

    assert diagnostic["history_max_timestamp"] < diagnostic["validation_start"]
    assert diagnostic["authorized_history_stages"] == ["F1"]
    assert len(prediction) == len(current)
