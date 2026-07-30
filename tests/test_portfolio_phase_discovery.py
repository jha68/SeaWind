from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd

from seawind_portfolio.phase_discovery import (
    build_phase_action_labels,
    build_restricted_phase_labels,
    fill_phase_identity_rows,
    run_phase_confirmation_stage,
    run_phase_f1_walk_forward,
)
from seawind_portfolio.phase_features import PHASE_FEATURE_COLUMNS
from seawind_portfolio.phase_model import shift_profile
from seawind_portfolio.predictions import build_phase_prediction


def config(prior_days: int = 2) -> SimpleNamespace:
    return SimpleNamespace(
        shifts=(-2, -1, 0, 1, 2),
        phase_weight=0.5,
        action_minimum_gain=0.0001,
        action_label_tie_tolerance=1e-12,
        minimum_official_rows_per_day=3,
        prior_source_days=prior_days,
        logistic_c=0.25,
        solver="lbfgs",
    )


def test_restricted_phase_labels_are_built_separately_from_predictions() -> None:
    aligned = pd.DataFrame(
        {
            "protocol_id": ["nested"],
            "target": ["kpx_group_1"],
            "fold_id": ["G12-F1"],
            "forecast_kst_dtm": ["2023-01-01 01:00:00"],
            "capacity": [21_600.0],
        }
    )
    raw = pd.DataFrame(
        {
            "kst_dtm": ["2023-01-01 01:00:00"],
            "kpx_group_1": [10_000.0],
            "kpx_group_2": [9_000.0],
            "kpx_group_3": [np.nan],
        }
    )

    labels = build_restricted_phase_labels(aligned, raw)

    assert tuple(labels.columns) == (
        "protocol_id",
        "target",
        "fold_id",
        "forecast_kst_dtm",
        "actual",
        "is_official",
    )
    assert labels.loc[0, "actual"] == 10_000.0
    assert bool(labels.loc[0, "is_official"])
    assert "capacity" not in labels


def test_action_label_builder_releases_actions_without_actual() -> None:
    timestamps = tuple(
        pd.date_range("2023-01-01 01:00", periods=24, freq="h", tz="Asia/Seoul")
    )
    anchor_cf = np.linspace(0.2, 0.8, 24)
    capacity = np.full(24, 21_600.0)
    profiles = pd.DataFrame(
        {
            "protocol_id": ["nested"],
            "target": ["kpx_group_1"],
            "fold_id": ["G12-F1"],
            "operational_day_id": ["2023-01-01"],
            "timestamps": [timestamps],
            "anchor_prediction_profile": [anchor_cf * capacity],
            "capacity_profile": [capacity],
            "anchor_cf_profile": [anchor_cf],
            "gefs_profile": [np.linspace(3.0, 8.0, 24)],
        }
    )
    labels = pd.DataFrame(
        {
            "protocol_id": "nested",
            "target": "kpx_group_1",
            "fold_id": "G12-F1",
            "forecast_kst_dtm": timestamps,
            "actual": shift_profile(anchor_cf, 1) * capacity,
            "is_official": True,
        }
    )

    actions = build_phase_action_labels(profiles, labels, config())

    assert actions.loc[0, "action_label"] == 1
    assert "actual" not in actions
    assert "actual_cf" not in actions


def test_f1_walk_forward_uses_only_strictly_prior_action_days() -> None:
    days = pd.date_range("2023-01-01", periods=5, freq="D")
    profile_rows = []
    feature_rows = []
    action_rows = []
    for index, day in enumerate(days):
        timestamps = tuple(
            pd.date_range(
                day + pd.Timedelta(hours=1),
                periods=24,
                freq="h",
                tz="Asia/Seoul",
            )
        )
        capacity = np.full(24, 21_600.0)
        anchor_cf = np.linspace(0.2, 0.8, 24)
        profile_rows.append(
            {
                "protocol_id": "nested",
                "target": "kpx_group_1",
                "fold_id": "G12-F1",
                "operational_day_id": day.strftime("%Y-%m-%d"),
                "timestamps": timestamps,
                "anchor_prediction_profile": anchor_cf * capacity,
                "capacity_profile": capacity,
                "anchor_cf_profile": anchor_cf,
                "gefs_profile": np.linspace(3.0, 8.0, 24),
            }
        )
        feature_rows.append(
            {
                "protocol_id": "nested",
                "target": "kpx_group_1",
                "fold_id": "G12-F1",
                "operational_day_id": day.strftime("%Y-%m-%d"),
                **{
                    name: float(index + feature_index / 100.0)
                    for feature_index, name in enumerate(PHASE_FEATURE_COLUMNS)
                },
            }
        )
        action_rows.append(
            {
                "protocol_id": "nested",
                "target": "kpx_group_1",
                "fold_id": "G12-F1",
                "operational_day_id": day.strftime("%Y-%m-%d"),
                "action_label": -1 if index % 2 else 1,
                "status": "ELIGIBLE",
            }
        )

    predictions, diagnostics = run_phase_f1_walk_forward(
        pd.DataFrame(profile_rows),
        pd.DataFrame(feature_rows),
        pd.DataFrame(action_rows),
        config(),
        screen_days=2,
    )

    assert len(predictions) == 5 * 24
    assert "actual" not in predictions
    assert diagnostics["source_day_count"].tolist() == [0, 1, 2, 3, 4]
    assert diagnostics["stage_id"].tolist() == [
        "F1_SCREEN",
        "F1_SCREEN",
        "F1_DISCOVERY",
        "F1_DISCOVERY",
        "F1_DISCOVERY",
    ]


def test_incomplete_f1_day_rows_are_identity_filled_not_dropped() -> None:
    timestamp = pd.Timestamp("2023-01-01 00:00", tz="Asia/Seoul")
    aligned = pd.DataFrame(
        {
            "protocol_id": ["nested"],
            "target": ["kpx_group_1"],
            "fold_id": ["G12-F1"],
            "forecast_kst_dtm": [timestamp],
            "anchor_prediction": [10_000.0],
            "capacity": [21_600.0],
            "gefs_wind_speed": [5.0],
        }
    )
    empty = build_phase_prediction(
        pd.DataFrame(
            {
                "protocol_id": pd.Series(dtype="str"),
                "target": pd.Series(dtype="str"),
                "fold_id": pd.Series(dtype="str"),
                "forecast_kst_dtm": pd.Series(
                    dtype="datetime64[ns, Asia/Seoul]"
                ),
                "anchor_prediction": pd.Series(dtype="float64"),
                "phase_mix_prediction": pd.Series(dtype="float64"),
                "phase_weight": pd.Series(dtype="float64"),
                "capacity": pd.Series(dtype="float64"),
            }
        )
    )

    filled, evidence = fill_phase_identity_rows(empty, aligned, config())

    assert len(filled) == 1
    assert filled.loc[0, "final_prediction"] == 10_000.0
    assert filled.loc[0, "effective_correction"] == 0.0
    assert evidence.loc[0, "fallback_reason"] == "INCOMPLETE_PROFILE_IDENTITY"


def test_f2_confirmation_uses_frozen_scope_and_f1_actions_only() -> None:
    f1_days = pd.date_range("2023-01-01", periods=3, freq="D")
    feature_rows = []
    action_rows = []
    for index, day in enumerate(f1_days):
        feature_rows.append(
            {
                "protocol_id": "nested",
                "target": "kpx_group_2",
                "fold_id": "G12-F1",
                "operational_day_id": day.strftime("%Y-%m-%d"),
                **{
                    name: float(index + feature_index / 100.0)
                    for feature_index, name in enumerate(PHASE_FEATURE_COLUMNS)
                },
            }
        )
        action_rows.append(
            {
                "protocol_id": "nested",
                "target": "kpx_group_2",
                "fold_id": "G12-F1",
                "operational_day_id": day.strftime("%Y-%m-%d"),
                "action_label": -1 if index % 2 else 1,
                "status": "ELIGIBLE",
            }
        )
    f2_day = pd.Timestamp("2023-07-01")
    feature_rows.append(
        {
            "protocol_id": "nested",
            "target": "kpx_group_2",
            "fold_id": "G12-F2",
            "operational_day_id": f2_day.strftime("%Y-%m-%d"),
            **{
                name: float(4 + feature_index / 100.0)
                for feature_index, name in enumerate(PHASE_FEATURE_COLUMNS)
            },
        }
    )
    timestamps = tuple(
        value.isoformat()
        for value in pd.date_range(
            f2_day + pd.Timedelta(hours=1),
            periods=24,
            freq="h",
            tz="Asia/Seoul",
        )
    )
    capacity = np.full(24, 21_600.0)
    profile = pd.DataFrame(
        {
            "protocol_id": ["nested"],
            "target": ["kpx_group_2"],
            "fold_id": ["G12-F2"],
            "operational_day_id": ["2023-07-01"],
            "timestamps": [timestamps],
            "anchor_prediction_profile": [np.linspace(4_000, 12_000, 24)],
            "capacity_profile": [capacity],
            "anchor_cf_profile": [np.linspace(4_000, 12_000, 24) / capacity],
            "gefs_profile": [np.linspace(3.0, 8.0, 24)],
        }
    )

    predictions, diagnostics = run_phase_confirmation_stage(
        profile,
        pd.DataFrame(feature_rows),
        pd.DataFrame(action_rows),
        config(),
        stage_id="F2",
        target_scope=("kpx_group_2",),
    )

    assert len(predictions) == 24
    assert set(predictions["target"]) == {"kpx_group_2"}
    assert diagnostics.loc[0, "source_day_count"] == 3
    assert diagnostics.loc[0, "stage_id"] == "F2"
