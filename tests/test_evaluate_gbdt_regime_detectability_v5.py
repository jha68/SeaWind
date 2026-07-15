from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from evaluate_gbdt_regime_detectability_v5 import (
    SHARED_BLOCKS,
    WINTER_BLOCKS,
    fit_boundary_multiclass_descriptive,
    fit_operational_detector,
    make_g3_sign_label,
    make_recoverable_failure_label,
    make_shared_state_label,
    score_operating_points,
)
from fixtures_gbdt_v5 import CAPACITY, boundary_fixture, shared_state_fixture


FEATURES = ["gfs_wind_speed", "ldaps_wind_speed", "wind_spread", "base_prediction"]


def _detector_frame() -> pd.DataFrame:
    frame = pd.concat([boundary_fixture()] * 8, ignore_index=True)
    frame["forecast_kst_dtm"] = pd.date_range("2023-07-01", periods=len(frame), freq="h")
    frame["base_prediction"] = frame["prediction"]
    frame["wind_spread"] = frame["gfs_wind_speed"] - frame["ldaps_wind_speed"]
    frame["outer_role"] = "train"
    frame["block"] = np.where(frame.index < len(frame) // 2, "S1", "S2")
    return frame


def test_descriptive_multiclass_probabilities_have_settlement_names() -> None:
    frame = _detector_frame()
    model = fit_boundary_multiclass_descriptive(frame, feature_columns=FEATURES)
    probabilities = model.predict_frame(frame)
    assert ["p4", "p3", "p0", "expected_ficr_loss"] == list(probabilities.columns)
    assert probabilities[["p4", "p3", "p0"]].sum(axis=1).to_numpy() == pytest.approx(1.0)
    assert probabilities["expected_ficr_loss"].to_numpy() == pytest.approx(
        probabilities["p3"] + 4 * probabilities["p0"]
    )
    assert model.operational_gate_authorized is False


def test_recoverable_label_is_cap_and_direction_specific() -> None:
    frame = boundary_fixture()
    over_cap1 = make_recoverable_failure_label(frame, 0.01, "over")
    under_cap1 = make_recoverable_failure_label(frame, 0.01, "under")
    over_cap3 = make_recoverable_failure_label(frame, 0.03, "over")
    assert not (over_cap1 & under_cap1).any()
    assert over_cap3.sum() >= over_cap1.sum()
    assert over_cap1.sum() > 0


def test_shared_state_label_requires_two_official_targets_and_same_role() -> None:
    frame = shared_state_fixture()
    label = make_shared_state_label(frame, "S2")
    s2 = frame["block"].eq("S2")
    assert label.loc[s2].all()
    assert not label.loc[~s2].any()
    changed = frame.copy()
    timestamp = changed.loc[changed["block"].eq("S2"), "forecast_kst_dtm"].iloc[0]
    changed.loc[(changed["forecast_kst_dtm"] == timestamp) & changed["target"].eq("kpx_group_2"), "outer_role"] = "train"
    assert not make_shared_state_label(changed, "S2").loc[changed["block"].eq("S2")].any()


def test_g3_sign_class_uses_frozen_four_percent_near_zero() -> None:
    capacity = CAPACITY["kpx_group_3"]
    frame = pd.DataFrame(
        {
            "target": "kpx_group_3",
            "actual": np.full(5, 0.5 * capacity),
            "prediction": np.array([0.45, 0.46, 0.50, 0.54, 0.55]) * capacity,
        }
    )
    assert make_g3_sign_label(frame).tolist() == ["underprediction", "near_zero", "near_zero", "near_zero", "overprediction"]


def test_operational_detector_predictions_do_not_depend_on_outer_valid_labels() -> None:
    frame = _detector_frame()
    train = frame.iloc[: len(frame) // 2].copy()
    valid = frame.iloc[len(frame) // 2 :].copy()
    label = make_recoverable_failure_label(train, 0.02, "over")
    detector = fit_operational_detector(train, label, FEATURES)
    first = detector.predict_probability(valid)
    mutated = valid.copy()
    mutated["actual"] = 0.20 * CAPACITY["kpx_group_1"]
    mutated["prediction"] = 0.90 * CAPACITY["kpx_group_1"]
    second = detector.predict_probability(mutated)
    assert first == pytest.approx(second)
    assert detector.feature_columns == tuple(FEATURES)


def test_operating_point_loss_capture_denominator_matches_cap_and_direction() -> None:
    frame = _detector_frame()
    train = frame.iloc[: len(frame) // 2].copy()
    valid = frame.iloc[len(frame) // 2 :].copy()
    detector = fit_operational_detector(
        train,
        make_recoverable_failure_label(train, 0.02, "over"),
        FEATURES,
    )
    cap1 = score_operating_points(detector, valid, 0.01, "over")
    cap3 = score_operating_points(detector, valid, 0.03, "over")
    assert set(cap1["cap_fraction"]) == {0.01}
    assert set(cap3["cap_fraction"]) == {0.03}
    assert cap3["recoverable_loss_denominator"].iloc[0] >= cap1["recoverable_loss_denominator"].iloc[0]
    assert set(cap1["coverage_budget"]) == {0.05, 0.10}


def test_temporal_blocks_are_exactly_frozen() -> None:
    assert WINTER_BLOCKS["winter_2022_23"] == ("2022-12-01", "2023-03-01")
    assert WINTER_BLOCKS["winter_2023_24"] == ("2023-12-01", "2024-03-01")
    assert SHARED_BLOCKS["S1"] == ("2023-07-01", "2024-01-01")
    assert SHARED_BLOCKS["S3"] == ("2024-07-01", "2025-01-01")
