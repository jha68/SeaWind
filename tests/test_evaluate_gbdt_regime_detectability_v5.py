from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from pathlib import Path

from evaluate_gbdt_regime_detectability_v5 import (
    _recoverable_values,
    SHARED_BLOCKS,
    PHASE2_OUTPUT_SCHEMAS,
    WINTER_BLOCKS,
    define_eligible_event_days,
    event_consensus,
    evaluate_cheap_policy_ladder,
    evaluate_temporal_transfer,
    fit_boundary_multiclass_descriptive,
    fit_operational_detector,
    gate_detector,
    make_g3_sign_label,
    make_recoverable_failure_label,
    make_shared_state_label,
    mark_family_hard_days,
    score_operating_points,
)
from fixtures_gbdt_v5 import CAPACITY, boundary_fixture, event_day_fixture, shared_state_fixture


FEATURES = ["gfs_wind_speed", "ldaps_wind_speed", "wind_spread", "base_prediction"]
ROOT = Path(__file__).resolve().parents[1]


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


def test_recoverable_loss_values_are_masked_to_the_requested_direction() -> None:
    frame = boundary_fixture()
    for direction in ("over", "under"):
        label, recoverable_value = _recoverable_values(frame, 0.02, direction)
        assert (recoverable_value > 0).equals(label)


def test_temporal_blocks_are_exactly_frozen() -> None:
    assert WINTER_BLOCKS["winter_2022_23"] == ("2022-12-01", "2023-03-01")
    assert WINTER_BLOCKS["winter_2023_24"] == ("2023-12-01", "2024-03-01")
    assert SHARED_BLOCKS["S1"] == ("2023-07-01", "2024-01-01")
    assert SHARED_BLOCKS["S3"] == ("2024-07-01", "2025-01-01")


def test_event_eligibility_rejects_low_row_and_low_mass_days() -> None:
    result = define_eligible_event_days(event_day_fixture())
    by_day = result.set_index("date")
    assert bool(by_day.loc["2023-12-10", "eligible"])
    assert not bool(by_day.loc["2023-12-11", "eligible"])
    assert by_day.loc["2023-12-11", "ineligible_reason"] == "official_rows_below_12"
    assert not bool(by_day.loc["2023-12-12", "eligible"])
    assert by_day.loc["2023-12-12", "ineligible_reason"] == "actual_mass_below_threshold"


def test_family_hard_days_use_outer_train_q90_and_consensus_needs_independence() -> None:
    base = event_day_fixture().query("eligible_expected").copy()
    frames = []
    for family, multiplier in [("catboost", 1.0), ("lightgbm", 1.1), ("xgboost", 0.2)]:
        family_frame = base.copy()
        family_frame["family"] = family
        family_frame["prediction"] = family_frame["actual"] + (
            family_frame["prediction"] - family_frame["actual"]
        ) * multiplier
        frames.append(family_frame)
        normal = family_frame.copy()
        normal["forecast_kst_dtm"] += pd.Timedelta(days=1)
        normal["prediction"] = normal["actual"] + 0.02 * CAPACITY["kpx_group_2"]
        frames.append(normal)
    hard = mark_family_hard_days(pd.concat(frames, ignore_index=True))
    assert hard["hard_threshold_source"].eq("outer_train_daily_ficr_loss_q90").all()
    clusters = pd.DataFrame(
        {"family": ["catboost", "lightgbm", "xgboost"], "cluster_id": ["c1", "c2", "c3"]}
    )
    consensus = event_consensus(hard, clusters)
    eligible_hard = consensus.loc[consensus["eligible"] & consensus["consensus_hard"]]
    assert not eligible_hard.empty
    anchor_only = hard.copy()
    anchor_only["is_hard"] = anchor_only["family"].eq("catboost")
    assert not event_consensus(anchor_only, clusters)["consensus_hard"].any()


def test_detector_gate_uses_all_operational_thresholds() -> None:
    passing = pd.DataFrame(
        {
            "roc_auc": [0.80, 0.78],
            "pr_auc_lift": [2.0, 1.8],
            "precision_lift": [1.8, 1.7],
            "recoverable_ficr_loss_capture": [0.30, 0.28],
            "temporal_direction_stable": [True, True],
            "coverage_budget": [0.05, 0.10],
        }
    )
    assert gate_detector(passing)["status"] == "strong_pass"
    failing = passing.copy()
    failing.loc[1, "roc_auc"] = 0.59
    assert gate_detector(failing)["status"] == "closed"


def test_cheap_policy_ladder_reports_oracle_constant_and_linear() -> None:
    capacity = CAPACITY["kpx_group_1"]
    frame = pd.DataFrame(
        {
            "target": "kpx_group_1",
            "actual": np.full(30, 0.50 * capacity),
            "prediction": np.full(30, 0.585 * capacity),
        }
    )
    result = evaluate_cheap_policy_ladder({"frame": frame, "caps": (0.01, 0.02, 0.03)})
    assert set(result["policy_level"]) == {"oracle", "constant", "linear"}
    assert set(result["cap_fraction"]) == {0.01, 0.02, 0.03}
    cap3_oracle = result.query("policy_level == 'oracle' and cap_fraction == 0.03").iloc[0]
    assert cap3_oracle["official_ficr_gain"] > 0


def test_temporal_transfer_reports_g3_unavailable_and_forward_blocks() -> None:
    g3 = evaluate_temporal_transfer({"target": "kpx_group_3", "kind": "cross_winter"})
    assert g3.loc[0, "status"] == "NOT_AVAILABLE"
    shared = evaluate_temporal_transfer({"target": "shared", "kind": "shared"})
    assert shared[["train_block", "valid_block"]].values.tolist() == [
        ["S1", "S2"],
        ["S1+S2", "S3"],
    ]


def test_phase2_cli_outputs_have_frozen_schemas_and_no_teacher_features() -> None:
    analysis_dir = ROOT / "reports/analysis_runs"
    for filename, columns in PHASE2_OUTPUT_SCHEMAS.items():
        path = analysis_dir / filename
        assert path.exists(), filename
        frame = pd.read_csv(path)
        assert list(frame.columns) == list(columns), filename
    detectors = pd.read_csv(analysis_dir / "gbdt_v5_detector_operating_points.csv")
    assert {"boundary_risk", "shared_hard_state", "g3_sign"}.issubset(set(detectors["branch_type"]))
    serialized_features = "|".join(detectors["feature_columns"].fillna("").astype(str)).lower()
    assert "actual" not in serialized_features
    assert "residual" not in serialized_features
    assert "scada" not in serialized_features
    temporal = pd.read_csv(analysis_dir / "gbdt_v5_temporal_transfer.csv")
    assert (
        (temporal["target"] == "kpx_group_3")
        & (temporal["kind"] == "cross_winter")
        & (temporal["status"] == "NOT_AVAILABLE")
    ).any()
