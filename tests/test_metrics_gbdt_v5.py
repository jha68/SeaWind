from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fixtures_gbdt_v5 import CAPACITY, boundary_fixture, clipping_fixture
from metrics_gbdt_v5 import (
    FROZEN_V5_CONSTANTS,
    actual_weighted_migration,
    apply_capped_correction,
    capacity_normalized_bias,
    error_rate_band,
    ficr_class,
    official_mask,
    reconcile_migration_delta,
    signed_error_rate,
    summarize_cap_recovery,
    summarize_directional_boundary_mass,
    summarize_official_metrics,
)
from validation_gbdt_v2 import official_group_metrics


def test_ficr_class_uses_inclusive_boundaries() -> None:
    rates = np.array([0.0, 0.06, 0.0600001, 0.08, 0.0800001])
    assert ficr_class(rates).tolist() == [4, 4, 3, 3, 0]


def test_official_mask_and_signed_error_contract() -> None:
    target = "kpx_group_1"
    capacity = CAPACITY[target]
    actual = np.array([0.0999, 0.10, 0.50]) * capacity
    prediction = actual + np.array([-0.02, 0.03, 0.08]) * capacity
    assert official_mask(target, actual).tolist() == [False, True, True]
    assert signed_error_rate(target, actual, prediction).tolist() == pytest.approx([-0.02, 0.03, 0.08])


def test_error_bands_cover_frozen_thresholds() -> None:
    labels = error_rate_band(np.array([0.03, 0.05, 0.07, 0.09, 0.12, 0.17, 0.25]))
    assert labels.astype(str).tolist() == [
        "le_4",
        "4_to_6",
        "6_to_8",
        "8_to_10",
        "10_to_15",
        "15_to_20",
        "gt_20",
    ]


def test_directional_boundary_mass_is_split_by_error_sign() -> None:
    frame = boundary_fixture()
    result = summarize_directional_boundary_mass(frame)
    pairs = set(zip(result["band"], result["correction_direction"]))
    assert ("near_6", "down") in pairs
    assert ("near_6", "up") in pairs
    assert ("near_8", "down") in pairs
    assert ("near_8", "up") in pairs
    assert ("hard_tail", "down") not in pairs  # exact 20% is not above the frozen tail


def test_capacity_normalized_bias_is_mean_signed_capacity_error() -> None:
    frame = boundary_fixture().iloc[[6, 7]].copy()
    expected = np.mean((frame["prediction"] - frame["actual"]) / CAPACITY["kpx_group_1"])
    assert capacity_normalized_bias(frame) == pytest.approx(expected)


def test_apply_capped_correction_matches_cap_and_capacity_clipping() -> None:
    fixture = clipping_fixture()
    for row in fixture.to_dict("records"):
        corrected, applied = apply_capped_correction(
            row["target"],
            np.array([row["prediction"]]),
            np.array([row["raw_delta"]]),
            row["cap_fraction"],
        )
        assert corrected[0] == pytest.approx(row["expected_prediction"])
        assert abs(applied[0]) <= row["cap_fraction"] * CAPACITY[row["target"]] + 1e-12
        assert applied[0] == pytest.approx(corrected[0] - row["prediction"])


def test_oracle_gain_is_monotone_in_cap_and_direction_specific() -> None:
    result = summarize_cap_recovery(boundary_fixture(), caps=(0.01, 0.02, 0.03))
    gain = result.groupby("cap_fraction")["oracle_gain_under_cap"].sum()
    assert gain.loc[0.03] >= gain.loc[0.02] >= gain.loc[0.01]
    assert {"over", "under"}.issubset(set(result["correction_direction"]))
    assert set(result["transition"]).issubset({"3_to_4", "0_to_3", "0_to_4"})


def test_migration_conserves_rows_and_actual_mass_and_reconciles_ficr() -> None:
    before = boundary_fixture().copy()
    after = before.copy()
    correction = np.sign(after["actual"] - after["prediction"]) * 0.02 * after["capacity"]
    after["prediction"] = np.clip(after["prediction"] + correction, 0.0, after["capacity"])
    migration = actual_weighted_migration(before, after)
    official_rows = int((before["actual"] >= 0.1 * before["capacity"]).sum())
    official_mass = float(before.loc[before["actual"] >= 0.1 * before["capacity"], "actual"].sum())
    assert migration["row_count"].sum() == official_rows
    assert migration["actual_mass"].sum() == pytest.approx(official_mass)
    direct = summarize_official_metrics(after)["official_ficr"] - summarize_official_metrics(before)["official_ficr"]
    assert reconcile_migration_delta(before, after) == pytest.approx(direct, abs=1e-12)


@pytest.mark.parametrize("target", tuple(CAPACITY))
def test_official_metrics_reconcile_with_v2(target: str) -> None:
    capacity = CAPACITY[target]
    frame = pd.DataFrame(
        {
            "target": target,
            "actual": np.array([0.05, 0.10, 0.40, 0.80]) * capacity,
            "prediction": np.array([0.06, 0.14, 0.46, 0.70]) * capacity,
        }
    )
    expected = official_group_metrics(target, frame["actual"].to_numpy(), frame["prediction"].to_numpy())
    actual = summarize_official_metrics(frame)
    assert actual["official_one_minus_nmae"] == pytest.approx(expected["official_one_minus_nmae"], abs=1e-12)
    assert actual["official_ficr"] == pytest.approx(expected["official_ficr"], abs=1e-12)
    assert actual["official_score"] == pytest.approx(expected["official_score"], abs=1e-12)


def test_materiality_constants_are_frozen() -> None:
    assert FROZEN_V5_CONSTANTS["mean_score_material_gain"] == 0.0003
    assert FROZEN_V5_CONSTANTS["minimum_material_oracle_gain"] == 0.0012
