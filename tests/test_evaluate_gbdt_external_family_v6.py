from __future__ import annotations

import pandas as pd

from evaluate_gbdt_external_family_v6 import (
    classify_family_transfer,
    family_slot_predictions,
)


def _oof(prediction: float, target: str = "kpx_group_3") -> pd.DataFrame:
    return pd.DataFrame(
        {
            "target": [target],
            "fold_id": ["G3-F1"],
            "forecast_kst_dtm": [pd.Timestamp("2024-01-01")],
            "actual": [5000.0],
            "prediction": [prediction],
        }
    )


def test_family_slot_replacement_uses_frozen_family_weight() -> None:
    ensemble = pd.concat(
        [
            _oof(1000.0, "kpx_group_1"),
            _oof(2000.0, "kpx_group_2"),
            _oof(3000.0, "kpx_group_3"),
        ],
        ignore_index=True,
    )
    for index, timestamp in enumerate(pd.date_range("2024-01-01", periods=3, freq="h")):
        ensemble.loc[index, "forecast_kst_dtm"] = timestamp
    anchor = _oof(4000.0)
    candidate = _oof(5000.0)
    anchor["forecast_kst_dtm"] = ensemble.loc[
        ensemble["target"].eq("kpx_group_3"), "forecast_kst_dtm"
    ].to_numpy()
    candidate["forecast_kst_dtm"] = anchor["forecast_kst_dtm"]

    replaced = family_slot_predictions(
        ensemble, anchor, candidate, slot_weight=0.60
    )

    assert replaced.loc[
        replaced["target"].ne("kpx_group_3"), "prediction"
    ].tolist() == [1000.0, 2000.0]
    assert replaced.loc[
        replaced["target"].eq("kpx_group_3"), "prediction"
    ].item() == 3600.0


def _decision_row() -> dict[str, float]:
    return {
        "full_f3_official_score_delta": 0.0005,
        "matched_f2_official_score_delta": 0.0002,
        "matched_f3_official_score_delta": 0.0004,
        "matched_f3_ficr_delta": 0.0002,
        "f3_fixed_slot_score_delta": 0.0001,
        "worst_hard_cohort_delta": -0.0010,
        "volume_shift": 0.02,
    }


def test_confirmed_family_transfer_requires_matched_materiality_and_slot_gain() -> None:
    row = _decision_row()

    assert classify_family_transfer(row) == "FAMILY_TRANSFER_CONFIRMED"
    assert (
        classify_family_transfer(
            {**row, "matched_f2_official_score_delta": -0.00001}
        )
        == "STOP_DIRECT_MODEL_ROUTE"
    )
    assert (
        classify_family_transfer(
            {
                **row,
                "matched_f3_official_score_delta": 0.0002,
                "matched_f3_ficr_delta": 0.0005,
            }
        )
        == "STOP_DIRECT_MODEL_ROUTE"
    )


def test_positive_matched_signal_with_negative_slot_is_conditional_only() -> None:
    row = {**_decision_row(), "f3_fixed_slot_score_delta": -0.00001}

    assert classify_family_transfer(row) == "CONDITIONAL_ONLY"


def test_hard_cohort_failure_demotes_direct_transfer_to_conditional() -> None:
    row = _decision_row()

    assert (
        classify_family_transfer({**row, "worst_hard_cohort_delta": -0.0021})
        == "CONDITIONAL_ONLY"
    )


def test_volume_guard_or_negative_full_candidate_closes_family_transfer() -> None:
    row = _decision_row()

    assert (
        classify_family_transfer({**row, "volume_shift": 0.101})
        == "STOP_DIRECT_MODEL_ROUTE"
    )
    assert (
        classify_family_transfer({**row, "full_f3_official_score_delta": -0.001})
        == "STOP_DIRECT_MODEL_ROUTE"
    )
