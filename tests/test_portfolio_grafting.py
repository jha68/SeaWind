from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from seawind_portfolio.grafting import graft_prediction


def full_parent() -> pd.DataFrame:
    timestamps = pd.date_range(
        "2023-01-01",
        periods=2,
        freq="h",
        tz="Asia/Seoul",
    )
    rows = []
    for target, capacity, values in (
        ("kpx_group_1", 100.0, (20.0, 40.0)),
        ("kpx_group_2", 100.0, (30.0, 50.0)),
        ("kpx_group_3", 90.0, (10.0, 60.0)),
    ):
        for timestamp, prediction in zip(timestamps, values, strict=True):
            rows.append(
                {
                    "protocol_id": "nested",
                    "target": target,
                    "fold_id": "F1",
                    "forecast_kst_dtm": timestamp,
                    "model_raw_prediction": prediction,
                    "preclip_prediction": prediction,
                    "final_prediction": prediction,
                    "clipping_delta": 0.0,
                }
            )
    return pd.DataFrame(rows)


def alternative() -> pd.DataFrame:
    parent = full_parent().loc[
        lambda frame: frame["target"].eq("kpx_group_1")
    ].copy()
    parent["model_raw_prediction"] = [40.0, 100.0]
    parent["preclip_prediction"] = [40.0, 100.0]
    parent["final_prediction"] = [40.0, 100.0]
    return parent


def context() -> pd.DataFrame:
    parent = full_parent()
    capacity = parent["target"].map(
        {"kpx_group_1": 100.0, "kpx_group_2": 100.0, "kpx_group_3": 90.0}
    )
    return parent.loc[
        :,
        ["protocol_id", "target", "fold_id", "forecast_kst_dtm"],
    ].assign(capacity=capacity.to_numpy())


def test_graft_formula_and_non_target_identity() -> None:
    result = graft_prediction(
        full_parent(),
        alternative(),
        0.2,
        context(),
    )
    g1 = result.loc[result["target"].eq("kpx_group_1")]
    assert list(g1["raw_correction"]) == pytest.approx([20.0, 60.0])
    assert list(g1["bounded_correction"]) == pytest.approx([4.0, 12.0])
    assert list(g1["final_prediction"]) == pytest.approx([24.0, 52.0])

    parent_non_target = full_parent().loc[
        ~full_parent()["target"].eq("kpx_group_1")
    ].reset_index(drop=True)
    result_non_target = result.loc[
        ~result["target"].eq("kpx_group_1")
    ].reset_index(drop=True)
    assert np.array_equal(
        result_non_target["final_prediction"],
        parent_non_target["final_prediction"],
    )
    assert np.count_nonzero(result_non_target["effective_correction"]) == 0


def test_zero_weight_is_exact_parent_control() -> None:
    result = graft_prediction(
        full_parent(),
        alternative(),
        0.0,
        context(),
    )
    assert np.array_equal(
        result["final_prediction"],
        full_parent()["final_prediction"],
    )


@pytest.mark.parametrize("weight", (-0.1, 0.15, 0.4))
def test_graft_rejects_non_frozen_weight(weight: float) -> None:
    with pytest.raises(ValueError, match="weight"):
        graft_prediction(full_parent(), alternative(), weight, context())


def test_graft_refuses_partial_alternative() -> None:
    with pytest.raises(ValueError, match="coverage"):
        graft_prediction(
            full_parent(),
            alternative().iloc[:-1],
            0.1,
            context(),
        )
