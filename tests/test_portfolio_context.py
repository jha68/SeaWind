from __future__ import annotations

import pandas as pd
import pytest

from seawind_portfolio.context import (
    derive_evaluation_context,
    join_authorized_context,
    join_for_evaluation,
)


def keys() -> dict[str, object]:
    return {
        "protocol_id": ["nested"],
        "target": ["kpx_group_1"],
        "fold_id": ["F2"],
        "forecast_kst_dtm": pd.to_datetime(["2024-01-01 01:00"]).tz_localize(
            "Asia/Seoul"
        ),
    }


def test_runner_clips_with_authorized_capacity() -> None:
    prediction = pd.DataFrame({**keys(), "preclip_prediction": [120.0]})
    context = pd.DataFrame({**keys(), "capacity": [100.0]})

    out = join_authorized_context(prediction, context)

    assert out.loc[0, "final_prediction"] == 100.0
    assert out.loc[0, "clipping_delta"] == -20.0


def test_duplicate_capacity_in_label_must_match_authorized_context() -> None:
    prediction = pd.DataFrame(
        {
            **keys(),
            "preclip_prediction": [90.0],
            "final_prediction": [90.0],
            "clipping_delta": [0.0],
        }
    )
    context = pd.DataFrame({**keys(), "capacity": [100.0]})
    labels = pd.DataFrame(
        {
            **keys(),
            "actual": [60.0],
            "is_official": [True],
            "capacity": [101.0],
        }
    )

    with pytest.raises(ValueError, match="capacity parity"):
        join_for_evaluation(prediction, context, labels)


def test_context_and_label_key_sets_must_match_exactly() -> None:
    prediction = pd.DataFrame({**keys(), "preclip_prediction": [90.0]})
    context = pd.DataFrame({**keys(), "capacity": [100.0]})
    context.loc[0, "fold_id"] = "F3"

    with pytest.raises(ValueError, match="key set"):
        join_authorized_context(prediction, context)


def test_duplicate_and_nonpositive_capacity_fail() -> None:
    prediction = pd.DataFrame({**keys(), "preclip_prediction": [90.0]})
    duplicated = pd.concat(
        [
            pd.DataFrame({**keys(), "capacity": [100.0]}),
            pd.DataFrame({**keys(), "capacity": [100.0]}),
        ],
        ignore_index=True,
    )
    with pytest.raises(ValueError, match="duplicate"):
        join_authorized_context(prediction, duplicated)

    context = pd.DataFrame({**keys(), "capacity": [0.0]})
    with pytest.raises(ValueError, match="capacity"):
        join_authorized_context(prediction, context)


def test_evaluation_join_keeps_actual_restricted_until_evaluator() -> None:
    prediction = pd.DataFrame(
        {
            **keys(),
            "preclip_prediction": [90.0],
            "final_prediction": [90.0],
            "clipping_delta": [0.0],
        }
    )
    context = pd.DataFrame({**keys(), "capacity": [100.0]})
    labels = pd.DataFrame(
        {
            **keys(),
            "actual": [60.0],
            "is_official": [True],
        }
    )

    out = join_for_evaluation(prediction, context, labels)

    assert out.loc[0, "capacity"] == 100.0
    assert out.loc[0, "actual"] == 60.0
    assert bool(out.loc[0, "is_official"])


def test_evaluation_context_projection_removes_model_state() -> None:
    source = pd.DataFrame(
        {
            **keys(),
            "capacity": [100.0],
            "anchor_prediction": [90.0],
            "parent_cf": [0.9],
        }
    )

    result = derive_evaluation_context(source)

    assert list(result.columns) == [*keys(), "capacity"]
