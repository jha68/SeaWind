from __future__ import annotations

import pandas as pd
import pytest

from compose_gbdt_submission_v4 import (
    blend_oof_target,
    blend_submission_target,
    compose_oof_target,
    compose_submission_target,
)


TARGETS = ["kpx_group_1", "kpx_group_2", "kpx_group_3"]


def submission(offset: float = 0.0) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "forecast_id": [1, 2],
            "forecast_kst_dtm": ["2025-01-01 00:00:00", "2025-01-01 01:00:00"],
            "kpx_group_1": [10.0 + offset, 11.0 + offset],
            "kpx_group_2": [20.0 + offset, 21.0 + offset],
            "kpx_group_3": [30.0 + offset, 31.0 + offset],
        }
    )


def test_submission_composition_changes_exactly_one_target() -> None:
    parent = submission()
    source = submission(5.0)

    composed = compose_submission_target(parent, source, "kpx_group_2")

    pd.testing.assert_series_equal(composed["kpx_group_2"], source["kpx_group_2"])
    for column in ["forecast_id", "forecast_kst_dtm", "kpx_group_1", "kpx_group_3"]:
        pd.testing.assert_series_equal(composed[column], parent[column])


def test_submission_composition_rejects_key_mismatch() -> None:
    source = submission(5.0)
    source.loc[1, "forecast_id"] = 999

    with pytest.raises(ValueError, match="submission keys"):
        compose_submission_target(submission(), source, "kpx_group_1")


def test_submission_target_blend_uses_named_weights() -> None:
    blended = blend_submission_target(
        {"parent": submission(), "source": submission(10.0)},
        {"parent": 0.75, "source": 0.25},
        "kpx_group_1",
    )

    assert blended.tolist() == [12.5, 13.5]


def oof(candidate_offset: float = 0.0) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "target": target,
                "fold_id": f"{target}-F1",
                "forecast_kst_dtm": "2024-01-01 00:00:00",
                "actual": 100.0,
                "prediction": 90.0 + candidate_offset,
            }
            for target in TARGETS
        ]
    )


def test_oof_composition_replaces_only_selected_target_rows() -> None:
    parent = oof()
    source = oof(7.0)

    composed = compose_oof_target(parent, source, "kpx_group_3")

    selected = composed["target"].eq("kpx_group_3")
    assert composed.loc[selected, "prediction"].tolist() == [97.0]
    assert composed.loc[~selected, "prediction"].tolist() == [90.0, 90.0]


def test_oof_composition_rejects_actual_mismatch() -> None:
    source = oof(7.0)
    source.loc[source["target"].eq("kpx_group_2"), "actual"] = 101.0

    with pytest.raises(ValueError, match="actual values"):
        compose_oof_target(oof(), source, "kpx_group_2")


def test_oof_target_blend_preserves_keys_and_actual() -> None:
    blended = blend_oof_target(
        {"parent": oof(), "source": oof(8.0)},
        {"parent": 0.5, "source": 0.5},
        "kpx_group_3",
    )

    assert blended["prediction"].tolist() == [94.0]
    assert blended["actual"].tolist() == [100.0]
