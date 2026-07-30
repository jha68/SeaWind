from __future__ import annotations

import pandas as pd
import pytest

from seawind_portfolio.g3_state import build_parent_component_state


def parent_rows() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "target": ["kpx_group_3", "kpx_group_3"],
            "fold_id": ["G3-F1", "G3-F1"],
            "forecast_kst_dtm": pd.date_range(
                "2023-07-01 01:00",
                periods=2,
                freq="h",
                tz="Asia/Seoul",
            ),
            "prediction": [2_100.0, 4_200.0],
            "actual": [2_310.0, 3_990.0],
        }
    )


def test_parent_only_state_uses_frozen_parent_lineage_and_cf() -> None:
    state = build_parent_component_state(
        parent_rows(),
        capacity=21_000.0,
        source_parent_policy_id="P0",
        expected_parent_policy_id="P0",
    )

    assert list(state["parent_cf"]) == pytest.approx([0.1, 0.2])
    assert list(state["actual_cf"]) == pytest.approx([0.11, 0.19])
    assert not {
        "cat_cf",
        "xgb_cf",
        "lgb_cf",
        "family_spread",
        "family_median_minus_parent",
    }.intersection(state.columns)


def test_parent_state_rejects_wrong_lineage_duplicate_or_label_free_input() -> None:
    with pytest.raises(ValueError, match="lineage"):
        build_parent_component_state(
            parent_rows(),
            capacity=21_000.0,
            source_parent_policy_id="different",
            expected_parent_policy_id="P0",
        )
    with pytest.raises(ValueError, match="duplicate"):
        build_parent_component_state(
            pd.concat([parent_rows(), parent_rows().iloc[[0]]]),
            capacity=21_000.0,
            source_parent_policy_id="P0",
            expected_parent_policy_id="P0",
        )
    with pytest.raises(ValueError, match="missing"):
        build_parent_component_state(
            parent_rows().drop(columns="actual"),
            capacity=21_000.0,
            source_parent_policy_id="P0",
            expected_parent_policy_id="P0",
        )
