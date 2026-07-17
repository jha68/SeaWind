from __future__ import annotations

from itertools import product

import numpy as np
import pandas as pd
import pytest

import route_gbdt_sources_v7 as router
from features_gbdt_v2 import CAPACITY_KWH
from route_gbdt_sources_v7 import (
    build_natural_fallback_rows,
    build_synthetic_fallback_rows,
    lgb_slot_prediction,
    missingness_route,
    select_role_prediction,
)


OOF_KEYS = ["target", "fold_id", "forecast_kst_dtm"]


def _oof(
    predictions: dict[str, float],
    *,
    actual: float = 100.0,
    start: str = "2024-01-01",
) -> pd.DataFrame:
    rows = []
    for position, (target, prediction) in enumerate(predictions.items()):
        rows.append(
            {
                "target": target,
                "fold_id": "G12-F1",
                "forecast_kst_dtm": pd.Timestamp(start)
                + pd.Timedelta(hours=position),
                "actual": actual,
                "prediction": prediction,
                "capacity": CAPACITY_KWH[target],
            }
        )
    return pd.DataFrame(rows)


STATE_TABLE = [
    (ldaps, gfs, external, expected)
    for ldaps, gfs, external in product(
        ("usable", "degraded", "unusable"),
        ("usable", "degraded", "unusable"),
        (True, False),
    )
    for expected in [
        (
            "P_both_lgb"
            if ldaps != "unusable" and gfs != "unusable"
            else (
                "P_gfs_ext_lgb"
                if ldaps == "unusable" and gfs != "unusable" and external
                else (
                    "P_ldaps_ext_lgb"
                    if ldaps != "unusable" and gfs == "unusable" and external
                    else (
                        "P_ext_only_lgb"
                        if ldaps == "unusable" and gfs == "unusable" and external
                        else (
                            "P_gfs_lgb"
                            if ldaps == "unusable" and gfs != "unusable"
                            else (
                                "P_ldaps_lgb"
                                if ldaps != "unusable" and gfs == "unusable"
                                else "P_both_lgb"
                            )
                        )
                    )
                )
            )
        )
    ]
]


@pytest.mark.parametrize(
    ("ldaps", "gfs", "external", "expected"), STATE_TABLE
)
def test_missingness_route_table(ldaps, gfs, external, expected):
    assert missingness_route(ldaps, gfs, external) == expected


@pytest.mark.parametrize(
    ("ldaps", "gfs", "external"),
    [
        ("unknown", "usable", True),
        ("usable", "UNKNOWN", False),
        ("usable", "usable", 1),
        ("usable", "usable", None),
    ],
)
def test_missingness_route_rejects_unknown_or_ambiguous_states(
    ldaps, gfs, external
):
    with pytest.raises((TypeError, ValueError), match="state|boolean"):
        missingness_route(ldaps, gfs, external)


def test_select_role_prediction_is_a_hard_selection_not_a_direct_blend():
    roles = pd.Series(
        ["P_both_lgb", "P_gfs_lgb", "P_ldaps_lgb"], index=[4, 5, 6]
    )
    experts = {
        "P_both_lgb": pd.Series([10.0, 20.0, 30.0], index=roles.index),
        "P_gfs_lgb": pd.Series([100.0, 200.0, 300.0], index=roles.index),
        "P_ldaps_lgb": pd.Series([1000.0, 2000.0, 3000.0], index=roles.index),
    }

    selected = select_role_prediction(roles, experts)

    pd.testing.assert_series_equal(
        selected,
        pd.Series([10.0, 200.0, 3000.0], index=roles.index, name="prediction"),
    )
    with pytest.raises(ValueError, match="LGB role"):
        select_role_prediction(
            pd.Series(["P_anchor"]), {"P_anchor": pd.Series([123.0])}
        )


def test_slot_prediction_uses_only_the_same_unit_lgb_component_delta():
    ensemble = _oof({"kpx_group_1": 1_000.0})
    anchor_lgb = _oof({"kpx_group_1": 100.0})
    routed_lgb = _oof({"kpx_group_1": 300.0})

    result = lgb_slot_prediction(ensemble, anchor_lgb, routed_lgb)

    assert result.loc[0, "prediction"] == pytest.approx(1_040.0)
    assert result.loc[0, "prediction"] != pytest.approx(
        0.5 * ensemble.loc[0, "prediction"]
        + 0.5 * routed_lgb.loc[0, "prediction"]
    )


def test_slot_prediction_uses_frozen_weights_even_if_legacy_mapping_mutates(
    monkeypatch,
):
    ensemble = _oof({"kpx_group_1": 1_000.0})
    anchor_lgb = _oof({"kpx_group_1": 100.0})
    routed_lgb = _oof({"kpx_group_1": 300.0})
    monkeypatch.setitem(router.LGB_SLOT_WEIGHTS, "kpx_group_1", 0.90)

    result = lgb_slot_prediction(ensemble, anchor_lgb, routed_lgb)

    assert result.loc[0, "prediction"] == pytest.approx(1_040.0)


def test_normal_route_prediction_has_v3_anchor_parity_within_1e9_kwh():
    ensemble = _oof(
        {
            "kpx_group_1": 2_000.123456789,
            "kpx_group_2": 3_000.987654321,
            "kpx_group_3": 4_000.111111111,
        }
    )
    anchor_lgb = _oof(
        {
            "kpx_group_1": 1_000.0,
            "kpx_group_2": 1_100.0,
            "kpx_group_3": 1_200.0,
        }
    )

    result = lgb_slot_prediction(ensemble, anchor_lgb, anchor_lgb.copy())

    np.testing.assert_allclose(
        result["prediction"], ensemble["prediction"], atol=1e-9, rtol=0
    )


def test_slot_prediction_caps_full_delta_then_clips_to_capacity():
    ensemble = _oof(
        {
            "kpx_group_1": 10_000.0,
            "kpx_group_2": CAPACITY_KWH["kpx_group_2"] - 1.0,
            "kpx_group_3": 1.0,
        }
    )
    anchor_lgb = _oof(
        {"kpx_group_1": 100.0, "kpx_group_2": 100.0, "kpx_group_3": 100.0}
    )
    routed_lgb = _oof(
        {
            "kpx_group_1": 100_000.0,
            "kpx_group_2": 100_000.0,
            "kpx_group_3": -100_000.0,
        }
    )

    result = lgb_slot_prediction(ensemble, anchor_lgb, routed_lgb)

    assert result.loc[0, "prediction"] == pytest.approx(
        10_000.0 + 0.03 * CAPACITY_KWH["kpx_group_1"]
    )
    assert result.loc[1, "prediction"] == CAPACITY_KWH["kpx_group_2"]
    assert result.loc[2, "prediction"] == 0.0
    delta = result["prediction"] - ensemble["prediction"]
    assert (
        delta.abs()
        <= 0.03 * result["capacity"] + 8 * np.finfo(float).eps
    ).all()


@pytest.mark.parametrize(
    ("input_name", "mutator", "message"),
    [
        ("routed_lgb", lambda frame: frame.iloc[0:0], "OOF keys"),
        ("anchor_lgb", lambda frame: frame.assign(actual=101.0), "actual"),
        (
            "routed_lgb",
            lambda frame: frame.assign(capacity=frame["capacity"] + 1.0),
            "capacity",
        ),
    ],
)
def test_slot_prediction_requires_exact_keys_actual_and_capacity(
    input_name, mutator, message
):
    frames = {
        "anchor_ensemble": _oof({"kpx_group_1": 1_000.0}),
        "anchor_lgb": _oof({"kpx_group_1": 100.0}),
        "routed_lgb": _oof({"kpx_group_1": 200.0}),
    }
    frames[input_name] = mutator(frames[input_name].copy())

    with pytest.raises(ValueError, match=message):
        lgb_slot_prediction(
            frames["anchor_ensemble"],
            frames["anchor_lgb"],
            frames["routed_lgb"],
        )


def _availability(anchor: pd.DataFrame) -> pd.DataFrame:
    rows = []
    states = {
        "kpx_group_1": ("usable", "usable", True),
        "kpx_group_2": ("unusable", "usable", False),
        "kpx_group_3": ("usable", "unusable", True),
    }
    for row in anchor.itertuples(index=False):
        ldaps, gfs, external = states[row.target]
        for source, state in (("LDAPS", ldaps), ("GFS", gfs)):
            rows.append(
                {
                    "target": row.target,
                    "fold_id": row.fold_id,
                    "forecast_kst_dtm": row.forecast_kst_dtm,
                    "source": source,
                    "source_state": state,
                    "external_fallback_usable": external,
                }
            )
    return pd.DataFrame(rows)


def _routing_inputs():
    anchor = _oof(
        {
            "kpx_group_1": 1_000.0,
            "kpx_group_2": 2_000.0,
            "kpx_group_3": 3_000.0,
        }
    )
    anchor_lgb = _oof(
        {
            "kpx_group_1": 100.0,
            "kpx_group_2": 200.0,
            "kpx_group_3": 300.0,
        }
    )
    experts = {
        "P_gfs_lgb": _oof(
            {
                "kpx_group_1": 500.0,
                "kpx_group_2": 600.0,
                "kpx_group_3": 700.0,
            }
        ),
        "P_ldaps_lgb": _oof(
            {
                "kpx_group_1": 800.0,
                "kpx_group_2": 900.0,
                "kpx_group_3": 1_000.0,
            }
        ),
        "P_gfs_ext_lgb": _oof(
            {
                "kpx_group_1": 1_100.0,
                "kpx_group_2": 1_200.0,
                "kpx_group_3": 1_300.0,
            }
        ),
        "P_ldaps_ext_lgb": _oof(
            {
                "kpx_group_1": 1_400.0,
                "kpx_group_2": 1_500.0,
                "kpx_group_3": 1_600.0,
            }
        ),
        "P_ext_only_lgb": _oof(
            {
                "kpx_group_1": 1_700.0,
                "kpx_group_2": 1_800.0,
                "kpx_group_3": 1_900.0,
            }
        ),
    }
    return anchor, anchor_lgb, experts


def test_natural_missingness_rows_keep_all_anchor_coverage_and_normal_parity():
    anchor, anchor_lgb, experts = _routing_inputs()

    result = build_natural_fallback_rows(
        _availability(anchor),
        experts,
        {"P_anchor": anchor, "P_both_lgb": anchor_lgb},
    )

    assert result.loc[:, OOF_KEYS].equals(anchor.loc[:, OOF_KEYS])
    assert result["artifact_type"].eq("natural_fallback").all()
    assert result["route_role"].tolist() == [
        "P_both_lgb",
        "P_gfs_lgb",
        "P_ldaps_ext_lgb",
    ]
    assert result.loc[0, "prediction"] == pytest.approx(
        anchor.loc[0, "prediction"], abs=1e-9
    )
    assert result.loc[1, "prediction"] == pytest.approx(2_200.0)
    assert result.loc[2, "prediction"] == pytest.approx(3_065.0)


def test_natural_missingness_fails_closed_without_selected_expert_coverage():
    anchor, anchor_lgb, experts = _routing_inputs()
    experts["P_gfs_lgb"] = experts["P_gfs_lgb"].loc[
        experts["P_gfs_lgb"]["target"].ne("kpx_group_2")
    ]

    with pytest.raises(ValueError, match="coverage"):
        build_natural_fallback_rows(
            _availability(anchor),
            experts,
            {"P_anchor": anchor, "P_both_lgb": anchor_lgb},
        )


@pytest.mark.parametrize("teacher_column", ["actual", "residual", "teacher_score"])
def test_natural_missingness_route_decisions_reject_teacher_columns(
    teacher_column,
):
    anchor, anchor_lgb, experts = _routing_inputs()
    availability = _availability(anchor).assign(**{teacher_column: 0.0})

    with pytest.raises(ValueError, match="teacher-blind"):
        build_natural_fallback_rows(
            availability,
            experts,
            {"P_anchor": anchor, "P_both_lgb": anchor_lgb},
        )


def test_natural_and_synthetic_fallback_artifacts_are_distinct():
    anchor, anchor_lgb, experts = _routing_inputs()
    natural = build_natural_fallback_rows(
        _availability(anchor),
        experts,
        {"P_anchor": anchor, "P_both_lgb": anchor_lgb},
    )
    selected_anchor = anchor.iloc[[0]].reset_index(drop=True)
    selected_lgb = anchor_lgb.iloc[[0]].reset_index(drop=True)
    selected_experts = {
        role: frame.iloc[[0]].reset_index(drop=True) for role, frame in experts.items()
    }
    replay = selected_lgb.assign(prediction=500.0, masked_source="GFS")
    blocks = pd.DataFrame(
        {
            "target": ["kpx_group_1"],
            "source": ["GFS"],
            "prototype_fold_id": ["pre_oof"],
            "block_start": [pd.Timestamp("2023-01-01")],
            "block_end": [pd.Timestamp("2023-01-01")],
            "block_length_hours": [1],
            "grid_pattern": [(('g0',),)],
            "apply_start": [selected_anchor.loc[0, "forecast_kst_dtm"]],
            "evaluation_fold_id": [selected_anchor.loc[0, "fold_id"]],
        }
    )

    synthetic = build_synthetic_fallback_rows(
        blocks,
        selected_experts,
        replay,
        {"P_anchor": selected_anchor, "P_both_lgb": selected_lgb},
    )

    assert natural["artifact_type"].eq("natural_fallback").all()
    assert "masked_baseline_prediction" not in natural
    assert synthetic["artifact_type"].eq("synthetic_fallback").all()
    assert synthetic["route_role"].eq("P_ldaps_lgb").all()
    assert synthetic.loc[0, "masked_baseline_prediction"] == pytest.approx(1_080.0)
    assert synthetic.loc[0, "prediction"] == pytest.approx(1_140.0)


def test_synthetic_fallback_closes_when_replay_baseline_is_unavailable():
    anchor, anchor_lgb, experts = _routing_inputs()
    blocks = pd.DataFrame(
        {
            "target": ["kpx_group_1"],
            "source": ["GFS"],
            "apply_start": [anchor.loc[0, "forecast_kst_dtm"]],
            "evaluation_fold_id": [anchor.loc[0, "fold_id"]],
            "block_length_hours": [1],
        }
    )

    with pytest.raises(ValueError, match="SYNTHETIC_BASELINE_UNAVAILABLE"):
        build_synthetic_fallback_rows(
            blocks,
            experts,
            pd.DataFrame(),
            {"P_anchor": anchor, "P_both_lgb": anchor_lgb},
        )

    with pytest.raises(ValueError, match="SYNTHETIC_BASELINE_UNAVAILABLE"):
        build_synthetic_fallback_rows(
            blocks,
            experts,
            anchor_lgb.drop(columns="actual"),
            {"P_anchor": anchor, "P_both_lgb": anchor_lgb},
        )
