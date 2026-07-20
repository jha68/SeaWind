from __future__ import annotations

from itertools import product
import json
from pathlib import Path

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


def _replay_parity(anchor_lgb: pd.DataFrame) -> pd.DataFrame:
    replay_prediction = anchor_lgb["prediction"].to_numpy(dtype=float) + 5e-10
    return pd.DataFrame(
        {
            **{
                column: anchor_lgb[column].to_numpy()
                for column in OOF_KEYS
            },
            "actual": anchor_lgb["actual"].to_numpy(dtype=float),
            "anchor_prediction": anchor_lgb["prediction"].to_numpy(dtype=float),
            "replay_prediction": replay_prediction,
            "prediction_delta_kwh": (
                replay_prediction
                - anchor_lgb["prediction"].to_numpy(dtype=float)
            ),
            "atol_kwh": 1e-9,
            "parity_status": "PASS",
        }
    )


def _anchors_with_parity(
    anchor: pd.DataFrame, anchor_lgb: pd.DataFrame
) -> dict[str, pd.DataFrame]:
    return {
        "P_anchor": anchor,
        "P_both_lgb": anchor_lgb,
        "P_both_lgb_replay_parity": _replay_parity(anchor_lgb),
    }


def _mask_block(
    anchor_row,
    source: str = "GFS",
    *,
    prototype_fold_id: str = "pre_oof",
) -> dict[str, object]:
    return {
        "target": anchor_row.target,
        "source": source,
        "prototype_fold_id": prototype_fold_id,
        "block_start": pd.Timestamp("2023-01-01"),
        "block_end": pd.Timestamp("2023-01-01"),
        "block_length_hours": 1,
        "grid_pattern": (("g0",),),
        "apply_start": anchor_row.forecast_kst_dtm,
        "evaluation_fold_id": anchor_row.fold_id,
    }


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

    with pytest.raises(ValueError, match="OOF keys"):
        build_natural_fallback_rows(
            _availability(anchor),
            experts,
            {"P_anchor": anchor, "P_both_lgb": anchor_lgb},
        )


def test_selected_expert_rejects_extra_oof_keys_instead_of_discarding_them():
    anchor, anchor_lgb, experts = _routing_inputs()
    extra = experts["P_gfs_lgb"].iloc[[1]].copy()
    extra["forecast_kst_dtm"] = extra["forecast_kst_dtm"] + pd.Timedelta(days=1)
    experts["P_gfs_lgb"] = pd.concat(
        [experts["P_gfs_lgb"], extra], ignore_index=True
    )

    with pytest.raises(ValueError, match="OOF keys"):
        build_natural_fallback_rows(
            _availability(anchor),
            experts,
            {"P_anchor": anchor, "P_both_lgb": anchor_lgb},
        )


def test_natural_missingness_rejects_mixed_unknown_sources_before_pivot():
    anchor, anchor_lgb, experts = _routing_inputs()
    availability = _availability(anchor)
    bogus = availability.iloc[[0]].assign(
        source="BOGUS",
        source_state="unknown",
        external_fallback_usable="not-a-boolean",
    )

    with pytest.raises(ValueError, match="unknown source"):
        build_natural_fallback_rows(
            pd.concat([availability, bogus], ignore_index=True),
            experts,
            {"P_anchor": anchor, "P_both_lgb": anchor_lgb},
        )


def test_natural_missingness_rejects_bool_like_integer_fallback_flags():
    anchor, anchor_lgb, experts = _routing_inputs()
    availability = _availability(anchor)
    availability["external_fallback_usable"] = availability[
        "external_fallback_usable"
    ].astype(object)
    availability.loc[
        availability["source"].eq("GFS")
        & availability["target"].eq("kpx_group_1"),
        "external_fallback_usable",
    ] = 1

    with pytest.raises(TypeError, match="boolean"):
        build_natural_fallback_rows(
            availability,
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
    replay = anchor_lgb.assign(prediction=500.0, masked_source="GFS")
    blocks = pd.DataFrame([_mask_block(row) for row in anchor.itertuples(index=False)])

    synthetic = build_synthetic_fallback_rows(
        blocks,
        experts,
        replay,
        _anchors_with_parity(anchor, anchor_lgb),
    )

    assert natural["artifact_type"].eq("natural_fallback").all()
    assert "masked_baseline_prediction" not in natural
    assert synthetic["artifact_type"].eq("synthetic_fallback").all()
    assert synthetic["route_role"].eq("P_ldaps_lgb").all()
    assert synthetic.loc[0, "masked_baseline_prediction"] == pytest.approx(1_080.0)
    assert synthetic.loc[0, "prediction"] == pytest.approx(1_140.0)
    assert synthetic.loc[0, "prototype_fold_id"] == "pre_oof"
    assert synthetic.loc[0, "block_start"] == pd.Timestamp("2023-01-01")
    assert synthetic.loc[0, "block_end"] == pd.Timestamp("2023-01-01")
    assert synthetic.loc[0, "block_length_hours"] == 1
    assert synthetic.loc[0, "grid_pattern"] == (("g0",),)
    assert synthetic.loc[0, "evaluation_fold_id"] == "G12-F1"


def test_synthetic_fallback_rejects_incomplete_task6_bundle_scope():
    anchor, anchor_lgb, experts = _routing_inputs()
    blocks = pd.DataFrame(
        [_mask_block(anchor.itertuples(index=False).__next__())]
    )
    replay = anchor_lgb.assign(masked_source="GFS")

    with pytest.raises(ValueError, match="SYNTHETIC_BASELINE_UNAVAILABLE"):
        build_synthetic_fallback_rows(
            blocks,
            experts,
            replay,
            _anchors_with_parity(anchor, anchor_lgb),
        )


def test_synthetic_fallback_rejects_forbidden_unselected_expert_roles():
    anchor, anchor_lgb, experts = _routing_inputs()
    experts["P_anchor"] = anchor.copy()
    blocks = pd.DataFrame([_mask_block(row) for row in anchor.itertuples(index=False)])
    replay = anchor_lgb.assign(masked_source="GFS")

    with pytest.raises(ValueError, match="standalone LGB roles"):
        build_synthetic_fallback_rows(
            blocks,
            experts,
            replay,
            _anchors_with_parity(anchor, anchor_lgb),
        )


def test_synthetic_fallback_requires_one_masked_source_per_payload():
    anchor, anchor_lgb, experts = _routing_inputs()
    blocks = pd.DataFrame(
        [
            _mask_block(anchor.iloc[[0]].itertuples(index=False).__next__(), "GFS"),
            _mask_block(
                anchor.iloc[[1]].itertuples(index=False).__next__(), "LDAPS"
            ),
        ]
    )
    replay = anchor_lgb.assign(masked_source=["GFS", "LDAPS", "GFS"])

    with pytest.raises(ValueError, match="exactly one masked source"):
        build_synthetic_fallback_rows(
            blocks,
            experts,
            replay,
            _anchors_with_parity(anchor, anchor_lgb),
        )


def test_synthetic_fallback_requires_task6_replay_parity_evidence():
    anchor, anchor_lgb, experts = _routing_inputs()
    blocks = pd.DataFrame(
        [_mask_block(anchor.iloc[[0]].itertuples(index=False).__next__())]
    )
    replay = anchor_lgb.assign(masked_source="GFS")

    with pytest.raises(ValueError, match="SYNTHETIC_BASELINE_UNAVAILABLE"):
        build_synthetic_fallback_rows(
            blocks,
            experts,
            replay,
            {"P_anchor": anchor, "P_both_lgb": anchor_lgb},
        )


@pytest.mark.parametrize(
    "mutator",
    [
        lambda frame: frame.assign(parity_status="FAIL"),
        lambda frame: frame.assign(replay_prediction=frame["replay_prediction"] + 1.0),
        lambda frame: frame.assign(prediction_delta_kwh=0.0),
        lambda frame: frame.assign(atol_kwh=1e-6),
        lambda frame: frame.iloc[:-1],
    ],
)
def test_synthetic_fallback_rejects_unauthenticated_task6_parity(mutator):
    anchor, anchor_lgb, experts = _routing_inputs()
    blocks = pd.DataFrame(
        [_mask_block(anchor.iloc[[0]].itertuples(index=False).__next__())]
    )
    replay = anchor_lgb.assign(masked_source="GFS")
    anchors = _anchors_with_parity(anchor, anchor_lgb)
    anchors["P_both_lgb_replay_parity"] = mutator(
        anchors["P_both_lgb_replay_parity"].copy()
    )

    with pytest.raises(ValueError, match="SYNTHETIC_BASELINE_UNAVAILABLE"):
        build_synthetic_fallback_rows(blocks, experts, replay, anchors)


def test_synthetic_fallback_closes_when_replay_baseline_is_unavailable():
    anchor, anchor_lgb, experts = _routing_inputs()
    blocks = pd.DataFrame(
        [_mask_block(anchor.iloc[[0]].itertuples(index=False).__next__())]
    )

    with pytest.raises(ValueError, match="SYNTHETIC_BASELINE_UNAVAILABLE"):
        build_synthetic_fallback_rows(
            blocks,
            experts,
            pd.DataFrame(),
            _anchors_with_parity(anchor, anchor_lgb),
        )

    with pytest.raises(ValueError, match="SYNTHETIC_BASELINE_UNAVAILABLE"):
        build_synthetic_fallback_rows(
            blocks,
            experts,
            anchor_lgb.drop(columns="actual"),
            _anchors_with_parity(anchor, anchor_lgb),
        )


def _arbitration_contract(*, dispersion_ceiling_mps: float = 10.0):
    return {
        "version": "gbdt_v7_source_quality_contract_v1",
        "consensus": {
            "minimum_independent_family_votes": 2,
            "excluded_primary_vote_families": [
                "NOAA_GFS_FAMILY",
                "KMA_FAMILY",
            ],
            "canonical_height": "10m_uv",
            "family_uv_dispersion_ceiling_mps": dispersion_ceiling_mps,
        },
        "independence_families": {
            "NOAA_GFS_FAMILY": ["gfs", "gefs"],
            "KMA_FAMILY": ["ldaps", "kma_safe"],
            "ECMWF_FAMILY": ["ecmwf_det", "ecmwf_enfo", "ecmwf_thermo"],
            "DWD_ICON_FAMILY": ["icon"],
        },
    }


def _external_rows() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "target": ["kpx_group_1"] * 6,
            "fold_id": ["G12-F2"] * 6,
            "forecast_kst_dtm": [pd.Timestamp("2024-01-02")] * 6,
            "source_id": [
                "ecmwf_det",
                "ecmwf_enfo",
                "ecmwf_thermo",
                "icon",
                "gefs",
                "kma_safe",
            ],
            "provider": ["ECMWF", "ECMWF", "ECMWF", "DWD", "NOAA", "KMA"],
            "independence_family": [
                "ECMWF_FAMILY",
                "ECMWF_FAMILY",
                "ECMWF_FAMILY",
                "DWD_ICON_FAMILY",
                "NOAA_GFS_FAMILY",
                "KMA_FAMILY",
            ],
            "canonical_height": ["10m_uv"] * 6,
            "eligible_for_consensus": [True] * 6,
            "u10": [2.0, 4.0, 100.0, 8.0, -500.0, 500.0],
            "v10": [1.0, 3.0, 5.0, 7.0, -500.0, 500.0],
            "u100": [9_999.0] * 6,
            "v100": [-9_999.0] * 6,
        }
    )


def _stage_contract() -> dict[str, object]:
    return {
        "evaluation_fold": "F2",
        "fit_folds": ["F1"],
        "targets": {
            target: {
                "scale_uv": 1.0,
                "scale_speed": 0.5,
                "scale_dispersion": 0.5,
                "high_gap_q90": 3.0,
            }
            for target in CAPACITY_KWH
        },
    }


def _arbitration_rows(anchor: pd.DataFrame) -> pd.DataFrame:
    result = anchor.loc[:, OOF_KEYS].copy()
    result["ldaps_state"] = "usable"
    result["gfs_state"] = "usable"
    result["high_gap_trigger"] = True
    result["independent_family_vote_count"] = 2
    result["consensus_state"] = "READY"
    result["d_ldaps"] = 0.0
    result["d_gfs"] = 10.0
    return result


def _catalog_option(
    policy_family: str = "SOURCE_ONLY_ARBITRATION",
) -> dict[str, object]:
    if policy_family == "FIXED_EXTERNAL_BLEND_CONTROL":
        return {"policy_family": policy_family, "alpha": 0.10}
    if policy_family == "NEAREST_SOURCE_HARD_SWITCH":
        return {"policy_family": policy_family}
    return {
        "policy_family": policy_family,
        "temperature": 1.0,
        "intervention_fraction": 1.0,
    }


def test_external_consensus_medians_products_within_family_then_families():
    consensus = router.external_family_consensus(
        _external_rows(), _arbitration_contract()
    )

    assert len(consensus) == 1
    row = consensus.iloc[0]
    assert row["independent_family_vote_count"] == 2
    assert row["consensus_state"] == "READY"
    assert row["consensus_u10"] == pytest.approx(6.0)
    assert row["consensus_v10"] == pytest.approx(5.0)
    assert row["family_votes"] == "DWD_ICON_FAMILY|ECMWF_FAMILY"


def test_external_consensus_uses_only_canonical_10m_uv_and_excludes_primary_families():
    rows = _external_rows()
    expected = router.external_family_consensus(
        rows, _arbitration_contract()
    )
    poisoned = rows.assign(u100=-1e12, v100=1e12)

    actual = router.external_family_consensus(
        poisoned, _arbitration_contract()
    )

    pd.testing.assert_frame_equal(actual, expected)
    assert actual.loc[0, "consensus_u10"] != pytest.approx(-500.0)
    assert actual.loc[0, "consensus_v10"] != pytest.approx(500.0)


def test_external_consensus_deduplicates_same_family_and_closes_below_two_votes():
    rows = _external_rows().loc[
        lambda frame: frame["independence_family"].ne("DWD_ICON_FAMILY")
    ]

    consensus = router.external_family_consensus(
        rows, _arbitration_contract()
    )

    assert consensus.loc[0, "independent_family_vote_count"] == 1
    assert (
        consensus.loc[0, "consensus_state"]
        == "INDEPENDENT_CONSENSUS_UNAVAILABLE"
    )
    assert pd.isna(consensus.loc[0, "consensus_u10"])
    assert pd.isna(consensus.loc[0, "consensus_v10"])


def test_external_consensus_marks_excess_family_dispersion_low_confidence():
    consensus = router.external_family_consensus(
        _external_rows(), _arbitration_contract(dispersion_ceiling_mps=1.0)
    )

    assert consensus.loc[0, "independent_family_vote_count"] == 2
    assert consensus.loc[0, "consensus_state"] == "LOW_CONFIDENCE"
    assert consensus.loc[0, "family_uv_dispersion_mps"] > 1.0


def test_external_consensus_honors_frozen_phase0_unavailable_state_without_ceiling():
    contract = _arbitration_contract()
    contract["consensus"].pop("family_uv_dispersion_ceiling_mps")
    contract["external_consensus"] = {
        "kpx_group_1": {
            "independent_family_vote_count": 1,
            "state": "INDEPENDENT_CONSENSUS_UNAVAILABLE",
        }
    }

    consensus = router.external_family_consensus(_external_rows(), contract)

    assert consensus.loc[0, "independent_family_vote_count"] == 1
    assert (
        consensus.loc[0, "consensus_state"]
        == "INDEPENDENT_CONSENSUS_UNAVAILABLE"
    )
    assert pd.isna(consensus.loc[0, "consensus_u10"])


def test_external_consensus_missing_frozen_dispersion_ceiling_fails_closed():
    contract = _arbitration_contract()
    contract["consensus"].pop("family_uv_dispersion_ceiling_mps")

    consensus = router.external_family_consensus(_external_rows(), contract)

    assert consensus.loc[0, "independent_family_vote_count"] == 2
    assert consensus.loc[0, "consensus_state"] == "LOW_CONFIDENCE"


@pytest.mark.parametrize(
    "mutator, message",
    [
        (
            lambda rows: rows.assign(canonical_height="100m_uv"),
            "canonical 10m U/V",
        ),
        (
            lambda rows: rows.assign(actual=0.0),
            "teacher-blind",
        ),
        (
            lambda rows: pd.concat([rows, rows.iloc[[0]].assign(u10=9.0)]),
            "conflicting duplicate",
        ),
        (
            lambda rows: rows.assign(
                independence_family=lambda frame: frame[
                    "independence_family"
                ].mask(frame["source_id"].eq("icon"), "ECMWF_FAMILY")
            ),
            "independence_family",
        ),
    ],
)
def test_external_consensus_rejects_malformed_or_teacher_bearing_rows(
    mutator, message
):
    with pytest.raises(ValueError, match=message):
        router.external_family_consensus(
            mutator(_external_rows()), _arbitration_contract()
        )


def test_source_distance_reuses_frozen_10m_physical_components():
    consensus = pd.DataFrame(
        {
            "target": ["kpx_group_1"],
            "fold_id": ["G12-F2"],
            "forecast_kst_dtm": [pd.Timestamp("2024-01-02")],
            "consensus_u10": [6.0],
            "consensus_v10": [0.0],
            "consensus_spatial_sd_ws10": [np.nan],
            "independent_family_vote_count": [2],
            "consensus_state": ["READY"],
        }
    )
    sources = pd.DataFrame(
        {
            "target": ["kpx_group_1", "kpx_group_1"],
            "fold_id": ["G12-F2", "G12-F2"],
            "forecast_kst_dtm": [pd.Timestamp("2024-01-02")] * 2,
            "source": ["LDAPS", "GFS"],
            "u10": [5.0, 0.0],
            "v10": [0.0, 0.0],
            "spatial_sd_ws10": [0.2, 0.4],
            "u100": [-1e9, 1e9],
            "v100": [1e9, -1e9],
        }
    )

    distances = router.source_distance_to_consensus(
        sources, consensus, _stage_contract()
    )

    assert distances.loc[0, "d_ldaps"] < distances.loc[0, "d_gfs"]
    assert distances.loc[0, "ldaps_active_weight_sum"] == pytest.approx(0.85)
    assert distances.loc[0, "gfs_active_weight_sum"] == pytest.approx(0.85)
    assert bool(distances.loc[0, "ldaps_direction_on"]) is True


@pytest.mark.parametrize("temperature", [0.5, 1.0, 2.0])
def test_softmax_source_support_is_nonnegative_and_sums_to_one(temperature):
    support_ldaps, support_gfs = router.softmax_source_support(
        0.25, 2.0, temperature
    )

    assert support_ldaps > support_gfs >= 0.0
    assert support_ldaps + support_gfs == pytest.approx(1.0)


@pytest.mark.parametrize(
    "distances",
    [(-1.0, 1.0, 1.0), (1.0, np.nan, 1.0), (1.0, 2.0, 0.0), (1, 2, True)],
)
def test_softmax_source_support_rejects_invalid_distances_or_temperature(distances):
    with pytest.raises((TypeError, ValueError), match="distance|temperature"):
        router.softmax_source_support(*distances)


def test_arbitrated_lgb_prediction_blends_only_same_unit_components():
    index = pd.Index([4, 5])
    predictions = {
        "P_both_lgb": pd.Series([10.0, 20.0], index=index),
        "P_ldaps_lgb": pd.Series([20.0, 40.0], index=index),
        "P_gfs_lgb": pd.Series([0.0, 10.0], index=index),
    }

    result = router.arbitrated_lgb_prediction(
        "SOURCE_ONLY_ARBITRATION",
        predictions,
        (0.75, 0.25),
        0.80,
    )

    pd.testing.assert_series_equal(
        result,
        pd.Series([14.0, 30.0], index=index, name="prediction"),
        check_exact=False,
        atol=1e-12,
        rtol=0.0,
    )


def test_apply_arbitration_enforces_r_ceiling_and_full_anchor_retention():
    anchor, anchor_lgb, experts = _routing_inputs()

    result = router.apply_arbitration(
        _arbitration_rows(anchor),
        _catalog_option(),
        {"P_anchor": anchor, "P_both_lgb": anchor_lgb},
        experts,
    )

    assert result["intervention_fraction"].tolist() == [1.0, 0.8, 1.0]
    component_weights = result.filter(regex=r"^lgb_component_weight_")
    assert component_weights.ge(0.0).all().all()
    np.testing.assert_allclose(component_weights.sum(axis=1), 1.0)
    assert result["full_anchor_retention_weight"].tolist() == pytest.approx(
        [0.80, 0.60, 0.95]
    )
    effective_weights = result.filter(regex=r"^full_effective_weight_")
    assert effective_weights.ge(0.0).all().all()
    np.testing.assert_allclose(
        result["full_anchor_retention_weight"] + effective_weights.sum(axis=1),
        1.0,
    )
    assert (
        result["prediction_delta_kwh"].abs()
        <= 0.03 * result["capacity"] + 8 * np.finfo(float).eps
    ).all()


def test_apply_arbitration_reports_post_cap_effective_weights():
    anchor, anchor_lgb, experts = _routing_inputs()
    experts["P_ldaps_lgb"] = experts["P_ldaps_lgb"].assign(prediction=100_000.0)
    experts["P_gfs_lgb"] = experts["P_gfs_lgb"].assign(prediction=100_000.0)

    result = router.apply_arbitration(
        _arbitration_rows(anchor),
        _catalog_option(),
        {"P_anchor": anchor, "P_both_lgb": anchor_lgb},
        experts,
    )

    assert result["final_intervention_scale"].between(0.0, 1.0).all()
    assert result["final_intervention_scale"].lt(1.0).all()
    nominal_expert = result.filter(regex=r"^nominal_full_effective_weight_").sum(
        axis=1
    )
    final_expert = result.filter(regex=r"^full_effective_weight_").sum(axis=1)
    assert final_expert.lt(nominal_expert).all()
    assert (
        result["full_anchor_retention_weight"]
        > result["nominal_full_anchor_retention_weight"]
    ).all()
    np.testing.assert_allclose(
        result["full_anchor_retention_weight"] + final_expert,
        1.0,
        rtol=0.0,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        result["prediction_delta_kwh"],
        result["uncapped_prediction_delta_kwh"]
        * result["final_intervention_scale"],
        rtol=0.0,
        atol=1e-9,
    )


def test_apply_arbitration_final_weights_include_capacity_boundary_clipping():
    anchor, anchor_lgb, experts = _routing_inputs()
    anchor.loc[anchor["target"].eq("kpx_group_2"), "prediction"] = (
        CAPACITY_KWH["kpx_group_2"] - 1.0
    )
    anchor.loc[anchor["target"].eq("kpx_group_3"), "prediction"] = 1.0
    for role in ("P_ldaps_lgb", "P_gfs_lgb"):
        experts[role].loc[
            experts[role]["target"].eq("kpx_group_2"), "prediction"
        ] = 100_000.0
        experts[role].loc[
            experts[role]["target"].eq("kpx_group_3"), "prediction"
        ] = -100_000.0

    result = router.apply_arbitration(
        _arbitration_rows(anchor),
        _catalog_option(),
        {"P_anchor": anchor, "P_both_lgb": anchor_lgb},
        experts,
    ).set_index("target")

    assert result.loc["kpx_group_2", "prediction_delta_kwh"] == pytest.approx(1.0)
    assert result.loc["kpx_group_3", "prediction_delta_kwh"] == pytest.approx(-1.0)
    assert abs(result.loc["kpx_group_2", "uncapped_prediction_delta_kwh"]) > 10_000
    assert abs(result.loc["kpx_group_3", "uncapped_prediction_delta_kwh"]) > 1_000
    assert result.loc["kpx_group_2", "final_intervention_scale"] < 0.001
    assert result.loc["kpx_group_3", "final_intervention_scale"] < 0.001


@pytest.mark.parametrize(
    "policy_family, weighted_roles, zero_roles",
    [
        (
            "EXTERNAL_ASSISTED_ARBITRATION",
            ("P_ldaps_ext_lgb", "P_gfs_ext_lgb"),
            ("P_ext_only_lgb",),
        ),
        (
            "FIXED_EXTERNAL_BLEND_CONTROL",
            ("P_ext_only_lgb",),
            (
                "P_ldaps_lgb",
                "P_gfs_lgb",
                "P_ldaps_ext_lgb",
                "P_gfs_ext_lgb",
            ),
        ),
    ],
)
def test_policy_families_do_not_double_count_external_or_source_experts(
    policy_family, weighted_roles, zero_roles
):
    anchor, anchor_lgb, experts = _routing_inputs()

    result = router.apply_arbitration(
        _arbitration_rows(anchor),
        _catalog_option(policy_family),
        {"P_anchor": anchor, "P_both_lgb": anchor_lgb},
        experts,
    )

    for role in weighted_roles:
        assert result[f"lgb_component_weight_{role}"].gt(0.0).all()
    for role in zero_roles:
        assert result[f"lgb_component_weight_{role}"].eq(0.0).all()
    if policy_family == "EXTERNAL_ASSISTED_ARBITRATION":
        assert result["direct_ext_only_weight"].eq(0.0).all()
    if policy_family == "FIXED_EXTERNAL_BLEND_CONTROL":
        assert result["support_ldaps"].eq(0.5).all()
        assert result["support_gfs"].eq(0.5).all()


def test_hard_switch_is_never_promotion_or_submission_eligible():
    catalog = json.loads(
        Path("configs/gbdt_v7_routing_catalog.json").read_text(encoding="utf-8")
    )
    assert catalog["policy_families"]["NEAREST_SOURCE_HARD_SWITCH"] == {
        "promotion_eligible": False,
        "submission_eligible": False,
    }
    anchor, anchor_lgb, experts = _routing_inputs()

    result = router.apply_arbitration(
        _arbitration_rows(anchor),
        _catalog_option("NEAREST_SOURCE_HARD_SWITCH"),
        {"P_anchor": anchor, "P_both_lgb": anchor_lgb},
        experts,
    )

    assert result["promotion_eligible"].eq(False).all()
    assert result["submission_eligible"].eq(False).all()


def test_unavailable_low_confidence_and_gap_small_rows_are_exact_noops():
    anchor, anchor_lgb, experts = _routing_inputs()
    rows = _arbitration_rows(anchor)
    rows.loc[0, "independent_family_vote_count"] = 1
    rows.loc[0, "consensus_state"] = "INDEPENDENT_CONSENSUS_UNAVAILABLE"
    rows.loc[0, ["d_ldaps", "d_gfs"]] = np.nan
    rows.loc[1, "consensus_state"] = "LOW_CONFIDENCE"
    rows.loc[1, ["d_ldaps", "d_gfs"]] = np.nan
    rows.loc[2, "high_gap_trigger"] = False

    result = router.apply_arbitration(
        rows,
        _catalog_option(),
        {"P_anchor": anchor, "P_both_lgb": anchor_lgb},
        experts,
    )

    assert result["arbitration_applied"].eq(False).all()
    assert result["no_op_reason"].tolist() == [
        "INDEPENDENT_CONSENSUS_UNAVAILABLE",
        "LOW_CONFIDENCE",
        "GAP_SMALL",
    ]
    assert result["routed_lgb_prediction"].equals(anchor_lgb["prediction"])
    assert result["prediction"].equals(anchor["prediction"])
    assert result["lgb_component_weight_P_both_lgb"].eq(1.0).all()
    assert result["full_anchor_retention_weight"].eq(1.0).all()


def test_all_unavailable_arbitration_is_noop_without_unused_expert_artifacts():
    anchor, anchor_lgb, _ = _routing_inputs()
    rows = _arbitration_rows(anchor)
    rows["independent_family_vote_count"] = 1
    rows["consensus_state"] = "INDEPENDENT_CONSENSUS_UNAVAILABLE"
    rows[["d_ldaps", "d_gfs"]] = np.nan

    result = router.apply_arbitration(
        rows,
        _catalog_option(),
        {"P_anchor": anchor, "P_both_lgb": anchor_lgb},
        {},
    )

    assert result["arbitration_applied"].eq(False).all()
    assert result["prediction"].equals(anchor["prediction"])
    assert result["routed_lgb_prediction"].equals(anchor_lgb["prediction"])


def test_arbitration_decisions_reject_actual_residual_and_teacher_columns():
    anchor, anchor_lgb, experts = _routing_inputs()
    rows = _arbitration_rows(anchor).assign(actual=0.0)

    with pytest.raises(ValueError, match="teacher-blind"):
        router.apply_arbitration(
            rows,
            _catalog_option(),
            {"P_anchor": anchor, "P_both_lgb": anchor_lgb},
            experts,
        )


@pytest.mark.parametrize(
    "mutator, message",
    [
        (lambda option: {**option, "temperature": 0.75}, "temperature"),
        (lambda option: {**option, "intervention_fraction": 0.9}, "intervention"),
        (lambda option: {**option, "winner": "LDAPS"}, "catalog option"),
        (
            lambda option: {**option, "policy_family": "LEARNED_WINNER"},
            "policy_family",
        ),
    ],
)
def test_apply_arbitration_rejects_malformed_catalog_options(mutator, message):
    anchor, anchor_lgb, experts = _routing_inputs()

    with pytest.raises(ValueError, match=message):
        router.apply_arbitration(
            _arbitration_rows(anchor),
            mutator(_catalog_option()),
            {"P_anchor": anchor, "P_both_lgb": anchor_lgb},
            experts,
        )


def test_apply_arbitration_rejects_unknown_expert_roles_and_misaligned_keys():
    anchor, anchor_lgb, experts = _routing_inputs()
    experts["P_anchor"] = anchor
    with pytest.raises(ValueError, match="standalone LGB roles"):
        router.apply_arbitration(
            _arbitration_rows(anchor),
            _catalog_option(),
            {"P_anchor": anchor, "P_both_lgb": anchor_lgb},
            experts,
        )

    experts.pop("P_anchor")
    with pytest.raises(ValueError, match="OOF keys"):
        router.apply_arbitration(
            _arbitration_rows(anchor).iloc[:-1],
            _catalog_option(),
            {"P_anchor": anchor, "P_both_lgb": anchor_lgb},
            experts,
        )
