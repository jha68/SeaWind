from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from evaluate_tabicl_v1 import (
    EvaluationPolicy,
    bounded_prediction,
    evaluate,
    merge_oof_sources,
)


def _source_frames() -> tuple[pd.DataFrame, list[pd.DataFrame]]:
    timestamps = pd.date_range("2023-01-01", periods=6, freq="h")
    anchor = pd.DataFrame(
        {
            "target": "kpx_group_1",
            "fold_id": ["G12-F1"] * 3 + ["G12-F2"] * 3,
            "forecast_kst_dtm": timestamps,
            "actual": [3000.0, 5000.0, 9000.0, 4000.0, 8000.0, 12000.0],
            "prediction": [2800.0, 4800.0, 8500.0, 4200.0, 7600.0, 11000.0],
        }
    )
    tabicl = anchor.loc[:, ["target", "fold_id", "forecast_kst_dtm", "actual"]].copy()
    tabicl["prediction_mean"] = [6000.0, 4700.0, 9200.0, 1000.0, 8100.0, 13000.0]
    tabicl["prediction_mean_raw"] = tabicl["prediction_mean"]
    tabicl["prediction_mean_raw"] += [0.0, 0.0, 0.0, -1001.0, 0.0, 0.0]
    tabicl["prediction_median"] = [5900.0, 4800.0, 9100.0, 1200.0, 8000.0, 12500.0]
    tabicl["prediction_median_raw"] = tabicl["prediction_median"]
    return anchor, [tabicl.iloc[:3].copy(), tabicl.iloc[3:].copy()]


def test_bounded_prediction_matches_frozen_formula() -> None:
    prediction, raw_delta, capped_delta = bounded_prediction(
        np.asarray([1000.0, 21000.0]),
        np.asarray([5000.0, 10000.0]),
        capacity=21600.0,
        blend_weight=0.30,
        cap_fraction=0.08,
    )

    assert raw_delta.tolist() == pytest.approx([4000.0, -11000.0])
    assert capped_delta.tolist() == pytest.approx([1728.0, -1728.0])
    assert prediction.tolist() == pytest.approx([1518.4, 20481.6])


def test_compact_mean_c008_is_only_promotion_decision_candidate() -> None:
    anchor, tabicl = _source_frames()
    merged = merge_oof_sources(anchor, tabicl, target="kpx_group_1")

    result = evaluate(
        merged,
        target="kpx_group_1",
        feature_role="primary_compact",
    )

    promotion = result["pooled_metrics"].query(
        "selection_role == 'promotion_decision'"
    )
    assert promotion["candidate"].tolist() == [
        "tabicl_mean_bounded_l030_c008"
    ]
    assert promotion["non_promotable_diagnostic"].tolist() == [False]
    assert set(result["fold_metrics"]["variant"]) == {
        "anchor",
        "standalone",
        "unbounded",
        "bounded_primary",
        "bounded_shadow",
    }


def test_full_feature_family_is_entirely_diagnostic() -> None:
    anchor, tabicl = _source_frames()
    result = evaluate(
        merge_oof_sources(anchor, tabicl, target="kpx_group_1"),
        target="kpx_group_1",
        feature_role="shadow_full",
    )

    candidates = result["pooled_metrics"].query("candidate != 'v3'")
    assert candidates["non_promotable_diagnostic"].all()
    assert not candidates["selection_role"].eq("promotion_decision").any()


def test_diagnostics_cover_caps_clipping_correlations_and_ficr_boundaries() -> None:
    anchor, tabicl = _source_frames()
    result = evaluate(
        merge_oof_sources(anchor, tabicl, target="kpx_group_1"),
        target="kpx_group_1",
        feature_role="primary_compact",
        policy=EvaluationPolicy(),
    )

    diagnostics = result["correction_diagnostics"]
    assert set(diagnostics["scope"]) == {"G12-F1", "G12-F2", "POOLED"}
    assert {
        "prediction_correlation_with_v3",
        "residual_correlation_with_v3",
        "primary_cap_row_fraction",
        "model_clip_mean_abs_kwh",
    }.issubset(diagnostics.columns)
    pooled_mean = diagnostics.query("scope == 'POOLED' and output_type == 'mean'").iloc[0]
    assert pooled_mean["model_clip_row_count"] == 1
    transitions = result["ficr_transitions"]
    requested = transitions.loc[transitions["is_requested_boundary_transition"]]
    assert set(requested["transition"]) == {
        "0_to_4",
        "0_to_3",
        "4_to_0",
        "3_to_0",
    }


def test_merge_rejects_actual_mismatch_and_unclipped_prediction() -> None:
    anchor, tabicl = _source_frames()
    mismatch = [frame.copy() for frame in tabicl]
    mismatch[0].loc[mismatch[0].index[0], "actual"] += 1.0
    with pytest.raises(ValueError, match="actual labels differ"):
        merge_oof_sources(anchor, mismatch, target="kpx_group_1")

    unclipped = [frame.copy() for frame in tabicl]
    unclipped[0].loc[unclipped[0].index[0], "prediction_mean"] = 22000.0
    with pytest.raises(ValueError, match="not capacity-clipped"):
        merge_oof_sources(anchor, unclipped, target="kpx_group_1")
