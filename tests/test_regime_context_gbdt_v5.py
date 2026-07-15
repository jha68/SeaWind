from __future__ import annotations

import pandas as pd
import pytest

from regime_context_gbdt_v5 import (
    align_cross_target_predictions,
    assert_oof_test_schema_parity,
    build_inference_context,
    build_teacher_context,
    validate_inference_columns,
)


@pytest.mark.parametrize(
    "column",
    [
        "actual",
        "Actual_CF",
        "residual",
        "signed_error_rate",
        "absolute_error_rate",
        "ficr_class",
        "boundary_band",
        "shared_hard_state",
        "event_label",
        "scada_wind",
        "scadaHighWind",
    ],
)
def test_inference_validation_rejects_teacher_only_aliases(column: str) -> None:
    with pytest.raises(ValueError, match="teacher-only"):
        validate_inference_columns(["gfs_wind_speed", column])


def test_inference_validation_allows_frozen_feature_families() -> None:
    validate_inference_columns(
        [
            "gfs_wind_speed",
            "ldaps_wind_speed",
            "wind_direction_sin",
            "wind_spread",
            "wind_ramp_3h",
            "hour",
            "month",
            "base_prediction",
            "family_disagreement",
            "stopped_probability",
            "pred_cf_g1",
            "pred_cf_g2",
            "pred_cf_g1_minus_g2",
            "cat_g1_minus_g2",
        ]
    )


def test_teacher_and_inference_contexts_are_separated() -> None:
    source = pd.DataFrame(
        {
            "forecast_kst_dtm": pd.to_datetime(["2024-01-01", "2024-01-02"]),
            "target": ["kpx_group_1", "kpx_group_1"],
            "actual": [10_000.0, 11_000.0],
            "prediction": [10_500.0, 10_800.0],
            "gfs_wind_speed": [8.0, 9.0],
            "ldaps_wind_speed": [7.0, 8.5],
            "scada_wind": [7.5, 8.8],
        }
    )
    base = source[["forecast_kst_dtm", "target", "prediction"]].rename(
        columns={"prediction": "base_prediction"}
    )
    teacher = build_teacher_context(source)
    inference = build_inference_context(source, base)
    assert {"actual", "residual", "signed_error_rate", "scada_wind"}.issubset(teacher.columns)
    assert not {"actual", "residual", "signed_error_rate", "scada_wind"}.intersection(inference.columns)
    validate_inference_columns(inference.columns)


def test_cross_target_alignment_builds_capacity_normalized_spreads() -> None:
    predictions = pd.DataFrame(
        {
            "forecast_kst_dtm": pd.to_datetime(["2024-01-01"] * 6),
            "family": ["cat", "cat", "cat", "lgb", "lgb", "lgb"],
            "target": ["kpx_group_1", "kpx_group_2", "kpx_group_3"] * 2,
            "prediction": [10_800.0, 8_640.0, 10_500.0, 11_000.0, 9_000.0, 10_000.0],
        }
    )
    aligned = align_cross_target_predictions(predictions)
    assert len(aligned) == 1
    assert aligned.loc[0, "pred_cf_g1"] == pytest.approx((0.5 + 11_000 / 21_600) / 2)
    assert aligned.loc[0, "pred_cf_g2"] == pytest.approx((0.4 + 9_000 / 21_600) / 2)
    assert aligned.loc[0, "pred_cf_g1_minus_g2"] == pytest.approx(
        aligned.loc[0, "pred_cf_g1"] - aligned.loc[0, "pred_cf_g2"]
    )
    assert "cat_g1_minus_g2" in aligned
    assert "lgb_g1_minus_g2" in aligned


def test_oof_test_schema_parity_requires_same_feature_order_and_dtype_family() -> None:
    oof = pd.DataFrame({"gfs_wind_speed": [1.0], "hour": [1]})
    test = pd.DataFrame({"gfs_wind_speed": [2.0], "hour": [2]})
    assert_oof_test_schema_parity(oof, test)
    with pytest.raises(ValueError, match="schema"):
        assert_oof_test_schema_parity(oof, test[["hour", "gfs_wind_speed"]])
