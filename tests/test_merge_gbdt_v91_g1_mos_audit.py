from __future__ import annotations

import pandas as pd

from merge_gbdt_v91_g1_mos_audit import (
    AUDIT_CONTRAST,
    build_g1_mos_audit_rows,
    classify_g1_mos_audit,
    merge_attribution_csv_text,
    reconstruct_g1_portfolio_frame,
)


def _prediction_frame(fold_id: str, predictions: list[float]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "target": "kpx_group_1",
            "fold_id": fold_id,
            "forecast_kst_dtm": pd.date_range("2024-01-01", periods=3, freq="h"),
            "actual": [10_000.0, 12_000.0, 14_000.0],
            "prediction": predictions,
            "capacity": 21_600.0,
        }
    )


def test_build_rows_uses_exact_fold_keys_and_existing_schema() -> None:
    reference = {
        "F1": _prediction_frame("G12-F1", [8_000.0, 10_000.0, 12_000.0]),
        "F2": _prediction_frame("G12-F2", [8_000.0, 10_000.0, 12_000.0]),
        "F3": _prediction_frame("G12-F3", [8_000.0, 10_000.0, 12_000.0]),
    }
    candidate = {
        "F1": _prediction_frame("G12-F1", [10_000.0, 12_000.0, 14_000.0]),
        "F2": _prediction_frame("G12-F2", [10_000.0, 12_000.0, 14_000.0]),
        "F3": _prediction_frame("G12-F3", [10_000.0, 12_000.0, 14_000.0]),
    }

    rows = build_g1_mos_audit_rows(reference, candidate)

    assert set(rows["contrast"]) == {AUDIT_CONTRAST}
    assert set(rows["scope_type"]) == {"target_fold"}
    assert set(rows["scope_value"]) == {
        "kpx_group_1:F1",
        "kpx_group_1:F2",
        "kpx_group_1:F3",
    }
    assert (rows["official_score_delta"] > 0).all()
    assert (rows["official_ficr_delta"] > 0).all()


def test_classification_is_diagnostic_only_and_requires_both_positive_deltas() -> None:
    rows = pd.DataFrame(
        {
            "scope_value": ["kpx_group_1:F1", "kpx_group_1:F2", "kpx_group_1:F3"],
            "official_score_delta": [0.001, 0.001, -0.001],
            "official_ficr_delta": [0.002, -0.001, 0.002],
        }
    )

    decision = classify_g1_mos_audit(rows)

    assert decision["selection_eligible"] is False
    assert decision["positive_folds"] == ["F1"]
    assert decision["positive_fold_count"] == 1
    assert decision["state"] == "G1_MOS_TARGET_SCOPED_HOLD"


def test_lgb_component_is_evaluated_through_the_frozen_g1_portfolio_slot() -> None:
    context = _prediction_frame("G12-F1", [100.0, 100.0, 100.0]).rename(
        columns={"prediction": "anchor_prediction"}
    )
    context["incumbent_lgb_prediction"] = [80.0, 80.0, 80.0]
    component = _prediction_frame("G12-F1", [90.0, 110.0, 130.0])

    portfolio = reconstruct_g1_portfolio_frame(context, component)

    assert portfolio["prediction"].tolist() == [102.0, 106.0, 110.0]


def test_attribution_merge_preserves_preexisting_csv_bytes() -> None:
    original = "contrast,value\nBASE,0.1234567890123456789\n"
    rows = pd.DataFrame({"contrast": [AUDIT_CONTRAST], "value": [0.25]})

    merged = merge_attribution_csv_text(original, rows, ["contrast", "value"])

    assert merged.startswith(original)
    assert merged.count(AUDIT_CONTRAST) == 1
    assert merge_attribution_csv_text(merged, rows, ["contrast", "value"]) == merged
