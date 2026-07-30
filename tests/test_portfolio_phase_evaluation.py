from __future__ import annotations

from types import SimpleNamespace

import pandas as pd

from seawind_portfolio.phase_evaluation import evaluate_phase_f1


def test_f1_evaluation_compares_discovery_to_frozen_parent() -> None:
    timestamps = pd.date_range(
        "2023-01-01 01:00",
        periods=48,
        freq="h",
        tz="Asia/Seoul",
    )
    prediction = pd.DataFrame(
        {
            "protocol_id": "nested",
            "target": "kpx_group_1",
            "fold_id": "G12-F1",
            "forecast_kst_dtm": timestamps,
            "anchor_prediction": 50.0,
            "phase_mix_prediction": [50.0] * 24 + [52.0] * 24,
            "phase_weight": 0.5,
            "effective_correction": [0.0] * 24 + [1.0] * 24,
            "preclip_prediction": [50.0] * 24 + [51.0] * 24,
            "final_prediction": [50.0] * 24 + [51.0] * 24,
            "clipping_delta": 0.0,
        }
    )
    context = prediction.loc[
        :,
        ["protocol_id", "target", "fold_id", "forecast_kst_dtm"],
    ].assign(capacity=100.0)
    labels = context.drop(columns="capacity").assign(
        actual=[50.0] * 24 + [51.0] * 24,
        is_official=True,
    )
    diagnostics = pd.DataFrame(
        {
            "protocol_id": ["nested", "nested"],
            "target": ["kpx_group_1", "kpx_group_1"],
            "fold_id": ["G12-F1", "G12-F1"],
            "operational_day_id": ["2023-01-01", "2023-01-02"],
            "stage_id": ["F1_SCREEN", "F1_DISCOVERY"],
        }
    )
    calibration = SimpleNamespace(
        numeric_score_tolerance=1e-12,
        minimum_material_gain=0.0001,
    )

    report, transitions, volume = evaluate_phase_f1(
        prediction,
        context,
        labels,
        diagnostics,
        calibration,
    )

    assert report["stages"]["F1_SCREEN"]["total_delta"] == 0.0
    assert report["stages"]["F1_DISCOVERY"]["total_delta"] > 0.0
    assert report["target_scope_selection"]["target_scope"] == [
        "kpx_group_1"
    ]
    assert transitions["row_count"].sum() == 24
    assert volume["target"].tolist() == ["kpx_group_1"]
