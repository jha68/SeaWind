from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd

from seawind_portfolio.tabm_base_evaluation import (
    compose_tabm_base_policy,
    evaluate_tabm_confirmation,
    evaluate_tabm_f1,
)


def _fixture() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    timestamps = pd.date_range(
        "2023-01-01 01:00",
        periods=72,
        freq="h",
        tz="Asia/Seoul",
    )
    parent_parts = []
    context_parts = []
    label_parts = []
    for target, fold_id, capacity in (
        ("kpx_group_1", "G12-F1", 100.0),
        ("kpx_group_2", "G12-F1", 120.0),
    ):
        actual = np.full(len(timestamps), capacity * 0.50)
        parent_value = actual - (2.0 if target == "kpx_group_1" else 1.0)
        parent_parts.append(
            pd.DataFrame(
                {
                    "protocol_id": "nested",
                    "target": target,
                    "fold_id": fold_id,
                    "forecast_kst_dtm": timestamps,
                    "prediction": parent_value,
                }
            )
        )
        context_parts.append(
            pd.DataFrame(
                {
                    "protocol_id": "nested",
                    "target": target,
                    "fold_id": fold_id,
                    "forecast_kst_dtm": timestamps,
                    "capacity": capacity,
                }
            )
        )
        label_parts.append(
            pd.DataFrame(
                {
                    "protocol_id": "nested",
                    "target": target,
                    "fold_id": fold_id,
                    "forecast_kst_dtm": timestamps,
                    "actual": actual,
                    "is_official": True,
                }
            )
        )
    tabm = pd.DataFrame(
        {
            "protocol_id": "NESTED",
            "target": "kpx_group_1",
            "fold_id": "G12-F1",
            "forecast_kst_dtm": timestamps,
            "model_raw_prediction": np.full(len(timestamps), 49.5),
            "preclip_prediction": np.full(len(timestamps), 49.5),
            "final_prediction": np.full(len(timestamps), 49.5),
            "clipping_delta": 0.0,
            "fallback_reason": "NONE",
        }
    )
    return (
        pd.concat(parent_parts, ignore_index=True),
        tabm,
        pd.concat(context_parts, ignore_index=True),
        pd.concat(label_parts, ignore_index=True),
    )


def test_tabm_base_replaces_only_g1_and_preserves_other_targets_exactly() -> None:
    parent, tabm, context, _ = _fixture()

    parent_core, candidate = compose_tabm_base_policy(
        parent,
        tabm,
        context,
        primary_target="kpx_group_1",
    )

    g1 = candidate["target"].eq("kpx_group_1")
    assert candidate.loc[g1, "final_prediction"].eq(49.5).all()
    non_g1 = ~g1
    assert np.array_equal(
        candidate.loc[non_g1, "final_prediction"].to_numpy(),
        parent_core.loc[non_g1, "final_prediction"].to_numpy(),
    )
    assert candidate.loc[non_g1, "effective_correction"].eq(0.0).all()


def test_f1_evaluation_uses_complete_days_and_diagnostic_grafts_only() -> None:
    parent, tabm, context, labels = _fixture()
    parent_core, candidate = compose_tabm_base_policy(
        parent,
        tabm,
        context,
        primary_target="kpx_group_1",
    )
    calibration = SimpleNamespace(
        material_regression_limit=0.001,
        minimum_material_gain=0.0001,
        non_degradation_tolerance=0.00005,
    )

    report, diagnostics = evaluate_tabm_f1(
        parent_core,
        candidate,
        context,
        labels,
        screen_complete_days=1,
        calibration=calibration,
        diagnostic_graft_weights=(0.1, 0.2, 0.3),
    )

    assert report["complete_operational_days"] == 3
    assert report["screen_complete_days"] == 1
    assert report["discovery_complete_days"] == 2
    assert report["target_discovery"]["total_delta"] > 0.0
    assert report["selection"]["status"] == "SURVIVOR_FROZEN"
    assert set(diagnostics["graft"]["weight"]) == {0.1, 0.2, 0.3}
    assert diagnostics["graft"]["selection_eligible"].eq(False).all()


def test_confirmation_reports_target_portfolio_and_exact_identity() -> None:
    parent, tabm, context, labels = _fixture()
    parent_core, candidate = compose_tabm_base_policy(
        parent,
        tabm,
        context,
        primary_target="kpx_group_1",
    )

    report, diagnostics = evaluate_tabm_confirmation(
        parent_core,
        candidate,
        context,
        labels,
        stage_id="F2",
        primary_target="kpx_group_1",
    )

    assert report["stage_id"] == "F2"
    assert report["target"]["total_delta"] > 0.0
    assert report["portfolio"]["total_delta"] > 0.0
    assert report["identity"]["exact"] is True
    assert set(diagnostics) == {"monthly", "volume", "transition"}
