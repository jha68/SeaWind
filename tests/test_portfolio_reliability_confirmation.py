from __future__ import annotations

from pathlib import Path

import pandas as pd

from seawind_portfolio.predictions import build_additive_prediction
from seawind_portfolio.reliability_confirmation import (
    run_reliability_confirmation_stage,
)
from seawind_portfolio.reliability_contract import load_reliability_config


CONFIG = load_reliability_config(
    Path("configs/portfolio_t2_g1_seasonal_reliability_v1.json")
)


def _component(
    fold_id: str,
    start: str,
    days: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    timestamp = pd.date_range(
        start,
        periods=days * 24,
        freq="h",
        tz="Asia/Seoul",
    )
    predictions = []
    contexts = []
    for target in ("kpx_group_1", "kpx_group_2"):
        request = pd.DataFrame(
            {
                "protocol_id": ["nested"] * len(timestamp),
                "target": [target] * len(timestamp),
                "fold_id": [fold_id] * len(timestamp),
                "forecast_kst_dtm": timestamp,
                "capacity": [100.0] * len(timestamp),
                "anchor_prediction": [30.0] * len(timestamp),
                "raw_correction": [
                    2.5 if target == "kpx_group_1" else 0.0
                ]
                * len(timestamp),
                "bounded_correction": [
                    2.5 if target == "kpx_group_1" else 0.0
                ]
                * len(timestamp),
            }
        )
        predictions.append(build_additive_prediction(request))
        context = request.loc[
            :,
            [
                "protocol_id",
                "target",
                "fold_id",
                "forecast_kst_dtm",
                "capacity",
            ],
        ].copy()
        context["operational_day_id"] = (
            timestamp - pd.Timedelta(hours=1)
        ).strftime("%Y-%m-%d")
        context["parent_cf"] = 0.30
        contexts.append(context)
    return (
        pd.concat(predictions, ignore_index=True),
        pd.concat(contexts, ignore_index=True),
    )


def _labels(
    context: pd.DataFrame,
) -> pd.DataFrame:
    labels = context.loc[
        context["target"].eq("kpx_group_1"),
        ["protocol_id", "target", "fold_id", "forecast_kst_dtm"],
    ].copy()
    labels["actual_cf"] = 0.32
    labels["is_official"] = True
    return labels


def _selection() -> dict[str, object]:
    return {
        "status": "SURVIVOR_FROZEN",
        "candidate_policy_id": "P1",
        "frozen_policy_hash": "a" * 64,
        "target_scope": ["kpx_group_1"],
        "base_component_variant": "R2_BAYESIAN_RIDGE",
        "reliability_formula": "RIDGE_CLOSED_FORM_ZERO_TO_ONE",
        "prior_reliability": 0.5,
        "prior_equivalent_rows": 168,
        "minimum_season_official_rows": 168,
        "minimum_season_operational_days": 7,
        "correction_cap_cf": 0.025,
    }


def test_f2_reliability_uses_f1_cross_fitted_component_only() -> None:
    history_base, history_context = _component(
        "G12-F1",
        "2023-03-01 01:00",
        8,
    )
    current_base, current_context = _component(
        "G12-F2",
        "2023-07-01 01:00",
        2,
    )

    prediction, diagnostic = run_reliability_confirmation_stage(
        history_base,
        history_context,
        _labels(history_context),
        current_base,
        current_context,
        CONFIG,
        _selection(),
        stage_id="F2",
    )

    assert diagnostic["authorized_history_stages"] == ["F1"]
    assert diagnostic["history_max_timestamp"] < diagnostic["validation_start"]
    assert set(prediction["fold_id"]) == {"G12-F2"}
    control = prediction.loc[prediction["target"].eq("kpx_group_2")]
    assert control["effective_correction"].eq(0.0).all()


def test_f3_reliability_requires_f1_plus_f2_history() -> None:
    f1_base, f1_context = _component(
        "G12-F1",
        "2023-03-01 01:00",
        8,
    )
    f2_base, f2_context = _component(
        "G12-F2",
        "2023-07-01 01:00",
        8,
    )
    current_base, current_context = _component(
        "G12-F3",
        "2024-01-01 01:00",
        2,
    )
    history_base = pd.concat([f1_base, f2_base], ignore_index=True)
    history_context = pd.concat([f1_context, f2_context], ignore_index=True)

    _, diagnostic = run_reliability_confirmation_stage(
        history_base,
        history_context,
        _labels(history_context),
        current_base,
        current_context,
        CONFIG,
        _selection(),
        stage_id="F3",
    )

    assert diagnostic["authorized_history_stages"] == ["F1", "F2"]
