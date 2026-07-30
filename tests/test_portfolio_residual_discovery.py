from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from seawind_portfolio.residual_contract import load_residual_adapter_config
from seawind_portfolio.residual_discovery import (
    ResidualF1Evidence,
    expand_primary_prediction_to_portfolio,
    run_residual_f1_walk_forward,
    select_residual_f1_survivor,
)


CONFIG = load_residual_adapter_config(
    Path("configs/portfolio_t2_g1_residual_v1.json")
)


def _state(days: int, *, partial_last_day: bool = False) -> pd.DataFrame:
    rows = days * 24 - (1 if partial_last_day else 0)
    timestamp = pd.date_range(
        "2023-01-01 01:00",
        periods=rows,
        freq="h",
        tz="Asia/Seoul",
    )
    frame = pd.DataFrame(
        {
            "protocol_id": ["nested"] * rows,
            "target": ["kpx_group_1"] * rows,
            "fold_id": ["G12-F1"] * rows,
            "forecast_kst_dtm": timestamp,
            "capacity": [100.0] * rows,
            "anchor_prediction": [30.0] * rows,
            "operational_day_id": (
                timestamp - pd.Timedelta(hours=1)
            ).strftime("%Y-%m-%d"),
        }
    )
    for index, feature in enumerate(CONFIG.feature_order):
        if feature == "parent_cf":
            frame[feature] = 0.30
        elif feature.endswith("_missing"):
            frame[feature] = 0.0
        else:
            frame[feature] = (
                np.sin(np.arange(rows) / (index + 2)) + 1.0
            ) / 2.0
    return frame


def _labels(state: pd.DataFrame) -> pd.DataFrame:
    labels = state[
        [
            "protocol_id",
            "target",
            "fold_id",
            "forecast_kst_dtm",
        ]
    ].copy()
    labels["actual_cf"] = 0.32
    labels["is_official"] = True
    return labels


def test_f1_walk_forward_uses_only_strictly_prior_rows() -> None:
    config = replace(CONFIG, variants=("R1_LINEAR_RIDGE",))
    state = _state(32)

    predictions, diagnostics = run_residual_f1_walk_forward(
        state,
        _labels(state),
        config,
        screen_days=30,
    )

    diagnostic = diagnostics["R1_LINEAR_RIDGE"]
    active = diagnostic.loc[
        diagnostic["fallback_reason"].isna()
    ].copy()
    assert not active.empty
    assert (
        pd.to_datetime(active["history_max_timestamp"])
        < pd.to_datetime(active["validation_start"])
    ).all()
    first_active = active.iloc[0]
    assert first_active["history_day_count"] == 7
    assert first_active["history_row_count"] == 168
    assert diagnostic.iloc[0]["fallback_reason"] == "INSUFFICIENT_HISTORY"
    assert len(predictions["R1_LINEAR_RIDGE"]) == len(state)


def test_f1_stage_split_is_first_30_complete_days_only() -> None:
    config = replace(CONFIG, variants=("R1_LINEAR_RIDGE",))
    state = _state(35)

    _, diagnostics = run_residual_f1_walk_forward(
        state,
        _labels(state),
        config,
        screen_days=30,
    )

    diagnostic = diagnostics["R1_LINEAR_RIDGE"]
    assert diagnostic["stage_id"].value_counts().to_dict() == {
        "F1_SCREEN": 30,
        "F1_DISCOVERY": 5,
    }


def test_incomplete_operational_day_is_identity_and_remains_in_fold() -> None:
    config = replace(CONFIG, variants=("R1_LINEAR_RIDGE",))
    state = _state(8, partial_last_day=True)

    predictions, diagnostics = run_residual_f1_walk_forward(
        state,
        _labels(state),
        config,
        screen_days=30,
    )

    prediction = predictions["R1_LINEAR_RIDGE"]
    partial_day = state["operational_day_id"].iloc[-1]
    partial_rows = prediction.loc[
        (
            prediction["forecast_kst_dtm"] - pd.Timedelta(hours=1)
        ).dt.strftime("%Y-%m-%d").eq(partial_day)
    ]
    assert len(partial_rows) == 23
    assert partial_rows["bounded_correction"].eq(0.0).all()
    assert (
        diagnostics["R1_LINEAR_RIDGE"]["fallback_reason"]
        .eq("INCOMPLETE_OPERATIONAL_DAY")
        .sum()
        == 1
    )


def test_primary_prediction_expands_with_exact_identity_controls() -> None:
    primary_state = _state(1)
    primary_prediction, _ = run_residual_f1_walk_forward(
        primary_state,
        _labels(primary_state),
        replace(CONFIG, variants=("R1_LINEAR_RIDGE",)),
        screen_days=30,
    )
    control = primary_state.copy()
    control["target"] = "kpx_group_2"
    state = pd.concat([primary_state, control], ignore_index=True)

    portfolio = expand_primary_prediction_to_portfolio(
        primary_prediction["R1_LINEAR_RIDGE"],
        state,
        primary_target="kpx_group_1",
    )

    g2 = portfolio.loc[portfolio["target"].eq("kpx_group_2")]
    assert len(portfolio) == len(state)
    assert g2["effective_correction"].eq(0.0).all()
    assert g2["final_prediction"].equals(g2["anchor_prediction"])


def _evidence(
    variant: str,
    *,
    screen: float = 0.0,
    target: float = 0.001,
    portfolio: float = 0.0001,
    ficr: float = 0.001,
    correction: float = 0.01,
) -> ResidualF1Evidence:
    return ResidualF1Evidence(
        variant=variant,
        stage_id="F1",
        target="kpx_group_1",
        screen_target_total_delta=screen,
        discovery_target_total_delta=target,
        discovery_portfolio_total_delta=portfolio,
        discovery_target_ficr_delta=ficr,
        mean_absolute_correction_cf=correction,
        integrity_pass=True,
    )


def _calibration() -> object:
    return type(
        "Calibration",
        (),
        {
            "material_regression_limit": 0.0014,
            "minimum_material_gain": 0.0007,
            "non_degradation_tolerance": 0.00005,
        },
    )()


def test_selector_freezes_one_survivor_by_predeclared_order() -> None:
    selection = select_residual_f1_survivor(
        (
            _evidence("R3_ADDITIVE_SPLINE_RIDGE"),
            _evidence("R2_BAYESIAN_RIDGE"),
            _evidence("R1_LINEAR_RIDGE"),
        ),
        _calibration(),
    )

    assert selection.status == "SURVIVOR_FROZEN"
    assert selection.variant == "R1_LINEAR_RIDGE"
    assert selection.eligible_variants == (
        "R1_LINEAR_RIDGE",
        "R2_BAYESIAN_RIDGE",
        "R3_ADDITIVE_SPLINE_RIDGE",
    )


def test_selector_rejects_material_screen_regression() -> None:
    selection = select_residual_f1_survivor(
        (
            _evidence(
                "R1_LINEAR_RIDGE",
                screen=-0.0015,
                target=0.01,
            ),
        ),
        _calibration(),
    )

    assert selection.status == "NOT_ELIGIBLE"
    assert selection.variant is None


def test_selector_rejects_non_f1_or_non_primary_evidence() -> None:
    evidence = _evidence("R1_LINEAR_RIDGE")

    with pytest.raises(ValueError, match="F1"):
        select_residual_f1_survivor(
            (replace(evidence, stage_id="F2"),),
            _calibration(),
        )
    with pytest.raises(ValueError, match="primary"):
        select_residual_f1_survivor(
            (replace(evidence, target="kpx_group_2"),),
            _calibration(),
        )
