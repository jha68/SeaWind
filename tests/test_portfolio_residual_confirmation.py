from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from seawind_portfolio.residual_confirmation import (
    authorized_history_folds,
    evaluate_residual_confirmation_stage,
    run_residual_confirmation_stage,
)
from seawind_portfolio.residual_contract import load_residual_adapter_config


CONFIG = load_residual_adapter_config(
    Path("configs/portfolio_t2_g1_residual_v1.json")
)


def _state() -> pd.DataFrame:
    parts: list[pd.DataFrame] = []
    starts = {
        "G12-F1": "2023-01-01 01:00",
        "G12-F2": "2023-07-01 01:00",
        "G12-F3": "2024-01-01 01:00",
    }
    for fold_id, start in starts.items():
        timestamp = pd.date_range(
            start,
            periods=8 * 24,
            freq="h",
            tz="Asia/Seoul",
        )
        for target in ("kpx_group_1", "kpx_group_2"):
            rows = len(timestamp)
            frame = pd.DataFrame(
                {
                    "protocol_id": ["nested"] * rows,
                    "target": [target] * rows,
                    "fold_id": [fold_id] * rows,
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
            parts.append(frame)
    return pd.concat(parts, ignore_index=True)


def _labels(state: pd.DataFrame, folds: tuple[str, ...]) -> pd.DataFrame:
    mask = state["target"].eq("kpx_group_1") & state["fold_id"].isin(folds)
    labels = state.loc[
        mask,
        ["protocol_id", "target", "fold_id", "forecast_kst_dtm"],
    ].copy()
    labels["actual_cf"] = 0.32
    labels["is_official"] = True
    return labels


def _selection() -> dict[str, object]:
    return {
        "status": "SURVIVOR_FROZEN",
        "variant": "R2_BAYESIAN_RIDGE",
        "target_scope": ["kpx_group_1"],
        "correction_cap_cf": 0.025,
        "feature_order": list(CONFIG.feature_order),
        "candidate_policy_id": "P1_candidate_test",
        "frozen_policy_hash": "a" * 64,
    }


def test_nested_history_contract_is_f1_then_f1_plus_f2() -> None:
    assert authorized_history_folds("F2") == ("F1",)
    assert authorized_history_folds("F3") == ("F1", "F2")


def test_f2_uses_only_f1_labels_and_keeps_controls_exact_identity() -> None:
    state = _state()

    prediction, diagnostic = run_residual_confirmation_stage(
        state,
        _labels(state, ("G12-F1",)),
        CONFIG,
        _selection(),
        stage_id="F2",
    )

    assert diagnostic["authorized_history_folds"] == ["F1"]
    assert diagnostic["validation_stage_id"] == "F2"
    assert diagnostic["history_max_timestamp"] < diagnostic["validation_start"]
    assert set(prediction["fold_id"]) == {"G12-F2"}
    control = prediction.loc[prediction["target"].eq("kpx_group_2")]
    assert control["effective_correction"].eq(0.0).all()


def test_f3_requires_f1_and_f2_labels_only() -> None:
    state = _state()
    labels = _labels(state, ("G12-F1", "G12-F2"))

    _, diagnostic = run_residual_confirmation_stage(
        state,
        labels,
        CONFIG,
        _selection(),
        stage_id="F3",
    )

    assert diagnostic["authorized_history_folds"] == ["F1", "F2"]
    assert diagnostic["validation_stage_id"] == "F3"


def test_confirmation_rejects_current_or_future_stage_labels() -> None:
    state = _state()

    with pytest.raises(PermissionError, match="authorized history"):
        run_residual_confirmation_stage(
            state,
            _labels(state, ("G12-F1", "G12-F2")),
            CONFIG,
            _selection(),
            stage_id="F2",
        )


def test_confirmation_rejects_policy_mutation() -> None:
    state = _state()
    selection = _selection()
    selection["variant"] = "R1_LINEAR_RIDGE"

    with pytest.raises(ValueError, match="F1-frozen survivor"):
        run_residual_confirmation_stage(
            state,
            _labels(state, ("G12-F1",)),
            CONFIG,
            selection,
            stage_id="F2",
            expected_variant="R2_BAYESIAN_RIDGE",
        )


def test_confirmation_evaluation_uses_parent_and_exact_identity_controls() -> None:
    state = _state()
    validation = state.loc[state["fold_id"].eq("G12-F2")].copy()
    prediction = validation.loc[
        :,
        [
            "protocol_id",
            "target",
            "fold_id",
            "forecast_kst_dtm",
            "capacity",
            "anchor_prediction",
        ],
    ].copy()
    primary = prediction["target"].eq("kpx_group_1")
    prediction["raw_correction"] = 0.0
    prediction["bounded_correction"] = 0.0
    prediction.loc[primary, "raw_correction"] = 2.0
    prediction.loc[primary, "bounded_correction"] = 2.0
    from seawind_portfolio.predictions import build_additive_prediction

    prediction = build_additive_prediction(prediction)
    context = validation.loc[
        :,
        [
            "protocol_id",
            "target",
            "fold_id",
            "forecast_kst_dtm",
            "capacity",
        ],
    ]
    labels = context.drop(columns=["capacity"]).copy()
    labels["actual"] = 32.0
    labels["is_official"] = True

    report, transitions, volumes = evaluate_residual_confirmation_stage(
        prediction,
        context,
        labels,
        CONFIG,
        stage_id="F2",
    )

    assert report["target"]["total_delta"] > 0.0
    assert report["portfolio"]["total_delta"] > 0.0
    assert report["identity_pass"] is True
    assert not transitions.empty
    assert set(volumes["target"]) == {"kpx_group_1", "kpx_group_2"}
