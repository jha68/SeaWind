from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from seawind_portfolio.residual_contract import load_residual_adapter_config
from seawind_portfolio.residual_stability import (
    build_residual_parent_control,
    run_residual_dual_stability,
)


CONFIG = load_residual_adapter_config(
    Path("configs/portfolio_t2_g1_residual_v1.json")
)


def _state() -> pd.DataFrame:
    timestamp = pd.date_range(
        "2023-01-01 01:00",
        periods=45 * 24,
        freq="h",
        tz="Asia/Seoul",
    )
    parts: list[pd.DataFrame] = []
    for target in ("kpx_group_1", "kpx_group_2"):
        rows = len(timestamp)
        frame = pd.DataFrame(
            {
                "protocol_id": ["nested"] * rows,
                "target": [target] * rows,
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
        parts.append(frame)
    return pd.concat(parts, ignore_index=True)


def _training_labels(state: pd.DataFrame) -> pd.DataFrame:
    keys = [
        "protocol_id",
        "target",
        "fold_id",
        "forecast_kst_dtm",
    ]
    primary = state.loc[state["target"].eq("kpx_group_1"), keys].copy()
    parts: list[pd.DataFrame] = []
    for protocol, fold, cutoff in (
        ("canonical", "C1", "2023-01-20 00:00+09:00"),
        ("recent", "R1", "2023-01-29 00:00+09:00"),
    ):
        part = primary.loc[
            primary["forecast_kst_dtm"] < pd.Timestamp(cutoff)
        ].copy()
        part.insert(0, "training_protocol_id", protocol)
        part.insert(1, "training_fold_id", fold)
        part["actual_cf"] = 0.32
        part["is_official"] = True
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def _protocol_schema() -> dict[str, object]:
    return {
        "dual_protocol": {
            "role": "POST_FREEZE_STABILITY_GUARD",
            "independent_confirmation_count": 0,
            "canonical": {
                "gap_hours": 0,
                "windows_half_open": [
                    [
                        "C1",
                        "2023-01-20T00:00:00+09:00",
                        "2023-01-25T00:00:00+09:00",
                    ]
                ],
            },
            "recent": {
                "gap_hours": 24,
                "windows_half_open": [
                    [
                        "R1",
                        "2023-01-30T00:00:00+09:00",
                        "2023-02-04T00:00:00+09:00",
                    ]
                ],
            },
        }
    }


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


def test_dual_stability_is_prior_fit_and_not_extra_confirmation() -> None:
    prediction, diagnostics = run_residual_dual_stability(
        _state(),
        _training_labels(_state()),
        CONFIG,
        _selection(),
        _protocol_schema(),
    )

    assert set(prediction["protocol_id"]) == {"canonical", "recent"}
    assert set(diagnostics["independent_confirmation_count"]) == {0}
    assert (
        pd.to_datetime(diagnostics["history_max_timestamp"])
        < pd.to_datetime(diagnostics["training_cutoff"])
    ).all()


def test_dual_stability_keeps_non_target_exact_identity() -> None:
    prediction, _ = run_residual_dual_stability(
        _state(),
        _training_labels(_state()),
        CONFIG,
        _selection(),
        _protocol_schema(),
    )

    control = prediction.loc[prediction["target"].eq("kpx_group_2")]
    assert control["effective_correction"].eq(0.0).all()
    assert control["final_prediction"].equals(control["anchor_prediction"])


def test_parent_control_reconciles_without_capacity_column() -> None:
    prediction, _ = run_residual_dual_stability(
        _state(),
        _training_labels(_state()),
        CONFIG,
        _selection(),
        _protocol_schema(),
    )
    assert "capacity" not in prediction.columns

    parent = build_residual_parent_control(prediction)

    assert parent["final_prediction"].equals(parent["anchor_prediction"])
    assert parent["preclip_prediction"].equals(parent["anchor_prediction"])
    assert parent["effective_correction"].eq(0.0).all()
    assert parent["clipping_delta"].eq(0.0).all()
