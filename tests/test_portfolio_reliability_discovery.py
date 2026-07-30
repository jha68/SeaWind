from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from seawind_portfolio.reliability_contract import load_reliability_config
from seawind_portfolio.reliability_discovery import (
    run_reliability_f1_walk_forward,
)
from seawind_portfolio.predictions import build_additive_prediction


CONFIG = load_reliability_config(
    Path("configs/portfolio_t2_g1_seasonal_reliability_v1.json")
)


def _inputs(days: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    timestamp = pd.date_range(
        "2023-03-01 01:00",
        periods=days * 24,
        freq="h",
        tz="Asia/Seoul",
    )
    parts: list[pd.DataFrame] = []
    contexts: list[pd.DataFrame] = []
    for target in ("kpx_group_1", "kpx_group_2"):
        request = pd.DataFrame(
            {
                "protocol_id": ["nested"] * len(timestamp),
                "target": [target] * len(timestamp),
                "fold_id": ["G12-F1"] * len(timestamp),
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
        parts.append(build_additive_prediction(request))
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
    labels = contexts[0].loc[
        :,
        [
            "protocol_id",
            "target",
            "fold_id",
            "forecast_kst_dtm",
        ],
    ].copy()
    labels["actual_cf"] = 0.32
    labels["is_official"] = True
    return (
        pd.concat(parts, ignore_index=True),
        pd.concat(contexts, ignore_index=True),
        labels,
    )


def test_f1_reliability_uses_only_strictly_prior_complete_days() -> None:
    base, context, labels = _inputs(40)

    prediction, diagnostics = run_reliability_f1_walk_forward(
        base,
        context,
        labels,
        CONFIG,
    )

    active = diagnostics.loc[diagnostics["fallback_reason"].isna()]
    assert not active.empty
    assert (
        pd.to_datetime(active["history_max_timestamp"])
        < pd.to_datetime(active["validation_start"])
    ).all()
    first_active = active.iloc[0]
    assert first_active["season_official_rows"] == 168
    assert first_active["season_operational_days"] == 7
    assert len(prediction) == len(base)


def test_f1_screen_is_first_30_complete_days() -> None:
    base, context, labels = _inputs(35)

    _, diagnostics = run_reliability_f1_walk_forward(
        base,
        context,
        labels,
        CONFIG,
    )

    assert diagnostics["stage_id"].value_counts().to_dict() == {
        "F1_SCREEN": 30,
        "F1_DISCOVERY": 5,
    }


def test_f1_non_target_is_exact_identity() -> None:
    base, context, labels = _inputs(10)
    prediction, _ = run_reliability_f1_walk_forward(
        base,
        context,
        labels,
        CONFIG,
    )

    control = prediction.loc[prediction["target"].eq("kpx_group_2")]
    assert np.array_equal(
        control["final_prediction"].to_numpy(),
        control["anchor_prediction"].to_numpy(),
    )
