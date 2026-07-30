from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from seawind_portfolio.reliability_contract import load_reliability_config
from seawind_portfolio.reliability_model import (
    apply_seasonal_reliability,
    fit_seasonal_reliability,
)


CONFIG = load_reliability_config(
    Path("configs/portfolio_t2_g1_seasonal_reliability_v1.json")
)


def _evidence(days: int, *, residual_cf: float = 0.02) -> pd.DataFrame:
    timestamp = pd.date_range(
        "2023-03-01 01:00",
        periods=days * 24,
        freq="h",
        tz="Asia/Seoul",
    )
    return pd.DataFrame(
        {
            "forecast_kst_dtm": timestamp,
            "operational_day_id": (
                timestamp - pd.Timedelta(hours=1)
            ).strftime("%Y-%m-%d"),
            "season": ["MAM"] * len(timestamp),
            "base_correction_cf": [0.025] * len(timestamp),
            "actual_residual_cf": [residual_cf] * len(timestamp),
            "is_official": [True] * len(timestamp),
        }
    )


def test_reliability_is_closed_form_and_bounded() -> None:
    evidence = _evidence(7)

    fitted = fit_seasonal_reliability(evidence, CONFIG)

    expected = (
        len(evidence) * 0.025 * 0.02
        + CONFIG.prior_precision * CONFIG.prior_reliability
    ) / (len(evidence) * 0.025**2 + CONFIG.prior_precision)
    assert np.isclose(fitted["MAM"].reliability, expected)
    assert 0.0 <= fitted["MAM"].reliability <= 1.0


def test_insufficient_season_support_is_exact_identity() -> None:
    fitted = fit_seasonal_reliability(_evidence(6), CONFIG)

    assert fitted["MAM"].reliability == 0.0
    assert fitted["MAM"].fallback_reason == "INSUFFICIENT_SEASON_SUPPORT"


def test_reliability_clips_negative_or_excessive_evidence() -> None:
    negative = fit_seasonal_reliability(
        _evidence(20, residual_cf=-0.20),
        CONFIG,
    )
    high = fit_seasonal_reliability(
        _evidence(20, residual_cf=0.20),
        CONFIG,
    )

    assert negative["MAM"].reliability == 0.0
    assert high["MAM"].reliability == 1.0


def test_apply_reliability_reconciles_primary_and_identity_targets() -> None:
    timestamp = pd.date_range(
        "2023-03-08 01:00",
        periods=2,
        freq="h",
        tz="Asia/Seoul",
    )
    base = pd.DataFrame(
        {
            "protocol_id": ["nested", "nested"],
            "target": ["kpx_group_1", "kpx_group_2"],
            "fold_id": ["G12-F1", "G12-F1"],
            "forecast_kst_dtm": timestamp,
            "anchor_prediction": [30.0, 40.0],
            "raw_correction": [3.0, 0.0],
            "bounded_correction": [2.5, 0.0],
            "preclip_prediction": [32.5, 40.0],
            "effective_correction": [2.5, 0.0],
            "final_prediction": [32.5, 40.0],
            "clipping_delta": [0.0, 0.0],
        }
    )
    context = pd.DataFrame(
        {
            "protocol_id": ["nested", "nested"],
            "target": ["kpx_group_1", "kpx_group_2"],
            "fold_id": ["G12-F1", "G12-F1"],
            "forecast_kst_dtm": timestamp,
            "capacity": [100.0, 100.0],
        }
    )

    prediction = apply_seasonal_reliability(
        base,
        context,
        primary_target="kpx_group_1",
        reliability_by_row=np.array([0.4, 0.0]),
    )

    g1 = prediction.loc[prediction["target"].eq("kpx_group_1")].iloc[0]
    g2 = prediction.loc[prediction["target"].eq("kpx_group_2")].iloc[0]
    assert g1["bounded_correction"] == 1.0
    assert g1["final_prediction"] == 31.0
    assert g2["effective_correction"] == 0.0
    assert g2["final_prediction"] == g2["anchor_prediction"]
