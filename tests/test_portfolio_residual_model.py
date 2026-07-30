from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from seawind_portfolio.residual_contract import load_residual_adapter_config
from seawind_portfolio.residual_model import (
    fit_residual_variant,
    predict_residual_variant,
)
from seawind_portfolio.predictions import reconcile_additive_specialist


CONFIG = load_residual_adapter_config(
    Path("configs/portfolio_t2_g1_residual_v1.json")
)


def _training(days: int, residual_cf: float = 0.20) -> pd.DataFrame:
    rows = days * 24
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
            "actual_cf": [0.30 + residual_cf] * rows,
            "is_official": [True] * rows,
        }
    )
    for index, feature in enumerate(CONFIG.feature_order):
        if feature == "parent_cf":
            frame[feature] = 0.30
        elif feature.endswith("_missing"):
            frame[feature] = 0.0
        else:
            frame[feature] = (np.arange(rows) % (index + 2)) / (index + 2)
    return frame


def _validation() -> pd.DataFrame:
    frame = _training(1).drop(columns=["actual_cf", "is_official"])
    frame["fold_id"] = "G12-F2"
    frame["forecast_kst_dtm"] = pd.date_range(
        "2023-07-01 01:00",
        periods=len(frame),
        freq="h",
        tz="Asia/Seoul",
    )
    frame["operational_day_id"] = "2023-07-01"
    frame.loc[0, "gfs_gust_surface"] = np.nan
    frame.loc[0, "gfs_gust_surface_missing"] = 1.0
    return frame


def test_fit_uses_identity_when_structural_support_is_insufficient() -> None:
    fit = fit_residual_variant(
        "R1_LINEAR_RIDGE",
        _training(6),
        CONFIG,
    )
    prediction, diagnostics = predict_residual_variant(
        fit,
        _validation(),
        CONFIG,
    )

    assert fit.fallback_reason == "INSUFFICIENT_HISTORY"
    assert diagnostics["history_row_count"] == 144
    assert prediction["bounded_correction"].eq(0.0).all()
    assert prediction["final_prediction"].equals(
        prediction["anchor_prediction"]
    )


def test_training_ignores_nonofficial_rows_and_uses_frozen_weights() -> None:
    training = _training(8, residual_cf=0.02)
    training.loc[:9, "is_official"] = False
    training.loc[:9, "actual_cf"] = 9.0

    fit = fit_residual_variant(
        "R1_LINEAR_RIDGE",
        training,
        CONFIG,
    )

    assert fit.training_row_count == len(training) - 10
    assert fit.training_day_count == 8
    assert 0.5 <= fit.sample_weight_min <= fit.sample_weight_max <= 2.0


def test_every_variant_is_finite_bounded_and_reconciled() -> None:
    training = _training(8, residual_cf=0.20)
    validation = _validation()

    for variant in CONFIG.variants:
        fit = fit_residual_variant(variant, training, CONFIG)
        prediction, diagnostics = predict_residual_variant(
            fit,
            validation,
            CONFIG,
        )

        assert fit.fallback_reason is None
        assert diagnostics["variant"] == variant
        assert np.isfinite(
            prediction[
                [
                    "raw_correction",
                    "bounded_correction",
                    "preclip_prediction",
                    "final_prediction",
                ]
            ].to_numpy()
        ).all()
        assert (
            prediction["bounded_correction"].abs()
            <= CONFIG.correction_cap_cf * 100.0 + 1e-12
        ).all()
        assert prediction["bounded_correction"].abs().max() == 2.5
        assert {"actual", "is_official"}.isdisjoint(prediction.columns)
        reconcile_additive_specialist(prediction)


def test_validation_missing_value_uses_training_fitted_imputer() -> None:
    training = _training(8, residual_cf=0.02)
    validation = _validation()

    fit = fit_residual_variant("R3_ADDITIVE_SPLINE_RIDGE", training, CONFIG)
    prediction, _ = predict_residual_variant(fit, validation, CONFIG)

    assert np.isfinite(prediction["final_prediction"]).all()
