from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from seawind_portfolio.g3_bayesian import (
    ablation_columns,
    bounded_posterior_delta,
    fit_bayesian_variant,
    minimum_adapter_rows,
)
from seawind_portfolio.g3_contract import load_g3_adapter_config


CONFIG = load_g3_adapter_config(
    "configs/portfolio_t1_g3_adapter_v3.json"
)


def adapter_rows(count: int, start: str) -> pd.DataFrame:
    index = np.arange(count, dtype=float)
    frame = pd.DataFrame(
        {
            "forecast_kst_dtm": pd.date_range(
                start,
                periods=count,
                freq="h",
                tz="Asia/Seoul",
            ),
            "parent_cf": 0.2 + 0.0001 * index,
            "source_head_cf": 0.25 + 0.0002 * index,
            "actual_cf": 0.21 + 0.00015 * index,
        }
    )
    for column_index in range(64):
        frame[f"embedding_{column_index:02d}"] = (
            index * (column_index + 1) / max(count, 1)
        )
    return frame


def test_parent_only_ablation_design_is_nested_and_frozen() -> None:
    assert ablation_columns("B1", CONFIG) == ("parent_cf",)
    assert ablation_columns("B2", CONFIG) == (
        "parent_cf",
        "source_head_cf",
    )
    assert ablation_columns("B3", CONFIG) == (
        "parent_cf",
        "source_head_cf",
        *(f"embedding_{index:02d}" for index in range(64)),
    )
    assert ablation_columns("B4", CONFIG) == ablation_columns("B3", CONFIG)
    with pytest.raises(ValueError, match="variant"):
        ablation_columns("B5", CONFIG)


def test_minimum_adapter_support_uses_design_dimension() -> None:
    assert minimum_adapter_rows("B1", CONFIG) == 500
    assert minimum_adapter_rows("B4", CONFIG) == 500


def test_support_shortage_is_exact_identity_and_fold_is_included() -> None:
    history = adapter_rows(499, "2023-07-01 01:00")
    validation = adapter_rows(3, "2023-08-01 01:00")

    result = fit_bayesian_variant("B1", history, validation, CONFIG)

    assert result.is_identity
    assert result.fold_included
    assert result.fallback_reason == "INSUFFICIENT_ADAPTER_SUPPORT"
    assert np.array_equal(result.candidate_cf, validation["parent_cf"])
    assert np.count_nonzero(result.bounded_correction) == 0


def test_history_and_scaling_are_strictly_prior_and_finite() -> None:
    history = adapter_rows(500, "2023-07-01 01:00")
    validation = adapter_rows(3, "2023-07-10 01:00")
    with pytest.raises(ValueError, match="strictly-prior"):
        fit_bayesian_variant("B1", history, validation, CONFIG)

    history = adapter_rows(500, "2023-01-01 01:00")
    validation = adapter_rows(3, "2023-08-01 01:00")
    validation.loc[0, "parent_cf"] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        fit_bayesian_variant("B1", history, validation, CONFIG)


def test_zero_variance_columns_are_zeroed_and_recorded() -> None:
    history = adapter_rows(500, "2023-01-01 01:00")
    validation = adapter_rows(3, "2023-08-01 01:00")
    history["parent_cf"] = 0.2
    validation["parent_cf"] = 0.3

    result = fit_bayesian_variant("B1", history, validation, CONFIG)

    assert result.zero_variance_columns == ("parent_cf",)
    assert result.prior_mean == 0.0
    assert np.isfinite(result.posterior_mean).all()


def test_bounded_reliability_correction() -> None:
    mu = np.array([-1.0, 0.0, 1.0])
    reliability = np.array([1.0, 0.5, 0.0])
    delta = bounded_posterior_delta(
        mu,
        reliability,
        cap=CONFIG.correction_cap_cf,
    )
    assert np.max(np.abs(delta)) <= 0.04
    assert delta[2] == 0.0


def test_b4_reports_noise_epistemic_and_reliability() -> None:
    history = adapter_rows(500, "2023-01-01 01:00")
    validation = adapter_rows(3, "2023-08-01 01:00")

    result = fit_bayesian_variant("B4", history, validation, CONFIG)

    assert not result.is_identity
    assert np.isfinite(result.noise_variance)
    assert np.isfinite(result.epistemic_variance).all()
    assert np.all((result.reliability >= 0.0) & (result.reliability <= 1.0))
    assert np.max(np.abs(result.bounded_correction)) <= 0.04
    assert np.all((result.candidate_cf >= 0.0) & (result.candidate_cf <= 1.0))
