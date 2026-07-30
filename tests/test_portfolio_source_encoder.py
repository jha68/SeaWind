from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from seawind_portfolio.g3_contract import load_g3_adapter_config
from seawind_portfolio.source_encoder import (
    SourceEncoder,
    SourcePreprocessor,
    group_balanced_smooth_l1,
)


CONFIG = load_g3_adapter_config(
    "configs/portfolio_t1_g3_adapter_v3.json"
)


def source_rows() -> pd.DataFrame:
    rows = pd.DataFrame(
        np.ones((4, 65), dtype=float),
        columns=[
            *CONFIG.calendar_features,
            *CONFIG.weather_features,
            *CONFIG.static_features,
            *CONFIG.missing_indicator_features,
        ],
    )
    rows.loc[0, CONFIG.weather_features[1]] = np.nan
    rows["target"] = [
        "kpx_group_1",
        "kpx_group_1",
        "kpx_group_2",
        "kpx_group_2",
    ]
    return rows


def test_preprocessor_keeps_partial_missing_rows_and_builds_65_finite_inputs() -> None:
    rows = source_rows()
    preprocessor = SourcePreprocessor.fit(rows, CONFIG)

    transformed = preprocessor.transform(rows)

    assert transformed.model_input.shape == (4, 65)
    assert np.isfinite(transformed.model_input).all()
    assert transformed.eligible.tolist() == [True, True, True, True]
    assert transformed.model_input[0, 6 + 1] == pytest.approx(0.0)


def test_preprocessor_excludes_only_rows_with_all_weather_values_missing() -> None:
    rows = source_rows()
    rows.loc[0, CONFIG.weather_features] = np.nan
    preprocessor = SourcePreprocessor.fit(rows.iloc[1:], CONFIG)

    transformed = preprocessor.transform(rows)

    assert transformed.eligible.tolist() == [False, True, True, True]


def test_encoder_has_64_embedding_and_sigmoid_source_head() -> None:
    torch.manual_seed(42)
    model = SourceEncoder()
    embedding, prediction = model(torch.zeros((3, 65)))

    assert embedding.shape == (3, 64)
    assert prediction.shape == (3,)
    assert torch.all((prediction >= 0.0) & (prediction <= 1.0))


def test_group_balanced_loss_matches_frozen_weight_formula() -> None:
    prediction = torch.tensor([0.2, 0.4, 0.8])
    actual = torch.tensor([0.3, 0.5, 0.7])
    group = ("kpx_group_1", "kpx_group_1", "kpx_group_2")

    loss, weights = group_balanced_smooth_l1(
        prediction,
        actual,
        group,
        beta=0.02,
    )
    expected_weights = torch.tensor([3 / 4, 3 / 4, 3 / 2])
    point = torch.nn.functional.smooth_l1_loss(
        prediction,
        actual,
        beta=0.02,
        reduction="none",
    )

    assert torch.allclose(weights, expected_weights)
    assert loss == pytest.approx(
        float((point * expected_weights).sum() / expected_weights.sum())
    )
