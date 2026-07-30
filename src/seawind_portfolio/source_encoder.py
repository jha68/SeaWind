"""Fold-local preprocessing and G1/G2 semantic source encoder."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from .g3_contract import G3AdapterConfig


@dataclass(frozen=True)
class TransformedSource:
    model_input: np.ndarray
    eligible: np.ndarray


@dataclass(frozen=True)
class SourcePreprocessor:
    feature_order: tuple[str, ...]
    calendar_features: tuple[str, ...]
    weather_features: tuple[str, ...]
    static_features: tuple[str, ...]
    missing_indicator_features: tuple[str, ...]
    weather_median: np.ndarray
    weather_scale: np.ndarray
    zero_scale_weather: tuple[str, ...]

    @classmethod
    def fit(
        cls,
        rows: pd.DataFrame,
        config: G3AdapterConfig,
    ) -> "SourcePreprocessor":
        feature_order = (
            *config.calendar_features,
            *config.weather_features,
            *config.static_features,
            *config.missing_indicator_features,
        )
        missing = sorted(set(feature_order) - set(rows.columns))
        if missing:
            raise ValueError(f"semantic source rows missing features: {missing}")
        weather = rows.loc[:, config.weather_features].to_numpy(
            dtype=np.float64,
            copy=True,
        )
        weather[~np.isfinite(weather)] = np.nan
        eligible = np.isfinite(weather).any(axis=1)
        if not eligible.any():
            raise ValueError("source preprocessor has no eligible weather rows")
        median = np.nanmedian(weather[eligible], axis=0)
        if not np.isfinite(median).all():
            raise ValueError("source weather column is entirely missing")
        q25 = np.nanquantile(weather[eligible], 0.25, axis=0)
        q75 = np.nanquantile(weather[eligible], 0.75, axis=0)
        scale = q75 - q25
        zero = ~np.isfinite(scale) | (scale < 1e-8)
        scale[zero] = 1.0
        return cls(
            feature_order=tuple(feature_order),
            calendar_features=config.calendar_features,
            weather_features=config.weather_features,
            static_features=config.static_features,
            missing_indicator_features=config.missing_indicator_features,
            weather_median=median,
            weather_scale=scale,
            zero_scale_weather=tuple(
                column
                for column, is_zero in zip(
                    config.weather_features,
                    zero,
                    strict=True,
                )
                if is_zero
            ),
        )

    def transform(self, rows: pd.DataFrame) -> TransformedSource:
        missing = sorted(set(self.feature_order) - set(rows.columns))
        if missing:
            raise ValueError(f"semantic source transform missing features: {missing}")
        calendar = rows.loc[:, self.calendar_features].to_numpy(dtype=np.float64)
        static = rows.loc[:, self.static_features].to_numpy(dtype=np.float64)
        mask = rows.loc[:, self.missing_indicator_features].to_numpy(
            dtype=np.float64
        )
        if (
            not np.isfinite(calendar).all()
            or not np.isfinite(static).all()
            or not np.isfinite(mask).all()
        ):
            raise ValueError("calendar/static/mask source state is non-finite")
        if np.any((mask < 0.0) | (mask > 1.0)):
            raise ValueError("weather missing indicator is outside [0,1]")
        weather = rows.loc[:, self.weather_features].to_numpy(
            dtype=np.float64,
            copy=True,
        )
        weather[~np.isfinite(weather)] = np.nan
        eligible = np.isfinite(weather).any(axis=1)
        imputed = np.where(np.isnan(weather), self.weather_median, weather)
        scaled_weather = (imputed - self.weather_median) / self.weather_scale
        model_input = np.concatenate(
            (calendar, scaled_weather, static, mask),
            axis=1,
        ).astype(np.float32)
        if model_input.shape[1] != 65 or not np.isfinite(model_input).all():
            raise ValueError("transformed semantic source is not finite 65-input")
        return TransformedSource(model_input=model_input, eligible=eligible)


class SourceEncoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(65, 256),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(128, 64),
        )
        self.head = nn.Sequential(nn.Linear(64, 1), nn.Sigmoid())

    def forward(
        self,
        inputs: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        embedding = self.encoder(inputs)
        prediction = self.head(embedding).squeeze(-1)
        return embedding, prediction


def group_balanced_smooth_l1(
    prediction: torch.Tensor,
    actual: torch.Tensor,
    group: Sequence[str],
    *,
    beta: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    if prediction.shape != actual.shape or len(group) != prediction.shape[0]:
        raise ValueError("source loss inputs are not row-aligned")
    counts: dict[str, int] = {}
    for value in group:
        counts[str(value)] = counts.get(str(value), 0) + 1
    if set(counts) != {"kpx_group_1", "kpx_group_2"}:
        raise ValueError("source encoder loss accepts G1/G2 labels only")
    total = len(group)
    weights = torch.tensor(
        [total / (2.0 * counts[str(value)]) for value in group],
        dtype=prediction.dtype,
        device=prediction.device,
    )
    point = F.smooth_l1_loss(
        prediction,
        actual,
        beta=beta,
        reduction="none",
    )
    return (point * weights).sum() / weights.sum(), weights
