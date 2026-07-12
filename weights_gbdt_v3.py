from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from features_gbdt_v2 import CAPACITY_KWH


WEIGHT_KINDS = {"generation", "official", "mixed"}


@dataclass(frozen=True)
class WeightPolicy:
    kind: str
    alpha: float | None = None
    beta: float | None = None


@dataclass(frozen=True)
class FittedWeightPolicy:
    policy: WeightPolicy
    target: str
    normalization_mean: float

    def transform(self, actual: pd.Series | np.ndarray, target: str) -> np.ndarray:
        if target != self.target:
            raise ValueError(f"Weight policy fitted for {self.target}, got {target}")
        return raw_weights(actual, target, self.policy) / self.normalization_mean


def _validate_policy(policy: WeightPolicy) -> None:
    if policy.kind not in WEIGHT_KINDS:
        raise ValueError(f"Unknown weight policy kind: {policy.kind}")
    if policy.kind in {"generation", "mixed"}:
        if policy.alpha is None or not np.isfinite(policy.alpha) or policy.alpha < 0:
            raise ValueError("generation and mixed policies require alpha >= 0")
    if policy.kind in {"official", "mixed"}:
        if policy.beta is None or not np.isfinite(policy.beta) or not 0 < policy.beta <= 1:
            raise ValueError("official and mixed policies require 0 < beta <= 1")


def raw_weights(
    actual: pd.Series | np.ndarray,
    target: str,
    policy: WeightPolicy,
) -> np.ndarray:
    _validate_policy(policy)
    if target not in CAPACITY_KWH:
        raise ValueError(f"Unknown target: {target}")
    values = np.asarray(actual, dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Weight inputs must be finite")
    capacity = CAPACITY_KWH[target]
    result = np.ones(values.shape, dtype=float)
    if policy.kind in {"generation", "mixed"}:
        cf = np.clip(values / capacity, 0.0, 1.0)
        result *= 1.0 + float(policy.alpha) * cf
    if policy.kind in {"official", "mixed"}:
        result *= np.where(values >= 0.10 * capacity, 1.0, float(policy.beta))
    return result


def fit_weight_policy(
    actual: pd.Series | np.ndarray,
    target: str,
    policy: WeightPolicy,
) -> FittedWeightPolicy:
    raw = raw_weights(actual, target, policy)
    normalization_mean = float(np.mean(raw))
    if not np.isfinite(normalization_mean) or normalization_mean <= 0:
        raise ValueError(f"Invalid weight normalization mean for {target}: {normalization_mean}")
    return FittedWeightPolicy(
        policy=policy,
        target=target,
        normalization_mean=normalization_mean,
    )
