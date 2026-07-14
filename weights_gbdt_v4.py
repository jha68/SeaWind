from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from validation_gbdt_v3 import CAPACITY_KWH


WEIGHT_KINDS = {"generation", "official", "mixed", "power"}


@dataclass(frozen=True)
class V4WeightPolicy:
    kind: str
    alpha: float | None = None
    beta: float | None = None
    power: float | None = None


@dataclass(frozen=True)
class FittedV4WeightPolicy:
    policy: V4WeightPolicy
    target: str
    normalization_mean: float

    def transform(self, actual: pd.Series | np.ndarray, target: str) -> np.ndarray:
        if target != self.target:
            raise ValueError(f"Weight policy fitted for {self.target}, got {target}")
        return raw_weights(actual, target, self.policy) / self.normalization_mean


def _validate(policy: V4WeightPolicy) -> None:
    if policy.kind not in WEIGHT_KINDS:
        raise ValueError(f"Unknown V4 weight policy kind: {policy.kind}")
    if policy.kind in {"generation", "mixed", "power"}:
        if policy.alpha is None or not np.isfinite(policy.alpha) or policy.alpha < 0:
            raise ValueError(f"{policy.kind} policy requires alpha >= 0")
    if policy.kind in {"official", "mixed", "power"}:
        if policy.beta is None or not np.isfinite(policy.beta) or not 0 < policy.beta <= 1:
            raise ValueError(f"{policy.kind} policy requires 0 < beta <= 1")
    if policy.kind == "power":
        if policy.power is None or not np.isfinite(policy.power) or policy.power <= 0:
            raise ValueError("power policy requires power > 0")


def raw_weights(
    actual: pd.Series | np.ndarray,
    target: str,
    policy: V4WeightPolicy,
) -> np.ndarray:
    _validate(policy)
    if target not in CAPACITY_KWH:
        raise ValueError(f"Unknown target: {target}")
    values = np.asarray(actual, dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Weight inputs must be finite")
    capacity = CAPACITY_KWH[target]
    cf = np.clip(values / capacity, 0.0, 1.0)
    result = np.ones(values.shape, dtype=float)
    if policy.kind in {"generation", "mixed"}:
        result *= 1.0 + float(policy.alpha) * cf
    if policy.kind == "power":
        result *= 1.0 + float(policy.alpha) * np.power(cf, float(policy.power))
    if policy.kind in {"official", "mixed", "power"}:
        result *= np.where(values >= 0.10 * capacity, 1.0, float(policy.beta))
    return result


def fit_weight_policy(
    actual: pd.Series | np.ndarray,
    target: str,
    policy: V4WeightPolicy,
) -> FittedV4WeightPolicy:
    weights = raw_weights(actual, target, policy)
    normalization_mean = float(weights.mean())
    if not np.isfinite(normalization_mean) or normalization_mean <= 0:
        raise ValueError(f"Invalid train-only weight normalization mean for {target}: {normalization_mean}")
    return FittedV4WeightPolicy(policy, target, normalization_mean)
