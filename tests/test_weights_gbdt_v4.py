from __future__ import annotations

import numpy as np
import pytest

from weights_gbdt_v4 import V4WeightPolicy, fit_weight_policy, raw_weights


def test_power_weight_matches_declared_formula() -> None:
    policy = V4WeightPolicy(kind="power", alpha=2.0, beta=0.25, power=2.0)

    weights = raw_weights(np.array([0.0, 10_800.0, 21_600.0]), "kpx_group_1", policy)

    np.testing.assert_allclose(weights, np.array([0.25, 1.5, 3.0]))


def test_validation_values_reuse_train_only_normalization() -> None:
    policy = V4WeightPolicy(kind="mixed", alpha=1.0, beta=0.25)
    fitted = fit_weight_policy(np.array([0.0, 21_600.0]), "kpx_group_1", policy)

    low_valid = fitted.transform(np.array([0.0]), "kpx_group_1")
    high_valid = fitted.transform(np.array([21_600.0]), "kpx_group_1")

    assert fitted.normalization_mean == pytest.approx(1.125)
    np.testing.assert_allclose(low_valid, np.array([0.25 / 1.125]))
    np.testing.assert_allclose(high_valid, np.array([2.0 / 1.125]))


def test_weight_policy_rejects_power_without_power_parameter() -> None:
    with pytest.raises(ValueError, match="power"):
        raw_weights(
            np.array([1.0]),
            "kpx_group_1",
            V4WeightPolicy(kind="power", alpha=1.0, beta=0.25),
        )


def test_fitted_policy_rejects_different_target() -> None:
    fitted = fit_weight_policy(
        np.array([0.0, 21_600.0]),
        "kpx_group_1",
        V4WeightPolicy(kind="generation", alpha=1.0),
    )

    with pytest.raises(ValueError, match="fitted for"):
        fitted.transform(np.array([0.0]), "kpx_group_2")
