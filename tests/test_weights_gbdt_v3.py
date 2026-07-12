from __future__ import annotations

import unittest

import numpy as np

from weights_gbdt_v3 import WeightPolicy, fit_weight_policy


CAPACITY = 21_600.0
TARGET = "kpx_group_1"


class WeightPolicyTests(unittest.TestCase):
    def test_generation_weights_are_normalized_on_fit_rows(self) -> None:
        fitted = fit_weight_policy(
            np.array([0.0, 0.5 * CAPACITY, CAPACITY]),
            TARGET,
            WeightPolicy(kind="generation", alpha=2.0),
        )

        np.testing.assert_allclose(
            fitted.transform(np.array([0.0, 0.5 * CAPACITY, CAPACITY]), TARGET),
            np.array([0.5, 1.0, 1.5]),
        )

    def test_validation_transform_reuses_fold_train_normalization(self) -> None:
        fitted = fit_weight_policy(
            np.array([0.0, CAPACITY]),
            TARGET,
            WeightPolicy(kind="generation", alpha=1.0),
        )

        np.testing.assert_allclose(
            fitted.transform(np.array([CAPACITY]), TARGET),
            np.array([2.0 / 1.5]),
        )

    def test_official_focus_downweights_rows_below_threshold(self) -> None:
        fitted = fit_weight_policy(
            np.array([0.05 * CAPACITY, 0.10 * CAPACITY, 0.20 * CAPACITY]),
            TARGET,
            WeightPolicy(kind="official", beta=0.25),
        )

        np.testing.assert_allclose(
            fitted.transform(
                np.array([0.05 * CAPACITY, 0.10 * CAPACITY, 0.20 * CAPACITY]),
                TARGET,
            ),
            np.array([1.0 / 3.0, 4.0 / 3.0, 4.0 / 3.0]),
        )

    def test_mixed_policy_multiplies_generation_and_official_weights(self) -> None:
        actual = np.array([0.0, 0.5 * CAPACITY, CAPACITY])
        fitted = fit_weight_policy(
            actual,
            TARGET,
            WeightPolicy(kind="mixed", alpha=1.0, beta=0.5),
        )

        raw = np.array([0.5, 1.5, 2.0])
        np.testing.assert_allclose(fitted.transform(actual, TARGET), raw / raw.mean())

    def test_policy_rejects_invalid_parameters(self) -> None:
        invalid = [
            WeightPolicy(kind="generation", alpha=-0.1),
            WeightPolicy(kind="generation"),
            WeightPolicy(kind="official", beta=0.0),
            WeightPolicy(kind="official", beta=1.1),
            WeightPolicy(kind="mixed", alpha=1.0),
            WeightPolicy(kind="unknown"),
        ]

        for policy in invalid:
            with self.subTest(policy=policy):
                with self.assertRaises(ValueError):
                    fit_weight_policy(np.array([0.0, CAPACITY]), TARGET, policy)


if __name__ == "__main__":
    unittest.main()
