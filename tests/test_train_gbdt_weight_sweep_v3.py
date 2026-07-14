from __future__ import annotations

import json
import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pandas as pd
from catboost import Pool

from train_gbdt_weight_sweep_v3 import (
    build_distribution_audit,
    catboost_eval_pool,
    coarse_candidate_specs,
    fine_generation_specs,
    fine_sweep_allowed,
    fit_fold_weights,
    mixed_candidate_specs,
    ordered_winner_families,
    json_safe_payload,
    robust_score,
    select_distribution_anchors,
    select_generation_winners,
    select_top_generation_alphas,
    train_specs,
    unique_specs,
    fit_weighted_model,
    validate_reference_artifact,
)


class WeightSweepCatalogTests(unittest.TestCase):
    def test_coarse_catalog_has_exact_grids_and_backbones(self) -> None:
        specs = coarse_candidate_specs()

        self.assertEqual(len(specs), 16)
        self.assertEqual(len({spec.run_id for spec in specs}), len(specs))
        generation = [spec for spec in specs if spec.policy.kind == "generation"]
        official = [spec for spec in specs if spec.policy.kind == "official"]
        by_family = {
            family: sorted(spec.policy.alpha for spec in generation if spec.family == family)
            for family in ("lightgbm", "catboost", "xgboost")
        }
        self.assertEqual(by_family["lightgbm"], [0.50, 1.00, 1.50, 1.85, 2.25])
        self.assertEqual(by_family["catboost"], [1.00, 1.50, 1.85, 2.25])
        self.assertEqual(by_family["xgboost"], [1.00, 1.50, 1.85, 2.25])
        self.assertEqual(sorted(spec.policy.beta for spec in official), [0.10, 0.25, 0.50])
        self.assertTrue(
            all(
                spec.feature_family == "spatial_full_hardened"
                for spec in specs
                if spec.family == "lightgbm"
            )
        )
        self.assertTrue(
            all(
                spec.feature_family == "spatial_full"
                for spec in specs
                if spec.family in {"catboost", "xgboost"}
            )
        )

    def test_alpha_185_reuses_only_weighted_eval_compatible_artifacts(self) -> None:
        references = {
            spec.family: (spec.run_id, spec.reference_run_id)
            for spec in coarse_candidate_specs()
            if spec.policy.kind == "generation" and spec.policy.alpha == 1.85
        }

        self.assertEqual(
            references,
            {
                "lightgbm": (
                    "lgb_spatial_full_hardened_genw_a185_v3",
                    "lgb_spatial_full_hardened_genw_a185_v3",
                ),
                "catboost": (
                    "cat_spatial_mae_genw_a185_v3",
                    None,
                ),
                "xgboost": (
                    "xgb_spatial_full_genw_a185_v3",
                    "xgb_spatial_full_genw_a185_v3",
                ),
            },
        )

    def test_catboost_eval_pool_carries_validation_weights(self) -> None:
        pool = catboost_eval_pool(
            pd.DataFrame({"x": [1.0, 2.0]}),
            pd.Series([0.1, 0.2]),
            np.array([0.25, 1.75]),
        )

        self.assertIsInstance(pool, Pool)
        np.testing.assert_allclose(pool.get_weight(), np.array([0.25, 1.75]))

    def test_catboost_weighted_model_accepts_weighted_eval_pool(self) -> None:
        spec = next(spec for spec in coarse_candidate_specs() if spec.family == "catboost")
        x_fit = pd.DataFrame({"x": [0.0, 1.0, 2.0, 3.0], "z": [1.0, 0.0, 1.0, 0.0]})
        y_fit = pd.Series([0.0, 0.1, 0.2, 0.3])
        x_valid = pd.DataFrame({"x": [4.0, 5.0], "z": [1.0, 0.0]})
        y_valid = pd.Series([0.4, 0.5])

        model = fit_weighted_model(
            spec=spec,
            target="kpx_group_1",
            x_fit=x_fit,
            y_fit=y_fit,
            x_valid=x_valid,
            y_valid=y_valid,
            n_estimators=5,
            early_stopping=True,
            sample_weight_fit=np.ones(4),
            sample_weight_valid=np.array([0.25, 1.75]),
        )

        self.assertGreaterEqual(model.get_best_iteration(), 0)

    def test_reference_artifact_matches_frozen_protocol(self) -> None:
        spec = next(
            spec
            for spec in coarse_candidate_specs()
            if spec.family == "lightgbm" and spec.reference_run_id is not None
        )

        paths = validate_reference_artifact(spec)

        self.assertTrue(paths["config"].exists())
        self.assertTrue(paths["oof"].exists())

    def test_model_spec_records_weight_policy(self) -> None:
        spec = next(
            spec
            for spec in coarse_candidate_specs()
            if spec.family == "lightgbm" and spec.policy.kind == "official" and spec.policy.beta == 0.25
        )

        model_spec = spec.model_spec()

        self.assertEqual(model_spec.sample_weight_policy, "official_beta_0.25")
        self.assertEqual(model_spec.feature_family, "spatial_full_hardened")

    def test_fold_validation_weights_reuse_train_normalization(self) -> None:
        train_weights, valid_weights, normalization_mean = fit_fold_weights(
            train_actual=np.array([0.0, 21_600.0]),
            valid_actual=np.array([21_600.0]),
            target="kpx_group_1",
            policy=next(
                spec.policy
                for spec in coarse_candidate_specs()
                if spec.family == "lightgbm" and spec.policy.kind == "generation" and spec.policy.alpha == 1.0
            ),
        )

        np.testing.assert_allclose(train_weights, np.array([2.0 / 3.0, 4.0 / 3.0]))
        np.testing.assert_allclose(valid_weights, np.array([4.0 / 3.0]))
        self.assertEqual(normalization_mean, 1.5)

    def test_fine_and_mixed_catalogs_are_bounded(self) -> None:
        fine = fine_generation_specs(1.50)
        self.assertEqual([spec.policy.alpha for spec in fine], [1.25, 1.50, 1.75])

        mixed = mixed_candidate_specs(best_alpha=1.50, second_alpha=1.85)
        self.assertEqual(
            [(spec.policy.alpha, spec.policy.beta) for spec in mixed],
            [(1.50, 0.50), (1.50, 0.25), (1.85, 0.50)],
        )

    def test_semantic_duplicate_specs_are_removed_even_when_run_ids_differ(self) -> None:
        original = fine_generation_specs(1.50)[1]
        duplicate = replace(original, run_id="duplicate_run_id")

        deduplicated = unique_specs([original, duplicate])

        self.assertEqual(deduplicated, [original])

    def test_train_specs_skips_semantic_candidate_already_in_results(self) -> None:
        original = fine_generation_specs(1.50)[1]
        duplicate = replace(original, run_id="duplicate_run_id")

        with patch("train_gbdt_weight_sweep_v3.train_candidate") as train_candidate:
            results = train_specs(
                [duplicate],
                bundle=object(),
                output_root=None,
                existing_results=[{"spec": original}],
            )

        self.assertEqual(results, [])
        train_candidate.assert_not_called()

    def test_top_generation_alphas_deduplicates_alpha_before_ranking(self) -> None:
        summary = pd.DataFrame(
            [
                {"candidate": "a", "alpha": 2.25, "robust_score": 0.60},
                {"candidate": "a-copy", "alpha": 2.25, "robust_score": 0.59},
                {"candidate": "b", "alpha": 1.85, "robust_score": 0.58},
            ]
        )

        self.assertEqual(select_top_generation_alphas(summary), (2.25, 1.85))

    def test_top_generation_alphas_requires_two_unique_values(self) -> None:
        summary = pd.DataFrame(
            [
                {"candidate": "a", "alpha": 2.25, "robust_score": 0.60},
                {"candidate": "a-copy", "alpha": 2.25, "robust_score": 0.59},
            ]
        )

        with self.assertRaisesRegex(ValueError, "unique generation alpha"):
            select_top_generation_alphas(summary)


class WeightSweepDecisionTests(unittest.TestCase):
    def test_partial_summary_falls_back_when_alpha_185_is_absent(self) -> None:
        summary = pd.DataFrame(
            [
                {"candidate": "lgb-a", "family": "lightgbm", "weight_kind": "generation", "alpha": 1.0},
                {"candidate": "official", "family": "lightgbm", "weight_kind": "official", "alpha": None},
                {"candidate": "cat-a", "family": "catboost", "weight_kind": "generation", "alpha": 2.25},
            ]
        )

        self.assertEqual(
            select_distribution_anchors(summary),
            {"lightgbm": "lgb-a", "catboost": "cat-a"},
        )

    def test_nested_summary_is_json_safe(self) -> None:
        payload = json_safe_payload({"winner": {"beta": float("nan")}})

        self.assertIsNone(payload["winner"]["beta"])
        json.dumps(payload, allow_nan=False)

    def test_partial_summary_orders_only_available_families(self) -> None:
        self.assertEqual(
            ordered_winner_families({"lightgbm": {"candidate": "lgb-a"}}),
            ["lightgbm"],
        )

    def test_robust_score_uses_population_standard_deviation(self) -> None:
        self.assertAlmostEqual(robust_score([0.5, 0.6, 0.7]), 0.6 - 0.3 * (2 / 300) ** 0.5)

    def test_generation_winner_is_selected_per_family(self) -> None:
        summary = pd.DataFrame(
            [
                {"candidate": "lgb-a", "family": "lightgbm", "weight_kind": "generation", "alpha": 1.0, "robust_score": 0.58},
                {"candidate": "lgb-b", "family": "lightgbm", "weight_kind": "generation", "alpha": 1.5, "robust_score": 0.59},
                {"candidate": "cat-a", "family": "catboost", "weight_kind": "generation", "alpha": 1.0, "robust_score": 0.57},
                {"candidate": "official", "family": "lightgbm", "weight_kind": "official", "alpha": None, "robust_score": 0.99},
            ]
        )

        winners = select_generation_winners(summary)

        self.assertEqual(winners["lightgbm"]["candidate"], "lgb-b")
        self.assertEqual(winners["catboost"]["candidate"], "cat-a")

    def test_fine_sweep_requires_v2_anchor_robust_score(self) -> None:
        self.assertFalse(fine_sweep_allowed(0.584186, anchor_robust=0.584187))
        self.assertTrue(fine_sweep_allowed(0.584187, anchor_robust=0.584187))

    def test_distribution_audit_warns_on_five_percent_total_shift(self) -> None:
        totals = pd.DataFrame(
            [
                {"candidate": "anchor", "family": "lightgbm", "target": "__all__", "prediction_sum": 100.0},
                {"candidate": "near", "family": "lightgbm", "target": "__all__", "prediction_sum": 104.9},
                {"candidate": "far", "family": "lightgbm", "target": "__all__", "prediction_sum": 105.0},
            ]
        )

        audit = build_distribution_audit(totals, {"lightgbm": "anchor"})
        warnings = dict(zip(audit["candidate"], audit["volume_shift_warning"]))

        self.assertFalse(bool(warnings["near"]))
        self.assertTrue(bool(warnings["far"]))


if __name__ == "__main__":
    unittest.main()
