from __future__ import annotations

from evaluate_gbdt_v4_phase3 import objective_pool_decision, submit_run_id


def test_objective_candidate_enters_pool_with_diverse_positive_pair() -> None:
    decision, reasons = objective_pool_decision(
        atomic_robust_gap=0.008,
        residual_pearson=0.975,
        pair_gain=0.0002,
        positive_meta_pair_folds=2,
    )

    assert decision == "PASS"
    assert reasons == []


def test_objective_candidate_rejected_when_neither_diverse_nor_pair_gainful() -> None:
    decision, reasons = objective_pool_decision(
        atomic_robust_gap=0.008,
        residual_pearson=0.995,
        pair_gain=0.00049,
        positive_meta_pair_folds=3,
    )

    assert decision == "FAIL"
    assert "diversity_or_pair_gain" in reasons


def test_objective_candidate_rejected_when_meta_pair_is_not_temporally_positive() -> None:
    decision, reasons = objective_pool_decision(
        atomic_robust_gap=0.005,
        residual_pearson=0.97,
        pair_gain=0.001,
        positive_meta_pair_folds=1,
    )

    assert decision == "FAIL"
    assert "positive_meta_pair_folds" in reasons


def test_target_only_anchor_uses_composed_submission_alias() -> None:
    assert submit_run_id("cat_g3_genw_a275_v3") == "cat_group3_target_composed_v3"
    assert submit_run_id("xgb_g3_genw_a275_v3") == "xgb_group3_target_composed_v3"
