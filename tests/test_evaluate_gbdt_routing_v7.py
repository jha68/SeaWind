import json

import numpy as np
import pandas as pd
import pytest

from evaluate_gbdt_routing_v7 import (
    INDEPENDENT_CONSENSUS_UNAVAILABLE,
    SAFETY_ONLY,
    actual_weighted_ficr_migration,
    arbitration_promotion_decision,
    assert_same_evaluation_keys,
    build_forward_nested_decision,
    coverage_shift_guard,
    missingness_promotion_decision,
    official_metrics_on_keys,
    pooled_confirmatory_delta,
    prediction_volume_delta,
    select_policy,
)


KEYS = ["ID", "target", "fold", "year_month"]


def _rows(policy, fold, predictions, *, route="normal", actual=None, capacity=None):
    predictions = list(predictions)
    count = len(predictions)
    actual = list(actual if actual is not None else np.full(count, 100.0))
    capacity = list(capacity if capacity is not None else np.full(count, 120.0))
    return pd.DataFrame(
        {
            "ID": [f"{fold}-{index}" for index in range(count)],
            "target": "A",
            "fold": fold,
            "year_month": "2024-01",
            "route": route,
            "policy": policy,
            "actual": actual,
            "prediction": predictions,
            "capacity": capacity,
        }
    )


@pytest.fixture
def policy_metrics():
    return pd.DataFrame(
        [
            {"policy": "anchor", "fold": fold, "official_delta": 0.0, "ficr_delta": 0.0}
            for fold in ("F1", "F2", "F3")
        ]
        + [
            {"policy": "safe", "fold": "F1", "official_delta": 0.0010, "ficr_delta": 0.0010},
            {"policy": "safe", "fold": "F2", "official_delta": 0.0008, "ficr_delta": 0.0007},
            {"policy": "safe", "fold": "F3", "official_delta": -0.0020, "ficr_delta": -0.0020},
            {"policy": "leaky", "fold": "F1", "official_delta": 0.0005, "ficr_delta": 0.0007},
            {"policy": "leaky", "fold": "F2", "official_delta": 0.1000, "ficr_delta": 0.1000},
            {"policy": "leaky", "fold": "F3", "official_delta": 0.2000, "ficr_delta": 0.2000},
        ]
    )


def test_forward_nested_selection_uses_history_only(policy_metrics):
    f2 = select_policy(policy_metrics, history_folds=("F1",), evaluation_fold="F2")
    f3 = select_policy(policy_metrics, history_folds=("F1", "F2"), evaluation_fold="F3")

    assert set(f2["selection_folds"]) == {"F1"}
    assert set(f3["selection_folds"]) == {"F1", "F2"}
    assert f2["selected_policy"] == "safe"
    assert f3["selected_policy"] == "leaky"
    assert "F3" not in f3["selection_metrics"]


def test_candidate_anchor_require_exact_keys_actual_and_capacity_on_f2_f3():
    anchor = pd.concat([_rows("anchor", "F2", [100]), _rows("anchor", "F3", [100])])
    candidate = anchor.assign(policy="candidate", prediction=101.0)
    assert_same_evaluation_keys(candidate, anchor, folds=("F2", "F3"))

    for column, value in (("ID", "other"), ("actual", 101.0), ("capacity", 121.0)):
        changed = candidate.copy()
        changed.loc[changed["fold"].eq("F3"), column] = value
        with pytest.raises(ValueError, match=column):
            assert_same_evaluation_keys(changed, anchor, folds=("F2", "F3"))


def test_f1_is_descriptive_only_for_confirmatory_metrics():
    anchor = pd.concat(
        [_rows("anchor", "F1", [100]), _rows("anchor", "F2", [100]), _rows("anchor", "F3", [100])]
    )
    candidate = anchor.assign(policy="candidate")
    candidate.loc[candidate["fold"].eq("F1"), "prediction"] = 1000

    result = pooled_confirmatory_delta(candidate, anchor)

    assert result["evaluation_folds"] == ["F2", "F3"]
    assert result["official_delta"] == pytest.approx(0.0)
    assert result["ficr_delta"] == pytest.approx(0.0)


def test_official_metric_uses_at_least_ten_percent_capacity():
    frame = _rows("candidate", "F2", [0.0, 89.0], actual=[5.0, 100.0], capacity=[100.0, 100.0])
    metrics = official_metrics_on_keys(frame, frame[KEYS])

    assert metrics["row_count"] == 1
    assert metrics["eligible_actual"] == pytest.approx(100.0)


def test_migration_delta_reconciles_actual_weighted_ficr():
    before = _rows(
        "anchor",
        "F2",
        [95.0, 93.0, 75.0],
        actual=[100.0, 100.0, 100.0],
        capacity=[100.0, 100.0, 100.0],
    )
    after = before.assign(policy="candidate", prediction=[93.0, 95.0, 95.0])

    matrix = actual_weighted_ficr_migration(before, after)
    before_metrics = official_metrics_on_keys(before, before[KEYS])
    after_metrics = official_metrics_on_keys(after, after[KEYS])

    assert set(matrix["before_class"]) == {4, 3, 0}
    assert set(matrix["after_class"]) == {4, 3}
    assert matrix["actual_weight"].sum() == pytest.approx(1.0)
    assert matrix["settlement_delta"].sum() == pytest.approx(
        after_metrics["ficr"] - before_metrics["ficr"], abs=1e-12
    )


def test_pooled_confirmatory_gate_accepts_total_or_ficr_threshold():
    anchor = pd.concat([_rows("anchor", "F2", [90]), _rows("anchor", "F3", [90])])
    candidate = anchor.assign(policy="candidate", prediction=90.0)

    by_total = pooled_confirmatory_delta(candidate, anchor, metric_overrides={"official_delta": 0.0003})
    by_ficr = pooled_confirmatory_delta(candidate, anchor, metric_overrides={"ficr_delta": 0.0006})
    below = pooled_confirmatory_delta(
        candidate,
        anchor,
        metric_overrides={"official_delta": 0.000299, "ficr_delta": 0.000599},
    )

    assert by_total["passes_pooled_threshold"] is True
    assert by_ficr["passes_pooled_threshold"] is True
    assert below["passes_pooled_threshold"] is False


def test_prediction_volume_delta_is_absolute_and_capped_at_five_percent():
    anchor = _rows("anchor", "F2", [100.0, 100.0])
    candidate = anchor.assign(policy="candidate", prediction=[105.0, 105.0])

    assert prediction_volume_delta(candidate, anchor) == pytest.approx(0.05)


def test_missingness_requires_nonnegative_f2_and_f3_and_coverage_gate():
    passing = {
        "fold_metrics": {"F2": {"official_delta": 0.0}, "F3": {"official_delta": 0.0001}},
        "pooled": {"passes_pooled_threshold": True},
        "natural_evidence_status": "PROMOTION_EVIDENCE_READY",
        "normal_prediction_parity": True,
        "synthetic_baseline_guard_pass": True,
    }
    coverage = {"block": False}
    assert missingness_promotion_decision(passing, coverage)["promote"] is True

    failing = json.loads(json.dumps(passing))
    failing["fold_metrics"]["F3"]["official_delta"] = -1e-12
    decision = missingness_promotion_decision(failing, coverage)
    assert decision["promote"] is False
    assert "F3_NONNEGATIVE" in decision["failed_gates"]


def test_arbitration_frozen_worst_target_hard_cohort_and_volume_gates():
    stage = {
        "fold_metrics": {
            "F2": {"official_delta": 0.0001},
            "F3": {"official_delta": 0.0001},
        },
        "pooled": {"passes_pooled_threshold": True},
        "normal_low_gap_parity": True,
    }
    guards = {
        "worst_target_delta": -0.001,
        "hard_cohort_ficr_delta": -0.002,
        "absolute_volume_shift": 0.05,
        "correction_cap_pass": True,
        "weight_simplex_pass": True,
        "coverage_block": False,
    }
    assert arbitration_promotion_decision(stage, guards)["promote"] is True

    for field, value in (
        ("worst_target_delta", -0.001001),
        ("hard_cohort_ficr_delta", -0.002001),
        ("absolute_volume_shift", 0.050001),
    ):
        failed = dict(guards, **{field: value})
        assert arbitration_promotion_decision(stage, failed)["promote"] is False

    assert arbitration_promotion_decision(
        {**stage, "normal_low_gap_parity": False}, guards
    )["promote"] is False

    negative_f3 = json.loads(json.dumps(stage))
    negative_f3["fold_metrics"]["F3"]["official_delta"] = -1e-12
    assert arbitration_promotion_decision(negative_f3, guards)["promote"] is False


def test_unavailable_consensus_is_a_normal_arbitration_closure():
    result = arbitration_promotion_decision(
        {"status": INDEPENDENT_CONSENSUS_UNAVAILABLE}, {}
    )

    assert result == {
        "status": INDEPENDENT_CONSENSUS_UNAVAILABLE,
        "promote": False,
        "normal_closure": True,
        "failed_gates": [],
    }


def test_coverage_guard_uses_target_route_fold_month_reference_and_absolute_or_relative_shift():
    dimensions = ["target", "route", "fold", "year_month"]
    oof = pd.DataFrame(
        [
            ["A", "normal", "F2", "2024-01", 0.50],
            ["A", "low_gap", "F2", "2024-01", 0.005],
        ],
        columns=dimensions + ["coverage"],
    )
    test = oof.copy()
    test.loc[0, "coverage"] = 0.61  # absolute warning/block
    test.loc[1, "coverage"] = 0.02  # relative shift is reference-only below 1% OOF

    result = coverage_shift_guard(oof, test)

    assert result.attrs["reference_dimensions"] == dimensions
    assert result.loc[result["route"].eq("normal"), "block"].item()
    low_gap = result.loc[result["route"].eq("low_gap")].iloc[0]
    assert low_gap["ratio_reference_only"]
    assert not low_gap["relative_warning"]
    assert result["block"].equals(result["absolute_block"] | result["relative_block"])


def test_build_decision_separates_natural_and_synthetic_and_hashes_inputs():
    all_results = {
        "natural": {"F1": {"status": SAFETY_ONLY}, "F2": {}, "F3": {}},
        "synthetic": {"F1": {}, "F2": {}, "F3": {}},
        "arbitration": {"status": INDEPENDENT_CONSENSUS_UNAVAILABLE},
    }

    decision = build_forward_nested_decision(all_results, "catalog-sha", "contract-sha")

    assert decision["catalog_hash"] == "catalog-sha"
    assert decision["contract_hash"] == "contract-sha"
    assert set(decision["score_files"]) == {"natural", "synthetic"}
    assert decision["score_files"]["natural"] != decision["score_files"]["synthetic"]
    assert decision["natural"]["F1"]["status"] == SAFETY_ONLY
    assert decision["arbitration"]["status"] == INDEPENDENT_CONSENSUS_UNAVAILABLE
