from __future__ import annotations

from analyze_gbdt_v4_phase2 import core_gate_decision


def passing_metrics() -> dict[str, float | int]:
    return {
        "meta_target_balanced_robust_delta": 0.0004,
        "positive_heldout_temporal_folds": 2,
        "worst_target_meta_robust_delta": -0.0002,
    }


def test_core_gate_passes_all_declared_thresholds() -> None:
    decision, reasons = core_gate_decision(
        passing_metrics(),
        full_target_balanced_robust_delta=0.0001,
        f3_delta=-0.0001,
        test_target_total_movement=0.01,
    )

    assert decision == "PASS"
    assert reasons == []


def test_core_gate_rejects_meta_gain_below_threshold() -> None:
    metrics = passing_metrics()
    metrics["meta_target_balanced_robust_delta"] = 0.00029

    decision, reasons = core_gate_decision(
        metrics,
        full_target_balanced_robust_delta=0.0001,
        f3_delta=-0.0001,
        test_target_total_movement=0.01,
    )

    assert decision == "FAIL"
    assert "meta_target_balanced_robust_delta" in reasons


def test_core_gate_rejects_distribution_movement_above_five_percent() -> None:
    decision, reasons = core_gate_decision(
        passing_metrics(),
        full_target_balanced_robust_delta=0.0001,
        f3_delta=-0.0001,
        test_target_total_movement=0.05001,
    )

    assert decision == "FAIL"
    assert "test_target_total_movement" in reasons
