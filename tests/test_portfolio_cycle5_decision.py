from __future__ import annotations

from types import SimpleNamespace

from build_portfolio_cycle5_decision import build_cycle5_gate_decision


def test_cycle5_negative_nested_and_dual_is_rejected_before_leaderboard() -> None:
    calibration = SimpleNamespace(
        non_degradation_tolerance=0.00005,
        minimum_material_gain=0.0007220979,
        bounded_upside_margin=0.0005,
        worst_target_regression_limit=0.001,
        worst_cohort_regression_limit=0.002,
        specialist_volume_auto_limit=0.05,
        specialist_volume_reject_limit=0.10,
        combination_volume_limit=0.05,
    )

    result = build_cycle5_gate_decision(
        f2_delta=-0.0021,
        f3_delta=0.0016,
        canonical_delta=-0.0006,
        recent_delta=-0.0025,
        worst_target_delta=-0.01,
        worst_cohort_delta=-0.02,
        target_volume_delta=0.06,
        integrity_pass=True,
        identity_pass=True,
        chronology_pass=True,
        replay_pass=True,
        evidence_artifact_id="evidence",
        calibration=calibration,
    )

    assert result["automatic_outcome"] == "REJECT"
    assert result["next_parent_policy_id"] == (
        "parent_cycle_005_exact_imported_e21730108d9f"
    )
    assert result["leaderboard_evidence_used"] is False
    assert result["promotion_sealed_before_leaderboard"] is True
    assert result["nested_mean_delta"] == 0.5 * (-0.0021 + 0.0016)
