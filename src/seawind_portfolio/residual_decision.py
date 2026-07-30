"""Pure Stage-4 decision wrapper for the bounded G1 residual specialist."""

from __future__ import annotations

from .calibration import GateCalibration
from .contracts import DecisionOutcome
from .gates import (
    EvidenceBundle,
    GateMatrix,
    build_gate_matrix,
    classify_outcome,
)


def decide_residual_policy(
    *,
    f2_portfolio_delta: float,
    f3_portfolio_delta: float,
    canonical_portfolio_delta: float,
    recent_portfolio_delta: float,
    worst_target_delta: float,
    worst_cohort_delta: float,
    target_volume_delta: float,
    integrity_pass: bool,
    identity_pass: bool,
    chronology_pass: bool,
    replay_pass: bool,
    evidence_artifact_id: str,
    calibration: GateCalibration,
) -> tuple[GateMatrix, DecisionOutcome]:
    evidence = EvidenceBundle(
        role="BOUNDED_SPECIALIST",
        f2_delta=f2_portfolio_delta,
        f3_delta=f3_portfolio_delta,
        canonical_delta=canonical_portfolio_delta,
        recent_delta=recent_portfolio_delta,
        worst_target_delta=worst_target_delta,
        worst_cohort_delta=worst_cohort_delta,
        target_volume_delta=target_volume_delta,
        integrity_pass=integrity_pass,
        identity_pass=identity_pass,
        chronology_pass=chronology_pass,
        replay_pass=replay_pass,
        orthogonal_gain_pass=False,
        nested_combination_gain=None,
        evidence_artifact_id=evidence_artifact_id,
    )
    matrix = build_gate_matrix(evidence, calibration)
    return matrix, classify_outcome(matrix, calibration)
