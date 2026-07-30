"""Pure promotion gate matrix calculation."""

from __future__ import annotations

from dataclasses import dataclass

from .calibration import GateCalibration
from .contracts import DecisionOutcome


@dataclass(frozen=True)
class CohortEvidence:
    cohort_id: str
    official_rows: int
    operational_days: int
    bootstrap_day_blocks: int


@dataclass(frozen=True)
class EvidenceBundle:
    role: str
    f2_delta: float
    f3_delta: float
    canonical_delta: float
    recent_delta: float
    worst_target_delta: float
    worst_cohort_delta: float
    target_volume_delta: float
    integrity_pass: bool
    identity_pass: bool
    chronology_pass: bool
    replay_pass: bool
    orthogonal_gain_pass: bool
    nested_combination_gain: float | None
    evidence_artifact_id: str


@dataclass(frozen=True)
class GateResult:
    gate_name: str
    metric_value: float | bool
    threshold: float | bool
    tolerance: float
    comparison: str
    pass_fail: bool
    evidence_artifact_id: str
    category: str


@dataclass(frozen=True)
class GateMatrix:
    role: str
    results: tuple[GateResult, ...]
    target_volume_delta: float


def eligible_hard_cohort(
    cohort: CohortEvidence,
    calibration: GateCalibration,
) -> bool:
    return (
        cohort.official_rows >= calibration.minimum_cohort_official_rows
        and cohort.operational_days
        >= calibration.minimum_cohort_operational_days
        and cohort.bootstrap_day_blocks
        >= calibration.minimum_bootstrap_day_blocks
    )


def _boolean_gate(
    name: str,
    value: bool,
    evidence: EvidenceBundle,
    category: str,
) -> GateResult:
    return GateResult(
        gate_name=name,
        metric_value=value,
        threshold=True,
        tolerance=0.0,
        comparison="is true",
        pass_fail=value,
        evidence_artifact_id=evidence.evidence_artifact_id,
        category=category,
    )


def _lower_bound_gate(
    name: str,
    value: float,
    threshold: float,
    tolerance: float,
    evidence: EvidenceBundle,
    category: str,
) -> GateResult:
    return GateResult(
        gate_name=name,
        metric_value=value,
        threshold=threshold,
        tolerance=tolerance,
        comparison=">=",
        pass_fail=value >= threshold,
        evidence_artifact_id=evidence.evidence_artifact_id,
        category=category,
    )


def build_gate_matrix(
    evidence: EvidenceBundle,
    calibration: GateCalibration,
) -> GateMatrix:
    nested_delta = 0.5 * evidence.f2_delta + 0.5 * evidence.f3_delta
    dual_selection_delta = (
        0.5 * evidence.canonical_delta + 0.5 * evidence.recent_delta
    )
    dual_direction = (
        evidence.canonical_delta >= -calibration.non_degradation_tolerance
        and evidence.recent_delta >= -calibration.non_degradation_tolerance
    )
    results: list[GateResult] = [
        _boolean_gate("INTEGRITY_AUDIT", evidence.integrity_pass, evidence, "INTEGRITY"),
        _boolean_gate("IDENTITY_AUDIT", evidence.identity_pass, evidence, "INTEGRITY"),
        _boolean_gate("CHRONOLOGY_AUDIT", evidence.chronology_pass, evidence, "INTEGRITY"),
        _boolean_gate("REPLAY_AUDIT", evidence.replay_pass, evidence, "REPLAY"),
        _lower_bound_gate(
            "F2_NON_DEGRADATION",
            evidence.f2_delta,
            -calibration.non_degradation_tolerance,
            calibration.non_degradation_tolerance,
            evidence,
            "DIRECTION",
        ),
        _lower_bound_gate(
            "F3_NON_DEGRADATION",
            evidence.f3_delta,
            -calibration.non_degradation_tolerance,
            calibration.non_degradation_tolerance,
            evidence,
            "DIRECTION",
        ),
        _lower_bound_gate(
            "NESTED_MATERIAL_GAIN",
            nested_delta,
            calibration.minimum_material_gain,
            calibration.bounded_upside_margin,
            evidence,
            "SCALAR_PERFORMANCE",
        ),
        _boolean_gate("DUAL_DIRECTION", dual_direction, evidence, "DIRECTION"),
        _lower_bound_gate(
            "DUAL_MATERIAL_GAIN",
            dual_selection_delta,
            calibration.minimum_material_gain,
            calibration.bounded_upside_margin,
            evidence,
            "SCALAR_PERFORMANCE",
        ),
        _lower_bound_gate(
            "WORST_TARGET_GUARD",
            evidence.worst_target_delta,
            -calibration.worst_target_regression_limit,
            0.0,
            evidence,
            "COHORT",
        ),
        _lower_bound_gate(
            "WORST_COHORT_GUARD",
            evidence.worst_cohort_delta,
            -calibration.worst_cohort_regression_limit,
            0.0,
            evidence,
            "COHORT",
        ),
    ]

    absolute_volume = abs(evidence.target_volume_delta)
    if evidence.role == "BOUNDED_SPECIALIST":
        results.append(
            GateResult(
                gate_name="VOLUME_GUARD",
                metric_value=absolute_volume,
                threshold=calibration.specialist_volume_auto_limit,
                tolerance=calibration.specialist_volume_reject_limit
                - calibration.specialist_volume_auto_limit,
                comparison="<=",
                pass_fail=absolute_volume
                <= calibration.specialist_volume_auto_limit,
                evidence_artifact_id=evidence.evidence_artifact_id,
                category="VOLUME",
            )
        )
    elif evidence.role == "COMBINATION":
        results.append(
            GateResult(
                gate_name="VOLUME_GUARD",
                metric_value=absolute_volume,
                threshold=calibration.combination_volume_limit,
                tolerance=0.0,
                comparison="<=",
                pass_fail=absolute_volume <= calibration.combination_volume_limit,
                evidence_artifact_id=evidence.evidence_artifact_id,
                category="VOLUME",
            )
        )
        if evidence.nested_combination_gain is None:
            raise ValueError("combination evidence requires nested_combination_gain")
        results.append(
            _lower_bound_gate(
                "NESTED_COMBINATION_GAIN",
                evidence.nested_combination_gain,
                calibration.minimum_material_gain,
                calibration.bounded_upside_margin,
                evidence,
                "SCALAR_PERFORMANCE",
            )
        )
    elif evidence.role == "ORTHOGONAL_DIVERSITY":
        results.append(
            _boolean_gate(
                "PAIRED_ORTHOGONAL_GAIN",
                evidence.orthogonal_gain_pass,
                evidence,
                "DIVERSITY",
            )
        )
    elif evidence.role != "BASE":
        raise ValueError(f"unsupported gate role: {evidence.role}")

    return GateMatrix(
        role=evidence.role,
        results=tuple(results),
        target_volume_delta=evidence.target_volume_delta,
    )


def _scalar_shortfall(result: GateResult) -> float:
    if result.comparison == ">=":
        return float(result.threshold) - float(result.metric_value)
    if result.comparison == "<=":
        return float(result.metric_value) - float(result.threshold)
    return float("inf")


def classify_outcome(
    matrix: GateMatrix,
    calibration: GateCalibration,
) -> DecisionOutcome:
    failed = [result for result in matrix.results if not result.pass_fail]
    if not failed:
        if matrix.role == "ORTHOGONAL_DIVERSITY":
            return DecisionOutcome.ORTHOGONAL_DIVERSITY
        return DecisionOutcome.CYCLE_APPROVED
    if any(result.category == "REPLAY" for result in failed):
        return DecisionOutcome.REPLAY_FAILED
    if any(result.category == "INTEGRITY" for result in failed):
        return DecisionOutcome.INTEGRITY_FAILED
    if any(result.category in {"DIRECTION", "COHORT", "DIVERSITY"} for result in failed):
        return DecisionOutcome.REJECT
    volume_failures = [result for result in failed if result.category == "VOLUME"]
    if volume_failures:
        if matrix.role == "BOUNDED_SPECIALIST" and abs(
            matrix.target_volume_delta
        ) > calibration.specialist_volume_reject_limit:
            return DecisionOutcome.REJECT
        return DecisionOutcome.HOLD
    scalar_failures = [
        result for result in failed if result.category == "SCALAR_PERFORMANCE"
    ]
    if (
        len(scalar_failures) == 1
        and len(failed) == 1
        and _scalar_shortfall(scalar_failures[0])
        <= calibration.bounded_upside_margin
    ):
        return DecisionOutcome.BOUNDED_UPSIDE
    return DecisionOutcome.REJECT

