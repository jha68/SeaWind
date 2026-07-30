"""Label-free phase reconstruction and F1-only selection guards."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Sequence

import numpy as np
import pandas as pd

from .phase_model import shift_profile
from .predictions import build_phase_prediction


class PhasePredictionConfig(Protocol):
    shifts: tuple[int, ...]
    phase_weight: float


@dataclass(frozen=True)
class PhaseDayRequest:
    protocol_id: str
    target: str
    fold_id: str
    operational_day_id: str
    timestamps: tuple[pd.Timestamp, ...]
    anchor_prediction: np.ndarray
    capacity: np.ndarray
    shift_probability: np.ndarray
    source_day_count: int
    action_class_count: int
    fallback_reason: str


@dataclass(frozen=True)
class Stage1ScreenEvidence:
    stage_id: str
    protocol_id: str
    total_delta: float
    paired_bootstrap_improvement_probability: float
    complete_day_blocks: int
    score_enabled: bool
    integrity_pass: bool


@dataclass(frozen=True)
class Stage1ScreenDecision:
    outcome: str
    reason: str


@dataclass(frozen=True)
class TargetDiscoveryEvidence:
    target: str
    total_delta: float
    integrity_pass: bool


@dataclass(frozen=True)
class TargetScopeSelection:
    target_scope: tuple[str, ...]
    status: str


def phase_mix(
    anchor: np.ndarray,
    q: np.ndarray,
    shifts: Sequence[int],
) -> np.ndarray:
    values = np.asarray(anchor, dtype=np.float64)
    probability = np.asarray(q, dtype=np.float64)
    if values.shape != (24,):
        raise ValueError("phase mix requires one 24-row anchor profile")
    if probability.shape != (len(shifts),):
        raise ValueError("shift probability does not match frozen action set")
    if (
        not np.isfinite(probability).all()
        or np.any(probability < 0.0)
        or not np.isclose(probability.sum(), 1.0, rtol=0.0, atol=1e-12)
    ):
        raise ValueError("shift probability must be a finite simplex")
    shifted = np.vstack(
        [shift_profile(values, int(shift)) for shift in shifts]
    )
    return probability @ shifted


def reconstruct_phase(
    anchor: np.ndarray,
    q: np.ndarray,
    weight: float,
    shifts: Sequence[int],
) -> np.ndarray:
    if not 0.0 <= weight <= 1.0:
        raise ValueError("phase weight must be in [0, 1]")
    values = np.asarray(anchor, dtype=np.float64)
    mixed = phase_mix(values, q, shifts)
    return (1.0 - weight) * values + weight * mixed


def build_phase_day_prediction(
    request: PhaseDayRequest,
    config: PhasePredictionConfig,
) -> tuple[pd.DataFrame, dict[str, object]]:
    anchor = np.asarray(request.anchor_prediction, dtype=np.float64)
    capacity = np.asarray(request.capacity, dtype=np.float64)
    probability = np.asarray(request.shift_probability, dtype=np.float64)
    if len(request.timestamps) != 24 or anchor.shape != (24,) or capacity.shape != (
        24,
    ):
        raise ValueError("phase prediction day must have exactly 24 aligned rows")
    if request.fallback_reason != "NONE":
        probability = np.zeros(len(config.shifts), dtype=np.float64)
        probability[tuple(config.shifts).index(0)] = 1.0
    mixed = phase_mix(anchor, probability, config.shifts)
    raw = pd.DataFrame(
        {
            "protocol_id": request.protocol_id,
            "target": request.target,
            "fold_id": request.fold_id,
            "forecast_kst_dtm": request.timestamps,
            "anchor_prediction": anchor,
            "phase_mix_prediction": mixed,
            "phase_weight": config.phase_weight,
            "capacity": capacity,
        }
    )
    prediction = build_phase_prediction(raw)
    positive = probability[probability > 0.0]
    entropy = float(-np.sum(positive * np.log(positive)))
    action_probability = {
        -2: "q_advance_2h",
        -1: "q_advance_1h",
        0: "q_identity",
        1: "q_delay_1h",
        2: "q_delay_2h",
    }
    diagnostics: dict[str, object] = {
        "protocol_id": request.protocol_id,
        "target": request.target,
        "fold_id": request.fold_id,
        "operational_day_id": request.operational_day_id,
        "entropy": entropy,
        "fallback_reason": request.fallback_reason,
        "source_day_count": request.source_day_count,
        "action_class_count": request.action_class_count,
        "shift_sign_contract": "POSITIVE_DELAY_NEGATIVE_ADVANCE",
    }
    diagnostics.update(
        {
            action_probability[int(action)]: float(probability[index])
            for index, action in enumerate(config.shifts)
        }
    )
    return prediction, diagnostics


def screen_phase_candidate(
    evidence: Stage1ScreenEvidence,
    calibration: object,
    *,
    minimum_improvement_probability: float,
) -> Stage1ScreenDecision:
    if evidence.stage_id != "F1_SCREEN" or evidence.protocol_id != "nested":
        raise ValueError(
            "Stage 1 selector accepts nested F1_SCREEN evidence only"
        )
    if not evidence.integrity_pass:
        return Stage1ScreenDecision("REJECT", "INTEGRITY_FAILURE")
    if not evidence.score_enabled:
        return Stage1ScreenDecision(
            "CONTINUE_INTEGRITY_ONLY",
            "INSUFFICIENT_F1_COMPLETE_DAYS",
        )
    regression_limit = float(
        getattr(calibration, "material_regression_limit")
    )
    if evidence.total_delta < -regression_limit:
        return Stage1ScreenDecision("REJECT", "MATERIAL_REGRESSION")
    minimum_blocks = int(
        getattr(calibration, "minimum_bootstrap_day_blocks", 15)
    )
    if (
        evidence.complete_day_blocks >= minimum_blocks
        and evidence.paired_bootstrap_improvement_probability
        < minimum_improvement_probability
    ):
        return Stage1ScreenDecision(
            "REJECT",
            "BOOTSTRAP_IMPROVEMENT_PROBABILITY_TOO_LOW",
        )
    return Stage1ScreenDecision(
        "CONTINUE_TO_F1_DISCOVERY",
        "NO_MATERIAL_SCREEN_FAILURE",
    )


def select_phase_target_scope(
    evidence: tuple[TargetDiscoveryEvidence, ...],
    *,
    minimum_target_gain: float,
) -> TargetScopeSelection:
    targets = [item.target for item in evidence]
    if len(targets) != len(set(targets)):
        raise ValueError("target discovery evidence contains duplicates")
    selected = tuple(
        item.target
        for item in evidence
        if item.integrity_pass and item.total_delta >= minimum_target_gain
    )
    return TargetScopeSelection(
        target_scope=selected,
        status="CONSTRUCTION_CANDIDATE" if selected else "NOT_ELIGIBLE",
    )

