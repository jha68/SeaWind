"""Historical-only calibration of numerical and experimental gate thresholds."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

FAILED_ROLE_IDS = frozenset({"failed_base"})
STABLE_ROLE_IDS = frozenset(
    {
        "c1_target_limited",
        "tabm_g1_bounded",
        "residual_tabr_g1",
        "historical_phase",
        "historical_g3_adapter",
        "historical_router",
    }
)


@dataclass(frozen=True)
class ReplayPair:
    left_score: float
    right_score: float
    identical_prediction: bool


@dataclass(frozen=True)
class HistoricalRoleEvidence:
    role_id: str
    deltas: tuple[float, ...]


@dataclass(frozen=True)
class HistoricalEvidence:
    roles: tuple[HistoricalRoleEvidence, ...]
    bootstrap_deltas: tuple[float, ...]


@dataclass(frozen=True)
class GateCalibration:
    numeric_score_tolerance: float
    non_degradation_tolerance: float
    screen_negative_tolerance: float
    minimum_material_gain: float
    material_regression_limit: float
    bounded_upside_margin: float
    worst_target_regression_limit: float
    worst_cohort_regression_limit: float
    specialist_volume_auto_limit: float
    specialist_volume_reject_limit: float
    combination_volume_limit: float
    minimum_cohort_official_rows: int
    minimum_cohort_operational_days: int
    minimum_bootstrap_day_blocks: int
    uses_numeric_tolerance_for_promotion: bool

    def __post_init__(self) -> None:
        if self.uses_numeric_tolerance_for_promotion:
            raise ValueError(
                "numeric_score_tolerance cannot be reused for promotion"
            )
        if not (
            0.0
            < self.numeric_score_tolerance
            < self.non_degradation_tolerance
        ):
            raise ValueError(
                "numeric_score_tolerance must be positive and smaller than "
                "non_degradation_tolerance"
            )
        if not (
            self.non_degradation_tolerance
            < self.minimum_material_gain
            < self.material_regression_limit
        ):
            raise ValueError(
                "experimental threshold ordering does not distinguish "
                "non-degradation, material gain, and material regression"
            )
        if self.screen_negative_tolerance < self.non_degradation_tolerance:
            raise ValueError(
                "screen_negative_tolerance cannot be stricter than "
                "non_degradation_tolerance"
            )
        if not (
            0.0
            < self.specialist_volume_auto_limit
            < self.specialist_volume_reject_limit
        ):
            raise ValueError("specialist volume limits are invalid")
        if self.combination_volume_limit <= 0.0:
            raise ValueError("combination volume limit must be positive")
        if min(
            self.minimum_cohort_official_rows,
            self.minimum_cohort_operational_days,
            self.minimum_bootstrap_day_blocks,
        ) <= 0:
            raise ValueError("cohort eligibility minimums must be positive")


def calibrate_numeric_tolerance(replay_pairs: tuple[ReplayPair, ...]) -> float:
    identical = [
        abs(pair.right_score - pair.left_score)
        for pair in replay_pairs
        if pair.identical_prediction
    ]
    if not identical:
        raise ValueError("numeric calibration requires identical-prediction replay")
    if not np.isfinite(identical).all():
        raise ValueError("numeric replay difference is non-finite")
    return max(1e-15, 2.0 * max(identical))


def _role_map(
    history: HistoricalEvidence,
) -> dict[str, HistoricalRoleEvidence]:
    result: dict[str, HistoricalRoleEvidence] = {}
    for evidence in history.roles:
        if evidence.role_id in result:
            raise ValueError(f"duplicate historical evidence role: {evidence.role_id}")
        if not evidence.deltas or not np.isfinite(evidence.deltas).all():
            raise ValueError(
                f"historical role {evidence.role_id} has no finite deltas"
            )
        result[evidence.role_id] = evidence
    return result


def calibrate_experimental_thresholds(
    history: HistoricalEvidence,
) -> GateCalibration:
    roles = _role_map(history)
    if "null_replay" not in roles or "seed_replay" not in roles:
        raise ValueError("calibration requires null_replay and seed_replay roles")
    if not FAILED_ROLE_IDS.intersection(roles):
        raise ValueError("calibration requires at least one known failure role")
    if not STABLE_ROLE_IDS.intersection(roles):
        raise ValueError("calibration requires at least one known stable role")
    if not history.bootstrap_deltas or not np.isfinite(
        history.bootstrap_deltas
    ).all():
        raise ValueError("calibration requires finite paired bootstrap deltas")

    null_pairs = tuple(
        ReplayPair(0.0, float(delta), identical_prediction=True)
        for delta in roles["null_replay"].deltas
    )
    numeric = calibrate_numeric_tolerance(null_pairs)
    seed_abs = np.abs(np.asarray(roles["seed_replay"].deltas, dtype=np.float64))
    non_degradation = max(5e-5, float(np.quantile(seed_abs, 0.95)))
    bootstrap_abs = np.abs(
        np.asarray(history.bootstrap_deltas, dtype=np.float64)
    )
    screen_negative = max(
        non_degradation,
        float(np.quantile(bootstrap_abs, 0.95)),
    )
    stable_positive = [
        delta
        for role_id in STABLE_ROLE_IDS.intersection(roles)
        for delta in roles[role_id].deltas
        if delta > 0.0
    ]
    minimum_material = max(
        0.0003,
        non_degradation * 2.0,
        float(np.quantile(stable_positive, 0.25))
        if stable_positive
        else 0.0,
    )
    failure_magnitude = [
        abs(delta)
        for role_id in FAILED_ROLE_IDS.intersection(roles)
        for delta in roles[role_id].deltas
        if delta < 0.0
    ]
    material_regression = max(
        0.001,
        minimum_material * 2.0,
        float(np.quantile(failure_magnitude, 0.25)),
    )
    if numeric >= non_degradation:
        raise ValueError(
            "numeric replay noise is too large to separate from experimental "
            "non-degradation"
        )
    return GateCalibration(
        numeric_score_tolerance=numeric,
        non_degradation_tolerance=non_degradation,
        screen_negative_tolerance=screen_negative,
        minimum_material_gain=minimum_material,
        material_regression_limit=material_regression,
        bounded_upside_margin=0.0005,
        worst_target_regression_limit=0.001,
        worst_cohort_regression_limit=0.002,
        specialist_volume_auto_limit=0.05,
        specialist_volume_reject_limit=0.10,
        combination_volume_limit=0.05,
        minimum_cohort_official_rows=120,
        minimum_cohort_operational_days=15,
        minimum_bootstrap_day_blocks=15,
        uses_numeric_tolerance_for_promotion=False,
    )

