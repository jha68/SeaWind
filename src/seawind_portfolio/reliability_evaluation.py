"""Evaluator-only F1 scoring for seasonal reliability shrinkage."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from .context import join_for_evaluation
from .migration import ficr_transition_matrix, target_volume_delta
from .reliability_contract import ReliabilityConfig
from .residual_stability import build_residual_parent_control
from .scoring import score_official


@dataclass(frozen=True)
class ReliabilityF1Evidence:
    screen_target_total_delta: float
    discovery_target_total_delta: float
    discovery_portfolio_total_delta: float
    identity_pass: bool


def select_reliability_f1_survivor(
    evidence: ReliabilityF1Evidence,
    calibration: object,
) -> str:
    eligible = (
        evidence.identity_pass
        and evidence.screen_target_total_delta
        >= -float(calibration.material_regression_limit)
        and evidence.discovery_target_total_delta
        >= float(calibration.minimum_material_gain)
        and evidence.discovery_portfolio_total_delta
        >= -float(calibration.non_degradation_tolerance)
    )
    return "SURVIVOR_FROZEN" if eligible else "NOT_ELIGIBLE"


def _metrics(
    parent: pd.DataFrame,
    candidate: pd.DataFrame,
) -> dict[str, object]:
    parent_score = score_official(parent)
    candidate_score = score_official(candidate)
    return {
        "parent": asdict(parent_score),
        "candidate": asdict(candidate_score),
        "total_delta": (
            candidate_score.official_total - parent_score.official_total
        ),
        "one_minus_nmae_delta": (
            candidate_score.official_one_minus_nmae
            - parent_score.official_one_minus_nmae
        ),
        "ficr_delta": (
            candidate_score.official_ficr - parent_score.official_ficr
        ),
    }


def evaluate_reliability_f1(
    sealed_prediction: pd.DataFrame,
    authorized_context: pd.DataFrame,
    restricted_labels: pd.DataFrame,
    diagnostics: pd.DataFrame,
    calibration: object,
    config: ReliabilityConfig,
) -> tuple[dict[str, object], pd.DataFrame, pd.DataFrame]:
    candidate = join_for_evaluation(
        sealed_prediction,
        authorized_context,
        restricted_labels,
    )
    parent = join_for_evaluation(
        build_residual_parent_control(sealed_prediction),
        authorized_context,
        restricted_labels,
    )
    timestamp = pd.to_datetime(candidate["forecast_kst_dtm"], errors="raise")
    candidate["operational_day_id"] = (
        timestamp - pd.Timedelta(hours=1)
    ).dt.strftime("%Y-%m-%d")
    parent["operational_day_id"] = candidate["operational_day_id"]
    stage_map = diagnostics.loc[
        :, ["operational_day_id", "stage_id"]
    ].drop_duplicates()
    if stage_map.duplicated(["operational_day_id"]).any():
        raise ValueError("reliability diagnostic day stage is ambiguous")
    candidate = candidate.merge(
        stage_map,
        on="operational_day_id",
        how="left",
        validate="many_to_one",
    )
    parent = parent.merge(
        stage_map,
        on="operational_day_id",
        how="left",
        validate="many_to_one",
    )
    candidate["stage_id"] = candidate["stage_id"].fillna(
        "IDENTITY_CONTROL"
    )
    parent["stage_id"] = parent["stage_id"].fillna("IDENTITY_CONTROL")
    primary = candidate["target"].astype(str).eq(config.primary_target)
    screen_mask = primary & candidate["stage_id"].eq("F1_SCREEN")
    discovery_days = set(
        diagnostics.loc[
            diagnostics["stage_id"].eq("F1_DISCOVERY"),
            "operational_day_id",
        ].astype(str)
    )
    target_discovery = primary & candidate["operational_day_id"].isin(
        discovery_days
    )
    portfolio_discovery = candidate["operational_day_id"].isin(
        discovery_days
    )
    identity: dict[str, object] = {}
    identity_pass = True
    for target in config.identity_targets:
        rows = candidate.loc[candidate["target"].astype(str).eq(target)]
        max_abs = float(
            np.max(np.abs(rows["effective_correction"].to_numpy(dtype=float)))
        )
        identity[target] = {
            "row_count": int(len(rows)),
            "max_abs_delta": max_abs,
            "exact": max_abs == 0.0,
        }
        identity_pass &= max_abs == 0.0
    screen = _metrics(parent.loc[screen_mask], candidate.loc[screen_mask])
    target = _metrics(
        parent.loc[target_discovery],
        candidate.loc[target_discovery],
    )
    portfolio = _metrics(
        parent.loc[portfolio_discovery],
        candidate.loc[portfolio_discovery],
    )
    evidence = ReliabilityF1Evidence(
        screen_target_total_delta=float(screen["total_delta"]),
        discovery_target_total_delta=float(target["total_delta"]),
        discovery_portfolio_total_delta=float(portfolio["total_delta"]),
        identity_pass=identity_pass,
    )
    status = select_reliability_f1_survivor(evidence, calibration)
    report = {
        "stage_id": "F1",
        "candidate_catalog": ["SEASONAL_RELIABILITY_SHRINKAGE_V1"],
        "screen_target": screen,
        "target_discovery": target,
        "portfolio_discovery": portfolio,
        "identity_audit": identity,
        "identity_pass": identity_pass,
        "mean_reliability": float(diagnostics["reliability_mean"].mean()),
        "mean_absolute_correction_cf": float(
            np.mean(
                np.abs(
                    candidate.loc[primary, "effective_correction"].to_numpy(
                        dtype=float
                    )
                    / candidate.loc[primary, "capacity"].to_numpy(dtype=float)
                )
            )
        ),
        "selection": {
            "status": status,
            "candidate_policy_id": (
                "P1_candidate_cycle_003_reliability"
                if status == "SURVIVOR_FROZEN"
                else None
            ),
            "reason": (
                "ONLY_FROZEN_CANDIDATE_PASSED_F1"
                if status == "SURVIVOR_FROZEN"
                else "FROZEN_F1_GATE_FAILED"
            ),
        },
    }
    transition = ficr_transition_matrix(
        parent.loc[portfolio_discovery],
        candidate.loc[portfolio_discovery],
    )
    volume = target_volume_delta(
        candidate.loc[portfolio_discovery],
        parent.loc[portfolio_discovery],
    )
    return report, transition, volume
