"""Evaluator-only F1 scoring for bounded residual candidates."""

from __future__ import annotations

from dataclasses import asdict
from typing import Mapping

import numpy as np
import pandas as pd

from .context import join_for_evaluation
from .migration import ficr_transition_matrix, target_volume_delta
from .residual_contract import ResidualAdapterConfig
from .residual_discovery import (
    ResidualF1Evidence,
    select_residual_f1_survivor,
)
from .scoring import score_official


def _kst(series: pd.Series) -> pd.Series:
    values = pd.to_datetime(series, errors="raise")
    if values.dt.tz is None:
        return values.dt.tz_localize("Asia/Seoul")
    return values.dt.tz_convert("Asia/Seoul")


def _metrics(
    parent: pd.DataFrame,
    candidate: pd.DataFrame,
) -> dict[str, object]:
    if parent.empty or candidate.empty:
        return {
            "parent": None,
            "candidate": None,
            "total_delta": 0.0,
            "one_minus_nmae_delta": 0.0,
            "ficr_delta": 0.0,
        }
    parent_metrics = score_official(parent)
    candidate_metrics = score_official(candidate)
    return {
        "parent": asdict(parent_metrics),
        "candidate": asdict(candidate_metrics),
        "total_delta": (
            candidate_metrics.official_total - parent_metrics.official_total
        ),
        "one_minus_nmae_delta": (
            candidate_metrics.official_one_minus_nmae
            - parent_metrics.official_one_minus_nmae
        ),
        "ficr_delta": (
            candidate_metrics.official_ficr - parent_metrics.official_ficr
        ),
    }


def _parent(candidate: pd.DataFrame) -> pd.DataFrame:
    parent = candidate.copy()
    anchor = parent["anchor_prediction"].to_numpy(dtype=np.float64)
    capacity = parent["capacity"].to_numpy(dtype=np.float64)
    parent["preclip_prediction"] = anchor
    parent["final_prediction"] = np.clip(anchor, 0.0, capacity)
    parent["clipping_delta"] = (
        parent["final_prediction"] - parent["preclip_prediction"]
    )
    return parent


def evaluate_residual_f1(
    predictions: Mapping[str, pd.DataFrame],
    authorized_context: pd.DataFrame,
    restricted_labels: pd.DataFrame,
    diagnostics: Mapping[str, pd.DataFrame],
    calibration: object,
    config: ResidualAdapterConfig,
) -> tuple[dict[str, object], pd.DataFrame, pd.DataFrame]:
    reports: dict[str, object] = {}
    evidence: list[ResidualF1Evidence] = []
    transitions: list[pd.DataFrame] = []
    volumes: list[pd.DataFrame] = []
    for variant in config.variants:
        candidate = join_for_evaluation(
            predictions[variant],
            authorized_context,
            restricted_labels,
        )
        parent = _parent(candidate)
        candidate["forecast_kst_dtm"] = _kst(
            candidate["forecast_kst_dtm"]
        )
        parent["forecast_kst_dtm"] = candidate["forecast_kst_dtm"]
        candidate["operational_day_id"] = (
            candidate["forecast_kst_dtm"] - pd.Timedelta(hours=1)
        ).dt.strftime("%Y-%m-%d")
        parent["operational_day_id"] = candidate["operational_day_id"]
        stage_map = diagnostics[variant].loc[
            :,
            [
                "target",
                "fold_id",
                "operational_day_id",
                "stage_id",
            ],
        ].drop_duplicates()
        if stage_map.duplicated(
            ["target", "fold_id", "operational_day_id"]
        ).any():
            raise ValueError("duplicate residual F1 diagnostic day key")
        candidate = candidate.merge(
            stage_map,
            on=["target", "fold_id", "operational_day_id"],
            how="left",
            validate="many_to_one",
        )
        parent = parent.merge(
            stage_map,
            on=["target", "fold_id", "operational_day_id"],
            how="left",
            validate="many_to_one",
        )
        candidate["stage_id"] = candidate["stage_id"].fillna(
            "IDENTITY_CONTROL"
        )
        parent["stage_id"] = parent["stage_id"].fillna("IDENTITY_CONTROL")
        primary = candidate["target"].eq(config.primary_target)
        screen_mask = primary & candidate["stage_id"].eq("F1_SCREEN")
        discovery_mask = primary & candidate["stage_id"].eq("F1_DISCOVERY")
        portfolio_mask = discovery_mask | ~primary
        screen = _metrics(parent.loc[screen_mask], candidate.loc[screen_mask])
        target = _metrics(
            parent.loc[discovery_mask],
            candidate.loc[discovery_mask],
        )
        portfolio = _metrics(
            parent.loc[portfolio_mask],
            candidate.loc[portfolio_mask],
        )
        identity: dict[str, object] = {}
        identity_pass = True
        for target_name in sorted(
            set(candidate["target"].astype(str)) - {config.primary_target}
        ):
            rows = candidate.loc[candidate["target"].eq(target_name)]
            max_abs = float(
                np.max(np.abs(rows["effective_correction"].to_numpy(dtype=float)))
            )
            identity[target_name] = {
                "row_count": int(len(rows)),
                "max_abs_delta": max_abs,
                "exact": max_abs == 0.0,
            }
            identity_pass &= max_abs == 0.0
        diagnostic = diagnostics[variant]
        mean_abs = float(
            np.average(
                diagnostic["mean_absolute_correction_cf"].to_numpy(
                    dtype=np.float64
                ),
                weights=np.maximum(
                    1,
                    diagnostic.get(
                        "validation_row_count",
                        pd.Series(24, index=diagnostic.index),
                    ).to_numpy(dtype=np.float64),
                ),
            )
        )
        reports[variant] = {
            "screen_target": screen,
            "target_discovery": target,
            "portfolio_discovery": portfolio,
            "identity_audit": identity,
            "identity_pass": identity_pass,
            "mean_absolute_correction_cf": mean_abs,
        }
        evidence.append(
            ResidualF1Evidence(
                variant=variant,
                stage_id="F1",
                target=config.primary_target,
                screen_target_total_delta=float(screen["total_delta"]),
                discovery_target_total_delta=float(target["total_delta"]),
                discovery_portfolio_total_delta=float(
                    portfolio["total_delta"]
                ),
                discovery_target_ficr_delta=float(target["ficr_delta"]),
                mean_absolute_correction_cf=mean_abs,
                integrity_pass=identity_pass,
            )
        )
        transition = ficr_transition_matrix(
            parent.loc[portfolio_mask],
            candidate.loc[portfolio_mask],
        )
        transition.insert(0, "variant", variant)
        transitions.append(transition)
        volume = target_volume_delta(
            candidate.loc[portfolio_mask],
            parent.loc[portfolio_mask],
        )
        volume.insert(0, "variant", variant)
        volumes.append(volume)
    selection = select_residual_f1_survivor(tuple(evidence), calibration)
    report = {
        "stage_id": "F1",
        "comparison_policy": "FROZEN_CYCLE_PARENT",
        "primary_target": config.primary_target,
        "variants": reports,
        "selection": {
            **asdict(selection),
            "eligible_variants": list(selection.eligible_variants),
        },
        "shadow_selection_authority": False,
    }
    return (
        report,
        pd.concat(transitions, ignore_index=True),
        pd.concat(volumes, ignore_index=True),
    )
