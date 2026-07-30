"""Nested F2/F3 confirmation for the F1-frozen residual policy."""

from __future__ import annotations

from dataclasses import asdict
from typing import Mapping

import numpy as np
import pandas as pd

from .context import join_for_evaluation
from .migration import ficr_transition_matrix, target_volume_delta
from .residual_contract import ResidualAdapterConfig
from .residual_discovery import (
    expand_primary_prediction_to_portfolio,
    join_authorized_residual_labels,
)
from .residual_model import fit_residual_variant, predict_residual_variant
from .scoring import score_official


_AUTHORIZED_HISTORY = {
    "F2": ("F1",),
    "F3": ("F1", "F2"),
}


def authorized_history_folds(stage_id: str) -> tuple[str, ...]:
    try:
        return _AUTHORIZED_HISTORY[stage_id]
    except KeyError as error:
        raise ValueError("residual confirmation stage must be F2 or F3") from error


def _fold_suffix(frame: pd.DataFrame) -> pd.Series:
    return frame["fold_id"].astype(str).str.rsplit("-", n=1).str[-1]


def _validate_frozen_policy(
    selection: Mapping[str, object],
    config: ResidualAdapterConfig,
    *,
    expected_variant: str | None,
) -> str:
    if selection.get("status") != "SURVIVOR_FROZEN":
        raise ValueError("residual confirmation requires an F1-frozen survivor")
    variant = str(selection.get("variant", ""))
    if variant not in config.variants:
        raise ValueError("F1-frozen survivor is not in the variant catalog")
    if expected_variant is not None and variant != expected_variant:
        raise ValueError("F1-frozen survivor variant changed")
    if selection.get("target_scope") != [config.primary_target]:
        raise ValueError("F1-frozen survivor target scope changed")
    if float(selection.get("correction_cap_cf", -1.0)) != (
        config.correction_cap_cf
    ):
        raise ValueError("F1-frozen survivor correction cap changed")
    if tuple(selection.get("feature_order", ())) != config.feature_order:
        raise ValueError("F1-frozen survivor feature order changed")
    return variant


def run_residual_confirmation_stage(
    state: pd.DataFrame,
    authorized_labels: pd.DataFrame,
    config: ResidualAdapterConfig,
    selection: Mapping[str, object],
    *,
    stage_id: str,
    expected_variant: str | None = None,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Fit on authorized prior folds and predict exactly one later fold."""

    history_folds = authorized_history_folds(stage_id)
    variant = _validate_frozen_policy(
        selection,
        config,
        expected_variant=expected_variant,
    )
    label_folds = tuple(sorted(set(_fold_suffix(authorized_labels))))
    if set(label_folds) != set(history_folds):
        raise PermissionError(
            "residual labels do not match the authorized history folds"
        )
    primary = state["target"].astype(str).eq(config.primary_target)
    suffix = _fold_suffix(state)
    history_state = state.loc[
        primary & suffix.isin(history_folds)
    ].copy()
    validation_state = state.loc[suffix.eq(stage_id)].copy()
    validation_primary = validation_state.loc[
        validation_state["target"].astype(str).eq(config.primary_target)
    ].copy()
    if history_state.empty or validation_primary.empty:
        raise ValueError("residual confirmation history or validation is empty")
    history = join_authorized_residual_labels(
        history_state,
        authorized_labels,
    )
    history_max = history["forecast_kst_dtm"].max()
    validation_start = validation_primary["forecast_kst_dtm"].min()
    if history_max >= validation_start:
        raise PermissionError(
            "residual confirmation history is not strictly prior"
        )
    fit = fit_residual_variant(variant, history, config)
    primary_prediction, model_diagnostic = predict_residual_variant(
        fit,
        validation_primary,
        config,
    )
    portfolio_prediction = expand_primary_prediction_to_portfolio(
        primary_prediction,
        validation_state,
        primary_target=config.primary_target,
    )
    diagnostic = {
        **model_diagnostic,
        "stage_id": stage_id,
        "validation_stage_id": stage_id,
        "authorized_history_folds": list(history_folds),
        "history_min_timestamp": history["forecast_kst_dtm"].min().isoformat(),
        "history_max_timestamp": history_max.isoformat(),
        "validation_start": validation_start.isoformat(),
        "validation_end": (
            validation_primary["forecast_kst_dtm"].max().isoformat()
        ),
        "candidate_policy_id": str(selection["candidate_policy_id"]),
        "frozen_policy_hash": str(selection["frozen_policy_hash"]),
        "target_scope": [config.primary_target],
        "prediction_rows": int(len(portfolio_prediction)),
    }
    return portfolio_prediction, diagnostic


def _metric_delta(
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


def evaluate_residual_confirmation_stage(
    sealed_prediction: pd.DataFrame,
    authorized_context: pd.DataFrame,
    restricted_labels: pd.DataFrame,
    config: ResidualAdapterConfig,
    *,
    stage_id: str,
) -> tuple[dict[str, object], pd.DataFrame, pd.DataFrame]:
    """Score one sealed nested stage without exposing labels to the writer."""

    if stage_id not in {"F2", "F3", "canonical", "recent"}:
        raise ValueError("unknown residual evaluation stage")
    candidate = join_for_evaluation(
        sealed_prediction,
        authorized_context,
        restricted_labels,
    )
    parent = candidate.copy()
    anchor = parent["anchor_prediction"].to_numpy(dtype=np.float64)
    capacity = parent["capacity"].to_numpy(dtype=np.float64)
    parent["preclip_prediction"] = anchor
    parent["final_prediction"] = np.clip(anchor, 0.0, capacity)
    parent["effective_correction"] = 0.0
    parent["clipping_delta"] = (
        parent["final_prediction"] - parent["preclip_prediction"]
    )
    primary = candidate["target"].astype(str).eq(config.primary_target)
    identity: dict[str, object] = {}
    identity_pass = True
    for target_name in sorted(
        set(candidate["target"].astype(str)) - {config.primary_target}
    ):
        rows = candidate.loc[candidate["target"].eq(target_name)]
        max_abs = float(
            np.max(
                np.abs(
                    rows["effective_correction"].to_numpy(dtype=np.float64)
                )
            )
        )
        exact = max_abs == 0.0
        identity[target_name] = {
            "row_count": int(len(rows)),
            "max_abs_delta": max_abs,
            "exact": exact,
        }
        identity_pass &= exact
    report = {
        "stage_id": stage_id,
        "comparison_policy": "FROZEN_CYCLE_PARENT",
        "target": _metric_delta(
            parent.loc[primary],
            candidate.loc[primary],
        ),
        "portfolio": _metric_delta(parent, candidate),
        "identity_audit": identity,
        "identity_pass": identity_pass,
        "cap_hit_count": int(
            np.count_nonzero(
                np.abs(
                    candidate["raw_correction"].to_numpy(dtype=np.float64)
                )
                > np.abs(
                    candidate["bounded_correction"].to_numpy(dtype=np.float64)
                )
            )
        ),
        "mean_absolute_correction_cf": float(
            np.mean(
                np.abs(
                    candidate.loc[primary, "bounded_correction"].to_numpy(
                        dtype=np.float64
                    )
                    / candidate.loc[primary, "capacity"].to_numpy(
                        dtype=np.float64
                    )
                )
            )
        ),
    }
    transitions = ficr_transition_matrix(parent, candidate)
    transitions.insert(0, "stage_id", stage_id)
    volumes = target_volume_delta(candidate, parent)
    volumes.insert(0, "stage_id", stage_id)
    return report, transitions, volumes
