"""Evaluator-only composition and F1 evidence for the Cycle 5 TabM base."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

import numpy as np
import pandas as pd

from .context import join_for_evaluation
from .migration import (
    direct_ficr_delta,
    ficr_transition_matrix,
    reconstructed_ficr_delta,
    target_volume_delta,
)
from .predictions import PREDICTION_KEY, build_base_prediction
from .scoring import score_official


def _normalize_protocol(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    result["protocol_id"] = result["protocol_id"].astype(str).str.lower()
    result["forecast_kst_dtm"] = pd.to_datetime(
        result["forecast_kst_dtm"], errors="raise"
    )
    if result["forecast_kst_dtm"].dt.tz is None:
        result["forecast_kst_dtm"] = result[
            "forecast_kst_dtm"
        ].dt.tz_localize("Asia/Seoul")
    else:
        result["forecast_kst_dtm"] = result[
            "forecast_kst_dtm"
        ].dt.tz_convert("Asia/Seoul")
    return result


def _key_set(frame: pd.DataFrame) -> set[tuple[object, ...]]:
    return set(
        frame.loc[:, PREDICTION_KEY].itertuples(index=False, name=None)
    )


def compose_tabm_base_policy(
    parent_prediction: pd.DataFrame,
    tabm_prediction: pd.DataFrame,
    authorized_context: pd.DataFrame,
    *,
    primary_target: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Replace the primary target only and retain exact parent identity."""

    parent = _normalize_protocol(parent_prediction)
    tabm = _normalize_protocol(tabm_prediction)
    context = _normalize_protocol(authorized_context)
    parent_required = {*PREDICTION_KEY, "prediction"}
    missing = sorted(parent_required - set(parent.columns))
    if missing:
        raise ValueError(f"parent prediction missing columns: {missing}")
    if parent.duplicated(list(PREDICTION_KEY)).any():
        raise ValueError("parent prediction contains duplicate keys")
    if _key_set(parent) != _key_set(context):
        raise ValueError("parent/context key coverage differs")

    parent_request = parent.loc[:, PREDICTION_KEY].copy()
    parent_request["model_raw_prediction"] = parent[
        "prediction"
    ].to_numpy(dtype=np.float64)
    parent_request = parent_request.merge(
        context.loc[:, (*PREDICTION_KEY, "capacity")],
        on=list(PREDICTION_KEY),
        how="inner",
        validate="one_to_one",
    )
    parent_core = build_base_prediction(parent_request)
    parent_core["anchor_prediction"] = parent_core["final_prediction"]
    parent_core["effective_correction"] = 0.0
    parent_core["fallback_reason"] = "FROZEN_PARENT_CONTROL"

    tabm_targets = set(tabm["target"].astype(str))
    if tabm_targets != {primary_target}:
        raise ValueError("TabM stage prediction must contain primary target only")
    parent_primary = parent_core.loc[
        parent_core["target"].astype(str).eq(primary_target)
    ]
    if _key_set(parent_primary) != _key_set(tabm):
        raise ValueError("TabM/parent primary key coverage differs")
    required_tabm = {
        *PREDICTION_KEY,
        "model_raw_prediction",
        "preclip_prediction",
        "final_prediction",
        "clipping_delta",
        "fallback_reason",
    }
    missing_tabm = sorted(required_tabm - set(tabm.columns))
    if missing_tabm:
        raise ValueError(f"TabM prediction missing columns: {missing_tabm}")
    replacement = tabm.loc[
        :,
        (
            *PREDICTION_KEY,
            "model_raw_prediction",
            "preclip_prediction",
            "final_prediction",
            "clipping_delta",
            "fallback_reason",
        ),
    ].rename(
        columns={
            "model_raw_prediction": "tabm_model_raw_prediction",
            "preclip_prediction": "tabm_preclip_prediction",
            "final_prediction": "tabm_final_prediction",
            "clipping_delta": "tabm_clipping_delta",
            "fallback_reason": "tabm_fallback_reason",
        }
    )
    candidate = parent_core.merge(
        replacement,
        on=list(PREDICTION_KEY),
        how="left",
        validate="one_to_one",
    )
    is_primary = candidate["target"].astype(str).eq(primary_target)
    if candidate.loc[is_primary, "tabm_final_prediction"].isna().any():
        raise ValueError("TabM primary replacement is incomplete")
    for destination, source in (
        ("model_raw_prediction", "tabm_model_raw_prediction"),
        ("preclip_prediction", "tabm_preclip_prediction"),
        ("final_prediction", "tabm_final_prediction"),
        ("clipping_delta", "tabm_clipping_delta"),
        ("fallback_reason", "tabm_fallback_reason"),
    ):
        candidate.loc[is_primary, destination] = candidate.loc[
            is_primary, source
        ].to_numpy()
    candidate["effective_correction"] = (
        candidate["final_prediction"] - candidate["anchor_prediction"]
    )
    candidate = candidate.drop(
        columns=[
            "tabm_model_raw_prediction",
            "tabm_preclip_prediction",
            "tabm_final_prediction",
            "tabm_clipping_delta",
            "tabm_fallback_reason",
        ]
    ).sort_values(list(PREDICTION_KEY), kind="mergesort", ignore_index=True)
    parent_core = parent_core.sort_values(
        list(PREDICTION_KEY), kind="mergesort", ignore_index=True
    )
    non_primary = ~candidate["target"].astype(str).eq(primary_target)
    if not np.array_equal(
        candidate.loc[non_primary, "final_prediction"].to_numpy(),
        parent_core.loc[non_primary, "final_prediction"].to_numpy(),
    ):
        raise ValueError("non-primary exact identity failed")
    return parent_core, candidate


def _metrics(
    parent: pd.DataFrame, candidate: pd.DataFrame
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


def _operational_day(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    timestamp = pd.to_datetime(
        result["forecast_kst_dtm"], errors="raise"
    )
    result["operational_day_id"] = (
        timestamp - pd.Timedelta(hours=1)
    ).dt.strftime("%Y-%m-%d")
    result["operational_hour_index"] = (timestamp.dt.hour - 1) % 24
    return result


def _complete_primary_days(
    frame: pd.DataFrame, primary_target: str
) -> tuple[str, ...]:
    primary = frame.loc[
        frame["target"].astype(str).eq(primary_target)
    ]
    complete: list[str] = []
    for day, rows in primary.groupby("operational_day_id", sort=True):
        hours = set(rows["operational_hour_index"].astype(int))
        if len(rows) == 24 and hours == set(range(24)):
            complete.append(str(day))
    return tuple(complete)


def _correlation_report(
    parent: pd.DataFrame, candidate: pd.DataFrame
) -> dict[str, float | None]:
    parent_prediction = parent["final_prediction"].to_numpy(dtype=np.float64)
    candidate_prediction = candidate["final_prediction"].to_numpy(
        dtype=np.float64
    )
    actual = parent["actual"].to_numpy(dtype=np.float64)
    parent_residual = actual - parent_prediction
    candidate_residual = actual - candidate_prediction

    def correlation(
        left: np.ndarray, right: np.ndarray, method: str
    ) -> float | None:
        if (
            len(left) < 2
            or float(np.std(left)) <= 1e-15
            or float(np.std(right)) <= 1e-15
        ):
            return None
        if method == "pearson":
            value = float(np.corrcoef(left, right)[0, 1])
        else:
            value = float(
                pd.Series(left).corr(pd.Series(right), method="spearman")
            )
        return value if np.isfinite(value) else None

    return {
        "prediction_pearson": correlation(
            parent_prediction, candidate_prediction, "pearson"
        ),
        "prediction_spearman": correlation(
            parent_prediction, candidate_prediction, "spearman"
        ),
        "residual_pearson": correlation(
            parent_residual, candidate_residual, "pearson"
        ),
        "residual_spearman": correlation(
            parent_residual, candidate_residual, "spearman"
        ),
    }


def _monthly_metrics(
    parent: pd.DataFrame, candidate: pd.DataFrame
) -> pd.DataFrame:
    parent = parent.copy()
    candidate = candidate.copy()
    parent["month"] = pd.to_datetime(parent["forecast_kst_dtm"]).dt.month
    candidate["month"] = pd.to_datetime(
        candidate["forecast_kst_dtm"]
    ).dt.month
    rows = []
    for month in sorted(parent["month"].unique()):
        parent_month = parent.loc[parent["month"].eq(month)]
        candidate_month = candidate.loc[candidate["month"].eq(month)]
        metrics = _metrics(parent_month, candidate_month)
        rows.append(
            {
                "month": int(month),
                "row_count": int(len(parent_month)),
                "total_delta": float(metrics["total_delta"]),
                "one_minus_nmae_delta": float(
                    metrics["one_minus_nmae_delta"]
                ),
                "ficr_delta": float(metrics["ficr_delta"]),
            }
        )
    return pd.DataFrame(rows)


def _graft_diagnostics(
    parent: pd.DataFrame,
    candidate: pd.DataFrame,
    *,
    primary_target: str,
    weights: tuple[float, ...],
) -> pd.DataFrame:
    rows = []
    is_primary = parent["target"].astype(str).eq(primary_target)
    parent_value = parent["final_prediction"].to_numpy(dtype=np.float64)
    candidate_value = candidate["final_prediction"].to_numpy(
        dtype=np.float64
    )
    for weight in weights:
        graft = parent.copy()
        values = parent_value.copy()
        values[is_primary.to_numpy()] = (
            parent_value[is_primary.to_numpy()]
            + float(weight)
            * (
                candidate_value[is_primary.to_numpy()]
                - parent_value[is_primary.to_numpy()]
            )
        )
        graft["final_prediction"] = values
        metrics = _metrics(parent, graft)
        primary_metrics = _metrics(
            parent.loc[is_primary], graft.loc[is_primary]
        )
        rows.append(
            {
                "weight": float(weight),
                "portfolio_total_delta": float(metrics["total_delta"]),
                "target_total_delta": float(primary_metrics["total_delta"]),
                "selection_eligible": False,
            }
        )
    return pd.DataFrame(rows)


def evaluate_tabm_f1(
    parent_prediction: pd.DataFrame,
    candidate_prediction: pd.DataFrame,
    authorized_context: pd.DataFrame,
    restricted_labels: pd.DataFrame,
    *,
    screen_complete_days: int,
    calibration: object,
    diagnostic_graft_weights: tuple[float, ...],
    primary_target: str = "kpx_group_1",
) -> tuple[dict[str, Any], dict[str, pd.DataFrame]]:
    """Release F1-only evidence after the caller has sealed the whole batch."""

    if screen_complete_days <= 0:
        raise ValueError("screen_complete_days must be positive")
    context = _normalize_protocol(authorized_context)
    labels = _normalize_protocol(restricted_labels)
    parent = _operational_day(
        join_for_evaluation(parent_prediction, context, labels)
    )
    candidate = _operational_day(
        join_for_evaluation(candidate_prediction, context, labels)
    )
    complete_days = _complete_primary_days(parent, primary_target)
    if len(complete_days) <= screen_complete_days:
        raise ValueError("F1 has insufficient complete discovery days")
    screen_days = set(complete_days[:screen_complete_days])
    discovery_days = set(complete_days[screen_complete_days:])
    primary = parent["target"].astype(str).eq(primary_target)
    screen_mask = primary & parent["operational_day_id"].isin(screen_days)
    target_discovery_mask = primary & parent["operational_day_id"].isin(
        discovery_days
    )
    portfolio_discovery_mask = parent["operational_day_id"].isin(
        discovery_days
    )
    screen = _metrics(
        parent.loc[screen_mask], candidate.loc[screen_mask]
    )
    target_discovery = _metrics(
        parent.loc[target_discovery_mask],
        candidate.loc[target_discovery_mask],
    )
    portfolio_discovery = _metrics(
        parent.loc[portfolio_discovery_mask],
        candidate.loc[portfolio_discovery_mask],
    )
    non_primary = ~primary
    identity_max_abs = float(
        np.max(
            np.abs(
                candidate.loc[non_primary, "final_prediction"].to_numpy()
                - parent.loc[non_primary, "final_prediction"].to_numpy()
            )
        )
    )
    identity_pass = identity_max_abs == 0.0
    eligible = (
        identity_pass
        and float(screen["total_delta"])
        >= -float(calibration.material_regression_limit)
        and float(target_discovery["total_delta"])
        >= float(calibration.minimum_material_gain)
        and float(portfolio_discovery["total_delta"])
        >= -float(calibration.non_degradation_tolerance)
    )
    parent_discovery = parent.loc[portfolio_discovery_mask].copy()
    candidate_discovery = candidate.loc[portfolio_discovery_mask].copy()
    transition = ficr_transition_matrix(
        parent_discovery, candidate_discovery
    )
    reconstructed = reconstructed_ficr_delta(transition)
    direct = direct_ficr_delta(parent_discovery, candidate_discovery)
    report: dict[str, Any] = {
        "stage_id": "F1",
        "primary_target": primary_target,
        "complete_operational_days": len(complete_days),
        "screen_complete_days": len(screen_days),
        "discovery_complete_days": len(discovery_days),
        "screen_target": screen,
        "target_discovery": target_discovery,
        "portfolio_discovery": portfolio_discovery,
        "identity": {
            "non_primary_row_count": int(non_primary.sum()),
            "max_abs_delta": identity_max_abs,
            "exact": identity_pass,
        },
        "correlation": _correlation_report(
            parent.loc[target_discovery_mask],
            candidate.loc[target_discovery_mask],
        ),
        "ficr_migration_parity": {
            "reconstructed_delta": reconstructed,
            "direct_delta": direct,
            "absolute_difference": abs(reconstructed - direct),
        },
        "selection": {
            "status": "SURVIVOR_FROZEN" if eligible else "NOT_ELIGIBLE",
            "integrity_pass": identity_pass,
            "screen_material_regression_pass": (
                float(screen["total_delta"])
                >= -float(calibration.material_regression_limit)
            ),
            "target_discovery_material_gain_pass": (
                float(target_discovery["total_delta"])
                >= float(calibration.minimum_material_gain)
            ),
            "portfolio_non_degradation_pass": (
                float(portfolio_discovery["total_delta"])
                >= -float(calibration.non_degradation_tolerance)
            ),
        },
        "base_volume_policy": (
            "AUDIT_ONLY_NO_SPECIALIST_5_PERCENT_HARD_GATE"
        ),
    }
    diagnostics = {
        "graft": _graft_diagnostics(
            parent_discovery,
            candidate_discovery,
            primary_target=primary_target,
            weights=diagnostic_graft_weights,
        ),
        "monthly": _monthly_metrics(
            parent.loc[target_discovery_mask],
            candidate.loc[target_discovery_mask],
        ),
        "volume": target_volume_delta(
            candidate_discovery, parent_discovery
        ),
        "transition": transition,
    }
    return report, diagnostics


def evaluate_tabm_confirmation(
    parent_prediction: pd.DataFrame,
    candidate_prediction: pd.DataFrame,
    authorized_context: pd.DataFrame,
    restricted_labels: pd.DataFrame,
    *,
    stage_id: str,
    primary_target: str = "kpx_group_1",
) -> tuple[dict[str, Any], dict[str, pd.DataFrame]]:
    """Evaluate one sealed F2/F3 candidate without changing its policy."""

    stage_id = stage_id.upper()
    if stage_id not in {"F2", "F3", "CANONICAL", "RECENT"}:
        raise ValueError(
            "confirmation stage must be F2, F3, CANONICAL, or RECENT"
        )
    context = _normalize_protocol(authorized_context)
    labels = _normalize_protocol(restricted_labels)
    parent = join_for_evaluation(parent_prediction, context, labels)
    candidate = join_for_evaluation(candidate_prediction, context, labels)
    primary = parent["target"].astype(str).eq(primary_target)
    non_primary = ~primary
    identity_max_abs = float(
        np.max(
            np.abs(
                candidate.loc[non_primary, "final_prediction"].to_numpy()
                - parent.loc[non_primary, "final_prediction"].to_numpy()
            )
        )
    )
    transition = ficr_transition_matrix(parent, candidate)
    reconstructed = reconstructed_ficr_delta(transition)
    direct = direct_ficr_delta(parent, candidate)
    report: dict[str, Any] = {
        "stage_id": stage_id,
        "primary_target": primary_target,
        "target": _metrics(
            parent.loc[primary], candidate.loc[primary]
        ),
        "portfolio": _metrics(parent, candidate),
        "identity": {
            "non_primary_row_count": int(non_primary.sum()),
            "max_abs_delta": identity_max_abs,
            "exact": identity_max_abs == 0.0,
        },
        "correlation": _correlation_report(
            parent.loc[primary], candidate.loc[primary]
        ),
        "ficr_migration_parity": {
            "reconstructed_delta": reconstructed,
            "direct_delta": direct,
            "absolute_difference": abs(reconstructed - direct),
        },
        "policy_changed_after_f1": False,
        "base_volume_policy": (
            "AUDIT_ONLY_NO_SPECIALIST_5_PERCENT_HARD_GATE"
        ),
    }
    diagnostics = {
        "monthly": _monthly_metrics(
            parent.loc[primary], candidate.loc[primary]
        ),
        "volume": target_volume_delta(candidate, parent),
        "transition": transition,
    }
    return report, diagnostics


__all__ = [
    "compose_tabm_base_policy",
    "evaluate_tabm_confirmation",
    "evaluate_tabm_f1",
]
