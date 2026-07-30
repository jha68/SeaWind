"""F1-only phase discovery evaluation against the frozen cycle parent."""

from __future__ import annotations

from dataclasses import asdict

import numpy as np
import pandas as pd

from .context import join_for_evaluation
from .migration import (
    direct_ficr_delta,
    ficr_transition_matrix,
    reconstructed_ficr_delta,
    target_volume_delta,
)
from .phase_prediction import (
    TargetDiscoveryEvidence,
    select_phase_target_scope,
)
from .predictions import PREDICTION_KEY
from .scoring import score_official


DAY_KEY = (
    "protocol_id",
    "target",
    "fold_id",
    "operational_day_id",
)


def _kst(series: pd.Series) -> pd.Series:
    values = pd.to_datetime(series, errors="raise")
    if values.dt.tz is None:
        return values.dt.tz_localize("Asia/Seoul")
    return values.dt.tz_convert("Asia/Seoul")


def _stage_metrics(
    parent: pd.DataFrame,
    candidate: pd.DataFrame,
) -> dict[str, object]:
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


def evaluate_phase_f1(
    prediction: pd.DataFrame,
    authorized_context: pd.DataFrame,
    restricted_labels: pd.DataFrame,
    diagnostics: pd.DataFrame,
    calibration: object,
) -> tuple[dict[str, object], pd.DataFrame, pd.DataFrame]:
    candidate_prediction = prediction.copy()
    context = authorized_context.copy()
    labels = restricted_labels.copy()
    for frame in (candidate_prediction, context, labels):
        frame["forecast_kst_dtm"] = _kst(frame["forecast_kst_dtm"])
    candidate = join_for_evaluation(
        candidate_prediction,
        context,
        labels,
    )
    parent = candidate.copy()
    parent_values = np.clip(
        parent["anchor_prediction"].to_numpy(dtype=np.float64),
        0.0,
        parent["capacity"].to_numpy(dtype=np.float64),
    )
    parent["final_prediction"] = parent_values
    parent["preclip_prediction"] = parent["anchor_prediction"]
    parent["clipping_delta"] = (
        parent["final_prediction"] - parent["preclip_prediction"]
    )

    candidate["operational_day_id"] = (
        _kst(candidate["forecast_kst_dtm"]) - pd.Timedelta(hours=1)
    ).dt.strftime("%Y-%m-%d")
    parent["operational_day_id"] = candidate["operational_day_id"]
    stage_map = diagnostics.loc[:, [*DAY_KEY, "stage_id"]].drop_duplicates()
    if stage_map.duplicated(list(DAY_KEY)).any():
        raise ValueError("duplicate F1 phase diagnostic day key")
    candidate = candidate.merge(
        stage_map,
        on=list(DAY_KEY),
        how="left",
        validate="many_to_one",
    )
    parent = parent.merge(
        stage_map,
        on=list(DAY_KEY),
        how="left",
        validate="many_to_one",
    )
    candidate["stage_id"] = candidate["stage_id"].fillna(
        "IDENTITY_BOUNDARY"
    )
    parent["stage_id"] = parent["stage_id"].fillna("IDENTITY_BOUNDARY")

    stages: dict[str, object] = {}
    for stage_id in ("F1_SCREEN", "F1_DISCOVERY", "ALL_F1"):
        if stage_id == "ALL_F1":
            candidate_stage = candidate
            parent_stage = parent
        else:
            candidate_stage = candidate.loc[
                candidate["stage_id"].eq(stage_id)
            ]
            parent_stage = parent.loc[parent["stage_id"].eq(stage_id)]
        if candidate_stage.empty:
            raise ValueError(f"F1 phase stage has no rows: {stage_id}")
        stages[stage_id] = _stage_metrics(parent_stage, candidate_stage)

    screen = candidate.loc[candidate["stage_id"].eq("F1_SCREEN")]
    screen_has_correction = bool(
        (
            screen["effective_correction"].abs()
            > float(calibration.numeric_score_tolerance)
        ).any()
    )
    discovery_candidate = candidate.loc[
        candidate["stage_id"].eq("F1_DISCOVERY")
    ]
    discovery_parent = parent.loc[parent["stage_id"].eq("F1_DISCOVERY")]
    target_evidence: list[TargetDiscoveryEvidence] = []
    target_metrics: dict[str, object] = {}
    for target in sorted(discovery_candidate["target"].astype(str).unique()):
        candidate_target = discovery_candidate.loc[
            discovery_candidate["target"].eq(target)
        ]
        parent_target = discovery_parent.loc[
            discovery_parent["target"].eq(target)
        ]
        metrics = _stage_metrics(parent_target, candidate_target)
        target_metrics[target] = metrics
        target_evidence.append(
            TargetDiscoveryEvidence(
                target=target,
                total_delta=float(metrics["total_delta"]),
                integrity_pass=True,
            )
        )
    scope = select_phase_target_scope(
        tuple(target_evidence),
        minimum_target_gain=float(calibration.minimum_material_gain),
    )
    transitions = ficr_transition_matrix(
        discovery_parent,
        discovery_candidate,
    )
    reconstructed = reconstructed_ficr_delta(transitions)
    direct = direct_ficr_delta(discovery_parent, discovery_candidate)
    if abs(reconstructed - direct) > float(
        calibration.numeric_score_tolerance
    ):
        raise ValueError("F1 phase FiCR transition reconstruction parity failed")
    volume = target_volume_delta(discovery_candidate, discovery_parent)
    report: dict[str, object] = {
        "stage_id": "F1",
        "comparison_policy": "FROZEN_CYCLE_PARENT",
        "stages": stages,
        "screen_score_enabled": screen_has_correction,
        "screen_reason": (
            "MODEL_ACTIVE"
            if screen_has_correction
            else "IDENTITY_DUE_TO_PRIOR_SUPPORT"
        ),
        "target_discovery": target_metrics,
        "target_scope_selection": {
            "target_scope": list(scope.target_scope),
            "status": scope.status,
            "minimum_target_gain": float(
                calibration.minimum_material_gain
            ),
        },
        "ficr_migration_parity": {
            "reconstructed_delta": reconstructed,
            "direct_delta": direct,
            "numeric_score_tolerance": float(
                calibration.numeric_score_tolerance
            ),
        },
        "full_prediction_key_count": int(
            candidate.loc[:, PREDICTION_KEY].drop_duplicates().shape[0]
        ),
    }
    return report, transitions, volume
