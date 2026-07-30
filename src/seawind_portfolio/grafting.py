"""Label-free G1 diversity graft construction and F1-only selection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd

from .predictions import (
    PREDICTION_KEY,
    build_additive_prediction,
    validate_prediction_core,
)

FROZEN_GRAFT_WEIGHTS = (0.0, 0.1, 0.2, 0.3)
G1_TARGET = "kpx_group_1"


@dataclass(frozen=True)
class GraftEvidence:
    provider_id: str
    weight: float
    stage_id: str
    portfolio_total_delta: float
    g1_total_delta: float
    ficr_delta: float
    hard_cohort_guard_pass: bool
    provider_priority: int


@dataclass(frozen=True)
class GraftSelection:
    status: str
    provider_id: str | None
    weight: float | None
    reason: str
    eligible_policy_keys: tuple[str, ...]


def _key_set(frame: pd.DataFrame) -> set[tuple[object, ...]]:
    return set(
        frame.loc[:, PREDICTION_KEY].itertuples(index=False, name=None)
    )


def _validate_unique_keys(frame: pd.DataFrame, *, name: str) -> None:
    missing = sorted(set(PREDICTION_KEY) - set(frame.columns))
    if missing:
        raise ValueError(f"{name} is missing key columns: {missing}")
    if frame.loc[:, PREDICTION_KEY].isna().any().any():
        raise ValueError(f"{name} contains a missing key")
    if frame.duplicated(list(PREDICTION_KEY)).any():
        raise ValueError(f"{name} contains duplicate keys")


def graft_prediction(
    parent: pd.DataFrame,
    alternative: pd.DataFrame,
    weight: float,
    inference_context: pd.DataFrame,
) -> pd.DataFrame:
    """Apply a frozen-weight G1 graft while preserving exact non-G1 identity."""

    selected_weight = float(weight)
    if selected_weight not in FROZEN_GRAFT_WEIGHTS:
        raise ValueError(
            f"weight must be one of {FROZEN_GRAFT_WEIGHTS}, got {weight}"
        )
    validate_prediction_core(parent)
    validate_prediction_core(alternative)
    _validate_unique_keys(inference_context, name="inference context")
    if "capacity" not in inference_context:
        raise ValueError("inference context is missing capacity")

    parent_g1 = parent.loc[parent["target"].eq(G1_TARGET)].copy()
    if len(parent_g1) == 0:
        raise ValueError("parent has no G1 rows")
    alternative_targets = set(alternative["target"].astype(str))
    if alternative_targets != {G1_TARGET}:
        raise ValueError("alternative must contain G1 rows only")
    if _key_set(alternative) != _key_set(parent_g1):
        raise ValueError("alternative G1 coverage differs from parent")
    if _key_set(inference_context) != _key_set(parent):
        raise ValueError("inference context coverage differs from parent")

    alternative_values = alternative.loc[
        :, (*PREDICTION_KEY, "final_prediction")
    ].rename(columns={"final_prediction": "alternative_prediction"})
    context_values = inference_context.loc[
        :, (*PREDICTION_KEY, "capacity")
    ]
    request = parent.loc[
        :, (*PREDICTION_KEY, "final_prediction")
    ].rename(columns={"final_prediction": "anchor_prediction"})
    request["_parent_order"] = np.arange(len(request), dtype=np.int64)
    request = request.merge(
        alternative_values,
        on=list(PREDICTION_KEY),
        how="left",
        validate="one_to_one",
    ).merge(
        context_values,
        on=list(PREDICTION_KEY),
        how="inner",
        validate="one_to_one",
    )
    is_g1 = request["target"].eq(G1_TARGET).to_numpy()
    if request.loc[is_g1, "alternative_prediction"].isna().any():
        raise ValueError("alternative G1 coverage is incomplete")

    raw_correction = np.zeros(len(request), dtype=np.float64)
    raw_correction[is_g1] = (
        request.loc[is_g1, "alternative_prediction"].to_numpy(
            dtype=np.float64
        )
        - request.loc[is_g1, "anchor_prediction"].to_numpy(dtype=np.float64)
    )
    request["raw_correction"] = raw_correction
    request["bounded_correction"] = selected_weight * raw_correction
    request = request.sort_values("_parent_order", kind="mergesort")
    result = build_additive_prediction(request)

    non_target = ~result["target"].eq(G1_TARGET).to_numpy()
    if not np.array_equal(
        result.loc[non_target, "final_prediction"].to_numpy(),
        parent.loc[non_target, "final_prediction"].to_numpy(),
    ):
        raise ValueError("non-G1 identity contract failed")
    if selected_weight == 0.0 and not np.array_equal(
        result["final_prediction"].to_numpy(),
        parent["final_prediction"].to_numpy(),
    ):
        raise ValueError("zero-weight parent identity contract failed")
    return result.reset_index(drop=True)


def _within_material_band(
    evidence: Sequence[GraftEvidence],
    value_name: str,
    tolerance: float,
) -> list[GraftEvidence]:
    best = max(float(getattr(item, value_name)) for item in evidence)
    return [
        item
        for item in evidence
        if best - float(getattr(item, value_name)) < tolerance
    ]


def select_g1_survivor(
    evidence: Sequence[GraftEvidence],
    calibration: object,
) -> GraftSelection:
    """Select at most one F1 construction candidate without using F2/F3."""

    if not evidence:
        raise ValueError("G1 survivor selection requires evidence")
    if any(item.stage_id != "F1" for item in evidence):
        raise ValueError("G1 survivor selector accepts F1 evidence only")
    keys = [(item.provider_id, float(item.weight)) for item in evidence]
    if len(keys) != len(set(keys)):
        raise ValueError("duplicate G1 provider/weight evidence")
    if any(float(item.weight) not in FROZEN_GRAFT_WEIGHTS[1:] for item in evidence):
        raise ValueError("G1 evidence contains a non-frozen weight")
    tolerance = float(calibration.minimum_material_gain)
    if not np.isfinite(tolerance) or tolerance <= 0.0:
        raise ValueError("minimum_material_gain must be finite and positive")

    eligible = [
        item
        for item in evidence
        if item.hard_cohort_guard_pass
        and item.portfolio_total_delta >= tolerance
    ]
    eligible_keys = tuple(
        f"{item.provider_id}@{item.weight:.1f}"
        for item in sorted(
            eligible,
            key=lambda item: (item.provider_priority, item.weight),
        )
    )
    if not eligible:
        return GraftSelection(
            status="NOT_ELIGIBLE",
            provider_id=None,
            weight=None,
            reason="no F1 policy passed the material-gain and cohort guards",
            eligible_policy_keys=(),
        )

    contenders = _within_material_band(
        eligible,
        "portfolio_total_delta",
        tolerance,
    )
    contenders = _within_material_band(
        contenders,
        "g1_total_delta",
        tolerance,
    )
    contenders = _within_material_band(
        contenders,
        "ficr_delta",
        tolerance,
    )
    selected = min(
        contenders,
        key=lambda item: (
            float(item.weight),
            int(item.provider_priority),
            str(item.provider_id),
        ),
    )
    return GraftSelection(
        status="CONSTRUCTION_CANDIDATE",
        provider_id=selected.provider_id,
        weight=float(selected.weight),
        reason=(
            "selected from F1-only evidence using material bands, then the "
            "smaller frozen graft weight and provider priority"
        ),
        eligible_policy_keys=eligible_keys,
    )
