"""Frozen Canonical/Recent stability contract for the Cycle 5 TabM base."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .contracts import ExpectedPredictionSlot
from .protocols import dual_protocol_windows

DUAL_KEY = (
    "protocol_id",
    "target",
    "fold_id",
    "forecast_kst_dtm",
)


@dataclass(frozen=True)
class TabMDualRunSpec:
    protocol_id: str
    fold_id: str
    training_cutoff: pd.Timestamp
    valid_start: pd.Timestamp
    valid_end: pd.Timestamp
    gap_hours: int


def build_dual_run_specs() -> tuple[TabMDualRunSpec, ...]:
    """Return the nine predeclared post-freeze stability windows."""

    specs = tuple(
        TabMDualRunSpec(
            protocol_id=window.protocol_id,
            fold_id=window.fold_id,
            training_cutoff=window.train_end,
            valid_start=window.valid_start,
            valid_end=window.valid_end,
            gap_hours=window.train_validation_gap_hours,
        )
        for window in dual_protocol_windows()
    )
    if len(specs) != 9:
        raise ValueError("dual stability contract must contain nine windows")
    if [spec.fold_id for spec in specs] != [
        "C1",
        "C2",
        "C3",
        "C4",
        "C5",
        "R1",
        "R2",
        "R3",
        "R4",
    ]:
        raise ValueError("dual stability fold order changed")
    return specs


def _normalize_timestamp(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    timestamp = pd.to_datetime(
        result["forecast_kst_dtm"], errors="raise"
    )
    if timestamp.dt.tz is None:
        timestamp = timestamp.dt.tz_localize("Asia/Seoul")
    else:
        timestamp = timestamp.dt.tz_convert("Asia/Seoul")
    result["forecast_kst_dtm"] = timestamp
    return result


def normalize_dual_parent(
    canonical_prediction: pd.DataFrame,
    recent_prediction: pd.DataFrame,
) -> pd.DataFrame:
    """Normalize the approved Cycle 4 dual policy into an exact parent."""

    required = {*DUAL_KEY, "final_prediction"}
    parts: list[pd.DataFrame] = []
    for protocol_id, source in (
        ("canonical", canonical_prediction),
        ("recent", recent_prediction),
    ):
        missing = sorted(required - set(source.columns))
        if missing:
            raise ValueError(
                f"{protocol_id} parent missing columns: {missing}"
            )
        frame = _normalize_timestamp(source)
        if set(frame["protocol_id"].astype(str)) != {protocol_id}:
            raise ValueError(
                f"{protocol_id} parent contains another protocol"
            )
        frame = frame.loc[:, (*DUAL_KEY, "final_prediction")].rename(
            columns={"final_prediction": "prediction"}
        )
        parts.append(frame)
    parent = pd.concat(parts, ignore_index=True)
    if parent.duplicated(list(DUAL_KEY)).any():
        raise ValueError("dual parent contains duplicate canonical keys")
    return parent.sort_values(
        list(DUAL_KEY), kind="mergesort", ignore_index=True
    )


def dual_expected_slots(
    *,
    parent_policy_id: str,
    candidate_policy_id: str,
) -> tuple[ExpectedPredictionSlot, ...]:
    """Create aggregate protocol slots without preallocating artifact IDs."""

    slots: list[ExpectedPredictionSlot] = []
    for protocol_id, fold_id in (
        ("canonical", "C1,C2,C3,C4,C5"),
        ("recent", "R1,R2,R3,R4"),
    ):
        slots.extend(
            (
                ExpectedPredictionSlot(
                    candidate_policy_id=parent_policy_id,
                    protocol_id=protocol_id,
                    fold_id=fold_id,
                    target_scope=(
                        "kpx_group_1",
                        "kpx_group_2",
                        "kpx_group_3",
                    ),
                    seed_or_aggregate="frozen_parent",
                ),
                ExpectedPredictionSlot(
                    candidate_policy_id=candidate_policy_id,
                    protocol_id=protocol_id,
                    fold_id=fold_id,
                    target_scope=("kpx_group_1",),
                    seed_or_aggregate="seed_42",
                ),
            )
        )
    return tuple(slots)


__all__ = [
    "DUAL_KEY",
    "TabMDualRunSpec",
    "build_dual_run_specs",
    "dual_expected_slots",
    "normalize_dual_parent",
]
