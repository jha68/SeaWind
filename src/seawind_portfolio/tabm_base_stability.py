"""Frozen Canonical/Recent stability contract for the Cycle 5 TabM base."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .contracts import ExpectedPredictionSlot
from .protocols import dual_protocol_windows
from .tabm_base_evaluation import (
    compose_tabm_base_policy,
    evaluate_tabm_confirmation,
)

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


def evaluate_tabm_dual_stability(
    parent_prediction: pd.DataFrame,
    candidate_prediction: pd.DataFrame,
    authorized_context: pd.DataFrame,
    restricted_labels: pd.DataFrame,
    *,
    primary_target: str,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    dict[str, object],
    dict[str, pd.DataFrame],
]:
    """Evaluate both protocols after the complete dual batch is sealed."""

    parent, candidate = compose_tabm_base_policy(
        parent_prediction,
        candidate_prediction,
        authorized_context,
        primary_target=primary_target,
    )
    protocol_reports: dict[str, object] = {}
    diagnostic_parts: dict[str, list[pd.DataFrame]] = {
        "monthly": [],
        "volume": [],
        "transition": [],
    }
    for protocol_id in ("canonical", "recent"):
        parent_protocol = parent.loc[
            parent["protocol_id"].astype(str).eq(protocol_id)
        ].copy()
        candidate_protocol = candidate.loc[
            candidate["protocol_id"].astype(str).eq(protocol_id)
        ].copy()
        context_protocol = authorized_context.loc[
            authorized_context["protocol_id"].astype(str).eq(protocol_id)
        ].copy()
        labels_protocol = restricted_labels.loc[
            restricted_labels["protocol_id"].astype(str).eq(protocol_id)
        ].copy()
        aggregate, diagnostics = evaluate_tabm_confirmation(
            parent_protocol,
            candidate_protocol,
            context_protocol,
            labels_protocol,
            stage_id=protocol_id,
            primary_target=primary_target,
        )
        fold_reports: dict[str, object] = {}
        for fold_id in sorted(
            parent_protocol["fold_id"].astype(str).unique()
        ):
            fold = parent_protocol["fold_id"].astype(str).eq(fold_id)
            candidate_fold = candidate_protocol[
                candidate_protocol["fold_id"].astype(str).eq(fold_id)
            ]
            context_fold = context_protocol[
                context_protocol["fold_id"].astype(str).eq(fold_id)
            ]
            labels_fold = labels_protocol[
                labels_protocol["fold_id"].astype(str).eq(fold_id)
            ]
            fold_report, _ = evaluate_tabm_confirmation(
                parent_protocol.loc[fold],
                candidate_fold,
                context_fold,
                labels_fold,
                stage_id=protocol_id,
                primary_target=primary_target,
            )
            fold_reports[fold_id] = {
                "target": fold_report["target"],
                "portfolio": fold_report["portfolio"],
            }
        aggregate["folds"] = fold_reports
        protocol_reports[protocol_id] = aggregate
        for role, frame in diagnostics.items():
            tagged = frame.copy()
            tagged.insert(0, "protocol_id", protocol_id)
            diagnostic_parts[role].append(tagged)
    canonical = protocol_reports["canonical"]
    recent = protocol_reports["recent"]
    report = {
        "stage_id": "DUAL_STABILITY",
        "role": "POST_FREEZE_STABILITY_GUARD",
        "independent_confirmation_count": 0,
        "primary_target": primary_target,
        "protocols": protocol_reports,
        "dual_selection": {
            "formula": "0.5 * canonical_delta + 0.5 * recent_delta",
            "target_delta": 0.5
            * (
                float(canonical["target"]["total_delta"])  # type: ignore[index]
                + float(recent["target"]["total_delta"])  # type: ignore[index]
            ),
            "portfolio_delta": 0.5
            * (
                float(canonical["portfolio"]["total_delta"])  # type: ignore[index]
                + float(recent["portfolio"]["total_delta"])  # type: ignore[index]
            ),
        },
    }
    diagnostics = {
        role: pd.concat(parts, ignore_index=True)
        for role, parts in diagnostic_parts.items()
    }
    return parent, candidate, report, diagnostics


def matched_cutoff_replay(
    nested_prediction: pd.DataFrame,
    dual_prediction: pd.DataFrame,
    *,
    fold_id: str,
    tolerance: float = 1e-10,
) -> dict[str, object]:
    """Compare independently fitted models sharing an exact training cutoff."""

    columns = (
        "model_raw_prediction",
        "preclip_prediction",
        "final_prediction",
        "clipping_delta",
    )
    key = ["target", "forecast_kst_dtm"]
    nested = _normalize_timestamp(nested_prediction)
    dual = _normalize_timestamp(dual_prediction)
    dual = dual.loc[dual["fold_id"].astype(str).eq(fold_id)]
    joined = nested.loc[:, (*key, *columns)].merge(
        dual.loc[:, (*key, *columns)],
        on=key,
        how="inner",
        suffixes=("_nested", "_dual"),
        validate="one_to_one",
    )
    if joined.empty or len(joined) != len(dual):
        raise ValueError("matched-cutoff replay key coverage differs")
    per_column = {
        column: float(
            np.max(
                np.abs(
                    joined[f"{column}_nested"].to_numpy(dtype=np.float64)
                    - joined[f"{column}_dual"].to_numpy(dtype=np.float64)
                )
            )
        )
        for column in columns
    }
    maximum = max(per_column.values())
    return {
        "fold_id": fold_id,
        "row_count": len(joined),
        "per_column_max_abs_difference": per_column,
        "max_abs_difference": maximum,
        "tolerance": float(tolerance),
        "passed": maximum <= float(tolerance),
    }


__all__ = [
    "DUAL_KEY",
    "TabMDualRunSpec",
    "build_dual_run_specs",
    "dual_expected_slots",
    "evaluate_tabm_dual_stability",
    "matched_cutoff_replay",
    "normalize_dual_parent",
]
