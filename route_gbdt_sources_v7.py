"""Teacher-blind V7 source fallback and external-consensus arbitration.

The router never combines a full-ensemble prediction with a standalone expert.
It selects or weights only LightGBM roles, replaces the frozen LightGBM slot,
caps the resulting full-prediction delta, and finally applies the production
capacity clip.
"""

from __future__ import annotations

from collections.abc import Mapping
import json
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np
import pandas as pd

from evaluate_gbdt_external_candidates_v6 import (
    LGB_SLOT_WEIGHTS,
    fixed_slot_predictions,
)
from features_gbdt_v2 import CAPACITY_KWH
from replay_gbdt_lgb_masking_v7 import REPLAY_HISTORY_FOLDS
from source_quality_gbdt_v7 import score_physical_gap


OOF_KEYS = ("target", "fold_id", "forecast_kst_dtm")
OOF_COLUMNS = (*OOF_KEYS, "actual", "prediction", "capacity")
SOURCE_STATES = frozenset({"usable", "degraded", "unusable"})
LGB_ROLES = frozenset(
    {
        "P_both_lgb",
        "P_gfs_lgb",
        "P_ldaps_lgb",
        "P_gfs_ext_lgb",
        "P_ldaps_ext_lgb",
        "P_ext_only_lgb",
    }
)
EXPERT_ROLES = LGB_ROLES.difference({"P_both_lgb"})
ANCHOR_ENSEMBLE_ROLE = "P_anchor"
ANCHOR_LGB_ROLE = "P_both_lgb"
REPLAY_PARITY_ROLE = "P_both_lgb_replay_parity"
MAX_CAP_FRACTION = 0.03
FROZEN_LGB_SLOT_WEIGHTS = MappingProxyType(
    {
        "kpx_group_1": 0.20,
        "kpx_group_2": 0.50,
        "kpx_group_3": 0.05,
    }
)
if dict(LGB_SLOT_WEIGHTS) != dict(FROZEN_LGB_SLOT_WEIGHTS):
    raise RuntimeError("legacy LGB slot weights differ from the frozen V7 contract")
SYNTHETIC_BASELINE_UNAVAILABLE = "SYNTHETIC_BASELINE_UNAVAILABLE"
INDEPENDENT_CONSENSUS_UNAVAILABLE = "INDEPENDENT_CONSENSUS_UNAVAILABLE"
LOW_CONFIDENCE = "LOW_CONFIDENCE"
READY = "READY"
ROUTING_CATALOG_PATH = (
    Path(__file__).resolve().parent / "configs" / "gbdt_v7_routing_catalog.json"
)
ARBITRATION_POLICIES = frozenset(
    {
        "SOURCE_ONLY_ARBITRATION",
        "EXTERNAL_ASSISTED_ARBITRATION",
        "FIXED_EXTERNAL_BLEND_CONTROL",
        "NEAREST_SOURCE_HARD_SWITCH",
    }
)
_TEACHER_COLUMN_TOKENS = (
    "actual",
    "label",
    "residual",
    "teacher",
    "error",
    "prediction",
    "outcome",
)


def missingness_route(
    ldaps_state: str,
    gfs_state: str,
    external_fallback_usable: bool,
) -> str:
    """Return the frozen Phase-2 LGB role for one operational state tuple."""

    if ldaps_state not in SOURCE_STATES:
        raise ValueError(f"unknown LDAPS source state: {ldaps_state!r}")
    if gfs_state not in SOURCE_STATES:
        raise ValueError(f"unknown GFS source state: {gfs_state!r}")
    if not isinstance(external_fallback_usable, (bool, np.bool_)):
        raise TypeError("external_fallback_usable must be a boolean")

    ldaps_unusable = ldaps_state == "unusable"
    gfs_unusable = gfs_state == "unusable"
    if not ldaps_unusable and not gfs_unusable:
        return ANCHOR_LGB_ROLE
    if external_fallback_usable:
        if ldaps_unusable and gfs_unusable:
            return "P_ext_only_lgb"
        if ldaps_unusable:
            return "P_gfs_ext_lgb"
        return "P_ldaps_ext_lgb"
    if ldaps_unusable and not gfs_unusable:
        return "P_gfs_lgb"
    if gfs_unusable and not ldaps_unusable:
        return "P_ldaps_lgb"
    return ANCHOR_LGB_ROLE


def select_role_prediction(
    route_roles: pd.Series,
    expert_predictions: Mapping[str, pd.Series] | pd.DataFrame,
) -> pd.Series:
    """Select exactly one LGB component prediction per row, without blending."""

    if not isinstance(route_roles, pd.Series):
        raise TypeError("route_roles must be a Series")
    if route_roles.isna().any():
        raise ValueError("route roles contain missing values")
    unknown = sorted(set(route_roles.astype(str)).difference(LGB_ROLES))
    if unknown:
        raise ValueError(f"route contains a non-LGB role: {unknown}")
    if isinstance(expert_predictions, pd.DataFrame):
        available_roles = set(expert_predictions.columns.astype(str))

        def prediction_for(role: str) -> pd.Series:
            return expert_predictions[role]

    elif isinstance(expert_predictions, Mapping):
        available_roles = {str(role) for role in expert_predictions}

        def prediction_for(role: str) -> pd.Series:
            value = expert_predictions[role]
            if not isinstance(value, pd.Series):
                raise TypeError(f"{role} prediction must be a Series")
            return value

    else:
        raise TypeError("expert_predictions must be a mapping or DataFrame")

    selected_roles = tuple(pd.unique(route_roles.astype(str)))
    missing = sorted(set(selected_roles).difference(available_roles))
    if missing:
        raise ValueError(f"selected LGB role predictions are missing: {missing}")
    result = pd.Series(np.nan, index=route_roles.index, dtype=float, name="prediction")
    for role in selected_roles:
        candidate = prediction_for(role)
        if not candidate.index.equals(route_roles.index):
            raise ValueError(f"{role} prediction index differs from route roles")
        values = pd.to_numeric(candidate, errors="coerce").to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"{role} contains a non-finite prediction")
        mask = route_roles.astype(str).eq(role)
        result.loc[mask] = values[mask.to_numpy()]
    if result.isna().any():
        raise ValueError("hard role selection left a prediction unresolved")
    return result


def _normalized_oof(frame: pd.DataFrame, label: str) -> pd.DataFrame:
    if not isinstance(frame, pd.DataFrame):
        raise TypeError(f"{label} must be a DataFrame")
    missing = set(OOF_COLUMNS).difference(frame.columns)
    if missing:
        raise ValueError(f"{label} is missing OOF columns: {sorted(missing)}")
    result = frame.copy(deep=True)
    result["forecast_kst_dtm"] = pd.to_datetime(
        result["forecast_kst_dtm"], errors="raise"
    ).astype("datetime64[us]")
    if result.duplicated(list(OOF_KEYS)).any():
        raise ValueError(f"{label} contains duplicate OOF keys")
    for column in ("actual", "prediction", "capacity"):
        values = pd.to_numeric(result[column], errors="coerce").to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"{label} contains non-finite {column}")
        result[column] = values
    expected_capacity = result["target"].map(CAPACITY_KWH)
    if expected_capacity.isna().any() or not np.array_equal(
        result["capacity"].to_numpy(dtype=float),
        expected_capacity.to_numpy(dtype=float),
    ):
        raise ValueError(f"{label} capacity differs from the frozen target capacity")
    result.sort_values(list(OOF_KEYS), kind="stable", inplace=True)
    result.reset_index(drop=True, inplace=True)
    return result


def _assert_same_oof_contract(
    reference: pd.DataFrame,
    candidate: pd.DataFrame,
    label: str,
) -> None:
    if not reference.loc[:, OOF_KEYS].equals(candidate.loc[:, OOF_KEYS]):
        raise ValueError(f"{label} OOF keys differ from the anchor")
    if not np.array_equal(
        reference["actual"].to_numpy(dtype=float),
        candidate["actual"].to_numpy(dtype=float),
    ):
        raise ValueError(f"{label} actual values differ from the anchor")
    if not np.array_equal(
        reference["capacity"].to_numpy(dtype=float),
        candidate["capacity"].to_numpy(dtype=float),
    ):
        raise ValueError(f"{label} capacity values differ from the anchor")


def _normalized_anchors(
    anchors: Mapping[str, pd.DataFrame],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not isinstance(anchors, Mapping):
        raise TypeError("anchors must be a mapping")
    missing = {ANCHOR_ENSEMBLE_ROLE, ANCHOR_LGB_ROLE}.difference(anchors)
    if missing:
        raise ValueError(f"anchors are missing roles: {sorted(missing)}")
    ensemble = _normalized_oof(anchors[ANCHOR_ENSEMBLE_ROLE], "V3 ensemble anchor")
    anchor_lgb = _normalized_oof(anchors[ANCHOR_LGB_ROLE], "V3 LGB anchor")
    if ensemble.empty:
        raise ValueError("V3 ensemble anchor has no OOF rows")
    _assert_same_oof_contract(ensemble, anchor_lgb, "V3 LGB anchor")
    prediction = ensemble["prediction"].to_numpy(dtype=float)
    capacity = ensemble["capacity"].to_numpy(dtype=float)
    if ((prediction < 0.0) | (prediction > capacity)).any():
        raise ValueError("V3 ensemble anchor prediction is outside capacity bounds")
    return ensemble, anchor_lgb


def _validated_cap_fraction(cap_fraction: float) -> float:
    if isinstance(cap_fraction, (bool, np.bool_)):
        raise TypeError("cap_fraction must be numeric")
    try:
        value = float(cap_fraction)
    except (TypeError, ValueError) as error:
        raise TypeError("cap_fraction must be numeric") from error
    if not np.isfinite(value) or value < 0.0 or value > MAX_CAP_FRACTION:
        raise ValueError("cap_fraction must be finite and in [0, 0.03]")
    return value


def lgb_slot_prediction(
    anchor_ensemble: pd.DataFrame,
    anchor_lgb: pd.DataFrame,
    routed_lgb: pd.DataFrame,
    cap_fraction: float = MAX_CAP_FRACTION,
) -> pd.DataFrame:
    """Replace only the frozen LGB slot and apply the bounded production clip."""

    cap_fraction = _validated_cap_fraction(cap_fraction)
    ensemble = _normalized_oof(anchor_ensemble, "V3 ensemble anchor")
    lgb = _normalized_oof(anchor_lgb, "V3 LGB anchor")
    routed = _normalized_oof(routed_lgb, "routed LGB")
    if ensemble.empty:
        raise ValueError("V3 ensemble anchor has no OOF rows")
    _assert_same_oof_contract(ensemble, lgb, "V3 LGB anchor")
    _assert_same_oof_contract(ensemble, routed, "routed LGB")
    anchor_prediction = ensemble["prediction"].to_numpy(dtype=float)
    capacity = ensemble["capacity"].to_numpy(dtype=float)
    if ((anchor_prediction < 0.0) | (anchor_prediction > capacity)).any():
        raise ValueError("V3 ensemble anchor prediction is outside capacity bounds")

    # This established helper performs the same-unit component replacement with
    # the immutable per-target V3 LightGBM weights. No full-ensemble expert enters
    # this calculation.
    slot_replaced = fixed_slot_predictions(
        ensemble,
        lgb,
        routed,
        slot_weights=FROZEN_LGB_SLOT_WEIGHTS,
    )
    uncapped_delta = (
        slot_replaced["prediction"].to_numpy(dtype=float) - anchor_prediction
    )
    delta_limit = cap_fraction * capacity
    bounded_delta = np.minimum(np.maximum(uncapped_delta, -delta_limit), delta_limit)
    result = slot_replaced.copy()
    result["prediction"] = np.minimum(
        np.maximum(anchor_prediction + bounded_delta, 0.0), capacity
    )
    return result


def _reject_teacher_columns(frame: pd.DataFrame, label: str) -> None:
    forbidden = [
        str(column)
        for column in frame.columns
        if any(token in str(column).lower() for token in _TEACHER_COLUMN_TOKENS)
    ]
    if forbidden:
        raise ValueError(
            f"{label} routing must remain teacher-blind; forbidden columns: "
            + ", ".join(sorted(forbidden))
        )


def _aligned_expert_series(
    anchor: pd.DataFrame,
    route_roles: pd.Series,
    expert_predictions: Mapping[str, pd.DataFrame],
) -> tuple[pd.Series, dict[str, pd.Series]]:
    if not isinstance(expert_predictions, Mapping):
        raise TypeError("expert_predictions must be a role-to-DataFrame mapping")
    invalid_roles = sorted(set(map(str, expert_predictions)).difference(EXPERT_ROLES))
    if invalid_roles:
        raise ValueError(
            "expert_predictions may contain only standalone LGB roles; "
            f"invalid={invalid_roles}"
        )
    aligned: dict[str, pd.Series] = {
        ANCHOR_LGB_ROLE: pd.Series(
            anchor["prediction"].to_numpy(dtype=float), index=anchor.index
        )
    }
    selected = set(route_roles.astype(str)).difference({ANCHOR_LGB_ROLE})
    missing_roles = sorted(selected.difference(expert_predictions))
    if missing_roles:
        raise ValueError(f"selected expert coverage is unavailable: {missing_roles}")

    for role in sorted(selected):
        expert = _normalized_oof(expert_predictions[role], role)
        _assert_same_oof_contract(anchor, expert, role)
        aligned[role] = pd.Series(
            expert["prediction"].to_numpy(dtype=float), index=anchor.index
        )
    routed = select_role_prediction(route_roles, aligned)
    return routed, aligned


def _routed_lgb_frame(
    anchor_lgb: pd.DataFrame,
    route_roles: pd.Series,
    expert_predictions: Mapping[str, pd.DataFrame],
) -> pd.DataFrame:
    routed, _ = _aligned_expert_series(
        anchor_lgb, route_roles, expert_predictions
    )
    result = anchor_lgb.copy()
    result["prediction"] = routed.to_numpy(dtype=float)
    return result


def _natural_route_rows(
    availability: pd.DataFrame,
    anchor: pd.DataFrame,
) -> pd.DataFrame:
    if not isinstance(availability, pd.DataFrame):
        raise TypeError("availability must be a DataFrame")
    _reject_teacher_columns(availability, "natural availability")
    required = {
        *OOF_KEYS,
        "source",
        "source_state",
        "external_fallback_usable",
    }
    missing = required.difference(availability.columns)
    if missing:
        raise ValueError(f"availability is missing routing columns: {sorted(missing)}")
    rows = availability.copy(deep=True)
    rows["forecast_kst_dtm"] = pd.to_datetime(
        rows["forecast_kst_dtm"], errors="raise"
    ).astype("datetime64[us]")
    rows["source"] = rows["source"].astype(str).str.upper()
    unknown_sources = sorted(set(rows["source"]).difference({"LDAPS", "GFS"}))
    if unknown_sources:
        raise ValueError(f"availability contains an unknown source: {unknown_sources}")
    if rows.duplicated([*OOF_KEYS, "source"]).any():
        raise ValueError("availability contains duplicate primary-source rows")
    if rows.empty:
        raise ValueError("availability contains no primary-source rows")
    fallback_is_boolean = rows["external_fallback_usable"].map(
        lambda value: isinstance(value, (bool, np.bool_))
    )
    if not fallback_is_boolean.all():
        raise TypeError("external_fallback_usable must be a boolean")
    external_count = rows.groupby(list(OOF_KEYS), sort=False)[
        "external_fallback_usable"
    ].nunique(dropna=False)
    if not external_count.eq(1).all():
        raise ValueError("external fallback usability conflicts across source rows")
    external = rows.groupby(list(OOF_KEYS), sort=False, as_index=False)[
        "external_fallback_usable"
    ].first()
    state_rows = rows.pivot(
        index=list(OOF_KEYS), columns="source", values="source_state"
    ).reset_index()
    if not {"LDAPS", "GFS"}.issubset(state_rows.columns) or state_rows[
        ["LDAPS", "GFS"]
    ].isna().any().any():
        raise ValueError("availability must contain exactly one LDAPS and GFS state per key")
    routed = state_rows.merge(
        external,
        on=list(OOF_KEYS),
        how="left",
        sort=False,
        validate="one_to_one",
    )
    routed.sort_values(list(OOF_KEYS), kind="stable", inplace=True)
    routed.reset_index(drop=True, inplace=True)
    if not anchor.loc[:, OOF_KEYS].equals(routed.loc[:, OOF_KEYS]):
        raise ValueError("availability OOF keys differ from anchor coverage")
    routed["route_role"] = [
        missingness_route(ldaps, gfs, external_usable)
        for ldaps, gfs, external_usable in routed[
            ["LDAPS", "GFS", "external_fallback_usable"]
        ].itertuples(index=False, name=None)
    ]
    return routed.rename(columns={"LDAPS": "ldaps_state", "GFS": "gfs_state"})


def build_natural_fallback_rows(
    availability: pd.DataFrame,
    expert_predictions: Mapping[str, pd.DataFrame],
    anchors: Mapping[str, pd.DataFrame],
) -> pd.DataFrame:
    """Build complete natural-OOF fallback rows without label-based selection."""

    ensemble, anchor_lgb = _normalized_anchors(anchors)
    routes = _natural_route_rows(availability, ensemble)
    routed_lgb = _routed_lgb_frame(
        anchor_lgb, routes["route_role"], expert_predictions
    )
    final = lgb_slot_prediction(ensemble, anchor_lgb, routed_lgb)
    result = ensemble.loc[:, [*OOF_KEYS, "actual", "capacity"]].copy()
    result["artifact_type"] = "natural_fallback"
    result["ldaps_state"] = routes["ldaps_state"].to_numpy()
    result["gfs_state"] = routes["gfs_state"].to_numpy()
    result["external_fallback_usable"] = routes[
        "external_fallback_usable"
    ].to_numpy(dtype=bool)
    result["route_role"] = routes["route_role"].to_numpy()
    result["anchor_prediction"] = ensemble["prediction"].to_numpy(dtype=float)
    result["anchor_lgb_prediction"] = anchor_lgb["prediction"].to_numpy(dtype=float)
    result["routed_lgb_prediction"] = routed_lgb["prediction"].to_numpy(dtype=float)
    result["prediction"] = final["prediction"].to_numpy(dtype=float)
    result["prediction_delta_kwh"] = (
        result["prediction"] - result["anchor_prediction"]
    )
    normal = result["route_role"].eq(ANCHOR_LGB_ROLE)
    if (
        result.loc[normal, "prediction_delta_kwh"].abs() > 1e-9
    ).any():
        raise ValueError("normal-route V3 anchor parity failed")
    return result


def _validated_replay_parity(
    anchors: Mapping[str, pd.DataFrame], anchor_lgb: pd.DataFrame
) -> pd.DataFrame:
    if REPLAY_PARITY_ROLE not in anchors:
        raise ValueError("Task 6 replay parity evidence is unavailable")
    parity = anchors[REPLAY_PARITY_ROLE]
    if not isinstance(parity, pd.DataFrame) or parity.empty:
        raise ValueError("Task 6 replay parity evidence is unavailable")
    required = {
        *OOF_KEYS,
        "actual",
        "anchor_prediction",
        "replay_prediction",
        "prediction_delta_kwh",
        "atol_kwh",
        "parity_status",
    }
    missing = required.difference(parity.columns)
    if missing:
        raise ValueError(f"Task 6 replay parity is missing columns: {sorted(missing)}")
    result = parity.loc[:, list(required)].copy(deep=True)
    result["forecast_kst_dtm"] = pd.to_datetime(
        result["forecast_kst_dtm"], errors="raise"
    ).astype("datetime64[us]")
    if result.duplicated(list(OOF_KEYS)).any():
        raise ValueError("Task 6 replay parity contains duplicate OOF keys")
    numeric_columns = (
        "actual",
        "anchor_prediction",
        "replay_prediction",
        "prediction_delta_kwh",
        "atol_kwh",
    )
    for column in numeric_columns:
        values = pd.to_numeric(result[column], errors="coerce").to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"Task 6 replay parity contains non-finite {column}")
        result[column] = values
    result.sort_values(list(OOF_KEYS), kind="stable", inplace=True)
    result.reset_index(drop=True, inplace=True)
    if not anchor_lgb.loc[:, OOF_KEYS].equals(result.loc[:, OOF_KEYS]):
        raise ValueError("Task 6 replay parity OOF keys differ from the LGB anchor")
    if not np.array_equal(
        anchor_lgb["actual"].to_numpy(dtype=float),
        result["actual"].to_numpy(dtype=float),
    ):
        raise ValueError("Task 6 replay parity actual values differ from the LGB anchor")
    if not result["parity_status"].astype(str).eq("PASS").all():
        raise ValueError("Task 6 replay parity contains a non-PASS status")
    if not np.array_equal(
        anchor_lgb["prediction"].to_numpy(dtype=float),
        result["anchor_prediction"].to_numpy(dtype=float),
    ):
        raise ValueError("Task 6 replay parity anchor prediction differs from P_both_lgb")
    atol = result["atol_kwh"].to_numpy(dtype=float)
    if not np.array_equal(atol, np.full(len(result), 1e-9, dtype=float)):
        raise ValueError("Task 6 replay parity tolerance differs from 1e-9 kWh")
    observed_delta = (
        result["replay_prediction"].to_numpy(dtype=float)
        - result["anchor_prediction"].to_numpy(dtype=float)
    )
    stored_delta = result["prediction_delta_kwh"].to_numpy(dtype=float)
    if not np.allclose(
        observed_delta,
        stored_delta,
        rtol=8.0 * np.finfo(float).eps,
        atol=0.0,
    ):
        raise ValueError("Task 6 replay parity prediction deltas do not reconcile")
    if (np.abs(observed_delta) > atol).any():
        raise ValueError("Task 6 replay parity exceeds its tolerance")
    return result


def _grid_pattern_tuple(value: object) -> tuple[tuple[str, ...], ...]:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError as error:
            raise ValueError("mask block grid_pattern is not valid JSON") from error
    if not isinstance(value, (tuple, list)):
        raise ValueError("mask block grid_pattern must be a nested sequence")
    pattern: list[tuple[str, ...]] = []
    for grids in value:
        if not isinstance(grids, (tuple, list)) or not grids:
            raise ValueError("mask block grid_pattern contains an empty hour")
        normalized = tuple(str(grid) for grid in grids)
        if any(not grid for grid in normalized) or len(set(normalized)) != len(normalized):
            raise ValueError("mask block grid_pattern contains invalid grid ids")
        pattern.append(normalized)
    return tuple(pattern)


def _expanded_mask_rows(mask_blocks: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(mask_blocks, pd.DataFrame):
        raise TypeError("mask_blocks must be a DataFrame")
    _reject_teacher_columns(mask_blocks, "synthetic mask blocks")
    required = {
        "target",
        "source",
        "prototype_fold_id",
        "block_start",
        "block_end",
        "apply_start",
        "evaluation_fold_id",
        "block_length_hours",
        "grid_pattern",
    }
    missing = required.difference(mask_blocks.columns)
    if missing:
        raise ValueError(f"mask blocks are missing routing columns: {sorted(missing)}")
    normalized_sources = mask_blocks["source"].astype(str).str.upper()
    if not normalized_sources.isin(("GFS", "LDAPS")).all():
        unknown = sorted(set(normalized_sources).difference({"GFS", "LDAPS"}))
        raise ValueError(f"mask block has an unknown source: {unknown}")
    if normalized_sources.nunique() != 1:
        raise ValueError("synthetic payload must contain exactly one masked source")

    expanded: list[dict[str, Any]] = []
    for row in mask_blocks.itertuples(index=False):
        values = row._asdict()
        source = str(values["source"]).upper()
        if source not in {"GFS", "LDAPS"}:
            raise ValueError(f"mask block has an unknown source: {source!r}")
        raw_length = values["block_length_hours"]
        if isinstance(raw_length, (bool, np.bool_)):
            raise ValueError("mask block length must be a positive integer")
        try:
            length = int(raw_length)
        except (TypeError, ValueError) as error:
            raise ValueError("mask block length must be a positive integer") from error
        if length <= 0 or float(raw_length) != float(length):
            raise ValueError("mask block length must be a positive integer")
        block_start = pd.Timestamp(values["block_start"])
        block_end = pd.Timestamp(values["block_end"])
        if pd.isna(block_start) or pd.isna(block_end):
            raise ValueError("mask block contains an invalid history timestamp")
        elapsed_hours = (block_end - block_start).total_seconds() / 3600.0 + 1.0
        if elapsed_hours != float(length):
            raise ValueError("mask block history timestamps differ from block length")
        grid_pattern = _grid_pattern_tuple(values["grid_pattern"])
        if len(grid_pattern) != length:
            raise ValueError("mask block grid_pattern differs from block length")
        prototype_fold_id = str(values["prototype_fold_id"])
        evaluation_fold_id = str(values["evaluation_fold_id"])
        evaluation_suffix = evaluation_fold_id.rsplit("-", 1)[-1]
        allowed_history = REPLAY_HISTORY_FOLDS.get(evaluation_suffix)
        if allowed_history is None or prototype_fold_id not in allowed_history:
            raise ValueError("mask block prototype falls outside evaluation history")
        external = values.get("external_fallback_usable", False)
        if not isinstance(external, (bool, np.bool_)):
            raise TypeError("external_fallback_usable must be a boolean")
        start = pd.Timestamp(values["apply_start"])
        if pd.isna(start):
            raise ValueError("mask block has an invalid apply_start")
        for offset in range(length):
            expanded.append(
                {
                    "target": str(values["target"]),
                    "fold_id": evaluation_fold_id,
                    "forecast_kst_dtm": start + pd.Timedelta(hours=offset),
                    "masked_source": source,
                    "external_fallback_usable": bool(external),
                    "prototype_fold_id": prototype_fold_id,
                    "block_start": block_start,
                    "block_end": block_end,
                    "block_length_hours": length,
                    "grid_pattern": grid_pattern,
                    "evaluation_fold_id": evaluation_fold_id,
                }
            )
    result = pd.DataFrame(expanded)
    if result.empty:
        raise ValueError("mask blocks contain no synthetic fallback rows")
    result["forecast_kst_dtm"] = pd.to_datetime(
        result["forecast_kst_dtm"], errors="raise"
    ).astype("datetime64[us]")
    if result.duplicated(list(OOF_KEYS)).any():
        raise ValueError("mask blocks overlap the same synthetic OOF key")
    result.sort_values(list(OOF_KEYS), kind="stable", inplace=True)
    result.reset_index(drop=True, inplace=True)
    return result


def _scope_oof(frame: pd.DataFrame, keys: pd.DataFrame, label: str) -> pd.DataFrame:
    scoped = keys.loc[:, OOF_KEYS].merge(
        frame,
        on=list(OOF_KEYS),
        how="left",
        sort=False,
        validate="one_to_one",
    )
    if scoped["prediction"].isna().any():
        raise ValueError(f"{label} has incomplete synthetic OOF key coverage")
    return _normalized_oof(scoped, label)


def build_synthetic_fallback_rows(
    mask_blocks: pd.DataFrame,
    expert_predictions: Mapping[str, pd.DataFrame],
    replay_predictions: pd.DataFrame,
    anchors: Mapping[str, pd.DataFrame],
) -> pd.DataFrame:
    """Build synthetic stress rows against the masked frozen-LGB replay baseline."""

    if not isinstance(replay_predictions, pd.DataFrame) or replay_predictions.empty:
        raise ValueError(SYNTHETIC_BASELINE_UNAVAILABLE)
    ensemble, anchor_lgb = _normalized_anchors(anchors)
    masks = _expanded_mask_rows(mask_blocks)
    try:
        _validated_replay_parity(anchors, anchor_lgb)
        replay = _normalized_oof(replay_predictions, "masked LGB replay")
        _assert_same_oof_contract(ensemble, replay, "masked LGB replay")
    except (TypeError, ValueError) as error:
        raise ValueError(f"{SYNTHETIC_BASELINE_UNAVAILABLE}: {error}") from error
    if "masked_source" not in replay:
        raise ValueError(f"{SYNTHETIC_BASELINE_UNAVAILABLE}: missing masked_source")
    replay["masked_source"] = replay["masked_source"].astype(str).str.upper()
    if not replay["masked_source"].isin(("GFS", "LDAPS")).all():
        raise ValueError(f"{SYNTHETIC_BASELINE_UNAVAILABLE}: invalid masked source")
    if replay["masked_source"].nunique() != 1:
        raise ValueError(
            f"{SYNTHETIC_BASELINE_UNAVAILABLE}: "
            "synthetic payload must contain exactly one masked source"
        )
    mask_scope = set(
        masks[["target", "fold_id", "masked_source"]].itertuples(
            index=False, name=None
        )
    )
    replay_scope = set(
        replay[["target", "fold_id", "masked_source"]].itertuples(
            index=False, name=None
        )
    )
    if mask_scope != replay_scope:
        raise ValueError(
            f"{SYNTHETIC_BASELINE_UNAVAILABLE}: "
            "Task 6 mask block and masked prediction scopes differ"
        )
    mask_source = masks.loc[:, [*OOF_KEYS, "masked_source"]].merge(
        replay.loc[:, [*OOF_KEYS, "masked_source"]],
        on=list(OOF_KEYS),
        how="left",
        sort=False,
        validate="one_to_one",
        suffixes=("_block", "_replay"),
    )
    if mask_source["masked_source_replay"].isna().any() or not mask_source[
        "masked_source_block"
    ].equals(mask_source["masked_source_replay"]):
        raise ValueError(
            f"{SYNTHETIC_BASELINE_UNAVAILABLE}: mask/replay source mismatch"
        )

    baseline_full = lgb_slot_prediction(ensemble, anchor_lgb, replay)
    scoped_ensemble = _scope_oof(ensemble, masks, "synthetic ensemble anchor")
    scoped_lgb = _scope_oof(anchor_lgb, masks, "synthetic LGB anchor")
    scoped_replay = _scope_oof(replay, masks, "synthetic masked LGB replay")
    scoped_baseline = _scope_oof(
        baseline_full, masks, "synthetic masked slot baseline"
    )
    route_roles = pd.Series(
        [
            missingness_route(
                "usable" if source == "GFS" else "unusable",
                "unusable" if source == "GFS" else "usable",
                external,
            )
            for source, external in masks[
                ["masked_source", "external_fallback_usable"]
            ].itertuples(index=False, name=None)
        ],
        name="route_role",
    )
    selected_expert_roles = set(route_roles.astype(str)).difference(
        {ANCHOR_LGB_ROLE}
    )
    if not isinstance(expert_predictions, Mapping):
        raise TypeError("expert_predictions must be a role-to-DataFrame mapping")
    invalid_expert_roles = sorted(
        set(map(str, expert_predictions)).difference(EXPERT_ROLES)
    )
    if invalid_expert_roles:
        raise ValueError(
            "expert_predictions may contain only standalone LGB roles; "
            f"invalid={invalid_expert_roles}"
        )
    missing_expert_roles = sorted(selected_expert_roles.difference(expert_predictions))
    if missing_expert_roles:
        raise ValueError(
            f"selected expert coverage is unavailable: {missing_expert_roles}"
        )
    scoped_experts: dict[str, pd.DataFrame] = {}
    for role in sorted(selected_expert_roles):
        full_expert = _normalized_oof(expert_predictions[role], role)
        _assert_same_oof_contract(anchor_lgb, full_expert, role)
        scoped_experts[role] = _scope_oof(
            full_expert, masks, f"synthetic {role}"
        )
    routed_lgb = _routed_lgb_frame(
        scoped_lgb, route_roles, scoped_experts
    )
    fallback = lgb_slot_prediction(scoped_ensemble, scoped_lgb, routed_lgb)

    result = scoped_ensemble.loc[:, [*OOF_KEYS, "actual", "capacity"]].copy()
    result["artifact_type"] = "synthetic_fallback"
    result["masked_source"] = masks["masked_source"].to_numpy()
    for provenance_column in (
        "prototype_fold_id",
        "block_start",
        "block_end",
        "block_length_hours",
        "grid_pattern",
        "evaluation_fold_id",
    ):
        result[provenance_column] = masks[provenance_column].to_numpy()
    result["external_fallback_usable"] = masks[
        "external_fallback_usable"
    ].to_numpy(dtype=bool)
    result["route_role"] = route_roles.to_numpy()
    result["anchor_prediction"] = scoped_ensemble["prediction"].to_numpy(dtype=float)
    result["anchor_lgb_prediction"] = scoped_lgb["prediction"].to_numpy(dtype=float)
    result["masked_replay_lgb_prediction"] = scoped_replay[
        "prediction"
    ].to_numpy(dtype=float)
    result["routed_lgb_prediction"] = routed_lgb["prediction"].to_numpy(dtype=float)
    result["masked_baseline_prediction"] = scoped_baseline[
        "prediction"
    ].to_numpy(dtype=float)
    result["prediction"] = fallback["prediction"].to_numpy(dtype=float)
    result["prediction_delta_kwh"] = (
        result["prediction"] - result["anchor_prediction"]
    )
    result["fallback_vs_masked_baseline_delta_kwh"] = (
        result["prediction"] - result["masked_baseline_prediction"]
    )
    return result


def _contract_source_families(contract: Mapping[str, Any]) -> dict[str, str]:
    if not isinstance(contract, Mapping):
        raise TypeError("source-quality contract must be a mapping")
    families = contract.get("independence_families")
    if not isinstance(families, Mapping) or not families:
        raise ValueError("source-quality contract lacks independence_families")
    lookup: dict[str, str] = {}
    for raw_family, raw_sources in families.items():
        family = str(raw_family)
        if not isinstance(raw_sources, (tuple, list)) or not raw_sources:
            raise ValueError(f"independence_family {family} has no source ids")
        for raw_source in raw_sources:
            source = str(raw_source).strip().lower()
            if not source:
                raise ValueError(f"independence_family {family} has an empty source id")
            previous = lookup.get(source)
            if previous is not None and previous != family:
                raise ValueError(
                    f"source_id {source} belongs to multiple independence_family values"
                )
            lookup[source] = family
    return lookup


def _consensus_contract(contract: Mapping[str, Any]) -> Mapping[str, Any]:
    consensus = contract.get("consensus") if isinstance(contract, Mapping) else None
    if not isinstance(consensus, Mapping):
        raise ValueError("source-quality contract lacks consensus options")
    if consensus.get("canonical_height") != "10m_uv":
        raise ValueError("consensus contract must use canonical 10m U/V")
    minimum_votes = consensus.get("minimum_independent_family_votes")
    if type(minimum_votes) is not int or minimum_votes != 2:
        raise ValueError("minimum independent family vote count must be 2")
    excluded = consensus.get("excluded_primary_vote_families")
    if not isinstance(excluded, (tuple, list)) or set(map(str, excluded)) != {
        "NOAA_GFS_FAMILY",
        "KMA_FAMILY",
    }:
        raise ValueError("consensus contract must exclude GFS and KMA primary families")
    ceiling = consensus.get("family_uv_dispersion_ceiling_mps")
    if ceiling is None:
        return consensus
    if isinstance(ceiling, (bool, np.bool_)):
        raise TypeError("family U/V dispersion ceiling must be numeric")
    try:
        ceiling_value = float(ceiling)
    except (TypeError, ValueError) as error:
        raise ValueError("family U/V dispersion ceiling is unavailable") from error
    if not np.isfinite(ceiling_value) or ceiling_value <= 0.0:
        raise ValueError("family U/V dispersion ceiling must be finite and positive")
    return consensus


def external_family_consensus(
    external_rows: pd.DataFrame,
    contract: Mapping[str, Any],
) -> pd.DataFrame:
    """Build one teacher-blind 10m U/V vote per independent external family."""

    if not isinstance(external_rows, pd.DataFrame):
        raise TypeError("external_rows must be a DataFrame")
    _reject_teacher_columns(external_rows, "external consensus")
    required = {
        *OOF_KEYS,
        "source_id",
        "provider",
        "independence_family",
        "canonical_height",
        "eligible_for_consensus",
        "u10",
        "v10",
    }
    missing = required.difference(external_rows.columns)
    if missing:
        raise ValueError(f"external consensus rows are missing columns: {sorted(missing)}")
    if external_rows.empty:
        raise ValueError("external consensus rows are empty")

    consensus_contract = _consensus_contract(contract)
    source_families = _contract_source_families(contract)
    rows = external_rows.copy(deep=True)
    rows["forecast_kst_dtm"] = pd.to_datetime(
        rows["forecast_kst_dtm"], errors="raise"
    ).astype("datetime64[us]")
    rows["source_id"] = rows["source_id"].astype(str).str.strip().str.lower()
    if rows["source_id"].str.contains("open.?meteo", case=False, regex=True).any():
        raise ValueError("Open-Meteo is forbidden from V7 external consensus")
    if rows["provider"].astype(str).str.strip().eq("").any():
        raise ValueError("external consensus provider is empty")
    if not rows["canonical_height"].astype(str).eq("10m_uv").all():
        raise ValueError("external consensus rows must use canonical 10m U/V")
    eligibility_is_boolean = rows["eligible_for_consensus"].map(
        lambda value: isinstance(value, (bool, np.bool_))
    )
    if not eligibility_is_boolean.all():
        raise TypeError("eligible_for_consensus must be a boolean")

    expected_family = rows["source_id"].map(source_families)
    if expected_family.isna().any():
        unknown = sorted(rows.loc[expected_family.isna(), "source_id"].unique())
        raise ValueError(f"external source has no independence_family: {unknown}")
    if not expected_family.equals(rows["independence_family"].astype(str)):
        raise ValueError("external source independence_family differs from the contract")

    value_columns = ["u10", "v10"]
    if "spatial_sd_ws10" in rows:
        value_columns.append("spatial_sd_ws10")
    for column in value_columns:
        rows[column] = pd.to_numeric(rows[column], errors="coerce")
    product_keys = [*OOF_KEYS, "source_id"]
    duplicated = rows.duplicated(product_keys, keep=False)
    if duplicated.any():
        for key, duplicates in rows.loc[duplicated].groupby(
            product_keys, sort=False, dropna=False
        ):
            comparison_columns = [
                "provider",
                "independence_family",
                "canonical_height",
                "eligible_for_consensus",
                *value_columns,
            ]
            if len(duplicates[comparison_columns].drop_duplicates()) > 1:
                source_id = key[-1] if isinstance(key, tuple) else key
                raise ValueError(
                    f"conflicting duplicate external source product: {source_id}"
                )
        rows = rows.drop_duplicates(product_keys, keep="first")

    base_keys = (
        rows.loc[:, OOF_KEYS]
        .drop_duplicates()
        .sort_values(list(OOF_KEYS), kind="stable")
        .reset_index(drop=True)
    )
    excluded = set(map(str, consensus_contract["excluded_primary_vote_families"]))
    eligible = rows.loc[
        rows["eligible_for_consensus"].eq(True)
        & ~rows["independence_family"].astype(str).isin(excluded)
        & rows[["u10", "v10"]].notna().all(axis=1)
    ].copy()
    aggregations: dict[str, tuple[str, str]] = {
        "u10": ("u10", "median"),
        "v10": ("v10", "median"),
    }
    if "spatial_sd_ws10" in eligible:
        aggregations["spatial_sd_ws10"] = ("spatial_sd_ws10", "median")
    family_votes = (
        eligible.groupby(
            [*OOF_KEYS, "independence_family"],
            sort=True,
            as_index=False,
            dropna=False,
        )
        .agg(**aggregations)
        .sort_values([*OOF_KEYS, "independence_family"], kind="stable")
        .reset_index(drop=True)
    )

    raw_ceiling = consensus_contract.get("family_uv_dispersion_ceiling_mps")
    ceiling = float(raw_ceiling) if raw_ceiling is not None else None
    frozen_readiness = contract.get("external_consensus", {})
    if not isinstance(frozen_readiness, Mapping):
        raise ValueError("external_consensus readiness must be a mapping")
    output: list[dict[str, Any]] = []
    grouped_votes = {
        key if isinstance(key, tuple) else (key,): group
        for key, group in family_votes.groupby(list(OOF_KEYS), sort=False)
    }
    for key in base_keys.itertuples(index=False, name=None):
        votes = grouped_votes.get(tuple(key), family_votes.iloc[0:0])
        observed_count = int(votes["independence_family"].nunique())
        target_readiness = frozen_readiness.get(str(key[0]))
        if target_readiness is not None:
            if not isinstance(target_readiness, Mapping):
                raise ValueError("target external_consensus readiness must be a mapping")
            frozen_count = target_readiness.get("independent_family_vote_count")
            frozen_state = target_readiness.get("state")
            if type(frozen_count) is not int or frozen_count < 0:
                raise ValueError("frozen independent family vote count is invalid")
            if frozen_state not in {READY, INDEPENDENT_CONSENSUS_UNAVAILABLE}:
                raise ValueError("frozen external consensus state is invalid")
            count = min(observed_count, frozen_count)
            forced_unavailable = frozen_state == INDEPENDENT_CONSENSUS_UNAVAILABLE
        else:
            count = observed_count
            forced_unavailable = False
        row: dict[str, Any] = dict(zip(OOF_KEYS, key, strict=True))
        row["independent_family_vote_count"] = count
        row["observed_independent_family_vote_count"] = observed_count
        row["family_votes"] = "|".join(
            sorted(votes["independence_family"].astype(str).unique())
        )
        if count < 2 or forced_unavailable:
            row.update(
                {
                    "consensus_u10": np.nan,
                    "consensus_v10": np.nan,
                    "consensus_spatial_sd_ws10": np.nan,
                    "family_uv_dispersion_mps": np.nan,
                    "consensus_state": INDEPENDENT_CONSENSUS_UNAVAILABLE,
                }
            )
        else:
            consensus_u = float(votes["u10"].median())
            consensus_v = float(votes["v10"].median())
            dispersion = float(
                np.hypot(
                    votes["u10"].to_numpy(dtype=float) - consensus_u,
                    votes["v10"].to_numpy(dtype=float) - consensus_v,
                ).max()
            )
            spatial_sd = (
                float(votes["spatial_sd_ws10"].median())
                if "spatial_sd_ws10" in votes
                and votes["spatial_sd_ws10"].notna().any()
                else np.nan
            )
            row.update(
                {
                    "consensus_u10": consensus_u,
                    "consensus_v10": consensus_v,
                    "consensus_spatial_sd_ws10": spatial_sd,
                    "family_uv_dispersion_mps": dispersion,
                    "consensus_state": (
                        READY
                        if ceiling is not None and dispersion <= ceiling
                        else LOW_CONFIDENCE
                    ),
                }
            )
        output.append(row)
    return pd.DataFrame(output)


def _direction_difference_deg(
    u_first: np.ndarray,
    v_first: np.ndarray,
    u_second: np.ndarray,
    v_second: np.ndarray,
) -> np.ndarray:
    first = np.degrees(np.arctan2(v_first, u_first))
    second = np.degrees(np.arctan2(v_second, u_second))
    return np.abs((first - second + 180.0) % 360.0 - 180.0)


def source_distance_to_consensus(
    source_rows: pd.DataFrame,
    consensus: pd.DataFrame,
    stage_contract: Mapping[str, Any],
) -> pd.DataFrame:
    """Score GFS and LDAPS against external consensus with frozen 10m terms."""

    if not isinstance(source_rows, pd.DataFrame) or not isinstance(
        consensus, pd.DataFrame
    ):
        raise TypeError("source_rows and consensus must be DataFrames")
    _reject_teacher_columns(source_rows, "source distance")
    _reject_teacher_columns(consensus, "external consensus distance")
    source_required = {*OOF_KEYS, "source", "u10", "v10"}
    consensus_required = {
        *OOF_KEYS,
        "consensus_u10",
        "consensus_v10",
        "consensus_state",
    }
    missing_source = source_required.difference(source_rows.columns)
    missing_consensus = consensus_required.difference(consensus.columns)
    if missing_source:
        raise ValueError(f"source distance rows are missing columns: {sorted(missing_source)}")
    if missing_consensus:
        raise ValueError(
            f"external consensus is missing columns: {sorted(missing_consensus)}"
        )
    sources = source_rows.copy(deep=True)
    external = consensus.copy(deep=True)
    for frame in (sources, external):
        frame["forecast_kst_dtm"] = pd.to_datetime(
            frame["forecast_kst_dtm"], errors="raise"
        ).astype("datetime64[us]")
    sources["source"] = sources["source"].astype(str).str.upper()
    if not sources["source"].isin(("LDAPS", "GFS")).all():
        unknown = sorted(set(sources["source"]).difference({"LDAPS", "GFS"}))
        raise ValueError(f"source distance contains an unknown source: {unknown}")
    if sources.duplicated([*OOF_KEYS, "source"]).any():
        raise ValueError("source distance contains duplicate source keys")
    if external.duplicated(list(OOF_KEYS)).any():
        raise ValueError("external consensus contains duplicate OOF keys")
    source_counts = sources.groupby(list(OOF_KEYS))["source"].nunique()
    if not source_counts.eq(2).all():
        raise ValueError("source distance requires one LDAPS and GFS row per key")
    source_keys = sources.loc[:, OOF_KEYS].drop_duplicates().sort_values(
        list(OOF_KEYS), kind="stable"
    ).reset_index(drop=True)
    consensus_keys = external.loc[:, OOF_KEYS].sort_values(
        list(OOF_KEYS), kind="stable"
    ).reset_index(drop=True)
    if not source_keys.equals(consensus_keys):
        raise ValueError("source and external consensus OOF keys differ")

    working = sources.merge(
        external,
        on=list(OOF_KEYS),
        how="left",
        sort=False,
        validate="many_to_one",
    )
    numeric_columns = ["u10", "v10", "consensus_u10", "consensus_v10"]
    for column in numeric_columns:
        working[column] = pd.to_numeric(working[column], errors="coerce")
    ready = working["consensus_state"].astype(str).eq(READY)
    if not np.isfinite(working.loc[ready, numeric_columns].to_numpy(dtype=float)).all():
        raise ValueError("READY source distance rows require finite canonical 10m U/V")
    source_speed = np.hypot(working["u10"], working["v10"])
    consensus_speed = np.hypot(
        working["consensus_u10"], working["consensus_v10"]
    )
    direction_gap = _direction_difference_deg(
        working["u10"].to_numpy(dtype=float),
        working["v10"].to_numpy(dtype=float),
        working["consensus_u10"].to_numpy(dtype=float),
        working["consensus_v10"].to_numpy(dtype=float),
    )
    minimum_speed = np.minimum(source_speed, consensus_speed)
    direction_on = minimum_speed.ge(2.0)
    working["uv_gap"] = np.hypot(
        working["u10"] - working["consensus_u10"],
        working["v10"] - working["consensus_v10"],
    )
    working["speed_gap"] = (source_speed - consensus_speed).abs()
    working["direction_gap_deg"] = direction_gap
    working["direction_on"] = direction_on
    working["direction_term"] = np.where(direction_on, direction_gap / 180.0, 0.0)
    working["minimum_wind_speed"] = minimum_speed
    if "spatial_sd_ws10" in working and "consensus_spatial_sd_ws10" in working:
        source_sd = pd.to_numeric(working["spatial_sd_ws10"], errors="coerce")
        consensus_sd = pd.to_numeric(
            working["consensus_spatial_sd_ws10"], errors="coerce"
        )
        working["dispersion_gap"] = (source_sd - consensus_sd).abs()
    else:
        working["dispersion_gap"] = np.nan
    working["gap_available"] = ready
    scored = score_physical_gap(working, stage_contract)

    detail_columns = {
        "physical_gap_score": "d",
        "active_weight_sum": "active_weight_sum",
        "direction_on": "direction_on",
        "uv_gap": "uv_gap",
        "speed_gap": "speed_gap",
        "direction_gap_deg": "direction_gap_deg",
        "dispersion_gap": "dispersion_gap",
    }
    result = source_keys.copy()
    for source in ("LDAPS", "GFS"):
        prefix = source.lower()
        selected = scored.loc[scored["source"].eq(source), [*OOF_KEYS, *detail_columns]].copy()
        selected.rename(
            columns={column: f"{prefix}_{suffix}" for column, suffix in detail_columns.items()},
            inplace=True,
        )
        result = result.merge(
            selected,
            on=list(OOF_KEYS),
            how="left",
            sort=False,
            validate="one_to_one",
        )
    result.rename(columns={"ldaps_d": "d_ldaps", "gfs_d": "d_gfs"}, inplace=True)
    return result


def _finite_nonnegative_number(value: object, label: str) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{label} must be numeric")
    try:
        numeric = float(value)
    except (TypeError, ValueError) as error:
        raise TypeError(f"{label} must be numeric") from error
    if not np.isfinite(numeric) or numeric < 0.0:
        raise ValueError(f"{label} must be finite and nonnegative")
    return numeric


def softmax_source_support(
    d_ldaps: float,
    d_gfs: float,
    temperature: float,
) -> tuple[float, float]:
    """Return stable, normalized source support from nonnegative distances."""

    ldaps = _finite_nonnegative_number(d_ldaps, "LDAPS distance")
    gfs = _finite_nonnegative_number(d_gfs, "GFS distance")
    tau = _finite_nonnegative_number(temperature, "temperature")
    if tau == 0.0:
        raise ValueError("temperature must be positive")
    logits = np.array([-ldaps / tau, -gfs / tau], dtype=float)
    weights = np.exp(logits - logits.max())
    weights /= weights.sum()
    return float(weights[0]), float(weights[1])


def _validated_support(support: object) -> tuple[float, float]:
    if not isinstance(support, (tuple, list)) or len(support) != 2:
        raise TypeError("source support must contain LDAPS and GFS weights")
    ldaps = _finite_nonnegative_number(support[0], "LDAPS support")
    gfs = _finite_nonnegative_number(support[1], "GFS support")
    if not np.isclose(ldaps + gfs, 1.0, rtol=0.0, atol=1e-12):
        raise ValueError("source support weights must sum to one")
    return ldaps, gfs


def _arbitration_component_weights(
    policy: str,
    support: tuple[float, float],
    intervention_fraction: float,
) -> dict[str, float]:
    if policy not in ARBITRATION_POLICIES:
        raise ValueError(f"unknown arbitration policy: {policy!r}")
    ldaps_support, gfs_support = _validated_support(support)
    fraction = _finite_nonnegative_number(
        intervention_fraction, "intervention fraction"
    )
    if fraction > 1.0:
        raise ValueError("intervention fraction must be in [0, 1]")
    weights = {role: 0.0 for role in LGB_ROLES}
    if policy == "SOURCE_ONLY_ARBITRATION":
        weights[ANCHOR_LGB_ROLE] = 1.0 - fraction
        weights["P_ldaps_lgb"] = fraction * ldaps_support
        weights["P_gfs_lgb"] = fraction * gfs_support
    elif policy == "EXTERNAL_ASSISTED_ARBITRATION":
        weights[ANCHOR_LGB_ROLE] = 1.0 - fraction
        weights["P_ldaps_ext_lgb"] = fraction * ldaps_support
        weights["P_gfs_ext_lgb"] = fraction * gfs_support
        weights["P_ext_only_lgb"] = 0.0
    elif policy == "FIXED_EXTERNAL_BLEND_CONTROL":
        weights[ANCHOR_LGB_ROLE] = 1.0 - fraction
        weights["P_ext_only_lgb"] = fraction
    else:
        if not np.isclose(fraction, 1.0, rtol=0.0, atol=0.0):
            raise ValueError("nearest-source hard switch intervention fraction must be 1")
        selected_role = "P_ldaps_lgb" if ldaps_support >= gfs_support else "P_gfs_lgb"
        weights[selected_role] = 1.0
    values = np.array(list(weights.values()), dtype=float)
    if (values < 0.0).any() or not np.isclose(
        values.sum(), 1.0, rtol=0.0, atol=1e-12
    ):
        raise ValueError("LGB component weights must be nonnegative and sum to one")
    return weights


def arbitrated_lgb_prediction(
    policy: str,
    predictions: Mapping[str, pd.Series],
    support: tuple[float, float],
    intervention_fraction: float,
) -> pd.Series:
    """Combine only LightGBM component predictions under one frozen policy."""

    if not isinstance(predictions, Mapping) or not predictions:
        raise TypeError("predictions must be a role-to-Series mapping")
    unknown = sorted(set(map(str, predictions)).difference(LGB_ROLES))
    if unknown:
        raise ValueError(f"predictions contain a non-LGB role: {unknown}")
    weights = _arbitration_component_weights(
        str(policy), support, intervention_fraction
    )
    required_roles = {role for role, weight in weights.items() if weight > 0.0}
    missing = sorted(required_roles.difference(predictions))
    if missing:
        raise ValueError(f"arbitration predictions are missing roles: {missing}")
    reference: pd.Index | None = None
    result: pd.Series | None = None
    for role in sorted(required_roles):
        candidate = predictions[role]
        if not isinstance(candidate, pd.Series):
            raise TypeError(f"{role} prediction must be a Series")
        if reference is None:
            reference = candidate.index
            result = pd.Series(0.0, index=reference, dtype=float)
        elif not candidate.index.equals(reference):
            raise ValueError(f"{role} prediction index differs from other LGB roles")
        values = pd.to_numeric(candidate, errors="coerce").to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"{role} contains a non-finite prediction")
        assert result is not None
        result = result.add(pd.Series(values, index=reference) * weights[role])
    if result is None:
        raise ValueError("arbitration has no weighted LGB predictions")
    result.name = "prediction"
    return result


def _routing_catalog() -> dict[str, Any]:
    try:
        catalog = json.loads(ROUTING_CATALOG_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"frozen routing catalog is unavailable: {error}") from error
    if not isinstance(catalog, dict) or catalog.get("version") != "gbdt_v7_routing_catalog_v1":
        raise ValueError("frozen routing catalog version is invalid")
    if catalog.get("final_delta_cap_capacity_fraction") != MAX_CAP_FRACTION:
        raise ValueError("routing catalog delta cap differs from the frozen contract")
    if catalog.get("r_max") != {
        "kpx_group_1": 1.0,
        "kpx_group_2": 0.8,
        "kpx_group_3": 1.0,
    }:
        raise ValueError("routing catalog r_max differs from the frozen contract")
    policies = catalog.get("policy_families")
    if not isinstance(policies, dict) or set(policies) != set(ARBITRATION_POLICIES):
        raise ValueError("routing catalog policy families are invalid")
    return catalog


def _validated_catalog_option(
    catalog_option: Mapping[str, Any], catalog: Mapping[str, Any]
) -> tuple[str, float | None, float]:
    if not isinstance(catalog_option, Mapping):
        raise TypeError("catalog_option must be a mapping")
    policy = catalog_option.get("policy_family")
    if not isinstance(policy, str) or policy not in ARBITRATION_POLICIES:
        raise ValueError(f"unknown policy_family in catalog option: {policy!r}")
    if policy == "FIXED_EXTERNAL_BLEND_CONTROL":
        expected_keys = {"policy_family", "alpha"}
        if set(catalog_option) != expected_keys:
            raise ValueError("fixed-blend catalog option has invalid keys")
        alpha = _finite_nonnegative_number(catalog_option["alpha"], "alpha")
        if alpha not in catalog["policy_families"][policy]["alpha_grid"]:
            raise ValueError("alpha is outside the frozen catalog grid")
        return policy, None, alpha
    if policy == "NEAREST_SOURCE_HARD_SWITCH":
        if set(catalog_option) != {"policy_family"}:
            raise ValueError("hard-switch catalog option has invalid keys")
        return policy, 1.0, 1.0
    expected_keys = {"policy_family", "temperature", "intervention_fraction"}
    if set(catalog_option) != expected_keys:
        raise ValueError("arbitration catalog option has invalid keys")
    temperature = _finite_nonnegative_number(
        catalog_option["temperature"], "temperature"
    )
    if temperature not in catalog["temperature_grid"]:
        raise ValueError("temperature is outside the frozen catalog grid")
    fraction = _finite_nonnegative_number(
        catalog_option["intervention_fraction"], "intervention fraction"
    )
    if fraction not in catalog["intervention_fraction_grid"]:
        raise ValueError("intervention fraction is outside the frozen catalog grid")
    return policy, temperature, fraction


def _normalized_arbitration_rows(
    rows: pd.DataFrame, anchor: pd.DataFrame
) -> pd.DataFrame:
    if not isinstance(rows, pd.DataFrame):
        raise TypeError("arbitration rows must be a DataFrame")
    _reject_teacher_columns(rows, "arbitration")
    required = {
        *OOF_KEYS,
        "ldaps_state",
        "gfs_state",
        "high_gap_trigger",
        "independent_family_vote_count",
        "consensus_state",
        "d_ldaps",
        "d_gfs",
    }
    missing = required.difference(rows.columns)
    if missing:
        raise ValueError(f"arbitration rows are missing columns: {sorted(missing)}")
    result = rows.copy(deep=True)
    result["forecast_kst_dtm"] = pd.to_datetime(
        result["forecast_kst_dtm"], errors="raise"
    ).astype("datetime64[us]")
    if result.duplicated(list(OOF_KEYS)).any():
        raise ValueError("arbitration rows contain duplicate OOF keys")
    result.sort_values(list(OOF_KEYS), kind="stable", inplace=True)
    result.reset_index(drop=True, inplace=True)
    if not result.loc[:, OOF_KEYS].equals(anchor.loc[:, OOF_KEYS]):
        raise ValueError("arbitration OOF keys differ from the anchor")
    for column in ("ldaps_state", "gfs_state"):
        if not result[column].isin(SOURCE_STATES).all():
            raise ValueError(f"arbitration has an unknown {column}")
    trigger_is_boolean = result["high_gap_trigger"].map(
        lambda value: isinstance(value, (bool, np.bool_))
    )
    if not trigger_is_boolean.all():
        raise TypeError("high_gap_trigger must be a boolean")
    valid_states = {READY, LOW_CONFIDENCE, INDEPENDENT_CONSENSUS_UNAVAILABLE}
    if not result["consensus_state"].astype(str).isin(valid_states).all():
        raise ValueError("arbitration has an unknown consensus_state")
    valid_counts = result["independent_family_vote_count"].map(
        lambda value: type(value) is int and value >= 0
    )
    if not valid_counts.all():
        raise TypeError("independent_family_vote_count must be a nonnegative integer")
    for column in ("d_ldaps", "d_gfs"):
        result[column] = pd.to_numeric(result[column], errors="coerce")
    ready = result["consensus_state"].eq(READY)
    if (result.loc[ready, "independent_family_vote_count"] < 2).any():
        raise ValueError("READY consensus requires at least two independent families")
    unavailable = result["consensus_state"].eq(INDEPENDENT_CONSENSUS_UNAVAILABLE)
    if (result.loc[unavailable, "independent_family_vote_count"] >= 2).any():
        raise ValueError("unavailable consensus cannot have two independent families")
    return result


def apply_arbitration(
    rows: pd.DataFrame,
    catalog_option: Mapping[str, Any],
    anchors: Mapping[str, pd.DataFrame],
    experts: Mapping[str, pd.DataFrame],
) -> pd.DataFrame:
    """Apply one frozen policy only on ready, high-gap, both-usable rows."""

    catalog = _routing_catalog()
    policy, temperature, requested_fraction = _validated_catalog_option(
        catalog_option, catalog
    )
    ensemble, anchor_lgb = _normalized_anchors(anchors)
    decisions = _normalized_arbitration_rows(rows, ensemble)
    if not isinstance(experts, Mapping):
        raise TypeError("experts must be a role-to-DataFrame mapping")
    unknown_roles = sorted(set(map(str, experts)).difference(EXPERT_ROLES))
    if unknown_roles:
        raise ValueError(
            "experts may contain only standalone LGB roles; "
            f"invalid={unknown_roles}"
        )
    policy_roles = {
        "SOURCE_ONLY_ARBITRATION": {"P_ldaps_lgb", "P_gfs_lgb"},
        "EXTERNAL_ASSISTED_ARBITRATION": {
            "P_ldaps_ext_lgb",
            "P_gfs_ext_lgb",
        },
        "FIXED_EXTERNAL_BLEND_CONTROL": {"P_ext_only_lgb"},
        "NEAREST_SOURCE_HARD_SWITCH": {"P_ldaps_lgb", "P_gfs_lgb"},
    }[policy]
    eligible_to_apply = (
        decisions["ldaps_state"].eq("usable")
        & decisions["gfs_state"].eq("usable")
        & decisions["high_gap_trigger"].eq(True)
        & decisions["independent_family_vote_count"].ge(2)
        & decisions["consensus_state"].eq(READY)
    )
    required_policy_roles = policy_roles if eligible_to_apply.any() else set()
    missing_roles = sorted(required_policy_roles.difference(experts))
    if missing_roles:
        raise ValueError(f"arbitration expert coverage is unavailable: {missing_roles}")
    prediction_series: dict[str, pd.Series] = {
        ANCHOR_LGB_ROLE: pd.Series(
            anchor_lgb["prediction"].to_numpy(dtype=float), index=anchor_lgb.index
        )
    }
    for role in sorted(required_policy_roles):
        expert = _normalized_oof(experts[role], role)
        _assert_same_oof_contract(anchor_lgb, expert, role)
        prediction_series[role] = pd.Series(
            expert["prediction"].to_numpy(dtype=float), index=anchor_lgb.index
        )

    weights = pd.DataFrame(0.0, index=decisions.index, columns=sorted(LGB_ROLES))
    supports = pd.DataFrame(
        np.nan, index=decisions.index, columns=["support_ldaps", "support_gfs"]
    )
    intervention = pd.Series(0.0, index=decisions.index, dtype=float)
    applied = pd.Series(False, index=decisions.index, dtype=bool)
    no_op_reason = pd.Series("", index=decisions.index, dtype=object)
    for position, row in decisions.iterrows():
        both_usable = row["ldaps_state"] == "usable" and row["gfs_state"] == "usable"
        if not both_usable:
            reason = "PRIMARY_SOURCE_NOT_BOTH_USABLE"
        elif not bool(row["high_gap_trigger"]):
            reason = "GAP_SMALL"
        elif (
            int(row["independent_family_vote_count"]) < 2
            or row["consensus_state"] == INDEPENDENT_CONSENSUS_UNAVAILABLE
        ):
            reason = INDEPENDENT_CONSENSUS_UNAVAILABLE
        elif row["consensus_state"] == LOW_CONFIDENCE:
            reason = LOW_CONFIDENCE
        else:
            reason = ""
        if reason:
            weights.loc[position, ANCHOR_LGB_ROLE] = 1.0
            no_op_reason.loc[position] = reason
            continue

        if policy == "FIXED_EXTERNAL_BLEND_CONTROL":
            support = (0.5, 0.5)
            fraction = requested_fraction
        else:
            support = softmax_source_support(
                row["d_ldaps"], row["d_gfs"], float(temperature)
            )
            fraction = (
                1.0
                if policy == "NEAREST_SOURCE_HARD_SWITCH"
                else min(
                    requested_fraction,
                    float(catalog["r_max"][str(row["target"])]),
                )
            )
        supports.loc[position] = support
        row_weights = _arbitration_component_weights(policy, support, fraction)
        weights.loc[position] = row_weights
        intervention.loc[position] = fraction
        applied.loc[position] = True

    component_values: dict[str, pd.Series] = {ANCHOR_LGB_ROLE: prediction_series[ANCHOR_LGB_ROLE]}
    component_values.update(prediction_series)
    routed_prediction = pd.Series(0.0, index=decisions.index, dtype=float)
    for role in weights.columns:
        if role not in component_values:
            if weights[role].ne(0.0).any():
                raise ValueError(f"weighted arbitration role is unavailable: {role}")
            continue
        routed_prediction = routed_prediction.add(
            component_values[role] * weights[role]
        )
    routed_lgb = anchor_lgb.copy()
    routed_lgb["prediction"] = routed_prediction.to_numpy(dtype=float)
    raw_slot_weight = anchor_lgb["target"].map(FROZEN_LGB_SLOT_WEIGHTS).to_numpy(
        dtype=float
    )
    raw_uncapped_delta = raw_slot_weight * (
        routed_lgb["prediction"].to_numpy(dtype=float)
        - anchor_lgb["prediction"].to_numpy(dtype=float)
    )
    final = lgb_slot_prediction(
        ensemble,
        anchor_lgb,
        routed_lgb,
        cap_fraction=float(catalog["final_delta_cap_capacity_fraction"]),
    )

    policy_contract = catalog["policy_families"][policy]
    promotion_eligible = bool(policy_contract["promotion_eligible"])
    submission_eligible = bool(
        policy_contract.get("submission_eligible", promotion_eligible)
    )
    result = decisions.copy()
    result.insert(len(OOF_KEYS), "artifact_type", "arbitration")
    result["policy_family"] = policy
    result["promotion_eligible"] = promotion_eligible
    result["submission_eligible"] = submission_eligible
    result["arbitration_applied"] = applied
    result["no_op_reason"] = no_op_reason
    result["support_ldaps"] = supports["support_ldaps"]
    result["support_gfs"] = supports["support_gfs"]
    result["intervention_fraction"] = intervention
    for role in sorted(LGB_ROLES):
        result[f"lgb_component_weight_{role}"] = weights[role]
    result["direct_ext_only_weight"] = weights["P_ext_only_lgb"]
    slot_weight = result["target"].map(FROZEN_LGB_SLOT_WEIGHTS).astype(float)
    result["nominal_full_anchor_retention_weight"] = (
        1.0 - slot_weight * (1.0 - weights[ANCHOR_LGB_ROLE])
    )
    for role in sorted(EXPERT_ROLES):
        result[f"nominal_full_effective_weight_{role}"] = (
            slot_weight * weights[role]
        )
    result["capacity"] = ensemble["capacity"].to_numpy(dtype=float)
    result["anchor_prediction"] = ensemble["prediction"].to_numpy(dtype=float)
    result["anchor_lgb_prediction"] = anchor_lgb["prediction"].to_numpy(dtype=float)
    result["routed_lgb_prediction"] = routed_lgb["prediction"].to_numpy(dtype=float)
    result["uncapped_prediction_delta_kwh"] = raw_uncapped_delta
    result["prediction"] = final["prediction"].to_numpy(dtype=float)
    result["prediction_delta_kwh"] = (
        result["prediction"] - result["anchor_prediction"]
    )
    uncapped_delta = result["uncapped_prediction_delta_kwh"].to_numpy(dtype=float)
    final_delta = result["prediction_delta_kwh"].to_numpy(dtype=float)
    zero_uncapped = uncapped_delta == 0.0
    if (np.abs(final_delta[zero_uncapped]) > 1e-9).any():
        raise ValueError("final arbitration delta cannot reconcile with zero uncapped delta")
    final_scale = np.divide(
        final_delta,
        uncapped_delta,
        out=np.zeros_like(final_delta),
        where=~zero_uncapped,
    )
    if ((final_scale < -1e-12) | (final_scale > 1.0 + 1e-12)).any():
        raise ValueError("final arbitration scale lies outside [0, 1]")
    final_scale = np.clip(final_scale, 0.0, 1.0)
    if not np.allclose(
        final_delta,
        uncapped_delta * final_scale,
        rtol=0.0,
        atol=1e-9,
    ):
        raise ValueError("final arbitration delta does not reconcile after clipping")
    result["final_intervention_scale"] = final_scale
    nominal_anchor = result["nominal_full_anchor_retention_weight"].to_numpy(
        dtype=float
    )
    result["full_anchor_retention_weight"] = (
        1.0 - final_scale * (1.0 - nominal_anchor)
    )
    for role in sorted(EXPERT_ROLES):
        nominal_role = result[
            f"nominal_full_effective_weight_{role}"
        ].to_numpy(dtype=float)
        result[f"full_effective_weight_{role}"] = final_scale * nominal_role
    if not result.loc[~applied, "prediction"].equals(
        result.loc[~applied, "anchor_prediction"]
    ):
        raise ValueError("arbitration no-op failed exact V3 anchor parity")
    return result


__all__ = [
    "apply_arbitration",
    "arbitrated_lgb_prediction",
    "build_natural_fallback_rows",
    "build_synthetic_fallback_rows",
    "external_family_consensus",
    "lgb_slot_prediction",
    "missingness_route",
    "select_role_prediction",
    "softmax_source_support",
    "source_distance_to_consensus",
]
