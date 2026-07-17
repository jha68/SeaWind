"""Teacher-blind, deterministic V7 source-missingness routing.

The router never combines a full-ensemble prediction with a standalone expert.
It selects one LightGBM role, replaces only the frozen LightGBM slot, caps the
resulting full-prediction delta, and finally applies the production capacity
clip.
"""

from __future__ import annotations

from collections.abc import Mapping
import json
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


__all__ = [
    "build_natural_fallback_rows",
    "build_synthetic_fallback_rows",
    "lgb_slot_prediction",
    "missingness_route",
    "select_role_prediction",
]
