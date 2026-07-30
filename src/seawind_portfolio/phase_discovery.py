"""Evaluator-only action labels and label-free F1 phase discovery."""

from __future__ import annotations

from typing import Mapping, Protocol

import numpy as np
import pandas as pd

from .phase_model import (
    EvaluationDay,
    choose_action_label,
    fit_phase_classifier,
    predict_shift_probabilities,
)
from .phase_prediction import PhaseDayRequest, build_phase_day_prediction
from .predictions import build_phase_prediction


class PhaseDiscoveryConfig(Protocol):
    shifts: tuple[int, ...]
    phase_weight: float
    action_minimum_gain: float
    action_label_tie_tolerance: float
    minimum_official_rows_per_day: int
    prior_source_days: int
    logistic_c: float
    solver: str


DAY_KEY = (
    "protocol_id",
    "target",
    "fold_id",
    "operational_day_id",
)
ROW_KEY = (
    "protocol_id",
    "target",
    "fold_id",
    "forecast_kst_dtm",
)


def _kst(series: pd.Series) -> pd.Series:
    values = pd.to_datetime(series, errors="raise")
    if values.dt.tz is None:
        return values.dt.tz_localize("Asia/Seoul")
    return values.dt.tz_convert("Asia/Seoul")


def _raw_label_timestamp(labels: pd.DataFrame) -> str:
    candidates = [
        column
        for column in labels.columns
        if str(column).lstrip("\ufeff") in {"kst_dtm", "forecast_kst_dtm"}
    ]
    if len(candidates) != 1:
        raise ValueError("raw labels require one unambiguous KST timestamp")
    return str(candidates[0])


def build_restricted_phase_labels(
    aligned_rows: pd.DataFrame,
    raw_labels: pd.DataFrame,
) -> pd.DataFrame:
    required = {*ROW_KEY, "capacity"}
    missing = sorted(required - set(aligned_rows.columns))
    if missing:
        raise ValueError(f"aligned phase rows missing columns: {missing}")
    aligned = aligned_rows.loc[:, (*ROW_KEY, "capacity")].copy()
    aligned["forecast_kst_dtm"] = _kst(aligned["forecast_kst_dtm"])
    if aligned.duplicated(list(ROW_KEY)).any():
        raise ValueError("aligned phase rows contain duplicate keys")
    timestamp_column = _raw_label_timestamp(raw_labels)
    raw = raw_labels.copy()
    raw_timestamp = _kst(raw[timestamp_column])
    parts: list[pd.DataFrame] = []
    for target, group in aligned.groupby("target", sort=False):
        if target not in raw:
            raise ValueError(f"raw labels missing target: {target}")
        source = pd.DataFrame(
            {
                "forecast_kst_dtm": raw_timestamp,
                "actual": pd.to_numeric(raw[target], errors="coerce"),
            }
        ).dropna(subset=["actual"])
        if source["forecast_kst_dtm"].duplicated().any():
            raise ValueError("raw labels contain duplicate timestamps")
        joined = group.merge(
            source,
            on="forecast_kst_dtm",
            how="left",
            validate="many_to_one",
        )
        if joined["actual"].isna().any():
            raise ValueError(f"restricted label key coverage failed for {target}")
        joined["is_official"] = (
            joined["actual"].to_numpy(dtype=np.float64)
            >= 0.10 * joined["capacity"].to_numpy(dtype=np.float64)
        )
        parts.append(joined)
    output = pd.concat(parts, ignore_index=True)
    return output.loc[:, (*ROW_KEY, "actual", "is_official")]


def build_phase_action_labels(
    profiles: pd.DataFrame,
    restricted_labels: pd.DataFrame,
    config: PhaseDiscoveryConfig,
) -> pd.DataFrame:
    required_labels = {*ROW_KEY, "actual", "is_official"}
    missing = sorted(required_labels - set(restricted_labels.columns))
    if missing:
        raise ValueError(f"restricted phase labels missing columns: {missing}")
    labels = restricted_labels.copy()
    labels["forecast_kst_dtm"] = _kst(labels["forecast_kst_dtm"])
    if labels.duplicated(list(ROW_KEY)).any():
        raise ValueError("restricted phase labels contain duplicate keys")
    output: list[dict[str, object]] = []
    for profile in profiles.itertuples(index=False):
        timestamps = pd.Series(tuple(profile.timestamps))
        keys = pd.DataFrame(
            {
                "protocol_id": profile.protocol_id,
                "target": profile.target,
                "fold_id": profile.fold_id,
                "forecast_kst_dtm": _kst(timestamps),
                "capacity": np.asarray(
                    profile.capacity_profile, dtype=np.float64
                ),
            }
        )
        joined = keys.merge(
            labels,
            on=list(ROW_KEY),
            how="left",
            validate="one_to_one",
        )
        if joined["actual"].isna().any() or len(joined) != 24:
            raise ValueError(
                f"action-label coverage failed for {profile.target} "
                f"{profile.operational_day_id}"
            )
        actual = joined["actual"].to_numpy(dtype=np.float64)
        capacity = joined["capacity"].to_numpy(dtype=np.float64)
        expected_official = actual >= 0.10 * capacity
        supplied_official = joined["is_official"].to_numpy(dtype=bool)
        if not np.array_equal(expected_official, supplied_official):
            raise ValueError("action-label official mask parity failed")
        label = choose_action_label(
            EvaluationDay(
                anchor_cf=np.asarray(
                    profile.anchor_cf_profile, dtype=np.float64
                ),
                actual_cf=actual / capacity,
                is_official=supplied_official,
            ),
            config,
        )
        row = {
            name: getattr(profile, name)
            for name in DAY_KEY
        }
        row.update(
            {
                "action_label": label.action,
                "status": label.status,
            }
        )
        row.update(
            {
                f"action_score_{action:+d}": float(score)
                for action, score in label.action_scores
            }
        )
        output.append(row)
    return pd.DataFrame(output)


def fill_phase_identity_rows(
    predictions: pd.DataFrame,
    aligned_rows: pd.DataFrame,
    config: PhaseDiscoveryConfig,
    *,
    active_target_scope: tuple[str, ...] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    required = {*ROW_KEY, "anchor_prediction", "capacity"}
    missing_columns = sorted(required - set(aligned_rows.columns))
    if missing_columns:
        raise ValueError(
            f"identity fill source missing columns: {missing_columns}"
        )
    aligned = aligned_rows.loc[
        :,
        [*ROW_KEY, "anchor_prediction", "capacity"],
    ].copy()
    aligned["forecast_kst_dtm"] = _kst(aligned["forecast_kst_dtm"])
    candidate = predictions.copy()
    candidate["forecast_kst_dtm"] = _kst(candidate["forecast_kst_dtm"])
    candidate_keys = candidate.loc[:, ROW_KEY]
    comparison = aligned.loc[:, ROW_KEY].merge(
        candidate_keys,
        on=list(ROW_KEY),
        how="outer",
        indicator=True,
        validate="one_to_one",
    )
    if comparison["_merge"].eq("right_only").any():
        raise ValueError("phase prediction contains keys outside aligned parent")
    missing_keys = comparison.loc[
        comparison["_merge"].eq("left_only"),
        ROW_KEY,
    ]
    if missing_keys.empty:
        return candidate, pd.DataFrame(
            columns=[*ROW_KEY, "operational_day_id", "fallback_reason"]
        )
    raw = missing_keys.merge(
        aligned,
        on=list(ROW_KEY),
        how="inner",
        validate="one_to_one",
    )
    raw["phase_mix_prediction"] = raw["anchor_prediction"]
    raw["phase_weight"] = float(config.phase_weight)
    identity = build_phase_prediction(raw)
    timestamps = _kst(identity["forecast_kst_dtm"])
    evidence = identity.loc[:, ROW_KEY].copy()
    evidence["operational_day_id"] = (
        timestamps - pd.Timedelta(hours=1)
    ).dt.strftime("%Y-%m-%d")
    active_targets = (
        set(aligned["target"].astype(str).unique())
        if active_target_scope is None
        else set(active_target_scope)
    )
    evidence["fallback_reason"] = np.where(
        evidence["target"].astype(str).isin(active_targets),
        "INCOMPLETE_PROFILE_IDENTITY",
        "OUT_OF_SCOPE_IDENTITY",
    )
    complete = (
        pd.concat([candidate, identity], ignore_index=True)
        .sort_values(list(ROW_KEY), kind="mergesort")
        .reset_index(drop=True)
    )
    if len(complete) != len(aligned):
        raise ValueError("phase identity fill failed exact key coverage")
    return complete, evidence


def build_stability_history(
    training_features: pd.DataFrame,
    authorized_action_labels: pd.DataFrame,
    *,
    target: str,
    validation_start: pd.Timestamp,
) -> pd.DataFrame:
    """Join only eligible action labels strictly before a stability window."""

    cutoff = pd.Timestamp(validation_start)
    action = authorized_action_labels.loc[
        authorized_action_labels["target"].eq(target)
        & authorized_action_labels["status"].eq("ELIGIBLE")
        & authorized_action_labels["action_label"].notna()
    ].copy()
    action = action.loc[
        pd.to_datetime(
            action["operational_day_id"],
            errors="raise",
        ).lt(cutoff)
    ]
    features = training_features.loc[
        training_features["target"].eq(target)
        & pd.to_datetime(
            training_features["operational_day_id"],
            errors="raise",
        ).lt(cutoff)
    ].copy()
    return features.merge(
        action.loc[:, [*DAY_KEY, "action_label"]],
        on=list(DAY_KEY),
        how="inner",
        validate="one_to_one",
    )


def run_phase_stability_protocol(
    stability_profiles: pd.DataFrame,
    stability_features: pd.DataFrame,
    training_features: pd.DataFrame,
    authorized_action_labels: pd.DataFrame,
    config: PhaseDiscoveryConfig,
    *,
    target_scope: tuple[str, ...],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply the frozen phase policy to Canonical and Recent windows."""

    if not target_scope:
        raise ValueError("phase stability requires a frozen target scope")
    profiles = stability_profiles.loc[
        stability_profiles["target"].isin(target_scope)
    ].copy()
    if profiles.empty:
        raise ValueError("phase stability has no eligible profiles")
    protocols = set(profiles["protocol_id"].astype(str))
    if not protocols.issubset({"canonical", "recent"}):
        raise ValueError("phase stability accepts canonical/recent protocols only")
    feature_lookup = _day_lookup(
        stability_features.loc[
            stability_features["target"].isin(target_scope)
        ]
    )
    predictions: list[pd.DataFrame] = []
    diagnostics: list[dict[str, object]] = []
    for (protocol_id, target, fold_id), group in profiles.groupby(
        ["protocol_id", "target", "fold_id"],
        sort=True,
    ):
        validation_start = pd.Timestamp(group["operational_day_id"].min())
        history = build_stability_history(
            training_features,
            authorized_action_labels,
            target=str(target),
            validation_start=validation_start,
        )
        fit = fit_phase_classifier(
            history,
            config,
            validation_start=validation_start,
        )
        for profile in group.sort_values(
            "operational_day_id",
            kind="mergesort",
        ).itertuples(index=False):
            key = tuple(str(getattr(profile, name)) for name in DAY_KEY)
            if key not in feature_lookup:
                raise ValueError(
                    f"phase stability feature missing for day key: {key}"
                )
            probability = predict_shift_probabilities(
                fit,
                feature_lookup[key].to_frame().T,
                config,
            )[0]
            fallback = fit.fallback_reason if fit.is_identity else "NONE"
            prediction, diagnostic = build_phase_day_prediction(
                PhaseDayRequest(
                    protocol_id=profile.protocol_id,
                    target=profile.target,
                    fold_id=profile.fold_id,
                    operational_day_id=profile.operational_day_id,
                    timestamps=tuple(profile.timestamps),
                    anchor_prediction=np.asarray(
                        profile.anchor_prediction_profile,
                        dtype=np.float64,
                    ),
                    capacity=np.asarray(
                        profile.capacity_profile,
                        dtype=np.float64,
                    ),
                    shift_probability=probability,
                    source_day_count=fit.source_day_count,
                    action_class_count=len(fit.model_classes),
                    fallback_reason=fallback,
                ),
                config,
            )
            diagnostic["stage_id"] = "STABILITY"
            diagnostic["training_cutoff"] = validation_start.isoformat()
            diagnostics.append(diagnostic)
            predictions.append(prediction)
    return pd.concat(predictions, ignore_index=True), pd.DataFrame(diagnostics)


def run_phase_confirmation_stage(
    profiles: pd.DataFrame,
    features: pd.DataFrame,
    authorized_action_labels: pd.DataFrame,
    config: PhaseDiscoveryConfig,
    *,
    stage_id: str,
    target_scope: tuple[str, ...],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if stage_id not in {"F2", "F3"}:
        raise ValueError("phase confirmation stage must be F2 or F3")
    if not target_scope:
        raise ValueError("phase confirmation requires a frozen target scope")
    stage_profiles = profiles.loc[
        profiles["fold_id"].astype(str).str.endswith(f"-{stage_id}")
        & profiles["target"].astype(str).isin(target_scope)
    ].copy()
    if stage_profiles.empty:
        raise ValueError("no complete profiles for frozen phase confirmation scope")
    stage_features = features.loc[
        features["fold_id"].astype(str).str.endswith(f"-{stage_id}")
        & features["target"].astype(str).isin(target_scope)
    ].copy()
    feature_lookup = _day_lookup(stage_features)
    eligible_actions = authorized_action_labels.loc[
        authorized_action_labels["target"].astype(str).isin(target_scope)
        & authorized_action_labels["status"].eq("ELIGIBLE")
        & authorized_action_labels["action_label"].notna()
    ].copy()
    predictions: list[pd.DataFrame] = []
    diagnostics: list[dict[str, object]] = []
    for (target, fold_id), group in stage_profiles.groupby(
        ["target", "fold_id"],
        sort=True,
    ):
        validation_start = pd.Timestamp(group["operational_day_id"].min())
        target_actions = eligible_actions.loc[
            eligible_actions["target"].eq(target)
            & pd.to_datetime(
                eligible_actions["operational_day_id"],
                errors="raise",
            ).lt(validation_start)
        ]
        history_features = features.loc[
            features["target"].eq(target)
            & pd.to_datetime(
                features["operational_day_id"],
                errors="raise",
            ).lt(validation_start)
        ]
        history = history_features.merge(
            target_actions.loc[:, [*DAY_KEY, "action_label"]],
            on=list(DAY_KEY),
            how="inner",
            validate="one_to_one",
        )
        fit = fit_phase_classifier(
            history,
            config,
            validation_start=validation_start,
        )
        for profile in group.sort_values(
            "operational_day_id",
            kind="mergesort",
        ).itertuples(index=False):
            key = tuple(str(getattr(profile, name)) for name in DAY_KEY)
            if key not in feature_lookup:
                raise ValueError(
                    f"phase confirmation feature missing for day key: {key}"
                )
            probability = predict_shift_probabilities(
                fit,
                feature_lookup[key].to_frame().T,
                config,
            )[0]
            fallback = fit.fallback_reason if fit.is_identity else "NONE"
            prediction, diagnostic = build_phase_day_prediction(
                PhaseDayRequest(
                    protocol_id=profile.protocol_id,
                    target=profile.target,
                    fold_id=profile.fold_id,
                    operational_day_id=profile.operational_day_id,
                    timestamps=tuple(profile.timestamps),
                    anchor_prediction=np.asarray(
                        profile.anchor_prediction_profile,
                        dtype=np.float64,
                    ),
                    capacity=np.asarray(
                        profile.capacity_profile,
                        dtype=np.float64,
                    ),
                    shift_probability=probability,
                    source_day_count=fit.source_day_count,
                    action_class_count=len(fit.model_classes),
                    fallback_reason=fallback,
                ),
                config,
            )
            diagnostic["stage_id"] = stage_id
            predictions.append(prediction)
            diagnostics.append(diagnostic)
    return pd.concat(predictions, ignore_index=True), pd.DataFrame(diagnostics)


def _day_lookup(frame: pd.DataFrame) -> dict[tuple[str, ...], pd.Series]:
    return {
        tuple(str(row[name]) for name in DAY_KEY): row
        for _, row in frame.iterrows()
    }


def run_phase_f1_walk_forward(
    profiles: pd.DataFrame,
    features: pd.DataFrame,
    action_labels: pd.DataFrame,
    config: PhaseDiscoveryConfig,
    *,
    screen_days: int = 30,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    f1_profiles = profiles.loc[
        profiles["fold_id"].astype(str).str.endswith("-F1")
    ].copy()
    f1_features = features.loc[
        features["fold_id"].astype(str).str.endswith("-F1")
    ].copy()
    f1_actions = action_labels.loc[
        action_labels["fold_id"].astype(str).str.endswith("-F1")
    ].copy()
    feature_lookup = _day_lookup(f1_features)
    predictions: list[pd.DataFrame] = []
    diagnostics: list[dict[str, object]] = []
    for (target, fold_id), group in f1_profiles.groupby(
        ["target", "fold_id"],
        sort=True,
    ):
        ordered = group.sort_values("operational_day_id", kind="mergesort")
        target_actions = f1_actions.loc[
            f1_actions["target"].eq(target)
            & f1_actions["fold_id"].eq(fold_id)
            & f1_actions["status"].eq("ELIGIBLE")
            & f1_actions["action_label"].notna()
        ].copy()
        for day_index, profile in enumerate(ordered.itertuples(index=False)):
            key = tuple(str(getattr(profile, name)) for name in DAY_KEY)
            if key not in feature_lookup:
                raise ValueError(f"phase feature missing for day key: {key}")
            feature_row = feature_lookup[key]
            current_day = pd.Timestamp(profile.operational_day_id)
            prior_actions = target_actions.loc[
                pd.to_datetime(
                    target_actions["operational_day_id"],
                    errors="raise",
                ).lt(current_day)
            ]
            prior_features = f1_features.loc[
                f1_features["target"].eq(target)
                & f1_features["fold_id"].eq(fold_id)
            ]
            history = prior_features.merge(
                prior_actions.loc[
                    :, [*DAY_KEY, "action_label"]
                ],
                on=list(DAY_KEY),
                how="inner",
                validate="one_to_one",
            )
            fit = fit_phase_classifier(
                history,
                config,
                validation_start=current_day,
            )
            one_feature = feature_row.to_frame().T
            probability = predict_shift_probabilities(
                fit,
                one_feature,
                config,
            )[0]
            fallback = fit.fallback_reason if fit.is_identity else "NONE"
            prediction, diagnostic = build_phase_day_prediction(
                PhaseDayRequest(
                    protocol_id=profile.protocol_id,
                    target=profile.target,
                    fold_id=profile.fold_id,
                    operational_day_id=profile.operational_day_id,
                    timestamps=tuple(profile.timestamps),
                    anchor_prediction=np.asarray(
                        profile.anchor_prediction_profile,
                        dtype=np.float64,
                    ),
                    capacity=np.asarray(
                        profile.capacity_profile,
                        dtype=np.float64,
                    ),
                    shift_probability=probability,
                    source_day_count=fit.source_day_count,
                    action_class_count=len(fit.model_classes),
                    fallback_reason=fallback,
                ),
                config,
            )
            diagnostic["stage_id"] = (
                "F1_SCREEN"
                if day_index < screen_days
                else "F1_DISCOVERY"
            )
            predictions.append(prediction)
            diagnostics.append(diagnostic)
    if not predictions:
        raise ValueError("no complete F1 profiles available for phase discovery")
    return (
        pd.concat(predictions, ignore_index=True),
        pd.DataFrame(diagnostics),
    )
