from __future__ import annotations

import ast
import json
import math
import os
import shutil
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from evaluate_gbdt_external_candidates_v6 import LGB_SLOT_WEIGHTS
from features_gbdt_v2 import (
    CAPACITY_KWH,
    TARGET_COLS,
    BaseFeatureFrames,
    RawData,
    add_disagreement_features,
    add_low_cost_interaction_features,
    aggregate_weather_global_from_prepared,
    aggregate_weather_spatial_from_prepared,
    clean_feature_pair,
    load_raw_data,
    prepare_weather,
    target_features,
)
from train_gbdt_backbone_v3 import (
    actual_model_objective,
    feature_schema_hash,
    objective_matches,
)
from train_gbdt_candidates_v2 import clip_kwh, coerce_numeric_frame, select_feature_frame
from train_gbdt_weight_sweep_v3 import (
    WeightSweepSpec,
    fit_fold_weights,
    fit_weighted_model,
)
from validation_gbdt_v3 import (
    FOLD_SCHEMA_VERSION,
    FoldDefinition,
    fold_schema_fingerprint,
    rolling_fold_definitions,
)
from weights_gbdt_v3 import WeightPolicy


FORECAST_TIME_COLUMN = "forecast_kst_dtm"
OOF_KEYS = ("target", "fold_id", FORECAST_TIME_COLUMN)
ARTIFACT_RUN_ID = "gbdt_v7_lgb_masked_replay"
EXPECTED_RUN_ID = "lgb_spatial_l1_mixed_a225_b025_v3"
EXPECTED_FEATURE_SCHEMA_HASHES = {
    "kpx_group_1": "e1cac4ff41042c86573c368343390611ef2627ca6be696abcf7528afa4207856",
    "kpx_group_2": "79df64c9cbb932a927f58060b092dfa2f1ce943c7e70ceb34ce6a5812bcbbe3a",
    "kpx_group_3": "89861904c14e9eafdae27a14e856cddcd46bd9de7be3ec591c976aa79f769373",
}
EXPECTED_FEATURE_COUNTS = {
    "kpx_group_1": 1310,
    "kpx_group_2": 1310,
    "kpx_group_3": 1311,
}
TEACHER_TOKENS = (
    "actual",
    "label",
    "residual",
    "prediction",
    "official",
    "metric",
    "score",
    "winner",
    "ficr",
    "settlement",
)
RAW_METADATA_COLUMNS = frozenset(
    {
        "source",
        "target",
        "split",
        "fold",
        "fold_id",
        "forecast_id",
        FORECAST_TIME_COLUMN,
        "data_available_kst_dtm",
        "operational_cutoff_kst_dtm",
        "grid_id",
        "latitude",
        "longitude",
    }
)
MASK_BLOCK_COLUMNS = (
    "target",
    "source",
    "prototype_fold_id",
    "block_start",
    "block_end",
    "block_length_hours",
    "grid_pattern",
)


@dataclass(frozen=True)
class FrozenLGBReplaySpec(WeightSweepSpec):
    """WeightSweepSpec plus the immutable V3 feature/fold evidence."""

    feature_schema_hashes: Mapping[str, str] | None = None
    feature_counts: Mapping[str, int] | None = None
    fold_schema_version: str = FOLD_SCHEMA_VERSION
    fold_schema_hash: str = ""
    random_state: int = 42


@dataclass(frozen=True)
class ReplayFoldFeatures:
    """Validated feature-builder boundary for one outer fit/prediction pair."""

    x_fit: pd.DataFrame
    y_fit_kwh: pd.Series
    x_valid: pd.DataFrame
    y_valid_kwh: pd.Series
    valid_keys: pd.DataFrame


def _strict_json_object(path: Path) -> dict[str, Any]:
    def reject_constant(value: str) -> object:
        raise ValueError(f"non-finite JSON constant {value}")

    path = Path(path)
    try:
        payload = json.loads(
            path.read_text(encoding="utf-8"), parse_constant=reject_constant
        )
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as error:
        raise ValueError(f"invalid frozen LGB config {path}: {error}") from error
    if not isinstance(payload, dict):
        raise ValueError("frozen LGB config must be a JSON object")
    return payload


def _expect_equal(actual: object, expected: object, label: str) -> None:
    if actual != expected:
        raise ValueError(
            f"frozen LGB {label} mismatch: expected={expected!r}, actual={actual!r}"
        )


def load_frozen_lgb_spec(candidate_config_path: Path) -> WeightSweepSpec:
    """Load the V3 LightGBM replay settings and reject semantic anchor drift."""

    payload = _strict_json_object(Path(candidate_config_path))
    candidate = payload.get("candidate")
    if not isinstance(candidate, Mapping):
        raise ValueError("frozen LGB config lacks candidate")
    expected_candidate = {
        "run_id": EXPECTED_RUN_ID,
        "family": "lightgbm",
        "objective": "regression_l1",
        "feature_family": "spatial_full_hardened",
        "max_estimators": 1400,
        "learning_rate": 0.035,
        "policy": {"kind": "mixed", "alpha": 2.25, "beta": 0.25},
        "reference_run_id": None,
        "regularization_profile": "default",
        "clip_policy": "capacity",
    }
    for key, expected in expected_candidate.items():
        actual = candidate.get(key)
        if key == "learning_rate":
            if not isinstance(actual, (int, float)) or not math.isclose(
                float(actual), expected, rel_tol=0.0, abs_tol=1e-15
            ):
                _expect_equal(actual, expected, key)
        else:
            _expect_equal(actual, expected, key)

    _expect_equal(payload.get("fold_schema_version"), FOLD_SCHEMA_VERSION, "fold schema")
    _expect_equal(
        payload.get("fold_schema_fingerprint"),
        fold_schema_fingerprint(),
        "fold schema fingerprint",
    )
    _expect_equal(payload.get("random_state"), 42, "random state")
    _expect_equal(
        payload.get("feature_schema_hashes"),
        EXPECTED_FEATURE_SCHEMA_HASHES,
        "feature schema hashes",
    )
    _expect_equal(
        payload.get("feature_counts"), EXPECTED_FEATURE_COUNTS, "feature counts"
    )
    _expect_equal(
        payload.get("actual_model_objectives"),
        {target: "regression_l1" for target in TARGET_COLS},
        "actual objectives",
    )
    _expect_equal(payload.get("weighted_early_stopping"), True, "weight policy")
    _expect_equal(
        payload.get("unweighted_official_model_selection"),
        True,
        "model selection policy",
    )
    return FrozenLGBReplaySpec(
        run_id=EXPECTED_RUN_ID,
        run_name=str(candidate.get("run_name", "V3 LightGBM masked replay")),
        family="lightgbm",
        objective="regression_l1",
        feature_family="spatial_full_hardened",
        max_estimators=1400,
        learning_rate=0.035,
        policy=WeightPolicy(kind="mixed", alpha=2.25, beta=0.25),
        reference_run_id=None,
        regularization_profile="default",
        clip_policy="capacity",
        feature_schema_hashes=dict(EXPECTED_FEATURE_SCHEMA_HASHES),
        feature_counts=dict(EXPECTED_FEATURE_COUNTS),
        fold_schema_version=FOLD_SCHEMA_VERSION,
        fold_schema_hash=fold_schema_fingerprint(),
        random_state=42,
    )


def _reject_teacher_columns(frame: pd.DataFrame, label: str) -> None:
    forbidden = sorted(
        str(column)
        for column in frame.columns
        if any(token in str(column).strip().lower() for token in TEACHER_TOKENS)
    )
    if forbidden:
        raise ValueError(
            f"{label} must be teacher-blind; forbidden columns: "
            + ", ".join(forbidden)
        )


def _grid_tuple(value: object) -> tuple[str, ...]:
    if isinstance(value, str):
        try:
            value = ast.literal_eval(value)
        except (SyntaxError, ValueError) as error:
            raise ValueError("missing_grid_ids must be a tuple/list of grid IDs") from error
    if isinstance(value, (set, frozenset)):
        values = sorted(value, key=str)
    elif isinstance(value, (tuple, list, np.ndarray, pd.Series)):
        values = list(value)
    else:
        raise ValueError("missing_grid_ids must be a tuple/list of grid IDs")
    result = tuple(str(item) for item in values)
    if any(not item for item in result) or len(result) != len(set(result)):
        raise ValueError("grid pattern contains empty or duplicate grid IDs")
    return tuple(sorted(result))


def _hourly_patterns(rows: pd.DataFrame) -> pd.DataFrame:
    keys = ["target", "source", "fold_id", FORECAST_TIME_COLUMN]
    if {"grid_id", "raw_available"}.issubset(rows.columns):
        if rows.duplicated([*keys, "grid_id"]).any():
            raise ValueError("natural availability contains duplicate timestamp/grid rows")
        available = rows["raw_available"]
        if not available.map(lambda value: isinstance(value, (bool, np.bool_))).all():
            raise ValueError("raw_available must contain strict booleans")
        working = rows.assign(__available=available.astype(bool))
        records: list[dict[str, Any]] = []
        for group_key, part in working.groupby(keys, sort=False, dropna=False):
            missing = tuple(
                sorted(part.loc[~part["__available"], "grid_id"].astype(str).tolist())
            )
            records.append(
                {
                    **dict(zip(keys, group_key, strict=True)),
                    "missing_grid_ids": missing,
                }
            )
        return pd.DataFrame(records)
    if "missing_grid_ids" in rows:
        if rows.duplicated(keys).any():
            raise ValueError("natural availability contains duplicate timestamp rows")
        output = rows.loc[:, [*keys, "missing_grid_ids"]].copy()
        output["missing_grid_ids"] = output["missing_grid_ids"].map(_grid_tuple)
        return output
    raise ValueError(
        "natural availability lacks per-grid pattern evidence; provide "
        "grid_id/raw_available rows or missing_grid_ids"
    )


def derive_mask_blocks(
    natural_availability_rows: pd.DataFrame,
    history_folds: Sequence[str],
) -> pd.DataFrame:
    """Extract contiguous natural outage prototypes from authorized history only."""

    if not isinstance(natural_availability_rows, pd.DataFrame):
        raise TypeError("natural_availability_rows must be a DataFrame")
    _reject_teacher_columns(natural_availability_rows, "natural availability")
    requested = tuple(str(fold) for fold in history_folds)
    if not requested or len(requested) != len(set(requested)):
        raise ValueError("history_folds must be a non-empty unique sequence")
    rows = natural_availability_rows.copy(deep=True)
    if "fold_id" not in rows and "fold" in rows:
        rows = rows.rename(columns={"fold": "fold_id"})
    required = {"target", "source", "fold_id", FORECAST_TIME_COLUMN}
    missing = required.difference(rows.columns)
    if missing:
        raise ValueError(
            "natural availability is missing columns: " + ", ".join(sorted(missing))
        )
    rows = rows.loc[rows["fold_id"].astype(str).isin(requested)].copy()
    if rows.empty:
        raise ValueError("natural availability has no rows in history_folds")
    rows[FORECAST_TIME_COLUMN] = pd.to_datetime(
        rows[FORECAST_TIME_COLUMN], errors="raise"
    )
    if rows[FORECAST_TIME_COLUMN].isna().any():
        raise ValueError("natural availability contains invalid forecast timestamps")
    patterns = _hourly_patterns(rows)
    patterns = patterns.loc[patterns["missing_grid_ids"].map(bool)].copy()
    if patterns.empty:
        raise ValueError("history_folds contain no natural per-grid outage prototypes")
    patterns.sort_values(
        ["target", "source", "fold_id", FORECAST_TIME_COLUMN],
        kind="stable",
        inplace=True,
    )

    blocks: list[dict[str, Any]] = []
    for (target, source, fold_id), part in patterns.groupby(
        ["target", "source", "fold_id"], sort=False, dropna=False
    ):
        times = part[FORECAST_TIME_COLUMN].tolist()
        grids = part["missing_grid_ids"].tolist()
        start = 0
        for position in range(1, len(part) + 1):
            continues = position < len(part) and times[position] == times[
                position - 1
            ] + pd.Timedelta(hours=1)
            if continues:
                continue
            pattern = tuple(grids[start:position])
            blocks.append(
                {
                    "target": str(target),
                    "source": str(source).upper(),
                    "prototype_fold_id": str(fold_id),
                    "block_start": times[start],
                    "block_end": times[position - 1],
                    "block_length_hours": position - start,
                    "grid_pattern": pattern,
                }
            )
            start = position
    return pd.DataFrame(blocks, columns=MASK_BLOCK_COLUMNS)


def _pattern_tuple(value: object) -> tuple[tuple[str, ...], ...]:
    if isinstance(value, str):
        try:
            value = ast.literal_eval(value)
        except (SyntaxError, ValueError) as error:
            raise ValueError("grid_pattern is not a valid nested sequence") from error
    if not isinstance(value, (tuple, list)):
        raise ValueError("grid_pattern must be a nested sequence")
    return tuple(_grid_tuple(item) for item in value)


def apply_source_mask(
    raw_validation: pd.DataFrame,
    mask_blocks: pd.DataFrame,
    source: str,
) -> pd.DataFrame:
    """Apply per-grid outage blocks to a copied raw validation source only."""

    if not isinstance(raw_validation, pd.DataFrame) or not isinstance(
        mask_blocks, pd.DataFrame
    ):
        raise TypeError("raw_validation and mask_blocks must be DataFrames")
    _reject_teacher_columns(raw_validation, "raw validation")
    _reject_teacher_columns(mask_blocks, "mask blocks")
    source = str(source).upper()
    required_raw = {FORECAST_TIME_COLUMN, "grid_id"}
    missing_raw = required_raw.difference(raw_validation.columns)
    if missing_raw:
        raise ValueError("raw validation is missing timestamp/grid columns")
    required_blocks = {"source", "block_length_hours", "grid_pattern"}
    missing_blocks = required_blocks.difference(mask_blocks.columns)
    if missing_blocks:
        raise ValueError(
            "mask blocks are missing columns: " + ", ".join(sorted(missing_blocks))
        )
    start_column = "apply_start" if "apply_start" in mask_blocks else "block_start"
    if start_column not in mask_blocks:
        raise ValueError("mask blocks require apply_start or block_start")

    result = raw_validation.copy(deep=True)
    result[FORECAST_TIME_COLUMN] = pd.to_datetime(
        result[FORECAST_TIME_COLUMN], errors="raise"
    )
    if result.duplicated(
        [
            *(["source"] if "source" in result else []),
            FORECAST_TIME_COLUMN,
            "grid_id",
        ]
    ).any():
        raise ValueError("raw validation contains duplicate source/timestamp/grid rows")
    predictor_columns = [
        column for column in result.columns if str(column) not in RAW_METADATA_COLUMNS
    ]
    if not predictor_columns:
        raise ValueError("raw validation contains no maskable NWP value columns")

    selected = mask_blocks.loc[
        mask_blocks["source"].astype(str).str.upper().eq(source)
    ].copy()
    if selected.empty:
        raise ValueError(f"mask blocks contain no prototypes for source {source}")
    matched_cells: set[tuple[object, ...]] = set()
    for row in selected.itertuples(index=False):
        row_map = row._asdict()
        start = pd.Timestamp(row_map[start_column])
        pattern = _pattern_tuple(row_map["grid_pattern"])
        length = int(row_map["block_length_hours"])
        if length <= 0 or len(pattern) != length:
            raise ValueError("mask block length does not match its per-hour grid pattern")
        for offset, grid_ids in enumerate(pattern):
            timestamp = start + pd.Timedelta(hours=offset)
            cell_mask = result[FORECAST_TIME_COLUMN].eq(timestamp) & result[
                "grid_id"
            ].astype(str).isin(grid_ids)
            if "source" in result:
                cell_mask &= result["source"].astype(str).str.upper().eq(source)
            if "target" in result and "target" in row_map:
                cell_mask &= result["target"].astype(str).eq(str(row_map["target"]))
            expected_count = len(grid_ids)
            actual_count = int(cell_mask.sum())
            if actual_count != expected_count:
                raise ValueError(
                    f"mask pattern cell mismatch for {source}/{timestamp}: "
                    f"expected={expected_count}, actual={actual_count}"
                )
            keys = result.loc[
                cell_mask,
                [
                    *(["source"] if "source" in result else []),
                    FORECAST_TIME_COLUMN,
                    "grid_id",
                ],
            ]
            for key in keys.itertuples(index=False, name=None):
                if key in matched_cells:
                    raise ValueError("mask blocks overlap the same raw validation cell")
                matched_cells.add(key)
            result.loc[cell_mask, predictor_columns] = np.nan
    if not matched_cells:
        raise ValueError("mask blocks selected no raw validation cells")
    return result


def _validate_spec(spec: WeightSweepSpec) -> None:
    expected = (
        EXPECTED_RUN_ID,
        "lightgbm",
        "regression_l1",
        "spatial_full_hardened",
        1400,
        0.035,
        "mixed",
        2.25,
        0.25,
        "capacity",
    )
    actual = (
        spec.run_id,
        spec.family,
        spec.objective,
        spec.feature_family,
        spec.max_estimators,
        spec.learning_rate,
        spec.policy.kind,
        spec.policy.alpha,
        spec.policy.beta,
        spec.clip_policy,
    )
    if actual != expected:
        raise ValueError(f"replay spec differs from frozen V3 contract: {actual!r}")


def _build_features(
    feature_builder: Callable[..., ReplayFoldFeatures],
    fold: FoldDefinition,
    target: str,
    *,
    mask_blocks: pd.DataFrame | None,
    source: str | None,
) -> ReplayFoldFeatures:
    features = feature_builder(
        fold=fold,
        target=target,
        mask_blocks=mask_blocks,
        source=source,
    )
    if not isinstance(features, ReplayFoldFeatures):
        raise TypeError("feature_builder must return ReplayFoldFeatures")
    for name in ("x_fit", "x_valid", "valid_keys"):
        if not isinstance(getattr(features, name), pd.DataFrame):
            raise TypeError(f"ReplayFoldFeatures.{name} must be a DataFrame")
    for name in ("y_fit_kwh", "y_valid_kwh"):
        if not isinstance(getattr(features, name), pd.Series):
            raise TypeError(f"ReplayFoldFeatures.{name} must be a Series")
    if len(features.x_fit) != len(features.y_fit_kwh) or len(
        features.x_valid
    ) != len(features.y_valid_kwh):
        raise ValueError("replay feature/label row counts differ")
    if len(features.x_valid) != len(features.valid_keys):
        raise ValueError("replay validation features/keys row counts differ")
    if tuple(features.x_fit.columns) != tuple(features.x_valid.columns):
        raise ValueError("replay fit/validation feature schemas differ")
    if FORECAST_TIME_COLUMN not in features.valid_keys:
        raise ValueError("replay valid_keys lacks forecast_kst_dtm")
    if set(features.valid_keys).difference({FORECAST_TIME_COLUMN}):
        raise ValueError("replay valid_keys may contain only forecast_kst_dtm")
    keys = pd.to_datetime(features.valid_keys[FORECAST_TIME_COLUMN], errors="raise")
    if keys.isna().any() or keys.duplicated().any():
        raise ValueError("replay validation keys are invalid or duplicated")
    if not keys.ge(fold.valid_start).all() or not keys.lt(fold.valid_end).all():
        raise ValueError("replay validation keys fall outside the outer fold")
    for values, label in (
        (features.y_fit_kwh, "fit labels"),
        (features.y_valid_kwh, "validation labels"),
    ):
        numeric = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)
        if not np.isfinite(numeric).all():
            raise ValueError(f"replay {label} must be finite")
    return features


def _assert_frozen_feature_schema(
    spec: WeightSweepSpec, target: str, columns: Sequence[str]
) -> None:
    if not isinstance(spec, FrozenLGBReplaySpec):
        return
    expected_hashes = spec.feature_schema_hashes or {}
    expected_counts = spec.feature_counts or {}
    actual_columns = list(columns)
    if len(actual_columns) != expected_counts.get(target) or feature_schema_hash(
        actual_columns
    ) != expected_hashes.get(target):
        raise ValueError(f"{target} replay feature schema differs from frozen anchor")


def _fit_unmasked_replay(
    fold: FoldDefinition,
    target: str,
    frozen_spec: WeightSweepSpec,
    feature_builder: Callable[..., ReplayFoldFeatures],
    *,
    fit_model_fn: Callable[..., Any],
    fit_weights_fn: Callable[..., tuple[np.ndarray, np.ndarray, float]],
) -> tuple[pd.DataFrame, Any, ReplayFoldFeatures]:
    _validate_spec(frozen_spec)
    if target != fold.target or target not in TARGET_COLS:
        raise ValueError("replay target must equal the frozen fold target")
    features = _build_features(
        feature_builder, fold, target, mask_blocks=None, source=None
    )
    _assert_frozen_feature_schema(frozen_spec, target, features.x_fit.columns)
    x_fit = coerce_numeric_frame(features.x_fit)
    x_valid = coerce_numeric_frame(features.x_valid.loc[:, x_fit.columns])
    fit_weights, valid_weights, _ = fit_weights_fn(
        features.y_fit_kwh,
        features.y_valid_kwh,
        target,
        frozen_spec.policy,
    )
    model = fit_model_fn(
        spec=frozen_spec,
        target=target,
        x_fit=x_fit,
        y_fit=features.y_fit_kwh / CAPACITY_KWH[target],
        x_valid=x_valid,
        y_valid=features.y_valid_kwh / CAPACITY_KWH[target],
        n_estimators=frozen_spec.max_estimators,
        early_stopping=True,
        sample_weight_fit=fit_weights,
        sample_weight_valid=valid_weights,
    )
    objective = actual_model_objective(model, frozen_spec.family)
    if not objective_matches(frozen_spec.objective, objective, frozen_spec.family):
        raise ValueError(
            f"{target}/{fold.fold_id} replay objective mismatch: {objective}"
        )
    prediction_cf = np.asarray(model.predict(x_valid), dtype=float)
    if prediction_cf.shape != (len(x_valid),) or not np.isfinite(prediction_cf).all():
        raise ValueError(f"{target}/{fold.fold_id} replay predictions are invalid")
    frame = pd.DataFrame(
        {
            "target": target,
            "fold_id": fold.fold_id,
            FORECAST_TIME_COLUMN: pd.to_datetime(
                features.valid_keys[FORECAST_TIME_COLUMN]
            ).to_numpy(),
            "actual": features.y_valid_kwh.to_numpy(dtype=float),
            "prediction": clip_kwh(
                prediction_cf * CAPACITY_KWH[target], target, frozen_spec.clip_policy
            ),
            "capacity": float(CAPACITY_KWH[target]),
        }
    )
    return frame, model, features


def train_unmasked_replay(
    fold: FoldDefinition,
    target: str,
    frozen_spec: WeightSweepSpec,
    feature_builder: Callable[..., ReplayFoldFeatures],
    *,
    fit_model_fn: Callable[..., Any] = fit_weighted_model,
    fit_weights_fn: Callable[..., tuple[np.ndarray, np.ndarray, float]] = fit_fold_weights,
) -> pd.DataFrame:
    """Fit exactly one frozen outer model and return its untouched validation OOF."""

    frame, _, _ = _fit_unmasked_replay(
        fold,
        target,
        frozen_spec,
        feature_builder,
        fit_model_fn=fit_model_fn,
        fit_weights_fn=fit_weights_fn,
    )
    return frame


def _normalized_oof(frame: pd.DataFrame, label: str) -> pd.DataFrame:
    missing = set((*OOF_KEYS, "prediction")).difference(frame.columns)
    if missing:
        raise ValueError(f"{label} is missing OOF columns: {sorted(missing)}")
    normalized = frame.copy()
    normalized[FORECAST_TIME_COLUMN] = pd.to_datetime(
        normalized[FORECAST_TIME_COLUMN], errors="raise"
    )
    if normalized.duplicated(list(OOF_KEYS)).any():
        raise ValueError(f"{label} contains duplicate OOF keys")
    normalized.sort_values(list(OOF_KEYS), kind="stable", inplace=True)
    normalized.reset_index(drop=True, inplace=True)
    prediction = pd.to_numeric(normalized["prediction"], errors="coerce").to_numpy(
        dtype=float
    )
    if not np.isfinite(prediction).all():
        raise ValueError(f"{label} contains non-finite predictions")
    return normalized


def assert_replay_parity(
    anchor_oof: pd.DataFrame,
    replay_oof: pd.DataFrame,
    atol_kwh: float = 1e-9,
) -> None:
    """Require identical OOF keys and absolute V3 prediction parity."""

    if not np.isfinite(atol_kwh) or atol_kwh < 0:
        raise ValueError("atol_kwh must be finite and nonnegative")
    anchor = _normalized_oof(anchor_oof, "anchor")
    replay = _normalized_oof(replay_oof, "replay")
    if not anchor.loc[:, OOF_KEYS].equals(replay.loc[:, OOF_KEYS]):
        raise ValueError("replay OOF key mismatch")
    delta = np.abs(
        replay["prediction"].to_numpy(dtype=float)
        - anchor["prediction"].to_numpy(dtype=float)
    )
    max_delta = float(delta.max(initial=0.0))
    if max_delta > atol_kwh:
        raise ValueError(
            f"replay prediction parity failed: max_abs_kwh={max_delta:.12g}, "
            f"atol_kwh={atol_kwh:.12g}"
        )


def _assert_same_actual(first: pd.DataFrame, second: pd.DataFrame, label: str) -> None:
    if "actual" not in first or "actual" not in second:
        return
    if not np.allclose(
        first["actual"].to_numpy(dtype=float),
        second["actual"].to_numpy(dtype=float),
        rtol=0.0,
        atol=1e-12,
    ):
        raise ValueError(f"{label} actual values differ")


def build_masked_slot_baseline(
    anchor_ensemble: pd.DataFrame,
    anchor_lgb: pd.DataFrame,
    masked_replay: pd.DataFrame,
) -> pd.DataFrame:
    """Replace only the frozen V3 ensemble LightGBM slot and capacity-clip it."""

    ensemble = _normalized_oof(anchor_ensemble, "anchor ensemble")
    lgb = _normalized_oof(anchor_lgb, "anchor LGB")
    masked = _normalized_oof(masked_replay, "masked replay")
    if not ensemble.loc[:, OOF_KEYS].equals(lgb.loc[:, OOF_KEYS]) or not lgb.loc[
        :, OOF_KEYS
    ].equals(masked.loc[:, OOF_KEYS]):
        raise ValueError("masked slot inputs have different OOF keys")
    _assert_same_actual(ensemble, lgb, "ensemble/LGB")
    _assert_same_actual(lgb, masked, "LGB/masked replay")
    weights = ensemble["target"].map(LGB_SLOT_WEIGHTS)
    if weights.isna().any():
        raise ValueError("masked slot input has an unknown target")
    result = ensemble.copy()
    if "capacity" not in result:
        result["capacity"] = result["target"].map(CAPACITY_KWH).astype(float)
    capacity = pd.to_numeric(result["capacity"], errors="coerce").to_numpy(dtype=float)
    expected_capacity = result["target"].map(CAPACITY_KWH).to_numpy(dtype=float)
    if not np.isfinite(capacity).all() or not np.array_equal(capacity, expected_capacity):
        raise ValueError("masked slot capacity differs from the frozen target capacity")
    replaced = result["prediction"].to_numpy(dtype=float) + weights.to_numpy(
        dtype=float
    ) * (
        masked["prediction"].to_numpy(dtype=float)
        - lgb["prediction"].to_numpy(dtype=float)
    )
    result["prediction"] = np.minimum(np.maximum(replaced, 0.0), capacity)
    return result


def _assert_masked_boundary(
    unmasked: ReplayFoldFeatures,
    masked: ReplayFoldFeatures,
) -> None:
    pd.testing.assert_frame_equal(
        unmasked.x_fit.reset_index(drop=True),
        masked.x_fit.reset_index(drop=True),
        check_exact=True,
    )
    pd.testing.assert_series_equal(
        unmasked.y_fit_kwh.reset_index(drop=True),
        masked.y_fit_kwh.reset_index(drop=True),
        check_exact=True,
    )
    pd.testing.assert_series_equal(
        unmasked.y_valid_kwh.reset_index(drop=True),
        masked.y_valid_kwh.reset_index(drop=True),
        check_exact=True,
    )
    left_keys = unmasked.valid_keys.copy()
    right_keys = masked.valid_keys.copy()
    left_keys[FORECAST_TIME_COLUMN] = pd.to_datetime(left_keys[FORECAST_TIME_COLUMN])
    right_keys[FORECAST_TIME_COLUMN] = pd.to_datetime(right_keys[FORECAST_TIME_COLUMN])
    pd.testing.assert_frame_equal(
        left_keys.reset_index(drop=True), right_keys.reset_index(drop=True)
    )
    if tuple(unmasked.x_valid.columns) != tuple(masked.x_valid.columns):
        raise ValueError("masking changed validation feature schema")


def _project_blocks(
    prototypes: pd.DataFrame, fold: FoldDefinition
) -> pd.DataFrame:
    projected = prototypes.copy()
    starts: list[pd.Timestamp] = []
    cursor = fold.valid_start
    for length in projected["block_length_hours"].astype(int):
        end = cursor + pd.Timedelta(hours=int(length))
        if end > fold.valid_end:
            raise ValueError(f"mask prototypes exceed validation window {fold.fold_id}")
        starts.append(cursor)
        cursor = end
    projected["apply_start"] = starts
    projected["evaluation_fold_id"] = fold.fold_id
    return projected


def _csv_artifact_frame(frame: pd.DataFrame) -> pd.DataFrame:
    output = frame.copy()
    if "grid_pattern" in output:
        output["grid_pattern"] = output["grid_pattern"].map(
            lambda value: json.dumps(value, ensure_ascii=False, separators=(",", ":"))
        )
    return output


def _publish_artifacts(
    output_root: Path,
    parity: pd.DataFrame,
    mask_blocks: pd.DataFrame,
    masked_predictions: pd.DataFrame,
) -> Path:
    output_root = Path(output_root)
    parent = output_root / "reports" / "artifacts"
    destination = parent / ARTIFACT_RUN_ID
    if destination.exists():
        raise FileExistsError(f"masked replay artifact already exists: {destination}")
    parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{ARTIFACT_RUN_ID}.", suffix=".tmp", dir=parent))
    try:
        _csv_artifact_frame(parity).to_csv(staging / "parity.csv", index=False)
        _csv_artifact_frame(mask_blocks).to_csv(staging / "mask_blocks.csv", index=False)
        _csv_artifact_frame(masked_predictions).to_csv(
            staging / "masked_predictions.csv", index=False
        )
        forbidden = [
            path
            for path in staging.rglob("*.csv")
            if path.name == "submission.csv" or path.name.endswith("_submit.csv")
        ]
        if forbidden:
            raise ValueError("masked replay staging contains a submission artifact")
        os.replace(staging, destination)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return destination


def run_masked_replay_control(
    anchor_oof: pd.DataFrame,
    frozen_spec: WeightSweepSpec,
    natural_availability_rows: pd.DataFrame,
    feature_builder: Callable[..., ReplayFoldFeatures],
    *,
    output_root: Path,
    source: str,
    fold_definitions: Sequence[FoldDefinition] | None = None,
    history_folds_by_fold: Mapping[object, Sequence[str]],
    fit_model_fn: Callable[..., Any] = fit_weighted_model,
    fit_weights_fn: Callable[..., tuple[np.ndarray, np.ndarray, float]] = fit_fold_weights,
    atol_kwh: float = 1e-9,
) -> dict[str, Any]:
    """Run parity-gated masked validation with one fit per frozen outer fold."""

    folds = list(fold_definitions or rolling_fold_definitions())
    if not folds or len({(fold.target, fold.fold_id) for fold in folds}) != len(folds):
        raise ValueError("fold_definitions must be non-empty and unique by target/fold")
    if fold_definitions is None and len(folds) != 9:
        raise ValueError("production masked replay requires exactly nine outer folds")
    source = str(source).upper()
    normalized_anchor = _normalized_oof(anchor_oof, "anchor")
    parity_rows: list[dict[str, Any]] = []
    all_blocks: list[pd.DataFrame] = []
    masked_parts: list[pd.DataFrame] = []
    fit_count = 0

    for fold in folds:
        history_folds = history_folds_by_fold.get((fold.target, fold.fold_id))
        if history_folds is None:
            history_folds = history_folds_by_fold.get(fold.fold_id)
        if history_folds is None:
            raise ValueError(f"missing history-fold contract for {fold.fold_id}")
        if fold.fold_id in {str(value) for value in history_folds}:
            raise ValueError(f"mask history for {fold.fold_id} includes its evaluation fold")
        prototypes = derive_mask_blocks(natural_availability_rows, history_folds)
        prototypes = prototypes.loc[
            prototypes["target"].eq(fold.target)
            & prototypes["source"].eq(source)
        ].reset_index(drop=True)
        if prototypes.empty:
            raise ValueError(
                f"no teacher-blind natural mask prototype for {fold.target}/{fold.fold_id}/{source}"
            )
        projected = _project_blocks(prototypes, fold)

        unmasked_oof, model, unmasked_features = _fit_unmasked_replay(
            fold,
            fold.target,
            frozen_spec,
            feature_builder,
            fit_model_fn=fit_model_fn,
            fit_weights_fn=fit_weights_fn,
        )
        fit_count += 1
        anchor_fold = normalized_anchor.loc[
            normalized_anchor["target"].eq(fold.target)
            & normalized_anchor["fold_id"].eq(fold.fold_id)
        ]
        assert_replay_parity(anchor_fold, unmasked_oof, atol_kwh=atol_kwh)
        maximum_delta = float(
            np.abs(
                _normalized_oof(anchor_fold, "anchor fold")["prediction"].to_numpy(dtype=float)
                - _normalized_oof(unmasked_oof, "replay fold")["prediction"].to_numpy(dtype=float)
            ).max(initial=0.0)
        )
        parity_rows.append(
            {
                "target": fold.target,
                "fold_id": fold.fold_id,
                "row_count": len(unmasked_oof),
                "max_abs_prediction_delta_kwh": maximum_delta,
                "atol_kwh": atol_kwh,
                "parity_status": "PASS",
            }
        )

        masked_features = _build_features(
            feature_builder,
            fold,
            fold.target,
            mask_blocks=projected,
            source=source,
        )
        try:
            _assert_masked_boundary(unmasked_features, masked_features)
        except AssertionError as error:
            raise ValueError(
                f"masking changed outer-train data, labels, keys, or schema for {fold.fold_id}"
            ) from error
        _assert_frozen_feature_schema(frozen_spec, fold.target, masked_features.x_valid.columns)
        masked_x_valid = coerce_numeric_frame(
            masked_features.x_valid.loc[:, unmasked_features.x_valid.columns]
        )
        masked_cf = np.asarray(model.predict(masked_x_valid), dtype=float)
        if masked_cf.shape != (len(masked_x_valid),) or not np.isfinite(masked_cf).all():
            raise ValueError(f"{fold.target}/{fold.fold_id} masked predictions are invalid")
        masked_parts.append(
            pd.DataFrame(
                {
                    "target": fold.target,
                    "fold_id": fold.fold_id,
                    FORECAST_TIME_COLUMN: pd.to_datetime(
                        masked_features.valid_keys[FORECAST_TIME_COLUMN]
                    ).to_numpy(),
                    "actual": masked_features.y_valid_kwh.to_numpy(dtype=float),
                    "prediction": clip_kwh(
                        masked_cf * CAPACITY_KWH[fold.target],
                        fold.target,
                        frozen_spec.clip_policy,
                    ),
                    "capacity": float(CAPACITY_KWH[fold.target]),
                    "masked_source": source,
                }
            )
        )
        all_blocks.append(projected)

    parity = pd.DataFrame(parity_rows)
    blocks = pd.concat(all_blocks, ignore_index=True)
    masked_predictions = pd.concat(masked_parts, ignore_index=True)
    artifact_root = _publish_artifacts(
        output_root, parity, blocks, masked_predictions
    )
    return {
        "fit_count": fit_count,
        "final_refit_count": 0,
        "parity": parity,
        "mask_blocks": blocks,
        "masked_predictions": masked_predictions,
        "artifact_root": str(artifact_root),
    }


def _target_feature_pair_from_raw(
    raw: RawData,
    target: str,
    *,
    clean_pair: bool,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    ldaps_train = prepare_weather(raw.ldaps_train, "ldaps", interpolate=False)
    gfs_train = prepare_weather(raw.gfs_train, "gfs", interpolate=False)
    ldaps_test = prepare_weather(raw.ldaps_test, "ldaps", interpolate=False)
    gfs_test = prepare_weather(raw.gfs_test, "gfs", interpolate=False)

    train_weather = aggregate_weather_global_from_prepared(
        ldaps_train, "ldaps"
    ).merge(
        aggregate_weather_global_from_prepared(gfs_train, "gfs"),
        on=FORECAST_TIME_COLUMN,
        how="inner",
    )
    test_weather = aggregate_weather_global_from_prepared(ldaps_test, "ldaps").merge(
        aggregate_weather_global_from_prepared(gfs_test, "gfs"),
        on=FORECAST_TIME_COLUMN,
        how="inner",
    )
    train_weather = add_low_cost_interaction_features(
        add_disagreement_features(train_weather)
    )
    test_weather = add_low_cost_interaction_features(add_disagreement_features(test_weather))
    train_df = raw.train_labels.merge(train_weather, on=FORECAST_TIME_COLUMN, how="left")
    test_df = raw.sample_submission[["forecast_id", FORECAST_TIME_COLUMN]].merge(
        test_weather, on=FORECAST_TIME_COLUMN, how="left"
    )
    ldaps_train_spatial, _ = aggregate_weather_spatial_from_prepared(
        ldaps_train, "ldaps", "ldaps", target, raw.turbine_info
    )
    gfs_train_spatial, _ = aggregate_weather_spatial_from_prepared(
        gfs_train, "gfs", "gfs", target, raw.turbine_info
    )
    ldaps_test_spatial, _ = aggregate_weather_spatial_from_prepared(
        ldaps_test, "ldaps", "ldaps", target, raw.turbine_info
    )
    gfs_test_spatial, _ = aggregate_weather_spatial_from_prepared(
        gfs_test, "gfs", "gfs", target, raw.turbine_info
    )
    base = BaseFeatureFrames(
        train_df=train_df,
        test_df=test_df,
        train_spatial={
            target: ldaps_train_spatial.merge(
                gfs_train_spatial, on=FORECAST_TIME_COLUMN, how="left"
            )
        },
        test_spatial={
            target: ldaps_test_spatial.merge(
                gfs_test_spatial, on=FORECAST_TIME_COLUMN, how="left"
            )
        },
        spatial_metadata=pd.DataFrame(),
    )
    train = target_features(base, target, is_test=False)
    test = target_features(base, target, is_test=True)
    if clean_pair:
        train, test, _ = clean_feature_pair(train, test)
    else:
        train = train.replace([np.inf, -np.inf], np.nan)
        test = test.replace([np.inf, -np.inf], np.nan)
    return train, test


class V3RawReplayFeatureBuilder:
    """Production V2 feature builder with validation-only raw masking."""

    def __init__(self, data_dir: Path = Path("open")) -> None:
        self._raw = load_raw_data(Path(data_dir))
        self._labels = self._raw.train_labels[[FORECAST_TIME_COLUMN, *TARGET_COLS]].copy()
        self._labels[FORECAST_TIME_COLUMN] = pd.to_datetime(
            self._labels[FORECAST_TIME_COLUMN], errors="raise"
        )
        self._unmasked: dict[str, pd.DataFrame] = {}

    def _unmasked_target(self, target: str) -> pd.DataFrame:
        if target not in self._unmasked:
            train, _ = _target_feature_pair_from_raw(self._raw, target, clean_pair=True)
            self._unmasked[target] = select_feature_frame(
                train, "spatial_full_hardened"
            )
        return self._unmasked[target]

    def __call__(
        self,
        *,
        fold: FoldDefinition,
        target: str,
        mask_blocks: pd.DataFrame | None = None,
        source: str | None = None,
    ) -> ReplayFoldFeatures:
        anchor_features = self._unmasked_target(target)
        features = anchor_features
        if mask_blocks is not None:
            source_upper = str(source).upper()
            if source_upper not in {"GFS", "LDAPS"}:
                raise ValueError("V3 raw replay masks only GFS or LDAPS")
            raw_column = "gfs_train" if source_upper == "GFS" else "ldaps_train"
            selected_raw = getattr(self._raw, raw_column)
            masked_raw = apply_source_mask(selected_raw, mask_blocks, source_upper)
            masked_bundle = replace(self._raw, **{raw_column: masked_raw})
            masked_train, _ = _target_feature_pair_from_raw(
                masked_bundle, target, clean_pair=False
            )
            missing_columns = set(anchor_features.columns).difference(masked_train.columns)
            if missing_columns:
                raise ValueError(
                    "masked V2 feature builder lost frozen columns: "
                    + ", ".join(sorted(missing_columns))
                )
            features = coerce_numeric_frame(masked_train.loc[:, anchor_features.columns])

        train_mask = (
            self._labels[target].notna()
            & self._labels[FORECAST_TIME_COLUMN].ge(fold.train_start)
            & self._labels[FORECAST_TIME_COLUMN].lt(fold.train_end)
        )
        valid_mask = (
            self._labels[target].notna()
            & self._labels[FORECAST_TIME_COLUMN].ge(fold.valid_start)
            & self._labels[FORECAST_TIME_COLUMN].lt(fold.valid_end)
        )
        return ReplayFoldFeatures(
            x_fit=features.loc[train_mask].copy(),
            y_fit_kwh=self._labels.loc[train_mask, target].copy(),
            x_valid=features.loc[valid_mask].copy(),
            y_valid_kwh=self._labels.loc[valid_mask, target].copy(),
            valid_keys=self._labels.loc[
                valid_mask, [FORECAST_TIME_COLUMN]
            ].copy(),
        )


__all__ = [
    "ARTIFACT_RUN_ID",
    "FrozenLGBReplaySpec",
    "LGB_SLOT_WEIGHTS",
    "ReplayFoldFeatures",
    "V3RawReplayFeatureBuilder",
    "apply_source_mask",
    "assert_replay_parity",
    "build_masked_slot_baseline",
    "derive_mask_blocks",
    "load_frozen_lgb_spec",
    "run_masked_replay_control",
    "train_unmasked_replay",
]
