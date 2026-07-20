from __future__ import annotations

import argparse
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

import source_quality_gbdt_v7 as source_quality
from evaluate_source_quality_gbdt_v7 import load_frozen_phase0a_contract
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
REPLAY_HISTORY_FOLDS = {
    "F1": ("pre_oof",),
    "F2": ("F1",),
    "F3": ("F1", "F2"),
}
EXPECTED_REQUIRED_VECTOR_SETS = {
    "GFS": (
        ("heightAboveGround_10_10u", "heightAboveGround_10_10v"),
        ("heightAboveGround_100_100u", "heightAboveGround_100_100v"),
    ),
    "LDAPS": (
        ("heightAboveGround_10_10u", "heightAboveGround_10_10v"),
        (
            "heightAboveGround_50_50MUmax",
            "heightAboveGround_50_50MUmin",
            "heightAboveGround_50_50MVmax",
            "heightAboveGround_50_50MVmin",
        ),
    ),
}
PARITY_ARTIFACT_COLUMNS = (
    *OOF_KEYS,
    "actual",
    "anchor_prediction",
    "replay_prediction",
    "prediction_delta_kwh",
    "atol_kwh",
    "parity_status",
)
MASK_ARTIFACT_COLUMNS = (
    *MASK_BLOCK_COLUMNS,
    "apply_start",
    "evaluation_fold_id",
)
MASKED_ARTIFACT_COLUMNS = (
    *OOF_KEYS,
    "actual",
    "prediction",
    "capacity",
    "masked_source",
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


def _validated_replay_histories(
    history_folds_by_fold: Mapping[str, Sequence[str]] | None,
) -> dict[str, tuple[str, ...]]:
    supplied = REPLAY_HISTORY_FOLDS if history_folds_by_fold is None else history_folds_by_fold
    normalized = {
        str(evaluation): tuple(str(fold) for fold in histories)
        for evaluation, histories in supplied.items()
    }
    if normalized != REPLAY_HISTORY_FOLDS:
        raise ValueError(
            f"replay history contract differs from frozen histories: {normalized!r}"
        )
    for evaluation in ("F2", "F3"):
        if tuple(source_quality.STAGE_HISTORY_FOLDS[evaluation]) != normalized[evaluation]:
            raise ValueError(
                f"replay history {evaluation} differs from frozen Phase0A stage history"
            )
    for evaluation, histories in normalized.items():
        if evaluation in histories:
            raise ValueError(f"replay history {evaluation} includes its evaluation fold")
    return dict(normalized)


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
    observed_folds = set(rows["fold_id"].astype(str))
    missing_history = sorted(set(requested).difference(observed_folds))
    if missing_history:
        raise ValueError(
            "natural availability is missing requested history folds: "
            + ", ".join(missing_history)
        )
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


def _validate_phase0a_replay_contract(contract: Mapping[str, Any]) -> None:
    expected_scalars = {
        "operational_cutoff": "D-1 14:00 Asia/Seoul",
        "strict_cutoff": True,
        "target_local_grid_count": 4,
        "open_meteo_forbidden": True,
    }
    mismatches = {
        key: (contract.get(key), expected)
        for key, expected in expected_scalars.items()
        if contract.get(key) != expected
    }
    configured_sets = contract.get("required_vector_sets")
    if not isinstance(configured_sets, Mapping):
        mismatches["required_vector_sets"] = (configured_sets, EXPECTED_REQUIRED_VECTOR_SETS)
    else:
        normalized_sets = {
            str(source).upper(): tuple(
                tuple(str(column) for column in vector_set)
                for vector_set in vector_sets
            )
            for source, vector_sets in configured_sets.items()
        }
        if normalized_sets != EXPECTED_REQUIRED_VECTOR_SETS:
            mismatches["required_vector_sets"] = (
                normalized_sets,
                EXPECTED_REQUIRED_VECTOR_SETS,
            )
    if mismatches:
        raise ValueError(f"Phase0A replay contract differs from frozen semantics: {mismatches}")


def _assign_replay_fold_ids(rows: pd.DataFrame) -> pd.DataFrame:
    result = rows.copy()
    forecast = source_quality._kst_aware(result[FORECAST_TIME_COLUMN])
    forecast_naive = forecast.dt.tz_localize(None)
    result[FORECAST_TIME_COLUMN] = forecast
    result["fold_id"] = pd.Series(pd.NA, index=result.index, dtype="object")
    terminal_boundary = pd.Series(False, index=result.index, dtype=bool)
    for target in TARGET_COLS:
        target_mask = result["target"].astype(str).eq(target)
        definitions = [
            fold for fold in rolling_fold_definitions() if fold.target == target
        ]
        if len(definitions) != 3:
            raise ValueError(f"frozen replay requires three folds for {target}")
        result.loc[
            target_mask & forecast_naive.lt(definitions[0].valid_start), "fold_id"
        ] = "pre_oof"
        for definition in definitions:
            suffix = definition.fold_id.rsplit("-", 1)[-1]
            fold_mask = (
                target_mask
                & forecast_naive.ge(definition.valid_start)
                & forecast_naive.lt(definition.valid_end)
            )
            if result.loc[fold_mask, "fold_id"].notna().any():
                raise ValueError("frozen replay fold windows overlap")
            result.loc[fold_mask, "fold_id"] = suffix
        terminal_boundary |= target_mask & forecast_naive.eq(
            definitions[-1].valid_end
        )
    invalid_unassigned = result["fold_id"].isna() & ~terminal_boundary
    if invalid_unassigned.any():
        raise ValueError("raw forecast evidence falls outside frozen pre_oof/F1/F2/F3 windows")
    return result.loc[~terminal_boundary].copy()


def _granular_raw_availability(
    weather: pd.DataFrame,
    source: str,
    target_grid_map: pd.DataFrame,
    contract: Mapping[str, Any],
) -> pd.DataFrame:
    source = str(source).upper()
    aggregate = source_quality.raw_source_availability(
        weather, source, target_grid_map, contract
    )
    if aggregate.empty or not aggregate["raw_mask_state"].eq(
        source_quality.RAW_MASK_AVAILABLE
    ).all():
        reasons = sorted(
            set(
                aggregate.get(
                    "raw_mask_unavailable_reason", pd.Series(["unknown provenance failure"])
                )
                .astype(str)
                .loc[lambda values: values.ne("")]
            )
        )
        raise ValueError(
            f"{source} raw-mask provenance validation failed: "
            + ("; ".join(reasons) if reasons else "unknown reason")
        )
    raw_mask = weather.attrs.get(source_quality.RAW_NAN_MASK_ATTR)
    if not isinstance(raw_mask, source_quality.PackedRawNanMask):
        raise ValueError(f"{source} raw-mask provenance is unavailable")
    vector_sets = EXPECTED_REQUIRED_VECTOR_SETS[source]
    weather_rows = weather.loc[
        :,
        [
            FORECAST_TIME_COLUMN,
            "data_available_kst_dtm",
            "grid_id",
        ],
    ].copy()
    weather_rows[FORECAST_TIME_COLUMN] = source_quality._kst_aware(
        weather_rows[FORECAST_TIME_COLUMN]
    )
    weather_rows["data_available_kst_dtm"] = source_quality._kst_aware(
        weather_rows["data_available_kst_dtm"]
    )
    weather_rows["__raw_position"] = np.arange(len(weather_rows), dtype="int64")
    weather_rows["operational_cutoff_kst_dtm"] = source_quality.operational_cutoff(
        weather_rows[FORECAST_TIME_COLUMN]
    )
    weather_rows["cutoff_ok"] = weather_rows["data_available_kst_dtm"].lt(
        weather_rows["operational_cutoff_kst_dtm"]
    )
    if weather_rows.duplicated([FORECAST_TIME_COLUMN, "grid_id"]).any():
        raise ValueError(f"{source} raw forecast contains duplicate timestamp/grid rows")

    selected_map = target_grid_map.loc[
        target_grid_map["source"].astype(str).str.upper().eq(source),
        ["target", "source", "grid_id", "rank"],
    ].copy()
    expected_counts = selected_map.groupby("target", sort=False)["grid_id"].nunique()
    if expected_counts.to_dict() != {target: 4 for target in TARGET_COLS}:
        raise ValueError(f"{source} target-local grid map must contain exactly four grids")
    aligned = selected_map.merge(
        weather_rows,
        on="grid_id",
        how="inner",
        validate="many_to_many",
    )
    positions = aligned["__raw_position"].to_numpy(dtype="int64")
    complete_sets: list[np.ndarray] = []
    for vector_set in vector_sets:
        complete = np.ones(len(aligned), dtype=bool)
        for component in vector_set:
            complete &= ~raw_mask.to_numpy(component)[positions]
        complete_sets.append(complete)
    aligned["required_vector_complete"] = [
        tuple(bool(complete[position]) for complete in complete_sets)
        for position in range(len(aligned))
    ]
    aligned["raw_available"] = aligned["cutoff_ok"].astype(bool) & np.logical_and.reduce(
        complete_sets
    )
    aligned = _assign_replay_fold_ids(aligned)
    output = aligned.loc[
        :,
        [
            "target",
            "source",
            "fold_id",
            FORECAST_TIME_COLUMN,
            "grid_id",
            "raw_available",
            "cutoff_ok",
            "required_vector_complete",
        ],
    ].copy()
    if output.duplicated(
        ["target", "source", FORECAST_TIME_COLUMN, "grid_id"]
    ).any():
        raise ValueError(f"{source} granular replay availability contains duplicate keys")
    return output


def load_teacher_blind_replay_availability(
    data_dir: Path,
    phase0a_contract_path: Path,
    *,
    history_folds_by_fold: Mapping[str, Sequence[str]] | None = None,
    forecast_loader_fn: Callable[[Path], source_quality.ForecastOnlyInputs] | None = None,
    contract_loader_fn: Callable[[Path], Mapping[str, Any]] | None = None,
) -> pd.DataFrame:
    """Reconstruct per-grid natural availability solely from saved raw forecasts."""

    history_contract = _validated_replay_histories(history_folds_by_fold)
    forecast_loader = forecast_loader_fn or source_quality.load_forecast_only_inputs
    contract_loader = contract_loader_fn or load_frozen_phase0a_contract
    contract = contract_loader(Path(phase0a_contract_path))
    if not isinstance(contract, Mapping):
        raise TypeError("Phase0A contract loader must return a mapping")
    _validate_phase0a_replay_contract(contract)
    inputs = forecast_loader(Path(data_dir))
    if not isinstance(inputs, source_quality.ForecastOnlyInputs):
        raise TypeError("forecast loader must return ForecastOnlyInputs")
    if set(inputs.train) != {"GFS", "LDAPS"}:
        raise ValueError("teacher-blind replay requires saved GFS and LDAPS train forecasts")
    evidence_parts: list[pd.DataFrame] = []
    for source in ("GFS", "LDAPS"):
        weather = inputs.train[source]
        grid_map = source_quality.target_local_grid_map(
            weather, source, inputs.turbine_info, top_n=4
        )
        evidence_parts.append(
            _granular_raw_availability(weather, source, grid_map, contract)
        )
    evidence = pd.concat(evidence_parts, ignore_index=True)
    _reject_teacher_columns(evidence, "teacher-blind replay availability")
    requested_history_folds = {
        fold_id
        for history_folds in history_contract.values()
        for fold_id in history_folds
    }
    missing_history: list[str] = []
    for (target, source), part in evidence.groupby(
        ["target", "source"], sort=True, dropna=False
    ):
        observed = set(part["fold_id"].astype(str))
        missing = sorted(requested_history_folds.difference(observed))
        if missing:
            missing_history.append(f"{target}/{source}: {','.join(missing)}")
    if missing_history:
        raise ValueError(
            "teacher-blind replay availability is missing requested history folds: "
            + "; ".join(missing_history)
        )
    return evidence.sort_values(
        ["target", "source", FORECAST_TIME_COLUMN, "grid_id"], kind="stable"
    ).reset_index(drop=True)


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
    missing = set((*OOF_KEYS, "actual", "prediction")).difference(frame.columns)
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
    actual = pd.to_numeric(normalized["actual"], errors="coerce").to_numpy(
        dtype=float
    )
    if not np.isfinite(actual).all():
        raise ValueError(f"{label} contains non-finite actual values")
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
    if not np.array_equal(
        anchor["actual"].to_numpy(dtype=float),
        replay["actual"].to_numpy(dtype=float),
    ):
        raise ValueError("replay actual parity failed")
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
    if not np.array_equal(
        first["actual"].to_numpy(dtype=float),
        second["actual"].to_numpy(dtype=float),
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


def _require_exact_columns(
    frame: pd.DataFrame, expected: Sequence[str], label: str
) -> None:
    if tuple(frame.columns) != tuple(expected):
        raise ValueError(
            f"staged {label} schema mismatch: expected={tuple(expected)!r}, "
            f"actual={tuple(frame.columns)!r}"
        )


def _require_finite_columns(
    frame: pd.DataFrame, columns: Sequence[str], label: str
) -> None:
    for column in columns:
        values = pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"staged {label} contains non-finite {column}")


def _validate_staged_artifacts(staging: Path) -> None:
    staging = Path(staging)
    expected_files = {
        "parity.csv",
        "mask_blocks.csv",
        "masked_predictions.csv",
    }
    actual_entries = {path.name for path in staging.iterdir()}
    if actual_entries != expected_files or any(
        not (staging / name).is_file() for name in expected_files
    ):
        raise ValueError(
            f"staged masked replay file set mismatch: {sorted(actual_entries)}"
        )
    if any((staging / name).stat().st_size <= 0 for name in expected_files):
        raise ValueError("staged masked replay contains an empty artifact file")
    forbidden = [
        path
        for path in staging.rglob("*")
        if path.is_file()
        and (path.name == "submission.csv" or path.name.endswith("_submit.csv"))
    ]
    if forbidden:
        raise ValueError("staged masked replay contains a submission artifact")

    parity = pd.read_csv(staging / "parity.csv", encoding="utf-8-sig")
    blocks = pd.read_csv(staging / "mask_blocks.csv", encoding="utf-8-sig")
    masked = pd.read_csv(
        staging / "masked_predictions.csv", encoding="utf-8-sig"
    )
    if parity.empty or blocks.empty or masked.empty:
        raise ValueError("staged masked replay artifacts must be nonempty")
    _require_exact_columns(parity, PARITY_ARTIFACT_COLUMNS, "parity")
    _require_exact_columns(blocks, MASK_ARTIFACT_COLUMNS, "mask blocks")
    _require_exact_columns(masked, MASKED_ARTIFACT_COLUMNS, "masked predictions")

    parity[FORECAST_TIME_COLUMN] = pd.to_datetime(
        parity[FORECAST_TIME_COLUMN], errors="raise"
    )
    masked[FORECAST_TIME_COLUMN] = pd.to_datetime(
        masked[FORECAST_TIME_COLUMN], errors="raise"
    )
    for column in ("block_start", "block_end", "apply_start"):
        blocks[column] = pd.to_datetime(blocks[column], errors="raise")
    if parity.duplicated(list(OOF_KEYS)).any():
        raise ValueError("staged parity contains duplicate OOF keys")
    if masked.duplicated(list(OOF_KEYS)).any():
        raise ValueError("staged masked predictions contain duplicate OOF keys")
    if not parity["parity_status"].astype(str).eq("PASS").all():
        raise ValueError("staged parity contains a non-PASS status")
    _require_finite_columns(
        parity,
        (
            "actual",
            "anchor_prediction",
            "replay_prediction",
            "prediction_delta_kwh",
            "atol_kwh",
        ),
        "parity",
    )
    if (parity["atol_kwh"].astype(float) < 0).any():
        raise ValueError("staged parity has a negative tolerance")
    observed_delta = (
        parity["replay_prediction"].to_numpy(dtype=float)
        - parity["anchor_prediction"].to_numpy(dtype=float)
    )
    stored_delta = parity["prediction_delta_kwh"].to_numpy(dtype=float)
    if not np.allclose(
        observed_delta,
        stored_delta,
        rtol=8.0 * np.finfo(float).eps,
        atol=0.0,
    ):
        raise ValueError("staged parity prediction deltas do not reconcile")
    if (
        np.abs(observed_delta)
        > parity["atol_kwh"].to_numpy(dtype=float)
    ).any():
        raise ValueError("staged parity exceeds its tolerance")

    parsed_patterns = blocks["grid_pattern"].map(_pattern_tuple)
    lengths = pd.to_numeric(
        blocks["block_length_hours"], errors="coerce"
    ).to_numpy(dtype=float)
    if (
        not np.isfinite(lengths).all()
        or (lengths <= 0).any()
        or not np.equal(lengths, np.floor(lengths)).all()
    ):
        raise ValueError("staged mask blocks have invalid block lengths")
    for position, pattern in enumerate(parsed_patterns):
        if len(pattern) != int(lengths[position]) or any(not grids for grids in pattern):
            raise ValueError("staged mask block length/grid pattern mismatch")
    elapsed_hours = (
        (blocks["block_end"] - blocks["block_start"]).dt.total_seconds() / 3600.0
        + 1.0
    ).to_numpy(dtype=float)
    if not np.array_equal(elapsed_hours, lengths):
        raise ValueError("staged mask block timestamps do not match block lengths")
    if blocks[["target", "source", "prototype_fold_id", "evaluation_fold_id"]].isna().any().any():
        raise ValueError("staged mask blocks contain missing identity fields")
    if not blocks["source"].astype(str).str.upper().isin(("GFS", "LDAPS")).all():
        raise ValueError("staged mask blocks contain an invalid source")
    for evaluation_fold_id, prototype_fold_id in blocks[
        ["evaluation_fold_id", "prototype_fold_id"]
    ].astype(str).itertuples(index=False, name=None):
        evaluation_suffix = evaluation_fold_id.rsplit("-", 1)[-1]
        allowed_history = REPLAY_HISTORY_FOLDS.get(evaluation_suffix)
        if allowed_history is None or prototype_fold_id not in allowed_history:
            raise ValueError(
                "staged mask block prototype falls outside evaluation history: "
                f"evaluation_fold_id={evaluation_fold_id!r}, "
                f"prototype_fold_id={prototype_fold_id!r}"
            )

    _require_finite_columns(
        masked, ("actual", "prediction", "capacity"), "masked predictions"
    )
    expected_capacity = masked["target"].map(CAPACITY_KWH)
    if expected_capacity.isna().any() or not np.array_equal(
        masked["capacity"].to_numpy(dtype=float),
        expected_capacity.to_numpy(dtype=float),
    ):
        raise ValueError("staged masked prediction capacity differs from frozen capacity")
    prediction = masked["prediction"].to_numpy(dtype=float)
    capacity = masked["capacity"].to_numpy(dtype=float)
    if ((prediction < 0.0) | (prediction > capacity)).any():
        raise ValueError("staged masked prediction lies outside capacity")
    if not masked["masked_source"].astype(str).str.upper().isin(("GFS", "LDAPS")).all():
        raise ValueError("staged masked predictions contain an invalid source")

    parity_replay = parity.loc[:, [*OOF_KEYS, "actual"]].copy()
    parity_replay["prediction"] = parity["replay_prediction"].to_numpy(dtype=float)
    masked_keys = masked.loc[:, [*OOF_KEYS, "actual", "prediction"]].copy()
    normalized_parity = _normalized_oof(parity_replay, "staged parity")
    normalized_masked = _normalized_oof(masked_keys, "staged masked predictions")
    if not normalized_parity.loc[:, OOF_KEYS].equals(
        normalized_masked.loc[:, OOF_KEYS]
    ):
        raise ValueError("staged parity/masked OOF keys differ")
    if not np.array_equal(
        normalized_parity["actual"].to_numpy(dtype=float),
        normalized_masked["actual"].to_numpy(dtype=float),
    ):
        raise ValueError("staged parity/masked actual values differ")
    block_scope = set(
        blocks[["target", "evaluation_fold_id", "source"]].itertuples(
            index=False, name=None
        )
    )
    masked_scope = set(
        masked[["target", "fold_id", "masked_source"]].itertuples(
            index=False, name=None
        )
    )
    if masked_scope != block_scope:
        raise ValueError("staged mask block and prediction scopes differ")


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
        _validate_staged_artifacts(staging)
        if destination.exists():
            raise FileExistsError(
                f"masked replay artifact appeared during staging: {destination}"
            )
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
    history_folds_by_fold: Mapping[str, Sequence[str]] | None = None,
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
    history_contract = _validated_replay_histories(history_folds_by_fold)
    normalized_anchor = _normalized_oof(anchor_oof, "anchor")
    projected_by_fold: dict[tuple[str, str], pd.DataFrame] = {}
    source_rows = natural_availability_rows.loc[
        natural_availability_rows["source"].astype(str).str.upper().eq(source)
    ].copy()
    for fold in folds:
        evaluation_suffix = fold.fold_id.rsplit("-", 1)[-1]
        if evaluation_suffix not in history_contract:
            raise ValueError(f"unknown normalized evaluation fold: {fold.fold_id}")
        history_folds = history_contract[evaluation_suffix]
        target_rows = source_rows.loc[source_rows["target"].astype(str).eq(fold.target)]
        prototypes = derive_mask_blocks(target_rows, history_folds)
        if prototypes.empty:
            raise ValueError(
                f"no teacher-blind natural mask prototype for {fold.target}/{fold.fold_id}/{source}"
            )
        projected_by_fold[(fold.target, fold.fold_id)] = _project_blocks(
            prototypes.reset_index(drop=True), fold
        )

    untouched_cache: list[
        tuple[FoldDefinition, pd.DataFrame, Any, ReplayFoldFeatures]
    ] = []
    for fold in folds:
        unmasked_oof, model, unmasked_features = _fit_unmasked_replay(
            fold,
            fold.target,
            frozen_spec,
            feature_builder,
            fit_model_fn=fit_model_fn,
            fit_weights_fn=fit_weights_fn,
        )
        untouched_cache.append((fold, unmasked_oof, model, unmasked_features))

    untouched_oof = pd.concat(
        [item[1] for item in untouched_cache], ignore_index=True
    )
    assert_replay_parity(normalized_anchor, untouched_oof, atol_kwh=atol_kwh)
    normalized_replay = _normalized_oof(untouched_oof, "complete replay")
    prediction_delta = (
        normalized_replay["prediction"].to_numpy(dtype=float)
        - normalized_anchor["prediction"].to_numpy(dtype=float)
    )
    parity = normalized_anchor.loc[:, OOF_KEYS].copy()
    parity["actual"] = normalized_anchor["actual"].to_numpy(dtype=float)
    parity["anchor_prediction"] = normalized_anchor["prediction"].to_numpy(dtype=float)
    parity["replay_prediction"] = normalized_replay["prediction"].to_numpy(dtype=float)
    parity["prediction_delta_kwh"] = prediction_delta
    parity["atol_kwh"] = float(atol_kwh)
    parity["parity_status"] = "PASS"

    all_blocks = [
        projected_by_fold[(fold.target, fold.fold_id)] for fold in folds
    ]
    masked_parts: list[pd.DataFrame] = []
    for fold, _unmasked_oof, model, unmasked_features in untouched_cache:
        projected = projected_by_fold[(fold.target, fold.fold_id)]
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
    blocks = pd.concat(all_blocks, ignore_index=True)
    masked_predictions = pd.concat(masked_parts, ignore_index=True)
    artifact_root = _publish_artifacts(
        output_root, parity, blocks, masked_predictions
    )
    return {
        "fit_count": len(untouched_cache),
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


def eligible_replay_sources(natural_availability_rows: pd.DataFrame) -> list[str]:
    """Return sources with one teacher-blind outage prototype for every outer fold."""

    if not isinstance(natural_availability_rows, pd.DataFrame):
        raise TypeError("natural_availability_rows must be a DataFrame")
    if natural_availability_rows.empty:
        return []
    _reject_teacher_columns(natural_availability_rows, "natural availability")
    if "source" not in natural_availability_rows:
        raise ValueError("natural availability is missing source")
    eligible: list[str] = []
    for source in ("GFS", "LDAPS"):
        source_rows = natural_availability_rows.loc[
            natural_availability_rows["source"].astype(str).str.upper().eq(source)
        ]
        if source_rows.empty:
            continue
        complete = True
        for fold in rolling_fold_definitions():
            history = REPLAY_HISTORY_FOLDS[fold.fold_id.rsplit("-", 1)[-1]]
            target_rows = source_rows.loc[
                source_rows["target"].astype(str).eq(fold.target)
            ]
            try:
                prototypes = derive_mask_blocks(target_rows, history)
            except ValueError:
                complete = False
                break
            if prototypes.empty:
                complete = False
                break
        if complete:
            eligible.append(source)
    return eligible


def _write_replay_closure(output_root: Path, payload: Mapping[str, Any]) -> Path:
    destination = (
        Path(output_root)
        / "reports/artifacts"
        / ARTIFACT_RUN_ID
        / "closure.json"
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(
        prefix=".closure.", suffix=".tmp", dir=destination.parent
    )
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            json.dump(
                dict(payload),
                stream,
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
                allow_nan=False,
            )
            stream.write("\n")
        os.replace(temporary, destination)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise
    return destination


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run GBDT V7 masked LGB replay")
    parser.add_argument("--anchor-config", type=Path, required=True)
    parser.add_argument("--anchor-oof", type=Path, required=True)
    parser.add_argument(
        "--contract",
        type=Path,
        default=Path("configs/gbdt_v7_source_quality_contract.json"),
    )
    parser.add_argument("--data-dir", type=Path, default=Path("open"))
    parser.add_argument("--output-root", type=Path, default=Path("."))
    args = parser.parse_args(argv)
    frozen_spec = load_frozen_lgb_spec(args.anchor_config)
    anchor_oof = pd.read_csv(args.anchor_oof, encoding="utf-8-sig")
    availability = load_teacher_blind_replay_availability(
        args.data_dir, args.contract
    )
    sources = eligible_replay_sources(availability)
    if not sources:
        _write_replay_closure(
            args.output_root,
            {
                "version": "gbdt_v7_masked_replay_closure_v1",
                "state": "SYNTHETIC_BASELINE_UNAVAILABLE",
                "reason": "NO_TEACHER_BLIND_OUTAGE_PROTOTYPE",
                "eligible_sources": [],
                "fit_count": 0,
                "final_refit_count": 0,
            },
        )
        print(
            json.dumps(
                {
                    "state": "SYNTHETIC_BASELINE_UNAVAILABLE",
                    "fit_count": 0,
                    "final_refit_count": 0,
                },
                ensure_ascii=False,
                sort_keys=True,
                allow_nan=False,
            )
        )
        return 0
    source = sources[0]
    builder = V3RawReplayFeatureBuilder(args.data_dir)
    result = run_masked_replay_control(
        anchor_oof,
        frozen_spec,
        availability,
        builder,
        output_root=args.output_root,
        source=source,
    )
    _write_replay_closure(
        args.output_root,
        {
            "version": "gbdt_v7_masked_replay_closure_v1",
            "state": "TRAINED",
            "reason": "TEACHER_BLIND_OUTAGE_PROTOTYPE_AVAILABLE",
            "eligible_sources": sources,
            "selected_source": source,
            "fit_count": int(result["fit_count"]),
            "final_refit_count": int(result["final_refit_count"]),
        },
    )
    print(
        json.dumps(
            {
                "state": "TRAINED",
                "source": source,
                "fit_count": int(result["fit_count"]),
                "final_refit_count": int(result["final_refit_count"]),
                "artifact_root": str(result["artifact_root"]),
            },
            ensure_ascii=False,
            sort_keys=True,
            allow_nan=False,
        )
    )
    return 0


__all__ = [
    "ARTIFACT_RUN_ID",
    "FrozenLGBReplaySpec",
    "LGB_SLOT_WEIGHTS",
    "REPLAY_HISTORY_FOLDS",
    "ReplayFoldFeatures",
    "V3RawReplayFeatureBuilder",
    "apply_source_mask",
    "assert_replay_parity",
    "build_masked_slot_baseline",
    "derive_mask_blocks",
    "eligible_replay_sources",
    "load_frozen_lgb_spec",
    "load_teacher_blind_replay_availability",
    "main",
    "run_masked_replay_control",
    "train_unmasked_replay",
]


if __name__ == "__main__":
    raise SystemExit(main())
