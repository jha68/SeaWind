from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import tempfile
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import lightgbm as lgb

from features_gbdt_v2 import CAPACITY_KWH, TARGET_COLS
from features_gbdt_v9 import materialize_v9_candidate_target_schema
from gbdt_v9 import (
    StageAccess,
    V9Catalog,
    V9Contract,
    allowed_metric_partitions,
    assert_stage_access,
    canonical_sha256,
    load_v9_contract,
)
from metrics_gbdt_v5 import ficr_class, summarize_official_metrics
from train_gbdt_backbone_v3 import feature_schema_hash, file_sha256, software_versions
from train_gbdt_v9 import (
    SIGNATURE_FIELDS,
    CandidateArtifact,
    _code_hashes,
    _fingerprint_rows,
    _fold_payload,
    _load_training_gate,
    _reject_symlink_components,
    _signature_hash,
    build_surface_artifact_evidence,
    fit_row_masks,
    train_v9_candidate,
    validate_surface_authorization,
    v9_lgb_spec,
)
from validation_gbdt_v3 import (
    FOLD_SCHEMA_VERSION,
    assert_oof_keys,
    fold_masks,
    fold_schema_fingerprint,
    oof_key_fingerprint,
    rolling_fold_definitions,
)


FORECAST_TIME_COLUMN = "forecast_kst_dtm"
OOF_KEYS = ("target", "fold_id", FORECAST_TIME_COLUMN)
FINAL_SCHEMA_PATH = Path(__file__).resolve().with_name(
    "configs"
) / "gbdt_v9_final_feature_schema.json"
SURFACE_RUN_IDS = {
    "C0": "v9_lgb_native_replay",
    "C1": "v9_lgb_official_only_control",
}
REPLAY_LIMITS = {
    "correlation_min": 0.999,
    "score_abs_delta_max": 0.0005,
    "mean_absolute_delta_capacity_max": 0.001,
    "p99_absolute_delta_capacity_max": 0.005,
    "max_absolute_delta_capacity_max": 0.02,
    "volume_abs_shift_max": 0.005,
}
_SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")
_CANDIDATE_CORE = {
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


@dataclass(frozen=True)
class Selection:
    stage: str
    selected_candidate_id: str
    selected_run_id: str
    selection_history: tuple[str, ...]
    ranking: tuple[tuple[str, float, float, float, int, int], ...]


def _normalize_oof(
    frame: pd.DataFrame,
    label: str,
    *,
    require_f1: bool,
) -> pd.DataFrame:
    if not isinstance(frame, pd.DataFrame):
        raise TypeError(f"{label} must be a DataFrame")
    required = {*OOF_KEYS, "actual", "prediction"}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"{label} is missing OOF columns: {missing}")
    normalized = frame.copy()
    normalized[FORECAST_TIME_COLUMN] = pd.to_datetime(
        normalized[FORECAST_TIME_COLUMN], errors="raise"
    )
    if normalized.duplicated(list(OOF_KEYS)).any():
        raise ValueError(f"{label} contains duplicate canonical OOF keys")
    if require_f1 and not normalized["fold_id"].astype(str).str.endswith("-F1").all():
        raise ValueError(f"{label} surface rows must contain only F1 folds")
    for column in ("actual", "prediction"):
        values = pd.to_numeric(normalized[column], errors="coerce").to_numpy(
            dtype=float
        )
        if not np.isfinite(values).all():
            raise ValueError(f"{label} contains non-finite {column}")
        normalized[column] = values
    expected_capacity = normalized["target"].map(CAPACITY_KWH)
    if expected_capacity.isna().any():
        raise ValueError(f"{label} contains an unknown target")
    if "capacity" in normalized:
        capacity = pd.to_numeric(normalized["capacity"], errors="coerce")
        if not np.array_equal(
            capacity.to_numpy(dtype=float), expected_capacity.to_numpy(dtype=float)
        ):
            raise ValueError(f"{label} capacity differs from the frozen target capacity")
    normalized["capacity"] = expected_capacity.astype(float)
    if (
        normalized["prediction"].lt(0.0)
        | normalized["prediction"].gt(normalized["capacity"])
    ).any():
        raise ValueError(f"{label} prediction violates the capacity clip")
    normalized.sort_values(list(OOF_KEYS), kind="stable", inplace=True)
    normalized.reset_index(drop=True, inplace=True)
    return normalized


def _same_keys(left: pd.DataFrame, right: pd.DataFrame) -> bool:
    return left.loc[:, OOF_KEYS].equals(right.loc[:, OOF_KEYS])


def _matched_metric_rows(
    anchor_rows: pd.DataFrame,
    candidate_rows: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    anchor = _normalize_oof(anchor_rows, "metric anchor", require_f1=False)
    candidate = _normalize_oof(
        candidate_rows, "metric candidate", require_f1=False
    )
    if not _same_keys(anchor, candidate):
        raise ValueError("candidate and anchor canonical OOF keys differ")
    if not np.array_equal(
        anchor["actual"].to_numpy(dtype=float),
        candidate["actual"].to_numpy(dtype=float),
    ):
        raise ValueError("candidate and anchor actual values differ")
    return anchor, candidate


def pooled_official_delta(
    anchor_rows: pd.DataFrame,
    candidate_rows: pd.DataFrame,
) -> dict[str, float]:
    """Recompute candidate-minus-anchor official metrics on matched pooled rows."""

    anchor, candidate = _matched_metric_rows(anchor_rows, candidate_rows)
    official = anchor["actual"].ge(0.10 * anchor["capacity"])
    if not official.any():
        raise ValueError("pooled metric has an empty official population")
    anchor_official = anchor.loc[official]
    candidate_official = candidate.loc[official]
    anchor_metrics = summarize_official_metrics(anchor_official)
    candidate_metrics = summarize_official_metrics(candidate_official)
    metric_values = [
        float(value)
        for metrics in (anchor_metrics, candidate_metrics)
        for key, value in metrics.items()
        if key != "official_eval_rows"
    ]
    if not np.isfinite(metric_values).all():
        raise ValueError("pooled official metrics must all be finite")
    anchor_volume = float(anchor_official["prediction"].sum())
    candidate_volume = float(candidate_official["prediction"].sum())
    if not np.isfinite(anchor_volume) or anchor_volume <= 0.0:
        raise ValueError("anchor official prediction volume must be positive and finite")
    if not np.isfinite(candidate_volume):
        raise ValueError("candidate official prediction volume must be finite")
    volume_ratio = candidate_volume / anchor_volume
    result = {
        "official_score_delta": float(
            candidate_metrics["official_score"] - anchor_metrics["official_score"]
        ),
        "official_ficr_delta": float(
            candidate_metrics["official_ficr"] - anchor_metrics["official_ficr"]
        ),
        "official_one_minus_nmae_delta": float(
            candidate_metrics["official_one_minus_nmae"]
            - anchor_metrics["official_one_minus_nmae"]
        ),
        "official_nmae_delta": float(
            candidate_metrics["official_nmae"] - anchor_metrics["official_nmae"]
        ),
        "prediction_volume_ratio": float(volume_ratio),
        "prediction_volume_abs_shift": float(abs(volume_ratio - 1.0)),
        "official_eval_rows": int(candidate_metrics["official_eval_rows"]),
    }
    if any(
        not np.isfinite(float(value))
        for key, value in result.items()
        if key != "official_eval_rows"
    ):
        raise ValueError("pooled official delta contains non-finite evidence")
    return result


def ficr_migration(
    anchor_rows: pd.DataFrame,
    candidate_rows: pd.DataFrame,
) -> pd.DataFrame:
    """Return actual-weighted FiCR class migration on matched official rows."""

    anchor, candidate = _matched_metric_rows(anchor_rows, candidate_rows)
    official = anchor["actual"].ge(0.10 * anchor["capacity"])
    before = anchor.loc[official].copy()
    after = candidate.loc[official].copy()
    columns = [
        "target",
        "before_unit_price",
        "after_unit_price",
        "error_direction",
        "row_count",
        "actual_mass",
        "settlement_delta_numerator",
    ]
    if before.empty:
        return pd.DataFrame(columns=columns)
    before_rate = (
        before["prediction"].to_numpy(dtype=float)
        - before["actual"].to_numpy(dtype=float)
    ) / before["capacity"].to_numpy(dtype=float)
    after_rate = np.abs(
        after["prediction"].to_numpy(dtype=float)
        - after["actual"].to_numpy(dtype=float)
    ) / after["capacity"].to_numpy(dtype=float)
    working = pd.DataFrame(
        {
            "target": before["target"].to_numpy(),
            "before_unit_price": ficr_class(np.abs(before_rate)),
            "after_unit_price": ficr_class(after_rate),
            "error_direction": np.select(
                (before_rate > 0.0, before_rate < 0.0),
                ("over", "under"),
                default="neutral",
            ),
            "actual": before["actual"].to_numpy(dtype=float),
        }
    )
    working["settlement_delta_numerator"] = working["actual"] * (
        working["after_unit_price"] - working["before_unit_price"]
    )
    result = (
        working.groupby(
            ["target", "before_unit_price", "after_unit_price", "error_direction"],
            sort=True,
            observed=True,
        )
        .agg(
            row_count=("actual", "size"),
            actual_mass=("actual", "sum"),
            settlement_delta_numerator=("settlement_delta_numerator", "sum"),
        )
        .reset_index()
    )
    return result.loc[:, columns]


def load_forward_partition(
    path: Path,
    candidate_run_id: str,
    fold_partition: str,
    access: StageAccess,
) -> pd.DataFrame:
    """Read a metric partition only after fail-closed stage authorization."""

    allowed = allowed_metric_partitions(fold_partition, access)
    assert_stage_access(candidate_run_id, fold_partition, allowed)
    return pd.read_parquet(Path(path))


def _selection_entry_rows(
    entry: Mapping[str, Any],
    stages: tuple[str, ...],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    candidate_parts = entry.get("candidate_rows")
    control_parts = entry.get("control_rows")
    if not isinstance(candidate_parts, Mapping) or not isinstance(
        control_parts, Mapping
    ):
        raise ValueError("selection entry lacks candidate/control row partitions")
    candidate_rows: list[pd.DataFrame] = []
    control_rows: list[pd.DataFrame] = []
    for stage in stages:
        if stage not in candidate_parts or stage not in control_parts:
            raise ValueError(f"selection entry lacks required {stage} rows")
        candidate = candidate_parts[stage]
        control = control_parts[stage]
        if not isinstance(candidate, pd.DataFrame) or not isinstance(
            control, pd.DataFrame
        ):
            raise TypeError(f"selection {stage} rows must be DataFrames")
        _assert_exact_stage_rows(candidate, stage, "candidate")
        _assert_exact_stage_rows(control, stage, "control")
        candidate_normalized, control_normalized = _matched_metric_rows(
            candidate, control
        )
        for target in TARGET_COLS:
            target_mask = candidate_normalized["target"].eq(target)
            official_mask = target_mask & candidate_normalized["actual"].ge(
                0.10 * candidate_normalized["capacity"]
            )
            if not target_mask.any() or not official_mask.any():
                raise ValueError(
                    f"selection {stage} rows must include official rows for every frozen target"
                )
        candidate_rows.append(candidate)
        control_rows.append(control)
    return (
        pd.concat(candidate_rows, ignore_index=True),
        pd.concat(control_rows, ignore_index=True),
    )


def _assert_exact_stage_rows(
    frame: pd.DataFrame,
    stage: str,
    label: str,
) -> None:
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise ValueError(f"{label} {stage} partition rows are empty")
    required = {"target", "fold_id", FORECAST_TIME_COLUMN, "actual", "prediction"}
    if not required.issubset(frame.columns):
        raise ValueError(f"{label} {stage} partition lacks canonical columns")
    if set(frame["target"].astype(str)) != set(TARGET_COLS):
        raise ValueError(f"{label} {stage} partition must cover every frozen target")
    expected_fold = {
        "kpx_group_1": f"G12-{stage}",
        "kpx_group_2": f"G12-{stage}",
        "kpx_group_3": f"G3-{stage}",
    }
    expected = frame["target"].map(expected_fold)
    if expected.isna().any() or not frame["fold_id"].astype(str).eq(expected).all():
        raise ValueError(
            f"{label} {stage} partition fold_id suffix/target role mismatch"
        )


@lru_cache(maxsize=None)
def _frozen_candidate_feature_count(candidate_id: str) -> int:
    return int(
        sum(
            len(
                materialize_v9_candidate_target_schema(
                    FINAL_SCHEMA_PATH, candidate_id, target
                )
            )
            for target in TARGET_COLS
        )
    )


def _candidate_scorecard(
    candidate_id: str,
    entry: Mapping[str, Any],
    stages: tuple[str, ...],
    catalog: V9Catalog,
) -> tuple[str, float, float, float, int, int]:
    frozen = catalog.by_id(candidate_id)
    if entry.get("candidate_id") != frozen.candidate_id or entry.get(
        "run_id"
    ) != frozen.run_id:
        raise ValueError("selection entry differs from the frozen catalog")
    if frozen.candidate_id not in {"C2", "C3", "C4", "C5"}:
        raise ValueError("forward source selection accepts only C2 through C5")
    feature_count = entry.get("feature_count")
    frozen_feature_count = _frozen_candidate_feature_count(frozen.candidate_id)
    if type(feature_count) is not int or feature_count != frozen_feature_count:
        raise ValueError("selection feature_count differs from frozen final schema")
    candidate_rows, control_rows = _selection_entry_rows(entry, stages)
    delta = pooled_official_delta(control_rows, candidate_rows)
    target_deltas = []
    for target in TARGET_COLS:
        candidate_target = candidate_rows.loc[candidate_rows["target"].eq(target)]
        control_target = control_rows.loc[control_rows["target"].eq(target)]
        if candidate_target.empty or control_target.empty:
            raise ValueError("selection rows must include every frozen target")
        target_deltas.append(
            pooled_official_delta(control_target, candidate_target)[
                "official_score_delta"
            ]
        )
    catalog_order = next(
        index
        for index, candidate in enumerate(catalog.candidates)
        if candidate.candidate_id == frozen.candidate_id
    )
    return (
        frozen.candidate_id,
        float(delta["official_score_delta"]),
        float(delta["official_ficr_delta"]),
        float(min(target_deltas)),
        int(feature_count),
        int(catalog_order),
    )


def _rank_forward_candidates(
    partitions: Mapping[str, Mapping[str, Any]],
    stages: tuple[str, ...],
    catalog: V9Catalog,
) -> tuple[tuple[str, float, float, float, int, int], ...]:
    if not isinstance(partitions, Mapping) or not partitions:
        raise ValueError("forward selection requires candidate partitions")
    scorecards = [
        _candidate_scorecard(candidate_id, entry, stages, catalog)
        for candidate_id, entry in partitions.items()
    ]
    return tuple(
        sorted(
            scorecards,
            key=lambda item: (-item[1], -item[2], -item[3], item[4], item[5]),
        )
    )


def select_f2_candidate(
    f1_partitions: Mapping[str, Mapping[str, Any]],
    catalog: V9Catalog,
    contract: V9Contract,
) -> Selection:
    if not isinstance(contract, V9Contract):
        raise TypeError("contract must be a V9Contract")
    if set(f1_partitions) != {"C2", "C3", "C4", "C5"}:
        raise ValueError("F2 discovery requires the exact frozen C2-C5 candidate set")
    ranking = _rank_forward_candidates(f1_partitions, ("F1",), catalog)
    selected = catalog.by_id(ranking[0][0])
    return Selection(
        stage="F2",
        selected_candidate_id=selected.candidate_id,
        selected_run_id=selected.run_id,
        selection_history=("F1",),
        ranking=ranking,
    )


def select_f3_candidate(
    f1_f2_partitions: Mapping[str, Mapping[str, Any]],
    catalog: V9Catalog,
    contract: V9Contract,
) -> Selection:
    if not isinstance(contract, V9Contract):
        raise TypeError("contract must be a V9Contract")
    if len(f1_f2_partitions) != 1:
        raise ValueError("F3 selection requires exactly one F2-authorized candidate")
    eligible = {
        candidate_id: entry
        for candidate_id, entry in f1_f2_partitions.items()
        if isinstance(entry.get("candidate_rows"), Mapping)
        and "F2" in entry["candidate_rows"]
        and isinstance(entry.get("control_rows"), Mapping)
        and "F2" in entry["control_rows"]
    }
    if len(eligible) != 1:
        raise ValueError("F3 selection requires exactly one F2-authorized candidate")
    ranking = _rank_forward_candidates(eligible, ("F1", "F2"), catalog)
    selected = catalog.by_id(ranking[0][0])
    return Selection(
        stage="F3",
        selected_candidate_id=selected.candidate_id,
        selected_run_id=selected.run_id,
        selection_history=("F1", "F2"),
        ranking=ranking,
    )


def evaluate_standalone_gate(
    candidate_partitions: Mapping[str, pd.DataFrame],
    control_partitions: Mapping[str, pd.DataFrame],
    contract: V9Contract,
) -> dict[str, Any]:
    if not isinstance(contract, V9Contract):
        raise TypeError("contract must be a V9Contract")
    required = ("F2", "F3")
    if set(candidate_partitions) != set(required) or set(control_partitions) != set(
        required
    ):
        raise ValueError("standalone gate requires exact matched F2/F3 partitions")
    for stage in required:
        _assert_exact_stage_rows(candidate_partitions[stage], stage, "candidate")
        _assert_exact_stage_rows(control_partitions[stage], stage, "control")
        _matched_metric_rows(
            control_partitions[stage], candidate_partitions[stage]
        )
    deltas = {
        stage: pooled_official_delta(
            control_partitions[stage], candidate_partitions[stage]
        )
        for stage in required
    }
    candidate_pooled = pd.concat(
        [candidate_partitions[stage] for stage in required], ignore_index=True
    )
    control_pooled = pd.concat(
        [control_partitions[stage] for stage in required], ignore_index=True
    )
    pooled = pooled_official_delta(control_pooled, candidate_pooled)
    target_deltas = {
        target: pooled_official_delta(
            control_pooled.loc[control_pooled["target"].eq(target)],
            candidate_pooled.loc[candidate_pooled["target"].eq(target)],
        )["official_score_delta"]
        for target in TARGET_COLS
    }
    gate = contract.standalone_gate
    gates = {
        "f2_total": deltas["F2"]["official_score_delta"]
        >= gate["f2_total_min"],
        "f3_total": deltas["F3"]["official_score_delta"]
        >= gate["f3_total_min"],
        "pooled_materiality": (
            pooled["official_score_delta"] >= gate["pooled_total_min"]
            or pooled["official_ficr_delta"]
            >= gate["pooled_ficr_alternative_min"]
        ),
        "per_fold_ficr": all(
            deltas[stage]["official_ficr_delta"] >= gate["per_fold_ficr_min"]
            for stage in required
        ),
        "worst_target": min(target_deltas.values()) >= gate["worst_target_min"],
        "volume": pooled["prediction_volume_abs_shift"] <= gate["volume_abs_max"],
    }
    return {
        "status": "PASS" if all(gates.values()) else "FAIL",
        "gates": {key: bool(value) for key, value in gates.items()},
        "fold_deltas": deltas,
        "pooled_delta": pooled,
        "target_deltas": target_deltas,
    }


def standalone_diagnostics(
    anchor_rows: pd.DataFrame,
    candidate_rows: pd.DataFrame,
) -> dict[str, Any]:
    """Build row-pooled descriptive diagnostics without changing selection."""

    anchor, candidate = _matched_metric_rows(anchor_rows, candidate_rows)
    official = anchor["actual"].ge(0.10 * anchor["capacity"])
    anchor_official = anchor.loc[official].copy()
    candidate_official = candidate.loc[official].copy()
    if anchor_official.empty:
        raise ValueError("standalone diagnostics require official rows")
    delta = pooled_official_delta(anchor, candidate)
    summary = {
        "anchor_metrics": summarize_official_metrics(anchor),
        "candidate_metrics": summarize_official_metrics(candidate),
        "delta": delta,
        "prediction_volume_ratio": delta["prediction_volume_ratio"],
        "upper_tail_prediction_frequency": float(
            candidate_official["prediction"]
            .ge(0.90 * candidate_official["capacity"])
            .mean()
        ),
    }
    signed_rate = (
        candidate_official["prediction"] - candidate_official["actual"]
    ) / candidate_official["capacity"]
    cf = candidate_official["actual"] / candidate_official["capacity"]
    direction = np.select(
        (signed_rate.gt(0.0), signed_rate.lt(0.0)),
        ("over", "under"),
        default="neutral",
    )
    cf_bucket = pd.cut(
        cf,
        bins=(-np.inf, 0.10, 0.30, 0.50, 0.70, 0.90, np.inf),
        labels=("le_10", "10_to_30", "30_to_50", "50_to_70", "70_to_90", "gt_90"),
        right=True,
    )
    direction_work = pd.DataFrame(
        {
            "target": candidate_official["target"].to_numpy(),
            "fold_id": candidate_official["fold_id"].to_numpy(),
            "error_direction": direction,
            "cf_bucket": cf_bucket.astype(str).to_numpy(),
            "absolute_error_rate": signed_rate.abs().to_numpy(dtype=float),
            "actual": candidate_official["actual"].to_numpy(dtype=float),
        }
    )
    direction_cf = (
        direction_work.groupby(
            ["target", "fold_id", "error_direction", "cf_bucket"],
            sort=True,
            observed=True,
        )
        .agg(
            row_count=("actual", "size"),
            actual_mass=("actual", "sum"),
            mean_absolute_error_rate=("absolute_error_rate", "mean"),
        )
        .reset_index()
    )
    timestamp = candidate_official[FORECAST_TIME_COLUMN]
    frozen_cohorts = {
        "g1_2023_12": candidate_official["target"].eq("kpx_group_1")
        & timestamp.dt.to_period("M").eq(pd.Period("2023-12")),
        "g1_2024_01": candidate_official["target"].eq("kpx_group_1")
        & timestamp.dt.to_period("M").eq(pd.Period("2024-01")),
        "g2_2023_12": candidate_official["target"].eq("kpx_group_2")
        & timestamp.dt.to_period("M").eq(pd.Period("2023-12")),
        "g2_2024_01": candidate_official["target"].eq("kpx_group_2")
        & timestamp.dt.to_period("M").eq(pd.Period("2024-01")),
        "g3_2023_11": candidate_official["target"].eq("kpx_group_3")
        & timestamp.dt.to_period("M").eq(pd.Period("2023-11")),
        "g3_2024_01": candidate_official["target"].eq("kpx_group_3")
        & timestamp.dt.to_period("M").eq(pd.Period("2024-01")),
    }
    hard_rows: list[dict[str, Any]] = []
    for cohort, mask in frozen_cohorts.items():
        if not mask.any():
            continue
        hard_rows.append(
            {
                "cohort": cohort,
                **pooled_official_delta(
                    anchor_official.loc[mask], candidate_official.loc[mask]
                ),
            }
        )
    hard_cohorts = pd.DataFrame(hard_rows)
    availability_columns = tuple(
        column
        for column in candidate_official.columns
        if str(column).endswith("_available_flag")
    )
    availability_rows: list[dict[str, Any]] = []
    month = candidate_official[FORECAST_TIME_COLUMN].dt.strftime("%Y-%m")
    for column in availability_columns:
        values = pd.to_numeric(candidate_official[column], errors="coerce")
        work = pd.DataFrame(
            {
                "target": candidate_official["target"].to_numpy(),
                "fold_id": candidate_official["fold_id"].to_numpy(),
                "year_month": month.to_numpy(),
                "available": values.to_numpy(dtype=float),
            }
        )
        for keys, rows in work.groupby(
            ["target", "fold_id", "year_month"], sort=True, observed=True
        ):
            availability_rows.append(
                {
                    "source_flag": column,
                    "target": keys[0],
                    "fold_id": keys[1],
                    "year_month": keys[2],
                    "row_count": int(len(rows)),
                    "available_rate": float(rows["available"].mean()),
                }
            )
    source_availability = pd.DataFrame(
        availability_rows,
        columns=(
            "source_flag",
            "target",
            "fold_id",
            "year_month",
            "row_count",
            "available_rate",
        ),
    )
    return {
        "summary": summary,
        "ficr_migration": ficr_migration(anchor, candidate),
        "direction_cf": direction_cf,
        "hard_cohorts": hard_cohorts,
        "source_availability": source_availability,
    }


def _signed_fold_prediction(artifact: Any) -> tuple[pd.DataFrame, dict[str, Any]]:
    directory = Path(artifact.artifact_dir)
    signature_path = Path(artifact.signature_path)
    prediction_path = Path(artifact.prediction_path)
    _reject_symlink_components(directory, "diagnostic fold artifact")
    if (
        signature_path != directory / "artifact_signature.json"
        or prediction_path != directory / "prediction.parquet"
    ):
        raise ValueError("diagnostic fold artifact paths differ from frozen layout")
    signature = json.loads(signature_path.read_text(encoding="utf-8"))
    if (
        not isinstance(signature, dict)
        or set(signature) != SIGNATURE_FIELDS
        or signature.get("artifact_signature") != _signature_hash(signature)
        or signature.get("candidate_id") != artifact.candidate_id
        or signature.get("run_id") != artifact.run_id
        or signature.get("fold_id") != artifact.fold_id
        or signature.get("target") != artifact.target
    ):
        raise ValueError("diagnostic fold artifact signature identity is invalid")
    contents = signature.get("artifact_contents")
    evidence = contents.get("prediction.parquet") if isinstance(contents, Mapping) else None
    model_path = directory / "model/model.txt"
    model_evidence = contents.get("model/model.txt") if isinstance(contents, Mapping) else None
    if (
        not isinstance(evidence, Mapping)
        or evidence.get("sha256") != file_sha256(prediction_path)
        or evidence.get("size_bytes") != prediction_path.stat().st_size
    ):
        raise ValueError("diagnostic prediction is not content-bound by its signature")
    if (
        not isinstance(model_evidence, Mapping)
        or model_evidence.get("sha256") != file_sha256(model_path)
        or model_evidence.get("size_bytes") != model_path.stat().st_size
    ):
        raise ValueError("diagnostic model is not content-bound by its signature")
    frame = pd.read_parquet(prediction_path)
    if (
        evidence.get("row_count") != len(frame)
        or evidence.get("columns") != list(map(str, frame.columns))
        or evidence.get("dtypes") != frame.dtypes.astype(str).tolist()
    ):
        raise ValueError("diagnostic prediction schema differs from signed evidence")
    return _normalize_oof(frame, "diagnostic fold prediction", require_f1=False), signature


def _load_signed_candidate_rows(
    artifact: CandidateArtifact,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    if not isinstance(artifact, CandidateArtifact) or artifact.final_refit:
        raise ValueError("diagnostics require a non-final CandidateArtifact")
    if not artifact.folds:
        raise ValueError("diagnostic candidate has no fold artifacts")
    rows: list[pd.DataFrame] = []
    signatures: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for fold_artifact in artifact.folds:
        identity = (fold_artifact.fold_id, fold_artifact.target)
        if identity in seen:
            raise ValueError("diagnostic candidate has duplicate fold/target artifacts")
        seen.add(identity)
        if (
            fold_artifact.candidate_id != artifact.candidate_id
            or fold_artifact.run_id != artifact.run_id
        ):
            raise ValueError("diagnostic CandidateArtifact fold identity mismatch")
        frame, signature = _signed_fold_prediction(fold_artifact)
        rows.append(frame)
        signatures.append(signature)
    return pd.concat(rows, ignore_index=True), signatures


def _default_importance_loader(model_path: Path) -> pd.DataFrame:
    booster = lgb.Booster(model_file=str(model_path))
    return pd.DataFrame(
        {
            "feature": booster.feature_name(),
            "gain": booster.feature_importance(importance_type="gain"),
            "split": booster.feature_importance(importance_type="split"),
        }
    )


def _diagnostic_availability_and_importance(
    artifact: CandidateArtifact,
    bundle: Any,
    importance_loader: Any,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, str], dict[str, str]]:
    if not hasattr(bundle, "base") or not hasattr(bundle, "x_train"):
        raise TypeError("diagnostics require a FeatureBundle-like object")
    labels = bundle.base.train_df.copy()
    if FORECAST_TIME_COLUMN not in labels:
        raise ValueError("diagnostic bundle lacks forecast timestamps")
    labels[FORECAST_TIME_COLUMN] = pd.to_datetime(
        labels[FORECAST_TIME_COLUMN], errors="raise"
    )
    availability_rows: list[dict[str, Any]] = []
    importance_rows: list[dict[str, Any]] = []
    schema_hashes: dict[str, str] = {}
    value_hashes: dict[str, str] = {}
    for fold_artifact in artifact.folds:
        stage = fold_artifact.fold_id.rsplit("-", 1)[-1]
        fold = _expected_fold(fold_artifact.target, stage)
        _, valid_mask = fold_masks(labels, fold)
        schema = materialize_v9_candidate_target_schema(
            FINAL_SCHEMA_PATH, artifact.candidate_id, fold_artifact.target
        )
        columns = [str(row["feature"]) for row in schema]
        if (
            fold_artifact.target not in bundle.x_train
            or list(bundle.x_train[fold_artifact.target].columns) != columns
            or list(bundle.feature_columns[fold_artifact.target]) != columns
        ):
            raise ValueError("diagnostic bundle differs from frozen candidate schema")
        schema_hashes[fold_artifact.target] = canonical_sha256(
            {"schema": schema}
        )
        valid_features = bundle.x_train[fold_artifact.target].loc[valid_mask, columns]
        valid_times = labels.loc[valid_mask, FORECAST_TIME_COLUMN]
        membership = {str(row["feature"]): str(row["block_id"]) for row in schema}
        blocks = tuple(
            dict.fromkeys(
                str(row["block_id"])
                for row in schema
                if str(row["block_id"]) != "native"
            )
        )
        external_columns = [
            column for column in columns if membership[column] != "native"
        ]
        value_evidence = pd.concat(
            [
                valid_times.reset_index(drop=True).rename(FORECAST_TIME_COLUMN),
                valid_features.loc[:, external_columns].reset_index(drop=True),
            ],
            axis=1,
        )
        hashed_values = pd.util.hash_pandas_object(
            value_evidence, index=False, categorize=True
        ).to_numpy(dtype=np.uint64)
        value_hashes[
            f"{fold_artifact.fold_id}/{fold_artifact.target}"
        ] = hashlib.sha256(hashed_values.tobytes()).hexdigest()
        for block_id in blocks:
            block_columns = [
                column for column in columns if membership[column] == block_id
            ]
            numeric = valid_features.loc[:, block_columns].apply(
                pd.to_numeric, errors="coerce"
            )
            available = np.isfinite(numeric.to_numpy(dtype=float)).any(axis=1)
            work = pd.DataFrame(
                {
                    "year_month": valid_times.dt.strftime("%Y-%m").to_numpy(),
                    "available": available.astype(float),
                }
            )
            for year_month, group in work.groupby("year_month", sort=True):
                availability_rows.append(
                    {
                        "candidate_id": artifact.candidate_id,
                        "target": fold_artifact.target,
                        "fold_id": fold_artifact.fold_id,
                        "year_month": year_month,
                        "block_id": block_id,
                        "row_count": int(len(group)),
                        "available_rate": float(group["available"].mean()),
                    }
                )
        importance = importance_loader(fold_artifact.artifact_dir / "model/model.txt")
        if not isinstance(importance, pd.DataFrame) or set(importance.columns) != {
            "feature",
            "gain",
            "split",
        }:
            raise ValueError("model importance loader returned an invalid schema")
        if list(importance["feature"].astype(str)) != columns:
            raise ValueError("model importance feature order differs from frozen schema")
        importance = importance.copy()
        importance["block_id"] = importance["feature"].map(membership)
        if importance["block_id"].isna().any():
            raise ValueError("model importance contains unknown feature lineage")
        for block_id, group in importance.groupby("block_id", sort=True):
            importance_rows.append(
                {
                    "candidate_id": artifact.candidate_id,
                    "target": fold_artifact.target,
                    "fold_id": fold_artifact.fold_id,
                    "block_id": block_id,
                    "feature_count": int(len(group)),
                    "gain": float(pd.to_numeric(group["gain"], errors="raise").sum()),
                    "split": float(pd.to_numeric(group["split"], errors="raise").sum()),
                }
            )
    availability = pd.DataFrame(availability_rows)
    importance = pd.DataFrame(importance_rows)
    if availability.empty or importance.empty:
        raise ValueError("diagnostics require nonempty external availability and importance")
    return availability, importance, schema_hashes, value_hashes


def _diagnostic_metric_rows(
    control_rows: pd.DataFrame, candidate_rows: pd.DataFrame
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    stages = sorted(
        {str(value).rsplit("-", 1)[-1] for value in candidate_rows["fold_id"]}
    )
    for stage in (*stages, "POOLED"):
        candidate_stage = (
            candidate_rows
            if stage == "POOLED"
            else candidate_rows.loc[
                candidate_rows["fold_id"].astype(str).str.endswith(f"-{stage}")
            ]
        )
        control_stage = (
            control_rows
            if stage == "POOLED"
            else control_rows.loc[
                control_rows["fold_id"].astype(str).str.endswith(f"-{stage}")
            ]
        )
        for target in (*TARGET_COLS, "ALL"):
            candidate_slice = (
                candidate_stage
                if target == "ALL"
                else candidate_stage.loc[candidate_stage["target"].eq(target)]
            )
            control_slice = (
                control_stage
                if target == "ALL"
                else control_stage.loc[control_stage["target"].eq(target)]
            )
            delta = pooled_official_delta(control_slice, candidate_slice)
            rows.append({"stage": stage, "target": target, **delta})
    return pd.DataFrame(rows)


def _write_diagnostic_frame(frame: pd.DataFrame, path: Path) -> dict[str, Any]:
    frame.to_csv(path, index=False)
    return {
        "sha256": file_sha256(path),
        "size_bytes": path.stat().st_size,
        "row_count": len(frame),
        "columns": list(map(str, frame.columns)),
    }


def write_standalone_diagnostics(
    candidate_artifact: CandidateArtifact,
    control_artifact: CandidateArtifact,
    bundle: Any,
    output_dir: Path,
    *,
    importance_loader: Any = _default_importance_loader,
) -> dict[str, Any]:
    """Persist content-bound Task 5 diagnostics from signed fold artifacts."""

    candidate_rows, candidate_signatures = _load_signed_candidate_rows(
        candidate_artifact
    )
    control_rows, control_signatures = _load_signed_candidate_rows(control_artifact)
    stages = tuple(
        sorted({str(value).rsplit("-", 1)[-1] for value in candidate_rows["fold_id"]})
    )
    control_stages = tuple(
        sorted({str(value).rsplit("-", 1)[-1] for value in control_rows["fold_id"]})
    )
    if stages != control_stages or not stages:
        raise ValueError("diagnostic candidate/control stage coverage differs")
    for stage in stages:
        _assert_exact_stage_rows(
            candidate_rows.loc[
                candidate_rows["fold_id"].astype(str).str.endswith(f"-{stage}")
            ],
            stage,
            "candidate",
        )
        _assert_exact_stage_rows(
            control_rows.loc[
                control_rows["fold_id"].astype(str).str.endswith(f"-{stage}")
            ],
            stage,
            "control",
        )
    control_rows, candidate_rows = _matched_metric_rows(
        control_rows, candidate_rows
    )
    (
        availability,
        importance,
        schema_hashes,
        bundle_value_hashes,
    ) = _diagnostic_availability_and_importance(
        candidate_artifact, bundle, importance_loader
    )
    diagnostics = standalone_diagnostics(control_rows, candidate_rows)
    diagnostics["source_availability"] = availability
    metrics = _diagnostic_metric_rows(control_rows, candidate_rows)
    rows = candidate_rows.copy()
    rows.rename(columns={"prediction": "candidate_prediction"}, inplace=True)
    rows["control_prediction"] = control_rows["prediction"].to_numpy(dtype=float)
    frames = {
        "gbdt_v9_standalone_rows.csv": rows,
        "gbdt_v9_standalone_metrics.csv": metrics,
        "gbdt_v9_ficr_migration.csv": diagnostics["ficr_migration"],
        "gbdt_v9_error_direction_cf.csv": diagnostics["direction_cf"],
        "gbdt_v9_hard_cohorts.csv": diagnostics["hard_cohorts"],
        "gbdt_v9_source_availability.csv": availability,
        "gbdt_v9_block_importance.csv": importance,
    }
    destination = Path(output_dir) / "gbdt_v9_standalone_diagnostics"
    if destination.exists():
        raise FileExistsError(f"standalone diagnostics already exist: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(
            prefix=".gbdt_v9_standalone_diagnostics.",
            suffix=".tmp",
            dir=destination.parent,
        )
    )
    try:
        file_manifest = {
            name: _write_diagnostic_frame(frame, staging / name)
            for name, frame in frames.items()
        }
        manifest: dict[str, Any] = {
            "version": "gbdt_v9_standalone_diagnostics_v1",
            "candidate_id": candidate_artifact.candidate_id,
            "candidate_run_id": candidate_artifact.run_id,
            "control_candidate_id": control_artifact.candidate_id,
            "control_run_id": control_artifact.run_id,
            "stages": list(stages),
            "candidate_artifact_signatures": sorted(
                str(item["artifact_signature"]) for item in candidate_signatures
            ),
            "control_artifact_signatures": sorted(
                str(item["artifact_signature"]) for item in control_signatures
            ),
            "bundle_schema_hashes": schema_hashes,
            "bundle_external_value_hashes": bundle_value_hashes,
            "files": file_manifest,
        }
        manifest["config_sha256"] = canonical_sha256(manifest)
        (staging / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        os.replace(staging, destination)
    except BaseException:
        if staging.exists():
            import shutil

            shutil.rmtree(staging, ignore_errors=True)
        raise
    return manifest


def load_standalone_diagnostics(path: Path) -> dict[str, Any]:
    directory = Path(path)
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if (
        not isinstance(manifest, dict)
        or manifest.get("config_sha256") != canonical_sha256(manifest)
    ):
        raise ValueError("standalone diagnostics manifest hash mismatch")
    files = manifest.get("files")
    if not isinstance(files, Mapping) or not files:
        raise ValueError("standalone diagnostics file manifest is empty")
    for name, evidence in files.items():
        file_path = directory / str(name)
        if (
            not file_path.is_file()
            or not isinstance(evidence, Mapping)
            or evidence.get("sha256") != file_sha256(file_path)
            or evidence.get("size_bytes") != file_path.stat().st_size
        ):
            raise ValueError("standalone diagnostics content identity mismatch")
        frame = pd.read_csv(file_path)
        if (
            evidence.get("row_count") != len(frame)
            or evidence.get("columns") != list(map(str, frame.columns))
        ):
            raise ValueError("standalone diagnostics persisted schema mismatch")
    return manifest


def _replay_failure(reason: str, **extra: Any) -> dict[str, Any]:
    payload = {
        "version": "gbdt_v9_replay_parity_v1",
        "status": "FAIL",
        "compatibility_status": "FAIL",
        "classification": "NATIVE_REPLAY_FAILED",
        "exact_deterministic_status": "NOT_EVALUATED",
        "exact_thresholds": None,
        "closure_state": "CLOSED_NATIVE_REPLAY_FAILED",
        "failure_reason": reason,
        "metrics": extra.get("metrics", {}),
        "gates": extra.get("gates", {}),
    }
    payload["config_sha256"] = canonical_sha256(payload)
    return payload


def _config_feature_hashes(config: Mapping[str, Any]) -> Any:
    if "feature_schema_hashes" in config:
        return config["feature_schema_hashes"]
    return config.get("native_feature_hashes")


def _replay_config_failure(
    anchor: Mapping[str, Any], replay: Mapping[str, Any]
) -> str | None:
    expected_fold = (FOLD_SCHEMA_VERSION, fold_schema_fingerprint())
    for label, config in (("anchor", anchor), ("replay", replay)):
        if (
            config.get("fold_schema_version") != expected_fold[0]
            or config.get("fold_schema_fingerprint") != expected_fold[1]
        ):
            return f"{label} config evidence has an invalid frozen fold schema identity"
        hashes = _config_feature_hashes(config)
        if (
            not isinstance(hashes, Mapping)
            or set(hashes) != set(TARGET_COLS)
            or any(
                not isinstance(value, str)
                or _SHA256_PATTERN.fullmatch(value) is None
                for value in hashes.values()
            )
        ):
            return f"{label} config evidence has an invalid native feature hash map"
        candidate = config.get("candidate")
        if not isinstance(candidate, Mapping):
            return f"{label} config evidence lacks a candidate spec"
        core = {field: candidate.get(field) for field in _CANDIDATE_CORE}
        if core != _CANDIDATE_CORE:
            return f"{label} config candidate/spec parity failed"

    anchor_candidate = anchor["candidate"]
    replay_candidate = replay["candidate"]
    if (
        anchor_candidate.get("run_id") != "lgb_spatial_l1_mixed_a225_b025_v3"
        or anchor.get("run_id", "lgb_spatial_l1_mixed_a225_b025_v3")
        != "lgb_spatial_l1_mixed_a225_b025_v3"
        or type(anchor.get("random_state")) is not int
        or anchor.get("random_state") != 42
    ):
        return "anchor config identity or seed evidence is invalid"
    if (
        replay_candidate.get("run_id") != SURFACE_RUN_IDS["C0"]
        or replay.get("run_id", SURFACE_RUN_IDS["C0"]) != SURFACE_RUN_IDS["C0"]
        or type(replay.get("seed")) is not int
        or replay.get("seed") != 42
    ):
        return "replay config identity or seed evidence is invalid"
    if dict(_config_feature_hashes(anchor)) != dict(_config_feature_hashes(replay)):
        return "anchor/replay config native feature hash parity failed"
    return None


def replay_parity(
    anchor_oof: pd.DataFrame,
    replay_oof: pd.DataFrame,
    anchor_config: Mapping[str, Any],
    replay_config: Mapping[str, Any],
) -> dict[str, Any]:
    if not isinstance(anchor_config, Mapping) or not isinstance(
        replay_config, Mapping
    ):
        raise TypeError("replay configs must be mappings")
    try:
        anchor = _normalize_oof(anchor_oof, "anchor replay", require_f1=False)
        replay = _normalize_oof(replay_oof, "V9 replay", require_f1=False)
    except (TypeError, ValueError) as error:
        return _replay_failure(str(error))
    config_failure = _replay_config_failure(anchor_config, replay_config)
    if config_failure is not None:
        return _replay_failure(config_failure)
    if not _same_keys(anchor, replay):
        return _replay_failure("replay canonical OOF key parity failed")
    if not np.array_equal(
        anchor["actual"].to_numpy(dtype=float),
        replay["actual"].to_numpy(dtype=float),
    ):
        return _replay_failure("replay exact actual parity failed")
    anchor_prediction = anchor["prediction"].to_numpy(dtype=float)
    replay_prediction = replay["prediction"].to_numpy(dtype=float)
    delta_kwh = replay_prediction - anchor_prediction
    absolute_capacity_delta = np.abs(delta_kwh) / anchor["capacity"].to_numpy(
        dtype=float
    )
    if np.array_equal(anchor_prediction, replay_prediction):
        correlation = 1.0
    else:
        correlation = float(np.corrcoef(anchor_prediction, replay_prediction)[0, 1])
    anchor_metrics = summarize_official_metrics(anchor)
    replay_metrics = summarize_official_metrics(replay)
    anchor_volume = float(anchor_prediction.sum())
    volume_shift = (
        float(replay_prediction.sum() / anchor_volume - 1.0)
        if anchor_volume != 0.0
        else float("inf")
    )
    metrics = {
        "correlation": correlation,
        "score_abs_delta": abs(
            float(replay_metrics["official_score"])
            - float(anchor_metrics["official_score"])
        ),
        "mean_absolute_delta_capacity": float(absolute_capacity_delta.mean()),
        "p99_absolute_delta_capacity": float(
            np.quantile(absolute_capacity_delta, 0.99)
        ),
        "max_absolute_delta_capacity": float(
            absolute_capacity_delta.max(initial=0.0)
        ),
        "volume_abs_shift": abs(volume_shift),
        "max_absolute_delta_kwh": float(np.abs(delta_kwh).max(initial=0.0)),
    }
    gates = {
        "correlation": bool(
            np.isfinite(metrics["correlation"])
            and metrics["correlation"] >= REPLAY_LIMITS["correlation_min"]
        ),
        "score_abs_delta": bool(
            np.isfinite(metrics["score_abs_delta"])
            and metrics["score_abs_delta"]
            <= REPLAY_LIMITS["score_abs_delta_max"]
        ),
        "mean_absolute_delta_capacity": bool(
            metrics["mean_absolute_delta_capacity"]
            <= REPLAY_LIMITS["mean_absolute_delta_capacity_max"]
        ),
        "p99_absolute_delta_capacity": bool(
            metrics["p99_absolute_delta_capacity"]
            <= REPLAY_LIMITS["p99_absolute_delta_capacity_max"]
        ),
        "max_absolute_delta_capacity": bool(
            metrics["max_absolute_delta_capacity"]
            <= REPLAY_LIMITS["max_absolute_delta_capacity_max"]
        ),
        "volume_abs_shift": bool(
            np.isfinite(metrics["volume_abs_shift"])
            and metrics["volume_abs_shift"]
            <= REPLAY_LIMITS["volume_abs_shift_max"]
        ),
    }
    if not all(gates.values()):
        return _replay_failure(
            "native replay compatibility threshold failed",
            metrics=metrics,
            gates=gates,
        )

    exact_thresholds = anchor_config.get("exact_replay_thresholds")
    if exact_thresholds is not None:
        if not isinstance(exact_thresholds, Mapping) or set(exact_thresholds) != {
            "prediction_atol_kwh"
        }:
            return _replay_failure("incumbent exact replay threshold contract is invalid")
        tolerance = float(exact_thresholds["prediction_atol_kwh"])
        if not np.isfinite(tolerance) or tolerance < 0:
            return _replay_failure("incumbent exact replay tolerance is invalid")
        if replay_config.get("exact_replay_thresholds") != exact_thresholds:
            return _replay_failure("exact replay threshold parity failed")
        exact = metrics["max_absolute_delta_kwh"] <= tolerance
        exact_payload: dict[str, float] | None = {
            "prediction_atol_kwh": tolerance
        }
    else:
        exact = bool(np.array_equal(anchor_prediction, replay_prediction))
        exact_payload = None
    result = {
        "version": "gbdt_v9_replay_parity_v1",
        "status": "PASS",
        "compatibility_status": "PASS",
        "classification": (
            "EXACT_DETERMINISTIC_REPLAY" if exact else "COMPATIBILITY_REPLAY"
        ),
        "exact_deterministic_status": "PASS" if exact else "NOT_EXACT",
        "exact_thresholds": exact_payload,
        "closure_state": None,
        "failure_reason": None,
        "metrics": metrics,
        "gates": gates,
        "compatibility_limits": dict(REPLAY_LIMITS),
    }
    result["config_sha256"] = canonical_sha256(result)
    return result


def _surface_pair(
    c0_f1: pd.DataFrame, c1_f1: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    c0 = _normalize_oof(c0_f1, "C0 F1", require_f1=True)
    c1 = _normalize_oof(c1_f1, "C1 F1", require_f1=True)
    if not _same_keys(c0, c1):
        raise ValueError("C0/C1 canonical F1 key parity failed")
    if not np.array_equal(
        c0["actual"].to_numpy(dtype=float), c1["actual"].to_numpy(dtype=float)
    ):
        raise ValueError("C0/C1 actual parity failed")
    return c0, c1


def select_training_surface(
    c0_f1: pd.DataFrame,
    c1_f1: pd.DataFrame,
    contract: V9Contract,
) -> dict[str, Any]:
    if not isinstance(contract, V9Contract):
        raise TypeError("contract must be a loaded V9Contract")
    c0, c1 = _surface_pair(c0_f1, c1_f1)
    official_mask = c0["actual"].ge(0.10 * c0["capacity"])
    if not official_mask.any():
        raise ValueError("surface decision has an empty shared official cohort")
    official_c0 = c0.loc[official_mask].copy()
    official_c1 = c1.loc[official_mask].copy()
    metrics = {
        "C0": summarize_official_metrics(official_c0),
        "C1": summarize_official_metrics(official_c1),
    }
    if not all(
        np.isfinite(float(value))
        for result in metrics.values()
        for key, value in result.items()
        if key != "official_rows"
    ):
        raise ValueError("surface decision contains a non-finite official metric")
    deltas = {
        "official_total": float(
            metrics["C1"]["official_score"] - metrics["C0"]["official_score"]
        ),
        "ficr": float(
            metrics["C1"]["official_ficr"] - metrics["C0"]["official_ficr"]
        ),
        "one_minus_nmae": float(
            metrics["C1"]["official_one_minus_nmae"]
            - metrics["C0"]["official_one_minus_nmae"]
        ),
    }
    target_deltas: dict[str, float] = {}
    for target in TARGET_COLS:
        left = official_c0.loc[official_c0["target"].eq(target)]
        right = official_c1.loc[official_c1["target"].eq(target)]
        if left.empty or right.empty:
            raise ValueError(f"surface decision lacks F1 rows for {target}")
        target_deltas[target] = float(
            summarize_official_metrics(right)["official_score"]
            - summarize_official_metrics(left)["official_score"]
        )
    control_volume = float(official_c0["prediction"].sum())
    candidate_volume = float(official_c1["prediction"].sum())
    if not np.isfinite(control_volume) or control_volume <= 0.0:
        raise ValueError("C0 shared official prediction volume is not positive and finite")
    if not np.isfinite(candidate_volume):
        raise ValueError("C1 shared official prediction volume is not finite")
    volume_ratio = float(candidate_volume / control_volume)
    gate = contract.surface_gate
    gates = {
        "official_total": bool(deltas["official_total"] >= gate["total_min"]),
        "ficr": bool(deltas["ficr"] >= gate["ficr_min"]),
        "one_minus_nmae": bool(
            deltas["one_minus_nmae"] >= gate["one_minus_nmae_min"]
        ),
        "worst_target": bool(
            min(target_deltas.values()) >= gate["worst_target_min"]
        ),
        "volume": bool(abs(volume_ratio - 1.0) <= gate["volume_abs_max"]),
    }
    select_c1 = all(gates.values())
    decision: dict[str, Any] = {
        "version": "gbdt_v9_surface_decision_v1",
        "fold_schema": contract.fold_schema,
        "status": (
            "SELECT_C1_TRAINING_SURFACE"
            if select_c1
            else "RETAIN_C0_TRAINING_SURFACE"
        ),
        "selected_candidate_id": "C1" if select_c1 else "C0",
        "selected_run_id": SURFACE_RUN_IDS["C1" if select_c1 else "C0"],
        "selection_partition": "F1",
        "metric_combination": "POOLED_CANONICAL_ROWS",
        "metrics": metrics,
        "deltas": deltas,
        "target_deltas": target_deltas,
        "prediction_volume_ratio": volume_ratio,
        "gates": gates,
        "surface_gate": dict(gate),
        "contract_sha256": contract.config_sha256,
    }
    decision["config_sha256"] = canonical_sha256(decision)
    return decision


def _decision_payload(surface_decision: Mapping[str, Any] | Path) -> dict[str, Any]:
    if isinstance(surface_decision, (str, Path)):
        try:
            payload = json.loads(Path(surface_decision).read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ValueError("invalid surface decision JSON") from error
    elif isinstance(surface_decision, Mapping):
        payload = dict(surface_decision)
    else:
        raise TypeError("surface decision must be a mapping or path")
    if payload.get("config_sha256") != canonical_sha256(payload):
        raise ValueError("surface decision canonical hash mismatch")
    return payload


def train_selected_surface_control(
    surface_decision: Mapping[str, Any] | Path,
    folds: Sequence[str],
    root: Path,
    output_root: Path,
) -> CandidateArtifact:
    decision = _decision_payload(surface_decision)
    candidate_id = str(decision.get("selected_candidate_id", ""))
    validate_surface_authorization(
        decision, candidate_id, root=Path(root)
    )
    return train_v9_candidate(
        candidate_id,
        folds,
        final_refit=False,
        root=Path(root),
        output_root=Path(output_root),
        surface_decision=decision,
    )


def _signature_hash(payload: Mapping[str, Any]) -> str:
    unsigned = dict(payload)
    unsigned.pop("artifact_signature", None)
    return canonical_sha256(unsigned)


def _expected_fold(target: str, partition: str):
    if target not in TARGET_COLS or partition not in {"F1", "F2", "F3"}:
        raise ValueError("artifact target/partition is not frozen")
    matches = [
        fold
        for fold in rolling_fold_definitions()
        if fold.target == target and fold.fold_id.endswith(f"-{partition}")
    ]
    if len(matches) != 1:
        raise ValueError("artifact target/partition did not resolve to one frozen fold")
    return matches[0]


def _current_training_labels(root: Path) -> pd.DataFrame:
    path = Path(root) / "open/train/train_labels.csv"
    try:
        labels = pd.read_csv(path, encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError, pd.errors.ParserError) as error:
        raise ValueError(f"invalid current training labels: {path}") from error
    labels = labels.rename(columns={"kst_dtm": FORECAST_TIME_COLUMN})
    required = {FORECAST_TIME_COLUMN, *TARGET_COLS}
    if not required.issubset(labels.columns):
        raise ValueError("current training labels lack frozen timestamp/targets")
    labels = labels.loc[:, [FORECAST_TIME_COLUMN, *TARGET_COLS]].copy()
    labels[FORECAST_TIME_COLUMN] = pd.to_datetime(
        labels[FORECAST_TIME_COLUMN], errors="raise"
    )
    return labels


def _load_v9_fold_artifact_with_signature(
    artifact_root: Path,
    candidate_id: str,
    target: str,
    partition: str,
    *,
    root: Path,
    expected_keys: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    if not isinstance(expected_keys, pd.DataFrame):
        raise TypeError("expected exact validation keys must be a DataFrame")
    gate = _load_training_gate(Path(root))
    candidate = gate.catalog.by_id(candidate_id)
    if candidate_id not in SURFACE_RUN_IDS or candidate.run_id != SURFACE_RUN_IDS[candidate_id]:
        raise ValueError("artifact candidate differs from the frozen C0/C1 catalog")
    run_id = SURFACE_RUN_IDS[candidate_id]
    fold = _expected_fold(target, partition)
    fold_id = fold.fold_id
    directory = Path(artifact_root) / f"gbdt_v9_{run_id}" / fold_id / target
    _reject_symlink_components(directory, "V9 artifact source")
    signature_path = directory / "artifact_signature.json"
    try:
        signature = json.loads(signature_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"invalid V9 artifact signature: {signature_path}") from error
    if not isinstance(signature, dict) or set(signature) != SIGNATURE_FIELDS:
        raise ValueError("V9 artifact signature field set mismatch")
    if signature.get("artifact_signature") != _signature_hash(signature):
        raise ValueError(f"V9 artifact signature hash mismatch: {signature_path}")
    if (
        signature.get("candidate_id") != candidate_id
        or signature.get("run_id") != run_id
        or signature.get("target") != target
        or signature.get("fold_id") != fold_id
    ):
        raise ValueError("V9 artifact signature partition mismatch")
    expected_spec = asdict(v9_lgb_spec(candidate, seed=42))
    expected_schema = materialize_v9_candidate_target_schema(
        gate.final_schema, candidate_id, target
    )
    selected_columns = [str(row["feature"]) for row in expected_schema]
    target_schema = next(
        item
        for item in gate.final_schema["candidates"]
        if item["candidate_id"] == candidate_id
    )["targets"][target]
    if (
        signature["contract_sha256"] != gate.contract.config_sha256
        or signature["catalog_sha256"] != gate.catalog.config_sha256
        or signature["source_manifest_sha256"]
        != gate.source_manifest["config_sha256"]
        or signature["final_candidate_schema_sha256"]
        != gate.final_schema["config_sha256"]
        or signature["fold_schema"] != gate.contract.fold_schema
        or signature["fold_schema_fingerprint"] != fold_schema_fingerprint()
        or signature["fold_definition"] != _fold_payload(fold)
        or signature["selected_columns"] != selected_columns
        or signature["native_feature_hash"] != feature_schema_hash(selected_columns)
        or signature["final_feature_schema_hash"] != target_schema["schema_hash"]
        or signature["objective"] != expected_spec["objective"]
        or signature["clipping_policy"] != expected_spec["clip_policy"]
        or signature["candidate_spec"] != expected_spec
        or signature["seed"] != 42
        or signature["verified_model_seed"] != 42
    ):
        raise ValueError("V9 artifact signature differs from the current frozen contract")
    if signature["code_hashes"] != _code_hashes():
        raise ValueError("V9 artifact code hash evidence differs from current code")
    if signature["software_versions"] != software_versions():
        raise ValueError("V9 artifact software version evidence differs from current runtime")
    current_labels = _current_training_labels(root)
    train_mask, current_valid_mask = fit_row_masks(
        current_labels, fold, target, candidate
    )
    if (
        not train_mask.any()
        or not current_valid_mask.any()
        or signature["training_row_fingerprint"]
        != _fingerprint_rows(current_labels, train_mask, target, fold_id)
    ):
        raise ValueError("V9 artifact training-row fingerprint differs from current labels")

    manifest = signature["artifact_contents"]
    if not isinstance(manifest, Mapping):
        raise ValueError("V9 artifact content manifest is malformed")
    actual_files = {
        path.relative_to(directory).as_posix()
        for path in directory.rglob("*")
        if path.is_file()
        and path.relative_to(directory).as_posix() != "artifact_signature.json"
    }
    required = {"prediction.parquet", "metrics.json", "feature_schema.csv"}
    actual_directories = {
        path.relative_to(directory).as_posix()
        for path in directory.rglob("*")
        if path.is_dir()
    }
    if (
        set(manifest) != actual_files
        or not required.issubset(actual_files)
        or not any(path.startswith("model/") for path in actual_files)
        or actual_directories != {"model"}
        or any(path.is_symlink() for path in directory.rglob("*"))
        or any(
            path not in required and not path.startswith("model/")
            for path in actual_files
        )
    ):
        raise ValueError("V9 artifact set differs from its signed content manifest")
    for relative, evidence in manifest.items():
        path = directory / relative
        metadata_fields = (
            {"sha256", "size_bytes", "row_count", "columns", "dtypes"}
            if relative in {"prediction.parquet", "feature_schema.csv"}
            else {"sha256", "size_bytes", "json_keys"}
            if relative == "metrics.json"
            else {"sha256", "size_bytes"}
        )
        if (
            not isinstance(evidence, Mapping)
            or set(evidence) != metadata_fields
            or not isinstance(evidence.get("sha256"), str)
            or _SHA256_PATTERN.fullmatch(evidence["sha256"]) is None
            or type(evidence.get("size_bytes")) is not int
            or evidence["size_bytes"] <= 0
            or path.stat().st_size != evidence["size_bytes"]
            or file_sha256(path) != evidence["sha256"]
        ):
            raise ValueError(f"V9 artifact content hash or size mismatch: {relative}")

    prediction = pd.read_parquet(directory / "prediction.parquet")
    prediction_evidence = manifest["prediction.parquet"]
    if (
        prediction_evidence.get("row_count") != len(prediction)
        or prediction_evidence.get("columns") != list(map(str, prediction.columns))
        or prediction_evidence.get("dtypes") != prediction.dtypes.astype(str).tolist()
    ):
        raise ValueError("V9 prediction parquet rows/schema differ from signed evidence")
    normalized = _normalize_oof(prediction, "V9 fold artifact", require_f1=False)
    current_validation = pd.DataFrame(
        {
            "target": target,
            "fold_id": fold_id,
            FORECAST_TIME_COLUMN: current_labels.loc[
                current_valid_mask, FORECAST_TIME_COLUMN
            ].to_numpy(),
            "actual": current_labels.loc[current_valid_mask, target].to_numpy(
                dtype=float
            ),
        }
    )
    expected = expected_keys.loc[:, OOF_KEYS].copy()
    assert_oof_keys(normalized, expected)
    assert_oof_keys(normalized, current_validation.loc[:, OOF_KEYS])
    if (
        not normalized["target"].eq(target).all()
        or not normalized["fold_id"].eq(fold_id).all()
        or signature["validation_key_fingerprint"] != oof_key_fingerprint(expected)
        or signature["validation_key_fingerprint"]
        != oof_key_fingerprint(normalized.loc[:, OOF_KEYS])
        or not np.array_equal(
            normalized["actual"].to_numpy(dtype=float),
            current_validation["actual"].to_numpy(dtype=float),
        )
    ):
        raise ValueError("V9 artifact validation key fingerprint mismatch")

    metrics = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
    metrics_evidence = manifest["metrics.json"]
    metric_identity = {
        "version": "gbdt_v9_fold_metrics_v1",
        "candidate_id": candidate_id,
        "run_id": run_id,
        "fold_id": fold_id,
        "target": target,
    }
    expected_official_metrics = summarize_official_metrics(normalized)
    if (
        not isinstance(metrics, dict)
        or metrics_evidence.get("json_keys") != sorted(map(str, metrics))
        or any(metrics.get(key) != value for key, value in metric_identity.items())
        or metrics.get("validation_rows") != len(prediction)
        or type(metrics.get("fit_rows")) is not int
        or metrics["fit_rows"] <= 0
        or type(metrics.get("best_iteration")) is not int
        or metrics["best_iteration"] <= 0
        or not np.isfinite(float(metrics.get("train_weight_normalization_mean", np.nan)))
        or any(metrics.get(key) != value for key, value in expected_official_metrics.items())
    ):
        raise ValueError("V9 metrics content differs from signed partition evidence")
    schema_frame = pd.read_csv(directory / "feature_schema.csv")
    schema_evidence = manifest["feature_schema.csv"]
    expected_schema_frame = pd.DataFrame(expected_schema).loc[
        :, ["position", "feature", "dtype", "source_lineage", "block_id"]
    ]
    expected_schema_frame["source_lineage"] = expected_schema_frame[
        "source_lineage"
    ].map(lambda values: json.dumps(values, ensure_ascii=False, separators=(",", ":")))
    if (
        schema_evidence.get("row_count") != len(schema_frame)
        or schema_evidence.get("columns") != list(map(str, schema_frame.columns))
        or schema_evidence.get("dtypes") != schema_frame.dtypes.astype(str).tolist()
        or not schema_frame.equals(expected_schema_frame)
    ):
        raise ValueError("V9 feature schema content differs from frozen schema evidence")
    return normalized, signature


def load_v9_fold_artifact(
    artifact_root: Path,
    candidate_id: str,
    target: str,
    partition: str,
    *,
    root: Path,
    expected_keys: pd.DataFrame,
) -> pd.DataFrame:
    frame, _ = _load_v9_fold_artifact_with_signature(
        artifact_root,
        candidate_id,
        target,
        partition,
        root=root,
        expected_keys=expected_keys,
    )
    return frame


def _load_control_f1(
    artifact_root: Path,
    candidate_id: str,
    *,
    root: Path,
    expected_by_target: Mapping[str, pd.DataFrame],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    parts: list[pd.DataFrame] = []
    hashes: dict[str, str] = {}
    signatures: list[dict[str, Any]] = []
    for target in TARGET_COLS:
        if target not in expected_by_target:
            raise ValueError(f"missing expected F1 validation keys for {target}")
        frame, signature = _load_v9_fold_artifact_with_signature(
            artifact_root,
            candidate_id,
            target,
            "F1",
            root=root,
            expected_keys=expected_by_target[target],
        )
        parts.append(frame)
        hashes[target] = str(signature["native_feature_hash"])
        signatures.append(signature)
    if len({item["fold_schema"] for item in signatures}) != 1 or len(
        {item["fold_schema_fingerprint"] for item in signatures}
    ) != 1 or len({item["seed"] for item in signatures}) != 1:
        raise ValueError("V9 F1 artifact signatures contain inconsistent config evidence")
    candidate_spec = dict(signatures[0]["candidate_spec"])
    if any(item["candidate_spec"] != signatures[0]["candidate_spec"] for item in signatures):
        raise ValueError("V9 F1 artifact signatures contain inconsistent candidate specs")
    return pd.concat(parts, ignore_index=True), {
        "fold_schema_version": signatures[0]["fold_schema"],
        "fold_schema_fingerprint": signatures[0]["fold_schema_fingerprint"],
        "feature_schema_hashes": hashes,
        "candidate": candidate_spec,
        "run_id": signatures[0]["run_id"],
        "seed": signatures[0]["seed"],
        "artifact_signatures": [item["artifact_signature"] for item in signatures],
    }


def _atomic_json(payload: Mapping[str, Any], path: Path) -> None:
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"decision artifact already exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
        delete=False,
    ) as handle:
        handle.write(encoded)
        temp = Path(handle.name)
    try:
        try:
            os.link(temp, path)
        except FileExistsError as error:
            raise FileExistsError(
                f"decision artifact appeared during write: {path}"
            ) from error
    finally:
        if temp.exists():
            temp.unlink()


def _run_surface_stage(root: Path, artifact_root: Path, report_dir: Path) -> dict[str, Any]:
    root = Path(root)
    contract = load_v9_contract(root / "configs/gbdt_v9_contract.json")
    anchor_path = (
        root
        / "open"
        / "lgb_spatial_l1_mixed_a225_b025_v3_models"
        / "oof_predictions.csv"
    )
    anchor = pd.read_csv(anchor_path, encoding="utf-8-sig")
    anchor = anchor.loc[anchor["fold_id"].astype(str).str.endswith("-F1")].copy()
    anchor = _normalize_oof(anchor, "incumbent anchor", require_f1=True)
    expected_by_target = {
        target: anchor.loc[
            anchor["target"].eq(target), list(OOF_KEYS)
        ].copy()
        for target in TARGET_COLS
    }
    if any(frame.empty for frame in expected_by_target.values()):
        raise ValueError("incumbent anchor lacks exact F1 validation keys")
    c0, replay_config = _load_control_f1(
        artifact_root,
        "C0",
        root=root,
        expected_by_target=expected_by_target,
    )
    c1, _ = _load_control_f1(
        artifact_root,
        "C1",
        root=root,
        expected_by_target=expected_by_target,
    )
    anchor_config = json.loads(
        (
            root
            / "open"
            / "lgb_spatial_l1_mixed_a225_b025_v3_models"
            / "candidate_config.json"
        ).read_text(encoding="utf-8")
    )
    replay = replay_parity(anchor, c0, anchor_config, replay_config)
    if replay["status"] != "PASS":
        decision: dict[str, Any] = {
            "version": "gbdt_v9_surface_decision_v1",
            "fold_schema": contract.fold_schema,
            "status": "CLOSED_NATIVE_REPLAY_FAILED",
            "selected_candidate_id": None,
            "selected_run_id": None,
            "replay": replay,
            "contract_sha256": contract.config_sha256,
        }
        decision["config_sha256"] = canonical_sha256(decision)
    else:
        decision = select_training_surface(c0, c1, contract)
        decision["replay"] = replay
        decision["artifact_evidence"] = build_surface_artifact_evidence(
            artifact_root, root, anchor, anchor_config
        )
        decision["config_sha256"] = canonical_sha256(decision)
    _atomic_json(decision, Path(report_dir) / "gbdt_v9_surface_decision.json")
    return decision


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate the frozen V9 C0/C1 training surface"
    )
    parser.add_argument("--stage", choices=("surface",), required=True)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument(
        "--artifact-root", type=Path, default=Path("reports/artifacts")
    )
    parser.add_argument(
        "--report-dir", type=Path, default=Path("reports/analysis_runs")
    )
    args = parser.parse_args(argv)
    decision = _run_surface_stage(
        args.root, args.artifact_root, args.report_dir
    )
    print(
        json.dumps(
            {
                "status": decision["status"],
                "selected_run_id": decision.get("selected_run_id"),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "Selection",
    "evaluate_standalone_gate",
    "ficr_migration",
    "load_forward_partition",
    "load_standalone_diagnostics",
    "load_v9_fold_artifact",
    "pooled_official_delta",
    "replay_parity",
    "select_f2_candidate",
    "select_f3_candidate",
    "select_training_surface",
    "standalone_diagnostics",
    "train_selected_surface_control",
    "write_standalone_diagnostics",
]
