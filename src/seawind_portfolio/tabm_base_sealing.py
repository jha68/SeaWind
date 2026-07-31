"""Immutable stage sealing and batch barrier for Cycle 5 TabM."""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd

from .batches import EvaluationBatch
from .contracts import (
    EvaluationBatchRecord,
    ExecutionStatus,
    PredictionArtifactRecord,
)
from .hashing import (
    ColumnSchema,
    TableSchema,
    canonical_content_hash,
    file_sha256,
)
from .jsonio import (
    atomic_write_json,
    canonical_json_bytes,
    load_strict_dataclass,
)
from .tabm_base_training import TABM_STAGE_PREDICTION_SCHEMA

PARENT_STAGE_SCHEMA = TableSchema(
    schema_id="CYCLE_PARENT_STAGE_PREDICTION_V1",
    key_columns=(
        "protocol_id",
        "target",
        "fold_id",
        "forecast_kst_dtm",
    ),
    columns=(
        ColumnSchema("protocol_id", "string"),
        ColumnSchema("target", "string"),
        ColumnSchema("fold_id", "string"),
        ColumnSchema("forecast_kst_dtm", "timestamp_kst"),
        ColumnSchema("prediction", "float64"),
    ),
)


@dataclass(frozen=True)
class TabMStageSealResult:
    batch_record: EvaluationBatchRecord
    parent_sealed_path: Path
    candidate_sealed_path: Path
    parent_artifact: PredictionArtifactRecord
    candidate_artifact: PredictionArtifactRecord


def _kst(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    timestamps = pd.to_datetime(
        result["forecast_kst_dtm"], errors="raise"
    )
    if timestamps.dt.tz is None:
        timestamps = timestamps.dt.tz_localize("Asia/Seoul")
    else:
        timestamps = timestamps.dt.tz_convert("Asia/Seoul")
    result["forecast_kst_dtm"] = timestamps
    return result


def _row_key_hash(frame: pd.DataFrame) -> str:
    key = frame.loc[
        :,
        ["protocol_id", "target", "fold_id", "forecast_kst_dtm"],
    ].copy()
    key["forecast_kst_dtm"] = pd.to_datetime(
        key["forecast_kst_dtm"], errors="raise"
    ).map(lambda value: value.isoformat())
    records = key.sort_values(
        ["protocol_id", "target", "fold_id", "forecast_kst_dtm"],
        kind="mergesort",
    ).to_dict("records")
    return hashlib.sha256(canonical_json_bytes(records)).hexdigest()


def _write_parquet_immutable(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        pd.testing.assert_frame_equal(
            pd.read_parquet(path),
            frame,
            check_dtype=True,
            check_like=False,
        )
        return
    frame.to_parquet(path, index=False)


def _stage_parent(
    parent_oof: pd.DataFrame, stage_id: str
) -> pd.DataFrame:
    suffix = {
        "F1": "-F1",
        "F2": "-F2",
        "F3": "-F3",
    }.get(stage_id)
    if suffix is None:
        raise ValueError(f"unsupported nested stage: {stage_id}")
    parent = _kst(parent_oof)
    selected = parent.loc[
        parent["fold_id"].astype(str).str.endswith(suffix),
        PARENT_STAGE_SCHEMA.column_names,
    ].copy()
    if selected.empty:
        raise ValueError(f"parent package has no {stage_id} rows")
    if selected.duplicated(list(PARENT_STAGE_SCHEMA.key_columns)).any():
        raise ValueError("parent stage contains duplicate keys")
    return selected.sort_values(
        list(PARENT_STAGE_SCHEMA.key_columns),
        kind="mergesort",
        ignore_index=True,
    )


def _normalized_primary_keys(
    frame: pd.DataFrame, primary_target: str
) -> set[tuple[object, ...]]:
    selected = frame.loc[
        frame["target"].astype(str).eq(primary_target),
        ["target", "fold_id", "forecast_kst_dtm"],
    ].copy()
    return set(selected.itertuples(index=False, name=None))


def seal_tabm_stage_batch(
    *,
    cycle_root: Path,
    stage_id: str,
    candidate_source: Path,
    source_run_id: str,
) -> TabMStageSealResult:
    """Seal parent and candidate slots together; never release metrics."""

    cycle_root = Path(cycle_root)
    candidate_source = Path(candidate_source)
    if not candidate_source.is_file():
        raise FileNotFoundError(candidate_source)
    stage_id = stage_id.upper()
    stage_lower = stage_id.lower()
    batch_path = (
        cycle_root
        / "registries"
        / "evaluation_batches"
        / f"cycle_005_{stage_lower}.json"
    )
    contract = load_strict_dataclass(batch_path, EvaluationBatchRecord)
    if (
        contract.cycle_id != "cycle_005"
        or contract.stage_id != stage_id
        or len(contract.expected_prediction_slots) != 2
    ):
        raise ValueError("Cycle 5 stage batch contract is invalid")
    parent_slot, candidate_slot = contract.expected_prediction_slots
    candidate = _kst(pd.read_parquet(candidate_source))
    candidate_hash = canonical_content_hash(
        candidate, TABM_STAGE_PREDICTION_SCHEMA
    )
    if set(candidate["target"].astype(str)) != set(
        candidate_slot.target_scope
    ):
        raise ValueError("candidate target scope differs from frozen slot")
    if set(candidate["fold_id"].astype(str)) != {candidate_slot.fold_id}:
        raise ValueError("candidate fold differs from frozen slot")

    parent_source = (
        cycle_root / "parent_package" / "oof_predictions.parquet"
    )
    if not parent_source.is_file():
        raise FileNotFoundError(parent_source)
    parent = _stage_parent(pd.read_parquet(parent_source), stage_id)
    primary_target = candidate_slot.target_scope[0]
    if _normalized_primary_keys(parent, primary_target) != (
        _normalized_primary_keys(candidate, primary_target)
    ):
        raise ValueError("candidate/parent primary key coverage differs")
    parent_hash = canonical_content_hash(parent, PARENT_STAGE_SCHEMA)

    unsealed_root = cycle_root / "predictions" / "unsealed"
    sealed_root = cycle_root / "predictions" / "sealed"
    unsealed_path = (
        unsealed_root / f"tabm_{stage_lower}_{source_run_id}.parquet"
    )
    candidate_sealed = (
        sealed_root / f"tabm_{stage_lower}_seed42.parquet"
    )
    parent_sealed = sealed_root / f"parent_{stage_lower}.parquet"
    _write_parquet_immutable(candidate, unsealed_path)
    _write_parquet_immutable(candidate, candidate_sealed)
    _write_parquet_immutable(parent, parent_sealed)

    parent_artifact_id = (
        f"cycle005_{stage_lower}_parent_{parent_hash[:12]}"
    )
    candidate_artifact_id = (
        f"cycle005_{stage_lower}_tabm_{candidate_hash[:12]}"
    )
    batch = EvaluationBatch(
        contract.evaluation_batch_id,
        contract.cycle_id,
        contract.stage_id,
    )
    batch.register_expected(contract.expected_prediction_slots)
    batch.bind_artifact(parent_slot, parent_artifact_id)
    batch.bind_artifact(candidate_slot, candidate_artifact_id)
    batch.seal()
    record = batch.to_record()
    assert record.batch_sealed_at is not None
    parent_artifact = PredictionArtifactRecord(
        artifact_id=parent_artifact_id,
        run_id=f"cycle005_exact_parent_{stage_lower}",
        protocol_id=parent_slot.protocol_id,
        fold_id=parent_slot.fold_id,
        target_scope=parent_slot.target_scope,
        seed_or_aggregate=parent_slot.seed_or_aggregate,
        row_key_hash=_row_key_hash(parent),
        canonical_content_hash=parent_hash,
        file_sha256=file_sha256(parent_sealed),
        parent_prediction_hash=parent_hash,
        identity_mode="EXACT_PARENT_CONTROL",
        identity_max_abs_delta=0.0,
        identity_row_count=len(parent),
        identity_content_parity=True,
        sealed_at=record.batch_sealed_at,
    )
    candidate_artifact = PredictionArtifactRecord(
        artifact_id=candidate_artifact_id,
        run_id=source_run_id,
        protocol_id=candidate_slot.protocol_id,
        fold_id=candidate_slot.fold_id,
        target_scope=candidate_slot.target_scope,
        seed_or_aggregate=candidate_slot.seed_or_aggregate,
        row_key_hash=_row_key_hash(candidate),
        canonical_content_hash=candidate_hash,
        file_sha256=file_sha256(candidate_sealed),
        parent_prediction_hash=parent_hash,
        identity_mode="NOT_APPLICABLE_COMPONENT_SCOPE",
        identity_max_abs_delta=0.0,
        identity_row_count=0,
        identity_content_parity=True,
        sealed_at=record.batch_sealed_at,
    )
    artifact_root = (
        cycle_root / "registries" / "prediction_artifacts"
    )
    atomic_write_json(
        artifact_root / f"{parent_artifact_id}.json",
        asdict(parent_artifact),
    )
    atomic_write_json(
        artifact_root / f"{candidate_artifact_id}.json",
        asdict(candidate_artifact),
    )
    atomic_write_json(
        batch_path.with_name(f"cycle_005_{stage_lower}_sealed.json"),
        asdict(record),
    )
    return TabMStageSealResult(
        batch_record=record,
        parent_sealed_path=parent_sealed,
        candidate_sealed_path=candidate_sealed,
        parent_artifact=parent_artifact,
        candidate_artifact=candidate_artifact,
    )


__all__ = [
    "PARENT_STAGE_SCHEMA",
    "TabMStageSealResult",
    "seal_tabm_stage_batch",
]
