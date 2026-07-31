from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from seawind_portfolio.batches import EvaluationBatch
from seawind_portfolio.contracts import (
    EvaluationBatchRecord,
    PredictionArtifactRecord,
)
from seawind_portfolio.hashing import canonical_content_hash, file_sha256
from seawind_portfolio.jsonio import (
    atomic_write_json,
    canonical_json_bytes,
    load_strict_dataclass,
)
from seawind_portfolio.tabm_base_sealing import PARENT_STAGE_SCHEMA
from seawind_portfolio.tabm_base_stability import build_dual_run_specs
from seawind_portfolio.tabm_base_training import (
    TABM_STAGE_PREDICTION_SCHEMA,
)


def _kst(frame: pd.DataFrame) -> pd.DataFrame:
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


def seal_dual_batch(
    *,
    cycle_root: Path,
    candidate_source: Path,
    source_run_id: str,
) -> dict[str, object]:
    cycle_root = Path(cycle_root)
    batch_path = (
        cycle_root
        / "registries"
        / "evaluation_batches"
        / "cycle_005_dual.json"
    )
    contract = load_strict_dataclass(batch_path, EvaluationBatchRecord)
    if (
        contract.cycle_id != "cycle_005"
        or contract.stage_id != "DUAL_STABILITY"
        or len(contract.expected_prediction_slots) != 4
    ):
        raise ValueError("Cycle 5 dual batch contract is invalid")
    candidate = _kst(pd.read_parquet(candidate_source))
    parent_path = cycle_root / "parent_package" / "dual_predictions.parquet"
    parent = _kst(pd.read_parquet(parent_path))
    if candidate.duplicated(
        ["protocol_id", "target", "fold_id", "forecast_kst_dtm"]
    ).any():
        raise ValueError("dual candidate contains duplicate keys")
    expected_folds = {
        protocol_id: {
            spec.fold_id
            for spec in build_dual_run_specs()
            if spec.protocol_id == protocol_id
        }
        for protocol_id in ("canonical", "recent")
    }
    batch = EvaluationBatch(
        contract.evaluation_batch_id,
        contract.cycle_id,
        contract.stage_id,
    )
    batch.register_expected(contract.expected_prediction_slots)
    artifact_root = (
        cycle_root / "registries" / "prediction_artifacts"
    )
    sealed_root = cycle_root / "predictions" / "sealed"
    unsealed_path = (
        cycle_root
        / "predictions"
        / "unsealed"
        / f"tabm_dual_{source_run_id}.parquet"
    )
    _write_parquet_immutable(candidate, unsealed_path)
    artifacts: dict[str, dict[str, object]] = {}
    for protocol_id in ("canonical", "recent"):
        candidate_protocol = candidate.loc[
            candidate["protocol_id"].astype(str).eq(protocol_id)
        ].sort_values(
            ["protocol_id", "target", "fold_id", "forecast_kst_dtm"],
            kind="mergesort",
            ignore_index=True,
        )
        parent_protocol = parent.loc[
            parent["protocol_id"].astype(str).eq(protocol_id)
        ].sort_values(
            ["protocol_id", "target", "fold_id", "forecast_kst_dtm"],
            kind="mergesort",
            ignore_index=True,
        )
        if (
            set(candidate_protocol["target"].astype(str))
            != {"kpx_group_1"}
            or set(candidate_protocol["fold_id"].astype(str))
            != expected_folds[protocol_id]
            or set(parent_protocol["fold_id"].astype(str))
            != expected_folds[protocol_id]
        ):
            raise ValueError(f"{protocol_id} dual scope/fold contract differs")
        parent_primary = parent_protocol.loc[
            parent_protocol["target"].astype(str).eq("kpx_group_1")
        ]
        key = ["target", "fold_id", "forecast_kst_dtm"]
        if set(parent_primary[key].itertuples(index=False, name=None)) != set(
            candidate_protocol[key].itertuples(index=False, name=None)
        ):
            raise ValueError(f"{protocol_id} dual key coverage differs")
        parent_sealed = (
            sealed_root / f"parent_{protocol_id}_stability.parquet"
        )
        candidate_sealed = (
            sealed_root / f"tabm_{protocol_id}_stability.parquet"
        )
        _write_parquet_immutable(parent_protocol, parent_sealed)
        _write_parquet_immutable(candidate_protocol, candidate_sealed)
        parent_hash = canonical_content_hash(
            parent_protocol, PARENT_STAGE_SCHEMA
        )
        candidate_hash = canonical_content_hash(
            candidate_protocol, TABM_STAGE_PREDICTION_SCHEMA
        )
        parent_slot = next(
            slot
            for slot in contract.expected_prediction_slots
            if slot.protocol_id == protocol_id
            and slot.seed_or_aggregate == "frozen_parent"
        )
        candidate_slot = next(
            slot
            for slot in contract.expected_prediction_slots
            if slot.protocol_id == protocol_id
            and slot.seed_or_aggregate == "seed_42"
        )
        records = (
            PredictionArtifactRecord(
                artifact_id=(
                    f"cycle005_{protocol_id}_parent_{parent_hash[:12]}"
                ),
                run_id=f"cycle005_exact_parent_{protocol_id}",
                protocol_id=protocol_id,
                fold_id=parent_slot.fold_id,
                target_scope=parent_slot.target_scope,
                seed_or_aggregate=parent_slot.seed_or_aggregate,
                row_key_hash=_row_key_hash(parent_protocol),
                canonical_content_hash=parent_hash,
                file_sha256=file_sha256(parent_sealed),
                parent_prediction_hash=parent_hash,
                identity_mode="EXACT_PARENT_CONTROL",
                identity_max_abs_delta=0.0,
                identity_row_count=len(parent_protocol),
                identity_content_parity=True,
                sealed_at="PENDING_BATCH_SEAL",
            ),
            PredictionArtifactRecord(
                artifact_id=(
                    f"cycle005_{protocol_id}_tabm_{candidate_hash[:12]}"
                ),
                run_id=source_run_id,
                protocol_id=protocol_id,
                fold_id=candidate_slot.fold_id,
                target_scope=candidate_slot.target_scope,
                seed_or_aggregate=candidate_slot.seed_or_aggregate,
                row_key_hash=_row_key_hash(candidate_protocol),
                canonical_content_hash=candidate_hash,
                file_sha256=file_sha256(candidate_sealed),
                parent_prediction_hash=parent_hash,
                identity_mode="NOT_APPLICABLE_COMPONENT_SCOPE",
                identity_max_abs_delta=0.0,
                identity_row_count=0,
                identity_content_parity=True,
                sealed_at="PENDING_BATCH_SEAL",
            ),
        )
        batch.bind_artifact(parent_slot, records[0].artifact_id)
        batch.bind_artifact(candidate_slot, records[1].artifact_id)
        artifacts[protocol_id] = {
            "parent_record": records[0],
            "candidate_record": records[1],
            "parent_path": parent_sealed,
            "candidate_path": candidate_sealed,
        }
    batch.seal()
    record = batch.to_record()
    assert record.batch_sealed_at is not None
    for protocol_id, values in artifacts.items():
        for role in ("parent_record", "candidate_record"):
            source = values[role]
            updated = PredictionArtifactRecord(
                **{
                    **asdict(source),
                    "sealed_at": record.batch_sealed_at,
                }
            )
            values[role] = updated
            atomic_write_json(
                artifact_root / f"{updated.artifact_id}.json",
                asdict(updated),
            )
    sealed_batch_path = batch_path.with_name(
        "cycle_005_dual_sealed.json"
    )
    atomic_write_json(sealed_batch_path, asdict(record))
    return {
        "batch": asdict(record),
        "sealed_batch_path": str(sealed_batch_path),
        "artifacts": {
            protocol_id: {
                role: (
                    asdict(value)
                    if isinstance(value, PredictionArtifactRecord)
                    else str(value)
                )
                for role, value in values.items()
            }
            for protocol_id, values in artifacts.items()
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Seal all Cycle 5 TabM dual protocol slots."
    )
    parser.add_argument("--cycle-root", type=Path, required=True)
    parser.add_argument("--candidate-source", type=Path, required=True)
    parser.add_argument("--source-run-id", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print(
        json.dumps(
            seal_dual_batch(
                cycle_root=args.cycle_root,
                candidate_source=args.candidate_source,
                source_run_id=args.source_run_id,
            ),
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
