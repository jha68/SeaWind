from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from features_gbdt_v2 import CAPACITY_KWH
from seawind_portfolio.batches import EvaluationBatch
from seawind_portfolio.hashing import file_sha256
from seawind_portfolio.jsonio import (
    atomic_write_json,
    canonical_json_bytes,
)
from seawind_portfolio.tabm_base_contract import load_tabm_base_config
from seawind_portfolio.tabm_base_features import (
    build_authorized_training_labels,
    build_inference_context,
    build_label_free_feature_context,
)
from seawind_portfolio.tabm_base_stability import (
    build_dual_run_specs,
    dual_expected_slots,
    normalize_dual_parent,
)

PARENT_POLICY_ID = "parent_cycle_005_exact_imported_e21730108d9f"
CANDIDATE_POLICY_ID = "P1_tabm_base_8f30444b9343"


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


def _write_json_immutable(path: Path, value: dict[str, object]) -> None:
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if existing != value:
            raise ValueError(f"immutable JSON differs: {path}")
        return
    atomic_write_json(path, value)


def _released_f3(cycle_root: Path) -> tuple[Path, dict[str, object]]:
    path = (
        cycle_root
        / "registries"
        / "evaluation_batches"
        / "cycle_005_f3_released.json"
    )
    if not path.is_file():
        raise RuntimeError("dual label access requires released F3 batch")
    record = json.loads(path.read_text(encoding="utf-8"))
    if (
        record.get("cycle_id") != "cycle_005"
        or record.get("stage_id") != "F3"
        or record.get("batch_status") != "METRICS_RELEASED"
        or not record.get("batch_release_hash")
    ):
        raise RuntimeError("F3 release record is invalid")
    return path, record


def _load_exact_dual_parent(
    source_cycle_root: Path,
) -> tuple[pd.DataFrame, dict[str, object]]:
    contract_path = (
        source_cycle_root
        / "state_reliability"
        / "contracts"
        / "dual_sealed_artifacts.json"
    )
    decision_path = (
        source_cycle_root
        / "registries"
        / "decisions"
        / "cycle_004_stage4.json"
    )
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    decision = json.loads(decision_path.read_text(encoding="utf-8"))
    if (
        contract.get("candidate_policy_id") != "P1_candidate_8dedee8bc34a"
        or decision.get("decision_outcome") != "CYCLE_APPROVED"
        or decision.get("next_parent_policy_id")
        != "P1_candidate_8dedee8bc34a"
    ):
        raise ValueError("Cycle 4 dual source is not the approved parent")
    sources: dict[str, Path] = {}
    for protocol_id in ("canonical", "recent"):
        entry = contract["artifacts"][protocol_id]
        path = Path(str(entry["candidate_path"]))
        if not path.is_file():
            raise FileNotFoundError(path)
        actual = file_sha256(path)
        if actual != entry["candidate_sha256"]:
            raise ValueError(
                f"Cycle 4 {protocol_id} parent hash mismatch"
            )
        sources[protocol_id] = path
    parent = normalize_dual_parent(
        pd.read_parquet(sources["canonical"]),
        pd.read_parquet(sources["recent"]),
    )
    lineage = {
        "source_candidate_policy_id": "P1_candidate_8dedee8bc34a",
        "source_decision_sha256": file_sha256(decision_path),
        "source_dual_contract_sha256": file_sha256(contract_path),
        "source_files": {
            protocol_id: {
                "path": str(path),
                "file_sha256": file_sha256(path),
            }
            for protocol_id, path in sources.items()
        },
    }
    return parent, lineage


def prepare_dual_context(
    *,
    config_path: Path,
    protocol_schema_path: Path,
    data_root: Path,
    cycle_root: Path,
    source_cycle_root: Path,
) -> dict[str, object]:
    cycle_root = Path(cycle_root)
    f3_path, f3_release = _released_f3(cycle_root)
    config = load_tabm_base_config(config_path)
    protocol_schema = json.loads(
        Path(protocol_schema_path).read_text(encoding="utf-8")
    )
    dual = protocol_schema.get("dual_protocol")
    if (
        not isinstance(dual, dict)
        or dual.get("role") != "POST_FREEZE_STABILITY_GUARD"
        or int(dual.get("independent_confirmation_count", -1)) != 0
    ):
        raise ValueError("dual protocol independence contract changed")
    selection_path = (
        cycle_root / "contracts" / "tabm_f1_selection_contract.json"
    )
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    if (
        selection.get("status") != "SURVIVOR_FROZEN"
        or selection.get("candidate_policy_id") != CANDIDATE_POLICY_ID
    ):
        raise RuntimeError("dual stability requires the frozen F1 survivor")
    context = build_label_free_feature_context(data_root, config)
    target = config.target_scope[0]
    parent, parent_lineage = _load_exact_dual_parent(source_cycle_root)
    parent_path = cycle_root / "parent_package" / "dual_predictions.parquet"
    _write_parquet_immutable(parent, parent_path)

    label_root = (
        cycle_root / "training_labels" / "authorized" / "tabm_dual"
    )
    inference_root = (
        cycle_root / "inference_context" / "authorized" / "tabm_dual"
    )
    window_records: list[dict[str, object]] = []
    for spec in build_dual_run_specs():
        parent_keys = parent.loc[
            parent["protocol_id"].astype(str).eq(spec.protocol_id)
            & parent["fold_id"].astype(str).eq(spec.fold_id)
            & parent["target"].astype(str).eq(target),
            ["forecast_kst_dtm"],
        ].copy()
        if parent_keys.empty:
            raise ValueError(
                f"dual parent key slot is empty: "
                f"{spec.protocol_id}/{spec.fold_id}"
            )
        inference = build_inference_context(
            parent_keys,
            target=target,
            protocol_id=spec.protocol_id,
            fold_id=spec.fold_id,
            valid_start=spec.valid_start,
            valid_end=spec.valid_end,
            capacity=float(CAPACITY_KWH[target]),
        )
        labels = build_authorized_training_labels(
            data_root,
            target=target,
            stage_id=f"DUAL_{spec.protocol_id.upper()}_{spec.fold_id}",
            cutoff=spec.training_cutoff,
            capacity=float(CAPACITY_KWH[target]),
        )
        stem = f"{spec.protocol_id}_{spec.fold_id.lower()}"
        labels_path = label_root / f"{stem}_training.parquet"
        label_manifest_path = (
            label_root / f"{stem}_label_access_manifest.json"
        )
        inference_path = (
            inference_root / f"{stem}_inference_context.parquet"
        )
        inference_manifest_path = (
            inference_root / f"{stem}_inference_context_manifest.json"
        )
        _write_parquet_immutable(labels.frame, labels_path)
        _write_parquet_immutable(inference.frame, inference_path)
        inference_manifest = {
            **inference.manifest,
            "file_sha256": file_sha256(inference_path),
            "hypothesis_id": config.hypothesis_id,
            "lineage_id": config.lineage_id,
        }
        _write_json_immutable(
            inference_manifest_path, inference_manifest
        )
        label_manifest = {
            **labels.manifest,
            "file_sha256": file_sha256(labels_path),
            "hypothesis_id": config.hypothesis_id,
            "lineage_id": config.lineage_id,
            "protocol_id": spec.protocol_id,
            "fold_id": spec.fold_id,
            "gap_hours": spec.gap_hours,
            "validation_start": spec.valid_start.isoformat(),
            "validation_end": spec.valid_end.isoformat(),
            "inference_context_manifest_hash": file_sha256(
                inference_manifest_path
            ),
            "source_stage_id": "F3",
            "source_batch_release_hash": f3_release[
                "batch_release_hash"
            ],
            "source_batch_release_file_sha256": file_sha256(f3_path),
            "signed_stage_access": True,
        }
        _write_json_immutable(label_manifest_path, label_manifest)
        window_records.append(
            {
                "protocol_id": spec.protocol_id,
                "fold_id": spec.fold_id,
                "training_cutoff": spec.training_cutoff.isoformat(),
                "valid_start": spec.valid_start.isoformat(),
                "valid_end": spec.valid_end.isoformat(),
                "gap_hours": spec.gap_hours,
                "training_labels_path": str(labels_path),
                "training_labels_sha256": file_sha256(labels_path),
                "label_access_manifest_path": str(label_manifest_path),
                "label_access_manifest_sha256": file_sha256(
                    label_manifest_path
                ),
                "inference_context_path": str(inference_path),
                "inference_context_sha256": file_sha256(inference_path),
                "inference_context_manifest_path": str(
                    inference_manifest_path
                ),
                "inference_context_manifest_sha256": file_sha256(
                    inference_manifest_path
                ),
                "prediction_rows": len(inference.frame),
                "training_rows": len(labels.frame),
            }
        )

    execution_unsigned = {
        "schema_version": "LOCAL_TABM_DUAL_EXECUTION_CONTRACT_V1",
        "cycle_id": "cycle_005",
        "hypothesis_id": config.hypothesis_id,
        "lineage_id": config.lineage_id,
        "candidate_policy_id": CANDIDATE_POLICY_ID,
        "parent_policy_id": PARENT_POLICY_ID,
        "frozen_policy_hash": selection["frozen_policy_hash"],
        "config_sha256": file_sha256(config_path),
        "protocol_schema_sha256": file_sha256(protocol_schema_path),
        "feature_schema_hash": context.feature_schema_hash,
        "f3_batch_release_hash": f3_release["batch_release_hash"],
        "independent_confirmation_count": 0,
        "stability_role": "POST_FREEZE_STABILITY_GUARD",
        "parent_prediction_path": str(parent_path),
        "parent_prediction_sha256": file_sha256(parent_path),
        "parent_lineage": parent_lineage,
        "windows": window_records,
    }
    execution = {
        **execution_unsigned,
        "execution_contract_hash": hashlib.sha256(
            canonical_json_bytes(execution_unsigned)
        ).hexdigest(),
    }
    contract_path = (
        cycle_root / "contracts" / "tabm_dual_execution_contract.json"
    )
    _write_json_immutable(contract_path, execution)

    batch = EvaluationBatch(
        "cycle_005_dual",
        "cycle_005",
        "DUAL_STABILITY",
    )
    batch.register_expected(
        dual_expected_slots(
            parent_policy_id=PARENT_POLICY_ID,
            candidate_policy_id=CANDIDATE_POLICY_ID,
        )
    )
    batch_path = (
        cycle_root
        / "registries"
        / "evaluation_batches"
        / "cycle_005_dual.json"
    )
    _write_json_immutable(batch_path, asdict(batch.to_record()))
    return {
        "execution_contract": str(contract_path),
        "execution_contract_hash": execution[
            "execution_contract_hash"
        ],
        "parent_prediction": str(parent_path),
        "parent_prediction_rows": len(parent),
        "window_count": len(window_records),
        "candidate_prediction_rows_expected": sum(
            int(record["prediction_rows"]) for record in window_records
        ),
        "batch_contract": str(batch_path),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare governed Cycle 5 TabM dual stability context."
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--protocol-schema", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--cycle-root", type=Path, required=True)
    parser.add_argument("--source-cycle-root", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = prepare_dual_context(
        config_path=args.config,
        protocol_schema_path=args.protocol_schema,
        data_root=args.data_root,
        cycle_root=args.cycle_root,
        source_cycle_root=args.source_cycle_root,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
