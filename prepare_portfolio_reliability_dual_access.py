from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from seawind_portfolio.hashing import file_sha256
from seawind_portfolio.jsonio import atomic_write_json, canonical_json_bytes
from seawind_portfolio.predictions import PREDICTION_KEY
from seawind_portfolio.reliability_stability import collapse_nested_history


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Issue post-F3 Cycle 3 dual-stability artifacts."
    )
    parser.add_argument("--cycle-root", type=Path, required=True)
    parser.add_argument("--parent-oof", type=Path, required=True)
    parser.add_argument("--nested-state", type=Path, required=True)
    parser.add_argument("--f1-component", type=Path, required=True)
    parser.add_argument("--f2-component", type=Path, required=True)
    parser.add_argument("--f3-component", type=Path, required=True)
    parser.add_argument("--dual-component", type=Path, required=True)
    parser.add_argument("--dual-context-source", type=Path, required=True)
    parser.add_argument("--dual-label-source", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--blueprint", type=Path, required=True)
    parser.add_argument("--selection-contract", type=Path, required=True)
    parser.add_argument("--protocol-schema", type=Path, required=True)
    parser.add_argument("--f3-release", type=Path, required=True)
    return parser.parse_args()


def _kst(value: object) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is None:
        return timestamp.tz_localize("Asia/Seoul")
    return timestamp.tz_convert("Asia/Seoul")


def _write_parquet_immutable(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        existing = pd.read_parquet(path)
        pd.testing.assert_frame_equal(
            existing,
            frame,
            check_dtype=True,
            check_like=False,
        )
        return
    frame.to_parquet(path, index=False)


def main() -> None:
    args = parse_args()
    release = json.loads(args.f3_release.read_text(encoding="utf-8"))
    if (
        release.get("stage_id") != "F3"
        or release.get("batch_status") != "METRICS_RELEASED"
    ):
        raise PermissionError("Cycle 3 dual access requires released F3")
    selection = json.loads(
        args.selection_contract.read_text(encoding="utf-8")
    )
    if selection.get("status") != "SURVIVOR_FROZEN":
        raise ValueError("Cycle 3 dual access requires the F1 survivor")
    blueprint = json.loads(args.blueprint.read_text(encoding="utf-8"))
    component_contract = blueprint["local_component_contract"]
    component_paths = {
        "F1": args.f1_component,
        "F2": args.f2_component,
        "F3": args.f3_component,
    }
    for stage_id, hash_key in (
        ("F1", "f1_prediction_sha256"),
        ("F2", "f2_prediction_sha256"),
        ("F3", "f3_prediction_sha256"),
    ):
        if file_sha256(component_paths[stage_id]) != component_contract[
            hash_key
        ]:
            raise ValueError(f"Cycle 3 {stage_id} component hash differs")
    if file_sha256(args.dual_component) != component_contract[
        "dual_prediction_sha256"
    ]:
        raise ValueError("Cycle 3 dual base component hash differs")
    protocol_schema = json.loads(
        args.protocol_schema.read_text(encoding="utf-8")
    )
    dual = protocol_schema["dual_protocol"]
    if (
        dual["role"] != "POST_FREEZE_STABILITY_GUARD"
        or dual["independent_confirmation_count"] != 0
    ):
        raise ValueError("Cycle 3 dual protocol contract changed")
    history_component = collapse_nested_history(
        pd.concat(
            [
                pd.read_parquet(component_paths[stage_id])
                for stage_id in ("F1", "F2", "F3")
            ],
            ignore_index=True,
        )
    )
    state = pd.read_parquet(args.nested_state)
    state["forecast_kst_dtm"] = pd.to_datetime(
        state["forecast_kst_dtm"],
        errors="raise",
    )
    history_context = history_component.loc[:, list(PREDICTION_KEY)].merge(
        state.loc[
            :,
            [
                *PREDICTION_KEY,
                "capacity",
                "operational_day_id",
                "parent_cf",
            ],
        ],
        on=list(PREDICTION_KEY),
        how="inner",
        validate="one_to_one",
    )
    if len(history_context) != len(history_component):
        raise ValueError("Cycle 3 nested history context coverage differs")
    parent = pd.read_csv(
        args.parent_oof,
        usecols=["target", "fold_id", "forecast_kst_dtm", "actual"],
    )
    parent.insert(0, "protocol_id", "nested")
    parent["forecast_kst_dtm"] = pd.to_datetime(
        parent["forecast_kst_dtm"],
        errors="raise",
    ).dt.tz_localize("Asia/Seoul")
    source_labels = history_context.merge(
        parent,
        on=list(PREDICTION_KEY),
        how="inner",
        validate="one_to_one",
    )
    if len(source_labels) != len(history_context):
        raise ValueError("Cycle 3 nested history label coverage differs")
    source_labels["actual_cf"] = (
        source_labels["actual"].to_numpy(dtype=float)
        / source_labels["capacity"].to_numpy(dtype=float)
    )
    source_labels["is_official"] = (
        source_labels["actual"].to_numpy(dtype=float)
        >= 0.10 * source_labels["capacity"].to_numpy(dtype=float)
    )
    training_parts: list[pd.DataFrame] = []
    windows: list[dict[str, object]] = []
    for protocol_id in ("canonical", "recent"):
        gap = pd.Timedelta(hours=int(dual[protocol_id]["gap_hours"]))
        for fold_id, start_raw, end_raw in dual[protocol_id][
            "windows_half_open"
        ]:
            start = _kst(start_raw)
            end = _kst(end_raw)
            cutoff = start - gap
            training = source_labels.loc[
                source_labels["target"].eq("kpx_group_1")
                & source_labels["forecast_kst_dtm"].lt(cutoff),
                [*PREDICTION_KEY, "actual_cf", "is_official"],
            ].copy()
            training.insert(0, "training_protocol_id", protocol_id)
            training.insert(1, "training_fold_id", fold_id)
            training_parts.append(training)
            windows.append(
                {
                    "protocol_id": protocol_id,
                    "fold_id": fold_id,
                    "training_cutoff": cutoff.isoformat(),
                    "validation_start": start.isoformat(),
                    "validation_end": end.isoformat(),
                    "training_rows": int(len(training)),
                }
            )
    training = pd.concat(training_parts, ignore_index=True)
    current_component = pd.read_parquet(args.dual_component)
    current_context = pd.read_parquet(args.dual_context_source)
    restricted = pd.read_parquet(args.dual_label_source)
    key = list(PREDICTION_KEY)
    for name, frame in (
        ("dual context", current_context),
        ("dual restricted label", restricted),
    ):
        if (
            len(frame) != len(current_component)
            or frame.duplicated(key).any()
            or len(current_component.merge(frame[key], on=key)) != len(
                current_component
            )
        ):
            raise ValueError(f"Cycle 3 {name} key coverage differs")
    context_root = args.cycle_root / "inference_context" / "authorized"
    training_root = args.cycle_root / "training_labels" / "authorized"
    restricted_root = args.cycle_root / "evaluation_labels" / "restricted"
    paths = {
        "history_component": context_root
        / "reliability_dual_history_component.parquet",
        "history_context": context_root
        / "reliability_dual_history_context.parquet",
        "current_component": context_root
        / "reliability_dual_current_component.parquet",
        "current_context": context_root
        / "reliability_dual_context.parquet",
        "training": training_root / "reliability_dual_training.parquet",
        "restricted": restricted_root / "reliability_dual_labels.parquet",
    }
    frames = {
        "history_component": history_component,
        "history_context": history_context,
        "current_component": current_component,
        "current_context": current_context,
        "training": training,
        "restricted": restricted,
    }
    for role, path in paths.items():
        _write_parquet_immutable(frames[role], path)
    contract_unsigned = {
        "cycle_id": "cycle_003",
        "stage_id": "DUAL_STABILITY",
        "role": "POST_FREEZE_STABILITY_GUARD",
        "independent_confirmation_count": 0,
        "candidate_policy_id": selection["candidate_policy_id"],
        "frozen_policy_hash": selection["frozen_policy_hash"],
        "nested_duplicate_rule": "LATEST_STAGE_F3_F2_F1",
        "source_f3_release_sha256": file_sha256(args.f3_release),
        "protocol_schema_sha256": file_sha256(args.protocol_schema),
        "windows": windows,
    }
    contract_hash = hashlib.sha256(
        canonical_json_bytes(contract_unsigned)
    ).hexdigest()
    contract_path = (
        args.cycle_root
        / "reliability"
        / "contracts"
        / "dual_stability_contract.json"
    )
    atomic_write_json(
        contract_path,
        {
            **contract_unsigned,
            "dual_contract_hash": contract_hash,
            "sealed": True,
        },
    )
    unsigned = {
        "manifest_id": "CYCLE_003_RELIABILITY_DUAL_ACCESS_V1",
        "cycle_id": "cycle_003",
        "training_stage_id": "DUAL_STABILITY",
        "artifact_hashes": {
            role: file_sha256(path) for role, path in paths.items()
        },
        "config_sha256": file_sha256(args.config),
        "selection_contract_sha256": file_sha256(args.selection_contract),
        "dual_contract_sha256": file_sha256(contract_path),
        "source_f3_release_sha256": file_sha256(args.f3_release),
    }
    manifest = {
        **unsigned,
        "signature_hash": hashlib.sha256(
            canonical_json_bytes(unsigned)
        ).hexdigest(),
    }
    manifest_path = (
        training_root / "reliability_dual_label_access_manifest.json"
    )
    atomic_write_json(manifest_path, manifest)
    print(
        json.dumps(
            {
                "training_rows": int(len(training)),
                "current_rows": int(len(current_component)),
                "paths": {key: str(value) for key, value in paths.items()},
                "contract_path": str(contract_path),
                "manifest_path": str(manifest_path),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
