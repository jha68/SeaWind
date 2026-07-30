from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from seawind_portfolio.hashing import file_sha256
from seawind_portfolio.jsonio import atomic_write_json, canonical_json_bytes


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Issue post-F3 dual-stability label artifacts."
    )
    parser.add_argument("--cycle-root", type=Path, required=True)
    parser.add_argument("--parent-oof", type=Path, required=True)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--capacity-config", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--selection-contract", type=Path, required=True)
    parser.add_argument("--protocol-schema", type=Path, required=True)
    parser.add_argument("--f3-release", type=Path, required=True)
    return parser.parse_args()


def _kst(value: object) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is None:
        return timestamp.tz_localize("Asia/Seoul")
    return timestamp.tz_convert("Asia/Seoul")


def main() -> None:
    args = parse_args()
    release = json.loads(args.f3_release.read_text(encoding="utf-8"))
    if (
        release.get("stage_id") != "F3"
        or release.get("batch_status") != "METRICS_RELEASED"
    ):
        raise PermissionError("dual stability access requires released F3")
    selection = json.loads(
        args.selection_contract.read_text(encoding="utf-8")
    )
    if selection.get("status") != "SURVIVOR_FROZEN":
        raise ValueError("dual stability requires the frozen F1 survivor")
    schema = json.loads(args.protocol_schema.read_text(encoding="utf-8"))
    dual = schema["dual_protocol"]
    if (
        dual["role"] != "POST_FREEZE_STABILITY_GUARD"
        or dual["independent_confirmation_count"] != 0
    ):
        raise ValueError("dual stability protocol role changed")
    state = pd.read_parquet(args.state)
    state["forecast_kst_dtm"] = pd.to_datetime(
        state["forecast_kst_dtm"],
        errors="raise",
    )
    parent = pd.read_csv(
        args.parent_oof,
        usecols=["target", "fold_id", "forecast_kst_dtm", "actual"],
    )
    parent["forecast_kst_dtm"] = pd.to_datetime(
        parent["forecast_kst_dtm"],
        errors="raise",
    ).dt.tz_localize("Asia/Seoul")
    capacities = json.loads(
        args.capacity_config.read_text(encoding="utf-8")
    )["target_capacity"]
    parent["capacity"] = parent["target"].map(capacities)
    parent["protocol_id"] = "nested"
    parent["is_official"] = (
        parent["actual"].to_numpy(dtype=float)
        >= 0.10 * parent["capacity"].to_numpy(dtype=float)
    )
    key = ["protocol_id", "target", "fold_id", "forecast_kst_dtm"]
    training_parts: list[pd.DataFrame] = []
    restricted_parts: list[pd.DataFrame] = []
    context_parts: list[pd.DataFrame] = []
    window_contracts: list[dict[str, object]] = []
    for protocol_id in ("canonical", "recent"):
        gap = pd.Timedelta(hours=int(dual[protocol_id]["gap_hours"]))
        for fold_id, start_raw, end_raw in dual[protocol_id][
            "windows_half_open"
        ]:
            start = _kst(start_raw)
            end = _kst(end_raw)
            cutoff = start - gap
            validation_state = state.loc[
                state["forecast_kst_dtm"].ge(start)
                & state["forecast_kst_dtm"].lt(end)
            ].copy()
            validation_labels = parent.loc[
                parent["forecast_kst_dtm"].ge(start)
                & parent["forecast_kst_dtm"].lt(end)
            ].copy()
            validation_state["protocol_id"] = protocol_id
            validation_state["fold_id"] = fold_id
            validation_labels["protocol_id"] = protocol_id
            validation_labels["fold_id"] = fold_id
            context_parts.append(
                validation_state.loc[:, [*key, "capacity"]]
            )
            restricted_parts.append(
                validation_labels.loc[:, [*key, "actual", "is_official"]]
            )
            training = parent.loc[
                parent["target"].eq("kpx_group_1")
                & parent["forecast_kst_dtm"].lt(cutoff)
            ].copy()
            training["actual_cf"] = (
                training["actual"].to_numpy(dtype=float)
                / training["capacity"].to_numpy(dtype=float)
            )
            training.insert(0, "training_protocol_id", protocol_id)
            training.insert(1, "training_fold_id", fold_id)
            training_parts.append(
                training.loc[
                    :,
                    [
                        "training_protocol_id",
                        "training_fold_id",
                        *key,
                        "actual_cf",
                        "is_official",
                    ],
                ]
            )
            window_contracts.append(
                {
                    "protocol_id": protocol_id,
                    "fold_id": fold_id,
                    "training_cutoff": cutoff.isoformat(),
                    "validation_start": start.isoformat(),
                    "validation_end": end.isoformat(),
                }
            )
    training = pd.concat(training_parts, ignore_index=True)
    restricted = pd.concat(restricted_parts, ignore_index=True)
    context = pd.concat(context_parts, ignore_index=True)
    output_root = args.cycle_root / "training_labels" / "authorized"
    restricted_root = args.cycle_root / "evaluation_labels" / "restricted"
    context_root = args.cycle_root / "inference_context" / "authorized"
    output_root.mkdir(parents=True, exist_ok=True)
    restricted_root.mkdir(parents=True, exist_ok=True)
    context_root.mkdir(parents=True, exist_ok=True)
    training_path = output_root / "residual_dual_training.parquet"
    restricted_path = restricted_root / "residual_dual_labels.parquet"
    context_path = context_root / "residual_dual_context.parquet"
    training.to_parquet(training_path, index=False)
    restricted.to_parquet(restricted_path, index=False)
    context.to_parquet(context_path, index=False)
    contract_unsigned = {
        "cycle_id": "cycle_002",
        "stage_id": "DUAL_STABILITY",
        "role": "POST_FREEZE_STABILITY_GUARD",
        "independent_confirmation_count": 0,
        "candidate_policy_id": selection["candidate_policy_id"],
        "frozen_policy_hash": selection["frozen_policy_hash"],
        "source_f3_release_sha256": file_sha256(args.f3_release),
        "protocol_schema_sha256": file_sha256(args.protocol_schema),
        "windows": window_contracts,
    }
    contract_hash = hashlib.sha256(
        canonical_json_bytes(contract_unsigned)
    ).hexdigest()
    contract = {
        **contract_unsigned,
        "dual_contract_hash": contract_hash,
        "sealed": True,
    }
    contract_path = (
        args.cycle_root
        / "residual"
        / "contracts"
        / "dual_stability_contract.json"
    )
    atomic_write_json(contract_path, contract)
    manifest_unsigned = {
        "manifest_id": "CYCLE_002_RESIDUAL_DUAL_LABEL_ACCESS_V1",
        "training_stage_id": "DUAL_STABILITY",
        "authorized_training_sha256": file_sha256(training_path),
        "restricted_label_sha256": file_sha256(restricted_path),
        "authorized_context_sha256": file_sha256(context_path),
        "selection_contract_sha256": file_sha256(args.selection_contract),
        "config_sha256": file_sha256(args.config),
        "dual_contract_sha256": file_sha256(contract_path),
        "source_f3_release_sha256": file_sha256(args.f3_release),
    }
    manifest = {
        **manifest_unsigned,
        "signature_hash": hashlib.sha256(
            canonical_json_bytes(manifest_unsigned)
        ).hexdigest(),
    }
    manifest_path = output_root / "residual_dual_label_access_manifest.json"
    atomic_write_json(manifest_path, manifest)
    print(
        json.dumps(
            {
                "authorized_training_rows": int(len(training)),
                "restricted_rows": int(len(restricted)),
                "context_rows": int(len(context)),
                "training_path": str(training_path),
                "restricted_path": str(restricted_path),
                "context_path": str(context_path),
                "contract_path": str(contract_path),
                "manifest_path": str(manifest_path),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
