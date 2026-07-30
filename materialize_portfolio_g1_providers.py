from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from seawind_portfolio.access import PredictionWriterAccess, RuntimeRoots
from seawind_portfolio.graft_contract import load_g1_graft_contract
from seawind_portfolio.hashing import file_sha256
from seawind_portfolio.jsonio import atomic_write_json
from seawind_portfolio.provider_normalization import (
    MaterializationRequest,
    authorize_materialization,
    normalize_provider_oof,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Materialize only frozen-stage G1 provider predictions."
    )
    parser.add_argument("--cycle-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--stage", choices=("F1", "F2", "F3"), required=True)
    parser.add_argument("--parent-rows", type=Path, required=True)
    parser.add_argument("--authorized-context", type=Path, required=True)
    parser.add_argument("--policy-id")
    parser.add_argument("--survivor-provider-id")
    return parser.parse_args()


def _read_stage_g1(path: Path, stage: str) -> pd.DataFrame:
    fold_id = {"F1": "G12-F1", "F2": "G12-F2", "F3": "G12-F3"}[stage]
    if path.suffix == ".parquet":
        return pd.read_parquet(
            path,
            columns=[
                "target",
                "fold_id",
                "forecast_kst_dtm",
                "prediction",
            ],
            filters=[
                ("target", "==", "kpx_group_1"),
                ("fold_id", "==", fold_id),
            ],
        )
    frame = pd.read_csv(
        path,
        usecols=[
            "target",
            "fold_id",
            "forecast_kst_dtm",
            "prediction",
        ],
    )
    return frame.loc[
        frame["target"].eq("kpx_group_1")
        & frame["fold_id"].eq(fold_id)
    ].copy()


def main() -> None:
    args = parse_args()
    contract = load_g1_graft_contract(args.config)
    inventory = json.loads(args.inventory.read_text(encoding="utf-8"))
    if inventory.get("provider_priority") != list(contract.provider_priority):
        raise ValueError("provider inventory does not match frozen G1 contract")
    providers = {
        str(item["provider_id"]): item for item in inventory["providers"]
    }
    if set(providers) != set(contract.provider_priority):
        raise ValueError("provider inventory ID set changed")

    parent = pd.read_parquet(args.parent_rows)
    stage_suffix = f"-{args.stage}"
    expected = parent.loc[
        parent["target"].eq("kpx_group_1")
        & parent["fold_id"].astype(str).str.endswith(stage_suffix),
        ["protocol_id", "target", "fold_id", "forecast_kst_dtm"],
    ].copy()
    context = pd.read_parquet(args.authorized_context)
    context = context.loc[
        context["target"].eq("kpx_group_1")
        & context["fold_id"].astype(str).str.endswith(stage_suffix)
    ].copy()
    writer = PredictionWriterAccess(RuntimeRoots.under(args.cycle_root))
    results: dict[str, dict[str, object]] = {}
    for provider_id in contract.provider_priority:
        evidence = providers[provider_id]
        try:
            authorize_materialization(
                MaterializationRequest(
                    stage_id=args.stage,
                    provider_id=provider_id,
                    inventory_provider_ids=contract.provider_priority,
                    frozen_survivor_provider_id=args.survivor_provider_id,
                    frozen_policy_id=args.policy_id,
                    requested_policy_id=args.policy_id,
                )
            )
        except ValueError as exc:
            results[provider_id] = {
                "status": "NOT_ELIGIBLE",
                "reason": str(exc),
            }
            continue
        if evidence["status"] != "AVAILABLE_EXACT":
            results[provider_id] = {
                "status": "UNAVAILABLE_FOR_CURRENT_EXECUTION",
                "inventory_status": evidence["status"],
                "reason": evidence["reason"],
            }
            continue
        source = Path(evidence["exact_artifact_path"])
        manifest = Path(evidence["exact_manifest_path"])
        if (
            file_sha256(source) != evidence["exact_artifact_hash"]
            or file_sha256(manifest) != evidence["exact_manifest_hash"]
        ):
            raise ValueError(f"{provider_id} exact local artifact hash changed")
        candidate_manifest = json.loads(manifest.read_text(encoding="utf-8"))
        fold_schema = str(candidate_manifest.get("fold_schema", ""))
        raw = _read_stage_g1(source, args.stage)
        normalized, audit = normalize_provider_oof(
            raw,
            expected,
            context,
            validation_label_blind=True,
            fold_schema_version=fold_schema,
            expected_fold_schema_version=contract.fold_schema_version,
        )
        output = (
            args.cycle_root
            / "predictions"
            / "sealed"
            / f"g1_provider_{args.stage.lower()}_{provider_id}.parquet"
        )
        writer.seal(normalized, output)
        results[provider_id] = {
            "status": "PREDICTIONS_SEALED",
            "artifact_path": str(output),
            "artifact_sha256": file_sha256(output),
            "source_artifact_sha256": file_sha256(source),
            "source_manifest_sha256": file_sha256(manifest),
            "normalization_audit": {
                "row_count": audit.row_count,
                "raw_capacity_violation_rows": (
                    audit.raw_capacity_violation_rows
                ),
                "missing_key_rows": audit.missing_key_rows,
                "extra_key_rows": audit.extra_key_rows,
                "labels_stripped": list(audit.labels_stripped),
            },
        }
    report = {
        "stage_id": args.stage,
        "artifact_independent_contract": True,
        "team_artifact_used": False,
        "inventory_sha256": file_sha256(args.inventory),
        "config_sha256": file_sha256(args.config),
        "parent_rows_sha256": file_sha256(args.parent_rows),
        "authorized_context_sha256": file_sha256(args.authorized_context),
        "results": results,
        "future_stage_artifacts_created": False,
    }
    output_report = (
        args.cycle_root
        / "g1_graft"
        / args.stage.lower()
        / "provider_materialization.json"
    )
    atomic_write_json(output_report, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
