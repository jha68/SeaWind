from __future__ import annotations

import argparse
import hashlib
import json
import warnings
from dataclasses import asdict
from pathlib import Path

import pandas as pd
from scipy.optimize import OptimizeWarning

from seawind_portfolio.access import PredictionWriterAccess, RuntimeRoots
from seawind_portfolio.batches import EvaluationBatch, LabelAccessManifest
from seawind_portfolio.contracts import ExpectedPredictionSlot
from seawind_portfolio.hashing import file_sha256
from seawind_portfolio.jsonio import (
    atomic_write_json,
    canonical_json_bytes,
    load_strict_dataclass,
)
from seawind_portfolio.phase_contract import load_phase_config
from seawind_portfolio.phase_discovery import (
    fill_phase_identity_rows,
    run_phase_confirmation_stage,
)
from seawind_portfolio.phase_policy import verify_phase_f3_training_grant
from seawind_portfolio.predictions import build_base_prediction


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate and batch-seal the frozen G2-only phase F3 policy."
    )
    parser.add_argument("--cycle-root", type=Path, required=True)
    parser.add_argument("--phase-config", type=Path, required=True)
    parser.add_argument("--gate-calibration", type=Path, required=True)
    parser.add_argument("--f3-contract", type=Path, required=True)
    parser.add_argument("--label-access-manifest", type=Path, required=True)
    parser.add_argument("--training-manifest", type=Path, required=True)
    parser.add_argument("--authorized-actions", type=Path, required=True)
    parser.add_argument("--profiles", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--aligned-rows", type=Path, required=True)
    parser.add_argument("--parent-policy-id", required=True)
    return parser.parse_args()


def _parent_prediction(rows: pd.DataFrame) -> pd.DataFrame:
    request = rows.rename(columns={"anchor_prediction": "model_raw_prediction"})
    return build_base_prediction(
        request.loc[
            :,
            [
                "protocol_id",
                "target",
                "fold_id",
                "forecast_kst_dtm",
                "model_raw_prediction",
                "capacity",
            ],
        ]
    ).sort_values(
        ["protocol_id", "target", "fold_id", "forecast_kst_dtm"],
        kind="mergesort",
        ignore_index=True,
    )


def main() -> None:
    args = parse_args()
    warnings.filterwarnings(
        "ignore",
        message="Unknown solver options: iprint",
        category=OptimizeWarning,
    )
    f3_contract = json.loads(args.f3_contract.read_text(encoding="utf-8"))
    if f3_contract.get("sealed") is not True:
        raise ValueError("F3 contract is not sealed")
    unsigned_contract = {
        key: value
        for key, value in f3_contract.items()
        if key not in {"f3_contract_hash", "sealed"}
    }
    expected_contract_hash = hashlib.sha256(
        canonical_json_bytes(unsigned_contract)
    ).hexdigest()
    if expected_contract_hash != f3_contract["f3_contract_hash"]:
        raise ValueError("F3 contract hash is invalid")
    if f3_contract["component_subset"] != ["P3_candidate"]:
        raise ValueError("F3 component subset changed after F2")

    access = load_strict_dataclass(
        args.label_access_manifest,
        LabelAccessManifest,
    )
    verify_phase_f3_training_grant(
        access,
        str(f3_contract["f3_contract_hash"]),
    )
    training = json.loads(args.training_manifest.read_text(encoding="utf-8"))
    training_signature = str(training.pop("signature_hash", ""))
    if training_signature != hashlib.sha256(
        canonical_json_bytes(training)
    ).hexdigest():
        raise ValueError("phase F3 training manifest signature is invalid")
    if (
        training["f3_contract_hash"] != f3_contract["f3_contract_hash"]
        or training["label_access_manifest_sha256"]
        != file_sha256(args.label_access_manifest)
        or training["authorized_action_sha256"]
        != file_sha256(args.authorized_actions)
        or training["authorized_folds"] != ["F1", "F2"]
        or training["target_scope"] != f3_contract["target_scope"]
    ):
        raise ValueError("phase F3 training artifact grant changed")

    config = load_phase_config(
        args.phase_config,
        args.gate_calibration,
    )
    target_scope = tuple(str(value) for value in f3_contract["target_scope"])
    predictions, diagnostics = run_phase_confirmation_stage(
        pd.read_parquet(args.profiles),
        pd.read_parquet(args.features),
        pd.read_parquet(args.authorized_actions),
        config,
        stage_id="F3",
        target_scope=target_scope,
    )
    aligned = pd.read_parquet(args.aligned_rows)
    f3_aligned = aligned.loc[
        aligned["fold_id"].astype(str).str.endswith("-F3")
    ].copy()
    predictions, identity = fill_phase_identity_rows(
        predictions,
        f3_aligned,
        config,
        active_target_scope=target_scope,
    )
    context = f3_aligned.loc[
        :,
        [
            "protocol_id",
            "target",
            "fold_id",
            "forecast_kst_dtm",
            "capacity",
        ],
    ].copy()
    context_path = (
        args.cycle_root
        / "inference_context"
        / "authorized"
        / "phase_f3_context.parquet"
    )
    if context_path.exists():
        raise FileExistsError(f"immutable F3 context exists: {context_path}")
    context.to_parquet(context_path, index=False)

    roots = RuntimeRoots.under(args.cycle_root)
    writer = PredictionWriterAccess(roots)
    candidate_path = roots.predictions_sealed / "phase_f3.parquet"
    writer.seal(predictions, candidate_path)
    parent_prediction = _parent_prediction(f3_aligned)
    parent_path = roots.predictions_sealed / "portfolio_f3_parent_control.parquet"
    writer.seal(parent_prediction, parent_path)
    candidate_hash = file_sha256(candidate_path)
    parent_hash = file_sha256(parent_path)

    candidate_slot = ExpectedPredictionSlot(
        candidate_policy_id=str(f3_contract["candidate_policy_id"]),
        protocol_id="nested",
        fold_id="F3",
        target_scope=target_scope,
        seed_or_aggregate="NONE",
    )
    parent_slot = ExpectedPredictionSlot(
        candidate_policy_id=args.parent_policy_id,
        protocol_id="nested",
        fold_id="F3",
        target_scope=(
            "kpx_group_1",
            "kpx_group_2",
            "kpx_group_3",
        ),
        seed_or_aggregate="frozen_parent",
    )
    batch = EvaluationBatch("cycle_001_f3", "cycle_001", "F3")
    batch.register_expected((candidate_slot, parent_slot))
    for policy_id in f3_contract["not_eligible_policy_ids"]:
        batch.mark_not_eligible(
            str(policy_id),
            "FROZEN_PRE_F3_NOT_ELIGIBLE",
        )
    batch.bind_artifact(
        candidate_slot,
        f"phase_f3_{candidate_hash[:12]}",
    )
    batch.bind_artifact(
        parent_slot,
        f"portfolio_f3_parent_{parent_hash[:12]}",
    )
    batch.seal()

    diagnostic_root = args.cycle_root / "phase" / "diagnostics"
    diagnostic_path = diagnostic_root / "f3_diagnostics.parquet"
    identity_path = diagnostic_root / "f3_identity_evidence.parquet"
    diagnostics.to_parquet(diagnostic_path, index=False)
    identity.to_parquet(identity_path, index=False)
    payload = {
        "batch_record": asdict(batch.to_record()),
        "artifact_paths": {
            "P3_candidate": str(candidate_path),
            "P0": str(parent_path),
        },
        "artifact_hashes": {
            "P3_candidate": candidate_hash,
            "P0": parent_hash,
        },
        "candidate_policy_id": f3_contract["candidate_policy_id"],
        "frozen_policy_hash": f3_contract["frozen_policy_hash"],
        "target_scope": list(target_scope),
        "frozen_parent_policy_id": args.parent_policy_id,
        "f3_contract_sha256": file_sha256(args.f3_contract),
        "label_access_manifest_sha256": file_sha256(
            args.label_access_manifest
        ),
        "training_manifest_sha256": file_sha256(args.training_manifest),
        "authorized_actions_sha256": file_sha256(args.authorized_actions),
        "authorized_context_sha256": file_sha256(context_path),
        "diagnostic_sha256": file_sha256(diagnostic_path),
        "identity_sha256": file_sha256(identity_path),
        "contains_labels": False,
        "metrics_released": False,
    }
    output = (
        args.cycle_root
        / "nested"
        / "contracts"
        / "f3_batch_sealed.json"
    )
    atomic_write_json(output, payload)
    atomic_write_json(
        args.cycle_root
        / "registries"
        / "evaluation_batches"
        / "cycle_001_f3_actual.json",
        asdict(batch.to_record()),
    )
    print(json.dumps(payload, indent=2, default=str))


if __name__ == "__main__":
    main()
