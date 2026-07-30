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
    run_phase_stability_protocol,
)
from seawind_portfolio.phase_features import (
    build_complete_profiles,
    build_phase_day_features,
)
from seawind_portfolio.predictions import build_base_prediction
from seawind_portfolio.protocols import dual_protocol_windows, nested_protocol_windows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate label-free Canonical and Recent phase predictions."
    )
    parser.add_argument("--cycle-root", type=Path, required=True)
    parser.add_argument("--phase-config", type=Path, required=True)
    parser.add_argument("--gate-calibration", type=Path, required=True)
    parser.add_argument("--dual-contract", type=Path, required=True)
    parser.add_argument("--label-access-manifest", type=Path, required=True)
    parser.add_argument("--training-manifest", type=Path, required=True)
    parser.add_argument("--authorized-actions", type=Path, required=True)
    parser.add_argument("--nested-aligned-rows", type=Path, required=True)
    parser.add_argument("--nested-features", type=Path, required=True)
    parser.add_argument("--parent-policy-id", required=True)
    return parser.parse_args()


def _dual_aligned(nested: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    working = nested.copy()
    timestamp = pd.to_datetime(working["forecast_kst_dtm"], errors="raise")
    if timestamp.dt.tz is None:
        timestamp = timestamp.dt.tz_localize("Asia/Seoul")
    else:
        timestamp = timestamp.dt.tz_convert("Asia/Seoul")
    working["forecast_kst_dtm"] = timestamp
    train_end = {
        window.fold_id: window.train_end
        for window in nested_protocol_windows()
    }
    audit = working.loc[
        :,
        ["target", "fold_id", "forecast_kst_dtm"],
    ].copy()
    audit["source_train_end"] = audit["fold_id"].map(train_end)
    audit["strictly_prior_parent"] = (
        pd.to_datetime(audit["source_train_end"], errors="raise")
        <= audit["forecast_kst_dtm"]
    )
    if not audit["strictly_prior_parent"].all():
        raise ValueError("nested parent contains a non-prior validation row")

    parts: list[pd.DataFrame] = []
    source_evidence: list[pd.DataFrame] = []
    for window in dual_protocol_windows():
        mask = working["forecast_kst_dtm"].ge(
            window.valid_start
        ) & working["forecast_kst_dtm"].lt(window.valid_end)
        part = working.loc[mask].copy()
        if part.empty:
            raise ValueError(
                f"no parent rows for {window.protocol_id}/{window.fold_id}"
            )
        evidence = part.loc[
            :,
            ["target", "fold_id", "forecast_kst_dtm"],
        ].rename(columns={"fold_id": "source_nested_fold_id"})
        evidence.insert(0, "dual_fold_id", window.fold_id)
        evidence.insert(0, "protocol_id", window.protocol_id)
        source_evidence.append(evidence)
        part["protocol_id"] = window.protocol_id
        part["fold_id"] = window.fold_id
        parts.append(part)
    dual = pd.concat(parts, ignore_index=True).sort_values(
        ["protocol_id", "target", "fold_id", "forecast_kst_dtm"],
        kind="mergesort",
        ignore_index=True,
    )
    key = ["protocol_id", "target", "fold_id", "forecast_kst_dtm"]
    if dual.duplicated(key).any():
        raise ValueError("dual aligned parent contains duplicate keys")
    return dual, pd.concat(source_evidence, ignore_index=True)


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
    )


def main() -> None:
    args = parse_args()
    warnings.filterwarnings(
        "ignore",
        message="Unknown solver options: iprint",
        category=OptimizeWarning,
    )
    contract = json.loads(args.dual_contract.read_text(encoding="utf-8"))
    if contract.get("sealed") is not True:
        raise ValueError("dual stability contract is not sealed")
    unsigned = {
        key: value
        for key, value in contract.items()
        if key not in {"dual_contract_hash", "sealed"}
    }
    expected_hash = hashlib.sha256(
        canonical_json_bytes(unsigned)
    ).hexdigest()
    if expected_hash != contract["dual_contract_hash"]:
        raise ValueError("dual stability contract hash is invalid")
    access = load_strict_dataclass(
        args.label_access_manifest,
        LabelAccessManifest,
    )
    if (
        not access.verify()
        or access.training_stage_id != "DUAL_STABILITY"
        or access.granted_stage_ids != ("F1", "F2", "F3")
        or access.target_contract_hash != contract["dual_contract_hash"]
    ):
        raise ValueError("dual stability label-access grant is invalid")
    training = json.loads(args.training_manifest.read_text(encoding="utf-8"))
    signature = str(training.pop("signature_hash", ""))
    if signature != hashlib.sha256(
        canonical_json_bytes(training)
    ).hexdigest():
        raise ValueError("dual stability training manifest signature is invalid")
    if (
        training["dual_contract_hash"] != contract["dual_contract_hash"]
        or training["label_access_manifest_sha256"]
        != file_sha256(args.label_access_manifest)
        or training["authorized_action_sha256"]
        != file_sha256(args.authorized_actions)
    ):
        raise ValueError("dual stability authorized action artifact changed")

    config = load_phase_config(
        args.phase_config,
        args.gate_calibration,
    )
    nested = pd.read_parquet(args.nested_aligned_rows)
    dual, source_evidence = _dual_aligned(nested)
    profiles, completeness = build_complete_profiles(dual)
    features = build_phase_day_features(profiles)
    active, diagnostics = run_phase_stability_protocol(
        profiles,
        features,
        pd.read_parquet(args.nested_features),
        pd.read_parquet(args.authorized_actions),
        config,
        target_scope=tuple(contract["target_scope"]),
    )
    candidate, identity = fill_phase_identity_rows(
        active,
        dual,
        config,
        active_target_scope=tuple(contract["target_scope"]),
    )
    parent = _parent_prediction(dual)

    roots = RuntimeRoots.under(args.cycle_root)
    writer = PredictionWriterAccess(roots)
    artifact_paths: dict[str, str] = {}
    artifact_hashes: dict[str, str] = {}
    context_paths: dict[str, str] = {}
    slots: list[ExpectedPredictionSlot] = []
    protocol_payload: dict[str, dict[str, object]] = {}
    for protocol_id in ("canonical", "recent"):
        candidate_part = candidate.loc[
            candidate["protocol_id"].eq(protocol_id)
        ].copy()
        parent_part = parent.loc[parent["protocol_id"].eq(protocol_id)].copy()
        context = dual.loc[
            dual["protocol_id"].eq(protocol_id),
            [
                "protocol_id",
                "target",
                "fold_id",
                "forecast_kst_dtm",
                "capacity",
            ],
        ].copy()
        candidate_path = (
            roots.predictions_sealed
            / f"phase_{protocol_id}_stability.parquet"
        )
        parent_path = (
            roots.predictions_sealed
            / f"parent_{protocol_id}_stability.parquet"
        )
        context_path = (
            roots.inference_context_authorized
            / f"phase_{protocol_id}_context.parquet"
        )
        if context_path.exists():
            raise FileExistsError(
                f"immutable dual context exists: {context_path}"
            )
        context.to_parquet(context_path, index=False)
        writer.seal(candidate_part, candidate_path)
        writer.seal(parent_part, parent_path)
        artifact_paths[f"P3_{protocol_id}"] = str(candidate_path)
        artifact_paths[f"P0_{protocol_id}"] = str(parent_path)
        artifact_hashes[f"P3_{protocol_id}"] = file_sha256(candidate_path)
        artifact_hashes[f"P0_{protocol_id}"] = file_sha256(parent_path)
        context_paths[protocol_id] = str(context_path)
        slots.extend(
            [
                ExpectedPredictionSlot(
                    candidate_policy_id=str(contract["candidate_policy_id"]),
                    protocol_id=protocol_id,
                    fold_id="ALL",
                    target_scope=tuple(contract["target_scope"]),
                    seed_or_aggregate="NONE",
                ),
                ExpectedPredictionSlot(
                    candidate_policy_id=args.parent_policy_id,
                    protocol_id=protocol_id,
                    fold_id="ALL",
                    target_scope=(
                        "kpx_group_1",
                        "kpx_group_2",
                        "kpx_group_3",
                    ),
                    seed_or_aggregate="frozen_parent",
                ),
            ]
        )
        protocol_payload[protocol_id] = {
            "candidate_rows": len(candidate_part),
            "parent_rows": len(parent_part),
            "context_sha256": file_sha256(context_path),
        }

    batch = EvaluationBatch(
        "cycle_001_dual_stability",
        "cycle_001",
        "DUAL_STABILITY",
    )
    batch.register_expected(tuple(slots))
    for index, protocol_id in enumerate(("canonical", "recent")):
        candidate_digest = artifact_hashes[f"P3_{protocol_id}"]
        parent_digest = artifact_hashes[f"P0_{protocol_id}"]
        batch.bind_artifact(
            slots[2 * index],
            f"phase_{protocol_id}_{candidate_digest[:12]}",
        )
        batch.bind_artifact(
            slots[2 * index + 1],
            f"parent_{protocol_id}_{parent_digest[:12]}",
        )
    batch.seal()

    diagnostic_root = args.cycle_root / "phase" / "diagnostics"
    profile_path = diagnostic_root / "dual_profile_completeness.parquet"
    diagnostic_path = diagnostic_root / "dual_stability_diagnostics.parquet"
    identity_path = diagnostic_root / "dual_identity_evidence.parquet"
    source_path = diagnostic_root / "dual_parent_source_folds.parquet"
    completeness.to_parquet(profile_path, index=False)
    diagnostics.to_parquet(diagnostic_path, index=False)
    identity.to_parquet(identity_path, index=False)
    source_evidence.to_parquet(source_path, index=False)
    payload = {
        "batch_record": asdict(batch.to_record()),
        "candidate_policy_id": contract["candidate_policy_id"],
        "frozen_policy_hash": contract["frozen_policy_hash"],
        "target_scope": contract["target_scope"],
        "frozen_parent_policy_id": args.parent_policy_id,
        "artifact_paths": artifact_paths,
        "artifact_hashes": artifact_hashes,
        "context_paths": context_paths,
        "protocols": protocol_payload,
        "dual_contract_sha256": file_sha256(args.dual_contract),
        "label_access_manifest_sha256": file_sha256(
            args.label_access_manifest
        ),
        "training_manifest_sha256": file_sha256(args.training_manifest),
        "authorized_actions_sha256": file_sha256(args.authorized_actions),
        "nested_parent_sha256": file_sha256(args.nested_aligned_rows),
        "diagnostic_hashes": {
            "profile_completeness": file_sha256(profile_path),
            "phase_diagnostics": file_sha256(diagnostic_path),
            "identity": file_sha256(identity_path),
            "parent_source_folds": file_sha256(source_path),
        },
        "contains_labels": False,
        "metrics_released": False,
    }
    output = (
        args.cycle_root
        / "phase"
        / "contracts"
        / "dual_stability_batch_sealed.json"
    )
    atomic_write_json(output, payload)
    print(json.dumps(payload, indent=2, default=str))


if __name__ == "__main__":
    main()
