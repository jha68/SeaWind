from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import pandas as pd

from seawind_portfolio.context import join_for_evaluation
from seawind_portfolio.hashing import file_sha256
from seawind_portfolio.jsonio import atomic_write_json, canonical_json_bytes
from seawind_portfolio.migration import (
    direct_ficr_delta,
    ficr_transition_matrix,
    reconstructed_ficr_delta,
)
from seawind_portfolio.residual_audit import compare_prediction_replay
from seawind_portfolio.residual_confirmation import (
    run_residual_confirmation_stage,
)
from seawind_portfolio.residual_contract import load_residual_adapter_config
from seawind_portfolio.residual_stability import (
    build_residual_parent_control,
    run_residual_dual_stability,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Independently replay and audit the frozen residual policy."
    )
    parser.add_argument("--cycle-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--selection-contract", type=Path, required=True)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--protocol-schema", type=Path, required=True)
    parser.add_argument("--cycle-blueprint", type=Path, required=True)
    parser.add_argument("--numeric-tolerance", type=float, required=True)
    return parser.parse_args()


def _verify_signed_manifest(path: Path) -> bool:
    payload = json.loads(path.read_text(encoding="utf-8"))
    signature = str(payload.pop("signature_hash", ""))
    return signature == hashlib.sha256(
        canonical_json_bytes(payload)
    ).hexdigest()


def _migration_parity(
    prediction: pd.DataFrame,
    context: pd.DataFrame,
    labels: pd.DataFrame,
    *,
    tolerance: float,
) -> dict[str, object]:
    candidate = join_for_evaluation(prediction, context, labels)
    parent = join_for_evaluation(
        build_residual_parent_control(prediction),
        context,
        labels,
    )
    transition = ficr_transition_matrix(parent, candidate)
    reconstructed = reconstructed_ficr_delta(transition)
    direct = direct_ficr_delta(parent, candidate)
    difference = abs(reconstructed - direct)
    if difference > tolerance:
        raise ValueError("residual FiCR transition parity failed")
    return {
        "reconstructed_ficr_delta": reconstructed,
        "direct_scorer_ficr_delta": direct,
        "absolute_difference": difference,
        "numeric_score_tolerance": tolerance,
        "passed": True,
    }


def main() -> None:
    args = parse_args()
    config = load_residual_adapter_config(args.config)
    selection = json.loads(
        args.selection_contract.read_text(encoding="utf-8")
    )
    state = pd.read_parquet(args.state)
    audit: dict[str, object] = {}
    for stage_id, training_name in (
        ("F2", "residual_f1.parquet"),
        ("F3", "residual_f1_f2.parquet"),
    ):
        labels_path = (
            args.cycle_root
            / "training_labels"
            / "authorized"
            / training_name
        )
        replay, _ = run_residual_confirmation_stage(
            state,
            pd.read_parquet(labels_path),
            config,
            selection,
            stage_id=stage_id,
        )
        sealed_path = (
            args.cycle_root
            / "predictions"
            / "sealed"
            / f"residual_{stage_id.lower()}_survivor.parquet"
        )
        replay_result = compare_prediction_replay(
            pd.read_parquet(sealed_path),
            replay,
            replay_mode="TOLERANCE",
            tolerance=1e-10,
        )
        context_path = (
            args.cycle_root
            / "inference_context"
            / "authorized"
            / f"residual_{stage_id.lower()}_context.parquet"
        )
        restricted_path = (
            args.cycle_root
            / "evaluation_labels"
            / "restricted"
            / f"residual_{stage_id.lower()}_labels.parquet"
        )
        access_path = (
            args.cycle_root
            / "training_labels"
            / "authorized"
            / f"residual_{stage_id.lower()}_label_access_manifest.json"
        )
        audit[stage_id] = {
            "prediction_replay": replay_result,
            "migration_parity": _migration_parity(
                replay,
                pd.read_parquet(context_path),
                pd.read_parquet(restricted_path),
                tolerance=args.numeric_tolerance,
            ),
            "label_access_signature_valid": _verify_signed_manifest(
                access_path
            ),
            "sealed_prediction_sha256": file_sha256(sealed_path),
            "authorized_training_sha256": file_sha256(labels_path),
        }

    dual_training = (
        args.cycle_root
        / "training_labels"
        / "authorized"
        / "residual_dual_training.parquet"
    )
    dual_replay, dual_diagnostic = run_residual_dual_stability(
        state,
        pd.read_parquet(dual_training),
        config,
        selection,
        json.loads(args.protocol_schema.read_text(encoding="utf-8")),
    )
    dual_protocols: dict[str, object] = {}
    dual_context = pd.read_parquet(
        args.cycle_root
        / "inference_context"
        / "authorized"
        / "residual_dual_context.parquet"
    )
    dual_labels = pd.read_parquet(
        args.cycle_root
        / "evaluation_labels"
        / "restricted"
        / "residual_dual_labels.parquet"
    )
    for protocol_id in ("canonical", "recent"):
        replay = dual_replay.loc[
            dual_replay["protocol_id"].astype(str).eq(protocol_id)
        ].copy()
        sealed_path = (
            args.cycle_root
            / "predictions"
            / "sealed"
            / f"residual_{protocol_id}_stability.parquet"
        )
        dual_protocols[protocol_id] = {
            "prediction_replay": compare_prediction_replay(
                pd.read_parquet(sealed_path),
                replay,
                replay_mode="TOLERANCE",
                tolerance=1e-10,
            ),
            "migration_parity": _migration_parity(
                replay,
                dual_context.loc[
                    dual_context["protocol_id"].astype(str).eq(protocol_id)
                ],
                dual_labels.loc[
                    dual_labels["protocol_id"].astype(str).eq(protocol_id)
                ],
                tolerance=args.numeric_tolerance,
            ),
            "strict_chronology": bool(
                (
                    pd.to_datetime(
                        dual_diagnostic.loc[
                            dual_diagnostic["protocol_id"].eq(protocol_id),
                            "history_max_timestamp",
                        ]
                    )
                    < pd.to_datetime(
                        dual_diagnostic.loc[
                            dual_diagnostic["protocol_id"].eq(protocol_id),
                            "training_cutoff",
                        ]
                    )
                ).all()
            ),
        }
    dual_access = (
        args.cycle_root
        / "training_labels"
        / "authorized"
        / "residual_dual_label_access_manifest.json"
    )
    audit["DUAL_STABILITY"] = {
        "protocols": dual_protocols,
        "label_access_signature_valid": _verify_signed_manifest(dual_access),
        "independent_confirmation_count": 0,
    }
    all_stage_rows = [audit["F2"], audit["F3"]]
    passed = (
        all(
            bool(row["prediction_replay"]["passed"])
            and bool(row["migration_parity"]["passed"])
            and bool(row["label_access_signature_valid"])
            for row in all_stage_rows
        )
        and bool(audit["DUAL_STABILITY"]["label_access_signature_valid"])
        and all(
            bool(row["prediction_replay"]["passed"])
            and bool(row["migration_parity"]["passed"])
            and bool(row["strict_chronology"])
            for row in dual_protocols.values()
        )
    )
    result = {
        "cycle_id": "cycle_002",
        "candidate_policy_id": selection["candidate_policy_id"],
        "frozen_policy_hash": selection["frozen_policy_hash"],
        "replay_contract": {
            "mode": "TOLERANCE",
            "same_process_environment": True,
            "same_code_hash": False,
            "reason": (
                "audit-only code was added after prediction sealing; "
                "the frozen model/config remained unchanged"
            ),
            "prediction_atol": 1e-10,
            "prediction_rtol": 0.0,
            "device_class": "CPU",
            "environment_lock_hash": json.loads(
                args.cycle_blueprint.read_text(encoding="utf-8")
            )["environment_lock_hash"],
            "code_commit": subprocess.run(
                ["git", "rev-parse", "HEAD"],
                check=True,
                text=True,
                capture_output=True,
            ).stdout.strip(),
        },
        "stages": audit,
        "passed": passed,
    }
    output = (
        args.cycle_root
        / "residual"
        / "audits"
        / "residual_independent_audit.json"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(output, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
