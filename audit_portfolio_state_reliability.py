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
from seawind_portfolio.residual_stability import build_residual_parent_control
from seawind_portfolio.state_reliability_confirmation import (
    run_state_reliability_confirmation_stage,
)
from seawind_portfolio.state_reliability_contract import (
    load_state_reliability_config,
)
from seawind_portfolio.state_reliability_stability import (
    run_state_reliability_dual_stability,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Independently replay the frozen Cycle 4 policy."
    )
    parser.add_argument("--cycle-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--selection-contract", type=Path, required=True)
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
        raise ValueError("state reliability FiCR transition parity failed")
    return {
        "reconstructed_ficr_delta": reconstructed,
        "direct_scorer_ficr_delta": direct,
        "absolute_difference": difference,
        "numeric_score_tolerance": tolerance,
        "passed": True,
    }


def main() -> None:
    args = parse_args()
    config = load_state_reliability_config(args.config)
    selection = json.loads(
        args.selection_contract.read_text(encoding="utf-8")
    )
    audit: dict[str, object] = {}
    for stage_id, history_stages in (
        ("F2", ("F1",)),
        ("F3", ("F1", "F2")),
    ):
        slug = stage_id.lower()
        replay, _ = run_state_reliability_confirmation_stage(
            pd.read_parquet(
                args.cycle_root
                / "inference_context"
                / "authorized"
                / f"state_reliability_{slug}_history_component.parquet"
            ),
            pd.read_parquet(
                args.cycle_root
                / "inference_context"
                / "authorized"
                / f"state_reliability_{slug}_history_context.parquet"
            ),
            pd.read_parquet(
                args.cycle_root
                / "training_labels"
                / "authorized"
                / f"state_reliability_{'_'.join(history_stages).lower()}.parquet"
            ),
            pd.read_parquet(
                args.cycle_root
                / "inference_context"
                / "authorized"
                / f"state_reliability_{slug}_current_component.parquet"
            ),
            pd.read_parquet(
                args.cycle_root
                / "inference_context"
                / "authorized"
                / f"state_reliability_{slug}_current_context.parquet"
            ),
            config,
            selection,
            stage_id=stage_id,
        )
        sealed_path = (
            args.cycle_root
            / "predictions"
            / "sealed"
            / f"state_reliability_{slug}_logistic.parquet"
        )
        context_path = (
            args.cycle_root
            / "inference_context"
            / "authorized"
            / f"state_reliability_{slug}_evaluation_context.parquet"
        )
        restricted_path = (
            args.cycle_root
            / "evaluation_labels"
            / "restricted"
            / f"state_reliability_{slug}_labels.parquet"
        )
        access_path = (
            args.cycle_root
            / "training_labels"
            / "authorized"
            / f"state_reliability_{slug}_label_access_manifest.json"
        )
        audit[stage_id] = {
            "prediction_replay": compare_prediction_replay(
                pd.read_parquet(sealed_path),
                replay,
                replay_mode="TOLERANCE",
                tolerance=1e-10,
            ),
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
        }
    dual_replay, dual_diagnostic = run_state_reliability_dual_stability(
        pd.read_parquet(
            args.cycle_root
            / "inference_context"
            / "authorized"
            / "state_reliability_dual_history_component.parquet"
        ),
        pd.read_parquet(
            args.cycle_root
            / "inference_context"
            / "authorized"
            / "state_reliability_dual_history_context.parquet"
        ),
        pd.read_parquet(
            args.cycle_root
            / "training_labels"
            / "authorized"
            / "state_reliability_dual_training.parquet"
        ),
        pd.read_parquet(
            args.cycle_root
            / "inference_context"
            / "authorized"
            / "state_reliability_dual_current_component.parquet"
        ),
        pd.read_parquet(
            args.cycle_root
            / "inference_context"
            / "authorized"
            / "state_reliability_dual_context.parquet"
        ),
        config,
        selection,
        json.loads(args.protocol_schema.read_text(encoding="utf-8")),
    )
    dual_context = pd.read_parquet(
        args.cycle_root
        / "inference_context"
        / "authorized"
        / "state_reliability_dual_evaluation_context.parquet"
    )
    dual_labels = pd.read_parquet(
        args.cycle_root
        / "evaluation_labels"
        / "restricted"
        / "state_reliability_dual_labels.parquet"
    )
    protocols: dict[str, object] = {}
    for protocol_id in ("canonical", "recent"):
        replay = dual_replay.loc[
            dual_replay["protocol_id"].astype(str).eq(protocol_id)
        ]
        sealed_path = (
            args.cycle_root
            / "predictions"
            / "sealed"
            / f"state_reliability_{protocol_id}_stability.parquet"
        )
        diagnostic = dual_diagnostic.loc[
            dual_diagnostic["protocol_id"].astype(str).eq(protocol_id)
        ]
        protocols[protocol_id] = {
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
                    pd.to_datetime(diagnostic["history_max_timestamp"])
                    < pd.to_datetime(diagnostic["training_cutoff"])
                ).all()
            ),
        }
    dual_access = (
        args.cycle_root
        / "training_labels"
        / "authorized"
        / "state_reliability_dual_label_access_manifest.json"
    )
    audit["DUAL_STABILITY"] = {
        "protocols": protocols,
        "label_access_signature_valid": _verify_signed_manifest(dual_access),
        "evaluation_context_derivation_sha256": file_sha256(
            args.cycle_root
            / "state_reliability"
            / "contracts"
            / "dual_evaluation_context_derivation.json"
        ),
        "independent_confirmation_count": 0,
    }
    nested_pass = all(
        bool(audit[stage]["prediction_replay"]["passed"])
        and bool(audit[stage]["migration_parity"]["passed"])
        and bool(audit[stage]["label_access_signature_valid"])
        for stage in ("F2", "F3")
    )
    dual_pass = bool(
        audit["DUAL_STABILITY"]["label_access_signature_valid"]
    ) and all(
        bool(row["prediction_replay"]["passed"])
        and bool(row["migration_parity"]["passed"])
        and bool(row["strict_chronology"])
        for row in protocols.values()
    )
    blueprint = json.loads(
        args.cycle_blueprint.read_text(encoding="utf-8")
    )
    result = {
        "cycle_id": "cycle_004",
        "candidate_policy_id": selection["candidate_policy_id"],
        "frozen_policy_hash": selection["frozen_policy_hash"],
        "f1_metric_metadata_erratum": {
            "field": "candidate_catalog",
            "recorded_value": ["SEASONAL_RELIABILITY_SHRINKAGE_V1"],
            "correct_value": ["STATE_RELIABILITY_LOGISTIC_V1"],
            "score_or_selection_impact": False,
            "released_metric_mutated": False,
        },
        "replay_contract": {
            "mode": "TOLERANCE",
            "prediction_atol": 1e-10,
            "prediction_rtol": 0.0,
            "score_atol": args.numeric_tolerance,
            "device_class": "CPU",
            "environment_lock_hash": blueprint["environment_lock_hash"],
            "code_commit": subprocess.run(
                ["git", "rev-parse", "HEAD"],
                check=True,
                text=True,
                capture_output=True,
            ).stdout.strip(),
        },
        "stages": audit,
        "passed": nested_pass and dual_pass,
    }
    output = (
        args.cycle_root
        / "state_reliability"
        / "audits"
        / "state_reliability_independent_audit.json"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(output, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
