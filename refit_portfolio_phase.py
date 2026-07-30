from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import joblib
import pandas as pd

from seawind_portfolio.contracts import DecisionOutcome
from seawind_portfolio.phase_contract import load_phase_config
from seawind_portfolio.phase_model import fit_phase_classifier


@dataclass(frozen=True)
class PhaseRefitContract:
    candidate_policy_id: str
    shifts: tuple[int, ...]
    logistic_c: float
    phase_weight: float
    target_scope: tuple[str, ...]
    edge_policy: str
    feature_schema_hash: str
    action_rule_hash: str


def authorize_phase_refit(
    *,
    outcome: DecisionOutcome,
    assigned_submission_role: str | None,
    policy_id: str,
    authorized_policy_id: str,
    decision_hash: str,
) -> None:
    allowed = {
        DecisionOutcome.CYCLE_APPROVED,
        DecisionOutcome.BOUNDED_UPSIDE,
        DecisionOutcome.ORTHOGONAL_DIVERSITY,
    }
    if outcome not in allowed:
        raise ValueError("phase refit outcome is not Stage 4 eligible")
    if policy_id != authorized_policy_id:
        raise ValueError("phase refit policy does not match Stage 4 authorization")
    if not assigned_submission_role:
        raise ValueError("phase refit requires an assigned submission role")
    if not decision_hash:
        raise ValueError("phase refit requires a sealed decision hash")


def assert_phase_refit_contract(
    frozen: PhaseRefitContract,
    refit: PhaseRefitContract,
) -> None:
    for field in PhaseRefitContract.__dataclass_fields__:
        if getattr(frozen, field) != getattr(refit, field):
            raise ValueError(f"phase refit contract parity failed: {field}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Conditionally refit an authorized phase policy."
    )
    parser.add_argument("--decision", type=Path, required=True)
    parser.add_argument("--frozen-contract", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--gate-calibration", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--authorized-action-labels", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    decision = json.loads(args.decision.read_text(encoding="utf-8"))
    frozen_payload = json.loads(args.frozen_contract.read_text(encoding="utf-8"))
    frozen = PhaseRefitContract(
        **{
            **frozen_payload,
            "shifts": tuple(frozen_payload["shifts"]),
            "target_scope": tuple(frozen_payload["target_scope"]),
        }
    )
    authorize_phase_refit(
        outcome=DecisionOutcome(decision["decision_outcome"]),
        assigned_submission_role=decision.get("submission_role"),
        policy_id=frozen.candidate_policy_id,
        authorized_policy_id=decision["candidate_policy_id"],
        decision_hash=decision["decision_hash"],
    )
    config = load_phase_config(args.config, args.gate_calibration)
    actual_contract = PhaseRefitContract(
        candidate_policy_id=frozen.candidate_policy_id,
        shifts=config.shifts,
        logistic_c=config.logistic_c,
        phase_weight=config.phase_weight,
        target_scope=frozen.target_scope,
        edge_policy=config.edge_policy,
        feature_schema_hash=frozen.feature_schema_hash,
        action_rule_hash=frozen.action_rule_hash,
    )
    assert_phase_refit_contract(frozen, actual_contract)
    features = pd.read_parquet(args.features)
    labels = pd.read_parquet(args.authorized_action_labels)
    history = features.merge(
        labels.loc[:, ["operational_day_id", "action_label"]],
        on="operational_day_id",
        validate="one_to_one",
    )
    validation_start = pd.to_datetime(history["operational_day_id"]).max() + pd.Timedelta(
        days=1
    )
    fit = fit_phase_classifier(
        history,
        config,
        validation_start=validation_start,
    )
    args.output_root.mkdir(parents=True, exist_ok=True)
    joblib.dump(fit, args.output_root / "phase_full_refit.joblib")
    (args.output_root / "phase_full_refit_manifest.json").write_text(
        json.dumps(
            {
                "source_decision_id": decision["decision_id"],
                "decision_hash": decision["decision_hash"],
                "contract": asdict(actual_contract),
                "source_day_count": fit.source_day_count,
                "fallback_reason": fit.fallback_reason,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
