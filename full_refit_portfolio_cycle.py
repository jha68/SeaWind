from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import joblib
import pandas as pd

from seawind_portfolio.decisions import (
    DecisionAuthorization,
    assert_stage4_authorized,
)
from seawind_portfolio.governed_close import verify_stage4_decision
from seawind_portfolio.hashing import (
    ColumnSchema,
    TableSchema,
    canonical_content_hash,
    file_sha256,
)
from seawind_portfolio.jsonio import atomic_write_json, canonical_json_bytes
from seawind_portfolio.refit import (
    FrozenPolicyManifest,
    FullRefitManifest,
    PolicyExecutionContract,
    assert_full_refit_parity,
)
from seawind_portfolio.residual_contract import load_residual_adapter_config
from seawind_portfolio.state_reliability_contract import (
    load_state_reliability_config,
)
from seawind_portfolio.state_reliability_refit import (
    build_full_refit_labels,
    build_test_residual_state,
    run_locked_state_reliability_refit,
)


TEST_CONTENT_SCHEMA = TableSchema(
    schema_id="PORTFOLIO_TEST_PREDICTION_V1",
    key_columns=(
        "protocol_id",
        "target",
        "fold_id",
        "forecast_kst_dtm",
    ),
    columns=(
        ColumnSchema("protocol_id", "string"),
        ColumnSchema("target", "string"),
        ColumnSchema("fold_id", "string"),
        ColumnSchema("forecast_kst_dtm", "timestamp_kst"),
        ColumnSchema("capacity", "float64"),
        ColumnSchema("final_prediction", "float64"),
    ),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Locked full refit for a Stage-4-approved portfolio policy."
    )
    parser.add_argument("--cycle-root", type=Path, required=True)
    parser.add_argument("--stage4-decision", type=Path, required=True)
    parser.add_argument("--candidate-policy", type=Path, required=True)
    parser.add_argument("--selection-contract", type=Path, required=True)
    parser.add_argument("--reliability-config", type=Path, required=True)
    parser.add_argument("--residual-config", type=Path, required=True)
    parser.add_argument("--history-state", type=Path, required=True)
    parser.add_argument("--parent-oof", type=Path, required=True)
    parser.add_argument("--semantic-source", type=Path, required=True)
    parser.add_argument("--parent-test", type=Path, required=True)
    parser.add_argument("--capacity-config", type=Path, required=True)
    parser.add_argument(
        "--cross-fitted-component",
        type=Path,
        action="append",
        required=True,
    )
    return parser.parse_args()


def _sha(value: object) -> str:
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def _execution_contract(
    *,
    selection: dict[str, object],
    reliability_config_path: Path,
    residual_config_path: Path,
) -> PolicyExecutionContract:
    preprocessing = {
        "residual": "TRAINING_MEDIAN_STANDARD_SCALER",
        "reliability": "TRAINING_MEDIAN_STANDARD_SCALER",
        "benefit_probability_mapping": selection["reliability_formula"],
    }
    procedure = {
        "base_refit": "R2_FIT_ON_ALL_AUTHORIZED_NESTED_G1_LABELS",
        "reliability_fit": "FIT_ON_CROSS_FITTED_R2_OOF_EVIDENCE",
        "test_apply": "FULL_REFIT_R2_THEN_FROZEN_FORMULA_RELIABILITY_THEN_CLIP",
        "identity_targets": ["kpx_group_2", "kpx_group_3"],
        "policy_reselection": False,
    }
    return PolicyExecutionContract(
        component_ids=(
            "T2_B_G1_SMALL_RESIDUAL_ADAPTER_V1:R2_BAYESIAN_RIDGE",
            "G1_STATE_RELIABILITY_LOGISTIC_V1",
        ),
        target_scope=tuple(str(value) for value in selection["target_scope"]),
        correction_cap=float(selection["correction_cap_cf"]),
        seed_aggregation_contract="DETERMINISTIC_SINGLE_FIT",
        preprocessing_hash=_sha(preprocessing),
        feature_schema_hash=file_sha256(reliability_config_path),
        router_level="NONE_STATE_DEPENDENT_RELIABILITY",
        phase_ordering=(
            "R2_BOUNDED_AMPLITUDE",
            "STATE_RELIABILITY_SHRINKAGE",
            "CAPACITY_CLIP",
        ),
        training_procedure_hash=_sha(procedure),
        hyperparameter_hash=_sha(
            {
                "reliability_config": file_sha256(reliability_config_path),
                "residual_config": file_sha256(residual_config_path),
            }
        ),
    )


def main() -> None:
    args = parse_args()
    decision = json.loads(args.stage4_decision.read_text(encoding="utf-8"))
    verify_stage4_decision(decision)
    authorization = DecisionAuthorization(
        decision_id=str(decision["decision_id"]),
        decision_hash=str(decision["decision_hash"]),
        decision_input_keys=(
            "candidate_policy_hash",
            "gate_result_hash",
            "gate_calibration_hash",
            "cohort_schema_hash",
        ),
        manual_override=bool(decision["manual_override"]),
    )
    assert_stage4_authorized(authorization, action="FULL_REFIT")
    policy = json.loads(args.candidate_policy.read_text(encoding="utf-8"))
    selection = json.loads(
        args.selection_contract.read_text(encoding="utf-8")
    )
    approved_policy_id = decision["submission_roles"].get(
        "cycle_approved_policy_id"
    )
    if (
        approved_policy_id is None
        or approved_policy_id != policy.get("candidate_policy_id")
        or approved_policy_id != selection.get("candidate_policy_id")
    ):
        raise PermissionError("full refit policy is not the Stage 4 approval")
    if (
        policy.get("status") != "SEALED"
        or policy.get("frozen_policy_hash")
        != selection.get("frozen_policy_hash")
    ):
        raise ValueError("full refit policy seal differs from F1 selection")

    reliability_config = load_state_reliability_config(
        args.reliability_config
    )
    residual_config = load_residual_adapter_config(args.residual_config)
    capacities = json.loads(
        args.capacity_config.read_text(encoding="utf-8")
    )["target_capacity"]
    parent_oof = pd.read_csv(
        args.parent_oof,
        usecols=["target", "fold_id", "forecast_kst_dtm", "actual"],
    )
    full_labels = build_full_refit_labels(
        parent_oof,
        capacities,
        reliability_config.primary_target,
    )
    component = pd.concat(
        [pd.read_parquet(path) for path in args.cross_fitted_component],
        ignore_index=True,
    ).sort_values(
        ["protocol_id", "target", "fold_id", "forecast_kst_dtm"],
        kind="mergesort",
        ignore_index=True,
    )
    if component.duplicated(
        ["protocol_id", "target", "fold_id", "forecast_kst_dtm"]
    ).any():
        raise ValueError("cross-fitted base components overlap")
    history_state = pd.read_parquet(args.history_state)
    test_state = build_test_residual_state(
        pd.read_csv(args.parent_test),
        pd.read_parquet(args.semantic_source),
        capacities,
        residual_config,
    )

    output_root = args.cycle_root / "full_refit"
    model_root = output_root / "models"
    model_root.mkdir(parents=True, exist_ok=True)
    labels_path = (
        args.cycle_root
        / "training_labels"
        / "authorized"
        / "state_reliability_full_refit.parquet"
    )
    labels_path.parent.mkdir(parents=True, exist_ok=True)
    if labels_path.exists():
        raise FileExistsError(f"full-refit labels already exist: {labels_path}")
    full_labels.to_parquet(labels_path, index=False)
    test_state_path = (
        args.cycle_root
        / "inference_context"
        / "authorized"
        / "state_reliability_test_state.parquet"
    )
    if test_state_path.exists():
        raise FileExistsError(f"test state already exists: {test_state_path}")
    test_state.to_parquet(test_state_path, index=False)
    label_manifest_unsigned = {
        "manifest_id": "CYCLE_004_STATE_RELIABILITY_FULL_REFIT_LABEL_ACCESS_V1",
        "source_decision_id": decision["decision_id"],
        "source_decision_hash": decision["decision_hash"],
        "candidate_policy_id": approved_policy_id,
        "authorized_label_sha256": file_sha256(labels_path),
        "granted_stage_ids": ["F1", "F2", "F3"],
        "use": "LOCKED_FULL_REFIT_ONLY",
    }
    atomic_write_json(
        args.cycle_root
        / "training_labels"
        / "authorized"
        / "state_reliability_full_refit_label_access_manifest.json",
        {
            **label_manifest_unsigned,
            "signature_hash": _sha(label_manifest_unsigned),
        },
    )

    candidate, reliability, diagnostics, residual_fit, reliability_fit = (
        run_locked_state_reliability_refit(
            history_state=history_state,
            full_history_labels=full_labels,
            cross_fitted_base_component=component,
            test_state=test_state,
            residual_config=residual_config,
            reliability_config=reliability_config,
        )
    )
    capacities_frame = test_state.loc[
        :,
        [
            "protocol_id",
            "target",
            "fold_id",
            "forecast_kst_dtm",
            "capacity",
        ],
    ]
    candidate = candidate.merge(
        capacities_frame,
        on=["protocol_id", "target", "fold_id", "forecast_kst_dtm"],
        how="inner",
        validate="one_to_one",
    ).sort_values(
        ["protocol_id", "target", "fold_id", "forecast_kst_dtm"],
        kind="mergesort",
        ignore_index=True,
    )
    test_prediction_path = output_root / "test_prediction.parquet"
    reliability_path = output_root / "test_reliability_diagnostics.parquet"
    diagnostic_path = output_root / "full_refit_diagnostics.json"
    candidate.to_parquet(test_prediction_path, index=False)
    reliability.to_parquet(reliability_path, index=False)
    atomic_write_json(diagnostic_path, diagnostics)
    residual_model_path = model_root / "r2_bayesian_ridge.joblib"
    reliability_model_path = model_root / "state_reliability_logistic.joblib"
    joblib.dump(residual_fit, residual_model_path)
    joblib.dump(reliability_fit, reliability_model_path)

    execution_contract = _execution_contract(
        selection=selection,
        reliability_config_path=args.reliability_config,
        residual_config_path=args.residual_config,
    )
    frozen = FrozenPolicyManifest(
        candidate_policy_id=str(approved_policy_id),
        frozen_policy_hash=str(selection["frozen_policy_hash"]),
        execution_contract=execution_contract,
    )
    training_sources = {
        "history_state": file_sha256(args.history_state),
        "parent_oof": file_sha256(args.parent_oof),
        "semantic_source": file_sha256(args.semantic_source),
        "parent_test": file_sha256(args.parent_test),
        "capacity_config": file_sha256(args.capacity_config),
        "cross_fitted_components": [
            file_sha256(path) for path in args.cross_fitted_component
        ],
        "authorized_full_labels": file_sha256(labels_path),
    }
    test_file_hash = file_sha256(test_prediction_path)
    refit = FullRefitManifest(
        full_refit_run_id="cycle_004_state_reliability_full_refit_v1",
        source_candidate_policy_id=str(approved_policy_id),
        source_decision_id=str(decision["decision_id"]),
        frozen_policy_hash=str(selection["frozen_policy_hash"]),
        full_refit_of_lineage_id=reliability_config.lineage_id,
        training_data_manifest_hash=_sha(training_sources),
        test_prediction_artifact_id=(
            "cycle_004_test_prediction_" + test_file_hash[:16]
        ),
        test_prediction_hash=test_file_hash,
        execution_contract=execution_contract,
    )
    assert_full_refit_parity(frozen, refit)
    manifest = {
        **asdict(refit),
        "source_oof_artifact_ids": policy["nested_artifact_ids"],
        "training_sources": training_sources,
        "test_prediction_file_sha256": test_file_hash,
        "test_prediction_canonical_content_hash": canonical_content_hash(
            candidate.loc[:, TEST_CONTENT_SCHEMA.column_names],
            TEST_CONTENT_SCHEMA,
        ),
        "test_reliability_sha256": file_sha256(reliability_path),
        "diagnostics_sha256": file_sha256(diagnostic_path),
        "model_hashes": {
            "r2_bayesian_ridge": file_sha256(residual_model_path),
            "state_reliability_logistic": file_sha256(
                reliability_model_path
            ),
        },
        "component_scope_cap_preprocessing_router_parity": "PASS",
        "policy_reselection_performed": False,
    }
    manifest_path = output_root / "full_refit_manifest.json"
    atomic_write_json(manifest_path, manifest)
    print(
        json.dumps(
            {
                "full_refit_run_id": refit.full_refit_run_id,
                "candidate_policy_id": approved_policy_id,
                "test_prediction_rows": len(candidate),
                "test_prediction_sha256": test_file_hash,
                "canonical_content_hash": manifest[
                    "test_prediction_canonical_content_hash"
                ],
                "mean_reliability": diagnostics["reliability_mean"],
                "g1_mean_absolute_base_correction_cf": diagnostics[
                    "base_test_mean_absolute_correction_cf"
                ],
                "full_refit_parity": "PASS",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
