from __future__ import annotations

from dataclasses import replace

import pytest

from seawind_portfolio.refit import (
    FrozenPolicyManifest,
    FullRefitManifest,
    PolicyExecutionContract,
    assert_full_refit_parity,
)


def execution_contract() -> PolicyExecutionContract:
    return PolicyExecutionContract(
        component_ids=("G1", "G3", "PHASE"),
        target_scope=("G1", "G3"),
        correction_cap=0.04,
        seed_aggregation_contract="MEAN_17_42_73",
        preprocessing_hash="preprocess",
        feature_schema_hash="features",
        router_level="GLOBAL",
        phase_ordering=("AMPLITUDE", "FROZEN_PHASE", "CLIP"),
        training_procedure_hash="training",
        hyperparameter_hash="hyperparameters",
    )


def manifests() -> tuple[FrozenPolicyManifest, FullRefitManifest]:
    contract = execution_contract()
    policy = FrozenPolicyManifest(
        candidate_policy_id="P4",
        frozen_policy_hash="policy-hash",
        execution_contract=contract,
    )
    refit = FullRefitManifest(
        full_refit_run_id="refit_001",
        source_candidate_policy_id="P4",
        source_decision_id="decision_001",
        frozen_policy_hash="policy-hash",
        full_refit_of_lineage_id="lineage_p4",
        training_data_manifest_hash="all-history",
        test_prediction_artifact_id="test_prediction",
        test_prediction_hash="test-hash",
        execution_contract=contract,
    )
    return policy, refit


def test_full_refit_requires_exact_frozen_execution_policy() -> None:
    policy, refit = manifests()
    assert_full_refit_parity(policy, refit)


@pytest.mark.parametrize(
    ("field", "value"),
    (
        ("component_ids", ("G3", "PHASE")),
        ("target_scope", ("G3",)),
        ("correction_cap", 0.05),
        ("seed_aggregation_contract", "BEST_SEED"),
        ("preprocessing_hash", "changed"),
        ("feature_schema_hash", "changed"),
        ("router_level", "MONTH"),
        ("phase_ordering", ("FROZEN_PHASE", "AMPLITUDE", "CLIP")),
        ("training_procedure_hash", "changed"),
        ("hyperparameter_hash", "changed"),
    ),
)
def test_full_refit_cannot_reselect_contract(field: str, value: object) -> None:
    policy, refit = manifests()
    changed = replace(
        refit,
        execution_contract=replace(refit.execution_contract, **{field: value}),
    )
    with pytest.raises(ValueError, match=field):
        assert_full_refit_parity(policy, changed)

