from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from freeze_gbdt_hypotheses_v5 import (
    ACTUAL_CLOSURES,
    assert_freeze_immutable,
    decide_complexity,
    hypothesis_allowed,
    validate_freeze_artifact,
)


ROOT = Path(__file__).resolve().parents[1]
FREEZE_PATH = ROOT / "reports/analysis_runs/gbdt_v5_hypothesis_freeze.json"


def test_decision_closes_immaterial_oracle_and_requires_strong_detector() -> None:
    assert decide_complexity(0.0011, 0.0008, True, "strong_pass") == "closed"
    assert decide_complexity(0.0100, 0.0081, True, "closed") == "cheap_only"
    assert decide_complexity(0.0100, 0.0010, True, "strong_pass") == "complex_allowed"
    assert decide_complexity(0.0100, 0.0010, True, "exploratory_only") == "closed"


def test_actual_closures_are_exact_and_scoped() -> None:
    by_id = {record["hypothesis_id"]: record for record in ACTUAL_CLOSURES}
    assert by_id["G2_LGB_GLOBAL_REMOVAL_CURRENT_V3_BLEND"]["status"] == "CLOSED_BY_ACTUAL"
    assert by_id["G2_CAT_GLOBAL_ALPHA_CURRENT_BACKBONE_WEIGHT25"]["status"] == "CLOSED_BY_ACTUAL_NO_MATERIAL"
    assert by_id["G3_XGB_GLOBAL_ALPHA_CURRENT_BACKBONE_WEIGHT35"]["status"] == "CLOSED_BY_ACTUAL_NO_MATERIAL"


def test_closed_actual_hypotheses_reject_repeats_but_allow_new_regime_mechanism() -> None:
    assert not hypothesis_allowed(
        {"target_scope": "kpx_group_2", "mechanism_family": "family_removal", "component": "lgb_mixed"}
    )
    assert not hypothesis_allowed(
        {"target_scope": "kpx_group_2", "mechanism_family": "global_alpha", "component": "catboost"}
    )
    assert hypothesis_allowed(
        {
            "target_scope": "kpx_group_2",
            "mechanism_family": "boundary_risk",
            "component": "lgb_mixed",
            "inference_safe": True,
        }
    )


def test_freeze_rejects_posthoc_direction_feature_cap_and_evidence_changes() -> None:
    artifact = json.loads(FREEZE_PATH.read_text())
    validate_freeze_artifact(artifact)
    for field, changed in [
        ("correction_direction", "opposite"),
        ("feature_allowlist", ["month", "actual"]),
        ("cap_grid", [0.04]),
        ("primary_metric", "mae"),
        ("evidence_sha256", "0" * 64),
    ]:
        candidate = copy.deepcopy(artifact)
        candidate["branches"][0][field] = changed
        with pytest.raises(ValueError, match="immutable"):
            assert_freeze_immutable(artifact, candidate)


def test_real_freeze_has_required_branch_contract_and_self_hash() -> None:
    artifact = json.loads(FREEZE_PATH.read_text())
    validate_freeze_artifact(artifact)
    assert artifact["status"] == "frozen"
    assert artifact["catalog_version"] == "v5-r3-phase2"
    assert len(artifact["branches"]) >= 20
    required = {
        "branch_id",
        "target_scope",
        "audit_cohorts",
        "label_rule",
        "correction_direction",
        "feature_allowlist",
        "cap_grid",
        "primary_metric",
        "correction_budgets",
        "score_guards",
        "migration_guard",
        "distribution_guards",
        "cheap_policy_result",
        "authorized_complexity",
        "actual_status",
        "actual_scope",
        "reopening_rule",
        "evidence_sha256",
    }
    assert all(required.issubset(branch) for branch in artifact["branches"])
