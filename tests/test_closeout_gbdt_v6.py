from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from closeout_gbdt_v6 import (
    FROZEN_V3_ACTUAL,
    build_v6_closeout_state,
    file_sha256,
    resolve_v6_closeout_inputs,
    validate_strict_json,
)


V7_HANDOFF_HYPOTHESES = [
    "원시 LDAPS/GFS 결측에 대한 deterministic fallback",
    "LDAPS–GFS 고-disagreement에서 외부예보 합의에 의한 source arbitration",
    "앞 두 구조가 통과한 경우에만 제한적으로 여는 bounded residual correction",
]


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


@pytest.fixture
def v6_fixture(tmp_path: Path) -> dict[str, Path]:
    root = tmp_path
    paths = {
        "root": root,
        "manifest": root / "configs/gbdt_v6_artifact_manifest.json",
        "phase0": root / "reports/analysis_runs/gbdt_v6_phase0_decision.json",
        "phase2": root / "reports/gbdt_v6_candidate_decisions.json",
        "phase3a": root / "reports/gbdt_v6_phase3a_decisions.json",
        "phase4a": root / "reports/gbdt_v6_phase4a_decisions.json",
        "plan": root / "docs/gbdt_weighted_ensemble_upgrade_plan_v6.md",
        "anchor_registry": root / "configs/gbdt_v6_anchor_registry.json",
        "registry": root / "reports/submissions/gbdt_v4_submission_registry.csv",
    }

    manifest = {
        "version": "gbdt_v6_artifact_manifest_v1",
        "phase0": {
            "decision": "reports/analysis_runs/gbdt_v6_phase0_decision.json"
        },
        "phase2": {"decision": "reports/gbdt_v6_candidate_decisions.json"},
        "phase3a": {"decision": "reports/gbdt_v6_phase3a_decisions.json"},
        "phase4a": {"decision": "reports/gbdt_v6_phase4a_decisions.json"},
    }
    phase0 = {
        "phase0_local_gate": "PASS",
        "phase0_submission_gate": "BLOCKED_PROVENANCE",
        "phase1_authorized": True,
    }
    phase2 = {"direct_promotion_count": 0, "phase3_authorized_count": 2}
    phase3a = {
        "conditional_only_count": 2,
        "family_transfer_confirmed_count": 0,
    }
    phase4a = {
        "strong_pass_count": 0,
        "phase5_status": "CLOSED_NO_DETECTABLE_REGIME",
        "submission_authorized": False,
    }

    _write_json(paths["manifest"], manifest)
    _write_json(paths["phase0"], phase0)
    _write_json(paths["phase2"], phase2)
    _write_json(paths["phase3a"], phase3a)
    _write_json(paths["phase4a"], phase4a)
    _write_json(paths["anchor_registry"], {"version": "fixture"})
    paths["plan"].parent.mkdir(parents=True, exist_ok=True)
    paths["plan"].write_text("# GBDT V6 plan\n", encoding="utf-8")
    paths["registry"].parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {
                "run_id": "gbdt_weighted_ensemble_v3",
                "actual_total_score": FROZEN_V3_ACTUAL["total"],
                "actual_one_minus_nmae": FROZEN_V3_ACTUAL["one_minus_nmae"],
                "actual_ficr": FROZEN_V3_ACTUAL["ficr"],
            }
        ]
    ).to_csv(paths["registry"], index=False)
    return paths


def test_build_v6_closeout_state_retains_v3(v6_fixture: dict[str, Path]) -> None:
    state = build_v6_closeout_state(
        root=v6_fixture["root"],
        manifest_path=v6_fixture["manifest"],
        registry_path=v6_fixture["registry"],
    )
    assert state["analysis_type"] == "gbdt_v6_core_closeout"
    assert state["run_id"] == "gbdt_v6_core_closeout"
    assert state["run_type"] == "analysis"
    assert state["core_status"] == "COMPLETE"
    assert state["promotion_decision"] == "RETAIN_V3"
    assert state["recommended_run_id"] == "gbdt_weighted_ensemble_v3"
    assert state["recommended_actual"] == FROZEN_V3_ACTUAL
    assert state["survivor_counts"] == {
        "phase2_direct": 0,
        "phase3a_conditional": 2,
        "phase4a_strong": 0,
    }
    assert state["phase5_status"] == "NOT_OPENED_BY_GATE"
    assert state["phase6_status"] == "BLOCKED_NO_SURVIVOR_AND_PROVENANCE"
    assert state["composition_status"] == "SKIPPED_NO_STRONG_EXTERNAL_REGIME"
    assert state["v6_prediction_status"] == "NOT_CREATED_BY_GATE"
    assert state["provenance_status"] == "BLOCKED_PROVENANCE"
    assert state["final_submission_path"] is None
    assert state["weight_path"] is None


def test_build_v6_closeout_state_records_all_input_hashes(
    v6_fixture: dict[str, Path],
) -> None:
    state = build_v6_closeout_state(
        v6_fixture["root"], v6_fixture["manifest"], v6_fixture["registry"]
    )

    expected_paths = {
        "manifest": "configs/gbdt_v6_artifact_manifest.json",
        "phase0": "reports/analysis_runs/gbdt_v6_phase0_decision.json",
        "phase2": "reports/gbdt_v6_candidate_decisions.json",
        "phase3a": "reports/gbdt_v6_phase3a_decisions.json",
        "phase4a": "reports/gbdt_v6_phase4a_decisions.json",
        "v6_plan": "docs/gbdt_weighted_ensemble_upgrade_plan_v6.md",
        "anchor_registry": "configs/gbdt_v6_anchor_registry.json",
        "submission_registry": "reports/submissions/gbdt_v4_submission_registry.csv",
    }
    assert {
        role: artifact["path"]
        for role, artifact in state["input_artifacts"].items()
    } == expected_paths
    for role, relative_path in expected_paths.items():
        assert state["input_artifacts"][role]["sha256"] == file_sha256(
            v6_fixture["root"] / relative_path
        )
    assert state["input_manifest_sha256"] == file_sha256(v6_fixture["manifest"])


def test_build_v6_closeout_state_limits_v7_handoff_to_approved_hypotheses(
    v6_fixture: dict[str, Path],
) -> None:
    state = build_v6_closeout_state(
        v6_fixture["root"], v6_fixture["manifest"], v6_fixture["registry"]
    )
    assert state["v7_handoff_hypotheses"] == V7_HANDOFF_HYPOTHESES


def test_closeout_rejects_strong_phase4a_branch(
    v6_fixture: dict[str, Path],
) -> None:
    path = v6_fixture["phase4a"]
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["strong_pass_count"] = 1
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="strong_pass_count"):
        build_v6_closeout_state(
            v6_fixture["root"], v6_fixture["manifest"], v6_fixture["registry"]
        )


@pytest.mark.parametrize(
    ("fixture_key", "field", "value"),
    [
        ("phase0", "phase0_local_gate", "FAIL"),
        ("phase0", "phase0_submission_gate", "OPEN"),
        ("phase0", "phase0_submission_gate", []),
        ("phase0", "phase1_authorized", False),
        ("phase2", "direct_promotion_count", 1),
        ("phase3a", "conditional_only_count", 1),
        ("phase3a", "family_transfer_confirmed_count", 1),
        ("phase4a", "phase5_status", "OPEN"),
        ("phase4a", "submission_authorized", True),
    ],
)
def test_closeout_rejects_phase_state_contradictions(
    v6_fixture: dict[str, Path], fixture_key: str, field: str, value: object
) -> None:
    path = v6_fixture[fixture_key]
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload[field] = value
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match=field):
        build_v6_closeout_state(
            v6_fixture["root"], v6_fixture["manifest"], v6_fixture["registry"]
        )


def test_closeout_rejects_v3_score_drift(v6_fixture: dict[str, Path]) -> None:
    registry = pd.read_csv(v6_fixture["registry"])
    registry.loc[
        registry["run_id"].eq("gbdt_weighted_ensemble_v3"), "actual_ficr"
    ] += 1e-6
    registry.to_csv(v6_fixture["registry"], index=False)
    with pytest.raises(ValueError, match="V3 actual"):
        build_v6_closeout_state(
            v6_fixture["root"], v6_fixture["manifest"], v6_fixture["registry"]
        )


def test_closeout_rejects_duplicate_v3_registry_rows(
    v6_fixture: dict[str, Path],
) -> None:
    registry = pd.read_csv(v6_fixture["registry"])
    pd.concat([registry, registry], ignore_index=True).to_csv(
        v6_fixture["registry"], index=False
    )

    with pytest.raises(ValueError, match="exactly one"):
        build_v6_closeout_state(
            v6_fixture["root"], v6_fixture["manifest"], v6_fixture["registry"]
        )


def test_validate_strict_json_rejects_non_finite(tmp_path: Path) -> None:
    path = tmp_path / "invalid.json"
    path.write_text('{"value": NaN}', encoding="utf-8")
    with pytest.raises(ValueError, match="strict JSON"):
        validate_strict_json(path)


def test_resolver_rejects_manifest_role_mismatch(
    v6_fixture: dict[str, Path],
) -> None:
    manifest = json.loads(v6_fixture["manifest"].read_text(encoding="utf-8"))
    manifest["phase4a"]["decision"] = "reports/gbdt_v6_phase3a_decisions.json"
    v6_fixture["manifest"].write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="phase4a"):
        resolve_v6_closeout_inputs(v6_fixture["root"], v6_fixture["manifest"])


def test_closeout_rejects_forbidden_final_artifact(
    v6_fixture: dict[str, Path],
) -> None:
    forbidden = v6_fixture["root"] / "configs/gbdt_v6_final_weights.json"
    forbidden.write_text("{}", encoding="utf-8")

    with pytest.raises(ValueError, match="forbidden final artifact"):
        build_v6_closeout_state(
            v6_fixture["root"], v6_fixture["manifest"], v6_fixture["registry"]
        )
