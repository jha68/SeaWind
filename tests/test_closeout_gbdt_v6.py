from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

import closeout_gbdt_v6
from closeout_gbdt_v6 import (
    FROZEN_V3_ACTUAL,
    build_v6_closeout_report,
    build_v6_closeout_state,
    file_sha256,
    resolve_v6_closeout_inputs,
    update_v6_manifest,
    update_v6_plan_closeout,
    validate_strict_json,
    write_v6_closeout,
)
from report_results import analysis_report_path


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
    assert state["report_path"] == "reports/gbdt_v6_core_closeout_report_ko.md"
    assert state["report_ko_path"] == "reports/gbdt_v6_core_closeout_report_ko.md"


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


def test_write_v6_closeout_updates_manifest_without_prediction_duplicate(
    v6_fixture: dict[str, Path],
) -> None:
    input_manifest_sha256 = file_sha256(v6_fixture["manifest"])
    state = build_v6_closeout_state(
        v6_fixture["root"], v6_fixture["manifest"], v6_fixture["registry"]
    )

    outputs = write_v6_closeout(
        root=v6_fixture["root"],
        state=state,
        manifest_path=v6_fixture["manifest"],
        plan_path=v6_fixture["plan"],
    )

    assert outputs == {
        "analysis": v6_fixture["root"]
        / "reports/analysis_runs/gbdt_v6_core_closeout.json",
        "report": v6_fixture["root"] / "reports/gbdt_v6_core_closeout_report_ko.md",
    }
    payload = validate_strict_json(outputs["analysis"])
    assert payload["input_manifest_sha256"] == input_manifest_sha256
    assert payload["final_submission_path"] is None
    assert payload["weight_path"] is None
    assert not (
        v6_fixture["root"] / "reports/runs/gbdt_v6_core_closeout.json"
    ).exists()

    manifest = validate_strict_json(v6_fixture["manifest"])
    assert manifest["closeout"] == {
        "analysis": "reports/analysis_runs/gbdt_v6_core_closeout.json",
        "analysis_sha256": file_sha256(outputs["analysis"]),
        "report": "reports/gbdt_v6_core_closeout_report_ko.md",
        "report_sha256": file_sha256(outputs["report"]),
        "prediction": None,
        "final_submission": None,
        "final_weights": None,
    }

    report = outputs["report"].read_text(encoding="utf-8")
    assert "| Phase | 질문 | 종료 상태 | 생존 수 | 해석 |" in report
    assert (
        "| 0 | 외부데이터 local/submission 적격성 | "
        "COMPLETE/BLOCKED_PROVENANCE | - |" in report
    )
    assert "| 2 | direct model promotion | CLOSED | 0 |" in report
    assert "| 3A | conditional family candidates | COMPLETE | 2 |" in report
    assert "| 4A | detectable correction regime | CLOSED | 0 |" in report
    assert "| 5 | forward-nested composition | NOT_OPENED_BY_GATE | - |" in report
    assert (
        "| 6 | information submission | "
        "BLOCKED_NO_SURVIVOR_AND_PROVENANCE | - |" in report
    )

    plan = v6_fixture["plan"].read_text(encoding="utf-8")
    assert plan.count("<!-- GBDT_V6_CORE_CLOSEOUT_START -->") == 1
    assert plan.count("<!-- GBDT_V6_CORE_CLOSEOUT_END -->") == 1
    assert "Core status: `COMPLETE / RETAIN_V3`" in plan


def test_write_v6_closeout_analysis_is_dashboard_canonical_and_hash_stable(
    v6_fixture: dict[str, Path],
) -> None:
    state = build_v6_closeout_state(
        v6_fixture["root"], v6_fixture["manifest"], v6_fixture["registry"]
    )
    outputs = write_v6_closeout(
        v6_fixture["root"], state, v6_fixture["manifest"], v6_fixture["plan"]
    )

    analysis_bytes = outputs["analysis"].read_bytes()
    assert not analysis_bytes.endswith(b"\n")

    dashboard_payload = json.loads(analysis_bytes)
    dashboard_payload.setdefault("run_type", "analysis")
    ko_path = analysis_report_path(dashboard_payload)
    assert ko_path == Path("reports/gbdt_v6_core_closeout_report_ko.md")
    dashboard_payload["report_path"] = str(ko_path)
    dashboard_payload["report_ko_path"] = str(ko_path)
    normalized_bytes = json.dumps(
        dashboard_payload,
        ensure_ascii=False,
        indent=2,
        allow_nan=False,
    ).encode("utf-8")

    assert analysis_bytes == normalized_bytes
    manifest = validate_strict_json(v6_fixture["manifest"])
    assert manifest["closeout"]["analysis_sha256"] == hashlib.sha256(
        normalized_bytes
    ).hexdigest()


def test_write_v6_closeout_replaces_plan_block_on_second_run(
    v6_fixture: dict[str, Path],
) -> None:
    first_state = build_v6_closeout_state(
        v6_fixture["root"], v6_fixture["manifest"], v6_fixture["registry"]
    )
    write_v6_closeout(
        v6_fixture["root"],
        first_state,
        v6_fixture["manifest"],
        v6_fixture["plan"],
    )
    manifest_sha256_before_second_run = file_sha256(v6_fixture["manifest"])

    second_state = build_v6_closeout_state(
        v6_fixture["root"], v6_fixture["manifest"], v6_fixture["registry"]
    )
    outputs = write_v6_closeout(
        v6_fixture["root"],
        second_state,
        v6_fixture["manifest"],
        v6_fixture["plan"],
    )

    plan = v6_fixture["plan"].read_text(encoding="utf-8")
    assert plan.count("<!-- GBDT_V6_CORE_CLOSEOUT_START -->") == 1
    assert plan.count("<!-- GBDT_V6_CORE_CLOSEOUT_END -->") == 1
    assert plan.count("## Core closeout") == 1
    payload = validate_strict_json(outputs["analysis"])
    assert (
        payload["input_manifest_sha256"]
        == manifest_sha256_before_second_run
    )


def test_write_v6_closeout_rechecks_forbidden_final_artifacts_before_writing(
    v6_fixture: dict[str, Path],
) -> None:
    state = build_v6_closeout_state(
        v6_fixture["root"], v6_fixture["manifest"], v6_fixture["registry"]
    )
    forbidden = v6_fixture["root"] / "configs/gbdt_v6_final_weights.json"
    forbidden.write_text("{}", encoding="utf-8")
    original_manifest = v6_fixture["manifest"].read_bytes()
    original_plan = v6_fixture["plan"].read_bytes()

    with pytest.raises(ValueError, match="forbidden final artifact"):
        write_v6_closeout(
            v6_fixture["root"],
            state,
            v6_fixture["manifest"],
            v6_fixture["plan"],
        )

    assert not (
        v6_fixture["root"]
        / "reports/analysis_runs/gbdt_v6_core_closeout.json"
    ).exists()
    assert not (
        v6_fixture["root"] / "reports/gbdt_v6_core_closeout_report_ko.md"
    ).exists()
    assert v6_fixture["manifest"].read_bytes() == original_manifest
    assert v6_fixture["plan"].read_bytes() == original_plan


def test_write_v6_closeout_rejects_non_finite_state_before_writing(
    v6_fixture: dict[str, Path],
) -> None:
    state = build_v6_closeout_state(
        v6_fixture["root"], v6_fixture["manifest"], v6_fixture["registry"]
    )
    state["non_finite_test_value"] = math.nan
    original_manifest = v6_fixture["manifest"].read_bytes()
    original_plan = v6_fixture["plan"].read_bytes()

    with pytest.raises(ValueError, match="Out of range float values"):
        write_v6_closeout(
            v6_fixture["root"],
            state,
            v6_fixture["manifest"],
            v6_fixture["plan"],
        )

    assert not (
        v6_fixture["root"]
        / "reports/analysis_runs/gbdt_v6_core_closeout.json"
    ).exists()
    assert not (
        v6_fixture["root"] / "reports/gbdt_v6_core_closeout_report_ko.md"
    ).exists()
    assert v6_fixture["manifest"].read_bytes() == original_manifest
    assert v6_fixture["plan"].read_bytes() == original_plan


@pytest.mark.parametrize(
    ("field_path", "mutated_value"),
    [
        (("run_id",), "mutated_run"),
        (("run_type",), "prediction"),
        (("analysis_type",), "mutated_analysis"),
        (("core_status",), "OPEN"),
        (("promotion_decision",), "PROMOTE_V6"),
        (("recommended_run_id",), "gbdt_weighted_ensemble_v6"),
        (("recommended_actual", "total"), 0.0),
        (("recommended_actual", "one_minus_nmae"), 0.0),
        (("recommended_actual", "ficr"), 0.0),
        (("survivor_counts", "phase2_direct"), 1),
        (("survivor_counts", "phase3a_conditional"), 1),
        (("survivor_counts", "phase4a_strong"), 1),
        (("provenance_status",), "COMPLETE"),
        (("submission_authorized",), True),
        (("phase5_status",), "OPEN"),
        (("phase6_status",), "AUTHORIZED"),
        (("composition_status",), "CREATED"),
        (("v6_prediction_status",), "CREATED"),
        (("final_submission_path",), "open/v6.csv"),
        (("weight_path",), "configs/v6.json"),
        (("report_path",), "reports/wrong.md"),
        (("report_ko_path",), "reports/wrong.md"),
        (("v7_handoff_hypotheses",), ["unapproved hypothesis"]),
    ],
    ids=lambda value: ".".join(value) if isinstance(value, tuple) else None,
)
def test_closeout_render_and_writer_reject_every_frozen_state_mutation(
    v6_fixture: dict[str, Path],
    field_path: tuple[str, ...],
    mutated_value: object,
) -> None:
    state = copy.deepcopy(
        build_v6_closeout_state(
            v6_fixture["root"], v6_fixture["manifest"], v6_fixture["registry"]
        )
    )
    target: dict[str, object] = state
    for part in field_path[:-1]:
        nested = target[part]
        assert isinstance(nested, dict)
        target = nested
    target[field_path[-1]] = mutated_value

    with pytest.raises(ValueError, match=field_path[-1]):
        build_v6_closeout_report(state)
    with pytest.raises(ValueError, match=field_path[-1]):
        write_v6_closeout(
            v6_fixture["root"],
            state,
            v6_fixture["manifest"],
            v6_fixture["plan"],
        )

    assert not (
        v6_fixture["root"]
        / "reports/analysis_runs/gbdt_v6_core_closeout.json"
    ).exists()
    assert not (
        v6_fixture["root"] / "reports/gbdt_v6_core_closeout_report_ko.md"
    ).exists()


@pytest.mark.parametrize(
    ("fixture_key", "error_pattern"),
    [
        ("manifest", "manifest"),
        ("phase0", "phase0"),
        ("phase2", "phase2"),
        ("phase3a", "phase3a"),
        ("phase4a", "phase4a"),
        ("plan", "plan"),
        ("anchor_registry", "anchor_registry"),
        ("registry", "submission_registry"),
    ],
)
def test_writer_revalidates_every_recorded_source_before_rendering(
    v6_fixture: dict[str, Path],
    fixture_key: str,
    error_pattern: str,
) -> None:
    state = build_v6_closeout_state(
        v6_fixture["root"], v6_fixture["manifest"], v6_fixture["registry"]
    )
    source_path = v6_fixture[fixture_key]
    source_path.write_bytes(source_path.read_bytes() + b" ")

    with pytest.raises(ValueError, match=error_pattern):
        write_v6_closeout(
            v6_fixture["root"],
            state,
            v6_fixture["manifest"],
            v6_fixture["plan"],
        )

    assert not (
        v6_fixture["root"]
        / "reports/analysis_runs/gbdt_v6_core_closeout.json"
    ).exists()
    assert not (
        v6_fixture["root"] / "reports/gbdt_v6_core_closeout_report_ko.md"
    ).exists()


@pytest.mark.parametrize(
    "role",
    [
        "manifest",
        "phase0",
        "phase2",
        "phase3a",
        "phase4a",
        "v6_plan",
        "anchor_registry",
        "submission_registry",
    ],
)
def test_writer_rejects_mutated_derived_input_hashes(
    v6_fixture: dict[str, Path], role: str
) -> None:
    state = build_v6_closeout_state(
        v6_fixture["root"], v6_fixture["manifest"], v6_fixture["registry"]
    )
    state["input_artifacts"][role]["sha256"] = "0" * 64

    with pytest.raises(ValueError, match=role):
        write_v6_closeout(
            v6_fixture["root"],
            state,
            v6_fixture["manifest"],
            v6_fixture["plan"],
        )


@pytest.mark.parametrize("fail_on_replace", [2, 3, 4])
@pytest.mark.parametrize("preexisting_outputs", [False, True])
def test_write_v6_closeout_rolls_back_every_destination_on_commit_failure(
    v6_fixture: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
    fail_on_replace: int,
    preexisting_outputs: bool,
) -> None:
    state = build_v6_closeout_state(
        v6_fixture["root"], v6_fixture["manifest"], v6_fixture["registry"]
    )
    destinations = [
        v6_fixture["root"]
        / "reports/analysis_runs/gbdt_v6_core_closeout.json",
        v6_fixture["root"] / "reports/gbdt_v6_core_closeout_report_ko.md",
        v6_fixture["manifest"],
        v6_fixture["plan"],
    ]
    if preexisting_outputs:
        destinations[0].write_bytes(b"preexisting analysis\n")
        destinations[1].write_bytes(b"preexisting report\n")
    before = {
        path: path.read_bytes() if path.exists() else None for path in destinations
    }

    replace_calls = 0

    def injected_replace(source: Path, destination: Path) -> None:
        nonlocal replace_calls
        replace_calls += 1
        if replace_calls == fail_on_replace:
            raise OSError("injected closeout commit failure")
        os.replace(source, destination)

    monkeypatch.setattr(
        closeout_gbdt_v6,
        "_replace_staged_file",
        injected_replace,
        raising=False,
    )

    with pytest.raises(OSError, match="injected closeout commit failure"):
        write_v6_closeout(
            v6_fixture["root"],
            state,
            v6_fixture["manifest"],
            v6_fixture["plan"],
        )

    assert replace_calls >= fail_on_replace
    for path, original_bytes in before.items():
        if original_bytes is None:
            assert not path.exists()
        else:
            assert path.read_bytes() == original_bytes


@pytest.mark.parametrize("failure_stage", ["write", "flush", "fsync"])
def test_write_v6_closeout_cleans_every_temp_on_staging_failure(
    v6_fixture: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
    failure_stage: str,
) -> None:
    state = build_v6_closeout_state(
        v6_fixture["root"], v6_fixture["manifest"], v6_fixture["registry"]
    )
    destinations = [
        v6_fixture["root"]
        / "reports/analysis_runs/gbdt_v6_core_closeout.json",
        v6_fixture["root"] / "reports/gbdt_v6_core_closeout_report_ko.md",
        v6_fixture["manifest"],
        v6_fixture["plan"],
    ]
    destinations[0].write_bytes(b"preexisting analysis\n")
    destinations[1].write_bytes(b"preexisting report\n")
    before = {path: path.read_bytes() for path in destinations}

    real_named_temporary_file = closeout_gbdt_v6.tempfile.NamedTemporaryFile
    stage_calls = 0

    class FaultInjectedTemporaryFile:
        def __init__(self, handle: object, inject_failure: bool) -> None:
            self.handle = handle
            self.inject_failure = inject_failure

        @property
        def name(self) -> str:
            return self.handle.name

        def __enter__(self) -> "FaultInjectedTemporaryFile":
            self.handle.__enter__()
            return self

        def __exit__(self, *args: object) -> object:
            return self.handle.__exit__(*args)

        def write(self, text: str) -> int:
            if self.inject_failure and failure_stage == "write":
                raise OSError("injected closeout staging write failure")
            return self.handle.write(text)

        def flush(self) -> None:
            if self.inject_failure and failure_stage == "flush":
                raise OSError("injected closeout staging flush failure")
            self.handle.flush()

        def fileno(self) -> int:
            return self.handle.fileno()

    def injected_named_temporary_file(*args: object, **kwargs: object) -> object:
        nonlocal stage_calls
        stage_calls += 1
        return FaultInjectedTemporaryFile(
            real_named_temporary_file(*args, **kwargs),
            inject_failure=stage_calls == 3,
        )

    monkeypatch.setattr(
        closeout_gbdt_v6.tempfile,
        "NamedTemporaryFile",
        injected_named_temporary_file,
    )
    if failure_stage == "fsync":
        real_fsync = closeout_gbdt_v6.os.fsync
        fsync_calls = 0

        def injected_fsync(descriptor: int) -> None:
            nonlocal fsync_calls
            fsync_calls += 1
            if fsync_calls == 3:
                raise OSError("injected closeout staging fsync failure")
            real_fsync(descriptor)

        monkeypatch.setattr(closeout_gbdt_v6.os, "fsync", injected_fsync)

    with pytest.raises(
        OSError, match=f"injected closeout staging {failure_stage} failure"
    ):
        write_v6_closeout(
            v6_fixture["root"],
            state,
            v6_fixture["manifest"],
            v6_fixture["plan"],
        )

    assert stage_calls == 3
    assert not list(v6_fixture["root"].rglob("*.tmp"))
    assert not list(v6_fixture["root"].rglob("*.bak"))
    assert {path: path.read_bytes() for path in destinations} == before


def test_closeout_cli_prints_one_line_summary_with_relative_output_paths(
    v6_fixture: dict[str, Path],
) -> None:
    script_path = Path(__file__).resolve().parents[1] / "closeout_gbdt_v6.py"

    completed = subprocess.run(
        [
            sys.executable,
            str(script_path),
            "--manifest",
            "configs/gbdt_v6_artifact_manifest.json",
            "--registry",
            "reports/submissions/gbdt_v4_submission_registry.csv",
            "--plan",
            "docs/gbdt_weighted_ensemble_upgrade_plan_v6.md",
        ],
        cwd=v6_fixture["root"],
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
    stdout_lines = completed.stdout.splitlines()
    assert len(stdout_lines) == 1
    summary = json.loads(stdout_lines[0])
    assert summary == {
        "core_status": "COMPLETE",
        "promotion_decision": "RETAIN_V3",
        "analysis_path": "reports/analysis_runs/gbdt_v6_core_closeout.json",
        "report_path": "reports/gbdt_v6_core_closeout_report_ko.md",
    }
    assert completed.stderr == ""


def test_update_v6_manifest_preserves_existing_sections_and_records_hashes(
    v6_fixture: dict[str, Path],
) -> None:
    analysis_path = (
        v6_fixture["root"]
        / "reports/analysis_runs/gbdt_v6_core_closeout.json"
    )
    report_path = (
        v6_fixture["root"] / "reports/gbdt_v6_core_closeout_report_ko.md"
    )
    analysis_path.write_text('{"core_status":"COMPLETE"}\n', encoding="utf-8")
    report_path.write_text("# 종료 보고서\n", encoding="utf-8")

    update_v6_manifest(v6_fixture["manifest"], analysis_path, report_path)

    manifest = validate_strict_json(v6_fixture["manifest"])
    assert "phase0" in manifest
    assert manifest["closeout"] == {
        "analysis": "reports/analysis_runs/gbdt_v6_core_closeout.json",
        "analysis_sha256": file_sha256(analysis_path),
        "report": "reports/gbdt_v6_core_closeout_report_ko.md",
        "report_sha256": file_sha256(report_path),
        "prediction": None,
        "final_submission": None,
        "final_weights": None,
    }


def test_update_v6_plan_closeout_is_byte_idempotent(
    v6_fixture: dict[str, Path],
) -> None:
    state = build_v6_closeout_state(
        v6_fixture["root"], v6_fixture["manifest"], v6_fixture["registry"]
    )

    update_v6_plan_closeout(v6_fixture["plan"], state)
    first = v6_fixture["plan"].read_bytes()
    update_v6_plan_closeout(v6_fixture["plan"], state)

    assert v6_fixture["plan"].read_bytes() == first
    plan = first.decode("utf-8")
    assert plan.count("<!-- GBDT_V6_CORE_CLOSEOUT_START -->") == 1
    assert plan.count("<!-- GBDT_V6_CORE_CLOSEOUT_END -->") == 1


def test_update_v6_plan_closeout_preserves_marker_absent_trailing_bytes(
    v6_fixture: dict[str, Path],
) -> None:
    original = (
        b"# GBDT V6 plan  \n"
        b"\n"
        b"Keep this Markdown hard break.  \n"
        b"Keep trailing spaces here too.   \n"
        b"\n\n"
    )
    v6_fixture["plan"].write_bytes(original)
    state = build_v6_closeout_state(
        v6_fixture["root"], v6_fixture["manifest"], v6_fixture["registry"]
    )

    update_v6_plan_closeout(v6_fixture["plan"], state)
    first = v6_fixture["plan"].read_bytes()
    marker_index = first.index(b"<!-- GBDT_V6_CORE_CLOSEOUT_START -->")

    assert first[:marker_index] == original
    update_v6_plan_closeout(v6_fixture["plan"], state)
    assert v6_fixture["plan"].read_bytes() == first


def test_update_v6_plan_closeout_preserves_crlf_when_marker_is_absent(
    v6_fixture: dict[str, Path],
) -> None:
    original = (
        b"# GBDT V6 plan\r\n"
        b"\r\n"
        b"Keep this unrelated line.  \r\n"
        b"Keep these trailing bytes:\t  "
    )
    v6_fixture["plan"].write_bytes(original)
    state = build_v6_closeout_state(
        v6_fixture["root"], v6_fixture["manifest"], v6_fixture["registry"]
    )

    update_v6_plan_closeout(v6_fixture["plan"], state)
    first = v6_fixture["plan"].read_bytes()
    marker_index = first.index(b"<!-- GBDT_V6_CORE_CLOSEOUT_START -->")
    inserted = first[marker_index:]

    assert first[:marker_index] == original + b"\r\n\r\n"
    assert b"\n" not in inserted.replace(b"\r\n", b"")
    update_v6_plan_closeout(v6_fixture["plan"], state)
    assert v6_fixture["plan"].read_bytes() == first


def test_update_v6_plan_closeout_preserves_mixed_bytes_when_replacing_marker(
    v6_fixture: dict[str, Path],
) -> None:
    prefix = b"# GBDT V6 plan\r\nUnrelated CRLF prefix.  \r\n"
    old_block = (
        b"<!-- GBDT_V6_CORE_CLOSEOUT_START -->\n"
        b"stale closeout block\n"
        b"<!-- GBDT_V6_CORE_CLOSEOUT_END -->"
    )
    suffix = b"\nUnrelated LF suffix.  \nCRLF tail.\r\nTrailing bytes:\t  "
    v6_fixture["plan"].write_bytes(prefix + old_block + suffix)
    state = build_v6_closeout_state(
        v6_fixture["root"], v6_fixture["manifest"], v6_fixture["registry"]
    )

    update_v6_plan_closeout(v6_fixture["plan"], state)
    first = v6_fixture["plan"].read_bytes()
    marker_start = first.index(b"<!-- GBDT_V6_CORE_CLOSEOUT_START -->")
    marker_end = first.index(b"<!-- GBDT_V6_CORE_CLOSEOUT_END -->")
    marker_end += len(b"<!-- GBDT_V6_CORE_CLOSEOUT_END -->")
    replacement = first[marker_start:marker_end]

    assert first[:marker_start] == prefix
    assert first[marker_end:] == suffix
    assert b"stale closeout block" not in replacement
    assert b"\n" not in replacement.replace(b"\r\n", b"")
    update_v6_plan_closeout(v6_fixture["plan"], state)
    assert v6_fixture["plan"].read_bytes() == first
