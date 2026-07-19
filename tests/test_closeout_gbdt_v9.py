from __future__ import annotations

import json
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import pandas as pd
import pytest

import closeout_gbdt_v9 as closeout
import confirm_gbdt_v9 as confirmer
from closeout_gbdt_v9 import (
    PROVENANCE_REQUIRED_FIELDS,
    audit_submission_provenance,
    authorize_final_refit,
    resolve_v9_terminal_state,
    write_v9_closeout,
)
from confirm_gbdt_v9 import FROZEN_CONFIRMATION_SEED, main as confirmation_main
from confirm_gbdt_v9 import run_confirmation
from gbdt_v9 import canonical_sha256, load_v9_contract


ROOT = Path(__file__).resolve().parents[1]
CONTRACT = load_v9_contract(ROOT / "configs/gbdt_v9_contract.json")
SHA = "a" * 64


def _selected_candidate(*, portfolio_status: str = "PROMOTE_V9_LGB_SLOT") -> dict:
    return {
        "selected_candidate_id": "C4",
        "selected_candidate_run_id": "v9_lgb_full_source",
        "selected_parent_id": "C4",
        "selected_parent_run_id": "v9_lgb_full_source",
        "candidate_policy": "FROZEN_SELECTED_PARENT_F1_F2_F3",
        "candidate_lineage_sha256": SHA,
        "portfolio_status": portfolio_status,
        "task7_evidence_sha256": "b" * 64,
    }


def _passing_perturbation(**overrides: object) -> dict:
    payload: dict[str, object] = {
        "seed": FROZEN_CONFIRMATION_SEED,
        "mode": "DETERMINISTIC_DAY_BLOCK_RESAMPLING",
        "selected_candidate_id": "C4",
        "selected_candidate_run_id": "v9_lgb_full_source",
        "candidate_policy": "FROZEN_SELECTED_PARENT_F1_F2_F3",
        "candidate_lineage_sha256": SHA,
        "evaluated_candidate_ids": ["C4"],
        "task7_evidence_sha256": "b" * 64,
        "portfolio_total_delta": 0.0,
        "ficr_delta": 0.0,
        "hard_cohort_deltas": {
            "g1_2023_12": 0.0,
            "g1_2024_01": 0.0,
            "g2_2023_12": 0.0,
            "g2_2024_01": 0.0,
            "g3_2023_11": 0.0,
            "g3_2024_01": 0.0,
        },
    }
    payload.update(overrides)
    payload["perturbation_evidence_sha256"] = canonical_sha256(payload)
    return payload


def _passing_provenance_inputs() -> tuple[dict, dict]:
    source_inventory = {
        "sources": [
            {
                "source_id": "gefs",
                "source_location": "s3://example/gefs",
                "collection_method": "aws s3 sync --no-sign-request",
                "collection_timestamp": "2026-07-19T00:00:00+00:00",
                "availability_issue_evidence": {
                    "path": "evidence/gefs_availability.json",
                    "sha256": SHA,
                },
                "license_terms_evidence": {
                    "url": "https://example.test/gefs-terms",
                    "captured_sha256": "b" * 64,
                },
            }
        ]
    }
    artifact_manifest = {
        "preprocessing_code": {
            "path": "features_gbdt_v9.py",
            "sha256": "c" * 64,
        },
        "environment_lock": {
            "path": "requirements.txt",
            "sha256": "d" * 64,
        },
        "raw_or_reconstructible_files": [
            {"path": "raw/gefs.grib2", "sha256": "e" * 64}
        ],
        "deterministic_test_feature_hash": "f" * 64,
    }
    return source_inventory, artifact_manifest


def _passing_closeout_evidence() -> dict:
    source_inventory, artifact_manifest = _passing_provenance_inputs()
    provenance = audit_submission_provenance(
        source_inventory, artifact_manifest, CONTRACT
    )
    return {
        "native_replay": {"status": "PASS"},
        "source_fusion": {"status": "PASS"},
        "f3_confirmation": {"status": "PASS"},
        "portfolio": {
            "status": "PROMOTE_V9_LGB_SLOT",
            "task7_evidence_sha256": "b" * 64,
        },
        "confirmation": run_confirmation(
            _selected_candidate(), _passing_perturbation(), CONTRACT
        ),
        "provenance": provenance,
    }


def test_confirmation_calls_only_the_frozen_selected_policy_with_frozen_seed() -> None:
    calls: list[tuple[dict, int]] = []

    def perturbation(selected_candidate: dict, *, seed: int) -> dict:
        calls.append((selected_candidate, seed))
        return _passing_perturbation(seed=seed)

    result = run_confirmation(_selected_candidate(), perturbation, CONTRACT)

    assert calls == [(_selected_candidate(), FROZEN_CONFIRMATION_SEED)]
    assert result["status"] == "PASS"
    assert result["selected_candidate_id"] == "C4"
    assert result["evaluated_candidate_ids"] == ["C4"]
    assert result["seed"] == 20260719
    assert result["outer_fit_count"] == 0
    assert result["deterministic_equivalent"] is True
    assert result["config_sha256"] == canonical_sha256(result)


@pytest.mark.parametrize(
    ("field", "value", "reason"),
    [
        ("portfolio_total_delta", -0.0002, "portfolio_total"),
        ("ficr_delta", -0.0004, "ficr"),
        (
            "hard_cohort_deltas",
            {
                "g1_2023_12": -0.001,
                "g1_2024_01": 0.0,
                "g2_2023_12": 0.0,
                "g2_2024_01": 0.0,
                "g3_2023_11": 0.0,
                "g3_2024_01": 0.0,
            },
            "worst_hard_cohort",
        ),
    ],
)
def test_confirmation_hold_thresholds_are_inclusive(
    field: str, value: object, reason: str
) -> None:
    result = run_confirmation(
        _selected_candidate(), _passing_perturbation(**{field: value}), CONTRACT
    )

    assert result["status"] == "HOLD"
    assert reason in result["hold_reasons"]


def test_confirmation_rejects_seed_or_policy_drift_and_does_not_run_closed_path() -> None:
    with pytest.raises(ValueError, match="seed"):
        run_confirmation(
            _selected_candidate(), _passing_perturbation(seed=42), CONTRACT
        )
    with pytest.raises(PermissionError, match="frozen|selected|policy"):
        run_confirmation(
            _selected_candidate(),
            _passing_perturbation(evaluated_candidate_ids=["C4", "C5"]),
            CONTRACT,
        )

    called = False

    def must_not_run(_selected_candidate: dict, *, seed: int) -> dict:
        nonlocal called
        called = True
        raise AssertionError(seed)

    result = run_confirmation(
        _selected_candidate(portfolio_status="CLOSED_NO_ENSEMBLE_GAIN"),
        must_not_run,
        CONTRACT,
    )
    assert called is False
    assert result["status"] == "NOT_RUN_UPSTREAM_CLOSED"
    assert result["outer_fit_count"] == 0


def test_confirmation_rejects_incomplete_cohorts_or_unbound_perturbation() -> None:
    incomplete = _passing_perturbation(
        hard_cohort_deltas={"g1_2023_12": 0.0}
    )
    with pytest.raises(ValueError, match="hard.cohort|cohort.*exact|incomplete"):
        run_confirmation(_selected_candidate(), incomplete, CONTRACT)

    unbound = _passing_perturbation(task7_evidence_sha256="d" * 64)
    with pytest.raises(PermissionError, match="Task 7|signed|bound"):
        run_confirmation(_selected_candidate(), unbound, CONTRACT)

    tampered = _passing_perturbation()
    tampered["portfolio_total_delta"] = 1.0
    with pytest.raises(ValueError, match="hash|content|evidence"):
        run_confirmation(_selected_candidate(), tampered, CONTRACT)


@pytest.mark.parametrize("missing_field", PROVENANCE_REQUIRED_FIELDS)
def test_missing_any_submission_provenance_field_holds(
    missing_field: str,
) -> None:
    source_inventory, artifact_manifest = _passing_provenance_inputs()
    if missing_field in source_inventory["sources"][0]:
        del source_inventory["sources"][0][missing_field]
    else:
        del artifact_manifest[missing_field]

    result = audit_submission_provenance(
        source_inventory, artifact_manifest, CONTRACT
    )

    assert result["status"] == "HOLD_PROVENANCE"
    assert missing_field in result["missing_fields"]
    assert result["config_sha256"] == canonical_sha256(result)


def test_complete_submission_provenance_passes_and_binds_every_evidence_class() -> None:
    source_inventory, artifact_manifest = _passing_provenance_inputs()

    result = audit_submission_provenance(
        source_inventory, artifact_manifest, CONTRACT
    )

    assert result["status"] == "PASS"
    assert result["missing_fields"] == []
    assert set(result["evidence_fields"]) == set(PROVENANCE_REQUIRED_FIELDS)
    assert result["source_count"] == 1


@pytest.mark.parametrize(
    ("mutation", "expected"),
    [
        ({"native_replay": {"status": "FAIL"}}, "CLOSED_NATIVE_REPLAY_FAILED"),
        ({"source_fusion": {"status": "FAIL"}}, "CLOSED_NO_SOURCE_FUSION_GAIN"),
        ({"f3_confirmation": {"status": "FAIL"}}, "CLOSED_NO_F3_CONFIRMATION"),
        (
            {"portfolio": {"status": "CLOSED_NO_ENSEMBLE_GAIN"}},
            "CLOSED_NO_ENSEMBLE_GAIN",
        ),
        ({"confirmation": {"status": "HOLD"}}, "CLOSED_NO_F3_CONFIRMATION"),
        ({"provenance": {"status": "HOLD_PROVENANCE"}}, "HOLD_PROVENANCE"),
    ],
)
def test_terminal_state_resolution_is_exact_and_precedence_ordered(
    mutation: dict, expected: str
) -> None:
    evidence = _passing_closeout_evidence()
    evidence.update(mutation)

    state = resolve_v9_terminal_state(evidence, CONTRACT)

    assert state == expected
    assert state in CONTRACT.closure_states
    assert state != "RETAIN_C0_TRAINING_SURFACE"


def test_retain_c0_is_nonterminal_and_does_not_stop_external_closeout() -> None:
    evidence = _passing_closeout_evidence()
    evidence["surface"] = {"status": "RETAIN_C0_TRAINING_SURFACE"}

    assert resolve_v9_terminal_state(evidence, CONTRACT) == "PROMOTE_V9_LGB_SLOT"


def test_terminal_declaration_cannot_conflict_or_contain_multiple_states() -> None:
    evidence = _passing_closeout_evidence()
    evidence["terminal_states"] = ["HOLD_PROVENANCE"]
    with pytest.raises(ValueError, match="terminal|conflict|differ"):
        resolve_v9_terminal_state(evidence, CONTRACT)

    evidence["terminal_states"] = [
        "HOLD_PROVENANCE",
        "PROMOTE_V9_LGB_SLOT",
    ]
    with pytest.raises(ValueError, match="multiple|one.*terminal|terminal"):
        resolve_v9_terminal_state(evidence, CONTRACT)


def test_only_promote_plus_provenance_pass_authorizes_refit_never_submission(
    tmp_path: Path,
) -> None:
    passing = _passing_closeout_evidence()
    before = set(tmp_path.rglob("*"))
    assert authorize_final_refit(passing) is True
    assert set(tmp_path.rglob("*")) == before

    for state in CONTRACT.closure_states:
        if state == "PROMOTE_V9_LGB_SLOT":
            continue
        blocked = deepcopy(passing)
        if state == "HOLD_PROVENANCE":
            blocked["provenance"] = {"status": "HOLD_PROVENANCE"}
        elif state == "CLOSED_NO_F3_CONFIRMATION":
            blocked["confirmation"] = {"status": "HOLD"}
        elif state == "CLOSED_NO_ENSEMBLE_GAIN":
            blocked["portfolio"] = {"status": state}
        elif state == "CLOSED_NO_SOURCE_FUSION_GAIN":
            blocked["source_fusion"] = {"status": "FAIL"}
        else:
            blocked["native_replay"] = {"status": "FAIL"}
        assert authorize_final_refit(blocked) is False
    assert not list(tmp_path.rglob("*_submit.csv"))


def test_final_refit_authorization_rejects_status_preserving_evidence_tamper() -> None:
    confirmation_tamper = _passing_closeout_evidence()
    confirmation_tamper["confirmation"]["portfolio_total_delta"] = 1.0
    assert authorize_final_refit(confirmation_tamper) is False

    provenance_tamper = _passing_closeout_evidence()
    provenance_tamper["provenance"]["missing_fields"] = [
        "license_terms_evidence"
    ]
    assert authorize_final_refit(provenance_tamper) is False


def test_closeout_writer_records_one_terminal_state_and_never_writes_submission(
    tmp_path: Path,
) -> None:
    evidence = _passing_closeout_evidence()
    output = tmp_path / "gbdt_v9_closeout.md"

    write_v9_closeout(evidence, output)

    text = output.read_text(encoding="utf-8")
    assert text.count("PROMOTE_V9_LGB_SLOT") == 1
    assert "Final refit authorized: YES" in text
    assert "Submission written: NO" in text
    assert not list(tmp_path.rglob("*_submit.csv"))
    with pytest.raises(ValueError, match="submission|submit|markdown"):
        write_v9_closeout(evidence, tmp_path / "unsafe_submit.csv")


def test_task10_cli_shapes_require_seed_and_report_dir_and_fail_closed_when_missing(
    tmp_path: Path,
) -> None:
    with pytest.raises(SystemExit):
        confirmation_main(["--report-dir", str(tmp_path)])

    command = [
        sys.executable,
        str(ROOT / "closeout_gbdt_v9.py"),
        "--report-dir",
        str(tmp_path / "reports/analysis_runs"),
        "--root",
        str(tmp_path),
    ]
    completed = subprocess.run(
        command, cwd=ROOT, text=True, capture_output=True, check=False
    )
    assert completed.returncode != 0
    assert not (tmp_path / "reports/analysis_runs/gbdt_v9_closeout.md").exists()
    assert not list(tmp_path.rglob("*_submit.csv"))


def test_confirmation_task10_cli_writes_content_bound_confirmation_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/gbdt_v9_contract.json").write_bytes(
        (ROOT / "configs/gbdt_v9_contract.json").read_bytes()
    )
    report_dir = tmp_path / "reports/analysis_runs"
    report_dir.mkdir(parents=True)
    selected = _selected_candidate()
    selected["task7_evidence_sha256"] = "b" * 64
    monkeypatch.setattr(
        confirmer,
        "load_signed_task7_evidence",
        lambda _report_dir, *, root: {
            "selected_candidate": selected,
            "rows": pd.DataFrame({"unused": [1]}),
            "decision": {"status": "PROMOTE_V9_LGB_SLOT"},
            "task7_evidence_sha256": "b" * 64,
        },
    )
    monkeypatch.setattr(
        confirmer,
        "deterministic_day_block_perturbation",
        lambda _evidence, *, seed, contract: _passing_perturbation(seed=seed),
    )

    assert (
        confirmation_main(
            [
                "--seed",
                "20260719",
                "--report-dir",
                str(report_dir),
                "--root",
                str(tmp_path),
            ]
        )
        == 0
    )

    output = report_dir / "gbdt_v9_confirmation.json"
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["status"] == "PASS"
    assert payload["task7_evidence_sha256"] == "b" * 64
    assert payload["config_sha256"] == canonical_sha256(payload)
    assert not list(tmp_path.rglob("*_submit.csv"))


def test_closeout_task10_cli_reads_bound_evidence_and_only_writes_markdown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/gbdt_v9_contract.json").write_bytes(
        (ROOT / "configs/gbdt_v9_contract.json").read_bytes()
    )
    report_dir = tmp_path / "reports/analysis_runs"
    report_dir.mkdir(parents=True)
    evidence = _passing_closeout_evidence()
    monkeypatch.setattr(
        closeout,
        "load_v9_closeout_evidence",
        lambda _report_dir, *, root: evidence,
    )

    assert (
        closeout.main(
            [
                "--report-dir",
                str(report_dir),
                "--root",
                str(tmp_path),
            ]
        )
        == 0
    )

    assert (report_dir / "gbdt_v9_closeout.md").is_file()
    assert not list(tmp_path.rglob("*_submit.csv"))


def test_closeout_cli_resolves_relative_report_dir_under_explicit_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/gbdt_v9_contract.json").write_bytes(
        (ROOT / "configs/gbdt_v9_contract.json").read_bytes()
    )
    evidence = _passing_closeout_evidence()
    monkeypatch.setattr(
        closeout,
        "load_v9_closeout_evidence",
        lambda _report_dir, *, root: evidence,
    )
    written: list[Path] = []
    monkeypatch.setattr(
        closeout,
        "write_v9_closeout",
        lambda _evidence, output_path: written.append(Path(output_path)),
    )

    assert (
        closeout.main(
            [
                "--report-dir",
                "reports/analysis_runs",
                "--root",
                str(tmp_path),
            ]
        )
        == 0
    )
    assert written == [tmp_path / "reports/analysis_runs/gbdt_v9_closeout.md"]
