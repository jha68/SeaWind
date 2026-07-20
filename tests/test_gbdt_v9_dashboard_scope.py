from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import subprocess

import pandas as pd
import pytest

import compose_gbdt_v9 as composer
import evaluate_gbdt_v9 as evaluator
import report_results
from gbdt_v9 import canonical_sha256
from train_gbdt_backbone_v3 import file_sha256


ROOT = Path(__file__).resolve().parents[1]
_C2_SELECTED_IDENTITY = {
    "selected_candidate_id": "C2",
    "selected_candidate_run_id": "v9_lgb_kma_compact",
    "selected_parent_id": "C0",
    "selected_parent_run_id": "v9_lgb_native_replay",
    "candidate_policy": "frozen-test-policy",
    "candidate_lineage_sha256": "1" * 64,
}


def _c2_task7_selected(portfolio_status: str) -> dict:
    return {
        **_C2_SELECTED_IDENTITY,
        "portfolio_status": portfolio_status,
        "task7_evidence_sha256": "2" * 64,
    }


def _configure_dashboard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    reports = tmp_path / "reports"
    runs = reports / "runs"
    analysis = reports / "analysis_runs"
    configs = tmp_path / "configs"
    runs.mkdir(parents=True)
    analysis.mkdir(parents=True)
    configs.mkdir(parents=True)
    monkeypatch.setattr(report_results, "REPORT_DIR", reports)
    monkeypatch.setattr(report_results, "RUN_DIR", runs)
    monkeypatch.setattr(report_results, "ANALYSIS_RUN_DIR", analysis)
    monkeypatch.setattr(report_results, "CONFIG_DIR", configs)
    monkeypatch.setattr(
        report_results, "MANIFEST_PATH", reports / "results_manifest.json"
    )
    monkeypatch.setattr(report_results, "DASHBOARD_PATH", reports / "dashboard.html")
    return analysis


def _configure_secure_dashboard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, dict[Path, bytes]]:
    analysis = _configure_dashboard(tmp_path, monkeypatch)
    for name in (
        "gbdt_v9_contract.json",
        "gbdt_v9_candidate_catalog.json",
        "gbdt_v9_final_feature_schema.json",
    ):
        (tmp_path / "configs" / name).write_bytes(
            (ROOT / "configs" / name).read_bytes()
        )
    tracked: dict[Path, bytes] = {}
    monkeypatch.setattr(
        report_results,
        "_v9_is_git_indexed",
        lambda path: Path(path).resolve() in tracked,
        raising=False,
    )
    monkeypatch.setattr(
        report_results,
        "_v9_matches_committed_content",
        lambda path: (
            Path(path).resolve() in tracked
            and Path(path).read_bytes() == tracked[Path(path).resolve()]
        ),
        raising=False,
    )
    return analysis, tracked


def _track(tracked: dict[Path, bytes], *paths: Path) -> None:
    tracked.update({path.resolve(): path.read_bytes() for path in paths})


def test_v9_committed_content_check_rejects_unstaged_and_staged_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repository = tmp_path / "repo"
    repository.mkdir()
    source = repository / "gbdt_v9_surface_decision.json"
    source.write_bytes(b'{"status":"committed"}\n')
    subprocess.run(["git", "init", "-q"], cwd=repository, check=True)
    subprocess.run(["git", "add", source.name], cwd=repository, check=True)
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=V9 Test",
            "-c",
            "user.email=v9@example.invalid",
            "commit",
            "-qm",
            "fixture",
        ],
        cwd=repository,
        check=True,
    )
    monkeypatch.setattr(report_results, "__file__", str(repository / "report_results.py"))

    assert report_results._v9_matches_committed_content(source) is True
    source.write_bytes(b'{"status":"unstaged"}\n')
    assert report_results._v9_matches_committed_content(source) is False
    subprocess.run(["git", "add", source.name], cwd=repository, check=True)
    assert report_results._v9_is_git_indexed(source) is True
    assert report_results._v9_matches_committed_content(source) is False


def _write_signed_json(path: Path, payload: dict) -> dict:
    signed = dict(payload)
    signed["config_sha256"] = canonical_sha256(signed)
    _write_json(path, signed)
    return signed


def _production_surface(analysis: Path, *, replay_status: str = "PASS") -> Path:
    contract = json.loads((ROOT / "configs/gbdt_v9_contract.json").read_text())
    return_path = analysis / "gbdt_v9_surface_decision.json"
    if replay_status == "FAIL":
        _write_signed_json(
            return_path,
            {
                "version": "gbdt_v9_surface_decision_v1",
                "fold_schema": contract["fold_schema"],
                "status": "CLOSED_NATIVE_REPLAY_FAILED",
                "selected_candidate_id": None,
                "selected_run_id": None,
                "replay": {"status": "FAIL"},
                "contract_sha256": contract["config_sha256"],
            },
        )
        return return_path
    _write_signed_json(
        return_path,
        {
            "version": "gbdt_v9_surface_decision_v1",
            "fold_schema": contract["fold_schema"],
            "status": "RETAIN_C0_TRAINING_SURFACE",
            "selected_candidate_id": "C0",
            "selected_run_id": "v9_lgb_native_replay",
            "selection_partition": "F1",
            "metric_combination": "POOLED_CANONICAL_ROWS",
            "metrics": {"C0": {}, "C1": {}},
            "deltas": {},
            "target_deltas": {},
            "prediction_volume_ratio": 1.0,
            "gates": {},
            "surface_gate": contract["surface_gate"],
            "replay": {"status": "PASS"},
            "artifact_evidence": {"status": "PASS"},
            "contract_sha256": contract["config_sha256"],
        },
    )
    return return_path


def _production_confirmation(
    analysis: Path,
    *,
    status: str = "PASS",
    outer_fit_count: int = 3,
    overrides: dict | None = None,
) -> Path:
    contract = json.loads((ROOT / "configs/gbdt_v9_contract.json").read_text())
    path = analysis / "gbdt_v9_confirmation.json"
    not_run = status == "NOT_RUN_UPSTREAM_CLOSED"
    payload = {
        "version": "gbdt_v9_confirmation_v1",
        "status": status,
        "seed": 20260719,
        "mode": "NOT_RUN" if not_run else "nested_confirmation",
        "deterministic_equivalent": False,
        "outer_fit_count": outer_fit_count,
        "selected_candidate_id": "C2",
        "selected_candidate_run_id": "v9_lgb_kma_compact",
        "candidate_policy": "frozen-test-policy",
        "candidate_lineage_sha256": "1" * 64,
        "selected_parent_id": "C0",
        "selected_parent_run_id": "v9_lgb_native_replay",
        "evaluated_candidate_ids": [] if not_run else ["C2"],
        "portfolio_total_delta": None if not_run else 0.001,
        "ficr_delta": None if not_run else 0.001,
        "hard_cohort_deltas": {},
        "worst_hard_cohort_delta": None if not_run else 0.0,
        "hold_reasons": ["upstream_portfolio_closed"] if not_run else [],
        "confirmation_hold": contract["confirmation_hold"],
        "contract_sha256": contract["config_sha256"],
        "task7_evidence_sha256": "2" * 64,
        "perturbation_evidence_sha256": None,
        "perturbation": None if not_run else {},
    }
    payload.update(overrides or {})
    _write_signed_json(
        path,
        payload,
    )
    return path


def _production_budget(
    analysis: Path,
    *,
    confirmation_sha256: str | None,
    confirmation_outer_fits: int,
    confirmation_run: bool,
) -> Path:
    contract = json.loads((ROOT / "configs/gbdt_v9_contract.json").read_text())
    catalog = json.loads(
        (ROOT / "configs/gbdt_v9_candidate_catalog.json").read_text()
    )
    run_ids = ["v9_confirmation_seed_20260719"] if confirmation_run else []
    audit_path = analysis / "gbdt_v9_execution_audit.json"
    _write_signed_json(
        audit_path,
        {
            "version": "gbdt_v9_execution_audit_v1",
            "scope": "TASK10_ALL_EXECUTION_ATTEMPTS",
            "count_semantics": "COMPLETED_FIT_LOWER_BOUND",
            "contract_sha256": contract["config_sha256"],
            "partial_attempts_excluded": True,
            "retained_completed_fits": {
                "generation_outer_fits": confirmation_outer_fits,
                "mos_auxiliary_prepromotion_fits": 0,
            },
            "discarded_completed_fit_lower_bounds": {
                "generation_outer_fits": 73 - confirmation_outer_fits,
                "mos_auxiliary_prepromotion_fits": 13,
            },
            "actual_execution_lower_bounds": {
                "generation_outer_fits": 73,
                "mos_auxiliary_prepromotion_fits": 13,
            },
            "evidence_basis": [
                "completed generation fits counted from Task 10 execution logs",
                "completed MOS fits counted from invalidated C6 attempts",
            ],
        },
    )
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    path = analysis / "gbdt_v9_budget_reconciliation.json"
    _write_signed_json(
        path,
        {
            "version": "gbdt_v9_budget_reconciliation_v2",
            "status": "FAIL_EXECUTION_BUDGET_OVERRUN",
            "contract_sha256": contract["config_sha256"],
            "catalog_sha256": catalog["config_sha256"],
            "execution_audit": {
                "path": "reports/analysis_runs/gbdt_v9_execution_audit.json",
                "sha256": file_sha256(audit_path),
                "size_bytes": audit_path.stat().st_size,
                "config_sha256": audit["config_sha256"],
            },
            "retained_reproducibility": {
                "artifact_runs": {
                    "executed": len(run_ids),
                    "maximum": 8,
                    "run_ids": run_ids,
                },
                "generation_outer_fits": {
                    "executed": confirmation_outer_fits,
                    "maximum": 72,
                    "artifact_signatures": [],
                    "ablation_outer_fits": 0,
                    "ablation_sha256": None,
                    "confirmation_outer_fits": confirmation_outer_fits,
                },
                "mos_auxiliary_prepromotion_fits": {
                    "executed": 0,
                    "maximum": 12,
                    "ledger_sha256": None,
                    "reservation_ids": [],
                },
                "catboost_fits": 0,
                "xgboost_fits": 0,
            },
            "actual_execution_lower_bounds": {
                "count_semantics": "COMPLETED_FIT_LOWER_BOUND",
                "partial_attempts_excluded": True,
                "generation_outer_fits": {
                    "executed_lower_bound": 73,
                    "maximum": 72,
                    "retained_completed": confirmation_outer_fits,
                    "discarded_completed_lower_bound": (
                        73 - confirmation_outer_fits
                    ),
                    "overrun_lower_bound": 1,
                    "over_budget": True,
                },
                "mos_auxiliary_prepromotion_fits": {
                    "executed_lower_bound": 13,
                    "maximum": 12,
                    "retained_completed": 0,
                    "discarded_completed_lower_bound": 13,
                    "overrun_lower_bound": 1,
                    "over_budget": True,
                },
            },
            "confirmation_sha256": confirmation_sha256,
        },
    )
    return path


def _closeout_evidence(gates: dict[str, str]) -> dict[str, dict[str, str]]:
    return {key: {"status": value} for key, value in gates.items()}


def _write_closeout_bundle(
    analysis: Path,
    *,
    terminal_state: str,
    gates: dict[str, str],
    upstream_paths: list[Path],
    final_refit_authorized: bool = False,
    markdown_sha256: str | None = None,
    upstream_overrides: dict[str, str] | None = None,
    evidence_overrides: dict[str, dict] | None = None,
) -> tuple[Path, Path]:
    contract = json.loads((ROOT / "configs/gbdt_v9_contract.json").read_text())
    evidence = _closeout_evidence(gates)
    evidence.update(evidence_overrides or {})
    closeout_path = analysis / "gbdt_v9_closeout.md"
    closeout_path.write_text(
        "# GBDT V9 Closeout\n\n"
        f"Terminal state: `{terminal_state}`\n"
        f"Final refit authorized: {'YES' if final_refit_authorized else 'NO'}\n"
        "Submission written: NO\n"
        f"Provenance gate: {gates['provenance']}\n"
        f"Confirmation gate: {gates['confirmation']}\n"
        f"Evidence SHA-256: `{canonical_sha256({'evidence': evidence})}`\n",
        encoding="utf-8",
    )
    upstream = {
        f"reports/analysis_runs/{path.name}": file_sha256(path)
        for path in upstream_paths
    }
    upstream.update(upstream_overrides or {})
    manifest_path = analysis / "gbdt_v9_closeout_manifest.json"
    _write_signed_json(
        manifest_path,
        {
            "version": "gbdt_v9_closeout_manifest_v1",
            "terminal_state": terminal_state,
            "final_refit_authorized": final_refit_authorized,
            "submission_written": False,
            "gates": gates,
            "contract_sha256": contract["config_sha256"],
            "evidence_sha256": canonical_sha256({"evidence": evidence}),
            "evidence_components": evidence,
            "evidence_component_sha256": {
                key: canonical_sha256({"value": value})
                for key, value in sorted(evidence.items())
            },
            "required_upstream_artifacts": sorted(upstream),
            "upstream_artifact_sha256": upstream,
            "closeout_markdown": {
                "path": "reports/analysis_runs/gbdt_v9_closeout.md",
                "sha256": markdown_sha256 or file_sha256(closeout_path),
                "size_bytes": closeout_path.stat().st_size,
            },
        },
    )
    return closeout_path, manifest_path


def _production_forward(
    analysis: Path, *, source_pass: bool = True
) -> tuple[Path, dict]:
    contract = json.loads((ROOT / "configs/gbdt_v9_contract.json").read_text())
    catalog = json.loads(
        (ROOT / "configs/gbdt_v9_candidate_catalog.json").read_text()
    )
    final_schema = json.loads(
        (ROOT / "configs/gbdt_v9_final_feature_schema.json").read_text()
    )
    stage_access = {
        "catalog_run_ids": [row["run_id"] for row in catalog["candidates"]],
        "f1_selected_run_id": "v9_lgb_kma_compact",
        "pooled_f1_f2_selected_run_id": "v9_lgb_kma_compact",
    }
    selection = lambda stage: {
        "stage": stage,
        "selected_candidate_id": "C2",
        "selected_run_id": "v9_lgb_kma_compact",
        "selection_history": ["C2"],
        "ranking": [
            [
                "C2",
                0.001 if source_pass else -1.0,
                0.001 if source_pass else -1.0,
                0.0 if source_pass else -1.0,
                48,
                2,
            ]
        ],
        "evidence_hashes": [[f"C2/{stage}", "1" * 64]],
    }
    payload = {
        "version": "gbdt_v9_forward_selection_v2",
        "f2_selection": selection("F2"),
        "f3_selection": selection("F3"),
        "stage_access": stage_access,
        "contract_sha256": contract["config_sha256"],
        "catalog_sha256": catalog["config_sha256"],
        "final_candidate_schema_sha256": final_schema["config_sha256"],
        "signed_forward_evidence": {"status": "PASS"},
    }
    path = analysis / "gbdt_v9_forward_selection.json"
    _write_signed_json(path, payload)
    return path, stage_access


def _write_bound_csv(
    analysis: Path,
    name: str,
    columns: tuple[str, ...],
    rows: list[dict],
) -> tuple[Path, dict]:
    path = analysis / name
    frame = pd.DataFrame(rows, columns=columns)
    frame.to_csv(path, index=False)
    return path, {
        "path": f"reports/analysis_runs/{name}",
        "sha256": file_sha256(path),
        "size_bytes": path.stat().st_size,
        "row_count": len(frame),
        "columns": list(columns),
    }


def _production_standalone_summaries(
    analysis: Path,
    stage_access: dict,
    *,
    metrics_stages: tuple[str, ...] = ("F2", "F3"),
    migration_stages: tuple[str, ...] = ("F2", "F3"),
    metrics_identity_overrides: dict | None = None,
    migration_identity_overrides: dict | None = None,
    identity_overrides: dict | None = None,
) -> list[Path]:
    identity = {
        "candidate_id": "C2",
        "candidate_run_id": "v9_lgb_kma_compact",
        "control_candidate_id": "C0",
        "control_run_id": "v9_lgb_native_replay",
    }
    identity.update(identity_overrides or {})
    metric_base = {
        **identity,
        "target": "ALL",
        "official_score_delta": 0.001,
        "official_ficr_delta": 0.001,
        "official_one_minus_nmae_delta": 0.0,
        "official_nmae_delta": 0.0,
        "prediction_volume_ratio": 1.0,
        "prediction_volume_abs_shift": 0.0,
        "official_eval_rows": 10,
    }
    metrics_path, metrics_evidence = _write_bound_csv(
        analysis,
        "gbdt_v9_standalone_metrics.csv",
        report_results.V9_STANDALONE_COLUMNS,
        [
            {
                **metric_base,
                **(metrics_identity_overrides or {}),
                "stage": stage,
            }
            for stage in metrics_stages
        ],
    )
    migration_base = {
        **identity,
        "target": "kpx_group_1",
        "before_unit_price": 0,
        "after_unit_price": 4,
        "error_direction": "under",
        "row_count": 8,
        "actual_mass": 1200.0,
        "settlement_delta_numerator": 4800.0,
    }
    migration_path, migration_evidence = _write_bound_csv(
        analysis,
        "gbdt_v9_ficr_migration.csv",
        report_results.V9_FICR_MIGRATION_COLUMNS,
        [
            {
                **migration_base,
                **(migration_identity_overrides or {}),
                "stage": stage,
            }
            for stage in migration_stages
        ],
    )
    contract = json.loads((ROOT / "configs/gbdt_v9_contract.json").read_text())
    summary_path = analysis / "gbdt_v9_standalone_summary.json"
    _write_signed_json(
        summary_path,
        {
            "version": "gbdt_v9_standalone_summary_v1",
            **identity,
            "stages": ["F2", "F3"],
            "stage_access": stage_access,
            "contract_sha256": contract["config_sha256"],
            "diagnostic_manifest_sha256": "3" * 64,
            "files": {
                metrics_path.name: metrics_evidence,
                migration_path.name: migration_evidence,
            },
        },
    )
    return [summary_path, metrics_path, migration_path]


def _production_portfolio_summaries(
    analysis: Path,
    *,
    status: str,
    identity_overrides: dict | None = None,
    row_identity_overrides: dict | None = None,
    include_row: bool = True,
) -> list[Path]:
    contract = json.loads((ROOT / "configs/gbdt_v9_contract.json").read_text())
    identity = dict(_C2_SELECTED_IDENTITY)
    identity.update(identity_overrides or {})
    row = {column: "" for column in report_results.V9_PORTFOLIO_COLUMNS}
    row.update(
        {
            **identity,
            **(row_identity_overrides or {}),
            "scope": "TOTAL",
            "name": "portfolio",
            "official_score_delta": 0.001,
            "official_ficr_delta": 0.001,
            "official_one_minus_nmae_delta": 0.0,
            "official_nmae_delta": 0.0,
            "prediction_volume_ratio": 1.0,
            "prediction_volume_abs_shift": 0.0,
            "official_eval_rows": 10,
            "passed": status == "PROMOTE_V9_LGB_SLOT",
            "anchor_rows_sha256": "4" * 64,
            "candidate_rows_sha256": "5" * 64,
            "contract_sha256": contract["config_sha256"],
            "closure_reason": status,
            "portfolio_evaluated": True,
            "standalone_status": "PASS",
        }
    )
    metrics_path, metrics_evidence = _write_bound_csv(
        analysis,
        "gbdt_v9_portfolio_metrics.csv",
        report_results.V9_PORTFOLIO_COLUMNS,
        [row] if include_row else [],
    )
    summary_path = analysis / "gbdt_v9_portfolio_summary.json"
    _write_signed_json(
        summary_path,
        {
            "version": "gbdt_v9_portfolio_summary_v1",
            "status": status,
            **identity,
            "contract_sha256": contract["config_sha256"],
            "summary": metrics_evidence,
            "rows": {
                "path": "reports/artifacts/gbdt_v9_portfolio/portfolio_rows.parquet",
                "sha256": "6" * 64,
                "size_bytes": 1,
                "row_count": 1,
            },
        },
    )
    return [summary_path, metrics_path]


def _production_phase0_and_provenance(
    analysis: Path, *, status: str
) -> tuple[list[Path], dict]:
    source_path = analysis / "gbdt_v9_source_inventory.csv"
    feature_path = analysis / "gbdt_v9_feature_inventory.csv"
    pd.DataFrame(columns=report_results.V9_SOURCE_INVENTORY_COLUMNS).to_csv(
        source_path, index=False
    )
    pd.DataFrame(columns=report_results.V9_FEATURE_INVENTORY_COLUMNS).to_csv(
        feature_path, index=False
    )
    integrity_path = analysis / "gbdt_v9_integrity_audit.json"
    _write_signed_json(
        integrity_path,
        {
            "version": "gbdt_v9_integrity_audit_v1",
            "status": "PASS",
            "teacher_blind": True,
            "source_contract": "configs/gbdt_v9_source_contract.json",
            "sample_timestamp_source": "open/sample_submission.csv",
            "source_rows": 0,
            "allowed_feature_count": 0,
            "rejected_feature_count": 0,
            "manifest_config_sha256": "7" * 64,
            "availability_semantics": {},
            "artifact_sha256": {
                "configs/gbdt_v9_feature_manifest.json": "8" * 64,
                "reports/analysis_runs/gbdt_v9_source_inventory.csv": file_sha256(
                    source_path
                ),
                "reports/analysis_runs/gbdt_v9_feature_inventory.csv": file_sha256(
                    feature_path
                ),
            },
            "read_policy": {
                "external_contract_paths_only": True,
                "sample_timestamp_column_only": True,
                "target_values_read": False,
                "prediction_values_read": False,
                "score_values_read": False,
            },
        },
    )
    raw_provenance_path = analysis / "gbdt_v9_submission_provenance.json"
    selected = _c2_task7_selected("PROMOTE_V9_LGB_SLOT")
    _write_signed_json(
        raw_provenance_path,
        {
            "version": "gbdt_v9_submission_provenance_manifest_v1",
            "status": status,
            "selected_candidate_lineage": selected,
        },
    )
    required_fields = list(report_results.V9_PROVENANCE_REQUIRED_FIELDS)
    passing = status == "PASS"
    provenance = {
        "version": "gbdt_v9_submission_provenance_v2",
        "status": status,
        "source_count": 0,
        "required_fields": required_fields,
        "checks": {field: passing for field in required_fields},
        "failure_reasons": [] if passing else ["fixture_provenance_hold"],
        "phase0_audit_sha256": file_sha256(integrity_path),
        "source_inventory_file_sha256": file_sha256(source_path),
        "test_feature_recomputed_sha256": "9" * 64 if passing else None,
        "task7_evidence_sha256": "2" * 64,
        "selected_candidate_lineage_sha256": canonical_sha256(selected),
        "final_feature_schema_sha256": "b" * 64,
        "source_manifest_sha256": "c" * 64,
        "sample_test_keys_sha256": "d" * 64,
        "test_feature_rebuild_recipe_sha256": "e" * 64,
        "raw_input_binding_sha256": "f" * 64,
        "c6_mos_test_lineage_sha256": None,
        "contract_sha256": json.loads(
            (ROOT / "configs/gbdt_v9_contract.json").read_text()
        )["config_sha256"],
    }
    provenance["config_sha256"] = canonical_sha256(provenance)
    return [
        integrity_path,
        source_path,
        feature_path,
        raw_provenance_path,
    ], provenance


def _production_promotion_bundle(
    analysis: Path,
    *,
    standalone_kwargs: dict | None = None,
    portfolio_kwargs: dict | None = None,
) -> tuple[list[Path], Path, Path]:
    surface_path = _production_surface(analysis)
    forward_path, stage_access = _production_forward(analysis)
    standalone_paths = _production_standalone_summaries(
        analysis, stage_access, **(standalone_kwargs or {})
    )
    portfolio_paths = _production_portfolio_summaries(
        analysis,
        status="PROMOTE_V9_LGB_SLOT",
        **(portfolio_kwargs or {}),
    )
    confirmation_path = _production_confirmation(analysis)
    confirmation = json.loads(confirmation_path.read_text(encoding="utf-8"))
    budget_path = _production_budget(
        analysis,
        confirmation_sha256=confirmation["config_sha256"],
        confirmation_outer_fits=confirmation["outer_fit_count"],
        confirmation_run=True,
    )
    audit_path = analysis / "gbdt_v9_execution_audit.json"
    phase0_paths, provenance = _production_phase0_and_provenance(
        analysis, status="PASS"
    )
    upstream_paths = [
        surface_path,
        forward_path,
        *standalone_paths,
        *portfolio_paths,
        confirmation_path,
        audit_path,
        budget_path,
        *phase0_paths,
    ]
    gates = {
        "surface": "RETAIN_C0_TRAINING_SURFACE",
        "native_replay": "PASS",
        "source_fusion": "PASS",
        "f3_confirmation": "PASS",
        "portfolio": "PROMOTE_V9_LGB_SLOT",
        "confirmation": "PASS",
        "provenance": "PASS",
    }
    closeout_path, manifest_path = _write_closeout_bundle(
        analysis,
        terminal_state="PROMOTE_V9_LGB_SLOT",
        gates=gates,
        upstream_paths=upstream_paths,
        final_refit_authorized=True,
        evidence_overrides={
            "source_fusion": {
                "status": "PASS",
                "selected_candidate_id": "C2",
                "selected_run_id": "v9_lgb_kma_compact",
                "ranking_scorecard": ["C2", 0.001, 0.001, 0.0, 48, 2],
                "gates": {"pooled_materiality": True, "worst_target": True},
            },
            "f3_confirmation": {
                "status": "PASS",
                "gate": {"status": "PASS"},
            },
            "portfolio": {
                "status": "PROMOTE_V9_LGB_SLOT",
                **_C2_SELECTED_IDENTITY,
                "task7_evidence_sha256": "2" * 64,
            },
            "confirmation": confirmation,
            "provenance": provenance,
            "provenance_recomputed": provenance,
        },
    )
    return upstream_paths, closeout_path, manifest_path


def _production_noensemble_bundle(
    analysis: Path, *, confirmation_overrides: dict | None = None
) -> tuple[list[Path], Path, Path]:
    surface_path = _production_surface(analysis)
    forward_path, stage_access = _production_forward(analysis)
    standalone_paths = _production_standalone_summaries(analysis, stage_access)
    portfolio_paths = _production_portfolio_summaries(
        analysis, status="CLOSED_NO_ENSEMBLE_GAIN"
    )
    confirmation_path = _production_confirmation(
        analysis,
        status="NOT_RUN_UPSTREAM_CLOSED",
        outer_fit_count=0,
        overrides=confirmation_overrides,
    )
    confirmation = json.loads(confirmation_path.read_text(encoding="utf-8"))
    budget_path = _production_budget(
        analysis,
        confirmation_sha256=confirmation["config_sha256"],
        confirmation_outer_fits=0,
        confirmation_run=False,
    )
    audit_path = analysis / "gbdt_v9_execution_audit.json"
    upstream_paths = [
        surface_path,
        forward_path,
        *standalone_paths,
        *portfolio_paths,
        confirmation_path,
        audit_path,
        budget_path,
    ]
    closeout_path, manifest_path = _write_closeout_bundle(
        analysis,
        terminal_state="CLOSED_NO_ENSEMBLE_GAIN",
        gates={
            "surface": "RETAIN_C0_TRAINING_SURFACE",
            "native_replay": "PASS",
            "source_fusion": "PASS",
            "f3_confirmation": "PASS",
            "portfolio": "CLOSED_NO_ENSEMBLE_GAIN",
            "confirmation": "NOT_RUN",
            "provenance": "NOT_RUN",
        },
        upstream_paths=upstream_paths,
        evidence_overrides={
            "source_fusion": {
                "status": "PASS",
                "selected_candidate_id": "C2",
                "selected_run_id": "v9_lgb_kma_compact",
                "ranking_scorecard": ["C2", 0.001, 0.001, 0.0, 48, 2],
                "gates": {"pooled_materiality": True, "worst_target": True},
            },
            "f3_confirmation": {
                "status": "PASS",
                "gate": {"status": "PASS"},
            },
            "portfolio": {
                "status": "CLOSED_NO_ENSEMBLE_GAIN",
                **_C2_SELECTED_IDENTITY,
                "task7_evidence_sha256": "2" * 64,
            },
            "confirmation": {
                "status": "NOT_RUN",
                "artifact_status": "NOT_RUN_UPSTREAM_CLOSED",
                "artifact_sha256": confirmation["config_sha256"],
            },
        },
    )
    return upstream_paths, closeout_path, manifest_path


def _v9_run(reports: Path) -> dict:
    payload = json.loads((reports / "results_manifest.json").read_text())
    matches = [
        row
        for row in payload["runs"]
        if row.get("analysis_type") == "gbdt_v9_fusion_lifecycle"
    ]
    assert len(matches) == 1
    return matches[0]


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload), encoding="utf-8")


def _load_colab_train():
    script = ROOT / "scripts" / "colab_train.py"
    spec = importlib.util.spec_from_file_location("seawind_v9_colab_train", script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_missing_v9_artifacts_render_not_run_without_legacy_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    analysis = _configure_dashboard(tmp_path, monkeypatch)
    _write_json(
        analysis / "gbdt_v8_stale.json",
        {
            "run_id": "gbdt_v8_stale",
            "run_name": "STALE_V8_SENTINEL",
            "run_type": "analysis",
            "analysis_type": "gbdt_v8_stale",
            "created_at_utc": "2026-07-18 00:00:00 UTC",
            "terminal_state": "PROMOTE_STALE_VALUE",
        },
    )

    report_results.build_dashboard()

    run = _v9_run(tmp_path / "reports")
    assert run["lifecycle_status"] == "NOT_RUN"
    assert run["surface_decision"]["status"] == "not run"
    assert run["terminal_state"] == "not run"
    assert run["standalone_metrics"] == []
    assert run["portfolio_metrics"] == []
    assert run["ficr_migration"] == []
    assert run["run_fit_counts"]["artifact_runs"]["executed"] == "not run"
    assert run["freshness"]["latest_source_updated_at_utc"] == "not run"
    assert "PROMOTE_STALE_VALUE" not in json.dumps(run)


def test_v9_dashboard_loads_only_summary_artifacts_and_seals_unselected_f3(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    analysis, tracked = _configure_secure_dashboard(tmp_path, monkeypatch)
    surface_path = _production_surface(analysis)
    forward_path, _stage_access = _production_forward(analysis)
    _track(tracked, surface_path, forward_path)

    report_results.build_dashboard()

    run = _v9_run(tmp_path / "reports")
    assert run["lifecycle_status"] == "RUNNING"
    assert run["surface_decision"]["status"] == "RETAIN_C0_TRAINING_SURFACE"
    assert run["run_fit_counts"]["artifact_runs"]["executed"] == "not run"
    assert run["run_fit_counts"]["generation_outer_fits"]["executed"] == "not run"
    assert run["terminal_state"] == "not run"
    assert run["standalone_metrics"] == []
    access = {row["run_id"]: row for row in run["candidate_access"]}
    assert access["v9_lgb_kma_compact"]["f3_access"] == "OPEN"
    assert access["v9_lgb_full_interaction"]["f3_access"] == "SEALED"
    assert all(
        Path(path).suffix in {".json", ".csv", ".md"}
        and "reports/artifacts" not in path
        and ".parquet" not in path
        for path in run["artifact_sources"].values()
    )
    assert run["freshness"]["available_source_count"] == 2
    assert run["caveats"]


def test_v9_closeout_sets_complete_lifecycle_and_terminal_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    analysis, tracked = _configure_secure_dashboard(tmp_path, monkeypatch)
    surface_path = _production_surface(analysis, replay_status="FAIL")
    gates = {
        "surface": "CLOSED_NATIVE_REPLAY_FAILED",
        "native_replay": "FAIL",
        "source_fusion": "NOT_RUN",
        "f3_confirmation": "NOT_RUN",
        "portfolio": "NOT_RUN",
        "confirmation": "NOT_RUN",
        "provenance": "NOT_RUN",
    }
    closeout_path, manifest_path = _write_closeout_bundle(
        analysis,
        terminal_state="CLOSED_NATIVE_REPLAY_FAILED",
        gates=gates,
        upstream_paths=[surface_path],
    )
    _track(tracked, surface_path, closeout_path, manifest_path)

    report_results.build_dashboard()

    run = _v9_run(tmp_path / "reports")
    html = (tmp_path / "reports/dashboard.html").read_text(encoding="utf-8")
    assert run["lifecycle_status"] == "COMPLETE"
    assert run["terminal_state"] == "CLOSED_NATIVE_REPLAY_FAILED"
    assert run["closeout_markdown"].startswith("# GBDT V9 Closeout")
    for token in (
        "GBDT V9 Feature-Level Multi-NWP Fusion",
        "Lifecycle status",
        "C1 vs C0 target score delta",
        "C5 standalone score delta",
        "C6 fixed-slot portfolio delta",
        "C6 hard-cohort guard delta",
        "Budget evidence",
        "Actual execution lower bounds",
        "Terminal state",
        "Candidate access stage",
        "Freshness and caveats",
    ):
        assert token in html


def test_v9_f3_closed_closeout_ignores_unbound_not_run_confirmation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    analysis, tracked = _configure_secure_dashboard(tmp_path, monkeypatch)
    surface_path = _production_surface(analysis)
    forward_path, stage_access = _production_forward(analysis)
    standalone_paths = _production_standalone_summaries(analysis, stage_access)
    confirmation_path = _production_confirmation(
        analysis,
        status="NOT_RUN_UPSTREAM_CLOSED",
        outer_fit_count=0,
    )
    gates = {
        "surface": "RETAIN_C0_TRAINING_SURFACE",
        "native_replay": "PASS",
        "source_fusion": "PASS",
        "f3_confirmation": "FAIL",
        "portfolio": "NOT_RUN",
        "confirmation": "NOT_RUN",
        "provenance": "NOT_RUN",
    }
    closeout_path, manifest_path = _write_closeout_bundle(
        analysis,
        terminal_state="CLOSED_NO_F3_CONFIRMATION",
        gates=gates,
        upstream_paths=[surface_path, forward_path, *standalone_paths],
        evidence_overrides={
            "source_fusion": {
                "status": "PASS",
                "selected_candidate_id": "C2",
                "selected_run_id": "v9_lgb_kma_compact",
                "ranking_scorecard": ["C2", 0.001, 0.001, 0.0, 48, 2],
                "gates": {"pooled_materiality": True, "worst_target": True},
            },
            "f3_confirmation": {"status": "FAIL", "gate": {"status": "FAIL"}},
        },
    )
    _track(
        tracked,
        surface_path,
        forward_path,
        *standalone_paths,
        confirmation_path,
        closeout_path,
        manifest_path,
    )

    report_results.build_dashboard()

    run = _v9_run(tmp_path / "reports")
    assert run["artifact_status"]["confirmation"] == "available"
    assert run["artifact_status"]["closeout_manifest"] == "available"
    assert run["lifecycle_status"] == "COMPLETE"
    assert run["terminal_state"] == "CLOSED_NO_F3_CONFIRMATION"


def test_v9_dashboard_ignores_untracked_and_nested_summary_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    analysis, _tracked = _configure_secure_dashboard(tmp_path, monkeypatch)
    _production_surface(analysis)
    nested = analysis / "gbdt_v9_standalone_diagnostics"
    nested.mkdir()
    pd.DataFrame(
        [
            {
                column: "nested-sentinel"
                for column in evaluator._DIAGNOSTIC_FILE_SCHEMAS[
                    "gbdt_v9_standalone_metrics.csv"
                ]
            }
        ]
    ).to_csv(nested / "gbdt_v9_standalone_metrics.csv", index=False)

    report_results.build_dashboard()

    run = _v9_run(tmp_path / "reports")
    assert run["lifecycle_status"] == "NOT_RUN"
    assert run["surface_decision"]["status"] == "not run"
    assert run["standalone_metrics"] == []
    assert "nested-sentinel" not in json.dumps(run)
    assert run["artifact_status"]["surface_decision"] == "untracked"


def test_v9_dashboard_fails_closed_on_tampered_json_schema_and_closeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    analysis, tracked = _configure_secure_dashboard(tmp_path, monkeypatch)
    surface_path = _production_surface(analysis)
    surface = json.loads(surface_path.read_text())
    surface["unexpected_field"] = "schema-tamper"
    _write_signed_json(surface_path, surface)
    closeout_path = analysis / "gbdt_v9_closeout.md"
    closeout_path.write_text(
        "# GBDT V9 Closeout\n\n"
        "Terminal state: `PROMOTE_STALE_VALUE`\n"
        "Final refit authorized: YES\n"
        "Submission written: NO\n"
        "Provenance gate: PASS\n"
        "Confirmation gate: PASS\n"
        f"Evidence SHA-256: `{'1' * 64}`\n",
        encoding="utf-8",
    )
    bad_csv = analysis / "gbdt_v9_standalone_metrics.csv"
    bad_csv.write_text("stage,target\nF3,ALL\n", encoding="utf-8")
    _track(tracked, surface_path, closeout_path, bad_csv)

    report_results.build_dashboard()

    run = _v9_run(tmp_path / "reports")
    assert run["lifecycle_status"] == "NOT_RUN"
    assert run["terminal_state"] == "not run"
    assert run["surface_decision"]["status"] == "not run"
    assert run["standalone_metrics"] == []
    assert run["artifact_status"]["surface_decision"] == "invalid"
    assert run["artifact_status"]["closeout"] == "invalid"


def test_v9_dashboard_fails_closed_on_malformed_frozen_context(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    analysis, tracked = _configure_secure_dashboard(tmp_path, monkeypatch)
    surface_path = _production_surface(analysis)
    (tmp_path / "configs/gbdt_v9_candidate_catalog.json").write_text(
        "[]\n", encoding="utf-8"
    )
    _track(tracked, surface_path)

    report_results.build_dashboard()

    run = _v9_run(tmp_path / "reports")
    assert run["lifecycle_status"] == "NOT_RUN"
    assert run["surface_decision"]["status"] == "not run"
    assert run["artifact_status"]["surface_decision"] == "invalid"


def test_v9_dashboard_does_not_complete_from_markdown_without_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    analysis, tracked = _configure_secure_dashboard(tmp_path, monkeypatch)
    surface_path = _production_surface(analysis, replay_status="FAIL")
    gates = {
        "surface": "CLOSED_NATIVE_REPLAY_FAILED",
        "native_replay": "FAIL",
        "source_fusion": "NOT_RUN",
        "f3_confirmation": "NOT_RUN",
        "portfolio": "NOT_RUN",
        "confirmation": "NOT_RUN",
        "provenance": "NOT_RUN",
    }
    closeout_path, _manifest_path = _write_closeout_bundle(
        analysis,
        terminal_state="CLOSED_NATIVE_REPLAY_FAILED",
        gates=gates,
        upstream_paths=[surface_path],
    )
    _track(tracked, surface_path, closeout_path)

    report_results.build_dashboard()

    run = _v9_run(tmp_path / "reports")
    assert run["lifecycle_status"] == "RUNNING"
    assert run["terminal_state"] == "not run"
    assert run["artifact_status"]["closeout_manifest"] == "untracked"


def test_v9_dashboard_rejects_dummy_closeout_file_hashes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    analysis, tracked = _configure_secure_dashboard(tmp_path, monkeypatch)
    surface_path = _production_surface(analysis, replay_status="FAIL")
    gates = {
        "surface": "CLOSED_NATIVE_REPLAY_FAILED",
        "native_replay": "FAIL",
        "source_fusion": "NOT_RUN",
        "f3_confirmation": "NOT_RUN",
        "portfolio": "NOT_RUN",
        "confirmation": "NOT_RUN",
        "provenance": "NOT_RUN",
    }
    closeout_path, manifest_path = _write_closeout_bundle(
        analysis,
        terminal_state="CLOSED_NATIVE_REPLAY_FAILED",
        gates=gates,
        upstream_paths=[surface_path],
        markdown_sha256="a" * 64,
        upstream_overrides={
            "reports/analysis_runs/gbdt_v9_surface_decision.json": "b" * 64
        },
    )
    _track(tracked, surface_path, closeout_path, manifest_path)

    report_results.build_dashboard()

    run = _v9_run(tmp_path / "reports")
    assert run["lifecycle_status"] == "RUNNING"
    assert run["terminal_state"] == "not run"
    assert run["artifact_status"]["closeout_manifest"] == "invalid"


def test_v9_dashboard_rejects_worktree_bytes_changed_after_committed_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    analysis, tracked = _configure_secure_dashboard(tmp_path, monkeypatch)
    surface_path = _production_surface(analysis, replay_status="FAIL")
    _track(tracked, surface_path)
    surface_payload = json.loads(surface_path.read_text(encoding="utf-8"))
    surface_path.write_text(
        json.dumps(surface_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    gates = {
        "surface": "CLOSED_NATIVE_REPLAY_FAILED",
        "native_replay": "FAIL",
        "source_fusion": "NOT_RUN",
        "f3_confirmation": "NOT_RUN",
        "portfolio": "NOT_RUN",
        "confirmation": "NOT_RUN",
        "provenance": "NOT_RUN",
    }
    closeout_path, manifest_path = _write_closeout_bundle(
        analysis,
        terminal_state="CLOSED_NATIVE_REPLAY_FAILED",
        gates=gates,
        upstream_paths=[surface_path],
    )
    _track(tracked, closeout_path, manifest_path)

    report_results.build_dashboard()

    run = _v9_run(tmp_path / "reports")
    assert run["lifecycle_status"] == "NOT_RUN"
    assert run["surface_decision"]["status"] == "not run"
    assert run["artifact_status"]["surface_decision"] == "modified"


@pytest.mark.parametrize(
    ("terminal_state", "gates"),
    [
        (
            "HOLD_PROVENANCE",
            {
                "surface": "RETAIN_C0_TRAINING_SURFACE",
                "native_replay": "PASS",
                "source_fusion": "PASS",
                "f3_confirmation": "PASS",
                "portfolio": "PROMOTE_V9_LGB_SLOT",
                "confirmation": "PASS",
                "provenance": "PASS",
            },
        ),
        (
            "CLOSED_NO_SOURCE_FUSION_GAIN",
            {
                "surface": "RETAIN_C0_TRAINING_SURFACE",
                "native_replay": "PASS",
                "source_fusion": "PASS",
                "f3_confirmation": "PASS",
                "portfolio": "PROMOTE_V9_LGB_SLOT",
                "confirmation": "PASS",
                "provenance": "PASS",
            },
        ),
    ],
)
def test_v9_dashboard_rejects_terminal_state_gate_contradictions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    terminal_state: str,
    gates: dict[str, str],
) -> None:
    analysis, tracked = _configure_secure_dashboard(tmp_path, monkeypatch)
    surface_path = _production_surface(analysis)
    closeout_path, manifest_path = _write_closeout_bundle(
        analysis,
        terminal_state=terminal_state,
        gates=gates,
        upstream_paths=[surface_path],
    )
    _track(tracked, surface_path, closeout_path, manifest_path)

    report_results.build_dashboard()

    run = _v9_run(tmp_path / "reports")
    assert run["lifecycle_status"] == "RUNNING"
    assert run["terminal_state"] == "not run"
    assert run["artifact_status"]["closeout_manifest"] == "invalid"


def test_v9_dashboard_completes_from_consistent_bound_closeout_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    analysis, tracked = _configure_secure_dashboard(tmp_path, monkeypatch)
    surface_path = _production_surface(analysis, replay_status="FAIL")
    gates = {
        "surface": "CLOSED_NATIVE_REPLAY_FAILED",
        "native_replay": "FAIL",
        "source_fusion": "NOT_RUN",
        "f3_confirmation": "NOT_RUN",
        "portfolio": "NOT_RUN",
        "confirmation": "NOT_RUN",
        "provenance": "NOT_RUN",
    }
    closeout_path, manifest_path = _write_closeout_bundle(
        analysis,
        terminal_state="CLOSED_NATIVE_REPLAY_FAILED",
        gates=gates,
        upstream_paths=[surface_path],
    )
    _track(tracked, surface_path, closeout_path, manifest_path)

    report_results.build_dashboard()

    run = _v9_run(tmp_path / "reports")
    assert run["lifecycle_status"] == "COMPLETE"
    assert run["terminal_state"] == "CLOSED_NATIVE_REPLAY_FAILED"


def test_v9_dashboard_rejects_forged_sparse_promotion_bundle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    analysis, tracked = _configure_secure_dashboard(tmp_path, monkeypatch)
    surface_path = _production_surface(analysis)
    confirmation_path = _production_confirmation(analysis)
    provenance_path = analysis / "gbdt_v9_submission_provenance.json"
    _write_json(provenance_path, {})
    gates = {
        "surface": "RETAIN_C0_TRAINING_SURFACE",
        "native_replay": "PASS",
        "source_fusion": "PASS",
        "f3_confirmation": "PASS",
        "portfolio": "PROMOTE_V9_LGB_SLOT",
        "confirmation": "PASS",
        "provenance": "PASS",
    }
    closeout_path, manifest_path = _write_closeout_bundle(
        analysis,
        terminal_state="PROMOTE_V9_LGB_SLOT",
        gates=gates,
        upstream_paths=[surface_path, confirmation_path, provenance_path],
        final_refit_authorized=True,
        evidence_overrides={
            "confirmation": json.loads(confirmation_path.read_text(encoding="utf-8"))
        },
    )
    _track(
        tracked,
        surface_path,
        confirmation_path,
        provenance_path,
        closeout_path,
        manifest_path,
    )

    report_results.build_dashboard()

    run = _v9_run(tmp_path / "reports")
    assert run["lifecycle_status"] == "RUNNING"
    assert run["terminal_state"] == "not run"
    assert run["artifact_status"]["closeout_manifest"] == "invalid"


@pytest.mark.parametrize(
    "missing_name",
    [
        "gbdt_v9_integrity_audit.json",
        "gbdt_v9_source_inventory.csv",
        "gbdt_v9_feature_inventory.csv",
        "gbdt_v9_surface_decision.json",
        "gbdt_v9_forward_selection.json",
        "gbdt_v9_standalone_summary.json",
        "gbdt_v9_standalone_metrics.csv",
        "gbdt_v9_ficr_migration.csv",
        "gbdt_v9_portfolio_summary.json",
        "gbdt_v9_portfolio_metrics.csv",
        "gbdt_v9_confirmation.json",
        "gbdt_v9_budget_reconciliation.json",
        "gbdt_v9_submission_provenance.json",
    ],
)
def test_v9_dashboard_rejects_promotion_missing_each_required_component(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    missing_name: str,
) -> None:
    analysis, tracked = _configure_secure_dashboard(tmp_path, monkeypatch)
    upstream_paths, closeout_path, manifest_path = _production_promotion_bundle(
        analysis
    )
    committed = [path for path in upstream_paths if path.name != missing_name]
    _track(tracked, *committed, closeout_path, manifest_path)

    report_results.build_dashboard()

    run = _v9_run(tmp_path / "reports")
    assert run["lifecycle_status"] == "RUNNING"
    assert run["terminal_state"] == "not run"
    assert run["artifact_status"]["closeout_manifest"] == "invalid"


def test_v9_dashboard_rejects_c6_portfolio_with_c2_confirmation_and_no_c6_graph(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    analysis, tracked = _configure_secure_dashboard(tmp_path, monkeypatch)
    upstream_paths, closeout_path, manifest_path = _production_promotion_bundle(
        analysis,
        portfolio_kwargs={
            "identity_overrides": {
                "selected_candidate_id": "C6",
                "selected_candidate_run_id": "v9_lgb_full_mos",
                "selected_parent_id": "C4",
                "selected_parent_run_id": "v9_lgb_full_source",
                "candidate_policy": "AUTHORIZED_C6_ACTUAL_F3",
                "candidate_lineage_sha256": "c" * 64,
            }
        },
    )
    _track(tracked, *upstream_paths, closeout_path, manifest_path)

    report_results.build_dashboard()

    run = _v9_run(tmp_path / "reports")
    assert run["lifecycle_status"] == "RUNNING"
    assert run["terminal_state"] == "not run"
    assert run["artifact_status"]["closeout_manifest"] == "invalid"


@pytest.mark.parametrize(
    ("standalone_kwargs", "portfolio_kwargs"),
    [
        ({"metrics_stages": ()}, {}),
        (
            {
                "migration_identity_overrides": {
                    "candidate_id": "C3",
                    "candidate_run_id": "v9_lgb_kma_safe",
                }
            },
            {},
        ),
        ({}, {"include_row": False}),
    ],
)
def test_v9_dashboard_rejects_empty_or_all_filtered_terminal_summary_rows(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    standalone_kwargs: dict,
    portfolio_kwargs: dict,
) -> None:
    analysis, tracked = _configure_secure_dashboard(tmp_path, monkeypatch)
    upstream_paths, closeout_path, manifest_path = _production_promotion_bundle(
        analysis,
        standalone_kwargs=standalone_kwargs,
        portfolio_kwargs=portfolio_kwargs,
    )
    _track(tracked, *upstream_paths, closeout_path, manifest_path)

    report_results.build_dashboard()

    run = _v9_run(tmp_path / "reports")
    assert run["lifecycle_status"] == "RUNNING"
    assert run["terminal_state"] == "not run"
    assert run["artifact_status"]["closeout_manifest"] == "invalid"


def test_v9_dashboard_accepts_reconciled_nonempty_c2_promotion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    analysis, tracked = _configure_secure_dashboard(tmp_path, monkeypatch)
    upstream_paths, closeout_path, manifest_path = _production_promotion_bundle(
        analysis
    )
    _track(tracked, *upstream_paths, closeout_path, manifest_path)

    report_results.build_dashboard()

    run = _v9_run(tmp_path / "reports")
    assert run["lifecycle_status"] == "COMPLETE"
    assert run["terminal_state"] == "PROMOTE_V9_LGB_SLOT"


@pytest.mark.parametrize(
    ("identity_overrides", "expected_lifecycle", "expected_terminal"),
    [
        ({}, "COMPLETE", "PROMOTE_V9_LGB_SLOT"),
        (
            {
                "candidate_id": "C3",
                "candidate_run_id": "v9_lgb_kma_gefs",
            },
            "RUNNING",
            "not run",
        ),
    ],
)
def test_v9_dashboard_requires_standalone_identity_to_match_forward_selection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    identity_overrides: dict,
    expected_lifecycle: str,
    expected_terminal: str,
) -> None:
    analysis, tracked = _configure_secure_dashboard(tmp_path, monkeypatch)
    upstream_paths, closeout_path, manifest_path = _production_promotion_bundle(
        analysis,
        standalone_kwargs={"identity_overrides": identity_overrides},
    )
    _track(tracked, *upstream_paths, closeout_path, manifest_path)

    report_results.build_dashboard()

    run = _v9_run(tmp_path / "reports")
    assert run["lifecycle_status"] == expected_lifecycle
    assert run["terminal_state"] == expected_terminal


def test_v9_dashboard_completes_producer_shaped_no_ensemble_with_not_run_confirmation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    analysis, tracked = _configure_secure_dashboard(tmp_path, monkeypatch)
    surface_path = _production_surface(analysis)
    forward_path, stage_access = _production_forward(analysis)
    standalone_paths = _production_standalone_summaries(analysis, stage_access)
    portfolio_paths = _production_portfolio_summaries(
        analysis, status="CLOSED_NO_ENSEMBLE_GAIN"
    )
    confirmation_path = _production_confirmation(
        analysis,
        status="NOT_RUN_UPSTREAM_CLOSED",
        outer_fit_count=0,
    )
    confirmation = json.loads(confirmation_path.read_text(encoding="utf-8"))
    budget_path = _production_budget(
        analysis,
        confirmation_sha256=confirmation["config_sha256"],
        confirmation_outer_fits=0,
        confirmation_run=False,
    )
    audit_path = analysis / "gbdt_v9_execution_audit.json"
    gates = {
        "surface": "RETAIN_C0_TRAINING_SURFACE",
        "native_replay": "PASS",
        "source_fusion": "PASS",
        "f3_confirmation": "PASS",
        "portfolio": "CLOSED_NO_ENSEMBLE_GAIN",
        "confirmation": "NOT_RUN",
        "provenance": "NOT_RUN",
    }
    closeout_path, manifest_path = _write_closeout_bundle(
        analysis,
        terminal_state="CLOSED_NO_ENSEMBLE_GAIN",
        gates=gates,
        upstream_paths=[
            surface_path,
            forward_path,
            *standalone_paths,
            *portfolio_paths,
            confirmation_path,
            audit_path,
            budget_path,
        ],
        evidence_overrides={
            "source_fusion": {
                "status": "PASS",
                "selected_candidate_id": "C2",
                "selected_run_id": "v9_lgb_kma_compact",
                "ranking_scorecard": ["C2", 0.001, 0.001, 0.0, 48, 2],
                "gates": {"pooled_materiality": True, "worst_target": True},
            },
            "f3_confirmation": {
                "status": "PASS",
                "gate": {"status": "PASS"},
            },
            "portfolio": {
                "status": "CLOSED_NO_ENSEMBLE_GAIN",
                **_C2_SELECTED_IDENTITY,
                "task7_evidence_sha256": "2" * 64,
            },
            "confirmation": {
                "status": "NOT_RUN",
                "artifact_status": "NOT_RUN_UPSTREAM_CLOSED",
                "artifact_sha256": confirmation["config_sha256"],
            },
        },
    )
    _track(
        tracked,
        surface_path,
        forward_path,
        *standalone_paths,
        *portfolio_paths,
        confirmation_path,
        audit_path,
        budget_path,
        closeout_path,
        manifest_path,
    )

    report_results.build_dashboard()

    run = _v9_run(tmp_path / "reports")
    assert run["lifecycle_status"] == "COMPLETE"
    assert run["terminal_state"] == "CLOSED_NO_ENSEMBLE_GAIN"
    assert run["budget_status"] == "FAIL_EXECUTION_BUDGET_OVERRUN"
    assert run["run_fit_counts"]["generation_outer_fits"]["executed"] == 0
    assert run["actual_execution_lower_bounds"] == {
        "count_semantics": "COMPLETED_FIT_LOWER_BOUND",
        "partial_attempts_excluded": True,
        "generation_outer_fits": {
            "executed_lower_bound": 73,
            "maximum": 72,
            "retained_completed": 0,
            "discarded_completed_lower_bound": 73,
            "overrun_lower_bound": 1,
            "over_budget": True,
        },
        "mos_auxiliary_prepromotion_fits": {
            "executed_lower_bound": 13,
            "maximum": 12,
            "retained_completed": 0,
            "discarded_completed_lower_bound": 13,
            "overrun_lower_bound": 1,
            "over_budget": True,
        },
    }
    html = (tmp_path / "reports/dashboard.html").read_text(encoding="utf-8")
    assert "Actual execution lower bounds" in html
    assert "Partial attempts excluded" in html


def test_v9_closed_c6_manifest_does_not_require_submission_lineage_artifacts() -> None:
    assert report_results._v9_c6_required_logical_paths(
        set(),
        "C6",
        provenance_status="NOT_RUN",
    ) == set()


def test_v9_dashboard_rejects_noncanonical_upstream_closed_confirmation_shape(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    analysis, tracked = _configure_secure_dashboard(tmp_path, monkeypatch)
    upstream_paths, closeout_path, manifest_path = _production_noensemble_bundle(
        analysis,
        confirmation_overrides={
            "mode": "nested_confirmation",
            "outer_fit_count": 3,
            "portfolio_total_delta": 0.001,
            "ficr_delta": 0.001,
            "worst_hard_cohort_delta": 0.0,
            "perturbation_evidence_sha256": "f" * 64,
            "perturbation": {},
        },
    )
    _track(tracked, *upstream_paths, closeout_path, manifest_path)

    report_results.build_dashboard()

    run = _v9_run(tmp_path / "reports")
    assert run["lifecycle_status"] == "RUNNING"
    assert run["terminal_state"] == "not run"
    assert run["artifact_status"]["confirmation"] == "invalid"


def test_v9_dashboard_rejects_budget_not_bound_to_confirmation_hash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    analysis, tracked = _configure_secure_dashboard(tmp_path, monkeypatch)
    confirmation_path = _production_confirmation(analysis, outer_fit_count=3)
    budget_path = _production_budget(
        analysis,
        confirmation_sha256="f" * 64,
        confirmation_outer_fits=3,
        confirmation_run=True,
    )
    audit_path = analysis / "gbdt_v9_execution_audit.json"
    _track(tracked, confirmation_path, audit_path, budget_path)

    report_results.build_dashboard()

    run = _v9_run(tmp_path / "reports")
    assert run["confirmation"]["status"] == "PASS"
    assert run["artifact_status"]["budget_reconciliation"] == "invalid"
    assert run["run_fit_counts"]["generation_outer_fits"]["executed"] == "not run"


def test_v9_dashboard_rejects_budget_confirmation_claim_when_artifact_absent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    analysis, tracked = _configure_secure_dashboard(tmp_path, monkeypatch)
    budget_path = _production_budget(
        analysis,
        confirmation_sha256="e" * 64,
        confirmation_outer_fits=3,
        confirmation_run=True,
    )
    audit_path = analysis / "gbdt_v9_execution_audit.json"
    _track(tracked, audit_path, budget_path)

    report_results.build_dashboard()

    run = _v9_run(tmp_path / "reports")
    assert run["confirmation"]["status"] == "not run"
    assert run["artifact_status"]["budget_reconciliation"] == "invalid"
    assert run["run_fit_counts"]["generation_outer_fits"]["executed"] == "not run"


def test_v9_dashboard_uses_signed_production_identities_budget_and_f3_filters(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    analysis, tracked = _configure_secure_dashboard(tmp_path, monkeypatch)
    surface_path = _production_surface(analysis)
    forward_path, stage_access = _production_forward(analysis)
    identity = {
        "candidate_id": "C2",
        "candidate_run_id": "v9_lgb_kma_compact",
        "control_candidate_id": "C0",
        "control_run_id": "v9_lgb_native_replay",
    }
    metric_columns = evaluator._DIAGNOSTIC_FILE_SCHEMAS[
        "gbdt_v9_standalone_metrics.csv"
    ]
    metric_base = {
        **identity,
        "target": "ALL",
        "official_score_delta": 0.001,
        "official_ficr_delta": 0.001,
        "official_one_minus_nmae_delta": 0.0,
        "official_nmae_delta": 0.0,
        "prediction_volume_ratio": 1.0,
        "prediction_volume_abs_shift": 0.0,
        "official_eval_rows": 10,
    }
    metrics_path, metrics_evidence = _write_bound_csv(
        analysis,
        "gbdt_v9_standalone_metrics.csv",
        metric_columns,
        [
            {**metric_base, "stage": "F2"},
            {**metric_base, "stage": "F3"},
            {
                **metric_base,
                "candidate_id": "C5",
                "candidate_run_id": "v9_lgb_full_interaction",
                "stage": "F3",
                "target": "SEALED_SENTINEL",
            },
            {
                **metric_base,
                "candidate_id": "",
                "candidate_run_id": "",
                "stage": "F3",
                "target": "UNIDENTIFIED_SENTINEL",
            },
        ],
    )
    migration_columns = evaluator._DIAGNOSTIC_FILE_SCHEMAS[
        "gbdt_v9_ficr_migration.csv"
    ]
    migration_base = {
        **identity,
        "target": "kpx_group_1",
        "before_unit_price": 0,
        "after_unit_price": 4,
        "error_direction": "under",
        "row_count": 8,
        "actual_mass": 1200.0,
        "settlement_delta_numerator": 4800.0,
    }
    migration_path, migration_evidence = _write_bound_csv(
        analysis,
        "gbdt_v9_ficr_migration.csv",
        migration_columns,
        [
            {**migration_base, "stage": "F2"},
            {**migration_base, "stage": "F3"},
            {
                **migration_base,
                "stage": "POOLED",
                "target": "POOLED_MIGRATION_SENTINEL",
            },
            {
                **migration_base,
                "candidate_id": "C5",
                "candidate_run_id": "v9_lgb_full_interaction",
                "stage": "F3",
                "target": "SEALED_MIGRATION_SENTINEL",
            },
            {
                **migration_base,
                "candidate_id": "",
                "candidate_run_id": "",
                "stage": "F3",
                "target": "UNIDENTIFIED_MIGRATION_SENTINEL",
            },
        ],
    )
    contract = json.loads((ROOT / "configs/gbdt_v9_contract.json").read_text())
    standalone_manifest_path = analysis / "gbdt_v9_standalone_summary.json"
    _write_signed_json(
        standalone_manifest_path,
        {
            "version": "gbdt_v9_standalone_summary_v1",
            **identity,
            "stages": ["F2", "F3"],
            "stage_access": stage_access,
            "contract_sha256": contract["config_sha256"],
            "diagnostic_manifest_sha256": "2" * 64,
            "files": {
                "gbdt_v9_standalone_metrics.csv": metrics_evidence,
                "gbdt_v9_ficr_migration.csv": migration_evidence,
            },
        },
    )
    audit_path = analysis / "gbdt_v9_execution_audit.json"
    _write_signed_json(
        audit_path,
        {
            "version": "gbdt_v9_execution_audit_v1",
            "scope": "TASK10_ALL_EXECUTION_ATTEMPTS",
            "count_semantics": "COMPLETED_FIT_LOWER_BOUND",
            "contract_sha256": contract["config_sha256"],
            "partial_attempts_excluded": True,
            "retained_completed_fits": {
                "generation_outer_fits": 36,
                "mos_auxiliary_prepromotion_fits": 12,
            },
            "discarded_completed_fit_lower_bounds": {
                "generation_outer_fits": 114,
                "mos_auxiliary_prepromotion_fits": 24,
            },
            "actual_execution_lower_bounds": {
                "generation_outer_fits": 150,
                "mos_auxiliary_prepromotion_fits": 36,
            },
            "evidence_basis": [
                "at least 114 discarded completed generation fits",
                "at least 24 discarded completed MOS fits",
            ],
        },
    )
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    budget_path = analysis / "gbdt_v9_budget_reconciliation.json"
    _write_signed_json(
        budget_path,
        {
            "version": "gbdt_v9_budget_reconciliation_v2",
            "status": "FAIL_EXECUTION_BUDGET_OVERRUN",
            "contract_sha256": contract["config_sha256"],
            "catalog_sha256": json.loads(
                (ROOT / "configs/gbdt_v9_candidate_catalog.json").read_text()
            )["config_sha256"],
            "execution_audit": {
                "path": "reports/analysis_runs/gbdt_v9_execution_audit.json",
                "sha256": file_sha256(audit_path),
                "size_bytes": audit_path.stat().st_size,
                "config_sha256": audit["config_sha256"],
            },
            "retained_reproducibility": {
                "artifact_runs": {
                    "executed": 4,
                    "maximum": 8,
                    "run_ids": [
                        "v9_lgb_full_interaction",
                        "v9_lgb_full_mos",
                        "v9_lgb_kma_compact",
                        "v9_lgb_native_replay",
                    ],
                },
                "generation_outer_fits": {
                    "executed": 36,
                    "maximum": 72,
                    "artifact_signatures": [
                        f"{index:064x}" for index in range(1, 34)
                    ],
                    "ablation_outer_fits": 3,
                    "ablation_sha256": "4" * 64,
                    "confirmation_outer_fits": 0,
                },
                "mos_auxiliary_prepromotion_fits": {
                    "executed": 12,
                    "maximum": 12,
                    "ledger_sha256": "5" * 64,
                    "reservation_ids": [
                        "6" * 64,
                        "7" * 64,
                        "8" * 64,
                    ],
                },
                "catboost_fits": 0,
                "xgboost_fits": 0,
            },
            "actual_execution_lower_bounds": {
                "count_semantics": "COMPLETED_FIT_LOWER_BOUND",
                "partial_attempts_excluded": True,
                "generation_outer_fits": {
                    "executed_lower_bound": 150,
                    "maximum": 72,
                    "retained_completed": 36,
                    "discarded_completed_lower_bound": 114,
                    "overrun_lower_bound": 78,
                    "over_budget": True,
                },
                "mos_auxiliary_prepromotion_fits": {
                    "executed_lower_bound": 36,
                    "maximum": 12,
                    "retained_completed": 12,
                    "discarded_completed_lower_bound": 24,
                    "overrun_lower_bound": 24,
                    "over_budget": True,
                },
            },
            "confirmation_sha256": None,
        },
    )
    _track(
        tracked,
        surface_path,
        forward_path,
        standalone_manifest_path,
        metrics_path,
        migration_path,
        audit_path,
        budget_path,
    )

    report_results.build_dashboard()

    run = _v9_run(tmp_path / "reports")
    assert run["lifecycle_status"] == "RUNNING"
    assert run["run_fit_counts"]["artifact_runs"]["executed"] == 4
    assert run["run_fit_counts"]["generation_outer_fits"]["executed"] == 36
    assert run["run_fit_counts"]["mos_auxiliary_prepromotion_fits"]["executed"] == 12
    assert run["budget_status"] == "FAIL_EXECUTION_BUDGET_OVERRUN"
    assert run["actual_execution_lower_bounds"]["generation_outer_fits"][
        "executed_lower_bound"
    ] == 150
    assert run["actual_execution_lower_bounds"][
        "mos_auxiliary_prepromotion_fits"
    ]["executed_lower_bound"] == 36
    rendered = json.dumps(
        {"metrics": run["standalone_metrics"], "migration": run["ficr_migration"]}
    )
    assert "SEALED_SENTINEL" not in rendered
    assert "UNIDENTIFIED_SENTINEL" not in rendered
    assert "SEALED_MIGRATION_SENTINEL" not in rendered
    assert "UNIDENTIFIED_MIGRATION_SENTINEL" not in rendered
    assert "POOLED_MIGRATION_SENTINEL" in rendered
    access = {row["run_id"]: row for row in run["candidate_access"]}
    assert access["v9_lgb_native_replay"]["role"] == "TRAINING_SURFACE_CONTROL"
    assert access["v9_lgb_native_replay"]["f3_access"] == "OPEN_CONTROL"
    assert access["v9_lgb_official_only_control"]["f3_access"] == "SEALED"
    assert access["v9_lgb_kma_compact"]["f3_access"] == "OPEN"
    assert access["v9_lgb_full_mos"]["f3_access"] == "OPEN_CONDITIONAL"


@pytest.mark.parametrize(
    ("terminal_state", "gates"),
    [
        (
            "CLOSED_NATIVE_REPLAY_FAILED",
            {
                "surface": "CLOSED_NATIVE_REPLAY_FAILED",
                "native_replay": "FAIL",
                "source_fusion": "NOT_RUN",
                "f3_confirmation": "NOT_RUN",
                "portfolio": "NOT_RUN",
                "confirmation": "NOT_RUN",
                "provenance": "NOT_RUN",
            },
        ),
        (
            "CLOSED_NO_SOURCE_FUSION_GAIN",
            {
                "surface": "RETAIN_C0_TRAINING_SURFACE",
                "native_replay": "PASS",
                "source_fusion": "FAIL",
                "f3_confirmation": "NOT_RUN",
                "portfolio": "NOT_RUN",
                "confirmation": "NOT_RUN",
                "provenance": "NOT_RUN",
            },
        ),
        (
            "CLOSED_NO_F3_CONFIRMATION",
            {
                "surface": "RETAIN_C0_TRAINING_SURFACE",
                "native_replay": "PASS",
                "source_fusion": "PASS",
                "f3_confirmation": "FAIL",
                "portfolio": "NOT_RUN",
                "confirmation": "NOT_RUN",
                "provenance": "NOT_RUN",
            },
        ),
        (
            "CLOSED_NO_ENSEMBLE_GAIN",
            {
                "surface": "RETAIN_C0_TRAINING_SURFACE",
                "native_replay": "PASS",
                "source_fusion": "PASS",
                "f3_confirmation": "PASS",
                "portfolio": "CLOSED_NO_ENSEMBLE_GAIN",
                "confirmation": "NOT_RUN",
                "provenance": "NOT_RUN",
            },
        ),
        (
            "HOLD_PROVENANCE",
            {
                "surface": "RETAIN_C0_TRAINING_SURFACE",
                "native_replay": "PASS",
                "source_fusion": "PASS",
                "f3_confirmation": "PASS",
                "portfolio": "PROMOTE_V9_LGB_SLOT",
                "confirmation": "PASS",
                "provenance": "HOLD_PROVENANCE",
            },
        ),
        (
            "PROMOTE_V9_LGB_SLOT",
            {
                "surface": "RETAIN_C0_TRAINING_SURFACE",
                "native_replay": "PASS",
                "source_fusion": "PASS",
                "f3_confirmation": "PASS",
                "portfolio": "PROMOTE_V9_LGB_SLOT",
                "confirmation": "PASS",
                "provenance": "PASS",
            },
        ),
    ],
)
def test_v9_dashboard_completes_only_for_exact_tracked_closeout_states(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    terminal_state: str,
    gates: dict[str, str],
) -> None:
    analysis, tracked = _configure_secure_dashboard(tmp_path, monkeypatch)
    surface_path = _production_surface(
        analysis,
        replay_status=(
            "FAIL" if terminal_state == "CLOSED_NATIVE_REPLAY_FAILED" else "PASS"
        ),
    )
    upstream_paths = [surface_path]
    evidence_overrides: dict[str, dict] = {}
    if terminal_state != "CLOSED_NATIVE_REPLAY_FAILED":
        forward_path, stage_access = _production_forward(
            analysis,
            source_pass=terminal_state != "CLOSED_NO_SOURCE_FUSION_GAIN",
        )
        upstream_paths.append(forward_path)
        evidence_overrides["source_fusion"] = (
            report_results._v9_source_fusion_component(
                json.loads(forward_path.read_text(encoding="utf-8")),
                json.loads(
                    (ROOT / "configs/gbdt_v9_contract.json").read_text()
                ),
            )
        )
    if terminal_state not in {
        "CLOSED_NATIVE_REPLAY_FAILED",
        "CLOSED_NO_SOURCE_FUSION_GAIN",
    }:
        upstream_paths.extend(
            _production_standalone_summaries(analysis, stage_access)
        )
    if terminal_state in {
        "CLOSED_NO_ENSEMBLE_GAIN",
        "HOLD_PROVENANCE",
        "PROMOTE_V9_LGB_SLOT",
    }:
        portfolio_status = gates["portfolio"]
        upstream_paths.extend(
            _production_portfolio_summaries(
                analysis, status=portfolio_status
            )
        )
        confirmation_status = (
            "NOT_RUN_UPSTREAM_CLOSED"
            if terminal_state == "CLOSED_NO_ENSEMBLE_GAIN"
            else "PASS"
        )
        confirmation_path = _production_confirmation(
            analysis,
            status=confirmation_status,
            outer_fit_count=(0 if confirmation_status.startswith("NOT_RUN") else 3),
        )
        confirmation = json.loads(confirmation_path.read_text(encoding="utf-8"))
        upstream_paths.append(confirmation_path)
        budget_path = _production_budget(
            analysis,
            confirmation_sha256=confirmation["config_sha256"],
            confirmation_outer_fits=confirmation["outer_fit_count"],
            confirmation_run=confirmation_status == "PASS",
        )
        upstream_paths.append(analysis / "gbdt_v9_execution_audit.json")
        upstream_paths.append(budget_path)
        evidence_overrides["portfolio"] = {
            "status": portfolio_status,
            **_C2_SELECTED_IDENTITY,
            "task7_evidence_sha256": "2" * 64,
        }
        evidence_overrides["confirmation"] = (
            confirmation
            if confirmation_status == "PASS"
            else {
                "status": "NOT_RUN",
                "artifact_status": "NOT_RUN_UPSTREAM_CLOSED",
                "artifact_sha256": confirmation["config_sha256"],
            }
        )
    if terminal_state in {"HOLD_PROVENANCE", "PROMOTE_V9_LGB_SLOT"}:
        provenance_status = gates["provenance"]
        phase0_paths, provenance = _production_phase0_and_provenance(
            analysis, status=provenance_status
        )
        upstream_paths.extend(phase0_paths)
        evidence_overrides["provenance"] = provenance
    closeout_path, manifest_path = _write_closeout_bundle(
        analysis,
        terminal_state=terminal_state,
        gates=gates,
        upstream_paths=upstream_paths,
        final_refit_authorized=terminal_state == "PROMOTE_V9_LGB_SLOT",
        evidence_overrides=evidence_overrides,
    )
    _track(tracked, *upstream_paths, closeout_path, manifest_path)

    report_results.build_dashboard()

    run = _v9_run(tmp_path / "reports")
    assert run["lifecycle_status"] == "COMPLETE"
    assert run["terminal_state"] == terminal_state


def test_v9_colab_aliases_are_explicit_single_commands() -> None:
    module = _load_colab_train()
    expected = {
        "v9-phase0": [
            "python",
            "audit_gbdt_v9_sources.py",
            "--root",
            ".",
            "--write-config",
            "configs/gbdt_v9_feature_manifest.json",
            "--report-dir",
            "reports/analysis_runs",
        ],
        "v9-controls": [
            "python",
            "train_gbdt_v9.py",
            "--candidates",
            "C0",
            "C1",
            "--folds",
            "F1",
            "--output-root",
            "reports/artifacts",
        ],
        "v9-source": [
            "python",
            "train_gbdt_v9.py",
            "--candidates",
            "C2",
            "C3",
            "C4",
            "--folds",
            "F1",
            "--surface-control-from",
            "reports/analysis_runs/gbdt_v9_surface_decision.json",
            "--output-root",
            "reports/artifacts",
        ],
        "v9-interaction": [
            "python",
            "train_gbdt_v9.py",
            "--candidates",
            "C5",
            "--folds",
            "F1",
            "--surface-control-from",
            "reports/analysis_runs/gbdt_v9_surface_decision.json",
            "--output-root",
            "reports/artifacts",
        ],
        "v9-mos": [
            "python",
            "mos_gbdt_v9.py",
            "--forward-selection",
            "reports/analysis_runs/gbdt_v9_forward_selection.json",
            "--surface-control-from",
            "reports/analysis_runs/gbdt_v9_surface_decision.json",
            "--fold",
            "F3",
            "--output-root",
            "reports/artifacts/gbdt_v9_c6_mos",
        ],
        "v9-compose": [
            "python",
            "compose_gbdt_v9.py",
            "--selection",
            "reports/analysis_runs/gbdt_v9_forward_selection.json",
            "--report-dir",
            "reports/analysis_runs",
        ],
        "v9-confirmation": [
            "python",
            "confirm_gbdt_v9.py",
            "--seed",
            "20260719",
            "--report-dir",
            "reports/analysis_runs",
        ],
        "v9-closeout": [
            "python",
            "closeout_gbdt_v9.py",
            "--report-dir",
            "reports/analysis_runs",
        ],
    }
    assert set(module.V9_PHASE_COMMANDS) == set(expected)
    assert "v9-run-all" not in module.V9_PHASE_COMMANDS
    for alias, command in expected.items():
        assert module.expand_command_alias([alias]) == command
        assert "&&" not in command and ";" not in command
        with pytest.raises(ValueError, match="trailing arguments"):
            module.expand_command_alias([alias, "--unsafe-chain"])


def test_v9_colab_aliases_require_report_round_trip_prerequisites() -> None:
    module = _load_colab_train()
    for alias in module.V9_PHASE_COMMANDS:
        with pytest.raises(ValueError, match="--include-reports"):
            module.validate_v9_phase_transfer(
                alias, include_reports=False, merge_results=True
            )
        with pytest.raises(ValueError, match="--merge-results"):
            module.validate_v9_phase_transfer(
                alias, include_reports=True, merge_results=False
            )
        module.validate_v9_phase_transfer(
            alias, include_reports=True, merge_results=True
        )


def test_v9_readme_and_dashboard_docs_link_frozen_sources() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    usage = (ROOT / "docs/dashboard_usage.md").read_text(encoding="utf-8")
    for path in (
        "docs/superpowers/specs/2026-07-19-gbdt-v9-feature-level-multi-nwp-fusion-design.md",
        "docs/superpowers/plans/2026-07-19-gbdt-v9-feature-level-multi-nwp-fusion.md",
        "reports/analysis_runs/gbdt_v9_closeout.md",
    ):
        assert path in readme
    for token in (
        "GBDT V9 Feature-Level Multi-NWP Fusion",
        "not run",
        "gbdt_v9_surface_decision.json",
        "gbdt_v9_standalone_metrics.csv",
        "gbdt_v9_portfolio_metrics.csv",
        "gbdt_v9_ficr_migration.csv",
        "v9-phase0",
        "v9-controls",
        "v9-source",
        "v9-interaction",
        "v9-mos",
        "v9-compose",
        "v9-confirmation",
        "v9-closeout",
        "--include-reports",
        "--merge-results",
    ):
        assert token in usage


def test_v9_dashboard_renderer_uses_real_svg_charts() -> None:
    source = (ROOT / "report_results.py").read_text(encoding="utf-8")
    renderer = source.split("function renderGbdtV9Lifecycle(run) {{", 1)[1].split(
        "function renderG3VersionA(run) {{", 1
    )[0]

    for element_id in (
        "analysisRegimeDistributionChart",
        "analysisGenerationByRegimeChart",
        "analysisCorrelationChart",
        "analysisPowerCurveChart",
    ):
        assert f"renderBarChart(document.getElementById('{element_id}')" in renderer
        assert (
            f"document.getElementById('{element_id}').innerHTML = recordTable"
            not in renderer
        )
    assert "C1 vs C0 target score delta" in renderer
    assert "C5 standalone score delta" in renderer
    assert "C6 fixed-slot portfolio delta" in renderer
    assert "C6 hard-cohort guard delta" in renderer


def test_v9_dashboard_report_summarizes_decision_evidence() -> None:
    report = report_results._v9_dashboard_report_markdown(
        surface={
            "status": "RETAIN_C0_TRAINING_SURFACE",
            "deltas": {
                "official_total": 0.001220192,
                "ficr": 0.001901622,
                "one_minus_nmae": 0.000538762,
            },
            "target_deltas": {
                "kpx_group_1": 0.008343931,
                "kpx_group_2": -0.000730230,
                "kpx_group_3": -0.005588554,
            },
        },
        standalone=[
            {
                "stage": "F2",
                "target": "ALL",
                "official_score_delta": 0.006433759,
                "official_ficr_delta": 0.010077408,
            },
            {
                "stage": "F3",
                "target": "ALL",
                "official_score_delta": -0.001773720,
                "official_ficr_delta": -0.003524713,
            },
        ],
        portfolio=[
            {
                "scope": "POOLED",
                "name": "F2+F3",
                "official_score_delta": 0.002853574,
                "official_ficr_delta": 0.005017231,
                "passed": True,
            },
            {
                "scope": "HARD_COHORT",
                "name": "g2_2023_12",
                "official_score_delta": -0.003060650,
                "official_ficr_delta": -0.007186825,
                "passed": False,
            },
        ],
        migration=[
            {
                "stage": "F2",
                "settlement_delta_numerator": 1200.0,
                "actual_mass": 400.0,
            },
            {
                "stage": "F3",
                "settlement_delta_numerator": -300.0,
                "actual_mass": 100.0,
            },
        ],
        budget_status="FAIL_EXECUTION_BUDGET_OVERRUN",
        terminal_state="CLOSED_NO_ENSEMBLE_GAIN",
    )

    for token in (
        "# GBDT V9 상세 결과 리포트",
        "## 1. 실험 목적",
        "## 2. 단계별 결과",
        "+0.006434",
        "-0.001774",
        "+0.002854",
        "+0.005017",
        "g2_2023_12",
        "-0.003061",
        "CLOSED_NO_ENSEMBLE_GAIN",
        "FAIL_EXECUTION_BUDGET_OVERRUN",
    ):
        assert token in report
