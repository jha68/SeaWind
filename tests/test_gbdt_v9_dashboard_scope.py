from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest

import compose_gbdt_v9 as composer
import evaluate_gbdt_v9 as evaluator
import report_results
from gbdt_v9 import canonical_sha256
from train_gbdt_backbone_v3 import file_sha256


ROOT = Path(__file__).resolve().parents[1]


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
) -> tuple[Path, set[Path]]:
    analysis = _configure_dashboard(tmp_path, monkeypatch)
    for name in (
        "gbdt_v9_contract.json",
        "gbdt_v9_candidate_catalog.json",
        "gbdt_v9_final_feature_schema.json",
    ):
        (tmp_path / "configs" / name).write_bytes(
            (ROOT / "configs" / name).read_bytes()
        )
    tracked: set[Path] = set()
    monkeypatch.setattr(
        report_results,
        "_v9_is_git_indexed",
        lambda path: Path(path).resolve() in tracked,
        raising=False,
    )
    return analysis, tracked


def _track(tracked: set[Path], *paths: Path) -> None:
    tracked.update(path.resolve() for path in paths)


def _write_signed_json(path: Path, payload: dict) -> dict:
    signed = dict(payload)
    signed["config_sha256"] = canonical_sha256(signed)
    _write_json(path, signed)
    return signed


def _production_surface(analysis: Path) -> Path:
    contract = json.loads((ROOT / "configs/gbdt_v9_contract.json").read_text())
    return_path = analysis / "gbdt_v9_surface_decision.json"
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


def _production_forward(analysis: Path) -> tuple[Path, dict]:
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
        "ranking": [["C2", 0.001, 0.001, 0.0, 48, 2]],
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
    frame = pd.DataFrame(rows).loc[:, columns]
    frame.to_csv(path, index=False)
    return path, {
        "path": f"reports/analysis_runs/{name}",
        "sha256": file_sha256(path),
        "size_bytes": path.stat().st_size,
        "row_count": len(frame),
        "columns": list(columns),
    }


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
    surface_path = _production_surface(analysis)
    closeout_path = analysis / "gbdt_v9_closeout.md"
    closeout_path.write_text(
        "# GBDT V9 Closeout\n\n"
        "Terminal state: `HOLD_PROVENANCE`\n"
        "Final refit authorized: NO\n"
        "Submission written: NO\n"
        "Provenance gate: PASS\n"
        "Confirmation gate: PASS\n"
        f"Evidence SHA-256: `{'8' * 64}`\n",
        encoding="utf-8",
    )
    _track(tracked, surface_path, closeout_path)

    report_results.build_dashboard()

    run = _v9_run(tmp_path / "reports")
    html = (tmp_path / "reports/dashboard.html").read_text(encoding="utf-8")
    assert run["lifecycle_status"] == "COMPLETE"
    assert run["terminal_state"] == "HOLD_PROVENANCE"
    assert run["closeout_markdown"].startswith("# GBDT V9 Closeout")
    for token in (
        "GBDT V9 Feature-Level Multi-NWP Fusion",
        "Lifecycle status",
        "Training surface decision",
        "Standalone LightGBM metrics",
        "Fixed-slot portfolio metrics",
        "FiCR migration",
        "Run / fit counts",
        "Terminal state",
        "Candidate access stage",
        "Freshness and caveats",
    ):
        assert token in html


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
    budget_path = analysis / "gbdt_v9_budget_reconciliation.json"
    _write_signed_json(
        budget_path,
        {
            "version": "gbdt_v9_budget_reconciliation_v1",
            "status": "PASS",
            "contract_sha256": contract["config_sha256"],
            "catalog_sha256": json.loads(
                (ROOT / "configs/gbdt_v9_candidate_catalog.json").read_text()
            )["config_sha256"],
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
        budget_path,
    )

    report_results.build_dashboard()

    run = _v9_run(tmp_path / "reports")
    assert run["lifecycle_status"] == "RUNNING"
    assert run["run_fit_counts"]["artifact_runs"]["executed"] == 4
    assert run["run_fit_counts"]["generation_outer_fits"]["executed"] == 36
    assert run["run_fit_counts"]["mos_auxiliary_prepromotion_fits"]["executed"] == 12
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
    "terminal_state",
    json.loads((ROOT / "configs/gbdt_v9_contract.json").read_text())[
        "closure_states"
    ],
)
def test_v9_dashboard_completes_only_for_exact_tracked_closeout_states(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, terminal_state: str
) -> None:
    analysis, tracked = _configure_secure_dashboard(tmp_path, monkeypatch)
    surface_path = _production_surface(analysis)
    closeout_path = analysis / "gbdt_v9_closeout.md"
    closeout_path.write_text(
        "# GBDT V9 Closeout\n\n"
        f"Terminal state: `{terminal_state}`\n"
        f"Final refit authorized: {'YES' if terminal_state == 'PROMOTE_V9_LGB_SLOT' else 'NO'}\n"
        "Submission written: NO\n"
        "Provenance gate: PASS\n"
        "Confirmation gate: PASS\n"
        f"Evidence SHA-256: `{'7' * 64}`\n",
        encoding="utf-8",
    )
    _track(tracked, surface_path, closeout_path)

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
