from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest

import report_results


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


def _write_v9_summaries(analysis: Path, *, closeout: bool) -> None:
    _write_json(
        analysis / "gbdt_v9_integrity_audit.json",
        {"status": "PASS", "created_at_utc": "2026-07-19 01:00:00 UTC"},
    )
    _write_json(
        analysis / "gbdt_v9_surface_decision.json",
        {
            "status": "RETAIN_C0_TRAINING_SURFACE",
            "selected_candidate_id": "C0",
            "selected_run_id": "v9_lgb_native_replay",
            "replay": {"status": "PASS"},
        },
    )
    _write_json(
        analysis / "gbdt_v9_forward_selection.json",
        {
            "f2_selection": {
                "selected_candidate_id": "C2",
                "selected_run_id": "v9_lgb_kma_compact",
            },
            "f3_selection": {
                "selected_candidate_id": "C2",
                "selected_run_id": "v9_lgb_kma_compact",
            },
            "stage_access": {
                "catalog_run_ids": [
                    "v9_lgb_kma_compact",
                    "v9_lgb_kma_gefs",
                    "v9_lgb_full_source",
                    "v9_lgb_full_interaction",
                ],
                "f1_selected_run_id": "v9_lgb_kma_compact",
                "pooled_f1_f2_selected_run_id": "v9_lgb_kma_compact",
            },
            "run_budget": {
                "artifact_runs": 4,
                "generation_outer_fits": 36,
                "mos_auxiliary_prepromotion_fits": 0,
            },
        },
    )
    pd.DataFrame(
        [
            {
                "stage": "F2",
                "target": "ALL",
                "candidate_run_id": "v9_lgb_kma_compact",
                "official_score_delta": 0.001,
            },
            {
                "stage": "F3",
                "target": "ALL",
                "candidate_run_id": "v9_lgb_kma_compact",
                "official_score_delta": 0.002,
            },
            {
                "stage": "F3",
                "target": "SEALED_SENTINEL",
                "candidate_run_id": "v9_lgb_full_interaction",
                "official_score_delta": 99.0,
            },
        ]
    ).to_csv(analysis / "gbdt_v9_standalone_metrics.csv", index=False)
    pd.DataFrame(
        [
            {
                "target": "kpx_group_1",
                "before_unit_price": 0,
                "after_unit_price": 4,
                "error_direction": "under",
                "row_count": 8,
                "actual_mass": 1200.0,
                "settlement_delta_numerator": 4800.0,
            }
        ]
    ).to_csv(analysis / "gbdt_v9_ficr_migration.csv", index=False)
    pd.DataFrame(
        [
            {
                "scope": "POOLED",
                "name": "F2+F3",
                "selected_candidate_run_id": "v9_lgb_kma_compact",
                "official_score_delta": 0.0004,
                "passed": True,
            }
        ]
    ).to_csv(analysis / "gbdt_v9_portfolio_metrics.csv", index=False)
    _write_json(
        analysis / "gbdt_v9_confirmation.json",
        {"status": "PASS", "outer_fit_count": 0},
    )
    if closeout:
        (analysis / "gbdt_v9_closeout.md").write_text(
            "# GBDT V9 Closeout\n\n"
            "Terminal state: `HOLD_PROVENANCE`\n"
            "Final refit authorized: NO\n"
            "Submission written: NO\n",
            encoding="utf-8",
        )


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
    analysis = _configure_dashboard(tmp_path, monkeypatch)
    _write_v9_summaries(analysis, closeout=False)

    report_results.build_dashboard()

    run = _v9_run(tmp_path / "reports")
    assert run["lifecycle_status"] == "RUNNING"
    assert run["surface_decision"]["status"] == "RETAIN_C0_TRAINING_SURFACE"
    assert run["run_fit_counts"]["artifact_runs"]["executed"] == 4
    assert run["run_fit_counts"]["generation_outer_fits"]["executed"] == 36
    assert run["terminal_state"] == "not run"
    assert run["standalone_metrics"]
    assert not any(
        row.get("target") == "SEALED_SENTINEL"
        for row in run["standalone_metrics"]
    )
    access = {row["run_id"]: row for row in run["candidate_access"]}
    assert access["v9_lgb_kma_compact"]["f3_access"] == "OPEN"
    assert access["v9_lgb_full_interaction"]["f3_access"] == "SEALED"
    assert all(
        Path(path).suffix in {".json", ".csv", ".md"}
        and "reports/artifacts" not in path
        and ".parquet" not in path
        for path in run["artifact_sources"].values()
    )
    assert run["freshness"]["available_source_count"] == 7
    assert run["caveats"]


def test_v9_closeout_sets_complete_lifecycle_and_terminal_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    analysis = _configure_dashboard(tmp_path, monkeypatch)
    _write_v9_summaries(analysis, closeout=True)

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
        "v9-closeout",
    ):
        assert token in usage
