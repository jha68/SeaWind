import json
import hashlib
from pathlib import Path

import pandas as pd

import report_results


def _configure_dashboard(tmp_path: Path, monkeypatch) -> tuple[Path, Path]:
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
    monkeypatch.setattr(report_results, "CONFIG_DIR", configs, raising=False)
    monkeypatch.setattr(
        report_results, "MANIFEST_PATH", reports / "results_manifest.json"
    )
    monkeypatch.setattr(report_results, "DASHBOARD_PATH", reports / "dashboard.html")
    return analysis, configs


def _g3a_run(reports: Path) -> dict:
    payload = json.loads((reports / "results_manifest.json").read_text())
    return next(
        row
        for row in payload["runs"]
        if row.get("analysis_type") == "gbdt_g3_version_a"
    )


def _write_g3a_publication_manifest(
    root: Path, closeout: dict[str, object]
) -> None:
    analysis = root / "reports/analysis_runs"
    configs = root / "configs"
    authorization = {
        "submission_authorized": False,
        "final_action": "BLOCKED_PROVENANCE",
    }
    closeout["authorization"] = authorization
    closeout["information_submission"] = []
    closeout["information_queue_size"] = 0
    paths = {
        "analytical_manifest": configs / "gbdt_g3_version_a_artifact_manifest.json",
        "authorization_decision": analysis
        / "gbdt_g3_version_a_authorization_decision.json",
        "terminal_closeout": analysis / "gbdt_g3_version_a_closeout.json",
        "information_queue": analysis
        / "gbdt_g3_version_a_information_queue.json",
        "changed_target_proof": analysis
        / "gbdt_g3_version_a_a4_changed_target_proof.json",
    }
    paths["analytical_manifest"].write_text("{}", encoding="utf-8")
    paths["authorization_decision"].write_text(
        json.dumps(authorization), encoding="utf-8"
    )
    paths["terminal_closeout"].write_text(json.dumps(closeout), encoding="utf-8")
    paths["information_queue"].write_text(
        json.dumps({"queue": [], "queue_size": 0}), encoding="utf-8"
    )
    paths["changed_target_proof"].write_text("{}", encoding="utf-8")
    manifest = {
        "version": "gbdt_g3_version_a_publication_manifest_v1",
        "artifacts": [
            {
                "role": role,
                "path": path.relative_to(root).as_posix(),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
            for role, path in paths.items()
        ],
        "open_meteo_forbidden": True,
    }
    (configs / "gbdt_g3_version_a_publication_manifest.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )


def test_dashboard_shows_planned_when_g3a_artifacts_are_absent(
    tmp_path, monkeypatch
) -> None:
    _configure_dashboard(tmp_path, monkeypatch)

    report_results.build_dashboard()

    run = _g3a_run(tmp_path / "reports")
    assert run["lifecycle_status"] == "PLANNED"
    assert run["replay_metrics"] == []
    assert run["source_attribution"] == []
    assert run["package_controls"] == []
    assert run["forward_selection"] == []
    assert run["submission"] == {
        "eligible": False,
        "reason": "BLOCKED_PROVENANCE",
    }
    assert not list((tmp_path / "reports/analysis_runs").glob("gbdt_g3_version_a*"))


def test_dashboard_shows_running_after_catalog_freeze_without_results(
    tmp_path, monkeypatch
) -> None:
    _, configs = _configure_dashboard(tmp_path, monkeypatch)
    (configs / "gbdt_g3_version_a_catalog.json").write_text("{}", encoding="utf-8")

    report_results.build_dashboard()

    run = _g3a_run(tmp_path / "reports")
    assert run["lifecycle_status"] == "RUNNING"
    assert run["artifact_progress"]["available"] == 0


def test_dashboard_loads_replay_attribution_package_and_forward_tables(
    tmp_path, monkeypatch
) -> None:
    analysis, configs = _configure_dashboard(tmp_path, monkeypatch)
    (configs / "gbdt_g3_version_a_catalog.json").write_text("{}", encoding="utf-8")
    pd.DataFrame(
        [
            {
                "family": "lightgbm",
                "run_id": "g3a_lgb_native_replay",
                "replay_status": "EXACT_REPLAY",
            }
        ]
    ).to_csv(analysis / "gbdt_g3_version_a_replay_metrics.csv", index=False)
    pd.DataFrame(
        [
            {
                "run_id": "g3a_lgb_both_ecmwf_det",
                "candidate_kind": "ATOMIC",
                "official_score_delta": 0.0012,
            },
            {
                "run_id": "g3a_lgb_both_full_ext",
                "candidate_kind": "PACKAGE_CONTROL",
                "official_score_delta": 0.0015,
            },
        ]
    ).to_csv(analysis / "gbdt_g3_version_a_atomic_metrics.csv", index=False)
    pd.DataFrame(
        [
            {
                "evaluation_fold": "F2",
                "selection_folds": "F1",
                "selected_block": "det",
            }
        ]
    ).to_csv(analysis / "gbdt_g3_version_a_forward_selection.csv", index=False)
    pd.DataFrame(
        [{"family": "catboost", "run_id": "g3a_cat_direct", "gate": "PASS"}]
    ).to_csv(analysis / "gbdt_g3_version_a_family_metrics.csv", index=False)
    pd.DataFrame(
        [
            {
                "composition": "cat_only",
                "fixed_slot_delta": 0.0004,
                "gate": "PASS",
            }
        ]
    ).to_csv(analysis / "gbdt_g3_version_a_composition_metrics.csv", index=False)
    (analysis / "gbdt_g3_version_a_decision.json").write_text(
        json.dumps(
            {
                "status": "COMPLETE",
                "final_decision": "PROMOTE_LOCAL_ONLY",
                "selected_composition": "cat_only",
                "submission_authorized": False,
                "submission_block_reason": "BLOCKED_PROVENANCE",
            }
        ),
        encoding="utf-8",
    )

    report_results.build_dashboard()

    run = _g3a_run(tmp_path / "reports")
    assert run["lifecycle_status"] == "COMPLETE"
    assert [row["run_id"] for row in run["replay_metrics"]] == [
        "g3a_lgb_native_replay"
    ]
    assert [row["run_id"] for row in run["source_attribution"]] == [
        "g3a_lgb_both_ecmwf_det"
    ]
    assert [row["run_id"] for row in run["package_controls"]] == [
        "g3a_lgb_both_full_ext"
    ]
    assert run["forward_selection"][0]["selected_block"] == "det"
    assert run["family_transfer"][0]["family"] == "catboost"
    assert run["fixed_slot_composition"][0]["composition"] == "cat_only"
    assert run["selected_composition"] == "cat_only"
    assert run["submission"]["reason"] == "BLOCKED_PROVENANCE"


def test_dashboard_prefers_a6_closeout_and_exposes_a5_confirmation(
    tmp_path, monkeypatch
) -> None:
    analysis, configs = _configure_dashboard(tmp_path, monkeypatch)
    (configs / "gbdt_g3_version_a_catalog.json").write_text("{}", encoding="utf-8")
    pd.DataFrame(
        [
            {
                "candidate_id": "g3a_cat_diversity_confirm_seed_20260718",
                "portfolio_score_delta": -0.00003,
                "portfolio_ficr_delta": -0.00026,
                "gate": "FAIL_POOLED_SCORE",
            }
        ]
    ).to_csv(
        analysis / "gbdt_g3_version_a_confirmation_metrics.csv", index=False
    )
    pd.DataFrame(
        [
            {
                "candidate_id": "g3a_cat_diversity_confirm_seed_20260718",
                "score_positive_rate": 0.488,
            }
        ]
    ).to_csv(
        analysis / "gbdt_g3_version_a_confirmation_bootstrap.csv", index=False
    )
    (analysis / "gbdt_g3_version_a_confirmation_decision.json").write_text(
        json.dumps(
            {
                "status": "A5_COMPLETE",
                "final_decision": "HOLD_LOCAL_ONLY",
                "submission_authorized": False,
                "submission_block_reason": "BLOCKED_PROVENANCE",
            }
        ),
        encoding="utf-8",
    )
    closeout = {
        "status": "A6_COMPLETE",
        "lifecycle_status": "COMPLETE",
        "final_decision": "HOLD_LOCAL_ONLY",
        "selected_composition": None,
        "submission_authorized": False,
        "submission_block_reason": "BLOCKED_CONFIRMATION_AND_PROVENANCE",
        "final_action": "BLOCKED_PROVENANCE",
    }
    _write_g3a_publication_manifest(tmp_path, closeout)

    report_results.build_dashboard()

    run = _g3a_run(tmp_path / "reports")
    assert run["lifecycle_status"] == "COMPLETE"
    assert run["final_decision"] == "HOLD_LOCAL_ONLY"
    assert run["selected_composition"] is None
    assert run["confirmation_metrics"][0]["gate"] == "FAIL_POOLED_SCORE"
    assert run["confirmation_bootstrap"][0]["score_positive_rate"] == "0.488"
    assert run["a5_decision"]["status"] == "A5_COMPLETE"
    assert run["decision"]["status"] == "A6_COMPLETE"
    assert run["submission"] == {
        "eligible": False,
        "reason": "BLOCKED_CONFIRMATION_AND_PROVENANCE",
    }


def test_dashboard_fails_closed_when_published_closeout_hash_is_stale(
    tmp_path, monkeypatch
) -> None:
    analysis, configs = _configure_dashboard(tmp_path, monkeypatch)
    (configs / "gbdt_g3_version_a_catalog.json").write_text("{}", encoding="utf-8")
    closeout = {
        "status": "A6_COMPLETE",
        "lifecycle_status": "COMPLETE",
        "final_decision": "HOLD_LOCAL_ONLY",
        "selected_composition": None,
        "submission_authorized": False,
        "submission_block_reason": "BLOCKED_PROVENANCE",
        "final_action": "BLOCKED_PROVENANCE",
    }
    _write_g3a_publication_manifest(tmp_path, closeout)
    (analysis / "gbdt_g3_version_a_closeout.json").write_text(
        json.dumps({**closeout, "submission_authorized": True}), encoding="utf-8"
    )

    report_results.build_dashboard()

    run = _g3a_run(tmp_path / "reports")
    assert run["final_decision"] == "BLOCKED_INCONSISTENT_CLOSEOUT"
    assert run["submission"] == {
        "eligible": False,
        "reason": "BLOCKED_INCONSISTENT_CLOSEOUT",
    }


def test_dashboard_fails_closed_when_published_closeout_is_missing(
    tmp_path, monkeypatch
) -> None:
    analysis, configs = _configure_dashboard(tmp_path, monkeypatch)
    (configs / "gbdt_g3_version_a_catalog.json").write_text("{}", encoding="utf-8")
    closeout = {
        "status": "A6_COMPLETE",
        "lifecycle_status": "COMPLETE",
        "final_decision": "HOLD_LOCAL_ONLY",
        "selected_composition": None,
        "submission_authorized": False,
        "submission_block_reason": "BLOCKED_PROVENANCE",
        "final_action": "BLOCKED_PROVENANCE",
    }
    _write_g3a_publication_manifest(tmp_path, closeout)
    (analysis / "gbdt_g3_version_a_closeout.json").unlink()

    report_results.build_dashboard()

    run = _g3a_run(tmp_path / "reports")
    assert run["final_decision"] == "BLOCKED_INCONSISTENT_CLOSEOUT"
    assert run["submission"]["eligible"] is False


def test_dashboard_has_g3a_renderer_dispatch_and_documentation_links() -> None:
    source = Path("report_results.py").read_text(encoding="utf-8")
    for token in (
        "G3 Version A",
        "source attribution",
        "family transfer",
        "fixed-slot composition",
        "information submission",
        "function renderG3VersionA(run)",
        "run.analysis_type === 'gbdt_g3_version_a'",
        "portfolio_score_delta",
        "forward-nested Cat+LGB",
        "A5 confirmation",
        "confirmation_metrics",
    ):
        assert token in source

    usage = Path("docs/dashboard_usage.md").read_text(encoding="utf-8")
    readme = Path("README.md").read_text(encoding="utf-8")
    assert "gbdt_g3_version_a" in usage
    assert "G3 External Upgrade Version A" in usage
    assert "gbdt_g3_version_a_report_ko.md" in usage
    assert "g3-external-upgrade-version-a-design.md" in readme
    assert "dashboard_usage.md" in readme

    report = Path("reports/gbdt_g3_version_a_report_ko.md").read_text(
        encoding="utf-8"
    )
    assert report.startswith("# G3 External Upgrade Version A 결과 보고서")
    assert "gbdt_g3_version_a_family_metrics.csv" in report


def test_dashboard_appends_forward_interaction_to_package_controls(
    tmp_path, monkeypatch
) -> None:
    analysis, configs = _configure_dashboard(tmp_path, monkeypatch)
    (configs / "gbdt_g3_version_a_catalog.json").write_text("{}", encoding="utf-8")
    pd.DataFrame([{"run_id": "atomic"}]).to_csv(
        analysis / "gbdt_g3_version_a_atomic_metrics.csv", index=False
    )
    pd.DataFrame([{"run_id": "full", "package_gate": "PASS"}]).to_csv(
        analysis / "gbdt_g3_version_a_package_metrics.csv", index=False
    )
    pd.DataFrame(
        [{"run_id": "forward", "interaction_gate": "FAIL_HARD_COHORT"}]
    ).to_csv(
        analysis / "gbdt_g3_version_a_interaction_metrics.csv", index=False
    )

    report_results.build_dashboard()

    run = _g3a_run(tmp_path / "reports")
    assert [row["run_id"] for row in run["package_controls"]] == [
        "full",
        "forward",
    ]
    assert run["artifact_progress"]["available"] == 3


def test_dashboard_keeps_g3a_running_when_a3_family_metrics_arrive(
    tmp_path, monkeypatch
) -> None:
    analysis, configs = _configure_dashboard(tmp_path, monkeypatch)
    (configs / "gbdt_g3_version_a_catalog.json").write_text("{}", encoding="utf-8")
    pd.DataFrame(
        [
            {
                "family": "catboost",
                "run_id": "g3a_cat_native_replay",
                "candidate_role": "native_replay",
            }
        ]
    ).to_csv(analysis / "gbdt_g3_version_a_family_metrics.csv", index=False)

    report_results.build_dashboard()

    run = _g3a_run(tmp_path / "reports")
    assert run["lifecycle_status"] == "RUNNING"
    assert run["family_transfer"][0]["family"] == "catboost"
    assert run["artifact_progress"]["available"] == 1


def test_dashboard_exposes_g3a_korean_report_when_present(
    tmp_path, monkeypatch
) -> None:
    _configure_dashboard(tmp_path, monkeypatch)
    report_path = tmp_path / "reports/gbdt_g3_version_a_report_ko.md"
    report_path.write_text("# G3 Version A 결과 보고서\n\nA3 진행 중", encoding="utf-8")

    report_results.build_dashboard()

    run = _g3a_run(tmp_path / "reports")
    assert run["report_path"] == str(report_path)
    assert run["report_ko_path"] == str(report_path)
    assert run["report_markdown_ko"] == report_path.read_text(encoding="utf-8")
