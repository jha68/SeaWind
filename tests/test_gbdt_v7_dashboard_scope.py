import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

import report_results
from evaluate_gbdt_routing_v7 import (
    publish_v7_review_artifacts,
    validate_v7_artifact_manifest,
)


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _seed_publication_inputs(root: Path) -> None:
    _write_json(
        root / "configs/gbdt_v7_source_quality_contract.json",
        {
            "version": "gbdt_v7_source_quality_contract_v1",
            "external_consensus": {
                "kpx_group_1": {
                    "state": "INDEPENDENT_CONSENSUS_UNAVAILABLE",
                    "independent_family_vote_count": 1,
                }
            },
        },
    )
    _write_json(
        root / "configs/gbdt_v7_expert_catalog.json",
        {
            "version": "gbdt_v7_expert_catalog_v1",
            "fit_budget": {"planned_fits": 9, "executed_fits": 9},
            "candidates": [
                {
                    "role": "P_gfs_lgb",
                    "target_scope": ["kpx_group_1"],
                    "descriptive_metrics": {"official_score": 0.7},
                    "route_specific_metrics": {"gfs_only": 0.69},
                }
            ],
            "submission_output_allowed": False,
        },
    )
    _write_json(
        root / "configs/gbdt_v7_routing_catalog.json",
        {"version": "gbdt_v7_routing_catalog_v1"},
    )
    analysis = root / "reports/analysis_runs"
    analysis.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [{"source": "ECMWF", "fallback_usable": True, "consensus_ready": False}]
    ).to_csv(analysis / "gbdt_v7_external_source_selection.csv", index=False)
    pd.DataFrame(
        [{"role": "P_gfs_lgb", "target": "kpx_group_1", "feature": "gfs_u10"}]
    ).to_csv(analysis / "gbdt_v7_feature_lineage_manifest.csv", index=False)
    _write_json(
        analysis / "gbdt_v7_phase0_decision.json",
        {
            "version": "gbdt_v7_phase0_decision_v1",
            "target_route_evidence": [
                {
                    "target": "kpx_group_1",
                    "route": "ldaps_missing",
                    "status": "SAFETY_ONLY_INSUFFICIENT_NATURAL_EVIDENCE",
                    "raw_missing_rows": 3,
                    "raw_degraded_rows": 2,
                    "F2": {"official_rows": 2},
                    "F3": {"official_rows": 1},
                }
            ],
            "arbitration_readiness": {
                "kpx_group_1": {
                    "state": "INDEPENDENT_CONSENSUS_UNAVAILABLE",
                    "independent_family_vote_count": 1,
                }
            },
        },
    )
    pd.DataFrame([{"status": "SAFETY_ONLY", "F2_rows": 2, "F3_rows": 1}]).to_csv(
        analysis / "gbdt_v7_natural_fallback_evaluation.csv", index=False
    )
    pd.DataFrame([{"status": "SYNTHETIC_BASELINE_UNAVAILABLE"}]).to_csv(
        analysis / "gbdt_v7_synthetic_fallback_evaluation.csv", index=False
    )
    pd.DataFrame(
        [
            {
                "target": "kpx_group_1",
                "status": "INDEPENDENT_CONSENSUS_UNAVAILABLE",
                "no_op_reason": "INDEPENDENT_CONSENSUS_UNAVAILABLE",
            }
        ]
    ).to_parquet(analysis / "gbdt_v7_arbitration_row_audit.parquet", index=False)
    _write_json(
        analysis / "gbdt_v7_forward_nested_decisions.json",
        {
            "version": "gbdt_v7_forward_nested_decision_v1",
            "selection_contract": {"F2": ["F1"], "F3": ["F1", "F2"]},
            "natural": {"status": "SAFETY_ONLY"},
            "synthetic": {"status": "SYNTHETIC_BASELINE_UNAVAILABLE"},
            "arbitration": {"status": "INDEPENDENT_CONSENSUS_UNAVAILABLE"},
            "promotion_guards": {"coverage_shift": "PASS"},
        },
    )


def test_manifest_requires_canonical_source_selection_and_feature_lineage(tmp_path):
    _seed_publication_inputs(tmp_path)
    paths = publish_v7_review_artifacts(tmp_path)
    manifest = json.loads(paths["manifest"].read_text(encoding="utf-8"))

    assert manifest["version"] == "gbdt_v7_artifact_manifest_v1"
    assert manifest["phase0a"]["source_selection"]["path"] == (
        "reports/analysis_runs/gbdt_v7_external_source_selection.csv"
    )
    assert manifest["phase1"]["feature_lineage"]["path"] == (
        "reports/analysis_runs/gbdt_v7_feature_lineage_manifest.csv"
    )
    for phase in ("phase0a", "phase0b", "phase1", "phase2", "phase3", "phase4"):
        for entry in manifest[phase].values():
            assert set(entry) == {"path", "sha256", "schema_version"}
            artifact = tmp_path / entry["path"]
            assert entry["sha256"] == hashlib.sha256(artifact.read_bytes()).hexdigest()
            assert entry["schema_version"]
    assert manifest["submission"] == {
        "eligible": False,
        "reason": "BLOCKED_PROVENANCE_OR_NO_PROMOTED_BRANCH",
        "path": None,
    }

    broken = json.loads(json.dumps(manifest))
    del broken["phase0a"]["source_selection"]["sha256"]
    with pytest.raises(ValueError, match="path, sha256, and schema_version"):
        validate_v7_artifact_manifest(broken, tmp_path)

    (tmp_path / "reports/analysis_runs/gbdt_v7_feature_lineage_manifest.csv").unlink()
    with pytest.raises(FileNotFoundError):
        publish_v7_review_artifacts(tmp_path)


def test_publication_writes_three_analysis_types_and_korean_reports(tmp_path):
    _seed_publication_inputs(tmp_path)
    paths = publish_v7_review_artifacts(tmp_path)

    expected = {
        "phase0_review": ("gbdt_v7_source_quality", "phase0_report"),
        "phase1_review": ("gbdt_v7_source_experts", "phase1_report"),
        "routing_review": ("gbdt_v7_routing_decision", "phase2_4_report"),
    }
    for key, (analysis_type, report_key) in expected.items():
        review = json.loads(paths[key].read_text(encoding="utf-8"))
        assert review["analysis_type"] == analysis_type
        assert review["run_type"] == "analysis"
        assert review["submission"]["eligible"] is False
        report = paths[report_key].read_text(encoding="utf-8")
        assert "V7" in report
        assert "제출" in report

    routing = json.loads(paths["routing_review"].read_text(encoding="utf-8"))
    assert routing["natural_evidence"] != routing["synthetic_evidence"]
    assert routing["final_decision"] == "SAFETY_ONLY"
    assert routing["submission"]["reason"] == "BLOCKED_PROVENANCE_OR_NO_PROMOTED_BRANCH"


def test_dashboard_has_three_dedicated_v7_renderers_and_dispatch():
    source = Path("report_results.py").read_text(encoding="utf-8")
    for analysis_type, renderer in (
        ("gbdt_v7_source_quality", "renderGbdtV7SourceQuality"),
        ("gbdt_v7_source_experts", "renderGbdtV7SourceExperts"),
        ("gbdt_v7_routing_decision", "renderGbdtV7RoutingDecision"),
    ):
        assert f"function {renderer}(run)" in source
        assert f"run.analysis_type === '{analysis_type}'" in source
        assert f"{renderer}(run)" in source


def test_v7_review_json_never_enters_prediction_run_list(tmp_path, monkeypatch):
    reports = tmp_path / "reports"
    runs = reports / "runs"
    analysis = reports / "analysis_runs"
    runs.mkdir(parents=True)
    analysis.mkdir(parents=True)
    review = {
        "run_id": "gbdt_v7_phase0_review",
        "run_name": "V7 source quality",
        "run_type": "analysis",
        "analysis_type": "gbdt_v7_source_quality",
        "created_at_utc": "2026-07-18 00:00:00 UTC",
        "report_ko_path": str(reports / "gbdt_v7_phase0_report_ko.md"),
        "report_markdown_ko": "# V7 품질 보고서",
    }
    _write_json(runs / "misplaced_review.json", review)
    _write_json(analysis / "gbdt_v7_phase0_review.json", review)
    monkeypatch.setattr(report_results, "REPORT_DIR", reports)
    monkeypatch.setattr(report_results, "RUN_DIR", runs)
    monkeypatch.setattr(report_results, "ANALYSIS_RUN_DIR", analysis)
    monkeypatch.setattr(report_results, "MANIFEST_PATH", reports / "results_manifest.json")
    monkeypatch.setattr(report_results, "DASHBOARD_PATH", reports / "dashboard.html")

    report_results.build_dashboard()

    payload = json.loads((reports / "results_manifest.json").read_text())
    matching = [row for row in payload["runs"] if row["run_id"] == review["run_id"]]
    assert len(matching) == 1
    assert matching[0]["run_type"] == "analysis"
    assert not any(
        row.get("analysis_type") == "gbdt_v7_source_quality"
        and row.get("run_type") == "prediction"
        for row in payload["runs"]
    )
