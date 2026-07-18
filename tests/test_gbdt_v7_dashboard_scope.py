import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

import report_results
from source_quality_gbdt_v7 import contract_config_sha256
from validation_gbdt_v3 import canonical_sha256
from train_gbdt_source_experts_v7 import feature_lineage_content_sha256
from evaluate_gbdt_routing_v7 import (
    freeze_v7_expert_output_manifest,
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
    expert_catalog = {
            "version": "gbdt_v7_expert_catalog_v1",
            "fit_budget": {
                "new_source_expert_roles": 1,
                "source_expert_outer_fold_fits": 3,
                "source_expert_final_refits": 1,
            },
            "candidates": [
                {
                    "run_id": "gbdt_v7_gfs_lgb",
                    "role": "P_gfs_lgb",
                    "target_scope": ["kpx_group_1"],
                    "feature_schema_hashes": {"kpx_group_1": "a" * 64},
                    "artifact_paths": {
                        "oof": "reports/artifacts/gbdt_v7_gfs_lgb/oof_predictions.parquet",
                        "metrics": "reports/artifacts/gbdt_v7_gfs_lgb/fold_metrics.csv",
                        "config": "reports/artifacts/gbdt_v7_gfs_lgb/candidate_config.json",
                    },
                }
            ],
            "submission_output_allowed": False,
        }
    _write_json(
        root / "configs/gbdt_v7_routing_catalog.json",
        {"version": "gbdt_v7_routing_catalog_v1"},
    )
    analysis = root / "reports/analysis_runs"
    analysis.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {
                "source_id": "ecmwf",
                "eligible_for_fallback": True,
                "eligible_for_consensus": False,
            }
        ]
    ).to_csv(analysis / "gbdt_v7_external_source_selection.csv", index=False)
    availability = pd.DataFrame(
        [
            {
                "target": "kpx_group_1",
                "source": "GFS",
                "source_state": "degraded",
                "split": "train",
            },
            {
                "target": "kpx_group_1",
                "source": "GFS",
                "source_state": "unusable",
                "split": "train",
            },
        ]
    )
    availability.to_csv(analysis / "gbdt_v7_source_availability.csv", index=False)
    coverage = pd.DataFrame(
        [
            {
                "target": "kpx_group_1",
                "route": "LDAPS_UNAVAILABLE",
                "fold": "F2",
                "year_month": "2024-01",
                "official_rows": 2,
                "distinct_days": 1,
                "actual_mass": 10.0,
                "target_fold_actual_mass": 100.0,
                "actual_mass_fraction": 0.1,
            }
        ]
    )
    coverage.to_csv(analysis / "gbdt_v7_evaluation_coverage.csv", index=False)
    lineage = pd.DataFrame(
        [
            {
                "role": "P_gfs_lgb",
                "target": "kpx_group_1",
                "feature": "gfs_u10",
                "source_lineage": "GFS",
                "external_source_id": "",
                "independence_family": "",
                "dtype": "float64",
                "train_missing_rate": 0.0,
                "test_missing_rate": 0.0,
                "schema_hash": "a" * 64,
            }
        ]
    )
    lineage.to_csv(analysis / "gbdt_v7_feature_lineage_manifest.csv", index=False)
    expert_catalog["feature_lineage_content_sha256"] = (
        feature_lineage_content_sha256(lineage)
    )
    expert_catalog["catalog_sha256"] = canonical_sha256(expert_catalog)
    _write_json(root / "configs/gbdt_v7_expert_catalog.json", expert_catalog)
    artifact = root / "reports/artifacts/gbdt_v7_gfs_lgb"
    artifact.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {
                "target": "kpx_group_1",
                "fold_id": "rolling-kpx_group_1-F2",
                "actual": 10000.0,
                "prediction": 9900.0,
                "capacity": 21600.0,
            }
        ]
    ).to_parquet(artifact / "oof_predictions.parquet", index=False)
    pd.DataFrame(
        [{"run_id": "gbdt_v7_gfs_lgb", "target": "kpx_group_1", "mae_kwh": 100.0}]
    ).to_csv(artifact / "fold_metrics.csv", index=False)
    _write_json(
        artifact / "candidate_config.json",
        {
            "version": "gbdt_v7_expert_catalog_v1",
            "run_id": "gbdt_v7_gfs_lgb",
            "role": "P_gfs_lgb",
            "target_scope": ["kpx_group_1"],
            "fit_budget": {
                "artifact_runs": 1,
                "outer_fold_fits": 3,
                "final_refits": 1,
            },
        },
    )
    contract_path = root / "configs/gbdt_v7_source_quality_contract.json"
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    contract["source_selection_sha256"] = hashlib.sha256(
        (analysis / "gbdt_v7_external_source_selection.csv").read_bytes()
    ).hexdigest()
    contract["availability_sha256"] = hashlib.sha256(
        (analysis / "gbdt_v7_source_availability.csv").read_bytes()
    ).hexdigest()
    contract["config_sha256"] = contract_config_sha256(contract)
    _write_json(contract_path, contract)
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
                        "total_rows": 3,
                        "total_days": 2,
                        "F2": {"rows": 2, "days": 1, "actual_mass": 10.0},
                        "F3": {"rows": 1, "days": 1, "actual_mass": 5.0},
                }
            ],
            "arbitration_readiness": {
                "kpx_group_1": {
                    "state": "INDEPENDENT_CONSENSUS_UNAVAILABLE",
                    "independent_family_vote_count": 1,
                }
            },
            "coverage_sha256": hashlib.sha256(
                (analysis / "gbdt_v7_evaluation_coverage.csv").read_bytes()
            ).hexdigest(),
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
    phase0_path = analysis / "gbdt_v7_phase0_decision.json"
    phase0 = json.loads(phase0_path.read_text(encoding="utf-8"))
    phase0["phase0a_config_sha256"] = contract["config_sha256"]
    phase0["phase0a_contract_file_sha256"] = hashlib.sha256(
        contract_path.read_bytes()
    ).hexdigest()
    phase0["availability_sha256"] = contract["availability_sha256"]
    _write_json(phase0_path, phase0)
    freeze_v7_expert_output_manifest(root)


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
    assert manifest["phase0a"]["source_availability"]["path"].endswith(
        "gbdt_v7_source_availability.csv"
    )
    assert manifest["phase0b"]["evaluation_coverage"]["path"].endswith(
        "gbdt_v7_evaluation_coverage.csv"
    )
    assert manifest["phase1"]["expert_outputs"]["path"].endswith(
        "gbdt_v7_expert_output_manifest.json"
    )
    expert_outputs = json.loads(
        (tmp_path / manifest["phase1"]["expert_outputs"]["path"]).read_text()
    )
    assert expert_outputs["executed_fit_budget"] == {
        "artifact_runs": 1,
        "final_refits": 1,
        "outer_fold_fits": 3,
    }
    phase1_review = json.loads(
        (tmp_path / "reports/analysis_runs/gbdt_v7_phase1_review.json").read_text()
    )
    assert phase1_review["model_fit_budget"]["executed_source_experts"] == (
        expert_outputs["executed_fit_budget"]
    )
    assert phase1_review["model_fit_budget"]["planned"] == {
        "new_source_expert_roles": 1,
        "source_expert_final_refits": 1,
        "source_expert_outer_fold_fits": 3,
    }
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


def test_publication_rejects_upstream_rebaseline_and_lineage_drift(tmp_path):
    _seed_publication_inputs(tmp_path)
    selection = tmp_path / "reports/analysis_runs/gbdt_v7_external_source_selection.csv"
    selection.write_text(selection.read_text() + "tampered,True,True\n", encoding="utf-8")
    with pytest.raises(ValueError, match="source-selection SHA256"):
        publish_v7_review_artifacts(tmp_path)

    _seed_publication_inputs(tmp_path)
    lineage = tmp_path / "reports/analysis_runs/gbdt_v7_feature_lineage_manifest.csv"
    frame = pd.read_csv(lineage)
    frame["feature"] = "tampered_feature"
    frame.to_csv(lineage, index=False)
    with pytest.raises(ValueError, match="lineage content SHA256"):
        publish_v7_review_artifacts(tmp_path)

    _seed_publication_inputs(tmp_path)
    lineage = tmp_path / "reports/analysis_runs/gbdt_v7_feature_lineage_manifest.csv"
    frame = pd.read_csv(lineage)
    frame["unregistered"] = "tampered"
    frame.to_csv(lineage, index=False)
    with pytest.raises(ValueError, match="exact canonical columns"):
        publish_v7_review_artifacts(tmp_path)

    _seed_publication_inputs(tmp_path)
    oof = tmp_path / "reports/artifacts/gbdt_v7_gfs_lgb/oof_predictions.parquet"
    frame = pd.read_parquet(oof)
    frame["prediction"] += 500.0
    frame.to_parquet(oof, index=False)
    with pytest.raises(ValueError, match="expert output.*SHA256"):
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
    phase0 = json.loads(paths["phase0_review"].read_text(encoding="utf-8"))
    assert phase0["source_availability_summary"] == [
        {
            "row_count": 1,
            "source": "GFS",
            "source_state": "degraded",
            "split": "train",
            "target": "kpx_group_1",
        },
        {
            "row_count": 1,
            "source": "GFS",
            "source_state": "unusable",
            "split": "train",
            "target": "kpx_group_1",
        },
    ]
    assert phase0["evaluation_coverage"][0]["official_rows"] == 2
    phase1 = json.loads(paths["phase1_review"].read_text(encoding="utf-8"))
    assert phase1["role_metrics"][0]["descriptive_metrics"]["official_score"] > 0
    assert phase1["role_metrics"][0]["training_metrics"][0]["mae_kwh"] == 100.0
    assert "feature_lineage" not in phase1
    assert phase1["feature_lineage_summary"] == {
        "manifest_path": "reports/analysis_runs/gbdt_v7_feature_lineage_manifest.csv",
        "role_count": 1,
        "row_count": 1,
        "target_count": 1,
    }
    report = paths["phase1_report"].read_text(encoding="utf-8")
    assert "official_score" in report
    assert "training_metrics" in report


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
    assert "run.pooled_delta" in source
    assert "run.coverage_shift" in source
    assert "run.selected_policies" in source
    assert "row.training_metrics" in source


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


def test_dashboard_only_cli_does_not_require_prediction_arguments(monkeypatch):
    calls = []
    monkeypatch.setattr(report_results, "build_dashboard", lambda: calls.append(True))

    assert report_results.main(["--dashboard-only"]) is None
    assert calls == [True]
