from __future__ import annotations

import csv
import json
import unittest
from pathlib import Path

from report_results import analysis_report_path


ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"


def is_supported_gbdt_run_id(run_id: str) -> bool:
    return run_id == "gbdt_g3_version_a" or any(
        version in run_id
        for version in (
            "_v2",
            "_v3",
            "_v4",
            "_v5",
            "_v6",
            "_v7",
            "_v8",
            "_v9",
        )
    )


def walk_report_paths(value):
    if isinstance(value, dict):
        for item in value.values():
            yield from walk_report_paths(item)
    elif isinstance(value, list):
        for item in value:
            yield from walk_report_paths(item)
    elif isinstance(value, str) and value.startswith("reports/"):
        yield value


class V2V3DashboardScopeTests(unittest.TestCase):
    def test_source_json_contains_only_v2_v3_runs(self) -> None:
        for folder in (REPORTS / "runs", REPORTS / "analysis_runs"):
            for path in folder.glob("*.json"):
                run = json.loads(path.read_text())
                # Metric contracts and hypothesis-freeze files are linked artifacts,
                # not selectable dashboard runs.
                if "run_id" not in run:
                    continue
                self.assertTrue(is_supported_gbdt_run_id(run["run_id"]), path.as_posix())

    def test_retained_report_references_exist(self) -> None:
        missing = []
        for folder in (REPORTS / "runs", REPORTS / "analysis_runs"):
            for path in folder.glob("*.json"):
                run = json.loads(path.read_text())
                for report_path in walk_report_paths(run):
                    if not (ROOT / report_path).exists():
                        missing.append(report_path)
        self.assertEqual(missing, [])

    def test_manifest_contains_phase1_analysis_and_candidates(self) -> None:
        manifest = json.loads((REPORTS / "results_manifest.json").read_text())
        runs = {run["run_id"]: run for run in manifest["runs"]}
        self.assertTrue(all(is_supported_gbdt_run_id(run_id) for run_id in runs))
        self.assertEqual(
            runs["gbdt_v3_weight_sweep"]["run_name"],
            "GBDT V3 Phase 1 Sample Weighting 최적화",
        )
        with (REPORTS / "analysis_runs/gbdt_v3_weight_sweep_summary.csv").open(
            encoding="utf-8-sig",
            newline="",
        ) as handle:
            candidates = {row["candidate"] for row in csv.DictReader(handle)}
        self.assertEqual(len(candidates), 19)
        self.assertTrue(candidates.issubset(runs))

    def test_manifest_contains_real_phase2_group3_analysis(self) -> None:
        manifest = json.loads((REPORTS / "results_manifest.json").read_text())
        runs = {run["run_id"]: run for run in manifest["runs"]}
        phase2 = runs["gbdt_v3_group3_analysis"]

        self.assertEqual(phase2["run_name"], "GBDT V3 Phase 2 Group 3 최적화")
        self.assertEqual(phase2["summary"]["stopped_gate_decision"], "FAIL")
        self.assertEqual(phase2["summary"]["cutout_decision"], "EXCLUDED")
        self.assertEqual(len(phase2["candidate_summary"]), 3)

    def test_only_supported_gbdt_submissions_remain(self) -> None:
        submissions = ROOT.glob("open/*_submit.csv")
        offenders = [
            path.name
            for path in submissions
            if not any(
                version in path.name
                for version in (
                    "_v2",
                    "_v3",
                    "_v4",
                    "_v5",
                    "_v6",
                    "_v7",
                    "_v8",
                    "_v9",
                )
            )
        ]
        self.assertEqual(offenders, [])

    def test_dashboard_embeds_current_manifest(self) -> None:
        html = (REPORTS / "dashboard.html").read_text()
        self.assertIn("GBDT V3 Phase 1 Sample Weighting 최적화", html)
        self.assertNotIn('"run_id": "lightgbm_initial"', html)

    def test_dashboard_renders_phase1_robust_score_schema(self) -> None:
        html = (REPORTS / "dashboard.html").read_text()
        self.assertIn(
            "row => row.fold_robust_score ?? row.robust_score",
            html,
        )
        self.assertIn(
            "num(row.fold_robust_score ?? row.robust_score, 5)",
            html,
        )
        self.assertIn(
            "esc(row.clip_policy ?? row.weight_kind ?? 'N/A')",
            html,
        )

    def test_dashboard_candidate_audit_supports_phase2_sources_and_stopped_gate(self) -> None:
        source = (ROOT / "report_results.py").read_text()

        self.assertIn("row.g1_source", source)
        self.assertIn("row.g2_source", source)
        self.assertIn("row.g3_source", source)
        self.assertIn("run.stopped_power_gate", source)

    def test_dashboard_preserves_declared_group3_report_path(self) -> None:
        run = {
            "run_id": "gbdt_v3_group3_analysis",
            "report_ko_path": "reports/gbdt_v3_group3_report_ko.md",
        }

        self.assertEqual(
            analysis_report_path(run),
            Path("reports/gbdt_v3_group3_report_ko.md"),
        )

    def test_diagnostics_run_without_report_does_not_invent_missing_path(self) -> None:
        self.assertIsNone(
            analysis_report_path({"run_id": "gbdt_v3_ensemble_diagnostics"})
        )

    def test_dashboard_does_not_reference_retired_training_script(self) -> None:
        source = (ROOT / "report_results.py").read_text()
        html = (REPORTS / "dashboard.html").read_text()
        self.assertNotIn("train_lightgbm.py", source)
        self.assertNotIn("train_lightgbm.py", html)

    def test_dashboard_registers_final_v3_diagnostics_and_prediction_conventions(self) -> None:
        source = (ROOT / "report_results.py").read_text()

        self.assertIn("gbdt_v3_ensemble_diagnostics", source)
        self.assertIn("gbdt_weighted_ensemble_v3", source)
        self.assertIn(
            "run.analysis_type === 'gbdt_v3_ensemble_diagnostics'",
            source,
        )
        self.assertIn("FINAL_V3_PREDICTION_RUN_ID", source)

    def test_final_v3_dashboard_artifacts_remain_compact(self) -> None:
        diagnostics = (
            REPORTS / "analysis_runs/gbdt_v3_ensemble_diagnostics.json"
        )
        self.assertLess(diagnostics.stat().st_size, 1_000_000)
        self.assertLess((REPORTS / "dashboard.html").stat().st_size, 4_000_000)
        self.assertLess(
            (REPORTS / "results_manifest.json").stat().st_size,
            5_000_000,
        )
