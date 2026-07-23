from __future__ import annotations

import re
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ALLOWED_ROOT_PYTHON = {
    "accelerator_config.py",
    "aggregate_xrfm_v1.py",
    "analyze_gbdt_clipping_policy_v2.py",
    "analyze_gbdt_feature_builder_v2.py",
    "analyze_gbdt_monthly_residual_diagnostics_v4.py",
    "analyze_gbdt_official_diagnostics_v5.py",
    "analyze_gbdt_oof_v3.py",
    "analyze_gbdt_phase2b_v51.py",
    "analyze_gbdt_public_alignment_v5.py",
    "analyze_gbdt_v4_phase2.py",
    "analyze_gbdt_v91.py",
    "analyze_scada_probability_gate_v2.py",
    "analyze_scada_regimes.py",
    "audit_external_data_v6.py",
    "audit_gbdt_v92_tabm_reanchor.py",
    "audit_gbdt_v91.py",
    "audit_gbdt_v9_sources.py",
    "closeout_gbdt_v9.py",
    "closeout_gbdt_v91.py",
    "closeout_gbdt_v6.py",
    "closeout_g3_external_version_a.py",
    "confirm_gbdt_v8_policy.py",
    "confirm_gbdt_v9.py",
    "compose_gbdt_v9.py",
    "compose_gbdt_v91.py",
    "compose_gbdt_v8_policies.py",
    "compose_gbdt_v92_tabm_submission.py",
    "compose_g3_external_version_a.py",
    "compare_tabicl_reproducibility.py",
    "build_tabm_g1_submission.py",
    "ensemble_tabm_seeds.py",
    "features_gbdt_v2.py",
    "features_tabicl_v1.py",
    "features_xrfm_v1.py",
    "compose_gbdt_submission_v4.py",
    "diagnostics_gbdt_v5.py",
    "evaluate_gbdt_v4_phase3.py",
    "evaluate_gbdt_routing_v7.py",
    "evaluate_source_quality_gbdt_v7.py",
    "evaluate_gbdt_regime_detectability_v5.py",
    "evaluate_tabm_v11_bounded.py",
    "evaluate_tabicl_v1.py",
    "evaluate_xrfm_v1.py",
    "evaluate_gbdt_external_candidates_v6.py",
    "evaluate_gbdt_external_family_v6.py",
    "evaluate_gbdt_external_regime_v6.py",
    "evaluate_g3_external_version_a.py",
    "evaluate_gbdt_v8_oracle.py",
    "evaluate_gbdt_v9.py",
    "external_features_gbdt_v6.py",
    "feature_selection_gbdt.py",
    "finalize_xrfm_runtime.py",
    "features_gbdt_v7.py",
    "features_gbdt_v9.py",
    "gbdt_v9.py",
    "gbdt_v91.py",
    "g3_external_version_a.py",
    "fixtures_gbdt_v5.py",
    "freeze_gbdt_hypotheses_v5.py",
    "metrics_gbdt_v5.py",
    "meta_validate_gbdt_v4.py",
    "mos_gbdt_v9.py",
    "prepare_gbdt_v4_phase4.py",
    "publish_gbdt_v92_tabm_dashboard.py",
    "prepare_xrfm_v1_cache.py",
    "record_gbdt_submission_v4.py",
    "regime_context_gbdt_v5.py",
    "replay_gbdt_lgb_masking_v7.py",
    "route_gbdt_sources_v7.py",
    "report_results.py",
    "resolve_xrfm_runtime.py",
    "resolve_xrfm_expansion.py",
    "resolve_xrfm_windows.py",
    "serve_dashboard.py",
    "select_xrfm_v1_candidates.py",
    "smoke_xrfm_v1.py",
    "stopped_probability_v3.py",
    "phase2b_gbdt_v51.py",
    "train_gbdt_backbone_v3.py",
    "train_gbdt_candidates_v2.py",
    "train_gbdt_candidates_v4.py",
    "train_gbdt_group3_v3.py",
    "train_gbdt_external_candidates_v6.py",
    "train_gbdt_external_family_v6.py",
    "train_g3_external_version_a.py",
    "train_gbdt_shared_capacity_v2.py",
    "train_gbdt_source_experts_v7.py",
    "train_tabm_v1.py",
    "train_tabm_v2.py",
    "train_tabm_submission.py",
    "train_tabicl_v1.py",
    "train_xrfm_v1.py",
    "train_gbdt_weight_sweep_v3.py",
    "train_gbdt_weighted_ensemble_v2.py",
    "train_gbdt_weighted_ensemble_v2_insight.py",
    "train_gbdt_weighted_ensemble_v3.py",
    "train_gbdt_weighted_ensemble_v4.py",
    "train_gbdt_v8_residual_pairs.py",
    "train_gbdt_v8_detectors.py",
    "train_gbdt_v9.py",
    "validation_gbdt_v2.py",
    "validation_gbdt_v3.py",
    "xrfm_v1_contract.py",
    "v8_selective_external_rescue.py",
    "selection_gbdt_v4.py",
    "source_quality_gbdt_v7.py",
    "weights_gbdt_v4.py",
    "weights_gbdt_v3.py",
}
OPERATIONAL_DOCS = [
    ROOT / "README.md",
    ROOT / "docs/dashboard_usage.md",
    ROOT / "docs/baram_gpu_runner_usage.md",
    ROOT / "docs/training_backend_switch.md",
]
FINAL_ENSEMBLE_PLAN = (
    ROOT / "docs/superpowers/plans/2026-07-13-gbdt-v3-final-ensemble.md"
)


class V2V3SourceScopeTests(unittest.TestCase):
    def test_root_python_matches_approved_dependency_closure(self) -> None:
        actual = {path.name for path in ROOT.glob("*.py")}
        self.assertEqual(actual, ALLOWED_ROOT_PYTHON)

    def test_documented_python_entrypoints_exist(self) -> None:
        missing = []
        for document in OPERATIONAL_DOCS:
            for match in re.findall(r"(?<![\w/])([\w./-]+\.py)\b", document.read_text()):
                path = ROOT / match
                if not path.exists():
                    missing.append(f"{document.relative_to(ROOT)} -> {match}")
        self.assertEqual(missing, [])

    def test_final_ensemble_real_pipeline_command_includes_openpyxl(self) -> None:
        task5 = FINAL_ENSEMBLE_PLAN.read_text().split(
            "### Task 5: Execute real analysis", 1
        )[1]
        step1 = task5.split("- [ ] **Step 2:", 1)[0]

        self.assertIn("--with openpyxl", step1)
