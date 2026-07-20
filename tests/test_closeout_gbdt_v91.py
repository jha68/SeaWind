from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

import report_results
from closeout_gbdt_v91 import (
    build_v91_closeout,
    render_v91_markdown,
    validate_v91_closeout_manifest,
    write_v91_closeout_manifest,
)


ROOT = Path(__file__).resolve().parents[1]
ANALYSIS = ROOT / "reports/analysis_runs"


def _actual_closeout() -> dict[str, object]:
    return build_v91_closeout(
        json.loads((ANALYSIS / "gbdt_v91_integrity_audit.json").read_text()),
        pd.read_csv(ANALYSIS / "gbdt_v91_attribution_metrics.csv"),
        pd.read_csv(ANALYSIS / "gbdt_v91_ficr_migration.csv"),
        pd.read_csv(ANALYSIS / "gbdt_v91_condition_slices.csv"),
        pd.read_csv(ANALYSIS / "gbdt_v91_composition_metrics.csv"),
        pd.read_csv(ANALYSIS / "gbdt_v91_sensitivity_metrics.csv"),
        json.loads((ANALYSIS / "gbdt_v91_decision.json").read_text()),
    )


def test_closeout_keeps_three_independent_states_and_exploratory_boundary() -> None:
    closeout = _actual_closeout()
    assert closeout["predictive_state"] == "EXPLORATORY_REPAIR_FOUND"
    assert closeout["operational_state"] == "PASS_ZERO_FIT_BUDGET"
    assert closeout["provenance_state"] == "HOLD_KMA_PROVENANCE"
    assert closeout["lifecycle_state"] == "ANALYSIS_COMPLETE_EXPLORATORY_ONLY"
    assert closeout["submission_eligible"] is False
    assert closeout["selected_primary_candidate"] == "P1"


def test_closeout_exposes_chronology_and_three_decision_axes() -> None:
    closeout = _actual_closeout()
    assert closeout["chronology"]["C6"] == ["F3"]
    assert closeout["chronology"]["g2_2023_12_source"] == "C5"
    assert set(closeout["decision_axes"]) >= {
        "interaction_transfer_state",
        "mos_transfer_state",
        "g2_repair_state",
    }


def test_markdown_is_physical_source_and_contains_key_caveats(tmp_path: Path) -> None:
    path = tmp_path / "report.md"
    render_v91_markdown(_actual_closeout(), path, detailed=True)
    text = path.read_text(encoding="utf-8")
    assert text.startswith("# GBDT V9.1 Zero-Fit Composition Repair 결과 보고서")
    assert "C6는 F3에만" in text
    assert "G2 2023-12" in text
    assert "exploratory" in text.lower()
    assert "HOLD_KMA_PROVENANCE" in text
    assert "## C5 target×fold interaction" in text
    assert "kpx_group_3:F3" in text
    assert "## Inference-safe G2 condition diagnostics" in text
    assert "## G1 fold-safe MOS audit" in text
    assert "kpx_group_1:F1" in text
    assert text.index("| P3 |") < text.index("## G1 fold-safe MOS audit")


def test_closeout_exposes_g1_mos_fold_audit_without_changing_selection() -> None:
    closeout = _actual_closeout()
    audit = closeout["g1_mos_fold_audit"]
    assert audit["selection_eligible"] is False
    assert len(audit["fold_metrics"]) == 3
    assert closeout["selected_primary_candidate"] == "P1"


def test_manifest_avoids_self_reference_and_sidecar_matches(tmp_path: Path) -> None:
    artifact = tmp_path / "artifact.csv"
    artifact.write_text("a,b\n1,2\n", encoding="utf-8")
    manifest = tmp_path / "manifest.json"
    sidecar = tmp_path / "manifest.sha256"
    write_v91_closeout_manifest(
        root=tmp_path,
        artifact_paths=[artifact],
        manifest_path=manifest,
        sidecar_path=sidecar,
        states={
            "predictive_state": "EXPLORATORY_REPAIR_FOUND",
            "operational_state": "PASS_ZERO_FIT_BUDGET",
            "provenance_state": "HOLD_KMA_PROVENANCE",
        },
    )
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    assert all(row["path"] != "manifest.json" for row in payload["artifacts"])
    assert sidecar.read_text().strip() == hashlib.sha256(manifest.read_bytes()).hexdigest()
    validate_v91_closeout_manifest(manifest, sidecar, root=tmp_path)


def test_dashboard_loader_reads_v91_artifacts_and_markdown() -> None:
    run = report_results.load_gbdt_v91_dashboard_run()
    assert run["run_id"] == "gbdt_v91_composition_repair"
    assert run["analysis_type"] == "gbdt_v91_composition_repair"
    assert run["selected_primary_candidate"] == "P1"
    assert len(run["composition_metrics"]) > 0
    assert len(run["target_fold_metrics"]) > 0
    assert len(run["ficr_migration"]) > 0
    assert len(run["condition_slices"]) > 0
    assert run["report_markdown_ko"].startswith(
        "# GBDT V9.1 Zero-Fit Composition Repair 결과 보고서"
    )
    assert "submission_path" not in run
