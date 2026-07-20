from __future__ import annotations

import copy
import json
from pathlib import Path

import pandas as pd
import pytest

from closeout_g3_external_version_a import (
    ARTIFACT_MANIFEST_VERSION,
    CANONICAL_ARTIFACT_INVENTORY,
    CANONICAL_LOCAL_PREDICTION_PATHS,
    SUBMISSION_GRADE_ARTIFACT_INVENTORY,
    build_artifact_manifest,
    build_information_gain_queue,
    compute_changed_target_proof,
    derive_closeout_authorization,
    derive_information_candidate,
    file_sha256,
    manifest_sha256,
    run_local_closeout,
    validate_artifact_manifest,
    write_local_test_predictions,
    write_submission_candidates,
)


TARGETS = ("kpx_group_1", "kpx_group_2", "kpx_group_3")
_CANONICAL_PATHS = {
    spec["role"]: spec["path"] for spec in CANONICAL_ARTIFACT_INVENTORY
}


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def _decision_payload(path: str) -> dict[str, object]:
    if path.endswith("gbdt_g3_version_a_decision.json"):
        return {
            "version": "gbdt_g3_version_a_a4_decision_v1",
            "status": "A4_COMPLETE",
            "final_decision": "PROMOTE_LOCAL_ONLY",
            "selected_composition": "cat_only",
            "eligible_candidates": ["cat_only"],
            "submission_authorized": False,
            "submission_block_reason": "BLOCKED_PROVENANCE",
        }
    if path.endswith("gbdt_g3_version_a_confirmation_decision.json"):
        return {
            "version": "gbdt_g3_version_a_a5_confirmation_v1",
            "status": "A5_COMPLETE",
            "final_decision": "CONFIRMED_LOCAL_ONLY",
            "selected_composition": "cat_only",
            "submission_authorized": False,
            "submission_block_reason": "BLOCKED_PROVENANCE",
        }
    return {"version": f"fixture_{Path(path).stem}_v1"}


def _write_canonical_inventory(root: Path) -> None:
    inventory_paths = {spec["path"] for spec in CANONICAL_ARTIFACT_INVENTORY}
    for spec in CANONICAL_ARTIFACT_INVENTORY:
        path = root / spec["path"]
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix == ".json":
            payload = _decision_payload(spec["path"])
            if spec["role"] == "config_g3_catalog":
                payload["dependency_config"] = (
                    "configs/gbdt_g3_version_a_family_transfer_catalog.json"
                )
            if spec["role"] == "config_v7_source_quality_contract":
                payload = {
                    "version": "gbdt_v7_source_quality_contract_v1",
                    "open_meteo_forbidden": True,
                    "forbidden_v7_sources": ["open_meteo_history"],
                    "allowed_external_fallback_sources": ["gefs", "kma_safe"],
                }
            if spec["role"] == "config_v7_artifact_manifest":
                payload = {
                    "version": "gbdt_v7_artifact_manifest_v1",
                    "dependencies": sorted(
                        value
                        for value in inventory_paths
                        if value.startswith("configs/gbdt_v7_")
                        and not value.endswith("artifact_manifest.json")
                    ),
                }
            _write_json(path, payload)
        else:
            pd.DataFrame(
                [{"run_id": spec["role"], "status": "PASS", "value": 1.0}]
            ).to_csv(path, index=False)


@pytest.fixture
def closeout_root(tmp_path: Path) -> Path:
    _write_canonical_inventory(tmp_path)
    return tmp_path


def _states(provenance: str = "PASS") -> dict[str, dict[str, object]]:
    return {
        "provenance": {"status": provenance},
        "integrity": {"status": "PASS"},
        "distribution": {"status": "PASS"},
        "confirmation": {"status": "PASS"},
    }


def _prediction_frame(g3_shift: float = 0.0) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "forecast_kst_dtm": ["2025-01-01 01:00:00", "2025-01-01 02:00:00"],
            "kpx_group_1": [100.0, 110.0],
            "kpx_group_2": [200.0, 210.0],
            "kpx_group_3": [300.0 + g3_shift, 310.0 + g3_shift],
        }
    )


def _sample_template() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "forecast_id": ["forecast_0001", "forecast_0002"],
            "forecast_kst_dtm": ["2025-01-01 01:00:00", "2025-01-01 02:00:00"],
            "kpx_group_1": [0, 0],
            "kpx_group_2": [0, 0],
            "kpx_group_3": [0, 0],
        }
    )


def _candidate_derivation_manifest(root: Path) -> dict[str, object]:
    candidate_id = "cat_only"
    local_path = root / CANONICAL_LOCAL_PREDICTION_PATHS[candidate_id]
    anchor_path = root / "reports/artifacts/g3a_v3_anchor_test_predictions.parquet"
    proof_path = root / "reports/analysis_runs/gbdt_g3_version_a_a4_changed_target_proof.json"
    config_path = root / "reports/artifacts/g3a_cat_diversity/candidate_config.json"
    lineage_path = root / "reports/artifacts/g3a_cat_diversity/feature_lineage.csv"
    anchor = _prediction_frame()
    candidate = _prediction_frame(g3_shift=5.0)
    anchor_path.parent.mkdir(parents=True, exist_ok=True)
    anchor.to_parquet(anchor_path, index=False)
    write_local_test_predictions(candidate, root, candidate_id)
    proof = compute_changed_target_proof(anchor, candidate)
    proof.update(
        {
            "anchor_prediction_sha256": file_sha256(anchor_path),
            "candidate_prediction_sha256": file_sha256(local_path),
        }
    )
    _write_json(proof_path, proof)

    blocks = [
        "gefs_mean",
        "gefs_spread",
        "kma_safe",
        "ecmwf_det_g3",
        "ecmwf_enfo_g3",
        "ecmwf_thermo_g3",
    ]
    _write_json(
        config_path,
        {
            "version": "g3a_candidate_config_v1",
            "candidate": {
                "run_id": "g3a_cat_diversity",
                "family": "catboost",
                "target": "kpx_group_3",
                "blocks_by_stage": {"F3": blocks, "FINAL": blocks},
            },
        },
    )
    block_counts = {
        "gefs_mean": 19,
        "gefs_spread": 10,
        "kma_safe": 24,
        "ecmwf_det_g3": 16,
        "ecmwf_enfo_g3": 12,
        "ecmwf_thermo_g3": 4,
    }
    lineage_rows = []
    for stage in ("F3", "FINAL"):
        index = 0
        for block_id, count in block_counts.items():
            for _ in range(count):
                lineage_rows.append(
                    {
                        "run_id": "g3a_cat_diversity",
                        "target": "kpx_group_3",
                        "feature": f"feature_{index:03d}",
                        "block_id": block_id,
                        "application_stage": stage,
                    }
                )
                index += 1
    pd.DataFrame(lineage_rows).to_csv(lineage_path, index=False)
    pd.DataFrame(
        [
            {
                "composition": "cat_only",
                "portfolio_score_delta": 0.000485,
                "portfolio_one_minus_nmae_delta": 0.000217,
                "portfolio_ficr_delta": 0.000753,
                "gate": "PASS",
                "test_distribution_guard": "PASS",
            }
        ]
    ).to_csv(root / _CANONICAL_PATHS["a4_composition_metrics"], index=False)
    pd.DataFrame(
        [
            {
                "run_id": "g3a_cat_diversity_confirm_seed_20260718",
                "forecast_fit": True,
                "portfolio_score_delta": -0.000028,
                "portfolio_one_minus_nmae_delta": 0.000207,
                "portfolio_ficr_delta": -0.000262,
                "gate": "PASS",
                "test_distribution_guard": "PASS",
                "g1_g2_exact_parity": True,
            }
        ]
    ).to_csv(root / _CANONICAL_PATHS["a5_confirmation_metrics"], index=False)

    extras = [
        {"path": str(config_path.relative_to(root)), "role": "selected_cat_candidate_config"},
        {"path": str(lineage_path.relative_to(root)), "role": "selected_cat_feature_lineage"},
        {"path": str(anchor_path.relative_to(root)), "role": "a4_anchor_test_prediction"},
        {"path": str(local_path.relative_to(root)), "role": "a4_composed_test_prediction"},
        {"path": str(proof_path.relative_to(root)), "role": "a4_changed_target_proof"},
    ]
    return build_artifact_manifest(root, additional_specs=extras)


def test_real_shaped_manifest_is_complete_and_fresh(closeout_root: Path) -> None:
    manifest = build_artifact_manifest(closeout_root)
    assert manifest["version"] == ARTIFACT_MANIFEST_VERSION
    assert len(manifest["artifacts"]) == len(CANONICAL_ARTIFACT_INVENTORY)
    assert validate_artifact_manifest(manifest, closeout_root) is None
    assert all(
        {"path", "sha256", "schema_version", "row_count", "role"} == set(row)
        for row in manifest["artifacts"]
    )


def test_manifest_rejects_omitted_referenced_and_untracked_version_a_config(
    closeout_root: Path,
) -> None:
    manifest = build_artifact_manifest(closeout_root)
    omitted = copy.deepcopy(manifest)
    omitted["artifacts"] = [
        row
        for row in omitted["artifacts"]
        if row["role"] != "config_g3_family_transfer_catalog"
    ]
    with pytest.raises(ValueError, match="required artifact roles|referenced config"):
        validate_artifact_manifest(omitted, closeout_root)

    _write_json(
        closeout_root / "configs/gbdt_g3_version_a_untracked.json",
        {"version": "untracked_v1"},
    )
    with pytest.raises(ValueError, match="untracked in-scope config"):
        validate_artifact_manifest(manifest, closeout_root)


def test_manifest_rejects_stale_bytes_and_semantic_open_meteo(
    closeout_root: Path,
) -> None:
    manifest = build_artifact_manifest(closeout_root)
    path = closeout_root / "reports/analysis_runs/gbdt_g3_version_a_atomic_metrics.csv"
    path.write_text("run_id,status\nstale,FAIL\n", encoding="utf-8")
    with pytest.raises(ValueError, match="stale artifact sha256"):
        validate_artifact_manifest(manifest, closeout_root)

    _write_canonical_inventory(closeout_root)
    poisoned = closeout_root / "configs/gbdt_g3_version_a_catalog.json"
    payload = json.loads(poisoned.read_text(encoding="utf-8"))
    payload["active_source"] = "open_meteo_history"
    _write_json(poisoned, payload)
    with pytest.raises(ValueError, match="Open-Meteo"):
        build_artifact_manifest(closeout_root)


def test_source_quality_allows_prohibition_metadata_but_rejects_active_lineage(
    closeout_root: Path,
) -> None:
    contract = closeout_root / "configs/gbdt_v7_source_quality_contract.json"
    manifest = build_artifact_manifest(closeout_root)
    assert validate_artifact_manifest(manifest, closeout_root) is None

    payload = json.loads(contract.read_text(encoding="utf-8"))
    assert payload["open_meteo_forbidden"] is True
    assert "open_meteo_history" in payload["forbidden_v7_sources"]
    payload["allowed_external_fallback_sources"].append("open_meteo_history")
    _write_json(contract, payload)
    with pytest.raises(ValueError, match="Open-Meteo"):
        build_artifact_manifest(closeout_root)


def test_changed_target_proof_is_recomputed_from_keyed_predictions() -> None:
    anchor = _prediction_frame()
    candidate = _prediction_frame(g3_shift=5.0).iloc[::-1].reset_index(drop=True)
    proof = compute_changed_target_proof(anchor, candidate)
    assert proof["changed_target"] == "kpx_group_3"
    assert proof["g1_max_abs_delta"] == 0.0
    assert proof["g2_max_abs_delta"] == 0.0
    assert proof["g3_changed_row_count"] == 2
    assert proof["g3_max_abs_delta"] == 5.0

    bad = candidate.copy()
    bad.loc[0, "kpx_group_2"] += 1.0
    with pytest.raises(ValueError, match="G1/G2 exact"):
        compute_changed_target_proof(anchor, bad)
    with pytest.raises(ValueError, match="concrete G3 change"):
        compute_changed_target_proof(anchor, anchor.copy())


def test_local_writer_uses_only_canonical_parquet_contract(
    closeout_root: Path,
) -> None:
    output = write_local_test_predictions(
        _prediction_frame(g3_shift=1.0), closeout_root, "cat_only"
    )
    assert output == closeout_root / CANONICAL_LOCAL_PREDICTION_PATHS["cat_only"]
    assert output.suffix == ".parquet"
    assert not list(closeout_root.rglob("*_submit.csv"))
    with pytest.raises(ValueError, match="unsupported information candidate"):
        write_local_test_predictions(_prediction_frame(), closeout_root, "other")


def test_run_local_closeout_writes_fail_closed_a6_artifacts(
    closeout_root: Path,
) -> None:
    anchor = _prediction_frame()
    candidate = _prediction_frame(g3_shift=5.0)
    anchor_csv = closeout_root / "open/gbdt_weighted_ensemble_v3_submit.csv"
    anchor_csv.parent.mkdir(parents=True, exist_ok=True)
    anchor.assign(forecast_id=["forecast_0001", "forecast_0002"]).to_csv(
        anchor_csv, index=False
    )
    write_local_test_predictions(candidate, closeout_root, "cat_only")

    a4_path = closeout_root / _CANONICAL_PATHS["a4_decision"]
    a4 = json.loads(a4_path.read_text(encoding="utf-8"))
    a4["test_distribution"] = {"cat_only": {"guard": "PASS"}}
    _write_json(a4_path, a4)
    pd.DataFrame(
        [
            {
                "composition": "cat_only",
                "gate": "PASS",
                "test_distribution_guard": "PASS",
            }
        ]
    ).to_csv(
        closeout_root / _CANONICAL_PATHS["a4_composition_metrics"], index=False
    )

    a5_path = closeout_root / _CANONICAL_PATHS["a5_confirmation_decision"]
    _write_json(
        a5_path,
        {
            "version": "gbdt_g3_version_a_a5_confirmation_v1",
            "status": "A5_COMPLETE",
            "final_decision": "HOLD_LOCAL_ONLY",
            "selected_composition": "",
            "confirmation_runs": ["seed42", "seed2"],
            "submission_authorized": False,
            "submission_block_reason": "BLOCKED_PROVENANCE",
            "test_distribution": {
                "seed42": {"guard": "FAIL_TEST_FOLD_MONTH_DISTRIBUTION"},
                "seed2": {"guard": "FAIL_TEST_FOLD_MONTH_DISTRIBUTION"},
            },
        },
    )
    pd.DataFrame(
        [
            {
                "run_id": run_id,
                "test_distribution_guard": "FAIL_TEST_FOLD_MONTH_DISTRIBUTION",
                "gate": "FAIL_TEST_DISTRIBUTION",
            }
            for run_id in ("seed42", "seed2")
        ]
    ).to_csv(
        closeout_root / _CANONICAL_PATHS["a5_confirmation_metrics"], index=False
    )
    pd.DataFrame(
        [
            {
                "composition": run_id,
                "split": "test",
                "fold_month_guard": "FAIL_VOLUME",
            }
            for run_id in ("seed42", "seed2")
        ]
    ).to_csv(
        closeout_root / _CANONICAL_PATHS["a5_confirmation_distribution"],
        index=False,
    )

    result = run_local_closeout(closeout_root)

    assert result["closeout"]["status"] == "A6_COMPLETE"
    assert result["closeout"]["final_decision"] == "HOLD_LOCAL_ONLY"
    assert result["authorization"]["integrity_status"] == "PASS"
    assert (
        result["authorization"]["distribution_status"]
        == "FAIL_A5_CONFIRMATION_DISTRIBUTION"
    )
    assert result["authorization"]["submission_authorized"] is False
    assert result["information_queue"] == []
    assert (closeout_root / "configs/gbdt_g3_version_a_artifact_manifest.json").is_file()
    assert (
        closeout_root
        / "reports/analysis_runs/gbdt_g3_version_a_authorization_decision.json"
    ).is_file()
    assert (closeout_root / "reports/analysis_runs/gbdt_g3_version_a_closeout.json").is_file()
    assert (
        closeout_root
        / "reports/analysis_runs/gbdt_g3_version_a_information_queue.json"
    ).is_file()
    assert (
        closeout_root / "configs/gbdt_g3_version_a_publication_manifest.json"
    ).is_file()
    publication = json.loads(
        (
            closeout_root / "configs/gbdt_g3_version_a_publication_manifest.json"
        ).read_text(encoding="utf-8")
    )
    assert publication["version"] == "gbdt_g3_version_a_publication_manifest_v1"
    assert {row["role"] for row in publication["artifacts"]} == {
        "analytical_manifest",
        "authorization_decision",
        "terminal_closeout",
        "information_queue",
        "changed_target_proof",
    }
    stored_manifest = json.loads(
        (
            closeout_root / "configs/gbdt_g3_version_a_artifact_manifest.json"
        ).read_text(encoding="utf-8")
    )
    assert validate_artifact_manifest(stored_manifest, closeout_root) is None
    assert not list(closeout_root.rglob("g3a_*_submit.csv"))


def test_candidate_deltas_lineage_and_actions_are_derived_from_manifested_evidence(
    closeout_root: Path,
) -> None:
    manifest = _candidate_derivation_manifest(closeout_root)
    record = derive_information_candidate(closeout_root, manifest)
    assert record["a4_deltas"] == {
        "total": 0.000485,
        "one_minus_nmae": 0.000217,
        "ficr": 0.000753,
    }
    assert record["a5_deltas"] == {
        "total": -0.000028,
        "one_minus_nmae": 0.000207,
        "ficr": -0.000262,
    }
    assert record["prediction_lineage"]["run_id"] == "g3a_cat_diversity"
    assert record["prediction_lineage"]["feature_count"] == 85
    assert len(record["prediction_lineage"]["blocks"]) == 6
    assert record["prediction_lineage"]["block_feature_counts"] == {
        "ecmwf_det_g3": 16,
        "ecmwf_enfo_g3": 12,
        "ecmwf_thermo_g3": 4,
        "gefs_mean": 19,
        "gefs_spread": 10,
        "kma_safe": 24,
    }
    assert record["outcome_actions"] == {
        "positive": "PROMOTE_TO_TEAM_BENCHMARK",
        "neutral": "RETAIN_LOCAL_DIVERSITY_ONLY",
        "negative": "REJECT_AND_RETAIN_V3",
    }


def test_candidate_derivation_rejects_wrong_per_block_counts_with_85_features(
    closeout_root: Path,
) -> None:
    manifest = _candidate_derivation_manifest(closeout_root)
    lineage = closeout_root / "reports/artifacts/g3a_cat_diversity/feature_lineage.csv"
    frame = pd.read_csv(lineage)
    final_mean = frame.index[
        frame["application_stage"].eq("FINAL")
        & frame["block_id"].eq("gefs_mean")
    ][0]
    frame.loc[final_mean, "block_id"] = "gefs_spread"
    frame.to_csv(lineage, index=False)
    manifest = build_artifact_manifest(
        closeout_root,
        additional_specs=[
            {"path": "reports/artifacts/g3a_cat_diversity/candidate_config.json", "role": "selected_cat_candidate_config"},
            {"path": "reports/artifacts/g3a_cat_diversity/feature_lineage.csv", "role": "selected_cat_feature_lineage"},
            {"path": "reports/artifacts/g3a_v3_anchor_test_predictions.parquet", "role": "a4_anchor_test_prediction"},
            {"path": CANONICAL_LOCAL_PREDICTION_PATHS["cat_only"], "role": "a4_composed_test_prediction"},
            {"path": "reports/analysis_runs/gbdt_g3_version_a_a4_changed_target_proof.json", "role": "a4_changed_target_proof"},
        ],
    )
    with pytest.raises(ValueError, match="per-block feature counts"):
        derive_information_candidate(closeout_root, manifest)


def test_true_boolean_plus_blocked_provenance_never_writes_submission(
    closeout_root: Path,
) -> None:
    manifest = build_artifact_manifest(closeout_root)
    decision = {
        "submission_authorized": True,
        "final_action": "AUTHORIZE_INFORMATION_SUBMISSION",
        "states": _states("BLOCKED_PROVENANCE"),
        "artifact_manifest_sha256": manifest_sha256(manifest),
        "candidate_evidence": [],
    }
    output = closeout_root / "submissions"
    template = closeout_root / "open/sample_submission.csv"
    template.parent.mkdir(parents=True, exist_ok=True)
    _sample_template().to_csv(template, index=False)

    with pytest.raises(PermissionError, match="fresh manifested provenance"):
        write_submission_candidates(decision, manifest, closeout_root, output, template)
    assert not output.exists()
    assert not list(closeout_root.rglob("*_submit.csv"))


def test_stale_manifest_never_writes_submission(closeout_root: Path) -> None:
    manifest = build_artifact_manifest(closeout_root)
    decision = {
        "final_action": "AUTHORIZE_INFORMATION_SUBMISSION",
        "states": _states(),
        "artifact_manifest_sha256": manifest_sha256(manifest),
        "candidate_evidence": [],
    }
    path = closeout_root / "reports/analysis_runs/gbdt_g3_version_a_atomic_metrics.csv"
    path.write_text("stale\n1\n", encoding="utf-8")
    output = closeout_root / "submissions"
    template = closeout_root / "open/sample_submission.csv"
    template.parent.mkdir(parents=True, exist_ok=True)
    _sample_template().to_csv(template, index=False)
    with pytest.raises(ValueError, match="stale artifact sha256"):
        write_submission_candidates(decision, manifest, closeout_root, output, template)
    assert not output.exists()


def test_authorization_is_derived_from_fresh_artifacts_not_caller_states(
    closeout_root: Path,
) -> None:
    source_scope = closeout_root / _CANONICAL_PATHS["a0_source_scope"]
    pd.DataFrame(
        [
            {
                "source_id": "gefs",
                "local_state": "ELIGIBLE_FOR_LOCAL_EXPERIMENT",
                "submission_state": "BLOCKED_PROVENANCE",
            }
        ]
    ).to_csv(source_scope, index=False)
    manifest = build_artifact_manifest(closeout_root)

    authorization = derive_closeout_authorization(closeout_root, manifest)

    assert authorization["provenance_status"] == "BLOCKED_PROVENANCE"
    assert authorization["submission_authorized"] is False
    assert authorization["final_action"] == "BLOCKED_PROVENANCE"
    assert build_information_gain_queue(
        closeout_root, manifest, authorization
    ) == []


def test_a4_a5_submission_gate_mismatch_is_derived_as_blocked(
    closeout_root: Path,
) -> None:
    a5_path = closeout_root / _CANONICAL_PATHS["a5_confirmation_decision"]
    a5 = json.loads(a5_path.read_text(encoding="utf-8"))
    a5["submission_authorized"] = True
    a5["submission_block_reason"] = None
    _write_json(a5_path, a5)
    manifest = build_artifact_manifest(closeout_root)
    authorization = derive_closeout_authorization(closeout_root, manifest)
    assert authorization["decision_gate_status"] == "BLOCKED_DECISION_GATE_MISMATCH"
    assert authorization["submission_authorized"] is False


def test_provenance_pass_is_reachable_from_real_four_row_scope(
    closeout_root: Path,
) -> None:
    scope_sources = ["gefs", "kma_safe", "ecmwf_det", "ecmwf_enfo"]
    pd.DataFrame(
        [
            {
                "target": "kpx_group_3",
                "source_id": source_id,
                "submission_state": "PASS",
            }
            for source_id in scope_sources
        ]
    ).to_csv(closeout_root / _CANONICAL_PATHS["a0_source_scope"], index=False)
    selection_sources = [*scope_sources, "ecmwf_thermo"]
    pd.DataFrame(
        [
            {
                "target": "kpx_group_3",
                "source_id": source_id,
                "cutoff_state": "PASS",
                "coverage_state": "PASS",
            }
            for source_id in selection_sources
        ]
    ).to_csv(
        closeout_root / _CANONICAL_PATHS["provenance_v7_source_selection"],
        index=False,
    )
    manifest = build_artifact_manifest(closeout_root)
    authorization = derive_closeout_authorization(closeout_root, manifest)
    assert authorization["provenance_status"] == "PASS"


def test_terminal_distribution_reports_a5_fold_month_failure(
    closeout_root: Path,
) -> None:
    a4_path = closeout_root / _CANONICAL_PATHS["a4_decision"]
    a4 = json.loads(a4_path.read_text(encoding="utf-8"))
    a4["test_distribution"] = {"cat_only": {"guard": "PASS"}}
    _write_json(a4_path, a4)
    pd.DataFrame(
        [
            {
                "composition": "cat_only",
                "gate": "PASS",
                "test_distribution_guard": "PASS",
            }
        ]
    ).to_csv(closeout_root / _CANONICAL_PATHS["a4_composition_metrics"], index=False)
    runs = ["confirm_seed_42", "confirm_seed_20260718"]
    a5_path = closeout_root / _CANONICAL_PATHS["a5_confirmation_decision"]
    a5 = json.loads(a5_path.read_text(encoding="utf-8"))
    a5["final_decision"] = "HOLD_LOCAL_ONLY"
    a5["selected_composition"] = ""
    a5["confirmation_runs"] = runs
    a5["test_distribution"] = {
        run_id: {
            "guard": "FAIL_TEST_FOLD_MONTH_DISTRIBUTION",
            "failed_months": ["2025-03"],
        }
        for run_id in runs
    }
    _write_json(a5_path, a5)
    pd.DataFrame(
        [
            {
                "run_id": run_id,
                "gate": "FAIL_TEST_DISTRIBUTION",
                "test_distribution_guard": "FAIL_TEST_FOLD_MONTH_DISTRIBUTION",
                "g1_g2_exact_parity": True,
            }
            for run_id in runs
        ]
    ).to_csv(closeout_root / _CANONICAL_PATHS["a5_confirmation_metrics"], index=False)
    pd.DataFrame(
        [
            {
                "composition": run_id,
                "split": "test",
                "year_month": "2025-03",
                "fold_month_guard": "FAIL",
            }
            for run_id in runs
        ]
    ).to_csv(
        closeout_root / _CANONICAL_PATHS["a5_confirmation_distribution"],
        index=False,
    )
    manifest = build_artifact_manifest(closeout_root)
    authorization = derive_closeout_authorization(closeout_root, manifest)
    assert authorization["distribution_status"] == "FAIL_A5_CONFIRMATION_DISTRIBUTION"


def test_analytical_manifest_can_close_locally_but_submission_grade_fails_closed(
    closeout_root: Path,
) -> None:
    manifest = build_artifact_manifest(closeout_root)
    assert validate_artifact_manifest(manifest, closeout_root, grade="analytical") is None
    missing_roles = {
        spec["role"] for spec in SUBMISSION_GRADE_ARTIFACT_INVENTORY
    }.difference(row["role"] for row in manifest["artifacts"])
    assert "provenance_ecmwf_license_attribution" in missing_roles
    assert "a5_confirm_final_model" in missing_roles
    with pytest.raises(ValueError, match="submission-grade artifact roles"):
        validate_artifact_manifest(manifest, closeout_root, grade="submission")
