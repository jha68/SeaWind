from __future__ import annotations

import json
import subprocess
import sys
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import closeout_gbdt_v9 as closeout
import confirm_gbdt_v9 as confirmer
import report_results
from audit_gbdt_v9_sources import FEATURE_ENTRY_COLUMNS, SOURCE_INVENTORY_COLUMNS
from closeout_gbdt_v9 import (
    PROVENANCE_REQUIRED_FIELDS,
    audit_submission_provenance,
    authorize_final_refit,
    recompute_test_feature_sha256,
    resolve_v9_terminal_state,
    write_v9_closeout,
)
from confirm_gbdt_v9 import (
    FROZEN_CONFIRMATION_SEED,
    execute_confirmation,
    main as confirmation_main,
    recompute_confirmation_from_task7,
    run_confirmation,
)
from gbdt_v9 import canonical_sha256, load_v9_contract
from mos_gbdt_v9 import MOS_COLUMNS
from train_gbdt_backbone_v3 import file_sha256
from validation_gbdt_v3 import CAPACITY_KWH


ROOT = Path(__file__).resolve().parents[1]
CONTRACT = load_v9_contract(ROOT / "configs/gbdt_v9_contract.json")
SHA = "a" * 64


def _selected_candidate(
    *,
    portfolio_status: str = "PROMOTE_V9_LGB_SLOT",
    candidate_id: str = "C4",
    candidate_run_id: str = "v9_lgb_full_source",
) -> dict:
    return {
        "selected_candidate_id": candidate_id,
        "selected_candidate_run_id": candidate_run_id,
        "selected_parent_id": candidate_id,
        "selected_parent_run_id": candidate_run_id,
        "candidate_policy": "FROZEN_SELECTED_PARENT_F1_F2_F3",
        "candidate_lineage_sha256": SHA,
        "portfolio_status": portfolio_status,
        "task7_evidence_sha256": "b" * 64,
    }


def _selected_c6_candidate() -> dict:
    return {
        "selected_candidate_id": "C6",
        "selected_candidate_run_id": "v9_lgb_full_mos",
        "selected_parent_id": "C4",
        "selected_parent_run_id": "v9_lgb_full_source",
        "candidate_policy": "AUTHORIZED_C6_ACTUAL_F3",
        "candidate_lineage_sha256": "c" * 64,
        "portfolio_status": "PROMOTE_V9_LGB_SLOT",
        "task7_evidence_sha256": "d" * 64,
    }


def _signed_task7_c6_evidence(**overrides: object) -> dict[str, object]:
    evidence: dict[str, object] = {
        "c6_branch_state": "PROMOTION_ELIGIBLE",
        "c6_authorization_sha256": "1" * 64,
        "c6_pipeline_sha256": "2" * 64,
        "availability_ablation_sha256": "3" * 64,
        "actual_c6_f3_identity_sha256": "4" * 64,
        "ablated_signature_sha256": "5" * 64,
        "ablated_prediction_sha256": "6" * 64,
        "ablated_model_hashes_sha256": "7" * 64,
    }
    evidence.update(overrides)
    return evidence


def _passing_perturbation(**overrides: object) -> dict:
    payload: dict[str, object] = {
        "seed": FROZEN_CONFIRMATION_SEED,
        "mode": "DETERMINISTIC_DAY_BLOCK_RESAMPLING",
        "selected_candidate_id": "C4",
        "selected_candidate_run_id": "v9_lgb_full_source",
        "candidate_policy": "FROZEN_SELECTED_PARENT_F1_F2_F3",
        "candidate_lineage_sha256": SHA,
        "evaluated_candidate_ids": ["C4"],
        "task7_evidence_sha256": "b" * 64,
        "portfolio_total_delta": 0.0,
        "ficr_delta": 0.0,
        "hard_cohort_deltas": {
            "g1_2023_12": 0.0,
            "g1_2024_01": 0.0,
            "g2_2023_12": 0.0,
            "g2_2024_01": 0.0,
            "g3_2023_11": 0.0,
            "g3_2024_01": 0.0,
        },
    }
    payload.update(overrides)
    payload["perturbation_evidence_sha256"] = canonical_sha256(payload)
    return payload


def _write_self_hashed_json(path: Path, payload: dict) -> dict:
    result = deepcopy(payload)
    result["config_sha256"] = canonical_sha256(result)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, sort_keys=True) + "\n", encoding="utf-8")
    return result


def _write_budget_fold_signature(
    root: Path,
    *,
    candidate_id: str,
    run_id: str,
    fold_id: str,
    target: str,
) -> Path:
    from train_gbdt_v9 import SIGNATURE_FIELDS, _signature_hash

    contract = json.loads(
        (root / "configs/gbdt_v9_contract.json").read_text(encoding="utf-8")
    )
    catalog = json.loads(
        (root / "configs/gbdt_v9_candidate_catalog.json").read_text(
            encoding="utf-8"
        )
    )
    signature = {field: "evidence" for field in SIGNATURE_FIELDS}
    signature.update(
        {
            "candidate_id": candidate_id,
            "run_id": run_id,
            "fold_id": fold_id,
            "target": target,
            "contract_sha256": contract["config_sha256"],
            "catalog_sha256": catalog["config_sha256"],
            "fold_schema": contract["fold_schema"],
            "fold_definition": {},
            "code_hashes": {},
            "software_versions": {},
            "selected_columns": [],
            "candidate_spec": {},
            "artifact_contents": {},
        }
    )
    signature["artifact_signature"] = _signature_hash(signature)
    path = (
        root
        / "reports/artifacts"
        / f"gbdt_v9_{run_id}"
        / fold_id
        / target
        / "artifact_signature.json"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(signature), encoding="utf-8")
    return path


def _write_execution_audit(
    report_dir: Path,
    *,
    retained_generation: int,
    retained_mos: int,
    discarded_generation_lower_bound: int,
    discarded_mos_lower_bound: int,
) -> dict:
    return _write_self_hashed_json(
        report_dir / "gbdt_v9_execution_audit.json",
        {
            "version": "gbdt_v9_execution_audit_v1",
            "scope": "TASK10_ALL_EXECUTION_ATTEMPTS",
            "count_semantics": "COMPLETED_FIT_LOWER_BOUND",
            "contract_sha256": CONTRACT.config_sha256,
            "partial_attempts_excluded": True,
            "retained_completed_fits": {
                "generation_outer_fits": retained_generation,
                "mos_auxiliary_prepromotion_fits": retained_mos,
            },
            "discarded_completed_fit_lower_bounds": {
                "generation_outer_fits": discarded_generation_lower_bound,
                "mos_auxiliary_prepromotion_fits": discarded_mos_lower_bound,
            },
            "actual_execution_lower_bounds": {
                "generation_outer_fits": (
                    retained_generation + discarded_generation_lower_bound
                ),
                "mos_auxiliary_prepromotion_fits": (
                    retained_mos + discarded_mos_lower_bound
                ),
            },
            "evidence_basis": [
                "completed generation fits counted from Task 10 execution logs",
                "completed MOS fits counted from invalidated C6 attempts",
            ],
        },
    )


def _evidence_entry(root: Path, relative: str) -> dict[str, object]:
    path = root / relative
    return {
        "path": relative,
        "sha256": file_sha256(path),
        "size_bytes": path.stat().st_size,
    }


def _verified_provenance_inputs(tmp_path: Path) -> tuple[Path, dict]:
    analysis = tmp_path / "reports/analysis_runs"
    configs = tmp_path / "configs"
    open_dir = tmp_path / "open"
    analysis.mkdir(parents=True)
    configs.mkdir()
    open_dir.mkdir()
    pd.DataFrame(
        {
            "forecast_id": ["forecast_0001", "forecast_0002"],
            "forecast_kst_dtm": ["2026-01-01 01:00:00", "2026-01-01 02:00:00"],
            "kpx_group_1": [0.0, 0.0],
            "kpx_group_2": [0.0, 0.0],
            "kpx_group_3": [0.0, 0.0],
        }
    ).to_csv(open_dir / "sample_submission.csv", index=False)
    source_contract = {
        "version": "fixture_source_contract_v1",
        "blocks": {
            "gefs": {
                "availability_evidence": "PROVIDER_OBJECT_TIMESTAMP",
                "expected_scripts": [
                    "evidence/collect_gefs.py",
                    "evidence/preprocess_gefs.py",
                    "evidence/select_gefs_issue.py",
                ],
                "raw_required_for_submission": True,
            }
        },
    }
    (configs / "gbdt_v6_external_data_contract.json").write_text(
        json.dumps(source_contract, sort_keys=True) + "\n", encoding="utf-8"
    )
    feature_manifest = _write_self_hashed_json(
        configs / "gbdt_v9_feature_manifest.json",
        {
            "version": "gbdt_v9_feature_manifest_v1",
            "manifest_kind": "SOURCE_ALLOWLIST_MANIFEST",
            "source_contract_version": "fixture_source_contract_v1",
            "catalog_version": "fixture_catalog_v1",
            "ordering": "native_then_catalog_block_then_lexical_feature",
            "final_candidate_schema": {
                "state": "REQUIRED_BEFORE_CANDIDATE_METRICS",
                "separate_self_hash_required": True,
                "phase0_manifest_mutation_allowed": False,
            },
            "features": [],
            "frozen_caps": {
                "kma_compact": 96,
                "gefs": 48,
                "ecmwf_det": 36,
                "interaction": 64,
                "mos": 6,
            },
            "deferred_blocks": {
                "interaction": {"state": "NOT_MATERIALIZED", "maximum_columns": 64},
                "mos": {
                    "state": "NOT_MATERIALIZED",
                    "exact_columns": 6,
                    "contract_columns": [],
                },
            },
        },
    )
    source_inventory = pd.DataFrame(
        [
            {
                "source_id": "gefs",
                "source_family": "GEFS",
                "target": "kpx_group_1",
                "wide_path": "evidence/test_features.parquet",
                "row_count": 2,
                "unique_hours": 2,
                "first_target_time": "2026-01-01T01:00:00+09:00",
                "last_target_time": "2026-01-01T02:00:00+09:00",
                "eligible_rows": 2,
                "missing_rows": 0,
                "minimum_cutoff_margin_seconds": 3600.0,
                "availability_evidence": "PROVIDER_OBJECT_TIMESTAMP",
                "provenance_state": "PASS",
                "model_scope_state": "MODEL_ELIGIBLE",
                "exclusion_reason": "",
            }
        ],
        columns=SOURCE_INVENTORY_COLUMNS,
    )
    inventory_path = analysis / "gbdt_v9_source_inventory.csv"
    source_inventory.to_csv(inventory_path, index=False)
    feature_inventory_path = analysis / "gbdt_v9_feature_inventory.csv"
    pd.DataFrame(columns=FEATURE_ENTRY_COLUMNS).to_csv(
        feature_inventory_path, index=False
    )

    evidence_dir = tmp_path / "evidence"
    evidence_dir.mkdir()
    for name, content in {
        "collect_gefs.py": "def collect(): return 'primary'\n",
        "preprocess_gefs.py": "def preprocess(frame): return frame\n",
        "select_gefs_issue.py": "def select_issue(rows): return rows[0]\n",
        "gefs_availability.json": '{"status":"PASS"}\n',
        "gefs_terms.txt": "fixture redistribution terms\n",
        "gefs_raw.grib2": "raw fixture bytes\n",
        "environment.lock": "pandas==2.2.3\n",
    }.items():
        (evidence_dir / name).write_text(content, encoding="utf-8")
    test_features = pd.DataFrame({"f1": [1.0, 2.0], "f2": [float("nan"), 3.0]})
    test_feature_path = evidence_dir / "test_features.parquet"
    test_features.to_parquet(test_feature_path, index=False)
    test_schema = _write_self_hashed_json(
        evidence_dir / "test_feature_schema.json",
        {
            "version": "gbdt_v9_test_feature_schema_v1",
            "columns": [
                {"name": "f1", "dtype": "float64", "allow_nan": False},
                {"name": "f2", "dtype": "float64", "allow_nan": True},
            ],
        },
    )
    feature_hash = recompute_test_feature_sha256(test_features, test_schema)
    audit_payload = {
        "version": "gbdt_v9_integrity_audit_v1",
        "status": "PASS",
        "teacher_blind": True,
        "source_contract": "configs/gbdt_v6_external_data_contract.json",
        "sample_timestamp_source": "open/sample_submission.csv",
        "source_rows": 1,
        "allowed_feature_count": 0,
        "rejected_feature_count": 0,
        "manifest_config_sha256": feature_manifest["config_sha256"],
        "availability_semantics": {
            "gefs": {
                "contract_evidence": "PROVIDER_OBJECT_TIMESTAMP",
                "publication_evidence_verified": True,
                "submission_provenance_state": "PASS",
            }
        },
        "artifact_sha256": {
            "configs/gbdt_v9_feature_manifest.json": file_sha256(
                configs / "gbdt_v9_feature_manifest.json"
            ),
            "reports/analysis_runs/gbdt_v9_source_inventory.csv": file_sha256(
                inventory_path
            ),
            "reports/analysis_runs/gbdt_v9_feature_inventory.csv": file_sha256(
                feature_inventory_path
            ),
        },
        "read_policy": {
            "external_contract_paths_only": True,
            "sample_timestamp_column_only": True,
            "target_values_read": False,
            "prediction_values_read": False,
            "score_values_read": False,
        },
    }
    _write_self_hashed_json(analysis / "gbdt_v9_integrity_audit.json", audit_payload)
    artifact_manifest = {
        "version": "gbdt_v9_submission_provenance_manifest_v1",
        "phase0_integrity_audit": _evidence_entry(
            tmp_path, "reports/analysis_runs/gbdt_v9_integrity_audit.json"
        ),
        "source_contract": _evidence_entry(
            tmp_path, "configs/gbdt_v6_external_data_contract.json"
        ),
        "source_evidence": {
            "gefs": {
                "source_location": "s3://noaa-gefs-pds",
                "collection_method": _evidence_entry(
                    tmp_path, "evidence/collect_gefs.py"
                ),
                "collection_timestamp": "2026-07-19T00:00:00+00:00",
                "availability_issue_evidence": _evidence_entry(
                    tmp_path, "evidence/gefs_availability.json"
                ),
                "license_terms_evidence": _evidence_entry(
                    tmp_path, "evidence/gefs_terms.txt"
                ),
                "issue_fallback_collection_code": [
                    _evidence_entry(tmp_path, "evidence/collect_gefs.py"),
                    _evidence_entry(tmp_path, "evidence/select_gefs_issue.py"),
                ],
            }
        },
        "preprocessing_code": [
            _evidence_entry(tmp_path, "evidence/preprocess_gefs.py")
        ],
        "environment_lock": _evidence_entry(
            tmp_path, "evidence/environment.lock"
        ),
        "raw_or_reconstructible_files": [
            _evidence_entry(tmp_path, "evidence/gefs_raw.grib2")
        ],
        "test_feature_artifact": _evidence_entry(
            tmp_path, "evidence/test_features.parquet"
        ),
        "test_feature_schema": _evidence_entry(
            tmp_path, "evidence/test_feature_schema.json"
        ),
        "selected_candidate_lineage": _selected_candidate(),
        "canonical_sample_test_keys": _evidence_entry(
            tmp_path, "open/sample_submission.csv"
        ),
        "test_feature_rebuild_recipe": {
            "version": "gbdt_v9_test_feature_rebuild_v1",
            "implementation": "INTERNAL_BUILD_FEATURE_BUNDLE_THEN_BUILD_V9_BUNDLE",
            "nan_policy": "FLOAT64_NATIVE_MISSING_ALLOWED_INFINITY_FORBIDDEN",
            "code_sha256": {},
            "raw_input_sha256": {},
        },
        "deterministic_test_feature_hash": feature_hash,
    }
    artifact_manifest["test_feature_rebuild_recipe"]["config_sha256"] = (
        canonical_sha256(artifact_manifest["test_feature_rebuild_recipe"])
    )
    artifact_manifest["config_sha256"] = canonical_sha256(artifact_manifest)
    return inventory_path, artifact_manifest


def _refresh_phase0_bindings(root: Path, artifact_manifest: dict) -> None:
    audit_path = root / "reports/analysis_runs/gbdt_v9_integrity_audit.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    for relative in tuple(audit["artifact_sha256"]):
        audit["artifact_sha256"][relative] = file_sha256(root / relative)
    _write_self_hashed_json(audit_path, audit)
    artifact_manifest["phase0_integrity_audit"] = _evidence_entry(
        root, "reports/analysis_runs/gbdt_v9_integrity_audit.json"
    )
    artifact_manifest["config_sha256"] = canonical_sha256(artifact_manifest)


def _signed_passing_provenance() -> dict:
    result = {
        "version": "gbdt_v9_submission_provenance_v2",
        "status": "PASS",
        "failure_reasons": [],
        "checks": {field: True for field in PROVENANCE_REQUIRED_FIELDS},
        "contract_sha256": CONTRACT.config_sha256,
    }
    result["config_sha256"] = canonical_sha256(result)
    return result


def _passing_closeout_evidence() -> dict:
    provenance = _signed_passing_provenance()
    confirmation = run_confirmation(
        _selected_candidate(), _passing_perturbation(), CONTRACT
    )
    return {
        "native_replay": {"status": "PASS"},
        "source_fusion": {"status": "PASS"},
        "f3_confirmation": {"status": "PASS"},
        "portfolio": {
            "status": "PROMOTE_V9_LGB_SLOT",
            "task7_evidence_sha256": "b" * 64,
        },
        "confirmation": confirmation,
        "confirmation_recomputed": deepcopy(confirmation),
        "provenance": provenance,
        "provenance_recomputed": deepcopy(provenance),
    }


def _task7_dayblock_evidence() -> dict:
    rows: list[dict[str, object]] = []
    cohorts = [
        ("kpx_group_1", "G12-F2", "2023-12-05T01:00:00"),
        ("kpx_group_1", "G12-F3", "2024-01-05T01:00:00"),
        ("kpx_group_2", "G12-F2", "2023-12-06T01:00:00"),
        ("kpx_group_2", "G12-F3", "2024-01-06T01:00:00"),
        ("kpx_group_3", "G3-F2", "2023-11-05T01:00:00"),
        ("kpx_group_3", "G3-F3", "2024-01-07T01:00:00"),
    ]
    for target, fold_id, timestamp in cohorts:
        capacity = float(CAPACITY_KWH[target])
        for offset in range(2):
            rows.append(
                {
                    "target": target,
                    "fold_id": fold_id,
                    "forecast_kst_dtm": pd.Timestamp(timestamp)
                    + pd.Timedelta(hours=offset),
                    "actual": 0.5 * capacity,
                    "capacity": capacity,
                    "anchor_prediction": 0.45 * capacity,
                    "prediction": 0.47 * capacity,
                }
            )
    return {
        "selected_candidate": _selected_candidate(),
        "rows": pd.DataFrame(rows),
        "decision": {"status": "PROMOTE_V9_LGB_SLOT"},
        "task7_evidence_sha256": "b" * 64,
    }


def _write_surface_decision(root: Path, *, replay_status: str) -> Path:
    report_dir = root / "reports/analysis_runs"
    report_dir.mkdir(parents=True, exist_ok=True)
    if replay_status == "FAIL":
        payload = {
            "version": "gbdt_v9_surface_decision_v1",
            "fold_schema": CONTRACT.fold_schema,
            "status": "CLOSED_NATIVE_REPLAY_FAILED",
            "selected_candidate_id": None,
            "selected_run_id": None,
            "replay": {"status": "FAIL"},
            "contract_sha256": CONTRACT.config_sha256,
        }
    else:
        payload = {
            "version": "gbdt_v9_surface_decision_v1",
            "fold_schema": CONTRACT.fold_schema,
            "status": "RETAIN_C0_TRAINING_SURFACE",
            "selected_candidate_id": "C0",
            "selected_run_id": "v9_lgb_native_replay",
            "replay": {"status": "PASS"},
            "contract_sha256": CONTRACT.config_sha256,
        }
    payload["config_sha256"] = canonical_sha256(payload)
    path = report_dir / "gbdt_v9_surface_decision.json"
    path.write_text(json.dumps(payload, sort_keys=True) + "\n", encoding="utf-8")
    return path


def _copy_v9_contract(root: Path) -> None:
    (root / "configs").mkdir(parents=True, exist_ok=True)
    for name in (
        "gbdt_v9_contract.json",
        "gbdt_v9_candidate_catalog.json",
        "gbdt_v9_mos_contract.json",
    ):
        (root / "configs" / name).write_bytes(
            (ROOT / "configs" / name).read_bytes()
        )


def _forward_selection(total: float, ficr: float, worst: float) -> SimpleNamespace:
    return SimpleNamespace(
        selected_candidate_id="C4",
        selected_run_id="v9_lgb_full_source",
        ranking=(("C4", total, ficr, worst, 10, 4),),
    )


def _write_minimal_standalone_rows(root: Path) -> dict:
    directory = root / "reports/analysis_runs/gbdt_v9_standalone_diagnostics"
    directory.mkdir(parents=True)
    pd.DataFrame(
        [
            {
                "target": "kpx_group_1",
                "fold_id": f"G12-{stage}",
                "forecast_kst_dtm": f"2024-01-0{index}T01:00:00",
                "actual": 1.0,
                "capacity": CAPACITY_KWH["kpx_group_1"],
                "candidate_prediction": 1.0,
                "control_prediction": 1.0,
            }
            for index, stage in enumerate(("F2", "F3"), start=1)
        ]
    ).to_csv(directory / "gbdt_v9_standalone_rows.csv", index=False)
    return {
        "candidate_id": "C4",
        "candidate_run_id": "v9_lgb_full_source",
    }


def test_confirmation_calls_only_the_frozen_selected_policy_with_frozen_seed() -> None:
    calls: list[tuple[dict, int]] = []

    def perturbation(selected_candidate: dict, *, seed: int) -> dict:
        calls.append((selected_candidate, seed))
        return _passing_perturbation(seed=seed)

    result = run_confirmation(_selected_candidate(), perturbation, CONTRACT)

    assert calls == [(_selected_candidate(), FROZEN_CONFIRMATION_SEED)]
    assert result["status"] == "PASS"
    assert result["selected_candidate_id"] == "C4"
    assert result["evaluated_candidate_ids"] == ["C4"]
    assert result["seed"] == 20260719
    assert result["outer_fit_count"] == 0
    assert result["deterministic_equivalent"] is True
    assert result["perturbation"] == _passing_perturbation()
    assert result["config_sha256"] == canonical_sha256(result)


def test_confirmation_is_recomputed_from_current_task7_rows_not_self_rehashed() -> None:
    task7 = _task7_dayblock_evidence()
    expected = recompute_confirmation_from_task7(
        task7, seed=FROZEN_CONFIRMATION_SEED, contract=CONTRACT
    )
    assert expected["status"] == "PASS"

    semantic_tamper = deepcopy(expected)
    semantic_tamper["portfolio_total_delta"] = -0.0002
    semantic_tamper["config_sha256"] = canonical_sha256(semantic_tamper)
    evidence = _passing_closeout_evidence()
    evidence["confirmation"] = semantic_tamper
    evidence["confirmation_recomputed"] = expected

    assert authorize_final_refit(evidence) is False


def test_invalid_seed_fails_before_loading_even_an_upstream_closed_branch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/gbdt_v9_contract.json").write_bytes(
        (ROOT / "configs/gbdt_v9_contract.json").read_bytes()
    )
    monkeypatch.setattr(
        confirmer,
        "load_signed_task7_evidence",
        lambda *_args, **_kwargs: pytest.fail("Task 7 loaded before seed validation"),
    )

    with pytest.raises(ValueError, match="seed|20260719"):
        execute_confirmation(
            42,
            tmp_path / "reports/analysis_runs",
            root=tmp_path,
        )


@pytest.mark.parametrize(
    ("field", "value", "reason"),
    [
        ("portfolio_total_delta", -0.0002, "portfolio_total"),
        ("ficr_delta", -0.0004, "ficr"),
        (
            "hard_cohort_deltas",
            {
                "g1_2023_12": -0.001,
                "g1_2024_01": 0.0,
                "g2_2023_12": 0.0,
                "g2_2024_01": 0.0,
                "g3_2023_11": 0.0,
                "g3_2024_01": 0.0,
            },
            "worst_hard_cohort",
        ),
    ],
)
def test_confirmation_hold_thresholds_are_inclusive(
    field: str, value: object, reason: str
) -> None:
    result = run_confirmation(
        _selected_candidate(), _passing_perturbation(**{field: value}), CONTRACT
    )

    assert result["status"] == "HOLD"
    assert reason in result["hold_reasons"]


def test_confirmation_rejects_seed_or_policy_drift_and_does_not_run_closed_path() -> None:
    with pytest.raises(ValueError, match="seed"):
        run_confirmation(
            _selected_candidate(), _passing_perturbation(seed=42), CONTRACT
        )
    with pytest.raises(PermissionError, match="frozen|selected|policy"):
        run_confirmation(
            _selected_candidate(),
            _passing_perturbation(evaluated_candidate_ids=["C4", "C5"]),
            CONTRACT,
        )

    called = False

    def must_not_run(_selected_candidate: dict, *, seed: int) -> dict:
        nonlocal called
        called = True
        raise AssertionError(seed)

    result = run_confirmation(
        _selected_candidate(portfolio_status="CLOSED_NO_ENSEMBLE_GAIN"),
        must_not_run,
        CONTRACT,
    )
    assert called is False
    assert result["status"] == "NOT_RUN_UPSTREAM_CLOSED"
    assert result["outer_fit_count"] == 0


def test_confirmation_rejects_incomplete_cohorts_or_unbound_perturbation() -> None:
    incomplete = _passing_perturbation(
        hard_cohort_deltas={"g1_2023_12": 0.0}
    )
    with pytest.raises(ValueError, match="hard.cohort|cohort.*exact|incomplete"):
        run_confirmation(_selected_candidate(), incomplete, CONTRACT)

    unbound = _passing_perturbation(task7_evidence_sha256="d" * 64)
    with pytest.raises(PermissionError, match="Task 7|signed|bound"):
        run_confirmation(_selected_candidate(), unbound, CONTRACT)

    tampered = _passing_perturbation()
    tampered["portfolio_total_delta"] = 1.0
    with pytest.raises(ValueError, match="hash|content|evidence"):
        run_confirmation(_selected_candidate(), tampered, CONTRACT)


@pytest.mark.parametrize("missing_field", PROVENANCE_REQUIRED_FIELDS)
def test_missing_any_submission_provenance_field_holds(
    tmp_path: Path, missing_field: str,
) -> None:
    source_inventory, artifact_manifest = _verified_provenance_inputs(tmp_path)
    source_evidence = artifact_manifest["source_evidence"]["gefs"]
    if missing_field in source_evidence:
        del source_evidence[missing_field]
    else:
        del artifact_manifest[missing_field]
    artifact_manifest["config_sha256"] = canonical_sha256(artifact_manifest)

    result = audit_submission_provenance(
        source_inventory, artifact_manifest, CONTRACT
    )

    assert result["status"] == "HOLD_PROVENANCE"
    assert result["checks"][missing_field] is False
    assert any(missing_field in reason for reason in result["failure_reasons"])
    assert result["config_sha256"] == canonical_sha256(result)


def test_arbitrary_two_column_feature_parquet_can_never_pass_provenance(
    tmp_path: Path,
) -> None:
    source_inventory, artifact_manifest = _verified_provenance_inputs(tmp_path)
    artifact_manifest["canonical_sample_test_keys"] = _evidence_entry(
        tmp_path, "evidence/gefs_availability.json"
    )
    artifact_manifest["config_sha256"] = canonical_sha256(artifact_manifest)

    result = audit_submission_provenance(
        source_inventory, artifact_manifest, CONTRACT
    )

    assert result["status"] == "HOLD_PROVENANCE"
    reasons = " ".join(result["failure_reasons"])
    assert "signed Task 7" in reasons
    assert "final feature schema" in reasons
    assert "canonical sample/test keys" in reasons
    assert "internal test feature rebuild" in reasons
    assert "per-eligible-source raw" in reasons
    assert result["source_count"] == 1
    assert result["test_feature_recomputed_sha256"] is None


@pytest.mark.parametrize(
    ("parent_id", "parent_run_id"),
    [
        ("C4", "v9_lgb_full_source"),
        ("C5", "v9_lgb_full_interaction"),
    ],
)
def test_c6_canonical_rebuild_uses_selected_parent_then_full_history_mos(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    parent_id: str,
    parent_run_id: str,
) -> None:
    keys = pd.DataFrame(
        {
            "forecast_id": ["forecast_0001", "forecast_0002"],
            "forecast_kst_dtm": pd.to_datetime(
                ["2026-01-01 01:00:00", "2026-01-01 02:00:00"]
            ),
        }
    )
    (tmp_path / "open").mkdir()
    keys.assign(**{target: 0.0 for target in closeout.TARGET_COLS}).to_csv(
        tmp_path / "open/sample_submission.csv", index=False
    )
    base = SimpleNamespace(
        test_df=keys.copy(deep=True),
        train_df=pd.DataFrame(index=pd.RangeIndex(2)),
    )
    parent = SimpleNamespace(
        base=base,
        x_test={
            target: pd.DataFrame(
                {"parent_feature": pd.Series([1.0, 2.0], dtype="float64")}
            )
            for target in closeout.TARGET_COLS
        },
        x_train={
            target: pd.DataFrame(
                {"parent_feature": pd.Series([3.0, 4.0], dtype="float64")}
            )
            for target in closeout.TARGET_COLS
        },
        feature_columns={target: ["parent_feature"] for target in closeout.TARGET_COLS},
        audit={"v9": {"candidate_id": parent_id, "run_id": parent_run_id}},
    )
    augmented = deepcopy(parent)
    for target in closeout.TARGET_COLS:
        for offset, column in enumerate(MOS_COLUMNS):
            augmented.x_test[target][column] = pd.Series(
                [10.0 + offset, 20.0 + offset], dtype="float64"
            )

    candidates = {
        "C4": SimpleNamespace(candidate_id="C4", run_id="v9_lgb_full_source"),
        "C5": SimpleNamespace(
            candidate_id="C5", run_id="v9_lgb_full_interaction"
        ),
        "C6": SimpleNamespace(candidate_id="C6", run_id="v9_lgb_full_mos"),
    }
    monkeypatch.setattr(
        closeout,
        "load_v9_catalog",
        lambda *_args, **_kwargs: SimpleNamespace(by_id=lambda value: candidates[value]),
    )
    monkeypatch.setattr(closeout, "load_v9_contract", lambda *_args: object())
    monkeypatch.setattr(
        closeout,
        "load_v9_mos_contract",
        lambda *_args: SimpleNamespace(
            columns=MOS_COLUMNS,
            feature_sources=("gfs", "ldaps", "kma_compact"),
        ),
    )
    monkeypatch.setattr(closeout, "build_feature_bundle", lambda *_args: object())
    monkeypatch.setattr(closeout, "_load_external_source_frames", lambda *_args: {})

    built: list[str] = []

    def fake_build(_native: object, candidate: object, *_args: object) -> object:
        built.append(candidate.candidate_id)
        return parent

    monkeypatch.setattr(closeout, "build_v9_bundle", fake_build)
    monkeypatch.setattr(
        closeout,
        "materialize_v9_candidate_target_schema",
        lambda _schema, candidate_id, _target: [
            {
                "position": 0,
                "feature": "parent_feature",
                "dtype": "float64",
                "source_lineage": ["gfs"],
                "block_id": "native",
            }
        ]
        if candidate_id == parent_id
        else (_ for _ in ()).throw(AssertionError("C6 has no core frozen schema")),
    )
    seen: dict[str, object] = {}
    signed_c6_evidence = _signed_task7_c6_evidence()

    def fake_augment(
        root: Path,
        bundle: object,
        *,
        selected_parent_id: str,
        selected_parent_run_id: str,
        signed_task7_c6_evidence: object,
    ) -> object:
        seen.update(
            root=root,
            bundle=bundle,
            selected_parent_id=selected_parent_id,
            selected_parent_run_id=selected_parent_run_id,
            signed_task7_c6_evidence=signed_task7_c6_evidence,
        )
        return augmented, {"config_sha256": "c" * 64}

    monkeypatch.setattr(closeout, "_augment_canonical_c6_test_bundle", fake_augment)

    surfaces, schemas, rebuilt_keys, c6_lineage = (
        closeout._rebuild_canonical_test_feature_surface(
        tmp_path,
        "C6",
        "v9_lgb_full_mos",
        {"config_sha256": "a" * 64},
        {
            "mos": {
                "state": "DEFERRED_CONDITIONAL_C6",
                "contract_columns": list(MOS_COLUMNS),
            }
        },
        selected_parent_id=parent_id,
        selected_parent_run_id=parent_run_id,
        signed_task7_c6_evidence=signed_c6_evidence,
        )
    )

    assert built == [parent_id]
    assert seen == {
        "root": tmp_path,
        "bundle": parent,
        "selected_parent_id": parent_id,
        "selected_parent_run_id": parent_run_id,
        "signed_task7_c6_evidence": signed_c6_evidence,
    }
    assert rebuilt_keys.equals(keys)
    assert c6_lineage == {"config_sha256": "c" * 64}
    for target in closeout.TARGET_COLS:
        assert list(surfaces[target]) == ["parent_feature", *MOS_COLUMNS]
        assert [row["feature"] for row in schemas[target]] == [
            "parent_feature",
            *MOS_COLUMNS,
        ]
        assert [row["position"] for row in schemas[target]] == list(
            range(1 + len(MOS_COLUMNS))
        )
        assert all(row["block_id"] == "mos" for row in schemas[target][-6:])


def test_c6_canonical_mos_loader_rejects_missing_task6_artifacts(
    tmp_path: Path,
) -> None:
    with pytest.raises((FileNotFoundError, ValueError), match="MOS|C6|artifact"):
        closeout._load_canonical_c6_mos_artifacts(
            tmp_path,
            selected_parent_id="C4",
            selected_parent_run_id="v9_lgb_full_source",
            signed_task7_c6_evidence=_signed_task7_c6_evidence(),
        )


@pytest.mark.parametrize("lineage_state", ["missing", "stale"])
def test_c6_provenance_rejects_missing_or_stale_mos_test_lineage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    lineage_state: str,
) -> None:
    inventory_path, artifact_manifest = _verified_provenance_inputs(tmp_path)
    selected = _selected_c6_candidate()
    artifact_manifest["selected_candidate_lineage"] = selected
    if lineage_state == "stale":
        stale = {
            "version": "gbdt_v9_c6_mos_test_lineage_v1",
            "selected_candidate_id": "C6",
            "selected_candidate_run_id": "v9_lgb_full_mos",
            "selected_parent_id": "C5",
            "selected_parent_run_id": "v9_lgb_full_interaction",
        }
        stale["config_sha256"] = canonical_sha256(stale)
        artifact_manifest["c6_mos_test_lineage"] = stale
    artifact_manifest["config_sha256"] = canonical_sha256(artifact_manifest)
    monkeypatch.setattr(
        closeout,
        "load_signed_task7_evidence",
        lambda *_args, **_kwargs: {
            "decision": {"status": "PROMOTE_V9_LGB_SLOT"},
            "selected_candidate": selected,
            "task7_evidence_sha256": selected["task7_evidence_sha256"],
        },
    )

    result = audit_submission_provenance(
        inventory_path, artifact_manifest, CONTRACT
    )

    assert result["status"] == "HOLD_PROVENANCE"
    assert result["checks"]["test_feature_rebuild_recipe"] is False
    assert any(
        "c6_mos_test_lineage" in reason and lineage_state in reason
        for reason in result["failure_reasons"]
    )


@pytest.mark.parametrize("mismatch", ["pipeline", "ablation"])
def test_c6_canonical_mos_loader_rejects_rehashed_task6_evidence_not_signed_by_task7(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mismatch: str,
) -> None:
    analysis = tmp_path / "reports/analysis_runs"
    output = tmp_path / "reports/artifacts/gbdt_v9_c6_mos"
    analysis.mkdir(parents=True)
    output.mkdir(parents=True)
    (analysis / "gbdt_v9_forward_selection.json").write_text("{}\n")
    (analysis / "gbdt_v9_surface_decision.json").write_text("{}\n")
    authorization = SimpleNamespace(
        selected_parent_id="C4", authorization_sha256="a" * 64
    )
    candidates = {
        "C4": SimpleNamespace(candidate_id="C4", run_id="v9_lgb_full_source"),
        "C6": SimpleNamespace(candidate_id="C6", run_id="v9_lgb_full_mos"),
    }
    monkeypatch.setattr(closeout, "load_v9_contract", lambda *_args: object())
    monkeypatch.setattr(
        closeout,
        "load_v9_catalog",
        lambda *_args, **_kwargs: SimpleNamespace(by_id=lambda value: candidates[value]),
    )
    monkeypatch.setattr(closeout, "authorize_c6", lambda *_args, **_kwargs: authorization)
    monkeypatch.setattr(closeout, "verify_c6_authorization", lambda supplied: supplied)
    monkeypatch.setattr(
        closeout,
        "load_v9_mos_contract",
        lambda *_args: SimpleNamespace(
            columns=MOS_COLUMNS,
            feature_sources=("gfs", "ldaps", "kma_compact"),
            test_prediction_mode="full_historical_refit",
            config_sha256="b" * 64,
        ),
    )
    ablation = {"status": "PASS_STABLE"}
    ablation["config_sha256"] = canonical_sha256(ablation)
    (output / "gbdt_v9_c6_availability_ablation.json").write_text(
        json.dumps(ablation), encoding="utf-8"
    )
    current = {
        "version": "gbdt_v9_c6_pipeline_v1",
        "candidate_id": "C6",
        "run_id": "v9_lgb_full_mos",
        "fold_artifacts": 3,
        "authorization_sha256": authorization.authorization_sha256,
        "selected_parent_id": "C4",
        "fit_ledger": str(tmp_path / "attacker-ledger.json"),
        "availability_ablation_sha256": ablation["config_sha256"],
    }
    current["config_sha256"] = canonical_sha256(current)
    (output / "gbdt_v9_c6_pipeline.json").write_text(
        json.dumps(current), encoding="utf-8"
    )
    signed_pipeline = (
        "f" * 64 if mismatch == "pipeline" else current["config_sha256"]
    )
    signed_ablation = (
        "e" * 64
        if mismatch == "ablation"
        else ablation["config_sha256"]
    )

    with pytest.raises(ValueError, match=rf"{mismatch}.*signed Task 7"):
        closeout._load_canonical_c6_mos_artifacts(
            tmp_path,
            selected_parent_id="C4",
            selected_parent_run_id="v9_lgb_full_source",
            signed_task7_c6_evidence=_signed_task7_c6_evidence(
                c6_authorization_sha256=authorization.authorization_sha256,
                c6_pipeline_sha256=signed_pipeline,
                availability_ablation_sha256=signed_ablation,
            ),
        )


def test_signed_task7_c6_evidence_requires_exact_promotion_hashes() -> None:
    valid = _signed_task7_c6_evidence()
    assert closeout._validated_task7_c6_evidence(valid) == valid

    missing = dict(valid)
    del missing["c6_pipeline_sha256"]
    with pytest.raises(ValueError, match="Task 7.*C6|C6.*Task 7"):
        closeout._validated_task7_c6_evidence(missing)

    ineligible = dict(valid, c6_branch_state="ABLATION_INELIGIBLE")
    with pytest.raises(ValueError, match="PROMOTION_ELIGIBLE|promotion"):
        closeout._validated_task7_c6_evidence(ineligible)


@pytest.mark.parametrize(
    "mismatched_field",
    [
        "actual_c6_f3_identity_sha256",
        "ablated_signature_sha256",
        "ablated_prediction_sha256",
        "ablated_model_hashes_sha256",
    ],
)
def test_current_strict_c6_artifact_hashes_must_match_signed_task7(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mismatched_field: str,
) -> None:
    import compose_gbdt_v9 as composer
    import train_gbdt_v9 as trainer

    parent_f3 = pd.DataFrame({"role": ["parent"]})
    actual_f3 = pd.DataFrame({"role": ["actual_c6"]})
    identity = {
        "version": "gbdt_v9_actual_c6_f3_identity_v1",
    }
    identity["config_sha256"] = canonical_sha256(identity)
    model_hashes = {
        target: str(index + 1) * 64
        for index, target in enumerate(closeout.TARGET_COLS)
    }
    signature = {
        "version": "gbdt_v9_c6_ablation_variant_v1",
        "prediction_sha256": "6" * 64,
        "model_sha256": model_hashes,
    }
    signature["config_sha256"] = canonical_sha256(signature)
    expected = {
        "actual_c6_f3_identity_sha256": identity["config_sha256"],
        "ablated_signature_sha256": signature["config_sha256"],
        "ablated_prediction_sha256": signature["prediction_sha256"],
        "ablated_model_hashes_sha256": canonical_sha256(
            {"model_sha256": model_hashes}
        ),
    }
    signed = _signed_task7_c6_evidence(**expected)
    authorization = SimpleNamespace(
        selected_parent_id="C4", authorization_sha256="1" * 64
    )
    calls: dict[str, object] = {}
    monkeypatch.setattr(
        trainer, "_load_signed_parent_f3", lambda supplied: parent_f3
    )

    def fake_actual(
        supplied: object, **kwargs: object,
    ) -> tuple[pd.DataFrame, dict[str, object]]:
        calls["actual"] = (supplied, kwargs)
        return actual_f3, identity

    def fake_ablation(
        output_root: Path, **kwargs: object,
    ) -> tuple[dict[str, object], dict[str, object]]:
        calls["ablation"] = (output_root, kwargs)
        return {"status": "PASS_STABLE"}, signature

    monkeypatch.setattr(composer, "_load_strict_actual_c6_f3", fake_actual)
    monkeypatch.setattr(
        composer, "_load_strict_persisted_c6_ablation", fake_ablation
    )

    current = closeout._reconcile_strict_c6_task7_artifact_hashes(
        root=tmp_path,
        artifact_root=tmp_path / "reports/artifacts",
        c6_output_root=tmp_path / "reports/artifacts/gbdt_v9_c6_mos",
        authorization=authorization,
        descriptive_ablation={"status": "PASS_STABLE"},
        signed_task7_c6_evidence=signed,
    )

    assert current == expected
    assert calls["actual"][1]["root"] == tmp_path
    assert calls["ablation"][1]["parent_f3"] is parent_f3
    assert calls["ablation"][1]["primary_f3"] is actual_f3

    mismatched = dict(signed)
    mismatched[mismatched_field] = "f" * 64
    with pytest.raises(ValueError, match=mismatched_field):
        closeout._reconcile_strict_c6_task7_artifact_hashes(
            root=tmp_path,
            artifact_root=tmp_path / "reports/artifacts",
            c6_output_root=tmp_path / "reports/artifacts/gbdt_v9_c6_mos",
            authorization=authorization,
            descriptive_ablation={"status": "PASS_STABLE"},
            signed_task7_c6_evidence=mismatched,
        )


def test_c6_mos_artifact_tree_rejects_extra_directory_or_file(
    tmp_path: Path,
) -> None:
    artifact_root = tmp_path / "mos_artifacts"
    for target in closeout.TARGET_COLS:
        fold_id = "G3-F3" if target == "kpx_group_3" else "G12-F3"
        directory = artifact_root / fold_id / target
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "artifact.json").write_text("{}\n", encoding="utf-8")
        (directory / "model.txt").write_text("model\n", encoding="utf-8")
    closeout._verify_exact_c6_mos_artifact_tree(artifact_root)

    extra = artifact_root / "G12-F3/unexpected"
    extra.mkdir()
    (extra / "model.txt").write_text("attacker\n", encoding="utf-8")
    with pytest.raises(ValueError, match="exact|unexpected|extra"):
        closeout._verify_exact_c6_mos_artifact_tree(artifact_root)


def test_c6_mos_model_load_error_is_converted_to_fail_closed_value_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        closeout,
        "load_mos_artifact",
        lambda _path: (_ for _ in ()).throw(RuntimeError("malformed model")),
    )
    with pytest.raises(ValueError, match="artifact structure.*kpx_group_1"):
        closeout._load_c6_mos_artifact_fail_closed(
            tmp_path, "kpx_group_1"
        )


@pytest.mark.parametrize(
    ("candidate_id", "candidate_run_id"),
    [
        ("C0", "v9_lgb_native_replay"),
        ("C1", "v9_lgb_official_only_control"),
        ("C2", "v9_lgb_kma_compact"),
        ("C3", "v9_lgb_kma_gefs"),
        ("C4", "v9_lgb_full_source"),
        ("C5", "v9_lgb_full_interaction"),
        ("C6", "v9_lgb_full_mos"),
    ],
)
def test_canonical_core_provenance_has_a_positive_end_to_end_pass_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    candidate_id: str,
    candidate_run_id: str,
) -> None:
    inventory_path, artifact_manifest = _verified_provenance_inputs(tmp_path)
    is_c6 = candidate_id == "C6"
    selected = (
        _selected_c6_candidate()
        if is_c6
        else _selected_candidate(
            candidate_id=candidate_id, candidate_run_id=candidate_run_id
        )
    )
    signed_c6_evidence = _signed_task7_c6_evidence() if is_c6 else None
    feature_manifest = json.loads(
        (tmp_path / "configs/gbdt_v9_feature_manifest.json").read_text()
    )
    final_schema = _write_self_hashed_json(
        tmp_path / "configs/gbdt_v9_final_feature_schema.json",
        {
            "version": "gbdt_v9_final_candidate_schema_v1",
            "manifest_kind": "FINAL_CANDIDATE_SCHEMA",
            "gate_state": "PASS",
            "source_allowlist_manifest_sha256": feature_manifest["config_sha256"],
            "mos": {
                "state": "DEFERRED_CONDITIONAL_C6",
                "contract_columns": list(MOS_COLUMNS),
            },
        },
    )
    keys = pd.read_csv(tmp_path / "open/sample_submission.csv").loc[
        :, ["forecast_id", "forecast_kst_dtm"]
    ]
    keys["forecast_id"] = keys["forecast_id"].astype(str)
    keys["forecast_kst_dtm"] = pd.to_datetime(keys["forecast_kst_dtm"])
    parent_surfaces = {
        target: pd.DataFrame(
            {
                "f1": pd.Series([1.0, 2.0], dtype="float64"),
                "f2": pd.Series([np.nan, 3.0], dtype="float64"),
            }
        )
        for target in closeout.TARGET_COLS
    }
    parent_schemas = {
        target: [
            {
                "position": 0,
                "feature": "f1",
                "dtype": "float64",
                "source_lineage": ["gfs"],
                "block_id": "native",
            },
            {
                "position": 1,
                "feature": "f2",
                "dtype": "float64",
                "source_lineage": ["gefs"],
                "block_id": "gefs",
            },
        ]
        for target in closeout.TARGET_COLS
    }
    surfaces = {
        target: frame.copy(deep=True)
        for target, frame in parent_surfaces.items()
    }
    schemas = deepcopy(parent_schemas)
    if is_c6:
        for target in closeout.TARGET_COLS:
            for offset, column in enumerate(MOS_COLUMNS):
                surfaces[target][column] = pd.Series(
                    [10.0 + offset, 20.0 + offset], dtype="float64"
                )
                schemas[target].append(
                    {
                        "position": len(parent_schemas[target]) + offset,
                        "feature": column,
                        "dtype": "float64",
                        "source_lineage": ["gfs", "ldaps", "kma_compact"],
                        "block_id": "mos",
                    }
                )
    feature_entries: dict[str, object] = {}
    for target in closeout.TARGET_COLS:
        path = tmp_path / f"evidence/{target}_test_features.csv"
        pd.concat([keys, surfaces[target]], axis=1).to_csv(path, index=False)
        feature_entries[target] = _evidence_entry(
            tmp_path, f"evidence/{target}_test_features.csv"
        )

    for relative in closeout._NATIVE_RAW_PATHS:
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            path.write_text(f"canonical fixture {relative}\n", encoding="utf-8")
    raw_files = {
        "native": [
            _evidence_entry(tmp_path, relative)
            for relative in closeout._NATIVE_RAW_PATHS
        ],
        "gefs": [_evidence_entry(tmp_path, "evidence/test_features.parquet")],
    }
    raw_hashes = {
        str(entry["path"]): str(entry["sha256"])
        for entries in raw_files.values()
        for entry in entries
    }
    code_hashes = {
        relative: canonical_sha256({"fixture_code": relative})
        for relative in (
            closeout._C6_REBUILD_CODE_PATHS
            if is_c6
            else closeout._REBUILD_CODE_PATHS
        )
    }
    recipe = {
        "version": "gbdt_v9_test_feature_rebuild_v1",
        "implementation": (
            "INTERNAL_BUILD_SELECTED_PARENT_THEN_AUTHORIZED_FULL_HISTORY_MOS"
            if is_c6
            else "INTERNAL_BUILD_FEATURE_BUNDLE_THEN_BUILD_V9_BUNDLE"
        ),
        "nan_policy": "FLOAT64_NATIVE_MISSING_ALLOWED_INFINITY_FORBIDDEN",
        "code_sha256": code_hashes,
        "raw_input_sha256": raw_hashes,
    }
    recipe["config_sha256"] = canonical_sha256(recipe)
    c6_lineage: dict[str, object] | None = None
    if is_c6:
        c6_lineage = {
            "version": "gbdt_v9_c6_mos_test_lineage_v1",
            "selected_candidate_id": "C6",
            "selected_candidate_run_id": "v9_lgb_full_mos",
            "selected_parent_id": selected["selected_parent_id"],
            "selected_parent_run_id": selected["selected_parent_run_id"],
            "signed_task7_c6_evidence": signed_c6_evidence,
        }
        c6_lineage["config_sha256"] = canonical_sha256(c6_lineage)
    artifact_manifest.update(
        {
            "raw_or_reconstructible_files": raw_files,
            "test_feature_artifact": feature_entries,
            "test_feature_schema": _evidence_entry(
                tmp_path, "configs/gbdt_v9_final_feature_schema.json"
            ),
            "selected_candidate_lineage": selected,
            "test_feature_rebuild_recipe": recipe,
            "deterministic_test_feature_hash": closeout._canonical_test_surface_sha256(
                keys,
                surfaces,
                schemas,
                str(final_schema["config_sha256"]),
            ),
        }
    )
    if c6_lineage is not None:
        artifact_manifest["c6_mos_test_lineage"] = c6_lineage
    artifact_manifest["config_sha256"] = canonical_sha256(artifact_manifest)

    rebuilt_bundle = SimpleNamespace(
        base=SimpleNamespace(test_df=keys.copy(deep=True)),
        x_test={
            target: frame.copy(deep=True)
            for target, frame in (
                parent_surfaces if is_c6 else surfaces
            ).items()
        },
    )
    task7_decision: dict[str, object] = {"status": "PROMOTE_V9_LGB_SLOT"}
    if signed_c6_evidence is not None:
        task7_decision["candidate_lineage"] = {
            "c6_evidence": signed_c6_evidence
        }
    monkeypatch.setattr(
        closeout,
        "load_signed_task7_evidence",
        lambda *_args, **_kwargs: {
            "decision": task7_decision,
            "selected_candidate": selected,
            "task7_evidence_sha256": selected["task7_evidence_sha256"],
        },
    )
    monkeypatch.setattr(
        closeout,
        "materialize_v9_candidate_target_schema",
        lambda _schema, materialized_candidate_id, target: deepcopy(
            parent_schemas[target]
        )
        if materialized_candidate_id == selected["selected_parent_id"]
        else (_ for _ in ()).throw(ValueError("unexpected candidate")),
    )
    monkeypatch.setattr(closeout, "load_v9_contract", lambda *_args: CONTRACT)
    monkeypatch.setattr(
        closeout,
        "load_v9_catalog",
        lambda *_args, **_kwargs: SimpleNamespace(
            by_id=lambda value: SimpleNamespace(
                candidate_id=value,
                run_id=(
                    "v9_lgb_full_source"
                    if value == "C4" and is_c6
                    else candidate_run_id
                ),
            )
        ),
    )
    monkeypatch.setattr(closeout, "build_feature_bundle", lambda *_args: object())
    monkeypatch.setattr(closeout, "_load_external_source_frames", lambda *_args: {})
    monkeypatch.setattr(
        closeout, "build_v9_bundle", lambda *_args, **_kwargs: rebuilt_bundle
    )
    if is_c6:
        monkeypatch.setattr(
            closeout,
            "load_v9_mos_contract",
            lambda *_args: SimpleNamespace(
                columns=MOS_COLUMNS,
                feature_sources=("gfs", "ldaps", "kma_compact"),
            ),
        )

        def fake_augment(
            _root: Path,
            bundle: object,
            **_kwargs: object,
        ) -> tuple[object, dict[str, object]]:
            bundle.x_test = {
                target: frame.copy(deep=True)
                for target, frame in surfaces.items()
            }
            return bundle, deepcopy(c6_lineage)

        monkeypatch.setattr(
            closeout, "_augment_canonical_c6_test_bundle", fake_augment
        )
    monkeypatch.setattr(
        closeout,
        "_tracked_rebuild_code_hashes",
        lambda _root, **_kwargs: code_hashes,
    )

    result = audit_submission_provenance(
        inventory_path, artifact_manifest, CONTRACT
    )

    assert result["status"] == "PASS", result["failure_reasons"]
    assert result["failure_reasons"] == []
    assert result["checks"] == {
        field: True for field in PROVENANCE_REQUIRED_FIELDS
    }
    assert result["test_feature_recomputed_sha256"] == artifact_manifest[
        "deterministic_test_feature_hash"
    ]


def test_rebuild_recipe_rejects_code_copies_that_are_not_tracked_at_root(
    tmp_path: Path,
) -> None:
    inventory_path, artifact_manifest = _verified_provenance_inputs(tmp_path)
    code_hashes: dict[str, str] = {}
    for relative in (
        "features_gbdt_v2.py",
        "features_gbdt_v9.py",
        "train_gbdt_v9.py",
    ):
        destination = tmp_path / relative
        destination.write_bytes((ROOT / relative).read_bytes())
        code_hashes[relative] = file_sha256(destination)
    recipe = {
        "version": "gbdt_v9_test_feature_rebuild_v1",
        "implementation": "INTERNAL_BUILD_FEATURE_BUNDLE_THEN_BUILD_V9_BUNDLE",
        "nan_policy": "FLOAT64_NATIVE_MISSING_ALLOWED_INFINITY_FORBIDDEN",
        "code_sha256": code_hashes,
        "raw_input_sha256": {},
    }
    recipe["config_sha256"] = canonical_sha256(recipe)
    artifact_manifest["test_feature_rebuild_recipe"] = recipe
    artifact_manifest["config_sha256"] = canonical_sha256(artifact_manifest)

    result = audit_submission_provenance(inventory_path, artifact_manifest, CONTRACT)

    assert result["status"] == "HOLD_PROVENANCE"
    assert any("tracked code" in reason for reason in result["failure_reasons"])


def test_current_phase0_blocked_kma_evidence_holds_provenance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def missing_task7(*_args: object, **_kwargs: object) -> dict[str, object]:
        raise FileNotFoundError("Task 7 evidence is outside this Phase-0-only check")

    monkeypatch.setattr(closeout, "load_signed_task7_evidence", missing_task7)
    result = audit_submission_provenance(
        ROOT / "reports/analysis_runs/gbdt_v9_source_inventory.csv",
        {},
        CONTRACT,
    )

    assert result["status"] == "HOLD_PROVENANCE"
    reasons = " ".join(result["failure_reasons"])
    assert "BLOCKED_PROVENANCE" in reasons
    assert "BLOCKED_MOS_CAUSALITY" in reasons
    assert "publication_evidence_verified" in reasons
    assert result["task7_evidence_sha256"] is None
    assert result["final_feature_schema_sha256"] == file_sha256(
        ROOT / "configs/gbdt_v9_final_feature_schema.json"
    )
    assert result["source_manifest_sha256"] == file_sha256(
        ROOT / "configs/gbdt_v9_feature_manifest.json"
    )
    assert result["sample_test_keys_sha256"] == file_sha256(
        ROOT / "open/sample_submission.csv"
    )


def test_provenance_rejects_semantically_blocked_inventory_even_when_rehashed(
    tmp_path: Path,
) -> None:
    inventory_path, artifact_manifest = _verified_provenance_inputs(tmp_path)
    inventory = pd.read_csv(inventory_path)
    inventory.loc[0, "provenance_state"] = "BLOCKED_PROVENANCE"
    inventory.to_csv(inventory_path, index=False)
    _refresh_phase0_bindings(tmp_path, artifact_manifest)

    result = audit_submission_provenance(inventory_path, artifact_manifest, CONTRACT)

    assert result["status"] == "HOLD_PROVENANCE"
    assert any("BLOCKED_PROVENANCE" in reason for reason in result["failure_reasons"])


def test_provenance_rejects_unverified_availability_even_when_rehashed(
    tmp_path: Path,
) -> None:
    inventory_path, artifact_manifest = _verified_provenance_inputs(tmp_path)
    audit_path = tmp_path / "reports/analysis_runs/gbdt_v9_integrity_audit.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    audit["availability_semantics"]["gefs"][
        "publication_evidence_verified"
    ] = False
    audit["availability_semantics"]["gefs"][
        "submission_provenance_state"
    ] = "BLOCKED_PROVENANCE"
    _write_self_hashed_json(audit_path, audit)
    artifact_manifest["phase0_integrity_audit"] = _evidence_entry(
        tmp_path, "reports/analysis_runs/gbdt_v9_integrity_audit.json"
    )
    artifact_manifest["config_sha256"] = canonical_sha256(artifact_manifest)

    result = audit_submission_provenance(inventory_path, artifact_manifest, CONTRACT)

    assert result["status"] == "HOLD_PROVENANCE"
    reasons = " ".join(result["failure_reasons"])
    assert "publication_evidence_verified" in reasons
    assert "BLOCKED_PROVENANCE" in reasons


def test_provenance_verifies_paths_hashes_and_phase0_artifact_bindings(
    tmp_path: Path,
) -> None:
    inventory_path, artifact_manifest = _verified_provenance_inputs(tmp_path)
    (tmp_path / "evidence/gefs_terms.txt").write_text(
        "mutated after signing\n", encoding="utf-8"
    )
    result = audit_submission_provenance(inventory_path, artifact_manifest, CONTRACT)
    assert result["status"] == "HOLD_PROVENANCE"
    assert any("license_terms_evidence" in reason for reason in result["failure_reasons"])

    inventory_path, artifact_manifest = _verified_provenance_inputs(
        tmp_path / "phase0"
    )
    feature_inventory = (
        tmp_path / "phase0/reports/analysis_runs/gbdt_v9_feature_inventory.csv"
    )
    feature_inventory.write_text("corrupt\n", encoding="utf-8")
    result = audit_submission_provenance(inventory_path, artifact_manifest, CONTRACT)
    assert result["status"] == "HOLD_PROVENANCE"
    assert any("feature_inventory" in reason for reason in result["failure_reasons"])


def test_provenance_rejects_rehashed_phase0_feature_inventory_schema_drift(
    tmp_path: Path,
) -> None:
    inventory_path, artifact_manifest = _verified_provenance_inputs(tmp_path)
    feature_inventory = tmp_path / "reports/analysis_runs/gbdt_v9_feature_inventory.csv"
    feature_inventory.write_text("unexpected_column\nvalue\n", encoding="utf-8")
    _refresh_phase0_bindings(tmp_path, artifact_manifest)

    result = audit_submission_provenance(inventory_path, artifact_manifest, CONTRACT)

    assert result["status"] == "HOLD_PROVENANCE"
    assert any(
        "feature_inventory schema" in reason for reason in result["failure_reasons"]
    )


def test_provenance_rejects_rehashed_phase0_feature_manifest_schema_drift(
    tmp_path: Path,
) -> None:
    inventory_path, artifact_manifest = _verified_provenance_inputs(tmp_path)
    manifest_path = tmp_path / "configs/gbdt_v9_feature_manifest.json"
    feature_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    feature_manifest["version"] = "attacker_rehashed_manifest_v1"
    feature_manifest = _write_self_hashed_json(manifest_path, feature_manifest)
    audit_path = tmp_path / "reports/analysis_runs/gbdt_v9_integrity_audit.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    audit["manifest_config_sha256"] = feature_manifest["config_sha256"]
    _write_self_hashed_json(audit_path, audit)
    _refresh_phase0_bindings(tmp_path, artifact_manifest)

    result = audit_submission_provenance(inventory_path, artifact_manifest, CONTRACT)

    assert result["status"] == "HOLD_PROVENANCE"
    assert any(
        "feature manifest schema" in reason for reason in result["failure_reasons"]
    )


@pytest.mark.parametrize(
    ("column", "invalid"),
    [("f1", float("nan")), ("f2", float("inf"))],
)
def test_provenance_recomputes_test_features_and_enforces_schema_finiteness(
    tmp_path: Path, column: str, invalid: float,
) -> None:
    inventory_path, artifact_manifest = _verified_provenance_inputs(tmp_path)
    feature_path = tmp_path / "evidence/test_features.parquet"
    features = pd.read_parquet(feature_path)
    features.loc[0, column] = invalid
    features.to_parquet(feature_path, index=False)
    schema = json.loads(
        (tmp_path / "evidence/test_feature_schema.json").read_text(encoding="utf-8")
    )
    with pytest.raises(ValueError, match="NaN|finite"):
        recompute_test_feature_sha256(features, schema)
    artifact_manifest["test_feature_artifact"] = _evidence_entry(
        tmp_path, "evidence/test_features.parquet"
    )
    artifact_manifest["config_sha256"] = canonical_sha256(artifact_manifest)

    result = audit_submission_provenance(inventory_path, artifact_manifest, CONTRACT)

    assert result["status"] == "HOLD_PROVENANCE"
    reasons = " ".join(result["failure_reasons"])
    assert "internal test feature rebuild" in reasons


def test_provenance_rejects_a_claimed_feature_hash_not_derived_from_artifact(
    tmp_path: Path,
) -> None:
    inventory_path, artifact_manifest = _verified_provenance_inputs(tmp_path)
    artifact_manifest["deterministic_test_feature_hash"] = "f" * 64
    artifact_manifest["config_sha256"] = canonical_sha256(artifact_manifest)

    result = audit_submission_provenance(inventory_path, artifact_manifest, CONTRACT)

    assert result["status"] == "HOLD_PROVENANCE"
    assert any(
        "deterministic_test_feature_hash" in reason
        for reason in result["failure_reasons"]
    )


@pytest.mark.parametrize(
    ("mutation", "expected"),
    [
        ({"native_replay": {"status": "FAIL"}}, "CLOSED_NATIVE_REPLAY_FAILED"),
        ({"source_fusion": {"status": "FAIL"}}, "CLOSED_NO_SOURCE_FUSION_GAIN"),
        ({"f3_confirmation": {"status": "FAIL"}}, "CLOSED_NO_F3_CONFIRMATION"),
        (
            {"portfolio": {"status": "CLOSED_NO_ENSEMBLE_GAIN"}},
            "CLOSED_NO_ENSEMBLE_GAIN",
        ),
        ({"confirmation": {"status": "HOLD"}}, "CLOSED_NO_F3_CONFIRMATION"),
        ({"provenance": {"status": "HOLD_PROVENANCE"}}, "HOLD_PROVENANCE"),
    ],
)
def test_terminal_state_resolution_is_exact_and_precedence_ordered(
    mutation: dict, expected: str
) -> None:
    evidence = _passing_closeout_evidence()
    evidence.update(mutation)

    state = resolve_v9_terminal_state(evidence, CONTRACT)

    assert state == expected
    assert state in CONTRACT.closure_states
    assert state != "RETAIN_C0_TRAINING_SURFACE"


def test_retain_c0_is_nonterminal_and_does_not_stop_external_closeout() -> None:
    evidence = _passing_closeout_evidence()
    evidence["surface"] = {"status": "RETAIN_C0_TRAINING_SURFACE"}

    assert resolve_v9_terminal_state(evidence, CONTRACT) == "PROMOTE_V9_LGB_SLOT"


def test_terminal_declaration_cannot_conflict_or_contain_multiple_states() -> None:
    evidence = _passing_closeout_evidence()
    evidence["terminal_states"] = ["HOLD_PROVENANCE"]
    with pytest.raises(ValueError, match="terminal|conflict|differ"):
        resolve_v9_terminal_state(evidence, CONTRACT)

    evidence["terminal_states"] = [
        "HOLD_PROVENANCE",
        "PROMOTE_V9_LGB_SLOT",
    ]
    with pytest.raises(ValueError, match="multiple|one.*terminal|terminal"):
        resolve_v9_terminal_state(evidence, CONTRACT)


def test_only_promote_plus_provenance_pass_authorizes_refit_never_submission(
    tmp_path: Path,
) -> None:
    passing = _passing_closeout_evidence()
    before = set(tmp_path.rglob("*"))
    assert authorize_final_refit(passing) is False
    assert set(tmp_path.rglob("*")) == before

    for state in CONTRACT.closure_states:
        if state == "PROMOTE_V9_LGB_SLOT":
            continue
        blocked = deepcopy(passing)
        if state == "HOLD_PROVENANCE":
            blocked["provenance"] = {"status": "HOLD_PROVENANCE"}
        elif state == "CLOSED_NO_F3_CONFIRMATION":
            blocked["confirmation"] = {"status": "HOLD"}
        elif state == "CLOSED_NO_ENSEMBLE_GAIN":
            blocked["portfolio"] = {"status": state}
        elif state == "CLOSED_NO_SOURCE_FUSION_GAIN":
            blocked["source_fusion"] = {"status": "FAIL"}
        else:
            blocked["native_replay"] = {"status": "FAIL"}
        assert authorize_final_refit(blocked) is False
    assert not list(tmp_path.rglob("*_submit.csv"))


def test_public_refit_gate_rejects_self_copied_synthetic_recomputed_evidence() -> None:
    forged = _passing_closeout_evidence()
    forged["confirmation_recomputed"] = deepcopy(forged["confirmation"])
    forged["provenance_recomputed"] = deepcopy(forged["provenance"])

    assert authorize_final_refit(forged) is False


def test_closeout_writer_never_authorizes_a_self_copied_synthetic_lineage(
    tmp_path: Path,
) -> None:
    forged = _passing_closeout_evidence()
    output = tmp_path / "gbdt_v9_closeout.md"

    write_v9_closeout(forged, output)

    text = output.read_text(encoding="utf-8")
    assert "Final refit authorized: NO" in text


def test_final_refit_authorization_rejects_status_preserving_evidence_tamper() -> None:
    confirmation_tamper = _passing_closeout_evidence()
    confirmation_tamper["confirmation"]["portfolio_total_delta"] = 1.0
    assert authorize_final_refit(confirmation_tamper) is False

    provenance_tamper = _passing_closeout_evidence()
    provenance_tamper["provenance"]["missing_fields"] = [
        "license_terms_evidence"
    ]
    assert authorize_final_refit(provenance_tamper) is False


def test_closeout_writer_records_one_terminal_state_and_never_writes_submission(
    tmp_path: Path,
) -> None:
    evidence = _passing_closeout_evidence()
    output = tmp_path / "gbdt_v9_closeout.md"

    write_v9_closeout(evidence, output)

    text = output.read_text(encoding="utf-8")
    assert text.count("PROMOTE_V9_LGB_SLOT") == 1
    assert "Final refit authorized: NO" in text
    assert "Submission written: NO" in text
    assert not list(tmp_path.rglob("*_submit.csv"))
    with pytest.raises(ValueError, match="submission|submit|markdown"):
        write_v9_closeout(evidence, tmp_path / "unsafe_submit.csv")


def test_task10_cli_shapes_require_seed_and_report_dir_and_fail_closed_when_missing(
    tmp_path: Path,
) -> None:
    with pytest.raises(SystemExit):
        confirmation_main(["--report-dir", str(tmp_path)])

    command = [
        sys.executable,
        str(ROOT / "closeout_gbdt_v9.py"),
        "--report-dir",
        str(tmp_path / "reports/analysis_runs"),
        "--root",
        str(tmp_path),
    ]
    completed = subprocess.run(
        command, cwd=ROOT, text=True, capture_output=True, check=False
    )
    assert completed.returncode != 0
    assert not (tmp_path / "reports/analysis_runs/gbdt_v9_closeout.md").exists()
    assert not list(tmp_path.rglob("*_submit.csv"))


def test_confirmation_task10_cli_writes_content_bound_confirmation_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/gbdt_v9_contract.json").write_bytes(
        (ROOT / "configs/gbdt_v9_contract.json").read_bytes()
    )
    report_dir = tmp_path / "reports/analysis_runs"
    report_dir.mkdir(parents=True)
    selected = _selected_candidate()
    selected["task7_evidence_sha256"] = "b" * 64
    monkeypatch.setattr(
        confirmer,
        "load_signed_task7_evidence",
        lambda _report_dir, *, root: {
            "selected_candidate": selected,
            "rows": pd.DataFrame({"unused": [1]}),
            "decision": {"status": "PROMOTE_V9_LGB_SLOT"},
            "task7_evidence_sha256": "b" * 64,
        },
    )
    monkeypatch.setattr(
        confirmer,
        "deterministic_day_block_perturbation",
        lambda _evidence, *, seed, contract: _passing_perturbation(seed=seed),
    )

    assert (
        confirmation_main(
            [
                "--seed",
                "20260719",
                "--report-dir",
                str(report_dir),
                "--root",
                str(tmp_path),
            ]
        )
        == 0
    )

    output = report_dir / "gbdt_v9_confirmation.json"
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["status"] == "PASS"
    assert payload["task7_evidence_sha256"] == "b" * 64
    assert payload["config_sha256"] == canonical_sha256(payload)
    assert not list(tmp_path.rglob("*_submit.csv"))


def test_real_closeout_cli_closes_native_replay_without_downstream_artifacts(
    tmp_path: Path,
) -> None:
    _copy_v9_contract(tmp_path)
    _write_surface_decision(tmp_path, replay_status="FAIL")
    _write_execution_audit(
        tmp_path / "reports/analysis_runs",
        retained_generation=0,
        retained_mos=0,
        discarded_generation_lower_bound=0,
        discarded_mos_lower_bound=0,
    )

    assert closeout.main(
        [
            "--report-dir",
            "reports/analysis_runs",
            "--root",
            str(tmp_path),
        ]
    ) == 0

    text = (
        tmp_path / "reports/analysis_runs/gbdt_v9_closeout.md"
    ).read_text(encoding="utf-8")
    assert "CLOSED_NATIVE_REPLAY_FAILED" in text
    assert "Final refit authorized: NO" in text


def test_real_closeout_loader_closes_no_source_gain_without_f3_or_task7(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _copy_v9_contract(tmp_path)
    _write_surface_decision(tmp_path, replay_status="PASS")
    monkeypatch.setattr(
        closeout,
        "load_forward_selection",
        lambda *_args, **_kwargs: (
            None,
            _forward_selection(0.0001, 0.0002, 0.0),
            None,
            {},
        ),
    )
    monkeypatch.setattr(
        closeout,
        "load_standalone_diagnostics",
        lambda *_args, **_kwargs: pytest.fail("F3 loaded after source gate failed"),
        raising=False,
    )
    monkeypatch.setattr(
        closeout,
        "load_signed_task7_evidence",
        lambda *_args, **_kwargs: pytest.fail("Task 7 loaded after source gate failed"),
    )

    evidence = closeout.load_v9_closeout_evidence(
        Path("reports/analysis_runs"), root=tmp_path
    )

    assert resolve_v9_terminal_state(evidence, CONTRACT) == (
        "CLOSED_NO_SOURCE_FUSION_GAIN"
    )
    assert evidence["f3_confirmation"]["status"] == "NOT_RUN"
    assert evidence["portfolio"]["status"] == "NOT_RUN"


def test_real_closeout_loader_recomputes_f3_failure_without_task7(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _copy_v9_contract(tmp_path)
    _write_surface_decision(tmp_path, replay_status="PASS")
    manifest = _write_minimal_standalone_rows(tmp_path)
    monkeypatch.setattr(
        closeout,
        "load_forward_selection",
        lambda *_args, **_kwargs: (
            None,
            _forward_selection(0.0006, 0.0, 0.0),
            None,
            {},
        ),
    )
    monkeypatch.setattr(
        closeout,
        "load_standalone_diagnostics",
        lambda *_args, **_kwargs: manifest,
        raising=False,
    )
    monkeypatch.setattr(
        closeout,
        "evaluate_standalone_gate",
        lambda *_args, **_kwargs: {
            "status": "FAIL",
            "gates": {"f3_total": False},
        },
        raising=False,
    )
    task7_calls = 0

    def missing_task7(*_args: object, **_kwargs: object) -> dict[str, object]:
        nonlocal task7_calls
        task7_calls += 1
        raise FileNotFoundError("Task 7 is not available")

    monkeypatch.setattr(closeout, "load_signed_task7_evidence", missing_task7)

    evidence = closeout.load_v9_closeout_evidence(
        Path("reports/analysis_runs"), root=tmp_path
    )

    assert resolve_v9_terminal_state(evidence, CONTRACT) == (
        "CLOSED_NO_F3_CONFIRMATION"
    )
    assert evidence["f3_confirmation"]["gate"]["gates"]["f3_total"] is False
    assert evidence["portfolio"]["status"] == "NOT_RUN"
    assert task7_calls == 1


def test_real_closeout_loader_uses_selected_c6_task7_before_parent_f3_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _copy_v9_contract(tmp_path)
    _write_surface_decision(tmp_path, replay_status="PASS")
    manifest = _write_minimal_standalone_rows(tmp_path)
    monkeypatch.setattr(
        closeout,
        "load_forward_selection",
        lambda *_args, **_kwargs: (
            None,
            _forward_selection(0.0006, 0.0, 0.0),
            None,
            {},
        ),
    )
    monkeypatch.setattr(
        closeout, "load_standalone_diagnostics", lambda *_args, **_kwargs: manifest,
        raising=False,
    )
    monkeypatch.setattr(
        closeout,
        "evaluate_standalone_gate",
        lambda *_args, **_kwargs: {"status": "FAIL", "gates": {"f3_total": False}},
        raising=False,
    )
    selected = _selected_c6_candidate()
    selected["portfolio_status"] = "CLOSED_NO_ENSEMBLE_GAIN"
    task7 = {
        "selected_candidate": selected,
        "decision": {
            "status": "CLOSED_NO_ENSEMBLE_GAIN",
            "standalone_gate": {
                "status": "PASS",
                "gates": {"f3_total": True},
            },
        },
        "task7_evidence_sha256": selected["task7_evidence_sha256"],
    }
    confirmation = recompute_confirmation_from_task7(
        task7, seed=FROZEN_CONFIRMATION_SEED, contract=CONTRACT
    )
    (tmp_path / "reports/analysis_runs" / closeout.CONFIRMATION_NAME).write_text(
        json.dumps(confirmation, sort_keys=True) + "\n", encoding="utf-8"
    )
    monkeypatch.setattr(
        closeout,
        "load_signed_task7_evidence",
        lambda *_args, **_kwargs: task7,
    )

    evidence = closeout.load_v9_closeout_evidence(
        Path("reports/analysis_runs"), root=tmp_path
    )

    assert resolve_v9_terminal_state(evidence, CONTRACT) == (
        "CLOSED_NO_ENSEMBLE_GAIN"
    )
    assert evidence["f3_confirmation"] == {
        "status": "PASS",
        "gate": task7["decision"]["standalone_gate"],
    }
    assert evidence["portfolio"]["selected_candidate_id"] == "C6"
    assert evidence["portfolio"]["selected_parent_id"] == "C4"
    assert evidence["confirmation"] == {
        "status": "NOT_RUN",
        "artifact_status": "NOT_RUN_UPSTREAM_CLOSED",
        "artifact_sha256": confirmation["config_sha256"],
    }
    assert evidence["provenance"]["status"] == "NOT_RUN"


def test_closed_c6_manifest_hash_policy_does_not_require_submission_provenance(
    tmp_path: Path,
) -> None:
    evidence = {
        "portfolio": {
            "status": "CLOSED_NO_ENSEMBLE_GAIN",
            "selected_candidate_id": "C6",
        },
        "provenance": {"status": "NOT_RUN"},
    }

    assert closeout._required_c6_upstream_hashes(
        tmp_path,
        tmp_path / "reports/analysis_runs",
        evidence,
    ) == {}


def test_closeout_task10_cli_writes_budget_markdown_and_bound_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _copy_v9_contract(tmp_path)
    report_dir = tmp_path / "reports/analysis_runs"
    report_dir.mkdir(parents=True)
    _write_surface_decision(tmp_path, replay_status="FAIL")
    _write_execution_audit(
        report_dir,
        retained_generation=0,
        retained_mos=0,
        discarded_generation_lower_bound=0,
        discarded_mos_lower_bound=0,
    )
    evidence = {
        "surface": {"status": "CLOSED_NATIVE_REPLAY_FAILED"},
        "native_replay": {"status": "FAIL"},
        "source_fusion": {"status": "NOT_RUN"},
        "f3_confirmation": {"status": "NOT_RUN"},
        "portfolio": {"status": "NOT_RUN"},
        "confirmation": {"status": "NOT_RUN"},
        "provenance": {"status": "NOT_RUN"},
    }
    monkeypatch.setattr(
        closeout,
        "load_v9_closeout_evidence",
        lambda _report_dir, *, root: evidence,
    )

    assert (
        closeout.main(
            [
                "--report-dir",
                str(report_dir),
                "--root",
                str(tmp_path),
            ]
        )
        == 0
    )

    assert (report_dir / "gbdt_v9_closeout.md").is_file()
    assert (report_dir / "gbdt_v9_budget_reconciliation.json").is_file()
    assert (report_dir / "gbdt_v9_closeout_manifest.json").is_file()
    assert not list(tmp_path.rglob("*_submit.csv"))


def test_closeout_cli_resolves_relative_report_dir_under_explicit_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _copy_v9_contract(tmp_path)
    _write_surface_decision(tmp_path, replay_status="FAIL")
    _write_execution_audit(
        tmp_path / "reports/analysis_runs",
        retained_generation=0,
        retained_mos=0,
        discarded_generation_lower_bound=0,
        discarded_mos_lower_bound=0,
    )
    evidence = {
        "surface": {"status": "CLOSED_NATIVE_REPLAY_FAILED"},
        "native_replay": {"status": "FAIL"},
        "source_fusion": {"status": "NOT_RUN"},
        "f3_confirmation": {"status": "NOT_RUN"},
        "portfolio": {"status": "NOT_RUN"},
        "confirmation": {"status": "NOT_RUN"},
        "provenance": {"status": "NOT_RUN"},
    }
    monkeypatch.setattr(
        closeout,
        "load_v9_closeout_evidence",
        lambda _report_dir, *, root: evidence,
    )
    written: list[Path] = []
    original_write_closeout = closeout.write_v9_closeout

    def write_and_record(evidence_payload: dict, output_path: Path) -> None:
        written.append(Path(output_path))
        original_write_closeout(evidence_payload, output_path)

    monkeypatch.setattr(
        closeout,
        "write_v9_closeout",
        write_and_record,
    )

    assert (
        closeout.main(
            [
                "--report-dir",
                "reports/analysis_runs",
                "--root",
                str(tmp_path),
            ]
        )
        == 0
    )
    assert written == [tmp_path / "reports/analysis_runs/gbdt_v9_closeout.md"]


def test_budget_reconciliation_is_signed_and_uses_real_execution_artifacts(
    tmp_path: Path,
) -> None:
    configs = tmp_path / "configs"
    configs.mkdir()
    for name in (
        "gbdt_v9_contract.json",
        "gbdt_v9_candidate_catalog.json",
        "gbdt_v9_mos_contract.json",
    ):
        (configs / name).write_bytes((ROOT / "configs" / name).read_bytes())
    _write_budget_fold_signature(
        tmp_path,
        candidate_id="C0",
        run_id="v9_lgb_native_replay",
        fold_id="G12-F1",
        target="kpx_group_1",
    )
    _write_budget_fold_signature(
        tmp_path,
        candidate_id="C2",
        run_id="v9_lgb_kma_compact",
        fold_id="G12-F2",
        target="kpx_group_1",
    )
    mos_contract = json.loads(
        (configs / "gbdt_v9_mos_contract.json").read_text(encoding="utf-8")
    )
    reservation = {
        "ordinal": 1,
        "target": "kpx_group_1",
        "fold": {"fold_id": "G12-F3", "target": "kpx_group_1"},
        "fit_count": 4,
        "source_binding_sha256": "1" * 64,
        "authorization_sha256": "2" * 64,
        "selected_parent_id": "C4",
    }
    reservation["reservation_id"] = canonical_sha256(reservation)
    ledger = {
        "version": "gbdt_v9_mos_fit_ledger_v1",
        "contract_sha256": mos_contract["config_sha256"],
        "max_fits": 12,
        "authorization_sha256": "2" * 64,
        "selected_parent_id": "C4",
        "reserved_fits": 4,
        "attempts": 1,
        "reservations": [reservation],
    }
    ledger_path = (
        tmp_path
        / "reports/artifacts/gbdt_v9_c6_mos_state"
        / ("2" * 64)
        / "fit_ledger.json"
    )
    ledger_path.parent.mkdir(parents=True)
    ledger_path.write_text(json.dumps(ledger), encoding="utf-8")
    report_dir = tmp_path / "reports/analysis_runs"
    report_dir.mkdir(parents=True)
    confirmation = _write_self_hashed_json(
        report_dir / "gbdt_v9_confirmation.json",
        {
            "version": "gbdt_v9_confirmation_v1",
            "status": "PASS",
            "outer_fit_count": 3,
            "contract_sha256": CONTRACT.config_sha256,
        },
    )
    execution_audit = _write_execution_audit(
        report_dir,
        retained_generation=5,
        retained_mos=4,
        discarded_generation_lower_bound=68,
        discarded_mos_lower_bound=9,
    )

    writer = getattr(closeout, "write_v9_budget_reconciliation")
    result = writer(tmp_path, report_dir)

    assert result["version"] == "gbdt_v9_budget_reconciliation_v2"
    assert result["status"] == "FAIL_EXECUTION_BUDGET_OVERRUN"
    assert result["config_sha256"] == canonical_sha256(result)
    retained = result["retained_reproducibility"]
    assert retained["artifact_runs"] == {
        "executed": 3,
        "maximum": 8,
        "run_ids": [
            "v9_confirmation_seed_20260719",
            "v9_lgb_kma_compact",
            "v9_lgb_native_replay",
        ],
    }
    assert retained["generation_outer_fits"]["executed"] == 5
    assert retained["generation_outer_fits"]["maximum"] == 72
    assert len(retained["generation_outer_fits"]["artifact_signatures"]) == 2
    assert retained["generation_outer_fits"]["confirmation_outer_fits"] == 3
    assert retained["mos_auxiliary_prepromotion_fits"] == {
        "executed": 4,
        "maximum": 12,
        "ledger_sha256": file_sha256(ledger_path),
        "reservation_ids": [reservation["reservation_id"]],
    }
    assert retained["catboost_fits"] == 0
    assert retained["xgboost_fits"] == 0
    audit_path = report_dir / "gbdt_v9_execution_audit.json"
    assert result["execution_audit"] == {
        "path": "reports/analysis_runs/gbdt_v9_execution_audit.json",
        "sha256": file_sha256(audit_path),
        "size_bytes": audit_path.stat().st_size,
        "config_sha256": execution_audit["config_sha256"],
    }
    assert result["actual_execution_lower_bounds"] == {
        "count_semantics": "COMPLETED_FIT_LOWER_BOUND",
        "partial_attempts_excluded": True,
        "generation_outer_fits": {
            "executed_lower_bound": 73,
            "maximum": 72,
            "retained_completed": 5,
            "discarded_completed_lower_bound": 68,
            "overrun_lower_bound": 1,
            "over_budget": True,
        },
        "mos_auxiliary_prepromotion_fits": {
            "executed_lower_bound": 13,
            "maximum": 12,
            "retained_completed": 4,
            "discarded_completed_lower_bound": 9,
            "overrun_lower_bound": 1,
            "over_budget": True,
        },
    }
    assert result["confirmation_sha256"] == confirmation["config_sha256"]
    persisted = json.loads(
        (report_dir / "gbdt_v9_budget_reconciliation.json").read_text(
            encoding="utf-8"
        )
    )
    assert persisted == result


def test_closeout_manifest_binds_terminal_policy_evidence_and_upstream_bytes(
    tmp_path: Path,
) -> None:
    assert hasattr(closeout, "write_v9_closeout_manifest")
    writer = getattr(closeout, "write_v9_closeout_manifest")
    _copy_v9_contract(tmp_path)
    report_dir = tmp_path / "reports/analysis_runs"
    report_dir.mkdir(parents=True)
    surface_path = _write_surface_decision(tmp_path, replay_status="FAIL")
    evidence = {
        "surface": {"status": "CLOSED_NATIVE_REPLAY_FAILED"},
        "native_replay": {"status": "FAIL"},
        "source_fusion": {"status": "NOT_RUN"},
        "f3_confirmation": {"status": "NOT_RUN"},
        "portfolio": {"status": "NOT_RUN"},
        "confirmation": {"status": "NOT_RUN"},
        "provenance": {"status": "NOT_RUN"},
    }
    closeout_path = report_dir / closeout.CLOSEOUT_NAME
    write_v9_closeout(evidence, closeout_path)

    manifest = writer(
        evidence,
        root=tmp_path,
        report_dir=report_dir,
        closeout_path=closeout_path,
    )

    manifest_path = report_dir / "gbdt_v9_closeout_manifest.json"
    assert manifest_path.is_file()
    assert manifest["version"] == "gbdt_v9_closeout_manifest_v1"
    assert manifest["terminal_state"] == "CLOSED_NATIVE_REPLAY_FAILED"
    assert manifest["final_refit_authorized"] is False
    assert manifest["submission_written"] is False
    assert manifest["gates"] == {
        "surface": "CLOSED_NATIVE_REPLAY_FAILED",
        "native_replay": "FAIL",
        "source_fusion": "NOT_RUN",
        "f3_confirmation": "NOT_RUN",
        "portfolio": "NOT_RUN",
        "confirmation": "NOT_RUN",
        "provenance": "NOT_RUN",
    }
    assert manifest["closeout_markdown"] == {
        "path": "reports/analysis_runs/gbdt_v9_closeout.md",
        "sha256": file_sha256(closeout_path),
        "size_bytes": closeout_path.stat().st_size,
    }
    assert manifest["upstream_artifact_sha256"] == {
        "reports/analysis_runs/gbdt_v9_surface_decision.json": file_sha256(
            surface_path
        )
    }
    assert manifest["required_upstream_artifacts"] == [
        "reports/analysis_runs/gbdt_v9_surface_decision.json"
    ]
    assert manifest["evidence_components"] == evidence
    assert manifest["evidence_sha256"] == canonical_sha256(
        {"evidence": evidence}
    )
    assert set(manifest["evidence_component_sha256"]) == set(evidence)
    assert all(
        len(digest) == 64
        for digest in manifest["evidence_component_sha256"].values()
    )
    assert manifest["config_sha256"] == canonical_sha256(manifest)
    assert json.loads(manifest_path.read_text(encoding="utf-8")) == manifest
    with pytest.raises(FileExistsError):
        writer(
            evidence,
            root=tmp_path,
            report_dir=report_dir,
            closeout_path=closeout_path,
        )


def test_closeout_manifest_rejects_sparse_caller_supplied_promotion(
    tmp_path: Path,
) -> None:
    _copy_v9_contract(tmp_path)
    report_dir = tmp_path / "reports/analysis_runs"
    report_dir.mkdir(parents=True)
    _write_surface_decision(tmp_path, replay_status="PASS")
    evidence = _passing_closeout_evidence()
    evidence["surface"] = {"status": "RETAIN_C0_TRAINING_SURFACE"}
    closeout_path = report_dir / closeout.CLOSEOUT_NAME
    write_v9_closeout(evidence, closeout_path)

    with pytest.raises(
        (FileNotFoundError, ValueError), match="evidence|required|missing|invalid"
    ):
        closeout.write_v9_closeout_manifest(
            evidence,
            root=tmp_path,
            report_dir=report_dir,
            closeout_path=closeout_path,
        )


def _write_terminal_summary_fixture(
    tmp_path: Path,
    *,
    metrics_rows: list[dict] | None = None,
    migration_rows: list[dict] | None = None,
    portfolio_rows: list[dict] | None = None,
    portfolio_identity: dict | None = None,
) -> tuple[Path, dict]:
    _copy_v9_contract(tmp_path)
    report_dir = tmp_path / "reports/analysis_runs"
    report_dir.mkdir(parents=True, exist_ok=True)
    contract_sha256 = CONTRACT.config_sha256
    standalone_identity = {
        "candidate_id": "C2",
        "candidate_run_id": "v9_lgb_kma_compact",
        "control_candidate_id": "C0",
        "control_run_id": "v9_lgb_native_replay",
    }
    metric_base = {
        **standalone_identity,
        "target": "ALL",
        "official_score_delta": 0.001,
        "official_ficr_delta": 0.001,
        "official_one_minus_nmae_delta": 0.0,
        "official_nmae_delta": 0.0,
        "prediction_volume_ratio": 1.0,
        "prediction_volume_abs_shift": 0.0,
        "official_eval_rows": 10,
    }
    migration_base = {
        **standalone_identity,
        "target": "kpx_group_1",
        "before_unit_price": 0,
        "after_unit_price": 4,
        "error_direction": "under",
        "row_count": 8,
        "actual_mass": 1200.0,
        "settlement_delta_numerator": 4800.0,
    }
    metrics = (
        [{**metric_base, "stage": stage} for stage in ("F2", "F3")]
        if metrics_rows is None
        else metrics_rows
    )
    migrations = (
        [{**migration_base, "stage": stage} for stage in ("F2", "F3")]
        if migration_rows is None
        else migration_rows
    )

    def write_csv(name: str, columns: tuple[str, ...], rows: list[dict]) -> dict:
        path = report_dir / name
        frame = pd.DataFrame(rows, columns=columns)
        frame.to_csv(path, index=False)
        return {
            "path": f"reports/analysis_runs/{name}",
            "sha256": file_sha256(path),
            "size_bytes": path.stat().st_size,
            "row_count": len(frame),
            "columns": list(columns),
        }

    metrics_entry = write_csv(
        "gbdt_v9_standalone_metrics.csv",
        report_results.V9_STANDALONE_COLUMNS,
        metrics,
    )
    migration_entry = write_csv(
        "gbdt_v9_ficr_migration.csv",
        report_results.V9_FICR_MIGRATION_COLUMNS,
        migrations,
    )
    _write_self_hashed_json(
        report_dir / "gbdt_v9_standalone_summary.json",
        {
            "version": "gbdt_v9_standalone_summary_v1",
            **standalone_identity,
            "stages": ["F2", "F3"],
            "stage_access": {},
            "contract_sha256": contract_sha256,
            "diagnostic_manifest_sha256": "3" * 64,
            "files": {
                "gbdt_v9_standalone_metrics.csv": metrics_entry,
                "gbdt_v9_ficr_migration.csv": migration_entry,
            },
        },
    )
    selected_identity = {
        "selected_candidate_id": "C2",
        "selected_candidate_run_id": "v9_lgb_kma_compact",
        "selected_parent_id": "C0",
        "selected_parent_run_id": "v9_lgb_native_replay",
        "candidate_policy": "frozen-test-policy",
        "candidate_lineage_sha256": "1" * 64,
    }
    summary_identity = {**selected_identity, **(portfolio_identity or {})}
    portfolio_base = {
        **summary_identity,
        "scope": "TOTAL",
        "name": "portfolio",
        "official_score_delta": 0.001,
        "official_ficr_delta": 0.001,
        "official_one_minus_nmae_delta": 0.0,
        "official_nmae_delta": 0.0,
        "prediction_volume_ratio": 1.0,
        "prediction_volume_abs_shift": 0.0,
        "official_eval_rows": 10,
        "passed": True,
        "anchor_rows_sha256": "4" * 64,
        "candidate_rows_sha256": "5" * 64,
        "contract_sha256": contract_sha256,
        "closure_reason": "PROMOTE_V9_LGB_SLOT",
        "portfolio_evaluated": True,
        "standalone_status": "PASS",
    }
    portfolio_entry = write_csv(
        "gbdt_v9_portfolio_metrics.csv",
        report_results.V9_PORTFOLIO_COLUMNS,
        [portfolio_base] if portfolio_rows is None else portfolio_rows,
    )
    _write_self_hashed_json(
        report_dir / "gbdt_v9_portfolio_summary.json",
        {
            "version": "gbdt_v9_portfolio_summary_v1",
            "status": "PROMOTE_V9_LGB_SLOT",
            **summary_identity,
            "contract_sha256": contract_sha256,
            "summary": portfolio_entry,
            "rows": {
                "path": "reports/artifacts/gbdt_v9_portfolio/portfolio_rows.parquet",
                "sha256": "6" * 64,
                "size_bytes": 1,
                "row_count": 1,
            },
        },
    )
    confirmation = _write_self_hashed_json(
        report_dir / closeout.CONFIRMATION_NAME,
        {
            "version": "gbdt_v9_confirmation_v1",
            "status": "PASS",
            **selected_identity,
            "task7_evidence_sha256": "2" * 64,
            "outer_fit_count": 3,
            "contract_sha256": contract_sha256,
        },
    )
    execution_audit = _write_execution_audit(
        report_dir,
        retained_generation=3,
        retained_mos=0,
        discarded_generation_lower_bound=70,
        discarded_mos_lower_bound=13,
    )
    execution_audit_path = report_dir / closeout.EXECUTION_AUDIT_NAME
    _write_self_hashed_json(
        report_dir / closeout.BUDGET_RECONCILIATION_NAME,
        {
            "version": "gbdt_v9_budget_reconciliation_v2",
            "status": "FAIL_EXECUTION_BUDGET_OVERRUN",
            "contract_sha256": contract_sha256,
            "confirmation_sha256": confirmation["config_sha256"],
            "execution_audit": {
                "path": "reports/analysis_runs/gbdt_v9_execution_audit.json",
                "sha256": file_sha256(execution_audit_path),
                "size_bytes": execution_audit_path.stat().st_size,
                "config_sha256": execution_audit["config_sha256"],
            },
            "retained_reproducibility": {
                "generation_outer_fits": {
                    "executed": 3,
                    "maximum": 72,
                    "confirmation_outer_fits": 3,
                },
                "artifact_runs": {
                    "executed": 1,
                    "maximum": 8,
                    "run_ids": ["v9_confirmation_seed_20260719"],
                },
                "mos_auxiliary_prepromotion_fits": {
                    "executed": 0,
                    "maximum": 12,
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
                    "retained_completed": 3,
                    "discarded_completed_lower_bound": 70,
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
        },
    )
    evidence = {
        "source_fusion": {
            "status": "PASS",
            "selected_candidate_id": "C2",
            "selected_run_id": "v9_lgb_kma_compact",
        },
        "portfolio": {
            "status": "PROMOTE_V9_LGB_SLOT",
            **selected_identity,
            "task7_evidence_sha256": "2" * 64,
        },
        "confirmation": confirmation,
    }
    return report_dir, evidence


def test_closeout_summary_validator_rejects_candidate_identity_split(
    tmp_path: Path,
) -> None:
    report_dir, evidence = _write_terminal_summary_fixture(
        tmp_path,
        portfolio_identity={
            "selected_candidate_id": "C6",
            "selected_candidate_run_id": "v9_lgb_full_mos",
            "selected_parent_id": "C4",
            "selected_parent_run_id": "v9_lgb_full_source",
            "candidate_policy": "AUTHORIZED_C6_ACTUAL_F3",
            "candidate_lineage_sha256": "c" * 64,
        },
    )

    with pytest.raises(ValueError, match="candidate|lineage|identity"):
        closeout._validate_closeout_report_summaries(
            tmp_path, report_dir, closeout._PORTFOLIO_REPORTS, evidence
        )


@pytest.mark.parametrize("empty_component", ["standalone", "ficr", "portfolio"])
def test_closeout_summary_validator_rejects_empty_terminal_rows(
    tmp_path: Path, empty_component: str
) -> None:
    kwargs = {
        "metrics_rows": [] if empty_component == "standalone" else None,
        "migration_rows": [] if empty_component == "ficr" else None,
        "portfolio_rows": [] if empty_component == "portfolio" else None,
    }
    report_dir, evidence = _write_terminal_summary_fixture(tmp_path, **kwargs)

    with pytest.raises(ValueError, match="empty|row|stage|evidence"):
        closeout._validate_closeout_report_summaries(
            tmp_path, report_dir, closeout._PORTFOLIO_REPORTS, evidence
        )


def test_closeout_summary_validator_accepts_reconciled_stage_complete_rows(
    tmp_path: Path,
) -> None:
    report_dir, evidence = _write_terminal_summary_fixture(tmp_path)

    closeout._validate_closeout_report_summaries(
        tmp_path, report_dir, closeout._PORTFOLIO_REPORTS, evidence
    )
