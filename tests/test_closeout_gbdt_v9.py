from __future__ import annotations

import json
import subprocess
import sys
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

import closeout_gbdt_v9 as closeout
import confirm_gbdt_v9 as confirmer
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
from train_gbdt_backbone_v3 import file_sha256
from validation_gbdt_v3 import CAPACITY_KWH


ROOT = Path(__file__).resolve().parents[1]
CONTRACT = load_v9_contract(ROOT / "configs/gbdt_v9_contract.json")
SHA = "a" * 64


def _selected_candidate(*, portfolio_status: str = "PROMOTE_V9_LGB_SLOT") -> dict:
    return {
        "selected_candidate_id": "C4",
        "selected_candidate_run_id": "v9_lgb_full_source",
        "selected_parent_id": "C4",
        "selected_parent_run_id": "v9_lgb_full_source",
        "candidate_policy": "FROZEN_SELECTED_PARENT_F1_F2_F3",
        "candidate_lineage_sha256": SHA,
        "portfolio_status": portfolio_status,
        "task7_evidence_sha256": "b" * 64,
    }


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
    (root / "configs/gbdt_v9_contract.json").write_bytes(
        (ROOT / "configs/gbdt_v9_contract.json").read_bytes()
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


def test_current_phase0_blocked_kma_evidence_holds_provenance() -> None:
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
    monkeypatch.setattr(
        closeout,
        "load_signed_task7_evidence",
        lambda *_args, **_kwargs: pytest.fail("Task 7 loaded after F3 failed"),
    )

    evidence = closeout.load_v9_closeout_evidence(
        Path("reports/analysis_runs"), root=tmp_path
    )

    assert resolve_v9_terminal_state(evidence, CONTRACT) == (
        "CLOSED_NO_F3_CONFIRMATION"
    )
    assert evidence["f3_confirmation"]["gate"]["gates"]["f3_total"] is False
    assert evidence["portfolio"]["status"] == "NOT_RUN"


def test_real_closeout_loader_closes_no_ensemble_without_confirmation(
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
        lambda *_args, **_kwargs: {"status": "PASS", "gates": {"f3_total": True}},
        raising=False,
    )
    monkeypatch.setattr(
        closeout,
        "load_signed_task7_evidence",
        lambda *_args, **_kwargs: {
            "decision": {"status": "CLOSED_NO_ENSEMBLE_GAIN"},
            "task7_evidence_sha256": "b" * 64,
        },
    )

    evidence = closeout.load_v9_closeout_evidence(
        Path("reports/analysis_runs"), root=tmp_path
    )

    assert resolve_v9_terminal_state(evidence, CONTRACT) == (
        "CLOSED_NO_ENSEMBLE_GAIN"
    )
    assert evidence["confirmation"]["status"] == "NOT_RUN"
    assert evidence["provenance"]["status"] == "NOT_RUN"


def test_closeout_task10_cli_reads_bound_evidence_and_only_writes_markdown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/gbdt_v9_contract.json").write_bytes(
        (ROOT / "configs/gbdt_v9_contract.json").read_bytes()
    )
    report_dir = tmp_path / "reports/analysis_runs"
    report_dir.mkdir(parents=True)
    evidence = _passing_closeout_evidence()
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
    assert not list(tmp_path.rglob("*_submit.csv"))


def test_closeout_cli_resolves_relative_report_dir_under_explicit_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/gbdt_v9_contract.json").write_bytes(
        (ROOT / "configs/gbdt_v9_contract.json").read_bytes()
    )
    evidence = _passing_closeout_evidence()
    monkeypatch.setattr(
        closeout,
        "load_v9_closeout_evidence",
        lambda _report_dir, *, root: evidence,
    )
    written: list[Path] = []
    monkeypatch.setattr(
        closeout,
        "write_v9_closeout",
        lambda _evidence, output_path: written.append(Path(output_path)),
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
