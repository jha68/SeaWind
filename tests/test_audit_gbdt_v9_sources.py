from __future__ import annotations

import ast
import inspect
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import audit_gbdt_v9_sources as source_audit
from audit_gbdt_v9_sources import (
    FEATURE_ENTRY_COLUMNS,
    SOURCE_INVENTORY_COLUMNS,
    audit_issue_availability,
    build_feature_manifest,
    build_source_inventory,
    operational_cutoff,
    point_in_time_row,
    row_is_eligible,
    run_phase0,
)
from gbdt_v9 import canonical_sha256


TARGETS = ("kpx_group_1", "kpx_group_2", "kpx_group_3")
ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    ("availability", "accepted"),
    [
        ("2025-01-12 13:59:59+09:00", True),
        ("2025-01-12 14:00:00+09:00", False),
        ("2025-01-12 14:00:01+09:00", False),
    ],
)
def test_strict_cutoff_boundary(availability: str, accepted: bool) -> None:
    row = point_in_time_row(
        target_time="2025-01-13 10:00:00+09:00",
        operational_day="2025-01-13",
        availability=availability,
    )

    assert row_is_eligible(row) is accepted


def test_operational_cutoff_treats_midnight_as_previous_operational_day() -> None:
    assert operational_cutoff("2025-01-13 01:00:00+09:00") == pd.Timestamp(
        "2025-01-12 14:00:00+09:00"
    )
    assert operational_cutoff("2025-01-14 00:00:00+09:00") == pd.Timestamp(
        "2025-01-12 14:00:00+09:00"
    )


def _availability_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "forecast_kst_dtm": ["2025-01-13 10:00:00+09:00"],
            "operational_day": ["2025-01-13"],
            "issue_kst_dtm": ["2025-01-12 06:00:00+09:00"],
            "valid_kst_dtm": ["2025-01-13 10:00:00+09:00"],
            "availability_kst_dtm": ["2025-01-12 13:59:59+09:00"],
            "wind_speed": [4.0],
        }
    )


def _minimal_contract() -> dict[str, object]:
    return {
        "forecast_time_column": "forecast_kst_dtm",
        "strict_cutoff": True,
        "forbidden_model_columns": [
            "actual",
            "prediction",
            "residual",
            *TARGETS,
        ],
    }


def test_issue_valid_availability_and_target_fields_remain_distinct() -> None:
    result = audit_issue_availability(
        _availability_frame(), "fixture", _minimal_contract()
    )

    assert result.loc[0, "issue_kst_dtm"] == pd.Timestamp(
        "2025-01-12 06:00:00+09:00"
    )
    assert result.loc[0, "valid_kst_dtm"] == pd.Timestamp(
        "2025-01-13 10:00:00+09:00"
    )
    assert result.loc[0, "availability_kst_dtm"] == pd.Timestamp(
        "2025-01-12 13:59:59+09:00"
    )
    assert result.loc[0, "forecast_kst_dtm"] == pd.Timestamp(
        "2025-01-13 10:00:00+09:00"
    )
    assert bool(result.loc[0, "eligible"])


def test_availability_only_evidence_does_not_invent_issue_time() -> None:
    frame = _availability_frame()
    frame.loc[0, "issue_kst_dtm"] = pd.NaT

    result = audit_issue_availability(
        frame, "availability_only_fixture", _minimal_contract()
    )

    assert pd.isna(result.loc[0, "issue_kst_dtm"])
    assert bool(result.loc[0, "eligible"])


def test_duplicate_target_keys_with_conflicting_values_fail() -> None:
    frame = pd.concat([_availability_frame(), _availability_frame()])
    frame = frame.reset_index(drop=True)
    frame.loc[1, "wind_speed"] = 9.0

    with pytest.raises(ValueError, match="duplicate.*conflict"):
        audit_issue_availability(frame, "fixture", _minimal_contract())


def test_later_issue_fallback_fails_closed() -> None:
    frame = _availability_frame()
    frame["selection_state"] = "later_issue_fallback"

    with pytest.raises(ValueError, match="later.issue.fallback"):
        audit_issue_availability(frame, "fixture", _minimal_contract())


@pytest.mark.parametrize(
    ("column", "value"),
    [
        ("selection_state", "later_issue_substitution"),
        ("selection_state", "later-issue-fallback"),
        ("substitution_state", "later issue substitution"),
        ("later_issue_substitution", True),
        ("later-issue-fallback", "yes"),
    ],
)
def test_later_issue_signal_helper_normalizes_fallback_and_substitution(
    column: str, value: object
) -> None:
    frame = pd.DataFrame({column: [value]})

    assert source_audit._later_issue_fallback_mask(frame).tolist() == [True]


def test_later_issue_signal_helper_allows_primary_selection() -> None:
    frame = pd.DataFrame(
        {
            "selection_state": ["primary_issue"],
            "substitution_state": ["not_used"],
            "later_issue_substitution": [False],
        }
    )

    assert source_audit._later_issue_fallback_mask(frame).tolist() == [False]


def test_source_operational_day_must_match_target_operating_day() -> None:
    frame = _availability_frame()
    frame.loc[0, "operational_day"] = "2025-01-12"

    with pytest.raises(ValueError, match="operational day.*target"):
        audit_issue_availability(frame, "fixture", _minimal_contract())


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _write_source_fixture(root: Path, *, open_meteo: bool = False) -> dict[str, object]:
    external = root / "external"
    external.mkdir(parents=True, exist_ok=True)
    forbidden_name = "open_meteo_temperature" if open_meteo else "kma_source_url"
    pd.DataFrame(
        {
            "forecast_kst_dtm": [
                "2025-01-01 01:00:00+09:00",
                "2025-01-01 02:00:00+09:00",
            ],
            "operational_day": ["2025-01-01", "2025-01-01"],
            "issue_kst_dtm": [
                "2024-12-31 06:00:00+09:00",
                "2024-12-31 06:00:00+09:00",
            ],
            "valid_kst_dtm": [
                "2025-01-01 01:00:00+09:00",
                "2025-01-01 02:00:00+09:00",
            ],
            "availability_kst_dtm": [
                "2024-12-31 13:00:00+09:00",
                "2024-12-31 13:00:00+09:00",
            ],
            "selection_state": ["primary_issue", "primary_issue"],
            "kma_wind_z": [3.0, 4.0],
            "kma_wind_a": [1.0, 2.0],
            "kma_min_selected_lead_hours": [19.0, 20.0],
            "kma_interpolation_interval_hours": [3.0, 3.0],
            "kma_grid_resolution_degrees": [0.1, 0.1],
            "foo_oof_prediction": [999.0, 999.0],
            "historical_actual_generation": [999.0, 999.0],
            "residual_adjustment": [999.0, 999.0],
            "kpx_group_1_scaled": [999.0, 999.0],
            forbidden_name: ["https://example.invalid/a", "https://example.invalid/b"],
            "actual": [999.0, 999.0],
        }
    ).to_csv(external / "kma.csv", index=False)
    pd.DataFrame(
        {
            "operational_day": ["2025-01-01"],
            "issue_kst_dtm": ["2024-12-31 06:00:00+09:00"],
            "availability_kst_dtm": ["2024-12-31 13:00:00+09:00"],
            "conflicting_keys": [0],
        }
    ).to_csv(external / "kma_inventory.csv", index=False)
    _write_json(
        external / "kma_audit.json",
        {"status": "pass", "violation_counts": {"duplicate_target_hours": 0}},
    )
    sample_dir = root / "open"
    sample_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "forecast_id": ["f1", "f2"],
            "forecast_kst_dtm": [
                "2025-01-01 01:00:00+09:00",
                "2025-01-01 02:00:00+09:00",
            ],
            "kpx_group_1": [0, 0],
            "kpx_group_2": [0, 0],
            "kpx_group_3": [0, 0],
        }
    ).to_csv(sample_dir / "sample_submission.csv", index=False)
    return {
        **_minimal_contract(),
        "version": "test_external_contract_v1",
        "external_root": "external",
        "expected_target_hours": 2,
        "availability_evidence_classes": ["PROVIDER_OBJECT_TIMESTAMP"],
        "blocks": {
            "kma_safe": {
                "source_family": "KMA",
                "wide": "kma.csv",
                "inventory": "kma_inventory.csv",
                "audits": ["kma_audit.json"],
                "availability_evidence": "PROVIDER_OBJECT_TIMESTAMP",
                "expected_target_hours": 2,
                "expected_start": "2025-01-01 01:00:00+09:00",
                "expected_end": "2025-01-01 02:00:00+09:00",
            }
        },
    }


def _write_phase0_configs(root: Path, contract: dict[str, object]) -> None:
    _write_json(root / "configs" / "gbdt_v6_external_data_contract.json", contract)
    for name in (
        "gbdt_v9_contract.json",
        "gbdt_v9_candidate_catalog.json",
        "gbdt_v9_mos_contract.json",
    ):
        _write_json(
            root / "configs" / name,
            json.loads((ROOT / "configs" / name).read_text(encoding="utf-8")),
        )


def _phase0_output_paths(root: Path) -> list[Path]:
    return [
        root / "configs" / "gbdt_v9_feature_manifest.json",
        root / "reports" / "analysis_runs" / "gbdt_v9_source_inventory.csv",
        root / "reports" / "analysis_runs" / "gbdt_v9_feature_inventory.csv",
        root / "reports" / "analysis_runs" / "gbdt_v9_integrity_audit.json",
    ]


def _catalog(*blocks: str) -> SimpleNamespace:
    return SimpleNamespace(
        version="fixture_catalog_v1",
        candidates=(SimpleNamespace(blocks=blocks),),
    )


def test_source_inventory_has_exact_schema_scope_and_teacher_blind_sample_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    contract = _write_source_fixture(tmp_path)
    original_read_csv = pd.read_csv
    reads: list[tuple[str, object]] = []

    def guarded_read_csv(path: object, *args: object, **kwargs: object) -> pd.DataFrame:
        reads.append((str(path), kwargs.get("usecols")))
        if str(path).endswith("sample_submission.csv"):
            assert kwargs.get("usecols") == ["forecast_kst_dtm"]
        return original_read_csv(path, *args, **kwargs)

    monkeypatch.setattr(source_audit.pd, "read_csv", guarded_read_csv)
    result = build_source_inventory(tmp_path, contract)

    assert list(result.columns) == list(SOURCE_INVENTORY_COLUMNS)
    assert result["target"].tolist() == list(TARGETS)
    assert set(result["model_scope_state"]) == {"MODEL_ELIGIBLE"}
    assert set(result["eligible_rows"]) == {2}
    assert set(result["missing_rows"]) == {0}
    assert set(result["minimum_cutoff_margin_seconds"]) == {3600.0}
    assert any(path.endswith("sample_submission.csv") for path, _ in reads)
    assert not any("train" in path.lower() or "oof" in path.lower() for path, _ in reads)


def test_open_meteo_string_in_a_source_header_fails(tmp_path: Path) -> None:
    contract = _write_source_fixture(tmp_path, open_meteo=True)
    inventory = build_source_inventory(tmp_path, contract)

    with pytest.raises(ValueError, match="Open-Meteo"):
        build_feature_manifest(tmp_path, inventory, contract, _catalog("kma_compact"))


def test_nonfinite_source_coverage_evidence_fails(tmp_path: Path) -> None:
    contract = _write_source_fixture(tmp_path)
    _write_json(
        tmp_path / "external" / "kma_audit.json",
        {
            "status": "pass",
            "violation_counts": {"nonfinite_available_feature_cells": 1},
        },
    )

    with pytest.raises(ValueError, match="source audit does not pass"):
        build_source_inventory(tmp_path, contract)


def test_forbidden_metadata_never_enters_the_candidate_manifest(tmp_path: Path) -> None:
    contract = _write_source_fixture(tmp_path)
    inventory = build_source_inventory(tmp_path, contract)
    manifest = build_feature_manifest(
        tmp_path, inventory, contract, _catalog("kma_compact")
    )

    assert manifest["config_sha256"] == canonical_sha256(manifest)
    assert manifest["features"] == [
        {
            "feature": "kma_wind_a",
            "dtype": "float64",
            "block_id": "kma_compact",
            "target_scope": list(TARGETS),
            "source_lineage": ["kma_safe"],
            "is_quality_flag": False,
            "forbidden_reason": "",
        },
        {
            "feature": "kma_wind_z",
            "dtype": "float64",
            "block_id": "kma_compact",
            "target_scope": list(TARGETS),
            "source_lineage": ["kma_safe"],
            "is_quality_flag": False,
            "forbidden_reason": "",
        },
    ]
    assert all(list(entry) == list(FEATURE_ENTRY_COLUMNS) for entry in manifest["features"])
    serialized = json.dumps(manifest).lower()
    assert "source_url" not in serialized
    assert "issue_kst_dtm" not in serialized
    assert "actual" not in serialized


def test_forbidden_lineage_substrings_and_native_entries_fail_closed(
    tmp_path: Path,
) -> None:
    contract = {
        **_minimal_contract(),
        "external_root": "external",
        "native_columns": [
            {
                "feature": feature,
                "dtype": "float64",
                "target_scope": list(TARGETS),
                "source_lineage": ["native"],
                "is_quality_flag": False,
            }
            for feature in (
                "safe_native_wind",
                "foo_oof_prediction",
                "historical_actual_generation",
                "target_generation_proxy",
                "validation_metric",
                "official_score",
                "target_label",
                "ground_truth_generation",
                "residual_adjustment",
                "kpx_group_2_smoothed",
            )
        ],
        "blocks": {},
    }
    inventory = pd.DataFrame(
        columns=["source_id", "target", "model_scope_state"]
    )

    manifest = build_feature_manifest(tmp_path, inventory, contract, _catalog())

    assert [entry["feature"] for entry in manifest["features"]] == [
        "safe_native_wind"
    ]


def test_external_metric_score_label_and_truth_fields_fail_closed(
    tmp_path: Path,
) -> None:
    contract = _write_source_fixture(tmp_path)
    path = tmp_path / "external" / "kma.csv"
    frame = pd.read_csv(path)
    frame["validation_metric"] = [0.1, 0.2]
    frame["official_score"] = [0.3, 0.4]
    frame["target_label"] = [1.0, 2.0]
    frame["ground_truth_generation"] = [3.0, 4.0]
    frame.to_csv(path, index=False)

    inventory = build_source_inventory(tmp_path, contract)
    manifest = build_feature_manifest(
        tmp_path, inventory, contract, _catalog("kma_compact")
    )

    allowed = {entry["feature"] for entry in manifest["features"]}
    assert not allowed.intersection(
        {
            "validation_metric",
            "official_score",
            "target_label",
            "ground_truth_generation",
        }
    )


def test_manifest_orders_native_then_catalog_blocks_then_lexical_features(
    tmp_path: Path,
) -> None:
    external = tmp_path / "external"
    external.mkdir()
    pd.DataFrame(columns=["forecast_kst_dtm", "gefs_z", "gefs_a"]).to_csv(
        external / "gefs.csv", index=False
    )
    pd.DataFrame(columns=["forecast_kst_dtm", "kma_z", "kma_a"]).to_csv(
        external / "kma.csv", index=False
    )
    pd.DataFrame(
        columns=["forecast_kst_dtm", "ecmwf_z_g3", "ecmwf_a_g3", "ecmwf_a_g1"]
    ).to_csv(external / "ecmwf.csv", index=False)
    contract = {
        **_minimal_contract(),
        "external_root": "external",
        "native_columns": [
            {
                "feature": "native_hour",
                "dtype": "int16",
                "target_scope": list(TARGETS),
                "source_lineage": ["native"],
                "is_quality_flag": False,
            }
        ],
        "blocks": {
            "gefs": {"source_family": "GEFS", "wide": "gefs.csv"},
            "kma_safe": {"source_family": "KMA", "wide": "kma.csv"},
            "ecmwf_det": {"source_family": "ECMWF", "wide": "ecmwf.csv"},
        },
    }
    inventory = pd.DataFrame(
        [
            {"source_id": source, "target": target, "model_scope_state": state}
            for source in ("kma_safe", "gefs", "ecmwf_det")
            for target, state in zip(
                TARGETS,
                (
                    "EXCLUDED_TARGET_SCOPE"
                    if source == "ecmwf_det" and target != "kpx_group_3"
                    else "MODEL_ELIGIBLE"
                    for target in TARGETS
                ),
            )
        ]
    )

    manifest = build_feature_manifest(
        tmp_path,
        inventory,
        contract,
        _catalog("kma_compact", "gefs", "ecmwf_det"),
    )

    assert [entry["feature"] for entry in manifest["features"]] == [
        "native_hour",
        "kma_a",
        "kma_z",
        "gefs_a",
        "gefs_z",
        "ecmwf_a_g3",
        "ecmwf_z_g3",
    ]
    ecmwf = [entry for entry in manifest["features"] if entry["block_id"] == "ecmwf_det"]
    assert ecmwf
    assert all(entry["target_scope"] == ["kpx_group_3"] for entry in ecmwf)
    assert "ecmwf_a_g1" not in {entry["feature"] for entry in manifest["features"]}


def test_audit_module_has_no_train_label_oof_or_metric_read_path() -> None:
    source = inspect.getsource(source_audit)
    tree = ast.parse(source)
    forbidden_paths = ("train.csv", "oof", "metric", "features_gbdt", "train_gbdt")
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        if node.func.attr not in {"read_csv", "read_parquet", "read_pickle"}:
            continue
        literal_arguments = [
            arg.value.lower()
            for arg in node.args
            if isinstance(arg, ast.Constant) and isinstance(arg.value, str)
        ]
        assert not any(
            forbidden in argument
            for forbidden in forbidden_paths
            for argument in literal_arguments
        )


def test_phase0_rejects_valid_target_mismatch_through_real_path(
    tmp_path: Path,
) -> None:
    contract = _write_source_fixture(tmp_path)
    _write_phase0_configs(tmp_path, contract)
    path = tmp_path / "external" / "kma.csv"
    frame = pd.read_csv(path)
    frame.loc[0, "valid_kst_dtm"] = "2025-01-01 03:00:00+09:00"
    frame.to_csv(path, index=False)

    with pytest.raises(ValueError, match="valid.*target"):
        run_phase0(tmp_path, tmp_path / "reports" / "analysis_runs")


def test_phase0_rejects_later_issue_substitution_through_real_path(
    tmp_path: Path,
) -> None:
    contract = _write_source_fixture(tmp_path)
    _write_phase0_configs(tmp_path, contract)
    path = tmp_path / "external" / "kma.csv"
    frame = pd.read_csv(path)
    frame["selection_state"] = ["primary_issue", "later_issue_fallback"]
    frame.to_csv(path, index=False)

    with pytest.raises(ValueError, match="later.issue.fallback"):
        run_phase0(tmp_path, tmp_path / "reports" / "analysis_runs")


@pytest.mark.parametrize(
    ("column", "value"),
    [
        ("selection_state", "later_issue_substitution"),
        ("substitution_state", "later-issue-substitution"),
        ("later_issue_substitution", True),
        ("later-issue-substitution", "yes"),
    ],
)
def test_phase0_rejects_normalized_later_issue_substitution_signals(
    tmp_path: Path, column: str, value: object
) -> None:
    contract = _write_source_fixture(tmp_path)
    _write_phase0_configs(tmp_path, contract)
    path = tmp_path / "external" / "kma.csv"
    frame = pd.read_csv(path)
    frame.loc[1, column] = value
    frame.to_csv(path, index=False)

    with pytest.raises(
        ValueError,
        match="contains forbidden later issue (?:fallback|substitution)",
    ):
        run_phase0(tmp_path, tmp_path / "reports" / "analysis_runs")


def test_phase0_accepts_multiple_pre_cutoff_kma_issues_as_issue_only_proxy(
    tmp_path: Path,
) -> None:
    contract = _write_source_fixture(tmp_path)
    contract["availability_evidence_classes"].append(
        "ISSUE_TIME_WITHOUT_PUBLICATION_EVIDENCE"
    )
    contract["blocks"]["kma_safe"][
        "availability_evidence"
    ] = "ISSUE_TIME_WITHOUT_PUBLICATION_EVIDENCE"
    _write_phase0_configs(tmp_path, contract)
    path = tmp_path / "external" / "kma.csv"
    frame = pd.read_csv(path).drop(columns=["availability_kst_dtm"])
    frame["kma_east_selected_issue_kst_dtm"] = [
        "2024-12-31 06:00:00+09:00",
        "2024-12-31 06:00:00+09:00",
    ]
    frame["kma_west_selected_issue_kst_dtm"] = [
        "2024-12-31 11:00:00+09:00",
        "2024-12-31 11:00:00+09:00",
    ]
    frame["kma_earliest_selected_issue_kst_dtm"] = [
        "2024-12-31 06:00:00+09:00",
        "2024-12-31 06:00:00+09:00",
    ]
    frame.to_csv(path, index=False)

    result = run_phase0(tmp_path, tmp_path / "reports" / "analysis_runs")
    inventory = pd.read_csv(
        tmp_path / "reports" / "analysis_runs" / "gbdt_v9_source_inventory.csv"
    )

    assert result["availability_semantics"]["kma_safe"] == {
        "contract_evidence": "ISSUE_TIME_WITHOUT_PUBLICATION_EVIDENCE",
        "phase0_availability": "ISSUE_TIME_ONLY_PROXY",
        "publication_evidence_verified": False,
        "eligibility_scope": "LOCAL_PHASE0_ONLY",
        "submission_provenance_state": "BLOCKED_PROVENANCE",
    }
    assert set(inventory["eligible_rows"]) == {2}
    assert set(inventory["minimum_cutoff_margin_seconds"]) == {10800.0}
    assert set(inventory["provenance_state"]) == {"BLOCKED_PROVENANCE"}


def test_phase0_rejects_zero_filled_unavailable_source_rows(
    tmp_path: Path,
) -> None:
    contract = _write_source_fixture(tmp_path)
    _write_phase0_configs(tmp_path, contract)
    path = tmp_path / "external" / "kma.csv"
    frame = pd.read_csv(path)
    frame["source_status"] = ["unavailable", "available"]
    frame.loc[0, ["kma_wind_a", "kma_wind_z"]] = 0.0
    frame.to_csv(path, index=False)

    with pytest.raises(ValueError, match="unavailable.*NaN"):
        run_phase0(tmp_path, tmp_path / "reports" / "analysis_runs")


@pytest.mark.parametrize(
    "status",
    ["not_available", "not-available", "unavailable", "missing", "failed"],
)
def test_phase0_normalizes_unavailable_statuses_for_nan_enforcement(
    tmp_path: Path, status: str
) -> None:
    contract = _write_source_fixture(tmp_path)
    _write_phase0_configs(tmp_path, contract)
    path = tmp_path / "external" / "kma.csv"
    frame = pd.read_csv(path)
    frame["source_status"] = [status, "available"]
    frame.loc[0, ["kma_wind_a", "kma_wind_z"]] = 0.0
    frame.to_csv(path, index=False)

    with pytest.raises(ValueError, match="unavailable.*NaN"):
        run_phase0(tmp_path, tmp_path / "reports" / "analysis_runs")


def test_phase0_treats_missing_availability_as_unavailable_for_values(
    tmp_path: Path,
) -> None:
    contract = _write_source_fixture(tmp_path)
    _write_phase0_configs(tmp_path, contract)
    path = tmp_path / "external" / "kma.csv"
    frame = pd.read_csv(path)
    frame.loc[0, "availability_kst_dtm"] = np.nan
    frame.loc[0, ["kma_wind_a", "kma_wind_z"]] = 0.0
    frame.to_csv(path, index=False)

    with pytest.raises(ValueError, match="unavailable.*NaN"):
        run_phase0(tmp_path, tmp_path / "reports" / "analysis_runs")


@pytest.mark.parametrize("failure", ["nonfinite", "nonnumeric", "absent"])
def test_phase0_requires_direct_float64_coverage_evidence(
    tmp_path: Path, failure: str
) -> None:
    contract = _write_source_fixture(tmp_path)
    _write_phase0_configs(tmp_path, contract)
    path = tmp_path / "external" / "kma.csv"
    frame = pd.read_csv(path)
    if failure == "nonfinite":
        frame.loc[0, "kma_wind_a"] = np.inf
    elif failure == "nonnumeric":
        frame["kma_wind_a"] = frame["kma_wind_a"].astype(object)
        frame.loc[0, "kma_wind_a"] = "not-numeric"
    else:
        frame = frame.drop(columns=["kma_wind_a", "kma_wind_z"])
    frame.to_csv(path, index=False)

    with pytest.raises(ValueError, match="feature coverage|float64|nonfinite"):
        run_phase0(tmp_path, tmp_path / "reports" / "analysis_runs")


def test_phase0_preserves_nan_for_unavailable_rows(tmp_path: Path) -> None:
    contract = _write_source_fixture(tmp_path)
    _write_phase0_configs(tmp_path, contract)
    path = tmp_path / "external" / "kma.csv"
    frame = pd.read_csv(path)
    frame["source_status"] = ["unavailable", "available"]
    frame.loc[0, ["kma_wind_a", "kma_wind_z"]] = np.nan
    frame.to_csv(path, index=False)

    result = run_phase0(tmp_path, tmp_path / "reports" / "analysis_runs")
    inventory = pd.read_csv(
        tmp_path / "reports" / "analysis_runs" / "gbdt_v9_source_inventory.csv"
    )

    assert result["status"] == "PASS"
    assert set(inventory["eligible_rows"]) == {1}
    assert set(inventory["missing_rows"]) == {1}


def test_phase0_enforces_frozen_per_target_caps_before_hashing(
    tmp_path: Path,
) -> None:
    contract = _write_source_fixture(tmp_path)
    _write_phase0_configs(tmp_path, contract)
    path = tmp_path / "external" / "kma.csv"
    frame = pd.read_csv(path)
    over_cap = pd.DataFrame(
        {
            f"kma_cap_feature_{index:03d}": [float(index), float(index + 1)]
            for index in range(97)
        }
    )
    pd.concat([frame, over_cap], axis=1).to_csv(path, index=False)

    with pytest.raises(ValueError, match="kma_compact.*cap.*96"):
        run_phase0(tmp_path, tmp_path / "reports" / "analysis_runs")


def test_phase0_declares_source_allowlist_and_deferred_final_schema_state(
    tmp_path: Path,
) -> None:
    contract = _write_source_fixture(tmp_path)
    _write_phase0_configs(tmp_path, contract)

    run_phase0(tmp_path, tmp_path / "reports" / "analysis_runs")
    manifest = json.loads(
        (tmp_path / "configs" / "gbdt_v9_feature_manifest.json").read_text(
            encoding="utf-8"
        )
    )

    assert manifest["manifest_kind"] == "SOURCE_ALLOWLIST_MANIFEST"
    assert manifest["final_candidate_schema"] == {
        "state": "REQUIRED_BEFORE_CANDIDATE_METRICS",
        "separate_self_hash_required": True,
        "phase0_manifest_mutation_allowed": False,
    }
    assert manifest["frozen_caps"] == {
        "kma_compact": 96,
        "gefs": 48,
        "ecmwf_det": 36,
        "interaction": 64,
        "mos": 6,
    }
    assert manifest["deferred_blocks"] == {
        "interaction": {"state": "NOT_MATERIALIZED", "maximum_columns": 64},
        "mos": {
            "state": "NOT_MATERIALIZED",
            "exact_columns": 6,
            "contract_columns": [
                "mos_kpx_group_1_wind_speed_pred",
                "mos_kpx_group_1_wind_speed_missing",
                "mos_kpx_group_2_wind_speed_pred",
                "mos_kpx_group_2_wind_speed_missing",
                "mos_kpx_group_3_wind_speed_pred",
                "mos_kpx_group_3_wind_speed_missing",
            ],
        },
    }


def test_phase0_caches_one_header_snapshot_for_inventory_and_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    contract = _write_source_fixture(tmp_path)
    _write_phase0_configs(tmp_path, contract)
    original_read_csv = pd.read_csv
    header_reads = 0

    def counted_read_csv(path: object, *args: object, **kwargs: object) -> pd.DataFrame:
        nonlocal header_reads
        if str(path).endswith("kma.csv") and kwargs.get("nrows") == 0:
            header_reads += 1
        return original_read_csv(path, *args, **kwargs)

    monkeypatch.setattr(source_audit.pd, "read_csv", counted_read_csv)
    run_phase0(tmp_path, tmp_path / "reports" / "analysis_runs")

    assert header_reads == 1


@pytest.mark.parametrize("fail_at", [2, 3])
def test_phase0_publish_rolls_back_every_output_on_replace_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fail_at: int
) -> None:
    contract = _write_source_fixture(tmp_path)
    _write_phase0_configs(tmp_path, contract)
    outputs = _phase0_output_paths(tmp_path)
    old_contents = {
        path: f"old-generation-{index}".encode()
        for index, path in enumerate(outputs)
    }
    for path, content in old_contents.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    original_replace = Path.replace
    replace_count = 0

    def failing_replace(path: Path, target: Path) -> Path:
        nonlocal replace_count
        replace_count += 1
        if replace_count == fail_at:
            raise OSError("injected publish failure")
        return original_replace(path, target)

    monkeypatch.setattr(Path, "replace", failing_replace)

    with pytest.raises(OSError, match="injected publish failure"):
        run_phase0(tmp_path, tmp_path / "reports" / "analysis_runs")

    assert {path: path.read_bytes() for path in outputs} == old_contents
    assert not list(tmp_path.rglob("*.tmp"))
    assert not list(tmp_path.rglob("*.bak"))


def test_atomic_publish_uses_unique_transaction_temp_and_backup_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "output.json"
    output.write_bytes(b"old")
    original_write_bytes = Path.write_bytes
    original_copy2 = source_audit.shutil.copy2
    temporary_names: list[str] = []
    backup_names: list[str] = []

    def tracked_write_bytes(path: Path, content: bytes) -> int:
        if path.name.endswith(".tmp"):
            temporary_names.append(path.name)
        return original_write_bytes(path, content)

    def tracked_copy2(source: Path, destination: Path) -> str:
        if Path(destination).name.endswith(".bak"):
            backup_names.append(Path(destination).name)
        return original_copy2(source, destination)

    monkeypatch.setattr(Path, "write_bytes", tracked_write_bytes)
    monkeypatch.setattr(source_audit.shutil, "copy2", tracked_copy2)

    source_audit._atomic_write_group({output: b"first"})
    source_audit._atomic_write_group({output: b"second"})

    assert len(temporary_names) == 2
    assert len(set(temporary_names)) == 2
    assert len(backup_names) == 2
    assert len(set(backup_names)) == 2
    assert not list(tmp_path.rglob("*.tmp"))
    assert not list(tmp_path.rglob("*.bak"))


def test_phase0_writes_self_hashed_manifest_and_three_reports_atomically(
    tmp_path: Path,
) -> None:
    contract = _write_source_fixture(tmp_path)
    _write_phase0_configs(tmp_path, contract)
    result = run_phase0(tmp_path, tmp_path / "reports" / "analysis_runs")

    assert result["status"] == "PASS"
    expected = _phase0_output_paths(tmp_path)
    assert all(path.is_file() for path in expected)
    assert not list(tmp_path.rglob("*.tmp"))
    manifest = json.loads(expected[0].read_text(encoding="utf-8"))
    assert manifest["config_sha256"] == canonical_sha256(manifest)
