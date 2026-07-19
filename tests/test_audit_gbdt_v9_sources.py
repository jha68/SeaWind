from __future__ import annotations

import inspect
import json
from pathlib import Path
from types import SimpleNamespace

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
            "kma_wind_z": [3.0, 4.0],
            "kma_wind_a": [1.0, 2.0],
            "kma_min_selected_lead_hours": [19.0, 20.0],
            "kma_interpolation_interval_hours": [3.0, 3.0],
            "kma_grid_resolution_degrees": [0.1, 0.1],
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
    source = inspect.getsource(source_audit).lower()

    assert "train.csv" not in source
    assert "oof" not in source
    assert "metric" not in source
    assert "features_gbdt" not in source
    assert "train_gbdt" not in source


def test_phase0_writes_self_hashed_manifest_and_three_reports_atomically(
    tmp_path: Path,
) -> None:
    contract = _write_source_fixture(tmp_path)
    _write_json(tmp_path / "configs" / "gbdt_v6_external_data_contract.json", contract)
    result = run_phase0(tmp_path, tmp_path / "reports" / "analysis_runs")

    assert result["status"] == "PASS"
    expected = [
        tmp_path / "configs" / "gbdt_v9_feature_manifest.json",
        tmp_path / "reports" / "analysis_runs" / "gbdt_v9_integrity_audit.json",
        tmp_path / "reports" / "analysis_runs" / "gbdt_v9_source_inventory.csv",
        tmp_path / "reports" / "analysis_runs" / "gbdt_v9_feature_inventory.csv",
    ]
    assert all(path.is_file() for path in expected)
    assert not list(tmp_path.rglob("*.tmp"))
    manifest = json.loads(expected[0].read_text(encoding="utf-8"))
    assert manifest["config_sha256"] == canonical_sha256(manifest)
