from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest

from seawind_portfolio.cycle_parent_package import (
    CycleParentPackageRequest,
    build_exact_parent_package,
)
from seawind_portfolio.hashing import file_sha256


def _prediction(
    fold_id: str,
    target: str,
    timestamp: str,
    value: float,
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "protocol_id": ["nested"],
            "target": [target],
            "fold_id": [fold_id],
            "forecast_kst_dtm": pd.to_datetime([timestamp]).tz_localize(
                "Asia/Seoul"
            ),
            "anchor_prediction": [value - 1.0],
            "raw_correction": [1.0],
            "bounded_correction": [1.0],
            "effective_correction": [1.0],
            "preclip_prediction": [value],
            "final_prediction": [value],
            "clipping_delta": [0.0],
        }
    )


def _write_json(path: Path, payload: dict[str, object]) -> Path:
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _request(tmp_path: Path) -> CycleParentPackageRequest:
    sources = tmp_path / "sources"
    sources.mkdir()
    nested_paths: list[Path] = []
    rows = (
        ("G12-F1", "kpx_group_1", "2023-01-01 01:00", 11.0),
        ("G12-F2", "kpx_group_1", "2023-07-01 01:00", 12.0),
        ("G12-F3", "kpx_group_1", "2024-01-01 01:00", 13.0),
        ("G3-F1", "kpx_group_3", "2023-07-01 01:00", 21.0),
        ("G3-F2", "kpx_group_3", "2024-01-01 01:00", 22.0),
        ("G3-F3", "kpx_group_3", "2024-07-01 01:00", 23.0),
    )
    for index, row in enumerate(rows, start=1):
        path = sources / f"f{index}.parquet"
        _prediction(*row).to_parquet(path, index=False)
        nested_paths.append(path)

    test_path = sources / "test_prediction.parquet"
    _prediction(
        "TEST-2025",
        "kpx_group_1",
        "2025-01-01 01:00",
        31.0,
    ).assign(capacity=21600.0).to_parquet(test_path, index=False)
    policy_path = _write_json(
        sources / "policy.json",
        {
            "candidate_policy_id": "P1_candidate_approved",
            "frozen_policy_hash": "frozen-policy",
            "nested_artifact_ids": ["f1", "f2", "f3"],
            "status": "SEALED",
        },
    )
    decision_path = _write_json(
        sources / "decision.json",
        {
            "decision_outcome": "CYCLE_APPROVED",
            "next_parent_policy_id": "P1_candidate_approved",
            "decision_hash": "decision-hash",
        },
    )
    refit_path = _write_json(
        sources / "refit.json",
        {
            "source_candidate_policy_id": "P1_candidate_approved",
            "frozen_policy_hash": "frozen-policy",
            "test_prediction_file_sha256": file_sha256(test_path),
        },
    )
    audit_path = _write_json(
        sources / "audit.json",
        {
            "status": "PASS",
            "source_candidate_policy_id": "P1_candidate_approved",
            "prediction_max_abs_difference": 0.0,
        },
    )
    expected_keys = pd.concat(
        [
            _prediction(*row)[
                ["target", "fold_id", "forecast_kst_dtm"]
            ]
            for row in rows
        ],
        ignore_index=True,
    )
    return CycleParentPackageRequest(
        source_cycle_id="cycle_004",
        target_cycle_id="cycle_005",
        expected_policy_id="P1_candidate_approved",
        nested_prediction_paths=tuple(nested_paths),
        test_prediction_path=test_path,
        policy_path=policy_path,
        decision_path=decision_path,
        full_refit_manifest_path=refit_path,
        full_refit_audit_path=audit_path,
        expected_oof_keys=expected_keys,
        output_root=tmp_path / "package",
        code_commit="abc123",
        config_hash="config-hash",
        environment_lock_hash="environment-hash",
    )


def test_cycle_parent_package_concatenates_nested_predictions_without_fill(
    tmp_path: Path,
) -> None:
    result = build_exact_parent_package(_request(tmp_path))

    oof = pd.read_parquet(result.oof_path)
    assert set(oof["fold_id"]) == {
        "G12-F1",
        "G12-F2",
        "G12-F3",
        "G3-F1",
        "G3-F2",
        "G3-F3",
    }
    assert not oof.duplicated(
        ["target", "fold_id", "forecast_kst_dtm"]
    ).any()
    assert list(oof.columns) == [
        "protocol_id",
        "target",
        "fold_id",
        "forecast_kst_dtm",
        "prediction",
    ]
    assert result.manifest["source_candidate_policy_id"] == (
        "P1_candidate_approved"
    )
    assert result.manifest["signed"] is True
    assert result.manifest["files"]["oof_predictions.parquet"] == file_sha256(
        result.oof_path
    )


def test_cycle_parent_package_normalizes_test_prediction_and_records_provenance(
    tmp_path: Path,
) -> None:
    result = build_exact_parent_package(_request(tmp_path))

    test = pd.read_parquet(result.test_path)
    assert list(test.columns) == [
        "protocol_id",
        "target",
        "fold_id",
        "forecast_kst_dtm",
        "prediction",
        "capacity",
    ]
    assert result.manifest["source_cycle_id"] == "cycle_004"
    assert result.manifest["target_cycle_id"] == "cycle_005"
    assert result.manifest["source_decision_hash"] == "decision-hash"
    assert result.manifest["frozen_policy_hash"] == "frozen-policy"
    assert result.manifest["canonical_content_hashes"]["oof_predictions.parquet"]
    assert result.manifest["canonical_content_hashes"][
        "test_predictions.parquet"
    ]


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("expected_policy_id", "different", "approved policy"),
        ("code_commit", "", "code commit"),
    ],
)
def test_cycle_parent_package_rejects_invalid_frozen_contract(
    tmp_path: Path,
    field: str,
    value: str,
    match: str,
) -> None:
    request = replace(_request(tmp_path), **{field: value})

    with pytest.raises(ValueError, match=match):
        build_exact_parent_package(request)


def test_cycle_parent_package_rejects_tampered_test_prediction(
    tmp_path: Path,
) -> None:
    request = _request(tmp_path)
    frame = pd.read_parquet(request.test_prediction_path)
    frame.loc[0, "final_prediction"] += 1.0
    frame.to_parquet(request.test_prediction_path, index=False)

    with pytest.raises(ValueError, match="test prediction hash"):
        build_exact_parent_package(request)

