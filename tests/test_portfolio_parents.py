from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

from seawind_portfolio.contracts import PolicyStatus
from seawind_portfolio.hashing import file_sha256
from seawind_portfolio.parents import (
    ParentLineageType,
    ParentMaterializationError,
    ParentRequest,
    materialize_parent,
)


def keys() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "target": ["kpx_group_1", "kpx_group_1"],
            "fold_id": ["G12-F1", "G12-F1"],
            "forecast_kst_dtm": pd.to_datetime(
                ["2023-01-01 01:00", "2023-01-01 02:00"]
            ),
        }
    )


def write_prediction_files(root: Path, expected: pd.DataFrame) -> tuple[Path, Path]:
    oof = root / "oof_predictions.parquet"
    expected.assign(
        prediction=[10.0 + 10.0 * index for index in range(len(expected))]
    ).to_parquet(oof, index=False)
    test = root / "test_predictions.parquet"
    pd.DataFrame(
        {
            "target": ["kpx_group_1"],
            "forecast_kst_dtm": pd.to_datetime(["2025-01-01 01:00"]),
            "prediction": [30.0],
        }
    ).to_parquet(test, index=False)
    return oof, test


def exact_package(root: Path, *, omit: str | None = None) -> Path:
    root.mkdir()
    oof, test = write_prediction_files(root, keys())
    lock = root / "code_config_lock.json"
    lock.write_text('{"code":"abc","config":"def"}', encoding="utf-8")
    files = {
        oof.name: file_sha256(oof),
        test.name: file_sha256(test),
        lock.name: file_sha256(lock),
    }
    if omit:
        (root / omit).unlink()
        files.pop(omit)
    manifest = {
        "package_id": "v93_exact",
        "signed": True,
        "files": files,
    }
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return root


def request(**overrides: object) -> ParentRequest:
    values: dict[str, object] = {
        "cycle_id": "cycle_001",
        "expected_oof_keys": keys(),
        "exact_package_root": None,
        "reconstructed_oof_path": None,
        "reconstructed_test_path": None,
        "exact_policy_reconstructible": False,
        "code_commit": "abc123",
        "environment_lock_hash": "env",
        "feature_schema_hash": "features",
        "fold_schema_version": "rolling_3fold_v3_frozen",
        "scorer_version": "portfolio-v1",
        "original_run_id": "gbdt_v93_public",
    }
    values.update(overrides)
    return ParentRequest(**values)


def test_exact_import_requires_signed_manifest_oof_test_and_lock(tmp_path: Path) -> None:
    package = exact_package(tmp_path / "package", omit="code_config_lock.json")

    with pytest.raises(ParentMaterializationError, match="exact package"):
        materialize_parent(request(exact_package_root=package))


def test_exact_import_verifies_every_hash(tmp_path: Path) -> None:
    package = exact_package(tmp_path / "package")
    with (package / "test_predictions.parquet").open("ab") as handle:
        handle.write(b"tamper")

    with pytest.raises(ParentMaterializationError, match="hash"):
        materialize_parent(request(exact_package_root=package))


def test_reconstruction_has_new_lineage_and_never_reuses_historical_run_id(
    tmp_path: Path,
) -> None:
    oof, test = write_prediction_files(tmp_path, keys())

    result = materialize_parent(
        request(
            reconstructed_oof_path=oof,
            reconstructed_test_path=test,
            exact_policy_reconstructible=True,
        )
    )

    assert result.lineage_type is ParentLineageType.RECONSTRUCTED_EXACT_POLICY
    assert result.policy.candidate_policy_id != "gbdt_v93_public"
    assert "reconstructed_exact_policy" in result.policy.candidate_policy_id
    assert result.policy.status is PolicyStatus.SEALED
    assert result.exact_anchor_delta_status == "UNAVAILABLE_EXACT_ANCHOR"


def test_inexact_reconstruction_is_explicit_approximation(tmp_path: Path) -> None:
    oof, test = write_prediction_files(tmp_path, keys())
    result = materialize_parent(
        request(reconstructed_oof_path=oof, reconstructed_test_path=test)
    )
    assert result.lineage_type is ParentLineageType.RECONSTRUCTED_APPROXIMATION


def test_parent_oof_must_cover_every_expected_key_without_fill(tmp_path: Path) -> None:
    incomplete = keys().iloc[[0]].copy()
    oof, test = write_prediction_files(tmp_path, incomplete)

    with pytest.raises(
        ParentMaterializationError,
        match="UNAVAILABLE_FOR_COMPARISON",
    ):
        materialize_parent(
            request(
                reconstructed_oof_path=oof,
                reconstructed_test_path=test,
            )
        )
