from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd
import pytest

from audit_gbdt_v91 import (
    ArtifactIntegrityError,
    audit_c5_c6_coverage,
    audit_prediction_partition,
    resolve_content_addressed_artifact,
    run_v91_integrity_audit,
)
from gbdt_v91 import ArtifactIdentity, load_artifact_manifest, load_v91_contract


ROOT = Path(__file__).resolve().parents[1]
MAIN_ROOT = ROOT.parents[1]
CONTRACT_PATH = ROOT / "configs/gbdt_v91_contract.json"
MANIFEST_PATH = ROOT / "configs/gbdt_v91_artifact_manifest.json"


def _identity(path: Path, sha256: str, rows: int = 1) -> ArtifactIdentity:
    return ArtifactIdentity(
        logical_role="fixture",
        source="C5",
        fold_id="F1",
        partition_id="G12-F1",
        target="kpx_group_1",
        expected_sha256=sha256,
        expected_row_count=rows,
        expected_basename=path.name,
        allowed_relative_patterns=(str(path),),
    )


def _write_bytes(path: Path, payload: bytes) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return hashlib.sha256(payload).hexdigest()


def test_resolver_selects_one_exact_content_match(tmp_path: Path) -> None:
    relative = Path("data/prediction.parquet")
    sha256 = _write_bytes(tmp_path / relative, b"expected")

    resolved = resolve_content_addressed_artifact(
        _identity(relative, sha256), [tmp_path]
    )

    assert resolved == (tmp_path / relative).absolute()


def test_resolver_prefers_first_root_for_identical_copies(tmp_path: Path) -> None:
    relative = Path("data/prediction.parquet")
    roots = [tmp_path / "canonical", tmp_path / "secondary"]
    sha256 = _write_bytes(roots[0] / relative, b"same")
    _write_bytes(roots[1] / relative, b"same")

    resolved = resolve_content_addressed_artifact(_identity(relative, sha256), roots)

    assert resolved == (roots[0] / relative).absolute()


def test_resolver_blocks_conflicting_role_candidates(tmp_path: Path) -> None:
    relative = Path("data/prediction.parquet")
    roots = [tmp_path / "canonical", tmp_path / "secondary"]
    sha256 = _write_bytes(roots[0] / relative, b"expected")
    _write_bytes(roots[1] / relative, b"conflict")

    with pytest.raises(ArtifactIntegrityError, match="ambiguous"):
        resolve_content_addressed_artifact(_identity(relative, sha256), roots)


def test_resolver_blocks_missing_and_symlinked_artifacts(tmp_path: Path) -> None:
    relative = Path("data/prediction.parquet")
    identity = _identity(relative, "0" * 64)
    with pytest.raises(ArtifactIntegrityError, match="missing"):
        resolve_content_addressed_artifact(identity, [tmp_path])

    target = tmp_path / "target.parquet"
    sha256 = _write_bytes(target, b"expected")
    link = tmp_path / relative
    link.parent.mkdir(parents=True)
    link.symlink_to(target)
    with pytest.raises(ArtifactIntegrityError, match="symbolic"):
        resolve_content_addressed_artifact(_identity(relative, sha256), [tmp_path])


def test_prediction_partition_rejects_duplicate_or_wrong_scope(tmp_path: Path) -> None:
    path = tmp_path / "prediction.parquet"
    frame = pd.DataFrame(
        {
            "target": ["kpx_group_1", "kpx_group_1"],
            "fold_id": ["G12-F1", "G12-F1"],
            "forecast_kst_dtm": pd.to_datetime(["2023-01-01", "2023-01-01"]),
            "actual": [1000.0, 1000.0],
            "prediction": [900.0, 900.0],
            "capacity": [21600.0, 21600.0],
        }
    )
    frame.to_parquet(path, index=False)
    identity = _identity(Path(path.name), hashlib.sha256(path.read_bytes()).hexdigest(), 2)

    with pytest.raises(ArtifactIntegrityError, match="duplicate"):
        audit_prediction_partition(path, identity)

    frame.loc[1, "forecast_kst_dtm"] = pd.Timestamp("2023-01-01 01:00")
    frame.loc[:, "target"] = "kpx_group_2"
    frame.to_parquet(path, index=False)
    with pytest.raises(ArtifactIntegrityError, match="target"):
        audit_prediction_partition(path, identity)


def test_manifest_coverage_is_exact() -> None:
    contract = load_v91_contract(CONTRACT_PATH)
    manifest = load_artifact_manifest(MANIFEST_PATH, contract)

    coverage = audit_c5_c6_coverage(manifest)

    assert coverage["c5_partitions"] == ["F1", "F2", "F3"]
    assert coverage["c6_partitions"] == ["F3"]
    assert coverage["c6_f1_f2_metric_allowed"] is False
    assert coverage["c5_target_partition_count"] == 9
    assert coverage["c6_target_partition_count"] == 3


def test_real_frozen_v9_integrity_audit_passes() -> None:
    result = run_v91_integrity_audit(
        root=MAIN_ROOT,
        contract_path=CONTRACT_PATH,
        manifest_path=MANIFEST_PATH,
    )

    assert result["integrity_state"] == "PASS"
    assert result["row_universe"]["all_row_count"] == 48_265
    assert result["row_universe"]["official_row_count"] > 0
    assert result["row_universe"]["nonofficial_row_count"] > 0
    assert len(result["row_universe"]["official_key_hash"]) == 64
    assert result["coverage"]["c5_partitions"] == ["F1", "F2", "F3"]
    assert result["coverage"]["c6_partitions"] == ["F3"]
    assert result["source_identity"]["candidate_policy"] == (
        "C6_F3_WITH_MATCHED_PARENT_F1_F2"
    )
