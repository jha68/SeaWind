from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from gbdt_v91 import (
    ArtifactIdentity,
    V91Contract,
    load_artifact_manifest,
    load_v91_contract,
)


_KEYS = ("fold_id", "target", "forecast_kst_dtm")
_PREDICTION_COLUMNS = {
    "target",
    "fold_id",
    "forecast_kst_dtm",
    "actual",
    "prediction",
    "capacity",
}
_PORTFOLIO_COLUMNS = {
    "target",
    "fold_id",
    "forecast_kst_dtm",
    "actual",
    "capacity",
    "anchor_prediction",
    "lgb_spatial_l1_mixed_a225_b025_v3_prediction",
    "candidate_lgb_prediction",
    "lgb_slot_weight",
    "prediction",
    "candidate_policy",
    "candidate_lineage_sha256",
    "prediction_source_candidate_id",
}


class ArtifactIntegrityError(ValueError):
    pass


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _has_symlink_component(path: Path, root: Path) -> bool:
    absolute = path.absolute()
    root_absolute = root.absolute()
    try:
        relative = absolute.relative_to(root_absolute)
    except ValueError:
        return True
    current = root_absolute
    if current.is_symlink():
        return True
    for part in relative.parts:
        current = current / part
        if current.is_symlink():
            return True
    return False


def _artifact_matches(
    identity: ArtifactIdentity, roots: Sequence[Path]
) -> list[tuple[int, Path, str]]:
    matches: dict[Path, tuple[int, Path, str]] = {}
    for root_index, raw_root in enumerate(roots):
        root = Path(raw_root).absolute()
        for pattern in identity.allowed_relative_patterns:
            if Path(pattern).is_absolute() or ".." in Path(pattern).parts:
                raise ArtifactIntegrityError("artifact pattern is not repository-relative")
            for candidate in root.glob(pattern):
                path = candidate.absolute()
                if path.name != identity.expected_basename:
                    continue
                if _has_symlink_component(path, root):
                    raise ArtifactIntegrityError("artifact path contains a symbolic link")
                if not path.is_file():
                    continue
                matches[path] = (root_index, path, _file_sha256(path))
    return sorted(matches.values(), key=lambda item: (item[0], str(item[1])))


def resolve_content_addressed_artifact(
    identity: ArtifactIdentity, roots: Sequence[Path]
) -> Path:
    matches = _artifact_matches(identity, roots)
    if not matches:
        raise ArtifactIntegrityError(f"missing artifact: {identity.logical_role}")
    hashes = {sha256 for _, _, sha256 in matches}
    if len(hashes) != 1:
        raise ArtifactIntegrityError(
            f"ambiguous artifact candidates for {identity.logical_role}"
        )
    only_hash = next(iter(hashes))
    if only_hash != identity.expected_sha256:
        raise ArtifactIntegrityError(
            f"SHA256 mismatch for artifact: {identity.logical_role}"
        )
    return matches[0][1]


def audit_prediction_partition(
    path: Path, identity: ArtifactIdentity
) -> dict[str, Any]:
    try:
        frame = pd.read_parquet(path)
    except Exception as error:
        raise ArtifactIntegrityError("invalid prediction parquet") from error
    missing = sorted(_PREDICTION_COLUMNS - set(frame.columns))
    if missing:
        raise ArtifactIntegrityError(f"prediction columns are missing: {missing}")
    if len(frame) != identity.expected_row_count:
        raise ArtifactIntegrityError("prediction row count mismatch")
    normalized = frame.loc[:, sorted(_PREDICTION_COLUMNS)].copy()
    normalized["forecast_kst_dtm"] = pd.to_datetime(
        normalized["forecast_kst_dtm"], errors="raise"
    )
    if normalized.loc[:, list(_KEYS)].duplicated().any():
        raise ArtifactIntegrityError("prediction partition contains duplicate keys")
    if set(normalized["target"].astype(str)) != {identity.target}:
        raise ArtifactIntegrityError("prediction target does not match manifest")
    if set(normalized["fold_id"].astype(str)) != {identity.partition_id}:
        raise ArtifactIntegrityError("prediction fold does not match manifest")
    numeric = normalized.loc[:, ["actual", "prediction", "capacity"]].to_numpy(
        dtype=float
    )
    if not np.isfinite(numeric).all():
        raise ArtifactIntegrityError("prediction partition contains non-finite values")
    if (normalized["capacity"].to_numpy(dtype=float) <= 0.0).any():
        raise ArtifactIntegrityError("prediction capacity must be positive")
    return {
        "row_count": int(len(normalized)),
        "target": identity.target,
        "fold_id": identity.fold_id,
        "partition_id": identity.partition_id,
        "first_timestamp": normalized["forecast_kst_dtm"].min().isoformat(),
        "last_timestamp": normalized["forecast_kst_dtm"].max().isoformat(),
    }


def audit_c5_c6_coverage(
    manifest: Mapping[str, ArtifactIdentity]
) -> dict[str, Any]:
    c5 = [item for item in manifest.values() if item.source == "C5"]
    c6 = [item for item in manifest.values() if item.source == "C6"]
    c5_scopes = {(item.fold_id, item.target) for item in c5}
    c6_scopes = {(item.fold_id, item.target) for item in c6}
    expected_c5 = {
        (fold, target)
        for fold in ("F1", "F2", "F3")
        for target in ("kpx_group_1", "kpx_group_2", "kpx_group_3")
    }
    expected_c6 = {
        ("F3", target)
        for target in ("kpx_group_1", "kpx_group_2", "kpx_group_3")
    }
    if c5_scopes != expected_c5 or c6_scopes != expected_c6:
        raise ArtifactIntegrityError("C5/C6 manifest coverage is not exact")
    return {
        "c5_partitions": sorted({item.fold_id for item in c5}),
        "c6_partitions": sorted({item.fold_id for item in c6}),
        "c5_target_partition_count": len(c5_scopes),
        "c6_target_partition_count": len(c6_scopes),
        "c6_f1_f2_metric_allowed": False,
    }


def _canonical_key_hash(frame: pd.DataFrame) -> str:
    ordered = frame.loc[:, list(_KEYS)].copy()
    ordered["forecast_kst_dtm"] = pd.to_datetime(
        ordered["forecast_kst_dtm"], errors="raise"
    )
    ordered.sort_values(list(_KEYS), inplace=True, kind="mergesort")
    hashed = pd.util.hash_pandas_object(
        ordered.reset_index(drop=True), index=False, categorize=True
    ).to_numpy(dtype=np.uint64)
    return hashlib.sha256(hashed.tobytes()).hexdigest()


def _read_portfolio(path: Path, contract: V91Contract) -> pd.DataFrame:
    frame = pd.read_parquet(path)
    missing = sorted(_PORTFOLIO_COLUMNS - set(frame.columns))
    if missing:
        raise ArtifactIntegrityError(f"portfolio columns are missing: {missing}")
    if len(frame) != int(contract.row_universe["expected_row_count"]):
        raise ArtifactIntegrityError("portfolio row count mismatch")
    result = frame.copy()
    result["forecast_kst_dtm"] = pd.to_datetime(
        result["forecast_kst_dtm"], errors="raise"
    )
    if result.loc[:, list(_KEYS)].duplicated().any():
        raise ArtifactIntegrityError("portfolio contains duplicate canonical keys")
    numeric_columns = [
        "actual",
        "capacity",
        "anchor_prediction",
        "lgb_spatial_l1_mixed_a225_b025_v3_prediction",
        "candidate_lgb_prediction",
        "lgb_slot_weight",
        "prediction",
    ]
    numeric = result.loc[:, numeric_columns].to_numpy(dtype=float)
    if not np.isfinite(numeric).all() or (result["capacity"] <= 0).any():
        raise ArtifactIntegrityError("portfolio numeric integrity failed")
    stages = result["fold_id"].astype(str).str.extract(r"-(F[123])$", expand=False)
    if stages.isna().any():
        raise ArtifactIntegrityError("portfolio contains invalid fold IDs")
    expected_prefix = result["target"].map(
        {"kpx_group_1": "G12", "kpx_group_2": "G12", "kpx_group_3": "G3"}
    )
    if expected_prefix.isna().any() or not result["fold_id"].astype(str).eq(
        expected_prefix + "-" + stages
    ).all():
        raise ArtifactIntegrityError("portfolio target/fold roles differ")
    policies = set(result["candidate_policy"].astype(str))
    if policies != {"C6_F3_WITH_MATCHED_PARENT_F1_F2"}:
        raise ArtifactIntegrityError("portfolio candidate policy mismatch")
    lineages = set(result["candidate_lineage_sha256"].astype(str))
    if lineages != {contract.source_hashes["c6_candidate_lineage"]}:
        raise ArtifactIntegrityError("portfolio C6 lineage mismatch")
    expected_source = stages.map({"F1": "C5", "F2": "C5", "F3": "C6"})
    if not result["prediction_source_candidate_id"].astype(str).eq(expected_source).all():
        raise ArtifactIntegrityError("portfolio prequential source chronology mismatch")
    return result


def _assert_partition_matches_portfolio(
    frame: pd.DataFrame, identity: ArtifactIdentity, portfolio: pd.DataFrame
) -> None:
    scoped = portfolio.loc[
        portfolio["target"].eq(identity.target)
        & portfolio["fold_id"].eq(identity.partition_id),
        [*_KEYS, "actual", "capacity", "candidate_lgb_prediction"],
    ].copy()
    candidate = frame.loc[:, [*_KEYS, "actual", "capacity", "prediction"]].copy()
    for part in (scoped, candidate):
        part["forecast_kst_dtm"] = pd.to_datetime(
            part["forecast_kst_dtm"], errors="raise"
        )
        part.sort_values(list(_KEYS), inplace=True, kind="mergesort")
        part.reset_index(drop=True, inplace=True)
    if not candidate.loc[:, list(_KEYS)].equals(scoped.loc[:, list(_KEYS)]):
        raise ArtifactIntegrityError("prediction keys do not match portfolio")
    if not np.array_equal(
        candidate[["actual", "capacity"]].to_numpy(dtype=float),
        scoped[["actual", "capacity"]].to_numpy(dtype=float),
    ):
        raise ArtifactIntegrityError("prediction labels do not match portfolio")
    is_active_prequential_source = (
        identity.source == "C6" and identity.fold_id == "F3"
    ) or (identity.source == "C5" and identity.fold_id in {"F1", "F2"})
    if is_active_prequential_source and not np.array_equal(
        candidate["prediction"].to_numpy(dtype=float),
        scoped["candidate_lgb_prediction"].to_numpy(dtype=float),
    ):
        raise ArtifactIntegrityError("active LGB source differs from portfolio")


def _load_json_from_roots(relative: str, roots: Sequence[Path]) -> dict[str, Any]:
    matches = [Path(root).absolute() / relative for root in roots]
    existing = [path for path in matches if path.is_file()]
    if not existing:
        raise ArtifactIntegrityError(f"missing source identity file: {relative}")
    payloads = [json.loads(path.read_text(encoding="utf-8")) for path in existing]
    first = payloads[0]
    if any(payload != first for payload in payloads[1:]):
        raise ArtifactIntegrityError(f"ambiguous source identity file: {relative}")
    return first


def run_v91_integrity_audit(
    *, root: Path, contract_path: Path, manifest_path: Path
) -> dict[str, Any]:
    contract = load_v91_contract(contract_path)
    manifest = load_artifact_manifest(manifest_path, contract)
    coverage = audit_c5_c6_coverage(manifest)
    root = Path(root).absolute()
    roots = [root, root / ".worktrees/gbdt-v7-sdd"]

    resolved: dict[str, Path] = {}
    match_details: dict[str, Any] = {}
    for role, identity in manifest.items():
        matches = _artifact_matches(identity, roots)
        path = resolve_content_addressed_artifact(identity, roots)
        resolved[role] = path
        match_details[role] = {
            "selected_path": str(path),
            "all_matches": [str(item[1]) for item in matches],
            "sha256": identity.expected_sha256,
            "row_count": identity.expected_row_count,
        }

    portfolio = _read_portfolio(resolved["portfolio_rows"], contract)
    partition_audits: dict[str, Any] = {}
    for role, identity in manifest.items():
        if identity.source not in {"C5", "C6"}:
            continue
        partition_audits[role] = audit_prediction_partition(resolved[role], identity)
        _assert_partition_matches_portfolio(
            pd.read_parquet(resolved[role]), identity, portfolio
        )

    v9_contract = _load_json_from_roots("configs/gbdt_v9_contract.json", roots)
    c5_manifest = _load_json_from_roots(
        "reports/analysis_runs/gbdt_v9_standalone_diagnostics/manifest.json", roots
    )
    if v9_contract.get("config_sha256") != contract.source_hashes[
        "v9_portfolio_contract"
    ]:
        raise ArtifactIntegrityError("V9 portfolio contract identity mismatch")
    if c5_manifest.get("config_sha256") != contract.source_hashes[
        "c5_diagnostic_manifest"
    ]:
        raise ArtifactIntegrityError("C5 diagnostic manifest identity mismatch")

    official = portfolio["actual"] >= 0.10 * portfolio["capacity"]
    official_rows = portfolio.loc[official]
    row_universe = {
        "name": contract.row_universe["name"],
        "all_row_count": int(len(portfolio)),
        "official_row_count": int(official.sum()),
        "nonofficial_row_count": int((~official).sum()),
        "all_key_hash": _canonical_key_hash(portfolio),
        "official_key_hash": _canonical_key_hash(official_rows),
    }
    return {
        "version": "gbdt_v91_integrity_audit_v1",
        "integrity_state": "PASS",
        "contract_sha256": contract.config_sha256,
        "manifest_sha256": json.loads(
            Path(manifest_path).read_text(encoding="utf-8")
        )["config_sha256"],
        "zero_fit": True,
        "roots": [str(item) for item in roots],
        "coverage": coverage,
        "row_universe": row_universe,
        "source_identity": {
            "v9_portfolio_contract": v9_contract["config_sha256"],
            "c5_diagnostic_manifest": c5_manifest["config_sha256"],
            "c6_candidate_lineage": next(
                iter(set(portfolio["candidate_lineage_sha256"].astype(str)))
            ),
            "candidate_policy": next(
                iter(set(portfolio["candidate_policy"].astype(str)))
            ),
        },
        "artifacts": match_details,
        "partitions": partition_audits,
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit frozen V9 evidence for V9.1")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    result = run_v91_integrity_audit(
        root=args.root,
        contract_path=args.contract,
        manifest_path=args.manifest,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
