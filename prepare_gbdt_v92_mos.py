from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import lightgbm
import numpy as np
import pandas as pd

from features_gbdt_v92 import materialize_shared_v92_inputs
from gbdt_v91_g1_mos_audit import (
    build_g1_mos_matrix,
    load_g1_mos_audit_contract,
)
from gbdt_v92 import V92Contract, canonical_sha256, file_sha256, load_v92_contract
from mos_gbdt_v9 import MOS_COLUMNS, augment_with_mos, load_mos_artifact
from validation_gbdt_v3 import rolling_fold_definitions


TARGET = "kpx_group_1"
FORECAST_TIME_COLUMN = "forecast_kst_dtm"
STORE_VERSION = "gbdt_v92_mos_feature_store_v1"


@dataclass(frozen=True)
class MOSFeatureStore:
    fold_id: str
    frame_path: Path
    row_hash: str
    schema_hash: str
    missing_flag_hash: str
    lineage_hash: str
    environment_fingerprint: str


def operational_days(timestamps: pd.Series) -> pd.Series:
    values = pd.to_datetime(timestamps, errors="raise")
    normalized = values.dt.normalize()
    return normalized.where(values.dt.hour.ne(0), normalized - pd.Timedelta(days=1))


def _frame_hashes(frame: pd.DataFrame, lineage: Mapping[str, Any]) -> dict[str, str]:
    expected = [FORECAST_TIME_COLUMN, "operational_day", *MOS_COLUMNS]
    if list(frame.columns) != expected:
        raise ValueError("V9.2 MOS frame column order mismatch")
    if frame[FORECAST_TIME_COLUMN].duplicated().any():
        raise ValueError("V9.2 MOS frame contains duplicate timestamps")
    timestamps = pd.to_datetime(frame[FORECAST_TIME_COLUMN], errors="raise")
    if not pd.to_datetime(frame["operational_day"], errors="raise").eq(
        operational_days(timestamps)
    ).all():
        raise ValueError("V9.2 MOS operational-day mapping mismatch")
    for column in MOS_COLUMNS:
        values = pd.to_numeric(frame[column], errors="raise")
        if column.endswith("_missing"):
            if not values.isin([0.0, 1.0]).all():
                raise ValueError("V9.2 MOS missing flag must be binary")
        else:
            missing = frame[column.replace("_pred", "_missing")].eq(1.0)
            if not frame[column].isna().eq(missing).all():
                raise ValueError("V9.2 MOS prediction/missing flag mismatch")
    key_rows = timestamps.dt.strftime("%Y-%m-%dT%H:%M:%S").tolist()
    schema = {"columns": expected, "dtypes": frame.dtypes.astype(str).tolist()}
    missing_rows = frame.loc[:, [column for column in MOS_COLUMNS if column.endswith("_missing")]].to_numpy(dtype=float).tolist()
    prediction_rows = []
    for row in frame.loc[:, list(MOS_COLUMNS)].itertuples(index=False, name=None):
        prediction_rows.append([None if pd.isna(value) else float(value) for value in row])
    return {
        "row_hash": canonical_sha256({"rows": key_rows}),
        "schema_hash": canonical_sha256(schema),
        "missing_flag_hash": canonical_sha256({"rows": missing_rows}),
        "prediction_value_hash": canonical_sha256({"rows": prediction_rows}),
        "lineage_hash": canonical_sha256(dict(lineage)),
    }


def _find_fold(fold_id: str):
    matches = [
        fold for fold in rolling_fold_definitions()
        if fold.target == TARGET and fold.fold_id == f"G12-{fold_id}"
    ]
    if len(matches) != 1:
        raise ValueError(f"missing frozen V9.2 fold: {fold_id}")
    return matches[0]


def _load_v91_artifacts(checkout_root: Path, consumer_fold: str, contract: Any) -> dict[str, Any]:
    root = checkout_root / "reports/artifacts/gbdt_v91_g1_mos_fold_audit/mos_artifacts" / consumer_fold
    assignments = contract.source_map[consumer_fold]
    artifacts: dict[str, Any] = {}
    for target, assignment in assignments.items():
        if assignment.mode == "missing":
            continue
        directory = root / target
        if not directory.is_dir():
            raise FileNotFoundError(f"missing V9.1 MOS cache artifact: {directory}")
        artifact = load_mos_artifact(directory)
        if artifact.target != target or artifact.outer_fold.fold_id != assignment.fold_id:
            raise ValueError("V9.1 MOS cache source-map mismatch")
        artifacts[target] = artifact
    return artifacts


def _discover_v9_f3_artifacts(data_root: Path) -> tuple[dict[str, Any], Path]:
    roots = sorted(
        path for path in (data_root / ".worktrees").glob(
            "*/reports/artifacts/gbdt_v9_c6_mos/mos_artifacts"
        ) if path.is_dir()
    )
    valid: list[tuple[dict[str, Any], Path]] = []
    for root in roots:
        directories = {
            "kpx_group_1": root / "G12-F3/kpx_group_1",
            "kpx_group_2": root / "G12-F3/kpx_group_2",
            "kpx_group_3": root / "G3-F3/kpx_group_3",
        }
        if not all(path.is_dir() for path in directories.values()):
            continue
        try:
            artifacts = {target: load_mos_artifact(path) for target, path in directories.items()}
        except (OSError, ValueError):
            continue
        parents = {
            json.loads(artifact.source_binding_json).get("parent_candidate_id")
            for artifact in artifacts.values()
        }
        if parents == {"C5"}:
            valid.append((artifacts, root))
    if not valid:
        raise FileNotFoundError("signed V9 C6 F3 MOS lineage is unavailable")
    identities = {
        tuple(artifacts[target].artifact_sha256 for target in sorted(artifacts))
        for artifacts, _ in valid
    }
    if len(identities) != 1:
        raise ValueError("conflicting signed V9 C6 F3 MOS lineages found")
    return valid[0]


def _environment_fingerprint() -> str:
    payload = {
        "python": platform.python_version(),
        "lightgbm": lightgbm.__version__,
        "thread_env": {
            key: os.environ.get(key)
            for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
        },
    }
    return canonical_sha256(payload)


def _materialize_frames(checkout_root: Path, data_root: Path) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    shared = materialize_shared_v92_inputs(str(data_root.resolve()))
    parent_bundle = shared.v9_c5
    audit_contract_path = checkout_root / "configs/gbdt_v91_g1_mos_audit_contract.json"
    audit_contract = load_g1_mos_audit_contract(audit_contract_path)
    frames: dict[str, pd.DataFrame] = {}
    lineage: dict[str, Any] = {
        "source_map": {},
        "mos_columns": list(MOS_COLUMNS),
        "mode": "CACHE_REUSE",
    }
    keys = parent_bundle.base.train_df.loc[:, [FORECAST_TIME_COLUMN]].copy(deep=True)
    keys[FORECAST_TIME_COLUMN] = pd.to_datetime(keys[FORECAST_TIME_COLUMN], errors="raise")
    for fold_id in ("F1", "F2"):
        consumer_fold = f"G12-{fold_id}"
        artifacts = _load_v91_artifacts(checkout_root, consumer_fold, audit_contract)
        matrix = build_g1_mos_matrix(
            parent_bundle,
            artifacts,
            _find_fold(fold_id),
            audit_contract,
        )
        frame = keys.copy(deep=True)
        frame["operational_day"] = operational_days(frame[FORECAST_TIME_COLUMN])
        for column in MOS_COLUMNS:
            frame[column] = matrix[column].to_numpy()
        frames[fold_id] = frame
        lineage["source_map"][fold_id] = {
            target: {
                "mode": assignment.mode,
                "fold_id": assignment.fold_id,
                "artifact_sha256": artifacts[target].artifact_sha256 if target in artifacts else None,
            }
            for target, assignment in audit_contract.source_map[consumer_fold].items()
        }

    f3_artifacts, f3_root = _discover_v9_f3_artifacts(data_root)
    import train_gbdt_v9 as trainer

    mos_contract = trainer.load_v9_mos_contract(data_root / "configs/gbdt_v9_mos_contract.json")
    augmented = augment_with_mos(parent_bundle, f3_artifacts, mos_contract)
    frame = keys.copy(deep=True)
    frame["operational_day"] = operational_days(frame[FORECAST_TIME_COLUMN])
    for column in MOS_COLUMNS:
        frame[column] = augmented.x_train[TARGET][column].to_numpy()
    frames["F3"] = frame
    lineage["source_map"]["F3"] = {
        target: {
            "mode": "signed_v9_c6",
            "fold_id": artifact.outer_fold.fold_id,
            "artifact_sha256": artifact.artifact_sha256,
        }
        for target, artifact in f3_artifacts.items()
    }
    lineage["signed_v9_f3_root"] = str(f3_root)
    return frames, lineage


def _load_existing(store_root: Path) -> Mapping[str, MOSFeatureStore]:
    manifest_path = store_root / "manifest.json"
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    if type(payload) is not dict or payload.get("version") != STORE_VERSION or payload.get("config_sha256") != canonical_sha256(payload):
        raise ValueError("V9.2 MOS store manifest integrity failed")
    stores: dict[str, MOSFeatureStore] = {}
    for fold_id in ("F1", "F2", "F3"):
        row = payload["folds"][fold_id]
        path = store_root / row["frame"]
        if file_sha256(path) != row["file_sha256"]:
            raise ValueError("V9.2 MOS store file hash mismatch")
        frame = pd.read_parquet(path)
        hashes = _frame_hashes(frame, payload["lineage"])
        if any(hashes[key] != row[key] for key in hashes):
            raise ValueError("V9.2 MOS store content hash mismatch")
        stores[fold_id] = MOSFeatureStore(
            fold_id=fold_id,
            frame_path=path,
            row_hash=row["row_hash"],
            schema_hash=row["schema_hash"],
            missing_flag_hash=row["missing_flag_hash"],
            lineage_hash=row["lineage_hash"],
            environment_fingerprint=payload["environment_fingerprint"],
        )
    return stores


def resolve_or_build_g1_mos_store(
    root: Path,
    contract: V92Contract,
    *,
    data_root: Path = Path("/config/workspace/SeaWind"),
) -> Mapping[str, MOSFeatureStore]:
    checkout = Path(root).resolve()
    data = Path(data_root).resolve()
    if not isinstance(contract, V92Contract) or contract.mos_rebuild_fit_budget != 20:
        raise ValueError("V9.2 MOS store requires the frozen contract")
    store_root = checkout / "reports/artifacts/gbdt_v92_mos_feature_store"
    if store_root.exists():
        return _load_existing(store_root)

    frames, lineage = _materialize_frames(checkout, data)
    staging = Path(tempfile.mkdtemp(prefix=".gbdt_v92_mos_feature_store.", dir=store_root.parent))
    environment = _environment_fingerprint()
    try:
        fold_records: dict[str, Any] = {}
        structural: dict[str, tuple[str, str, str, str]] = {}
        for fold_id, frame in frames.items():
            hashes = _frame_hashes(frame, lineage)
            path = staging / f"{fold_id}.parquet"
            frame.to_parquet(path, index=False)
            fold_records[fold_id] = {
                "frame": path.name,
                "file_sha256": file_sha256(path),
                **hashes,
            }
            structural[fold_id] = (
                hashes["row_hash"], hashes["schema_hash"],
                hashes["missing_flag_hash"], hashes["lineage_hash"],
            )
        if len({value[0] for value in structural.values()}) != 1 or len({value[1] for value in structural.values()}) != 1:
            raise ValueError("V9.2 MOS fold stores lack exact row/schema identity")
        manifest: dict[str, Any] = {
            "version": STORE_VERSION,
            "mode": "CACHE_REUSE",
            "new_mos_fits": 0,
            "cached_mos_fits": 32,
            "contract_sha256": contract.config_sha256,
            "environment_fingerprint": environment,
            "lineage": lineage,
            "folds": fold_records,
        }
        manifest["config_sha256"] = canonical_sha256(manifest)
        (staging / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
            encoding="utf-8",
        )
        store_root.parent.mkdir(parents=True, exist_ok=True)
        os.replace(staging, store_root)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return _load_existing(store_root)


def write_mos_audit(root: Path, stores: Mapping[str, MOSFeatureStore]) -> dict[str, Any]:
    checkout = Path(root).resolve()
    store_root = checkout / "reports/artifacts/gbdt_v92_mos_feature_store"
    manifest = json.loads((store_root / "manifest.json").read_text(encoding="utf-8"))
    result: dict[str, Any] = {
        "version": "gbdt_v92_mos_feature_store_audit_v1",
        "status": "PASS",
        "mode": manifest["mode"],
        "new_mos_fits": manifest["new_mos_fits"],
        "structural_identity": "PASS",
        "cat_xgb_shared_store": True,
        "source_map": manifest["lineage"]["source_map"],
        "folds": {
            fold_id: {
                **asdict(store),
                "frame_path": str(store.frame_path.relative_to(checkout)),
            }
            for fold_id, store in stores.items()
        },
    }
    result["config_sha256"] = canonical_sha256(result)
    output = checkout / "reports/analysis_runs/gbdt_v92_mos_feature_store_audit.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Resolve or build the shared V9.2 G1 MOS store")
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--data-root", type=Path, default=Path("/config/workspace/SeaWind"))
    args = parser.parse_args(argv)
    contract = load_v92_contract(args.root / "configs/gbdt_v92_contract.json")
    stores = resolve_or_build_g1_mos_store(args.root, contract, data_root=args.data_root)
    result = write_mos_audit(args.root, stores)
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "MOSFeatureStore", "operational_days", "resolve_or_build_g1_mos_store",
    "write_mos_audit",
]
