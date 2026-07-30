from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from seawind_portfolio.g3_contract import load_g3_adapter_config
from seawind_portfolio.hashing import file_sha256
from seawind_portfolio.jsonio import atomic_write_json
from seawind_portfolio.semantic_source import (
    assemble_semantic_source,
    build_semantic_registry,
    load_group_metadata,
    required_raw_columns,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build the label-free 65-input semantic G3 source."
    )
    parser.add_argument("--cycle-root", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--allowlist", type=Path, required=True)
    parser.add_argument("--capacity-config", type=Path, required=True)
    return parser.parse_args()


def _read_weather(path: Path, source_model: str) -> pd.DataFrame:
    return pd.read_csv(
        path,
        encoding="utf-8-sig",
        usecols=list(required_raw_columns(source_model)),
    )


def main() -> None:
    args = parse_args()
    config = load_g3_adapter_config(args.config)
    registry = build_semantic_registry(args.allowlist)
    capacity_payload = json.loads(
        args.capacity_config.read_text(encoding="utf-8")
    )
    group_metadata = load_group_metadata(
        args.data_root / "info.xlsx",
        capacity_payload["target_capacity"],
    )
    train_gfs_path = args.data_root / "train" / "gfs_train.csv"
    train_ldaps_path = args.data_root / "train" / "ldaps_train.csv"
    test_gfs_path = args.data_root / "test" / "gfs_test.csv"
    test_ldaps_path = args.data_root / "test" / "ldaps_test.csv"
    train, train_manifest = assemble_semantic_source(
        _read_weather(train_gfs_path, "GFS"),
        _read_weather(train_ldaps_path, "LDAPS"),
        group_metadata,
        config,
    )
    test, test_manifest = assemble_semantic_source(
        _read_weather(test_gfs_path, "GFS"),
        _read_weather(test_ldaps_path, "LDAPS"),
        group_metadata,
        config,
    )
    for source in ("gfs_geometry_hash", "ldaps_geometry_hash"):
        if train_manifest[source] != test_manifest[source]:
            raise ValueError(f"train/test {source} parity failed")
    train.insert(0, "split", "train")
    test.insert(0, "split", "test")
    source = pd.concat([train, test], ignore_index=True)
    root = args.cycle_root / "g3" / "source"
    root.mkdir(parents=True, exist_ok=True)
    source_path = root / "semantic_source_65.parquet"
    source.to_parquet(source_path, index=False)
    registry_path = root / "semantic_registry.json"
    atomic_write_json(
        registry_path,
        {
            "schema_version": config.input_schema_version,
            "features": [
                asdict(registry[key])
                for key in registry
            ],
        },
    )
    manifest = {
        "lineage_id": config.lineage_id,
        "schema_version": config.input_schema_version,
        "row_count": int(len(source)),
        "train_row_count": int(len(train)),
        "test_row_count": int(len(test)),
        "feature_count": config.source_input_dimension,
        "feature_order": train_manifest["feature_order"],
        "train_manifest": train_manifest,
        "test_manifest": test_manifest,
        "input_hashes": {
            "train_gfs": file_sha256(train_gfs_path),
            "train_ldaps": file_sha256(train_ldaps_path),
            "test_gfs": file_sha256(test_gfs_path),
            "test_ldaps": file_sha256(test_ldaps_path),
            "info": file_sha256(args.data_root / "info.xlsx"),
            "config": file_sha256(args.config),
            "allowlist": file_sha256(args.allowlist),
        },
        "source_file_sha256": file_sha256(source_path),
        "registry_sha256": file_sha256(registry_path),
        "contains_labels": False,
        "sealed": True,
    }
    atomic_write_json(root / "semantic_source_manifest.json", manifest)
    print(
        json.dumps(
            {
                "row_count": manifest["row_count"],
                "feature_count": manifest["feature_count"],
                "schema_version": manifest["schema_version"],
                "source_file_sha256": manifest["source_file_sha256"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
