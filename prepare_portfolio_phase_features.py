from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from seawind_portfolio.hashing import file_sha256
from seawind_portfolio.jsonio import atomic_write_json, canonical_json_bytes
from seawind_portfolio.phase_features import (
    PHASE_FEATURE_COLUMNS,
    build_complete_profiles,
    build_phase_day_features,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build label-free GEFS phase day features."
    )
    parser.add_argument("--cycle-root", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--aligned-rows", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    phase_root = args.cycle_root / "phase"
    aligned = args.aligned_rows or (
        phase_root / "contracts" / "aligned_phase_rows.parquet"
    )
    if not aligned.is_file():
        raise FileNotFoundError(
            "aligned GEFS/parent rows are required; deterministic GFS fallback "
            "is forbidden"
        )
    profiles, diagnostics = build_complete_profiles(pd.read_parquet(aligned))
    features = build_phase_day_features(profiles)
    feature_root = phase_root / "features"
    diagnostic_root = phase_root / "diagnostics"
    contract_root = phase_root / "contracts"
    for root in (feature_root, diagnostic_root, contract_root):
        root.mkdir(parents=True, exist_ok=True)
    profiles.to_parquet(
        feature_root / "phase_complete_profiles.parquet",
        index=False,
    )
    features.to_parquet(feature_root / "phase_day_features.parquet", index=False)
    diagnostics.to_parquet(
        diagnostic_root / "profile_completeness.parquet", index=False
    )
    schema_hash = hashlib.sha256(
        canonical_json_bytes(PHASE_FEATURE_COLUMNS)
    ).hexdigest()
    atomic_write_json(
        contract_root / "phase_feature_manifest.json",
        {
            "feature_count": len(PHASE_FEATURE_COLUMNS),
            "feature_schema_hash": schema_hash,
            "aligned_rows_file_sha256": file_sha256(aligned),
            "contains_labels": False,
            "operational_day_schema_version": "KST_0100_TO_NEXT_0000_V1",
        },
    )
    print(
        json.dumps(
            {
                "complete_profiles": len(profiles),
                "diagnostic_days": len(diagnostics),
                "feature_schema_hash": schema_hash,
            }
        )
    )


if __name__ == "__main__":
    main()
