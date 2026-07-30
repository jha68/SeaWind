from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from seawind_portfolio.hashing import file_sha256
from seawind_portfolio.jsonio import atomic_write_json, canonical_json_bytes


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare evaluator-restricted and trainer-authorized F1 labels."
    )
    parser.add_argument("--cycle-root", type=Path, required=True)
    parser.add_argument("--parent-oof", type=Path, required=True)
    parser.add_argument("--capacity-config", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    parent = pd.read_csv(
        args.parent_oof,
        usecols=["target", "fold_id", "forecast_kst_dtm", "actual"],
    )
    parent = parent.loc[
        parent["fold_id"].astype(str).str.endswith("-F1")
    ].copy()
    parent["forecast_kst_dtm"] = pd.to_datetime(
        parent["forecast_kst_dtm"], errors="raise"
    ).dt.tz_localize("Asia/Seoul")
    capacities = json.loads(
        args.capacity_config.read_text(encoding="utf-8")
    )["target_capacity"]
    capacity = parent["target"].map(capacities)
    if capacity.isna().any():
        raise ValueError("F1 label target is missing authorized capacity")
    keys = ["protocol_id", "target", "fold_id", "forecast_kst_dtm"]
    restricted = parent.loc[
        :, ["target", "fold_id", "forecast_kst_dtm", "actual"]
    ].copy()
    restricted.insert(0, "protocol_id", "nested")
    restricted["is_official"] = (
        restricted["actual"].to_numpy(dtype=float)
        >= 0.10 * capacity.to_numpy(dtype=float)
    )
    primary = restricted.loc[
        restricted["target"].eq("kpx_group_1"),
        [*keys, "actual", "is_official"],
    ].copy()
    primary["actual_cf"] = (
        primary["actual"].to_numpy(dtype=float)
        / capacity.loc[primary.index].to_numpy(dtype=float)
    )
    authorized = primary.loc[:, [*keys, "actual_cf", "is_official"]]
    restricted_path = (
        args.cycle_root
        / "evaluation_labels"
        / "restricted"
        / "residual_f1_labels.parquet"
    )
    authorized_path = (
        args.cycle_root
        / "training_labels"
        / "authorized"
        / "residual_f1.parquet"
    )
    restricted_path.parent.mkdir(parents=True, exist_ok=True)
    authorized_path.parent.mkdir(parents=True, exist_ok=True)
    restricted.to_parquet(restricted_path, index=False)
    authorized.to_parquet(authorized_path, index=False)
    unsigned = {
        "manifest_id": "CYCLE_002_RESIDUAL_F1_LABEL_ACCESS_V1",
        "training_stage_id": "F1",
        "granted_stage_ids": ["F1"],
        "authorized_label_sha256": file_sha256(authorized_path),
        "restricted_label_sha256": file_sha256(restricted_path),
        "config_sha256": file_sha256(args.config),
        "chronology_contract": "CURRENT_DAY_USES_STRICTLY_PRIOR_ROWS_ONLY",
    }
    manifest = {
        **unsigned,
        "signature_hash": hashlib.sha256(
            canonical_json_bytes(unsigned)
        ).hexdigest(),
    }
    manifest_path = (
        args.cycle_root
        / "training_labels"
        / "authorized"
        / "residual_f1_label_access_manifest.json"
    )
    atomic_write_json(manifest_path, manifest)
    print(
        json.dumps(
            {
                "restricted_rows": len(restricted),
                "authorized_primary_rows": len(authorized),
                "manifest": str(manifest_path),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
