from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from seawind_portfolio.hashing import file_sha256
from seawind_portfolio.jsonio import atomic_write_json
from seawind_portfolio.residual_contract import load_residual_adapter_config
from seawind_portfolio.residual_state import build_residual_state


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build label-free Cycle 2 residual adapter state."
    )
    parser.add_argument("--cycle-root", type=Path, required=True)
    parser.add_argument("--parent-oof", type=Path, required=True)
    parser.add_argument("--semantic-source", type=Path, required=True)
    parser.add_argument("--capacity-config", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_residual_adapter_config(args.config)
    parent = pd.read_csv(
        args.parent_oof,
        usecols=[
            "target",
            "fold_id",
            "forecast_kst_dtm",
            "prediction",
        ],
    )
    semantic = pd.read_parquet(args.semantic_source)
    if "split" in semantic.columns:
        semantic = semantic.loc[semantic["split"].eq("train")].drop(
            columns="split"
        )
    capacities = json.loads(
        args.capacity_config.read_text(encoding="utf-8")
    )["target_capacity"]
    context = parent.loc[
        :, ["target", "fold_id", "forecast_kst_dtm"]
    ].copy()
    context.insert(0, "protocol_id", "nested")
    context["capacity"] = context["target"].map(capacities)
    if context["capacity"].isna().any():
        raise ValueError("capacity contract does not cover residual state")
    state = build_residual_state(
        parent,
        context,
        semantic,
        config,
        protocol_id="nested",
    )
    state_root = args.cycle_root / "residual" / "state"
    state_root.mkdir(parents=True, exist_ok=True)
    context_root = args.cycle_root / "inference_context" / "authorized"
    context_root.mkdir(parents=True, exist_ok=True)
    state_path = state_root / "nested_residual_state.parquet"
    context_path = context_root / "residual_nested_context.parquet"
    state.to_parquet(state_path, index=False)
    context["forecast_kst_dtm"] = pd.to_datetime(
        context["forecast_kst_dtm"], errors="raise"
    ).dt.tz_localize("Asia/Seoul")
    context.to_parquet(context_path, index=False)
    manifest = {
        "lineage_id": config.lineage_id,
        "schema_version": config.input_schema_version,
        "contains_labels": False,
        "row_count": int(len(state)),
        "target_rows": {
            str(target): int(count)
            for target, count in state["target"].value_counts().sort_index().items()
        },
        "feature_order": list(config.feature_order),
        "input_hashes": {
            "parent_oof": file_sha256(args.parent_oof),
            "semantic_source": file_sha256(args.semantic_source),
            "capacity_config": file_sha256(args.capacity_config),
            "config": file_sha256(args.config),
        },
        "state_file_sha256": file_sha256(state_path),
        "context_file_sha256": file_sha256(context_path),
        "sealed": True,
    }
    atomic_write_json(state_root / "nested_residual_state_manifest.json", manifest)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
