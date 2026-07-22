from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from validation_gbdt_v3 import fold_masks, rolling_fold_definitions
from xrfm_v1_contract import file_sha256, mask_hash, resolve_windows


PILOT_FOLDS = (("kpx_group_1", "G12-F1"), ("kpx_group_3", "G3-F1"))


def resolve_and_bind_windows(
    semantic_path: Path, runtime_path: Path, cache_dir: Path
) -> dict:
    semantic = json.loads(semantic_path.read_text(encoding="utf-8"))
    runtime = json.loads(runtime_path.read_text(encoding="utf-8"))
    if runtime["semantic_catalog_sha256"] != file_sha256(semantic_path):
        raise ValueError("runtime catalog is bound to a different semantic catalog")
    if runtime.get("score_observed_before_resolution") is not False:
        raise ValueError("runtime catalog cannot be changed after a score was observed")
    labels = pd.read_parquet(cache_dir / "labels.parquet")
    labels["forecast_kst_dtm"] = pd.to_datetime(labels["forecast_kst_dtm"])
    resolved = {}
    for target, fold_id in PILOT_FOLDS:
        folds = [
            fold
            for fold in rolling_fold_definitions()
            if fold.target == target and fold.fold_id == fold_id
        ]
        if len(folds) != 1:
            raise ValueError(f"expected one fold for {target}/{fold_id}")
        outer_train, outer_valid = fold_masks(labels, folds[0])
        full = pd.read_parquet(cache_dir / f"{target}__spatial_full.parquet")
        windows = resolve_windows(
            labels,
            full,
            outer_train,
            outer_valid,
            target=target,
            selection_contract=semantic["selection_contract"],
        )
        resolved[f"{target}:{fold_id}"] = {
            "score_days": windows.score_days,
            "boundaries": windows.boundaries,
            "coverage": windows.coverage,
            "key_hashes": {
                name: mask_hash(labels, getattr(windows, name))
                for name in (
                    "w1_train",
                    "w1_tune",
                    "w1_score",
                    "w2_train",
                    "w2_tune",
                    "w2_score",
                    "outer_train_fit",
                    "outer_tune",
                    "outer_score",
                )
            },
        }
    runtime["resolved_windows"] = resolved
    runtime["feature_cache_manifest_path"] = str(cache_dir / "manifest.json")
    runtime["feature_cache_manifest_sha256"] = file_sha256(
        cache_dir / "manifest.json"
    )
    runtime_path.write_text(
        json.dumps(runtime, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    return runtime


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Bind frozen xRFM time windows.")
    parser.add_argument("--semantic-catalog", type=Path, required=True)
    parser.add_argument("--runtime-catalog", type=Path, required=True)
    parser.add_argument("--feature-cache", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print(
        json.dumps(
            resolve_and_bind_windows(
                args.semantic_catalog, args.runtime_catalog, args.feature_cache
            ),
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()


__all__ = ["PILOT_FOLDS", "resolve_and_bind_windows"]
