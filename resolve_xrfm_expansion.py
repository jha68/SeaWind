from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import pandas as pd

from validation_gbdt_v3 import fold_masks, rolling_fold_definitions
from xrfm_v1_contract import file_sha256, mask_hash


EXPANSION_FOLDS = ("G3-F2", "G3-F3")


def resolve_expansion(
    *,
    runtime_path: Path,
    selection_path: Path,
    gate_path: Path,
    cache_dir: Path,
    output_path: Path,
) -> dict:
    runtime = json.loads(runtime_path.read_text(encoding="utf-8"))
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    gate = json.loads(gate_path.read_text(encoding="utf-8"))
    if runtime.get("runtime_finalized_before_score") is not True:
        raise ValueError("base runtime is not finalized")
    if gate.get("target") != "kpx_group_3" or gate.get("promotion_gate_pass") is not True:
        raise ValueError("G3-F1 did not pass the frozen expansion gate")
    selected = selection["selected_candidate_id"]
    score_days = int(runtime["resolved_windows"]["kpx_group_3:G3-F1"]["score_days"])
    labels = pd.read_parquet(cache_dir / "labels.parquet")
    labels["forecast_kst_dtm"] = pd.to_datetime(labels["forecast_kst_dtm"])
    resolved = {}
    for fold_id in EXPANSION_FOLDS:
        matching = [
            fold
            for fold in rolling_fold_definitions()
            if fold.target == "kpx_group_3" and fold.fold_id == fold_id
        ]
        if len(matching) != 1:
            raise ValueError(f"expected one fold definition for {fold_id}")
        outer_train, outer_score = fold_masks(labels, matching[0])
        outer_end = labels.loc[outer_train, "forecast_kst_dtm"].max() + pd.Timedelta(
            hours=1
        )
        tune_start = outer_end - pd.Timedelta(days=score_days)
        outer_train_fit = outer_train & labels["forecast_kst_dtm"].lt(tune_start)
        outer_tune = outer_train & labels["forecast_kst_dtm"].ge(tune_start)
        if min(outer_train_fit.sum(), outer_tune.sum(), outer_score.sum()) < 300:
            raise ValueError(f"insufficient expansion rows for {fold_id}")
        resolved[f"kpx_group_3:{fold_id}"] = {
            "score_days": score_days,
            "boundaries": {
                "outer_train_end_exclusive": str(outer_end),
                "outer_fit_train_end_exclusive": str(tune_start),
                "outer_fit_tune_start": str(tune_start),
                "outer_fit_tune_end_exclusive": str(outer_end),
            },
            "rows": {
                "outer_train_fit": int(outer_train_fit.sum()),
                "outer_tune": int(outer_tune.sum()),
                "outer_score": int(outer_score.sum()),
            },
            "key_hashes": {
                "outer_train_fit": mask_hash(labels, outer_train_fit),
                "outer_tune": mask_hash(labels, outer_tune),
                "outer_score": mask_hash(labels, outer_score),
            },
        }
    payload = {
        "schema_version": 1,
        "catalog_type": "xrfm_v1_g3_confirmation_expansion",
        "created_at_utc": datetime.now(timezone.utc).strftime(
            "%Y-%m-%d %H:%M:%S UTC"
        ),
        "base_runtime_catalog_sha256": file_sha256(runtime_path),
        "g3_f1_selection_sha256": file_sha256(selection_path),
        "g3_f1_gate_sha256": file_sha256(gate_path),
        "selected_candidate_id": selected,
        "selection_reopened": False,
        "resolved_windows": resolved,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Resolve gated G3 xRFM confirmation folds.")
    parser.add_argument("--runtime-catalog", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--gate-summary", type=Path, required=True)
    parser.add_argument("--feature-cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    print(
        json.dumps(
            resolve_expansion(
                runtime_path=args.runtime_catalog,
                selection_path=args.selection,
                gate_path=args.gate_summary,
                cache_dir=args.feature_cache,
                output_path=args.output,
            ),
            ensure_ascii=False,
        )
    )


__all__ = ["resolve_expansion"]
