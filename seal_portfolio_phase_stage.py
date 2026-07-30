from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from seawind_portfolio.access import PredictionWriterAccess, RuntimeRoots
from seawind_portfolio.hashing import canonical_content_hash, file_sha256
from seawind_portfolio.jsonio import atomic_write_json
from seawind_portfolio.predictions import (
    PREDICTION_KEY,
    PREDICTION_SCHEMA,
    reconcile_phase_specialist,
)
from seal_portfolio_phase_f1 import KEY_SCHEMA, _kst, _write_parquet_once


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Seal a complete F2/F3 phase prediction without metrics."
    )
    parser.add_argument("--cycle-root", type=Path, required=True)
    parser.add_argument("--stage", choices=("F2", "F3"), required=True)
    parser.add_argument("--prediction", type=Path, required=True)
    parser.add_argument("--aligned-rows", type=Path, required=True)
    parser.add_argument("--selection-contract", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    stage = args.stage.upper()
    selection = json.loads(
        args.selection_contract.read_text(encoding="utf-8")
    )
    prediction = pd.read_parquet(args.prediction)
    prediction["forecast_kst_dtm"] = _kst(prediction["forecast_kst_dtm"])
    reconcile_phase_specialist(prediction)
    aligned = pd.read_parquet(args.aligned_rows)
    aligned = aligned.loc[
        aligned["fold_id"].astype(str).str.endswith(f"-{stage}")
    ].copy()
    aligned["forecast_kst_dtm"] = _kst(aligned["forecast_kst_dtm"])
    context = aligned.loc[:, (*PREDICTION_KEY, "capacity")]
    roots = RuntimeRoots.under(args.cycle_root)
    slug = stage.lower()
    context_path = (
        roots.inference_context_authorized / f"phase_{slug}_context.parquet"
    )
    sealed_path = roots.predictions_sealed / f"phase_{slug}.parquet"
    _write_parquet_once(context, context_path)
    PredictionWriterAccess(roots).seal(prediction, sealed_path)
    core = prediction.loc[:, PREDICTION_SCHEMA.column_names]
    parent_core = core.copy()
    parent_core["preclip_prediction"] = prediction["anchor_prediction"]
    parent_core["final_prediction"] = np.clip(
        prediction["anchor_prediction"].to_numpy(dtype=np.float64),
        0.0,
        context["capacity"].to_numpy(dtype=np.float64),
    )
    parent_core["clipping_delta"] = (
        parent_core["final_prediction"] - parent_core["preclip_prediction"]
    )
    manifest = {
        "artifact_id": f"phase_{slug}_{selection['frozen_policy_hash'][:12]}",
        "candidate_policy_id": selection["candidate_policy_id"],
        "frozen_policy_hash": selection["frozen_policy_hash"],
        "protocol_id": "nested",
        "fold_id": stage,
        "correction_target_scope": selection["target_scope"],
        "seed_or_aggregate": "NONE",
        "row_key_hash": canonical_content_hash(
            prediction.loc[:, PREDICTION_KEY],
            KEY_SCHEMA,
        ),
        "canonical_content_hash": canonical_content_hash(
            core,
            PREDICTION_SCHEMA,
        ),
        "file_sha256": file_sha256(sealed_path),
        "parent_prediction_hash": canonical_content_hash(
            parent_core,
            PREDICTION_SCHEMA,
        ),
        "inference_context_sha256": file_sha256(context_path),
        "contains_labels": False,
        "metrics_released": False,
        "sealed": True,
    }
    atomic_write_json(
        args.cycle_root
        / "phase"
        / "contracts"
        / f"{slug}_sealed_artifact.json",
        manifest,
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
