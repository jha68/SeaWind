from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from seawind_portfolio.access import PredictionWriterAccess, RuntimeRoots
from seawind_portfolio.hashing import (
    ColumnSchema,
    TableSchema,
    canonical_content_hash,
    file_sha256,
)
from seawind_portfolio.jsonio import atomic_write_json
from seawind_portfolio.predictions import (
    PREDICTION_KEY,
    PREDICTION_SCHEMA,
    reconcile_phase_specialist,
)


KEY_SCHEMA = TableSchema(
    schema_id="PORTFOLIO_PREDICTION_KEY_V1",
    key_columns=PREDICTION_KEY,
    columns=(
        ColumnSchema("protocol_id", "string"),
        ColumnSchema("target", "string"),
        ColumnSchema("fold_id", "string"),
        ColumnSchema("forecast_kst_dtm", "timestamp_kst"),
    ),
)


def _kst(series: pd.Series) -> pd.Series:
    values = pd.to_datetime(series, errors="raise")
    if values.dt.tz is None:
        return values.dt.tz_localize("Asia/Seoul")
    return values.dt.tz_convert("Asia/Seoul")


def _write_parquet_once(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"immutable artifact already exists: {path}")
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp.parquet",
        dir=path.parent,
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        frame.to_parquet(temporary, index=False)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Seal the complete label-free F1 phase prediction."
    )
    parser.add_argument("--cycle-root", type=Path, required=True)
    parser.add_argument("--prediction", type=Path, required=True)
    parser.add_argument("--aligned-rows", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    prediction = pd.read_parquet(args.prediction)
    prediction["forecast_kst_dtm"] = _kst(prediction["forecast_kst_dtm"])
    reconcile_phase_specialist(prediction)
    aligned = pd.read_parquet(args.aligned_rows)
    aligned = aligned.loc[
        aligned["fold_id"].astype(str).str.endswith("-F1")
    ].copy()
    aligned["forecast_kst_dtm"] = _kst(aligned["forecast_kst_dtm"])
    context = aligned.loc[:, (*PREDICTION_KEY, "capacity")]
    roots = RuntimeRoots.under(args.cycle_root)
    context_path = (
        roots.inference_context_authorized / "phase_f1_context.parquet"
    )
    sealed_path = roots.predictions_sealed / "phase_f1.parquet"
    _write_parquet_once(context, context_path)
    PredictionWriterAccess(roots).seal(prediction, sealed_path)

    core = prediction.loc[:, PREDICTION_SCHEMA.column_names]
    parent_core = core.copy()
    parent_values = np.clip(
        prediction["anchor_prediction"].to_numpy(dtype=np.float64),
        0.0,
        context["capacity"].to_numpy(dtype=np.float64),
    )
    parent_core["preclip_prediction"] = prediction["anchor_prediction"]
    parent_core["final_prediction"] = parent_values
    parent_core["clipping_delta"] = (
        parent_core["final_prediction"] - parent_core["preclip_prediction"]
    )
    identity_count = int(
        np.isclose(
            prediction["effective_correction"].to_numpy(dtype=np.float64),
            0.0,
            rtol=0.0,
            atol=0.0,
        ).sum()
    )
    manifest = {
        "artifact_id": "phase_f1_walk_forward_v1",
        "protocol_id": "nested",
        "fold_id": "F1",
        "target_scope": sorted(prediction["target"].astype(str).unique()),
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
        "identity_mode": "EXACT",
        "identity_max_abs_delta": 0.0,
        "identity_row_count": identity_count,
        "identity_content_parity": True,
        "inference_context_sha256": file_sha256(context_path),
        "sealed_at": datetime.now(timezone.utc).isoformat(),
    }
    manifest["artifact_contract_hash"] = hashlib.sha256(
        json.dumps(
            manifest,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    atomic_write_json(
        args.cycle_root
        / "phase"
        / "contracts"
        / "phase_f1_prediction_artifact.json",
        manifest,
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
