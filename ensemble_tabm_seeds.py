from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from features_gbdt_v2 import CAPACITY_KWH, TARGET_COLS


KEY_COLUMNS = ["target", "fold_id", "forecast_kst_dtm"]
REQUIRED_COLUMNS = [*KEY_COLUMNS, "actual", "prediction"]


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_seed_oof(path: Path, *, target: str) -> pd.DataFrame:
    frame = pd.read_csv(path)
    missing = set(REQUIRED_COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(f"seed OOF is missing columns: {sorted(missing)}")
    frame = frame.loc[:, REQUIRED_COLUMNS].copy()
    frame["forecast_kst_dtm"] = pd.to_datetime(
        frame["forecast_kst_dtm"], errors="raise"
    )
    if set(frame["target"]) != {target}:
        raise ValueError("seed OOF contains an unexpected target")
    if frame[KEY_COLUMNS].duplicated().any():
        raise ValueError("seed OOF contains duplicate keys")
    numeric = frame[["actual", "prediction"]].to_numpy(dtype=np.float64)
    if not np.isfinite(numeric).all():
        raise ValueError("seed OOF contains non-finite actual or prediction")
    capacity = float(CAPACITY_KWH[target])
    if ((frame["prediction"] < 0.0) | (frame["prediction"] > capacity)).any():
        raise ValueError("seed prediction is not capacity-clipped")
    return frame.sort_values(KEY_COLUMNS).reset_index(drop=True)


def average_seed_oof(frames: list[pd.DataFrame], *, target: str) -> pd.DataFrame:
    if target not in TARGET_COLS:
        raise ValueError(f"unknown target: {target}")
    if len(frames) < 2:
        raise ValueError("at least two seed OOF frames are required")
    reference = frames[0]
    predictions = []
    for index, frame in enumerate(frames):
        if not reference[KEY_COLUMNS].equals(frame[KEY_COLUMNS]):
            raise ValueError(f"seed OOF key mismatch at index {index}")
        if not np.allclose(reference["actual"], frame["actual"], rtol=0.0, atol=1e-8):
            raise ValueError(f"seed OOF actual mismatch at index {index}")
        predictions.append(frame["prediction"].to_numpy(dtype=np.float64))
    averaged = reference.copy()
    averaged["prediction"] = np.mean(np.stack(predictions, axis=0), axis=0)
    averaged["prediction_raw"] = averaged["prediction"]
    averaged["seed_count"] = len(frames)
    return averaged


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Average capacity-clipped TabM seed OOF predictions."
    )
    parser.add_argument("--seed-oof", type=Path, action="append", required=True)
    parser.add_argument("--target", choices=TARGET_COLS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    frames = [load_seed_oof(path, target=args.target) for path in args.seed_oof]
    averaged = average_seed_oof(frames, target=args.target)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    averaged.to_csv(args.output, index=False)
    manifest = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "target": args.target,
        "seed_count": len(frames),
        "aggregation_order": [
            "seed_prediction_capacity_clip",
            "arithmetic_seed_mean",
            "v3_delta",
            "symmetric_capacity_fraction_delta_clip",
            "blend_weight_multiplication",
            "final_capacity_clip",
        ],
        "input_sha256": {path.as_posix(): file_sha256(path) for path in args.seed_oof},
        "output_path": args.output.as_posix(),
        "output_sha256": file_sha256(args.output),
    }
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False))


if __name__ == "__main__":
    main()
