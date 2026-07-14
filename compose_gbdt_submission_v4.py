from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from validation_gbdt_v3 import CAPACITY_KWH, TARGET_COLS


SUBMISSION_KEYS = ["forecast_id", "forecast_kst_dtm"]
OOF_KEYS = ["target", "fold_id", "forecast_kst_dtm"]


def _validate_weights(frames: dict[str, pd.DataFrame], weights: dict[str, float]) -> tuple[str, ...]:
    if set(frames) != set(weights) or not frames:
        raise ValueError("Blend frames and weights must have the same non-empty names")
    names = tuple(sorted(frames))
    values = np.asarray([weights[name] for name in names], dtype=float)
    if not np.isfinite(values).all() or (values < 0).any() or not np.isclose(values.sum(), 1.0):
        raise ValueError("Blend weights must be finite, non-negative, and sum to one")
    return names


def _normalize_submission(frame: pd.DataFrame, label: str) -> pd.DataFrame:
    required = [*SUBMISSION_KEYS, *TARGET_COLS]
    missing = set(required) - set(frame.columns)
    if missing:
        raise ValueError(f"{label}: submission missing columns {sorted(missing)}")
    result = frame.loc[:, required].copy()
    result["forecast_kst_dtm"] = pd.to_datetime(result["forecast_kst_dtm"])
    if result.duplicated(SUBMISSION_KEYS).any():
        raise ValueError(f"{label}: duplicate submission keys")
    values = result[TARGET_COLS].apply(pd.to_numeric, errors="coerce")
    if not np.isfinite(values.to_numpy(dtype=float)).all():
        raise ValueError(f"{label}: submission predictions must be finite")
    for target in TARGET_COLS:
        if (values[target] < 0).any() or (values[target] > CAPACITY_KWH[target]).any():
            raise ValueError(f"{label}: {target} prediction exceeds capacity bounds")
    result[TARGET_COLS] = values
    return result


def compose_submission_target(parent: pd.DataFrame, source: pd.DataFrame, target: str) -> pd.DataFrame:
    if target not in TARGET_COLS:
        raise ValueError(f"Unknown target: {target}")
    parent_normalized = _normalize_submission(parent, "parent")
    source_normalized = _normalize_submission(source, "source")
    if not parent_normalized[SUBMISSION_KEYS].equals(source_normalized[SUBMISSION_KEYS]):
        raise ValueError("Parent and source submission keys do not align")
    composed = parent_normalized.copy()
    composed[target] = source_normalized[target].to_numpy(dtype=float)
    composed["forecast_kst_dtm"] = parent["forecast_kst_dtm"].to_numpy()
    return composed


def blend_submission_target(
    frames: dict[str, pd.DataFrame],
    weights: dict[str, float],
    target: str,
) -> pd.Series:
    if target not in TARGET_COLS:
        raise ValueError(f"Unknown target: {target}")
    names = _validate_weights(frames, weights)
    normalized = {name: _normalize_submission(frames[name], name) for name in names}
    reference = normalized[names[0]]
    for name in names[1:]:
        if not normalized[name][SUBMISSION_KEYS].equals(reference[SUBMISSION_KEYS]):
            raise ValueError("Blend submission keys do not align")
    values = sum(
        normalized[name][target].to_numpy(dtype=float) * float(weights[name])
        for name in names
    )
    return pd.Series(np.clip(values, 0.0, CAPACITY_KWH[target]), name=target)


def _normalize_oof(frame: pd.DataFrame, label: str) -> pd.DataFrame:
    required = [*OOF_KEYS, "actual", "prediction"]
    missing = set(required) - set(frame.columns)
    if missing:
        raise ValueError(f"{label}: OOF missing columns {sorted(missing)}")
    result = frame.copy()
    result["target"] = result["target"].astype(str)
    result["fold_id"] = result["fold_id"].astype(str)
    result["forecast_kst_dtm"] = pd.to_datetime(result["forecast_kst_dtm"])
    if result.duplicated(OOF_KEYS).any():
        raise ValueError(f"{label}: duplicate OOF keys")
    if not np.isfinite(result[["actual", "prediction"]].to_numpy(dtype=float)).all():
        raise ValueError(f"{label}: OOF actual/prediction must be finite")
    return result.sort_values(OOF_KEYS).reset_index(drop=True)


def compose_oof_target(parent: pd.DataFrame, source: pd.DataFrame, target: str) -> pd.DataFrame:
    if target not in TARGET_COLS:
        raise ValueError(f"Unknown target: {target}")
    parent_normalized = _normalize_oof(parent, "parent")
    source_normalized = _normalize_oof(source, "source")
    parent_part = parent_normalized[parent_normalized["target"].eq(target)].reset_index(drop=True)
    source_part = source_normalized[source_normalized["target"].eq(target)].reset_index(drop=True)
    if not parent_part[OOF_KEYS].equals(source_part[OOF_KEYS]):
        raise ValueError("Parent and source OOF keys do not align for selected target")
    if not np.allclose(
        parent_part["actual"].to_numpy(dtype=float),
        source_part["actual"].to_numpy(dtype=float),
        rtol=0.0,
        atol=1e-9,
    ):
        raise ValueError("Parent and source OOF actual values do not align")
    composed = parent_normalized.copy()
    selected = composed["target"].eq(target)
    composed.loc[selected, "prediction"] = source_part["prediction"].to_numpy(dtype=float)
    return composed


def blend_oof_target(
    frames: dict[str, pd.DataFrame],
    weights: dict[str, float],
    target: str,
) -> pd.DataFrame:
    if target not in TARGET_COLS:
        raise ValueError(f"Unknown target: {target}")
    names = _validate_weights(frames, weights)
    normalized = {
        name: _normalize_oof(frames[name], name).loc[lambda frame: frame["target"].eq(target)].reset_index(drop=True)
        for name in names
    }
    reference = normalized[names[0]].copy()
    for name in names[1:]:
        if not normalized[name][OOF_KEYS].equals(reference[OOF_KEYS]):
            raise ValueError("Blend OOF keys do not align")
        if not np.allclose(
            normalized[name]["actual"].to_numpy(dtype=float),
            reference["actual"].to_numpy(dtype=float),
            rtol=0.0,
            atol=1e-9,
        ):
            raise ValueError("Blend OOF actual values do not align")
    values = sum(
        normalized[name]["prediction"].to_numpy(dtype=float) * float(weights[name])
        for name in names
    )
    reference["prediction"] = np.clip(values, 0.0, CAPACITY_KWH[target])
    return reference


def main() -> None:
    parser = argparse.ArgumentParser(description="Compose one target from a source submission onto a parent.")
    parser.add_argument("--parent", required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--target", required=True, choices=TARGET_COLS)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    parent = pd.read_csv(args.parent, encoding="utf-8-sig")
    source = pd.read_csv(args.source, encoding="utf-8-sig")
    output = compose_submission_target(parent, source, args.target)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(output_path, index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
