from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from features_gbdt_v2 import CAPACITY_KWH, TARGET_COLS


TARGET = "kpx_group_1"
BLEND_WEIGHT = 0.30
CORRECTION_CAP_FRACTION = 0.08


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def bounded_g1_prediction(
    anchor: np.ndarray,
    tabm_prediction: np.ndarray,
    *,
    capacity: float = CAPACITY_KWH[TARGET],
) -> np.ndarray:
    anchor = np.asarray(anchor, dtype=np.float64)
    tabm_prediction = np.asarray(tabm_prediction, dtype=np.float64)
    if anchor.shape != tabm_prediction.shape:
        raise ValueError("anchor and TabM prediction shapes differ")
    if not np.isfinite(anchor).all() or not np.isfinite(tabm_prediction).all():
        raise ValueError("anchor or TabM prediction contains non-finite values")
    tabm_clipped = np.clip(tabm_prediction, 0.0, capacity)
    delta_bounded = np.clip(
        tabm_clipped - anchor,
        -CORRECTION_CAP_FRACTION * capacity,
        CORRECTION_CAP_FRACTION * capacity,
    )
    return np.clip(anchor + BLEND_WEIGHT * delta_bounded, 0.0, capacity)


def _read_submission_frame(path: Path, label: str) -> pd.DataFrame:
    frame = pd.read_csv(path)
    expected = ["forecast_id", "forecast_kst_dtm", *TARGET_COLS]
    if list(frame.columns) != expected:
        raise ValueError(f"{label} columns differ from submission schema")
    if frame["forecast_id"].duplicated().any():
        raise ValueError(f"{label} forecast_id contains duplicates")
    return frame


def build_submission(
    *,
    sample_path: Path,
    anchor_path: Path,
    tabm_path: Path,
    output_path: Path,
    manifest_path: Path,
) -> dict[str, Any]:
    sample = _read_submission_frame(sample_path, "sample")
    anchor = _read_submission_frame(anchor_path, "anchor")
    tabm = pd.read_csv(tabm_path)
    expected_tabm = [
        "forecast_id",
        "forecast_kst_dtm",
        "target",
        "prediction_raw",
        "prediction",
    ]
    if list(tabm.columns) != expected_tabm:
        raise ValueError("TabM prediction columns differ from frozen schema")
    if len(sample) != len(anchor) or len(sample) != len(tabm):
        raise ValueError("sample, anchor, and TabM row counts differ")
    for label, frame in (("anchor", anchor), ("TabM", tabm)):
        if not frame["forecast_id"].equals(sample["forecast_id"]):
            raise ValueError(f"{label} forecast_id order differs from sample")
        if not pd.to_datetime(frame["forecast_kst_dtm"]).equals(
            pd.to_datetime(sample["forecast_kst_dtm"])
        ):
            raise ValueError(f"{label} timestamp order differs from sample")
    if not tabm["target"].eq(TARGET).all():
        raise ValueError(f"TabM prediction target must be {TARGET}")

    result = anchor.copy()
    result[TARGET] = bounded_g1_prediction(
        anchor[TARGET].to_numpy(dtype=np.float64),
        tabm["prediction"].to_numpy(dtype=np.float64),
    )
    for target in TARGET_COLS:
        values = result[target].to_numpy(dtype=np.float64)
        if not np.isfinite(values).all():
            raise ValueError(f"submission target {target} contains non-finite values")
        if (values < 0.0).any() or (values > CAPACITY_KWH[target]).any():
            raise ValueError(f"submission target {target} is outside capacity bounds")
    for target in ("kpx_group_2", "kpx_group_3"):
        if not np.array_equal(result[target].to_numpy(), anchor[target].to_numpy()):
            raise ValueError(f"{target} must be bit-identical to the V3 anchor")
    if not result[["forecast_id", "forecast_kst_dtm"]].equals(
        sample[["forecast_id", "forecast_kst_dtm"]]
    ):
        raise ValueError("submission keys differ from sample")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    anchor_text = pd.read_csv(
        anchor_path,
        dtype=str,
        keep_default_na=False,
        encoding="utf-8-sig",
    )
    if list(anchor_text.columns) != list(anchor.columns):
        raise ValueError("text-preserving anchor read changed the schema")
    result_text = anchor_text.copy()
    result_text[TARGET] = [repr(float(value)) for value in result[TARGET]]
    result_text.to_csv(output_path, index=False, encoding="utf-8-sig")
    persisted = _read_submission_frame(output_path, "persisted candidate")
    for target in ("kpx_group_2", "kpx_group_3"):
        if not np.array_equal(
            persisted[target].to_numpy(), anchor[target].to_numpy()
        ):
            raise ValueError(
                f"persisted {target} must be bit-identical to the V3 anchor"
            )
    anchor_g1 = anchor[TARGET].to_numpy(dtype=np.float64)
    candidate_g1 = result[TARGET].to_numpy(dtype=np.float64)
    movement = candidate_g1 - anchor_g1
    manifest = {
        "run_id": "gbdt_v3_tabm_g1_bounded_l030_c008_s42",
        "status": "SUBMISSION_READY_SCORE_PENDING",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "submission_path": str(output_path),
        "submission_sha256": file_sha256(output_path),
        "anchor_path": str(anchor_path),
        "anchor_sha256": file_sha256(anchor_path),
        "tabm_prediction_path": str(tabm_path),
        "tabm_prediction_sha256": file_sha256(tabm_path),
        "row_count": len(result),
        "policy": {
            "target_scope": [TARGET],
            "anchor": "gbdt_weighted_ensemble_v3",
            "blend_weight": BLEND_WEIGHT,
            "correction_cap_fraction": CORRECTION_CAP_FRACTION,
            "formula": "clip(V3 + 0.30 * clip(TabM - V3, -0.08C, +0.08C), 0, C)",
            "unchanged_targets": ["kpx_group_2", "kpx_group_3"],
        },
        "test_diagnostics": {
            "g1_changed_rows": int(np.count_nonzero(movement)),
            "g1_mean_delta_kwh": float(movement.mean()),
            "g1_mean_abs_delta_kwh": float(np.abs(movement).mean()),
            "g1_max_abs_delta_kwh": float(np.abs(movement).max()),
            "g1_volume_delta_fraction": float(
                candidate_g1.sum() / anchor_g1.sum() - 1.0
            ),
            "g1_prediction_correlation": float(
                np.corrcoef(anchor_g1, candidate_g1)[0, 1]
            ),
        },
        "validation_evidence": {
            "robust_delta_vs_v3": 0.0038511567,
            "positive_folds": "3/3",
            "minimum_fold_delta": 0.000875416,
            "pooled_score_delta_vs_v3": 0.002919915,
            "pooled_mae_delta_kwh": -16.844,
        },
        "actual_score": None,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compose the G1-only bounded TabM candidate over the GBDT V3 anchor."
    )
    parser.add_argument(
        "--sample", type=Path, default=Path("open/sample_submission.csv")
    )
    parser.add_argument(
        "--anchor",
        type=Path,
        default=Path("open/gbdt_weighted_ensemble_v3_submit.csv"),
    )
    parser.add_argument("--tabm-predictions", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("open/gbdt_v3_tabm_g1_bounded_l030_c008_s42_submit.csv"),
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path(
            "reports/submissions/gbdt_v3_tabm_g1_bounded_l030_c008_s42.json"
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = build_submission(
        sample_path=args.sample,
        anchor_path=args.anchor,
        tabm_path=args.tabm_predictions,
        output_path=args.output,
        manifest_path=args.manifest,
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
