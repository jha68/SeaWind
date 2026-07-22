from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from features_gbdt_v2 import CAPACITY_KWH
from validation_gbdt_v2 import official_group_metrics


EXACT_IDENTITY_KEYS = (
    "checkpoint_sha256",
    "wheel_sha256",
    "config_sha256",
    "feature_name_order_sha256",
    "train_key_sha256",
    "validation_key_sha256",
    "fold_timestamp_sha256",
    "oof_key_fingerprint",
)
PREDICTION_COLUMNS = ("prediction_mean", "prediction_median")
KEY_COLUMNS = ("target", "fold_id", "forecast_kst_dtm")


def _load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"expected JSON object: {path}")
    return payload


def compare_repeated_runs(
    reference_oof: pd.DataFrame,
    candidate_oof: pd.DataFrame,
    reference_reproducibility: dict[str, Any],
    candidate_reproducibility: dict[str, Any],
) -> dict[str, Any]:
    reference_exact = reference_reproducibility.get("exact_identity")
    candidate_exact = candidate_reproducibility.get("exact_identity")
    tolerances = reference_reproducibility.get("numeric_tolerances")
    if not isinstance(reference_exact, dict) or not isinstance(candidate_exact, dict):
        raise ValueError("reproducibility evidence lacks exact identity")
    if not isinstance(tolerances, dict):
        raise ValueError("reference reproducibility evidence lacks tolerances")
    exact_checks = {
        key: reference_exact.get(key) == candidate_exact.get(key)
        for key in EXACT_IDENTITY_KEYS
    }
    reference_sources = reference_reproducibility.get("source_file_sha256")
    candidate_sources = candidate_reproducibility.get("source_file_sha256")
    source_file_match = bool(
        isinstance(reference_sources, dict)
        and isinstance(candidate_sources, dict)
        and reference_sources == candidate_sources
    )
    for frame, label in (
        (reference_oof, "reference"),
        (candidate_oof, "candidate"),
    ):
        missing = set((*KEY_COLUMNS, "actual", *PREDICTION_COLUMNS)).difference(
            frame.columns
        )
        if missing:
            raise ValueError(f"{label} OOF lacks columns: {sorted(missing)}")
    reference = reference_oof.copy()
    candidate = candidate_oof.copy()
    for frame in (reference, candidate):
        frame["forecast_kst_dtm"] = pd.to_datetime(frame["forecast_kst_dtm"])
    merged = reference.merge(
        candidate,
        on=list(KEY_COLUMNS),
        how="outer",
        suffixes=("_reference", "_candidate"),
        indicator=True,
        validate="one_to_one",
    )
    key_match = bool(merged["_merge"].eq("both").all())
    actual_match = bool(
        key_match
        and np.array_equal(
            merged["actual_reference"].to_numpy(),
            merged["actual_candidate"].to_numpy(),
        )
    )
    if not key_match or not actual_match:
        return {
            "status": "FAIL",
            "passed": False,
            "exact_identity": exact_checks,
            "source_file_match": source_file_match,
            "key_match": key_match,
            "actual_match": actual_match,
            "numeric_checks": {},
        }
    target_values = set(reference["target"])
    if len(target_values) != 1:
        raise ValueError("reference OOF must contain one target")
    target = next(iter(target_values))
    capacity = float(CAPACITY_KWH[target])
    numeric_checks: dict[str, Any] = {}
    for column in PREDICTION_COLUMNS:
        reference_prediction = merged[f"{column}_reference"].to_numpy(
            dtype=np.float64
        )
        candidate_prediction = merged[f"{column}_candidate"].to_numpy(
            dtype=np.float64
        )
        difference = np.abs(candidate_prediction - reference_prediction)
        max_abs_capacity = float(difference.max() / capacity)
        mean_abs_capacity = float(difference.mean() / capacity)
        reference_score = official_group_metrics(
            target,
            merged["actual_reference"].to_numpy(dtype=np.float64),
            reference_prediction,
        )["official_score"]
        candidate_score = official_group_metrics(
            target,
            merged["actual_candidate"].to_numpy(dtype=np.float64),
            candidate_prediction,
        )["official_score"]
        score_difference = float(abs(candidate_score - reference_score))
        numeric_checks[column] = {
            "max_abs_diff_capacity": max_abs_capacity,
            "max_abs_diff_capacity_tolerance": float(
                tolerances["max_abs_diff_capacity"]
            ),
            "mean_abs_diff_capacity": mean_abs_capacity,
            "mean_abs_diff_capacity_tolerance": float(
                tolerances["mean_abs_diff_capacity"]
            ),
            "official_score_abs_diff": score_difference,
            "official_score_abs_diff_tolerance": float(
                tolerances["official_score_abs_diff"]
            ),
            "passed": bool(
                max_abs_capacity <= float(tolerances["max_abs_diff_capacity"])
                and mean_abs_capacity
                <= float(tolerances["mean_abs_diff_capacity"])
                and score_difference
                <= float(tolerances["official_score_abs_diff"])
            ),
        }
    passed = bool(
        all(exact_checks.values())
        and source_file_match
        and key_match
        and actual_match
        and all(check["passed"] for check in numeric_checks.values())
    )
    return {
        "status": "PASS" if passed else "FAIL",
        "passed": passed,
        "exact_identity": exact_checks,
        "source_file_match": source_file_match,
        "key_match": key_match,
        "actual_match": actual_match,
        "numeric_checks": numeric_checks,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare two same-machine TabICL repeat runs."
    )
    parser.add_argument("--reference-oof", type=Path, required=True)
    parser.add_argument("--candidate-oof", type=Path, required=True)
    parser.add_argument("--reference-reproducibility", type=Path, required=True)
    parser.add_argument("--candidate-reproducibility", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = compare_repeated_runs(
        pd.read_csv(args.reference_oof),
        pd.read_csv(args.candidate_oof),
        _load_json(args.reference_reproducibility),
        _load_json(args.candidate_reproducibility),
    )
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    print(json.dumps(result, ensure_ascii=False), flush=True)
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()


__all__ = ["EXACT_IDENTITY_KEYS", "compare_repeated_runs"]
