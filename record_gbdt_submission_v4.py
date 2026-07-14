from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from validation_gbdt_v3 import TARGET_COLS


FORMULA_TOLERANCE = 1e-7


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_submission_registry(registry: pd.DataFrame) -> None:
    if registry.empty:
        return
    required = {
        "submission_id",
        "run_id",
        "submission_sha256",
        "actual_total_score",
        "actual_one_minus_nmae",
        "actual_ficr",
    }
    missing = required - set(registry.columns)
    if missing:
        raise ValueError(f"Submission registry missing columns: {sorted(missing)}")
    if registry["run_id"].astype(str).duplicated().any():
        raise ValueError("Submission registry contains duplicate run_id")
    if registry["submission_sha256"].astype(str).duplicated().any():
        raise ValueError("Submission registry contains duplicate submission hash")
    scored = registry.dropna(subset=["actual_total_score", "actual_one_minus_nmae", "actual_ficr"])
    expected = 0.5 * scored["actual_one_minus_nmae"].astype(float) + 0.5 * scored["actual_ficr"].astype(float)
    if not np.allclose(scored["actual_total_score"].astype(float), expected, rtol=0.0, atol=FORMULA_TOLERANCE):
        raise ValueError("Submission registry violates official score formula")
    if "information_role" in registry:
        confirmatory = registry["information_role"].fillna("confirmatory").eq("confirmatory")
        invalid_target = ~registry["changed_target"].isin(TARGET_COLS)
        if (confirmatory & invalid_target).any():
            raise ValueError("Confirmatory submission must change exactly one target")


def append_submission_record(registry: pd.DataFrame, record: Mapping[str, Any]) -> pd.DataFrame:
    row = dict(record)
    row.setdefault("information_role", "confirmatory")
    if row.get("actual_total_score") is not None:
        expected = 0.5 * float(row["actual_one_minus_nmae"]) + 0.5 * float(row["actual_ficr"])
        if not np.isclose(float(row["actual_total_score"]), expected, rtol=0.0, atol=FORMULA_TOLERANCE):
            raise ValueError("Submission record violates official score formula")
    parent_score = row.get("parent_actual_total_score")
    actual_score = row.get("actual_total_score")
    row["actual_total_delta"] = (
        None if parent_score is None or actual_score is None else float(actual_score) - float(parent_score)
    )
    if not registry.empty and str(row["submission_sha256"]) in set(registry["submission_sha256"].astype(str)):
        raise ValueError("Submission registry contains duplicate submission hash")
    output = pd.concat([registry, pd.DataFrame([row])], ignore_index=True, sort=False)
    validate_submission_registry(output)
    return output


def write_registry(registry: pd.DataFrame, csv_path: Path, json_path: Path) -> None:
    validate_submission_registry(registry)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    registry.to_csv(csv_path, index=False, encoding="utf-8-sig")
    json_path.write_text(
        json.dumps(registry.where(pd.notna(registry), None).to_dict(orient="records"), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Append one record to the GBDT V4 submission registry.")
    parser.add_argument("--record-json", required=True)
    parser.add_argument("--csv", default="reports/submissions/gbdt_v4_submission_registry.csv")
    parser.add_argument("--json", default="reports/submissions/gbdt_v4_submission_registry.json")
    args = parser.parse_args()
    csv_path = Path(args.csv)
    registry = pd.read_csv(csv_path, encoding="utf-8-sig") if csv_path.exists() else pd.DataFrame()
    record = json.loads(Path(args.record_json).read_text(encoding="utf-8"))
    output = append_submission_record(registry, record)
    write_registry(output, csv_path, Path(args.json))


if __name__ == "__main__":
    main()
