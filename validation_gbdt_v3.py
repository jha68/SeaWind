from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import Any

import pandas as pd

from validation_gbdt_v2 import CAPACITY_KWH, TARGET_COLS, official_group_metrics


FOLD_SCHEMA_VERSION = "rolling_3fold_v3_frozen"


@dataclass(frozen=True)
class FoldDefinition:
    fold_id: str
    target: str
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    valid_start: pd.Timestamp
    valid_end: pd.Timestamp


def ts(value: str) -> pd.Timestamp:
    return pd.Timestamp(value)


def rolling_fold_definitions() -> list[FoldDefinition]:
    folds: list[FoldDefinition] = []
    for target in ["kpx_group_1", "kpx_group_2"]:
        folds.extend(
            [
                FoldDefinition(
                    fold_id="G12-F1",
                    target=target,
                    train_start=ts("2022-01-01 00:00:00"),
                    train_end=ts("2023-01-01 00:00:00"),
                    valid_start=ts("2023-01-01 00:00:00"),
                    valid_end=ts("2023-07-01 00:00:00"),
                ),
                FoldDefinition(
                    fold_id="G12-F2",
                    target=target,
                    train_start=ts("2022-01-01 00:00:00"),
                    train_end=ts("2023-07-01 00:00:00"),
                    valid_start=ts("2023-07-01 00:00:00"),
                    valid_end=ts("2024-01-01 00:00:00"),
                ),
                FoldDefinition(
                    fold_id="G12-F3",
                    target=target,
                    train_start=ts("2022-01-01 00:00:00"),
                    train_end=ts("2024-01-01 00:00:00"),
                    valid_start=ts("2024-01-01 00:00:00"),
                    valid_end=ts("2025-01-01 00:00:00"),
                ),
            ]
        )

    folds.extend(
        [
            FoldDefinition(
                fold_id="G3-F1",
                target="kpx_group_3",
                train_start=ts("2023-01-01 00:00:00"),
                train_end=ts("2023-07-01 00:00:00"),
                valid_start=ts("2023-07-01 00:00:00"),
                valid_end=ts("2024-01-01 00:00:00"),
            ),
            FoldDefinition(
                fold_id="G3-F2",
                target="kpx_group_3",
                train_start=ts("2023-01-01 00:00:00"),
                train_end=ts("2024-01-01 00:00:00"),
                valid_start=ts("2024-01-01 00:00:00"),
                valid_end=ts("2024-07-01 00:00:00"),
            ),
            FoldDefinition(
                fold_id="G3-F3",
                target="kpx_group_3",
                train_start=ts("2023-01-01 00:00:00"),
                train_end=ts("2024-07-01 00:00:00"),
                valid_start=ts("2024-07-01 00:00:00"),
                valid_end=ts("2025-01-01 00:00:00"),
            ),
        ]
    )
    return folds


def canonical_sha256(value: Any) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).hexdigest()


def fold_schema_payload() -> list[dict[str, str]]:
    rows = []
    for fold in rolling_fold_definitions():
        row = asdict(fold)
        rows.append({key: value.isoformat() if isinstance(value, pd.Timestamp) else str(value) for key, value in row.items()})
    return rows


def fold_schema_fingerprint() -> str:
    return canonical_sha256({"version": FOLD_SCHEMA_VERSION, "folds": fold_schema_payload()})


def fold_masks(labels: pd.DataFrame, fold: FoldDefinition) -> tuple[pd.Series, pd.Series]:
    train_mask = (
        labels[fold.target].notna()
        & labels["forecast_kst_dtm"].ge(fold.train_start)
        & labels["forecast_kst_dtm"].lt(fold.train_end)
    )
    valid_mask = (
        labels[fold.target].notna()
        & labels["forecast_kst_dtm"].ge(fold.valid_start)
        & labels["forecast_kst_dtm"].lt(fold.valid_end)
    )
    return train_mask, valid_mask


def expected_oof_keys(labels: pd.DataFrame) -> pd.DataFrame:
    labels = labels.copy()
    labels["forecast_kst_dtm"] = pd.to_datetime(labels["forecast_kst_dtm"])
    rows = []
    for fold in rolling_fold_definitions():
        _, valid_mask = fold_masks(labels, fold)
        part = labels.loc[valid_mask, ["forecast_kst_dtm"]].copy()
        part.insert(0, "fold_id", fold.fold_id)
        part.insert(0, "target", fold.target)
        rows.append(part)
    keys = pd.concat(rows, ignore_index=True)
    return keys.sort_values(["target", "fold_id", "forecast_kst_dtm"]).reset_index(drop=True)


def oof_key_fingerprint(keys: pd.DataFrame) -> str:
    required = ["target", "fold_id", "forecast_kst_dtm"]
    normalized = keys.loc[:, required].copy()
    normalized["forecast_kst_dtm"] = pd.to_datetime(normalized["forecast_kst_dtm"]).dt.strftime("%Y-%m-%d %H:%M:%S")
    normalized = normalized.sort_values(required).reset_index(drop=True)
    return canonical_sha256(normalized.to_dict(orient="records"))


def assert_oof_keys(actual: pd.DataFrame, expected: pd.DataFrame) -> None:
    required = ["target", "fold_id", "forecast_kst_dtm"]
    actual_keys = actual.loc[:, required].copy()
    expected_keys = expected.loc[:, required].copy()
    for frame in [actual_keys, expected_keys]:
        frame["forecast_kst_dtm"] = pd.to_datetime(frame["forecast_kst_dtm"])
        frame.sort_values(required, inplace=True)
        frame.reset_index(drop=True, inplace=True)
    if actual_keys.duplicated(required).any():
        raise ValueError("OOF predictions contain duplicate target/fold/timestamp keys")
    if not actual_keys.equals(expected_keys):
        merged = expected_keys.merge(actual_keys, on=required, how="outer", indicator=True)
        counts = merged["_merge"].value_counts().to_dict()
        raise ValueError(f"OOF key mismatch: {counts}")


def fold_plan_frame(labels: pd.DataFrame) -> pd.DataFrame:
    labels = labels.copy()
    labels["forecast_kst_dtm"] = pd.to_datetime(labels["forecast_kst_dtm"])
    rows = []
    for fold in rolling_fold_definitions():
        train_mask, valid_mask = fold_masks(labels, fold)
        rows.append(
            {
                "fold_id": fold.fold_id,
                "target": fold.target,
                "train_start": fold.train_start,
                "train_end": fold.train_end,
                "valid_start": fold.valid_start,
                "valid_end": fold.valid_end,
                "train_rows": int(train_mask.sum()),
                "valid_rows": int(valid_mask.sum()),
            }
        )
    return pd.DataFrame(rows)


__all__ = [
    "CAPACITY_KWH",
    "FOLD_SCHEMA_VERSION",
    "TARGET_COLS",
    "FoldDefinition",
    "assert_oof_keys",
    "canonical_sha256",
    "expected_oof_keys",
    "fold_masks",
    "fold_plan_frame",
    "fold_schema_fingerprint",
    "official_group_metrics",
    "oof_key_fingerprint",
    "rolling_fold_definitions",
]
