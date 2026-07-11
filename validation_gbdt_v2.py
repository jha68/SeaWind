from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


TARGET_COLS = ["kpx_group_1", "kpx_group_2", "kpx_group_3"]
CAPACITY_KWH = {
    "kpx_group_1": 21600,
    "kpx_group_2": 21600,
    "kpx_group_3": 21000,
}
FOLD_SCHEMA_VERSION = "rolling_3fold_v1"


@dataclass(frozen=True)
class FoldDefinition:
    fold_id: str
    target: str
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    valid_start: pd.Timestamp
    valid_end: pd.Timestamp
    current_prediction_status: str
    note: str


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
                    current_prediction_status="missing",
                    note="현재 저장된 후보 prediction에는 2023 H1 OOF가 없으므로 재학습 필요",
                ),
                FoldDefinition(
                    fold_id="G12-F2",
                    target=target,
                    train_start=ts("2022-01-01 00:00:00"),
                    train_end=ts("2023-07-01 00:00:00"),
                    valid_start=ts("2023-07-01 00:00:00"),
                    valid_end=ts("2024-01-01 00:00:00"),
                    current_prediction_status="missing",
                    note="현재 저장된 후보 prediction에는 2023 H2 OOF가 없으므로 재학습 필요",
                ),
                FoldDefinition(
                    fold_id="G12-F3",
                    target=target,
                    train_start=ts("2022-01-01 00:00:00"),
                    train_end=ts("2024-01-01 00:00:00"),
                    valid_start=ts("2024-01-01 00:00:00"),
                    valid_end=ts("2025-01-01 00:00:00"),
                    current_prediction_status="available_true_holdout",
                    note="현재 2024 validation prediction과 train/valid window가 일치",
                ),
            ]
        )

    target = "kpx_group_3"
    folds.extend(
        [
            FoldDefinition(
                fold_id="G3-F1",
                target=target,
                train_start=ts("2023-01-01 00:00:00"),
                train_end=ts("2023-07-01 00:00:00"),
                valid_start=ts("2023-07-01 00:00:00"),
                valid_end=ts("2024-01-01 00:00:00"),
                current_prediction_status="missing",
                note="현재 저장된 후보 prediction에는 2023 H2 OOF가 없으므로 재학습 필요",
            ),
            FoldDefinition(
                fold_id="G3-F2",
                target=target,
                train_start=ts("2023-01-01 00:00:00"),
                train_end=ts("2024-01-01 00:00:00"),
                valid_start=ts("2024-01-01 00:00:00"),
                valid_end=ts("2024-07-01 00:00:00"),
                current_prediction_status="available_true_holdout",
                note="현재 group 3 validation model은 2023 label로 학습해 2024를 예측하므로 2024 H1 감사에 사용 가능",
            ),
            FoldDefinition(
                fold_id="G3-F3",
                target=target,
                train_start=ts("2023-01-01 00:00:00"),
                train_end=ts("2024-07-01 00:00:00"),
                valid_start=ts("2024-07-01 00:00:00"),
                valid_end=ts("2025-01-01 00:00:00"),
                current_prediction_status="available_audit_only",
                note="현재 2024 H2 prediction은 존재하지만 fold 정의상 2024 H1까지 학습한 모델이 아니므로 true OOF는 아님",
            ),
        ]
    )
    return folds


def fold_plan_frame(labels: pd.DataFrame) -> pd.DataFrame:
    labels = labels.copy()
    labels["forecast_kst_dtm"] = pd.to_datetime(labels["forecast_kst_dtm"])
    rows = []
    for fold in rolling_fold_definitions():
        train_mask = (
            labels[fold.target].notna()
            & (labels["forecast_kst_dtm"] >= fold.train_start)
            & (labels["forecast_kst_dtm"] < fold.train_end)
        )
        valid_mask = (
            labels[fold.target].notna()
            & (labels["forecast_kst_dtm"] >= fold.valid_start)
            & (labels["forecast_kst_dtm"] < fold.valid_end)
        )
        rows.append(
            {
                "fold_id": fold.fold_id,
                "target": fold.target,
                "train_start": fold.train_start.strftime("%Y-%m-%d %H:%M:%S"),
                "train_end": fold.train_end.strftime("%Y-%m-%d %H:%M:%S"),
                "valid_start": fold.valid_start.strftime("%Y-%m-%d %H:%M:%S"),
                "valid_end": fold.valid_end.strftime("%Y-%m-%d %H:%M:%S"),
                "train_rows": int(train_mask.sum()),
                "valid_rows": int(valid_mask.sum()),
                "current_prediction_status": fold.current_prediction_status,
                "note": fold.note,
            }
        )
    return pd.DataFrame(rows)


def official_group_metrics(target: str, actual: np.ndarray, forecast: np.ndarray) -> dict[str, Any]:
    capacity = CAPACITY_KWH[target]
    official_valid = actual >= capacity * 0.10
    actual_eval = actual[official_valid]
    forecast_eval = forecast[official_valid]
    mae = float(np.mean(np.abs(forecast - actual))) if len(actual) else None
    rmse = float(np.sqrt(np.mean((forecast - actual) ** 2))) if len(actual) else None

    if len(actual_eval) == 0:
        return {
            "rows": int(len(actual)),
            "official_eval_rows": 0,
            "mae": mae,
            "rmse": rmse,
            "normalized_mae": None if mae is None else float(mae / capacity),
            "official_nmae": None,
            "official_one_minus_nmae": None,
            "official_ficr": None,
            "official_score": None,
        }

    error_rate = np.abs(forecast_eval - actual_eval) / capacity
    official_nmae = float(np.mean(error_rate))
    unit_price = np.select(
        [error_rate <= 0.06, error_rate <= 0.08],
        [4.0, 3.0],
        default=0.0,
    )
    official_ficr = float(np.sum(actual_eval * unit_price) / np.sum(actual_eval * 4.0))
    return {
        "rows": int(len(actual)),
        "official_eval_rows": int(official_valid.sum()),
        "mae": mae,
        "rmse": rmse,
        "normalized_mae": None if mae is None else float(mae / capacity),
        "official_nmae": official_nmae,
        "official_one_minus_nmae": float(1 - official_nmae),
        "official_ficr": official_ficr,
        "official_score": float(0.5 * (1 - official_nmae) + 0.5 * official_ficr),
    }


def score_prediction_frame(frame: pd.DataFrame, target: str) -> dict[str, Any]:
    if frame.empty:
        return official_group_metrics(target, np.asarray([], dtype=float), np.asarray([], dtype=float))
    actual = frame["actual"].to_numpy(dtype=float)
    forecast = frame["prediction"].to_numpy(dtype=float)
    return official_group_metrics(target, actual, forecast)
