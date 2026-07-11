from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error
from xgboost import XGBRegressor

from accelerator_config import xgboost_accelerator_params
from train_lightgbm_disagreement_features import (
    CAPACITY_KWH,
    RANDOM_STATE,
    TARGET_COLS,
    VALID_START,
    build_features,
    read_csv,
)


DATA_DIR = Path("open")
MODEL_DIR = DATA_DIR / "xgboost_disagreement_features_models"
OUTPUT_PATH = DATA_DIR / "xgboost_disagreement_features_submit.csv"
VALIDATION_PREDICTIONS_PATH = MODEL_DIR / "validation_predictions.csv"
MODEL_VERSION = "xgboost_disagreement_features_v1"
RUN_ID = "xgboost_disagreement_features"


def make_model(n_estimators: int) -> XGBRegressor:
    return XGBRegressor(
        objective="reg:absoluteerror",
        eval_metric="mae",
        n_estimators=n_estimators,
        learning_rate=0.04,
        max_depth=6,
        min_child_weight=5.0,
        subsample=0.9,
        colsample_bytree=0.85,
        reg_alpha=0.05,
        reg_lambda=1.0,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        tree_method="hist",
        early_stopping_rounds=100,
        verbosity=0,
        **xgboost_accelerator_params(),
    )


def best_iterations(model: XGBRegressor, fallback: int) -> int:
    value = getattr(model, "best_iteration", None)
    if value is None or value < 0:
        return fallback
    return int(value) + 1


def official_group_metrics(target: str, actual: np.ndarray, forecast: np.ndarray) -> dict[str, Any]:
    capacity = CAPACITY_KWH[target]
    official_valid = actual >= capacity * 0.10
    actual_eval = actual[official_valid]
    forecast_eval = forecast[official_valid]
    if len(actual_eval):
        error_rate = np.abs(forecast_eval - actual_eval) / capacity
        official_nmae = float(np.mean(error_rate))
        unit_price = np.select(
            [error_rate <= 0.06, error_rate <= 0.08],
            [4.0, 3.0],
            default=0.0,
        )
        official_ficr = float(np.sum(actual_eval * unit_price) / np.sum(actual_eval * 4.0))
        official_score = float(0.5 * (1 - official_nmae) + 0.5 * official_ficr)
    else:
        official_nmae = None
        official_ficr = None
        official_score = None

    mae = mean_absolute_error(actual, forecast)
    rmse = mean_squared_error(actual, forecast) ** 0.5
    return {
        "official_eval_rows": int(official_valid.sum()),
        "mae": float(mae),
        "rmse": float(rmse),
        "normalized_mae": float(mae / capacity),
        "official_nmae": official_nmae,
        "official_one_minus_nmae": None if official_nmae is None else float(1 - official_nmae),
        "official_ficr": official_ficr,
        "official_score": official_score,
    }


def validate_target(
    target: str,
    train_df: pd.DataFrame,
    x_train_imp: pd.DataFrame,
) -> tuple[dict[str, Any], pd.DataFrame]:
    has_label = train_df[target].notna()
    is_valid = train_df["forecast_kst_dtm"] >= VALID_START
    fit_mask = has_label & ~is_valid
    valid_mask = has_label & is_valid

    if not fit_mask.any() or not valid_mask.any():
        raise ValueError(f"{target}: not enough rows for holdout validation.")

    model = make_model(n_estimators=2500)
    model.fit(
        x_train_imp.loc[fit_mask],
        train_df.loc[fit_mask, target],
        eval_set=[(x_train_imp.loc[valid_mask], train_df.loc[valid_mask, target])],
        verbose=False,
    )

    pred = model.predict(x_train_imp.loc[valid_mask])
    pred = np.clip(pred, 0, CAPACITY_KWH[target])
    actual = train_df.loc[valid_mask, target].to_numpy(dtype=float)
    metrics = official_group_metrics(target, actual, pred.astype(float))

    validation_predictions = pd.DataFrame(
        {
            "forecast_kst_dtm": train_df.loc[valid_mask, "forecast_kst_dtm"].to_numpy(),
            "target": target,
            "actual": actual,
            "prediction": pred.astype(float),
            "residual": pred.astype(float) - actual,
            "abs_error": np.abs(pred.astype(float) - actual),
            "error_rate": np.abs(pred.astype(float) - actual) / CAPACITY_KWH[target],
            "is_official_eval": actual >= CAPACITY_KWH[target] * 0.10,
        }
    )
    validation_predictions["month"] = pd.to_datetime(validation_predictions["forecast_kst_dtm"]).dt.month
    validation_predictions["hour"] = pd.to_datetime(validation_predictions["forecast_kst_dtm"]).dt.hour

    metrics = {
        "target": target,
        "train_rows": int(fit_mask.sum()),
        "valid_rows": int(valid_mask.sum()),
        "best_iteration": best_iterations(model, 2500),
        **metrics,
    }
    return metrics, validation_predictions


def train_final_target(
    target: str,
    train_df: pd.DataFrame,
    x_train_imp: pd.DataFrame,
    x_test_imp: pd.DataFrame,
    n_estimators: int,
) -> tuple[XGBRegressor, np.ndarray]:
    train_mask = train_df[target].notna()
    if not train_mask.any():
        raise ValueError(f"{target}: no label rows available.")

    model = make_model(n_estimators=max(100, n_estimators))
    model.set_params(early_stopping_rounds=None)
    model.fit(x_train_imp.loc[train_mask], train_df.loc[train_mask, target], verbose=False)
    pred = model.predict(x_test_imp)
    pred = np.clip(pred, 0, CAPACITY_KWH[target])
    return model, pred


def model_description() -> str:
    return """이 run은 `lightgbm_disagreement_features`와 같은 LDAPS-GFS 예보 불일치 feature set을 사용하되, 모델만 순수 XGBoost 회귀 모델로 바꾼 비교 실험입니다.

기본 구조:
- `kpx_group_1`, `kpx_group_2`, `kpx_group_3`별로 독립적인 XGBoost 회귀 모델 3개를 학습합니다.
- validation split, median imputer, 최종 전체 label 재학습, 설비용량 clip 방식은 기존 LightGBM run들과 동일합니다.
- target은 발전량 원값 kWh입니다.

사용 feature:
- `lightgbm_disagreement_features`에서 만든 LDAPS/GFS 기본 예보 feature와 LDAPS-GFS 예보 불일치 feature를 그대로 사용합니다.
- LDAPS 50m와 GFS 100m 기준 풍속 차이, 풍속 ratio, U/V vector diff, 풍향 차이, forecast_disagreement_index, high/extreme disagreement month interaction이 포함됩니다.

실험 의도:
- LDAPS-GFS disagreement feature를 XGBoost의 histogram tree learner와 MAE objective가 어떻게 활용하는지 확인합니다.
- 단독 XGBoost 성능뿐 아니라 이후 weighted ensemble 후보로 쓸 validation/test 예측값을 생성합니다.

생성 산출물:
- 제출 파일: `open/xgboost_disagreement_features_submit.csv`
- 모델 디렉터리: `open/xgboost_disagreement_features_models`
- validation metrics: `open/xgboost_disagreement_features_models/validation_metrics.csv`
- validation residuals: `open/xgboost_disagreement_features_models/validation_predictions.csv`
"""


def main() -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    train_df, test_df, x_train, x_test = build_features()
    print(f"X_train: {x_train.shape}")
    print(f"X_test: {x_test.shape}")

    imputer = SimpleImputer(strategy="median")
    x_train_imp = pd.DataFrame(imputer.fit_transform(x_train), columns=x_train.columns, index=x_train.index)
    x_test_imp = pd.DataFrame(imputer.transform(x_test), columns=x_test.columns, index=x_test.index)

    validation_rows = []
    validation_prediction_rows = []
    predictions = pd.DataFrame(index=test_df.index)

    for target in TARGET_COLS:
        metrics, validation_predictions = validate_target(target, train_df, x_train_imp)
        validation_rows.append(metrics)
        validation_prediction_rows.append(validation_predictions)
        print(
            f"{target}: holdout_mae={metrics['mae']:.3f}, "
            f"holdout_rmse={metrics['rmse']:.3f}, "
            f"official_1_nmae={metrics['official_one_minus_nmae']:.5f}, "
            f"official_ficr={metrics['official_ficr']:.5f}, "
            f"official_score={metrics['official_score']:.5f}, "
            f"best_iteration={metrics['best_iteration']}"
        )

        model, pred = train_final_target(target, train_df, x_train_imp, x_test_imp, metrics["best_iteration"])
        predictions[target] = pred
        model.save_model(MODEL_DIR / f"{target}.json")

    joblib.dump(imputer, MODEL_DIR / "imputer.joblib")
    pd.Series(x_train.columns, name="feature").to_csv(MODEL_DIR / "features.csv", index=False)
    pd.DataFrame(validation_rows).to_csv(MODEL_DIR / "validation_metrics.csv", index=False)
    pd.concat(validation_prediction_rows, ignore_index=True).to_csv(
        VALIDATION_PREDICTIONS_PATH,
        index=False,
        encoding="utf-8-sig",
    )

    submission = read_csv(DATA_DIR / "sample_submission.csv")
    for target in TARGET_COLS:
        submission[target] = predictions[target].to_numpy()

    if submission[TARGET_COLS].isna().any().any():
        raise ValueError("Submission contains NaN predictions.")
    for target in TARGET_COLS:
        if (submission[target] < 0).any() or (submission[target] > CAPACITY_KWH[target]).any():
            raise ValueError(f"{target}: predictions exceed clipping bounds.")

    submission.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")
    print(f"Saved: {OUTPUT_PATH}")
    print(submission.head().to_string(index=False))

    from report_results import create_run_report

    report_run = create_run_report(
        run_name="XGBoost Disagreement Features",
        run_id=RUN_ID,
        model_name="XGBoost",
        model_version=MODEL_VERSION,
        model_description=model_description(),
        prediction_path=OUTPUT_PATH,
        validation_metrics_path=MODEL_DIR / "validation_metrics.csv",
        validation_predictions_path=VALIDATION_PREDICTIONS_PATH,
    )
    print(f"Updated dashboard: reports/dashboard.html ({report_run['run_id']})")


if __name__ == "__main__":
    main()
