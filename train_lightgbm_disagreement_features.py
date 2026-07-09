from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error


DATA_DIR = Path("open")
TRAIN_DIR = DATA_DIR / "train"
TEST_DIR = DATA_DIR / "test"
MODEL_DIR = DATA_DIR / "lightgbm_disagreement_features_models"
OUTPUT_PATH = DATA_DIR / "lightgbm_disagreement_features_submit.csv"
VALIDATION_PREDICTIONS_PATH = MODEL_DIR / "validation_predictions.csv"
MODEL_VERSION = "lightgbm_disagreement_features_v1"
RUN_ID = "lightgbm_disagreement_features"

TARGET_COLS = ["kpx_group_1", "kpx_group_2", "kpx_group_3"]
CAPACITY_KWH = {
    "kpx_group_1": 21600,
    "kpx_group_2": 21600,
    "kpx_group_3": 21000,
}
VALID_START = pd.Timestamp("2024-01-01 01:00:00")
RANDOM_STATE = 42
HIGH_DISAGREEMENT_MONTHS = {2, 3, 5, 12}
EXTREME_DISAGREEMENT_MONTHS = {1, 7}
EPS = 1e-6


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig")


def vector_speed(u: pd.Series, v: pd.Series) -> pd.Series:
    return np.sqrt(u.astype(float) ** 2 + v.astype(float) ** 2)


def wind_from_direction_degrees(u: pd.Series, v: pd.Series) -> pd.Series:
    # U/V are vector components. Convert to meteorological "from" direction, clockwise from north.
    return (np.degrees(np.arctan2(-u.astype(float), -v.astype(float))) + 360) % 360


def angle_diff_degrees(a: pd.Series, b: pd.Series) -> pd.Series:
    return np.abs(((a.astype(float) - b.astype(float) + 180) % 360) - 180)


def add_reference_wind_features(df: pd.DataFrame, prefix: str) -> tuple[pd.DataFrame, list[str]]:
    out = df.copy()
    reference_cols: list[str] = []

    if prefix == "gfs":
        out["u_ref"] = out["heightAboveGround_100_100u"].astype(float)
        out["v_ref"] = out["heightAboveGround_100_100v"].astype(float)
    elif prefix == "ldaps":
        out["u_ref"] = (
            out["heightAboveGround_50_50MUmax"].astype(float) + out["heightAboveGround_50_50MUmin"].astype(float)
        ) / 2
        out["v_ref"] = (
            out["heightAboveGround_50_50MVmax"].astype(float) + out["heightAboveGround_50_50MVmin"].astype(float)
        ) / 2
    else:
        return out, reference_cols

    out["ws_ref"] = vector_speed(out["u_ref"], out["v_ref"])
    out["direction_ref"] = wind_from_direction_degrees(out["u_ref"], out["v_ref"])
    reference_cols.extend(["u_ref", "v_ref", "ws_ref", "direction_ref"])
    return out, reference_cols


def aggregate_weather(df: pd.DataFrame, prefix: str) -> pd.DataFrame:
    df = df.copy()
    df["forecast_kst_dtm"] = pd.to_datetime(df["forecast_kst_dtm"])
    df, reference_cols = add_reference_wind_features(df, prefix)

    drop_cols = {"forecast_kst_dtm", "data_available_kst_dtm", "grid_id", "latitude", "longitude"}
    value_cols = [col for col in df.columns if col not in drop_cols]
    agg = df.groupby("forecast_kst_dtm", sort=True)[value_cols].mean()
    agg.columns = [f"{prefix}_{col}_mean" for col in agg.columns]

    grouped = df.groupby("forecast_kst_dtm", sort=True)
    extra_frames = []
    for col in reference_cols:
        stats = grouped[col].agg(
            max="max",
            min="min",
            std="std",
            p90=lambda values: values.quantile(0.90),
        )
        stats.columns = [f"{prefix}_{col}_{stat}" for stat in stats.columns]
        extra_frames.append(stats)

    if extra_frames:
        agg = agg.join(extra_frames)
    return agg.reset_index()


def add_disagreement_features(weather: pd.DataFrame) -> pd.DataFrame:
    weather = weather.copy()
    dt = pd.to_datetime(weather["forecast_kst_dtm"])
    month = dt.dt.month

    gfs_u = weather["gfs_u_ref_mean"]
    gfs_v = weather["gfs_v_ref_mean"]
    ldaps_u = weather["ldaps_u_ref_mean"]
    ldaps_v = weather["ldaps_v_ref_mean"]
    gfs_ws = weather["gfs_ws_ref_mean"]
    ldaps_ws = weather["ldaps_ws_ref_mean"]

    weather["gfs_ldaps_ws_diff_mean"] = gfs_ws - ldaps_ws
    weather["gfs_ldaps_ws_abs_diff_mean"] = weather["gfs_ldaps_ws_diff_mean"].abs()
    weather["gfs_ldaps_ws_diff_max"] = weather["gfs_ws_ref_max"] - weather["ldaps_ws_ref_max"]
    weather["gfs_ldaps_ws_abs_diff_max"] = weather["gfs_ldaps_ws_diff_max"].abs()
    weather["gfs_ldaps_ws_ratio_mean"] = gfs_ws / (ldaps_ws + EPS)
    weather["gfs_ldaps_u_diff"] = gfs_u - ldaps_u
    weather["gfs_ldaps_v_diff"] = gfs_v - ldaps_v
    weather["gfs_ldaps_vector_diff"] = vector_speed(weather["gfs_ldaps_u_diff"], weather["gfs_ldaps_v_diff"])

    gfs_dir = wind_from_direction_degrees(gfs_u, gfs_v)
    ldaps_dir = wind_from_direction_degrees(ldaps_u, ldaps_v)
    weather["gfs_direction_ref"] = gfs_dir
    weather["ldaps_direction_ref"] = ldaps_dir
    weather["gfs_ldaps_direction_diff"] = angle_diff_degrees(gfs_dir, ldaps_dir)

    mean_speed = (gfs_ws + ldaps_ws) / 2
    direction_disagreement = (weather["gfs_ldaps_direction_diff"] / 180.0) * mean_speed
    weather["forecast_disagreement_index"] = (
        weather["gfs_ldaps_ws_abs_diff_mean"] + weather["gfs_ldaps_vector_diff"] + direction_disagreement
    )
    weather["forecast_disagreement_index_weighted"] = weather["forecast_disagreement_index"] * np.select(
        [month.isin(EXTREME_DISAGREEMENT_MONTHS), month.isin(HIGH_DISAGREEMENT_MONTHS)],
        [4.0, 2.0],
        default=1.0,
    )
    weather["is_high_disagreement_month"] = month.isin(HIGH_DISAGREEMENT_MONTHS).astype(int)
    weather["is_extreme_disagreement_month"] = month.isin(EXTREME_DISAGREEMENT_MONTHS).astype(int)
    weather["is_any_disagreement_month"] = (
        weather["is_high_disagreement_month"] | weather["is_extreme_disagreement_month"]
    ).astype(int)
    weather["month_x_disagreement"] = month.astype(float) * weather["forecast_disagreement_index"]
    weather["high_month_x_disagreement"] = (
        weather["is_high_disagreement_month"] * weather["forecast_disagreement_index"]
    )
    weather["extreme_month_x_disagreement"] = (
        weather["is_extreme_disagreement_month"] * weather["forecast_disagreement_index"]
    )
    weather["gfs_preference_disagreement"] = (
        weather["is_any_disagreement_month"] * weather["forecast_disagreement_index"]
    )
    return weather


def calendar_features(dt_series: pd.Series) -> pd.DataFrame:
    dt = pd.to_datetime(dt_series)
    out = pd.DataFrame(index=dt.index)
    out["month"] = dt.dt.month
    out["day"] = dt.dt.day
    out["hour"] = dt.dt.hour
    out["dayofweek"] = dt.dt.dayofweek
    out["is_weekend"] = dt.dt.dayofweek.isin([5, 6]).astype(int)
    out["hour_sin"] = np.sin(2 * np.pi * out["hour"] / 24)
    out["hour_cos"] = np.cos(2 * np.pi * out["hour"] / 24)
    out["month_sin"] = np.sin(2 * np.pi * out["month"] / 12)
    out["month_cos"] = np.cos(2 * np.pi * out["month"] / 12)
    return out


def build_features() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_labels = read_csv(TRAIN_DIR / "train_labels.csv")
    sample_submission = read_csv(DATA_DIR / "sample_submission.csv")

    train_labels["kst_dtm"] = pd.to_datetime(train_labels["kst_dtm"])
    sample_submission["forecast_kst_dtm"] = pd.to_datetime(sample_submission["forecast_kst_dtm"])

    ldaps_train = read_csv(TRAIN_DIR / "ldaps_train.csv")
    gfs_train = read_csv(TRAIN_DIR / "gfs_train.csv")
    ldaps_test = read_csv(TEST_DIR / "ldaps_test.csv")
    gfs_test = read_csv(TEST_DIR / "gfs_test.csv")

    train_weather = aggregate_weather(ldaps_train, "ldaps").merge(
        aggregate_weather(gfs_train, "gfs"), on="forecast_kst_dtm", how="inner"
    )
    test_weather = aggregate_weather(ldaps_test, "ldaps").merge(
        aggregate_weather(gfs_test, "gfs"), on="forecast_kst_dtm", how="inner"
    )
    train_weather = add_disagreement_features(train_weather)
    test_weather = add_disagreement_features(test_weather)

    train_base = train_labels.rename(columns={"kst_dtm": "forecast_kst_dtm"})
    train_df = train_base.merge(train_weather, on="forecast_kst_dtm", how="left")
    test_df = sample_submission[["forecast_id", "forecast_kst_dtm"]].merge(
        test_weather, on="forecast_kst_dtm", how="left"
    )

    if train_df.drop(columns=["forecast_kst_dtm", *TARGET_COLS]).isna().all(axis=1).any():
        raise ValueError("Some training timestamps did not match aggregated weather features.")
    if test_df.drop(columns=["forecast_id", "forecast_kst_dtm"]).isna().all(axis=1).any():
        raise ValueError("Some test timestamps did not match aggregated weather features.")

    x_train = pd.concat(
        [
            calendar_features(train_df["forecast_kst_dtm"]),
            train_df.drop(columns=["forecast_kst_dtm", *TARGET_COLS]),
        ],
        axis=1,
    )
    x_test = pd.concat(
        [
            calendar_features(test_df["forecast_kst_dtm"]),
            test_df.drop(columns=["forecast_id", "forecast_kst_dtm"]),
        ],
        axis=1,
    )

    return train_df, test_df, x_train, x_test


def model_description() -> str:
    return """이 run은 `lightgbm_initial`을 기본 틀로 유지하고 LDAPS-GFS 예보 불일치 feature만 추가한 비교 실험입니다.

기본 구조:
- `kpx_group_1`, `kpx_group_2`, `kpx_group_3`별로 독립적인 LightGBM 회귀 모델 3개를 학습합니다.
- validation split, median imputer, 최종 전체 label 재학습, 설비용량 clip 방식은 `lightgbm_initial`과 동일합니다.
- target은 발전량 원값 kWh입니다.

추가한 LDAPS-GFS disagreement feature:
- LDAPS는 50m max/min U,V 평균으로 기준 풍속 벡터를 만들고, GFS는 100m U,V를 기준 풍속 벡터로 사용했습니다.
- `gfs_ldaps_ws_diff_mean`, `gfs_ldaps_ws_abs_diff_mean`, `gfs_ldaps_ws_diff_max`, `gfs_ldaps_ws_abs_diff_max`, `gfs_ldaps_ws_ratio_mean`을 추가했습니다.
- `gfs_ldaps_u_diff`, `gfs_ldaps_v_diff`, `gfs_ldaps_vector_diff`로 예보 벡터 차이를 추가했습니다.
- `gfs_ldaps_direction_diff`로 두 예보의 풍향 차이를 0~180도 각도 차이로 추가했습니다.
- 풍속 차이, 벡터 차이, 풍향 차이를 합쳐 `forecast_disagreement_index`를 만들었습니다.
- 2/3/5/12월은 `is_high_disagreement_month`, 1/7월은 `is_extreme_disagreement_month`로 표시하고, `month_x_disagreement`, `high_month_x_disagreement`, `extreme_month_x_disagreement`, `gfs_preference_disagreement` interaction을 추가했습니다.

실험 의도:
- LDAPS와 GFS가 서로 다르게 예보하는 달과 시간대를 모델이 별도 regime처럼 인식하게 합니다.
- GFS-only LightGBM이 LDAPS-only보다 validation MAE가 낮았던 분석 결과를 반영해, 예보 불일치가 큰 구간에서 GFS 계열 feature를 더 잘 선택할 수 있도록 interaction feature를 제공합니다.
- hidden test 정답이나 SCADA test 값은 사용하지 않고, LDAPS/GFS 예보 feature만 사용합니다.

생성 산출물:
- 제출 파일: `open/lightgbm_disagreement_features_submit.csv`
- 모델 디렉터리: `open/lightgbm_disagreement_features_models`
- validation metrics: `open/lightgbm_disagreement_features_models/validation_metrics.csv`
- validation residuals: `open/lightgbm_disagreement_features_models/validation_predictions.csv`
"""


def make_model(n_estimators: int) -> lgb.LGBMRegressor:
    return lgb.LGBMRegressor(
        objective="regression",
        metric="mae",
        boosting_type="gbdt",
        n_estimators=n_estimators,
        learning_rate=0.03,
        num_leaves=63,
        max_depth=-1,
        min_child_samples=40,
        subsample=0.9,
        subsample_freq=1,
        colsample_bytree=0.85,
        reg_alpha=0.1,
        reg_lambda=0.5,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        force_col_wise=True,
        verbosity=-1,
    )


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

    model = make_model(n_estimators=3000)
    model.fit(
        x_train_imp.loc[fit_mask],
        train_df.loc[fit_mask, target],
        eval_set=[(x_train_imp.loc[valid_mask], train_df.loc[valid_mask, target])],
        eval_metric="mae",
        callbacks=[lgb.early_stopping(stopping_rounds=100, verbose=False)],
    )

    pred = model.predict(x_train_imp.loc[valid_mask])
    pred = np.clip(pred, 0, CAPACITY_KWH[target])
    y_true = train_df.loc[valid_mask, target]
    mae = mean_absolute_error(y_true, pred)
    rmse = mean_squared_error(y_true, pred) ** 0.5

    capacity = CAPACITY_KWH[target]
    actual = y_true.to_numpy(dtype=float)
    forecast = pred.astype(float)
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

    validation_predictions = pd.DataFrame(
        {
            "forecast_kst_dtm": train_df.loc[valid_mask, "forecast_kst_dtm"].to_numpy(),
            "target": target,
            "actual": actual,
            "prediction": forecast,
            "residual": forecast - actual,
            "abs_error": np.abs(forecast - actual),
            "error_rate": np.abs(forecast - actual) / capacity,
            "is_official_eval": official_valid,
        }
    )
    validation_predictions["month"] = pd.to_datetime(validation_predictions["forecast_kst_dtm"]).dt.month
    validation_predictions["hour"] = pd.to_datetime(validation_predictions["forecast_kst_dtm"]).dt.hour

    metrics = {
        "target": target,
        "train_rows": int(fit_mask.sum()),
        "valid_rows": int(valid_mask.sum()),
        "official_eval_rows": int(official_valid.sum()),
        "best_iteration": int(model.best_iteration_ or model.n_estimators),
        "mae": float(mae),
        "rmse": float(rmse),
        "normalized_mae": float(mae / CAPACITY_KWH[target]),
        "official_nmae": official_nmae,
        "official_one_minus_nmae": None if official_nmae is None else float(1 - official_nmae),
        "official_ficr": official_ficr,
        "official_score": official_score,
    }
    return metrics, validation_predictions


def train_final_target(
    target: str,
    train_df: pd.DataFrame,
    x_train_imp: pd.DataFrame,
    x_test_imp: pd.DataFrame,
    n_estimators: int,
) -> tuple[lgb.LGBMRegressor, np.ndarray]:
    train_mask = train_df[target].notna()
    if not train_mask.any():
        raise ValueError(f"{target}: no label rows available.")

    model = make_model(n_estimators=n_estimators)
    model.fit(x_train_imp.loc[train_mask], train_df.loc[train_mask, target])
    pred = model.predict(x_test_imp)
    pred = np.clip(pred, 0, CAPACITY_KWH[target])
    return model, pred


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

        final_estimators = max(100, metrics["best_iteration"])
        model, pred = train_final_target(target, train_df, x_train_imp, x_test_imp, final_estimators)
        predictions[target] = pred
        model.booster_.save_model(MODEL_DIR / f"{target}.txt")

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
        run_name="LightGBM Disagreement Features",
        run_id=RUN_ID,
        model_name="LightGBM",
        model_version=MODEL_VERSION,
        model_description=model_description(),
        prediction_path=OUTPUT_PATH,
        validation_metrics_path=MODEL_DIR / "validation_metrics.csv",
        validation_predictions_path=VALIDATION_PREDICTIONS_PATH,
    )
    print(f"Updated dashboard: reports/dashboard.html ({report_run['run_id']})")


if __name__ == "__main__":
    main()
