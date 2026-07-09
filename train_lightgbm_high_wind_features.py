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
MODEL_DIR = DATA_DIR / "lightgbm_high_wind_features_models"
OUTPUT_PATH = DATA_DIR / "lightgbm_high_wind_features_submit.csv"
VALIDATION_PREDICTIONS_PATH = MODEL_DIR / "validation_predictions.csv"
MODEL_VERSION = "lightgbm_high_wind_features_v1"
RUN_ID = "lightgbm_high_wind_features"

TARGET_COLS = ["kpx_group_1", "kpx_group_2", "kpx_group_3"]
CAPACITY_KWH = {
    "kpx_group_1": 21600,
    "kpx_group_2": 21600,
    "kpx_group_3": 21000,
}
VALID_START = pd.Timestamp("2024-01-01 01:00:00")
RANDOM_STATE = 42
HIGH_WIND_THRESHOLDS = [15, 18, 20, 21, 22]


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig")


def vector_speed(u: pd.Series, v: pd.Series) -> pd.Series:
    return np.sqrt(u.astype(float) ** 2 + v.astype(float) ** 2)


def add_high_wind_features(df: pd.DataFrame, prefix: str) -> tuple[pd.DataFrame, list[str]]:
    out = df.copy()
    wind_speed_cols: list[str] = []

    if prefix == "gfs":
        out["ws80"] = vector_speed(out["heightAboveGround_80_u"], out["heightAboveGround_80_v"])
        out["ws100"] = vector_speed(out["heightAboveGround_100_100u"], out["heightAboveGround_100_100v"])
        out["gust_minus_ws100"] = out["surface_0_gust"].astype(float) - out["ws100"]
        wind_speed_cols.extend(["ws80", "ws100"])
    elif prefix == "ldaps":
        out["u50_mean"] = (
            out["heightAboveGround_50_50MUmax"].astype(float) + out["heightAboveGround_50_50MUmin"].astype(float)
        ) / 2
        out["v50_mean"] = (
            out["heightAboveGround_50_50MVmax"].astype(float) + out["heightAboveGround_50_50MVmin"].astype(float)
        ) / 2
        out["ws50"] = vector_speed(out["u50_mean"], out["v50_mean"])
        wind_speed_cols.append("ws50")

    for col in wind_speed_cols:
        for threshold in HIGH_WIND_THRESHOLDS:
            out[f"{col}_high_wind_flag_{threshold}"] = (out[col] >= threshold).astype(int)
            out[f"{col}_high_wind_excess_{threshold}"] = np.maximum(out[col] - threshold, 0)

    if prefix == "gfs":
        for threshold in HIGH_WIND_THRESHOLDS:
            out[f"gust_high_wind_flag_{threshold}"] = (out["surface_0_gust"].astype(float) >= threshold).astype(int)
            out[f"gust_high_wind_excess_{threshold}"] = np.maximum(out["surface_0_gust"].astype(float) - threshold, 0)

    return out, wind_speed_cols


def aggregate_weather(df: pd.DataFrame, prefix: str) -> pd.DataFrame:
    df = df.copy()
    df["forecast_kst_dtm"] = pd.to_datetime(df["forecast_kst_dtm"])
    df, wind_speed_cols = add_high_wind_features(df, prefix)

    drop_cols = {"forecast_kst_dtm", "data_available_kst_dtm", "grid_id", "latitude", "longitude"}
    value_cols = [
        col
        for col in df.columns
        if col not in drop_cols
        and "_high_wind_flag_" not in col
        and "_high_wind_excess_" not in col
        and not col.startswith("gust_high_wind_")
    ]
    agg = df.groupby("forecast_kst_dtm", sort=True)[value_cols].mean()
    agg.columns = [f"{prefix}_{col}_mean" for col in agg.columns]

    grouped = df.groupby("forecast_kst_dtm", sort=True)
    extra_frames = []
    for col in wind_speed_cols:
        stats = grouped[col].agg(
            max="max",
            std="std",
            p90=lambda values: values.quantile(0.90),
        )
        stats.columns = [f"{prefix}_{col}_{stat}" for stat in stats.columns]
        extra_frames.append(stats)

        for threshold in HIGH_WIND_THRESHOLDS:
            flag_col = f"{col}_high_wind_flag_{threshold}"
            excess_col = f"{col}_high_wind_excess_{threshold}"
            high_wind = grouped.agg(
                **{
                    f"{prefix}_{col}_high_wind_flag_{threshold}": (flag_col, "max"),
                    f"{prefix}_{col}_high_wind_grid_ratio_{threshold}": (flag_col, "mean"),
                    f"{prefix}_{col}_high_wind_grid_count_{threshold}": (flag_col, "sum"),
                    f"{prefix}_{col}_high_wind_excess_{threshold}_mean": (excess_col, "mean"),
                    f"{prefix}_{col}_high_wind_excess_{threshold}_max": (excess_col, "max"),
                }
            )
            high_wind[f"{prefix}_{col}_cutout_risk_score_{threshold}"] = (
                high_wind[f"{prefix}_{col}_high_wind_grid_ratio_{threshold}"]
                * high_wind[f"{prefix}_{col}_high_wind_excess_{threshold}_mean"]
            )
            extra_frames.append(high_wind)

    if prefix == "gfs":
        gust_stats = grouped["gust_minus_ws100"].agg(
            max="max",
            std="std",
            p90=lambda values: values.quantile(0.90),
        )
        gust_stats.columns = [f"{prefix}_gust_minus_ws100_{stat}" for stat in gust_stats.columns]
        extra_frames.append(gust_stats)
        for threshold in HIGH_WIND_THRESHOLDS:
            flag_col = f"gust_high_wind_flag_{threshold}"
            excess_col = f"gust_high_wind_excess_{threshold}"
            gust = grouped.agg(
                **{
                    f"{prefix}_gust_high_flag_{threshold}": (flag_col, "max"),
                    f"{prefix}_gust_high_grid_ratio_{threshold}": (flag_col, "mean"),
                    f"{prefix}_gust_high_grid_count_{threshold}": (flag_col, "sum"),
                    f"{prefix}_gust_high_excess_{threshold}_mean": (excess_col, "mean"),
                }
            )
            extra_frames.append(gust)

    if extra_frames:
        agg = agg.join(extra_frames)
    return agg.reset_index()


def add_generic_high_wind_aliases(weather: pd.DataFrame) -> pd.DataFrame:
    weather = weather.copy()
    for threshold in HIGH_WIND_THRESHOLDS:
        flag_cols = [
            col
            for col in weather.columns
            if col.endswith(f"_high_wind_flag_{threshold}") and not col.startswith("high_wind_flag_")
        ]
        ratio_cols = [
            col
            for col in weather.columns
            if col.endswith(f"_high_wind_grid_ratio_{threshold}") and not col.startswith("high_wind_grid_ratio_")
        ]
        count_cols = [
            col
            for col in weather.columns
            if col.endswith(f"_high_wind_grid_count_{threshold}") and not col.startswith("high_wind_grid_count_")
        ]
        excess_cols = [
            col
            for col in weather.columns
            if col.endswith(f"_high_wind_excess_{threshold}_mean")
            and not col.startswith("high_wind_excess_")
        ]
        risk_cols = [
            col
            for col in weather.columns
            if col.endswith(f"_cutout_risk_score_{threshold}") and not col.startswith("cutout_risk_score_")
        ]
        if flag_cols:
            weather[f"high_wind_flag_{threshold}"] = weather[flag_cols].max(axis=1)
        if ratio_cols:
            weather[f"high_wind_grid_ratio_{threshold}"] = weather[ratio_cols].max(axis=1)
        if count_cols:
            weather[f"high_wind_grid_count_{threshold}"] = weather[count_cols].max(axis=1)
        if excess_cols:
            weather[f"high_wind_excess_{threshold}"] = weather[excess_cols].max(axis=1)
        if risk_cols:
            weather[f"cutout_risk_score_{threshold}"] = weather[risk_cols].max(axis=1)

    aliases = {
        "high_wind_grid_ratio": "high_wind_grid_ratio_18",
        "high_wind_grid_count": "high_wind_grid_count_18",
        "cutout_risk_score": "cutout_risk_score_18",
        "group3_cutout_risk_score": "cutout_risk_score_21",
        "gust_high_flag": "gfs_gust_high_flag_18",
        "gust_minus_mean_wind": "gfs_gust_minus_ws100_mean",
        "gust_minus_mean_wind_max": "gfs_gust_minus_ws100_max",
        "gust_minus_mean_wind_p90": "gfs_gust_minus_ws100_p90",
    }
    for alias, source in aliases.items():
        if source in weather.columns:
            weather[alias] = weather[source]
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
    train_weather = add_generic_high_wind_aliases(train_weather)
    test_weather = add_generic_high_wind_aliases(test_weather)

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
    return """이 run은 `lightgbm_initial`을 기본 틀로 유지하고 고풍속/cut-out risk feature만 추가한 비교 실험입니다.

기본 구조:
- `kpx_group_1`, `kpx_group_2`, `kpx_group_3`별로 독립적인 LightGBM 회귀 모델 3개를 학습합니다.
- validation split, median imputer, 최종 전체 label 재학습, 설비용량 clip 방식은 `lightgbm_initial`과 동일합니다.
- target은 발전량 원값 kWh입니다.

추가한 고풍속 feature:
- GFS 80m/100m U,V와 LDAPS 50m max/min U,V에서 풍속 magnitude를 계산했습니다.
- 15, 18, 20, 21, 22m/s threshold별 `high_wind_flag`, `high_wind_grid_ratio`, `high_wind_grid_count`, `high_wind_excess`, `cutout_risk_score`를 생성했습니다.
- `high_wind_grid_ratio`, `high_wind_grid_count`, `cutout_risk_score`는 18m/s 기준 공통 alias입니다.
- `group3_cutout_risk_score`는 그룹 3의 21m/s 이상 고풍속 발전 저하 인사이트를 확인하기 위한 21m/s 기준 risk alias입니다.
- GFS gust가 있는 경우 `gust_high_flag`, `gust_minus_mean_wind`, `gust_minus_mean_wind_max`, `gust_minus_mean_wind_p90`를 추가했습니다.

실험 의도:
- 그룹 1~3 모두 18m/s 이상에서 발전량이 낮아지는 패턴을 threshold flag, grid ratio/count, 초과량으로 직접 제공합니다.
- 그룹 3이 21m/s 이상 풍속에서 거의 발전하지 못한다는 인사이트를 `group3_cutout_risk_score`와 21/22m/s threshold feature로 반영합니다.
- hidden test 정답이나 SCADA test 값은 사용하지 않고, LDAPS/GFS 예보 feature만 사용합니다.

생성 산출물:
- 제출 파일: `open/lightgbm_high_wind_features_submit.csv`
- 모델 디렉터리: `open/lightgbm_high_wind_features_models`
- validation metrics: `open/lightgbm_high_wind_features_models/validation_metrics.csv`
- validation residuals: `open/lightgbm_high_wind_features_models/validation_predictions.csv`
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
        run_name="LightGBM High Wind Features",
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
