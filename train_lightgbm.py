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
MODEL_DIR = DATA_DIR / "lightgbm_models"
OUTPUT_PATH = DATA_DIR / "lightgbm_submit.csv"
VALIDATION_PREDICTIONS_PATH = MODEL_DIR / "validation_predictions.csv"
MODEL_VERSION = "lightgbm_initial_v1"

TARGET_COLS = ["kpx_group_1", "kpx_group_2", "kpx_group_3"]
CAPACITY_KWH = {
    "kpx_group_1": 21600,
    "kpx_group_2": 21600,
    "kpx_group_3": 21000,
}
VALID_START = pd.Timestamp("2024-01-01 01:00:00")
RANDOM_STATE = 42


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig")


def aggregate_weather(df: pd.DataFrame, prefix: str) -> pd.DataFrame:
    df = df.copy()
    df["forecast_kst_dtm"] = pd.to_datetime(df["forecast_kst_dtm"])

    drop_cols = {"forecast_kst_dtm", "data_available_kst_dtm", "grid_id", "latitude", "longitude"}
    value_cols = [col for col in df.columns if col not in drop_cols]
    agg = df.groupby("forecast_kst_dtm", sort=True)[value_cols].mean()
    agg.columns = [f"{prefix}_{col}_mean" for col in agg.columns]
    return agg.reset_index()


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
        run_name="LightGBM",
        model_name="LightGBM",
        model_version=MODEL_VERSION,
        prediction_path=OUTPUT_PATH,
        validation_metrics_path=MODEL_DIR / "validation_metrics.csv",
        validation_predictions_path=VALIDATION_PREDICTIONS_PATH,
    )
    print(f"Updated dashboard: reports/dashboard.html ({report_run['run_id']})")


if __name__ == "__main__":
    main()
