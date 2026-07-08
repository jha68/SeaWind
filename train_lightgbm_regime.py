from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer

from analyze_weather_regime_classifier import (
    CAPACITY_KWH,
    GFS_NEARBY_GRIDS,
    GROUP_ID,
    LDAPS_NEARBY_GRIDS,
    REGIME_ORDER,
    TARGET_COLS,
    VALID_START,
    add_weather_cross_features,
    aggregate_weather,
    build_dataset as build_regime_dataset,
    calendar_features,
    read_csv,
    spatial_features,
)


DATA_DIR = Path("open")
TRAIN_DIR = DATA_DIR / "train"
TEST_DIR = DATA_DIR / "test"
MODEL_DIR = DATA_DIR / "lightgbm_regime_models"
OUTPUT_PATH = DATA_DIR / "lightgbm_regime_submit.csv"
VALIDATION_METRICS_PATH = MODEL_DIR / "validation_metrics.csv"
VALIDATION_PREDICTIONS_PATH = MODEL_DIR / "validation_predictions.csv"
MODEL_VERSION = "lightgbm_regime_v1"
RUN_ID = "lightgbm_regime"
RANDOM_STATE = 42


def build_base_frames() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    train_labels = read_csv(TRAIN_DIR / "train_labels.csv")
    sample_submission = read_csv(DATA_DIR / "sample_submission.csv")
    train_labels["kst_dtm"] = pd.to_datetime(train_labels["kst_dtm"])
    sample_submission["forecast_kst_dtm"] = pd.to_datetime(sample_submission["forecast_kst_dtm"])

    ldaps_train = read_csv(TRAIN_DIR / "ldaps_train.csv")
    gfs_train = read_csv(TRAIN_DIR / "gfs_train.csv")
    ldaps_test = read_csv(TEST_DIR / "ldaps_test.csv")
    gfs_test = read_csv(TEST_DIR / "gfs_test.csv")

    train_weather = aggregate_weather(ldaps_train, "ldaps", "ldaps").merge(
        aggregate_weather(gfs_train, "gfs", "gfs"), on="forecast_kst_dtm", how="inner"
    )
    test_weather = aggregate_weather(ldaps_test, "ldaps", "ldaps").merge(
        aggregate_weather(gfs_test, "gfs", "gfs"), on="forecast_kst_dtm", how="inner"
    )
    train_weather = add_weather_cross_features(train_weather)
    test_weather = add_weather_cross_features(test_weather)

    train_base = train_labels.rename(columns={"kst_dtm": "forecast_kst_dtm"})
    train_df = train_base.merge(train_weather, on="forecast_kst_dtm", how="left")
    test_df = sample_submission[["forecast_id", "forecast_kst_dtm"]].merge(
        test_weather, on="forecast_kst_dtm", how="left"
    )

    if train_df.drop(columns=["forecast_kst_dtm", *TARGET_COLS]).isna().all(axis=1).any():
        raise ValueError("Some training timestamps did not match aggregated weather features.")
    if test_df.drop(columns=["forecast_id", "forecast_kst_dtm"]).isna().all(axis=1).any():
        raise ValueError("Some test timestamps did not match aggregated weather features.")

    train_spatial: dict[str, pd.DataFrame] = {}
    test_spatial: dict[str, pd.DataFrame] = {}
    for target in TARGET_COLS:
        train_spatial[target] = spatial_features(ldaps_train, "ldaps", "ldaps", target).merge(
            spatial_features(gfs_train, "gfs", "gfs", target), on="forecast_kst_dtm", how="left"
        )
        test_spatial[target] = spatial_features(ldaps_test, "ldaps", "ldaps", target).merge(
            spatial_features(gfs_test, "gfs", "gfs", target), on="forecast_kst_dtm", how="left"
        )

    return train_df, test_df, train_spatial, test_spatial


def classifier_feature_frame(base_df: pd.DataFrame, spatial: pd.DataFrame, target: str) -> pd.DataFrame:
    frame = base_df.merge(spatial, on="forecast_kst_dtm", how="left")
    drop_cols = {"forecast_id", "forecast_kst_dtm", *TARGET_COLS}
    numeric = frame.drop(columns=[col for col in drop_cols if col in frame.columns])
    numeric = numeric.select_dtypes(include=[np.number])
    features = pd.concat(
        [
            calendar_features(frame["forecast_kst_dtm"]).reset_index(drop=True),
            numeric.reset_index(drop=True),
        ],
        axis=1,
    )
    features["group_id"] = GROUP_ID[target]
    features["group_capacity"] = CAPACITY_KWH[target]
    return features


def fit_regime_classifier(
    regime_data: pd.DataFrame,
    feature_cols: list[str],
    fit_mask: pd.Series,
    n_estimators: int = 250,
) -> tuple[lgb.LGBMClassifier, SimpleImputer]:
    class_to_id = {name: idx for idx, name in enumerate(REGIME_ORDER)}
    train = regime_data.loc[fit_mask].copy()
    train["class_id"] = train["dominant_regime"].map(class_to_id)
    train = train[train["class_id"].notna()]
    if train["class_id"].nunique() < 2:
        raise ValueError("Regime classifier needs at least two SCADA-derived classes in the fit period.")

    x_train = train[feature_cols]
    y_train = train["class_id"].to_numpy(dtype=int)
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    x_train_imp = pd.DataFrame(imputer.fit_transform(x_train), columns=feature_cols, index=x_train.index)

    model = lgb.LGBMClassifier(
        objective="multiclass",
        num_class=len(REGIME_ORDER),
        n_estimators=n_estimators,
        learning_rate=0.04,
        num_leaves=63,
        max_depth=-1,
        min_child_samples=40,
        subsample=0.9,
        subsample_freq=1,
        colsample_bytree=0.85,
        reg_alpha=0.05,
        reg_lambda=0.8,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
        force_col_wise=True,
        verbosity=-1,
    )
    model.fit(x_train_imp, y_train)
    return model, imputer


def predict_regime_features(
    base_df: pd.DataFrame,
    spatial: pd.DataFrame,
    target: str,
    model: lgb.LGBMClassifier,
    imputer: SimpleImputer,
    feature_cols: list[str],
) -> pd.DataFrame:
    features = classifier_feature_frame(base_df, spatial, target).reindex(columns=feature_cols)
    x_imp = pd.DataFrame(imputer.transform(features), columns=feature_cols, index=features.index)
    raw_proba = np.asarray(model.predict_proba(x_imp))

    out = pd.DataFrame(index=base_df.index)
    proba_cols = []
    for regime in REGIME_ORDER:
        col = f"regime_proba_{regime}"
        out[col] = 0.0
        proba_cols.append(col)

    for proba_idx, class_id in enumerate(model.classes_):
        regime = REGIME_ORDER[int(class_id)]
        out[f"regime_proba_{regime}"] = raw_proba[:, proba_idx]

    proba = out[proba_cols].to_numpy(dtype=float)
    out["regime_pred_class_id"] = proba.argmax(axis=1)
    out["regime_pred_max_proba"] = proba.max(axis=1)
    out["regime_pred_entropy"] = -np.sum(proba * np.log(proba + 1e-12), axis=1)
    return out


def climatology_features(
    labels: pd.DataFrame,
    target: str,
    source_mask: pd.Series,
    dt_series: pd.Series,
) -> pd.DataFrame:
    capacity = CAPACITY_KWH[target]
    source = labels.loc[source_mask & labels[target].notna(), ["forecast_kst_dtm", target]].copy()
    source["cf"] = source[target] / capacity
    source["month"] = source["forecast_kst_dtm"].dt.month
    source["hour"] = source["forecast_kst_dtm"].dt.hour
    source["dayofyear"] = source["forecast_kst_dtm"].dt.dayofyear

    keys = pd.DataFrame({"forecast_kst_dtm": pd.to_datetime(dt_series)})
    keys["month"] = keys["forecast_kst_dtm"].dt.month
    keys["hour"] = keys["forecast_kst_dtm"].dt.hour
    keys["dayofyear"] = keys["forecast_kst_dtm"].dt.dayofyear

    result = keys[["forecast_kst_dtm"]].copy()
    specs = [
        (["month", "hour"], "month_hour"),
        (["dayofyear", "hour"], "doy_hour"),
        (["month"], "month"),
        (["hour"], "hour"),
    ]
    global_mean = float(source["cf"].mean()) if len(source) else 0.0
    for group_cols, name in specs:
        stats = source.groupby(group_cols)["cf"].agg(["mean", "median"]).reset_index()
        stats = stats.rename(columns={"mean": f"clim_{name}_mean", "median": f"clim_{name}_median"})
        key_values = keys[group_cols].join(keys[["forecast_kst_dtm"]])
        result = result.merge(
            key_values.merge(stats, on=group_cols, how="left")[
                ["forecast_kst_dtm", f"clim_{name}_mean", f"clim_{name}_median"]
            ],
            on="forecast_kst_dtm",
            how="left",
        )

    for col in result.columns:
        if col != "forecast_kst_dtm":
            result[col] = result[col].fillna(global_mean)
    return result.drop(columns=["forecast_kst_dtm"])


def power_features(
    base_df: pd.DataFrame,
    spatial: pd.DataFrame,
    target: str,
    labels_for_climatology: pd.DataFrame | None,
    climatology_mask: pd.Series | None,
    regime_features: pd.DataFrame,
) -> pd.DataFrame:
    frame = base_df.merge(spatial, on="forecast_kst_dtm", how="left")
    drop_cols = {"forecast_id", "forecast_kst_dtm", *TARGET_COLS}
    numeric = frame.drop(columns=[col for col in drop_cols if col in frame.columns])
    numeric = numeric.select_dtypes(include=[np.number])

    features = pd.concat(
        [
            calendar_features(frame["forecast_kst_dtm"]).reset_index(drop=True),
            numeric.reset_index(drop=True),
        ],
        axis=1,
    )
    features["group_id"] = GROUP_ID[target]
    features["group_capacity"] = CAPACITY_KWH[target]

    if labels_for_climatology is not None and climatology_mask is not None:
        clim = climatology_features(labels_for_climatology, target, climatology_mask, frame["forecast_kst_dtm"])
        features = pd.concat([features.reset_index(drop=True), clim.reset_index(drop=True)], axis=1)

    return pd.concat([features.reset_index(drop=True), regime_features.reset_index(drop=True)], axis=1)


def impute_fit_transform(
    x_fit: pd.DataFrame,
    x_valid: pd.DataFrame | None = None,
    x_test: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame | None, pd.DataFrame | None, SimpleImputer]:
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    x_fit_imp = pd.DataFrame(imputer.fit_transform(x_fit), columns=x_fit.columns, index=x_fit.index)
    x_valid_imp = None
    if x_valid is not None:
        x_valid = x_valid.reindex(columns=x_fit.columns)
        x_valid_imp = pd.DataFrame(imputer.transform(x_valid), columns=x_fit.columns, index=x_valid.index)
    x_test_imp = None
    if x_test is not None:
        x_test = x_test.reindex(columns=x_fit.columns)
        x_test_imp = pd.DataFrame(imputer.transform(x_test), columns=x_fit.columns, index=x_test.index)
    return x_fit_imp, x_valid_imp, x_test_imp, imputer


def make_lgb(n_estimators: int) -> lgb.LGBMRegressor:
    return lgb.LGBMRegressor(
        objective="regression_l1",
        metric="mae",
        boosting_type="gbdt",
        n_estimators=n_estimators,
        learning_rate=0.03,
        num_leaves=79,
        max_depth=-1,
        min_child_samples=35,
        subsample=0.9,
        subsample_freq=1,
        colsample_bytree=0.85,
        reg_alpha=0.05,
        reg_lambda=0.8,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        force_col_wise=True,
        verbosity=-1,
    )


def best_iteration(model: lgb.LGBMRegressor, fallback: int) -> int:
    value = getattr(model, "best_iteration_", None)
    if value is None or value <= 0:
        return fallback
    return int(value)


def official_metrics(actual: np.ndarray, prediction: np.ndarray, capacity: float) -> dict[str, Any]:
    valid = actual >= capacity * 0.10
    actual_eval = actual[valid]
    pred_eval = prediction[valid]
    if len(actual_eval) == 0:
        return {
            "official_eval_rows": 0,
            "official_nmae": None,
            "official_one_minus_nmae": None,
            "official_ficr": None,
            "official_score": None,
        }

    error_rate = np.abs(pred_eval - actual_eval) / capacity
    nmae = float(np.mean(error_rate))
    unit_price = np.select([error_rate <= 0.06, error_rate <= 0.08], [4.0, 3.0], default=0.0)
    ficr = float(np.sum(actual_eval * unit_price) / np.sum(actual_eval * 4.0))
    return {
        "official_eval_rows": int(valid.sum()),
        "official_nmae": nmae,
        "official_one_minus_nmae": float(1 - nmae),
        "official_ficr": ficr,
        "official_score": float(0.5 * (1 - nmae) + 0.5 * ficr),
    }


def validate_target(
    target: str,
    train_df: pd.DataFrame,
    train_spatial: dict[str, pd.DataFrame],
    regime_features: dict[str, pd.DataFrame],
) -> tuple[dict[str, Any], pd.DataFrame, int]:
    has_label = train_df[target].notna()
    fit_source_mask = train_df["forecast_kst_dtm"] < VALID_START
    fit_mask = has_label & fit_source_mask
    valid_mask = has_label & ~fit_source_mask
    if not fit_mask.any() or not valid_mask.any():
        raise ValueError(f"{target}: not enough labeled rows for validation.")

    features = power_features(
        train_df,
        train_spatial[target],
        target,
        train_df,
        fit_source_mask,
        regime_features[target],
    )
    x_fit, x_valid, _, _ = impute_fit_transform(features.loc[fit_mask], features.loc[valid_mask])
    y_fit = train_df.loc[fit_mask, target] / CAPACITY_KWH[target]
    y_valid = train_df.loc[valid_mask, target] / CAPACITY_KWH[target]

    model = make_lgb(2500)
    model.fit(
        x_fit,
        y_fit,
        eval_set=[(x_valid, y_valid)],
        eval_metric="mae",
        callbacks=[lgb.early_stopping(stopping_rounds=100, verbose=False)],
    )
    pred_cf = np.clip(model.predict(x_valid), 0, 1)
    actual = train_df.loc[valid_mask, target].to_numpy(dtype=float)
    prediction = pred_cf * CAPACITY_KWH[target]
    abs_error = np.abs(prediction - actual)
    rmse = float(np.sqrt(np.mean((prediction - actual) ** 2)))

    metrics = {
        "target": target,
        "train_rows": int(fit_mask.sum()),
        "valid_rows": int(valid_mask.sum()),
        "best_iteration": best_iteration(model, 2500),
        "mae": float(np.mean(abs_error)),
        "rmse": rmse,
        "normalized_mae": float(np.mean(abs_error) / CAPACITY_KWH[target]),
    }
    metrics.update(official_metrics(actual, prediction, CAPACITY_KWH[target]))

    validation_predictions = pd.DataFrame(
        {
            "forecast_kst_dtm": train_df.loc[valid_mask, "forecast_kst_dtm"].to_numpy(),
            "target": target,
            "actual": actual,
            "prediction": prediction,
            "residual": prediction - actual,
            "abs_error": abs_error,
            "error_rate": abs_error / CAPACITY_KWH[target],
            "is_official_eval": actual >= CAPACITY_KWH[target] * 0.10,
        }
    )
    validation_predictions["month"] = pd.to_datetime(validation_predictions["forecast_kst_dtm"]).dt.month
    validation_predictions["hour"] = pd.to_datetime(validation_predictions["forecast_kst_dtm"]).dt.hour
    return metrics, validation_predictions, metrics["best_iteration"]


def train_final_target(
    target: str,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    train_spatial: dict[str, pd.DataFrame],
    test_spatial: dict[str, pd.DataFrame],
    train_regime_features: dict[str, pd.DataFrame],
    test_regime_features: dict[str, pd.DataFrame],
    n_estimators: int,
) -> np.ndarray:
    all_source_mask = pd.Series(True, index=train_df.index)
    has_label = train_df[target].notna()
    if not has_label.any():
        raise ValueError(f"{target}: no labeled rows available for final training.")

    x_train = power_features(
        train_df,
        train_spatial[target],
        target,
        train_df,
        all_source_mask,
        train_regime_features[target],
    )
    x_test = power_features(
        test_df,
        test_spatial[target],
        target,
        train_df,
        all_source_mask,
        test_regime_features[target],
    )
    x_fit, _, x_test_imp, imputer = impute_fit_transform(x_train.loc[has_label], None, x_test)
    y_fit = train_df.loc[has_label, target] / CAPACITY_KWH[target]

    model = make_lgb(max(100, n_estimators))
    model.fit(x_fit, y_fit)

    target_dir = MODEL_DIR / target
    target_dir.mkdir(parents=True, exist_ok=True)
    model.booster_.save_model(target_dir / "lgb_regime.txt")
    joblib.dump(imputer, target_dir / "imputer.joblib")
    pd.Series(x_fit.columns, name="feature").to_csv(target_dir / "features.csv", index=False)

    pred_cf = np.clip(model.predict(x_test_imp), 0, 1)
    return pred_cf * CAPACITY_KWH[target]


def model_description() -> str:
    return """This run is a LightGBM-only power forecasting model with weather-derived turbine-regime features.

Model structure:
- A first-stage LightGBM multiclass classifier predicts turbine operating regime probabilities from GFS/LDAPS weather features only.
- SCADA is used only on the training period to create pseudo-labels for regimes. Hidden test prediction never uses SCADA measurements.
- The second-stage power model trains one independent LightGBM regressor per KPX group.
- The regression target is capacity factor (`generation_kWh / group_capacity_kWh`), and final predictions are multiplied by group capacity and clipped to physical capacity.

Regime features:
- `regime_proba_low_wind`
- `regime_proba_normal_ramp_up`
- `regime_proba_rated_or_saturated`
- `regime_proba_curtailment_suspected`
- `regime_proba_stopped_or_fault`
- `regime_proba_unstable_or_sensor_abnormal`
- `regime_pred_class_id`, `regime_pred_max_proba`, and `regime_pred_entropy`

Validation:
- The local validation split is time-based, not random.
- For validation, the regime classifier is fitted only on overlapping SCADA/weather rows before `2024-01-01 01:00:00`, then used to predict 2024 validation regime probabilities.
- The power model is also trained before `2024-01-01 01:00:00` and validated on 2024 rows.
- For final submission, the regime classifier and power models are retrained on all available labeled training data, then applied to the 2025 test weather period.

Base features:
- GFS/LDAPS timestamp aggregates, wind magnitude/direction/speed-power/shear features, group-specific nearby-grid features, LDAPS-GFS disagreement features, calendar features, group id/capacity, and historical climatology features.

Artifacts:
- Submission CSV: `open/lightgbm_regime_submit.csv`
- Model directory: `open/lightgbm_regime_models`
- Validation metrics: `open/lightgbm_regime_models/validation_metrics.csv`
- Validation residuals: `open/lightgbm_regime_models/validation_predictions.csv`
"""


def main() -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    train_df, test_df, train_spatial, test_spatial = build_base_frames()
    regime_data, regime_feature_cols = build_regime_dataset(TRAIN_DIR)

    print(f"train rows: {len(train_df)}")
    print(f"test rows: {len(test_df)}")
    print(f"regime classifier rows: {len(regime_data)}")
    print(f"regime classifier features: {len(regime_feature_cols)}")

    regime_fit_mask = regime_data["forecast_kst_dtm"] < VALID_START
    validation_regime_model, validation_regime_imputer = fit_regime_classifier(
        regime_data,
        regime_feature_cols,
        regime_fit_mask,
    )
    validation_regime_features = {
        target: predict_regime_features(
            train_df,
            train_spatial[target],
            target,
            validation_regime_model,
            validation_regime_imputer,
            regime_feature_cols,
        )
        for target in TARGET_COLS
    }

    validation_rows = []
    validation_prediction_rows = []
    best_by_target: dict[str, int] = {}
    for target in TARGET_COLS:
        metrics, validation_predictions, best = validate_target(
            target,
            train_df,
            train_spatial,
            validation_regime_features,
        )
        validation_rows.append(metrics)
        validation_prediction_rows.append(validation_predictions)
        best_by_target[target] = best
        print(
            f"{target}: mae={metrics['mae']:.3f}, rmse={metrics['rmse']:.3f}, "
            f"official_1_nmae={metrics['official_one_minus_nmae']:.5f}, "
            f"official_ficr={metrics['official_ficr']:.5f}, "
            f"official_score={metrics['official_score']:.5f}, best_iteration={best}"
        )

    final_regime_model, final_regime_imputer = fit_regime_classifier(
        regime_data,
        regime_feature_cols,
        pd.Series(True, index=regime_data.index),
    )
    final_train_regime_features = {
        target: predict_regime_features(
            train_df,
            train_spatial[target],
            target,
            final_regime_model,
            final_regime_imputer,
            regime_feature_cols,
        )
        for target in TARGET_COLS
    }
    final_test_regime_features = {
        target: predict_regime_features(
            test_df,
            test_spatial[target],
            target,
            final_regime_model,
            final_regime_imputer,
            regime_feature_cols,
        )
        for target in TARGET_COLS
    }

    final_regime_model.booster_.save_model(MODEL_DIR / "regime_classifier.txt")
    joblib.dump(final_regime_imputer, MODEL_DIR / "regime_classifier_imputer.joblib")
    pd.Series(regime_feature_cols, name="feature").to_csv(MODEL_DIR / "regime_classifier_features.csv", index=False)

    submission = read_csv(DATA_DIR / "sample_submission.csv")
    for target in TARGET_COLS:
        submission[target] = train_final_target(
            target,
            train_df,
            test_df,
            train_spatial,
            test_spatial,
            final_train_regime_features,
            final_test_regime_features,
            best_by_target[target],
        )

    if submission[TARGET_COLS].isna().any().any():
        raise ValueError("Submission contains NaN predictions.")
    for target in TARGET_COLS:
        if (submission[target] < 0).any() or (submission[target] > CAPACITY_KWH[target]).any():
            raise ValueError(f"{target}: predictions exceed clipping bounds.")

    pd.DataFrame(validation_rows).to_csv(VALIDATION_METRICS_PATH, index=False)
    pd.concat(validation_prediction_rows, ignore_index=True).to_csv(
        VALIDATION_PREDICTIONS_PATH,
        index=False,
        encoding="utf-8-sig",
    )
    metadata = {
        "model_version": MODEL_VERSION,
        "run_id": RUN_ID,
        "valid_start": VALID_START.strftime("%Y-%m-%d %H:%M:%S"),
        "best_iterations": best_by_target,
        "regime_classifier_train_rows_for_validation": int(regime_fit_mask.sum()),
        "regime_classifier_train_rows_for_final": int(len(regime_data)),
        "regime_classifier_feature_count": int(len(regime_feature_cols)),
        "regime_classes": REGIME_ORDER,
        "ldaps_nearby_grids": LDAPS_NEARBY_GRIDS,
        "gfs_nearby_grids": GFS_NEARBY_GRIDS,
    }
    (MODEL_DIR / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    submission.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")

    from report_results import create_run_report

    run = create_run_report(
        run_name="LightGBM Regime",
        model_name="LightGBM Regime",
        model_version=MODEL_VERSION,
        model_description=model_description(),
        run_id=RUN_ID,
        prediction_path=OUTPUT_PATH,
        validation_metrics_path=VALIDATION_METRICS_PATH,
        validation_predictions_path=VALIDATION_PREDICTIONS_PATH,
    )
    print(f"Saved submission: {OUTPUT_PATH}")
    print(f"Updated dashboard: reports/dashboard.html ({run['run_id']})")
    print(submission.head().to_string(index=False))


if __name__ == "__main__":
    main()
