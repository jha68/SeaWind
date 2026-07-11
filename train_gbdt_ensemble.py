from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.impute import SimpleImputer

from accelerator_config import catboost_accelerator_params


DATA_DIR = Path("open")
TRAIN_DIR = DATA_DIR / "train"
TEST_DIR = DATA_DIR / "test"
MODEL_DIR = DATA_DIR / "gbdt_ensemble_models"
OUTPUT_PATH = DATA_DIR / "gbdt_ensemble_submit.csv"
VALIDATION_PREDICTIONS_PATH = MODEL_DIR / "validation_predictions.csv"
VALIDATION_METRICS_PATH = MODEL_DIR / "validation_metrics.csv"
MODEL_VERSION = "gbdt_ensemble_v1"

TARGET_COLS = ["kpx_group_1", "kpx_group_2", "kpx_group_3"]
CAPACITY_KWH = {
    "kpx_group_1": 21600,
    "kpx_group_2": 21600,
    "kpx_group_3": 21000,
}
GROUP_ID = {"kpx_group_1": 1, "kpx_group_2": 2, "kpx_group_3": 3}
LDAPS_NEARBY_GRIDS = {
    "kpx_group_1": [5, 6, 10, 11],
    "kpx_group_2": [6, 11, 7, 12],
    "kpx_group_3": [12, 11, 16, 7],
}
GFS_NEARBY_GRIDS = {
    "kpx_group_1": [5],
    "kpx_group_2": [5],
    "kpx_group_3": [5],
}
VALID_START = pd.Timestamp("2024-01-01 01:00:00")
RANDOM_STATE = 42
EPS = 1e-6

GROUP_MODEL_WEIGHTS = {
    "lgb_l1": 0.50,
    "lgb_l2": 0.25,
    "cat_mae": 0.25,
}
FINAL_GROUP_WEIGHT = 0.70
FINAL_SHARED_WEIGHT = 0.30

KEY_SPATIAL_COLS = [
    "ws10",
    "ws10_pow2",
    "ws10_pow3",
    "ws50",
    "ws50_pow2",
    "ws50_pow3",
    "ws80",
    "ws80_pow2",
    "ws80_pow3",
    "ws100",
    "ws100_pow2",
    "ws100_pow3",
    "shear_10_50",
    "shear_10_100",
    "shear_80_100",
    "surface_0_gust",
]


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig")


def safe_norm(u: pd.Series, v: pd.Series) -> pd.Series:
    return np.sqrt(u.astype(float) ** 2 + v.astype(float) ** 2)


def add_wind_features(df: pd.DataFrame, source: str) -> pd.DataFrame:
    out = df.copy()

    if {"heightAboveGround_10_10u", "heightAboveGround_10_10v"}.issubset(out.columns):
        out["ws10"] = safe_norm(out["heightAboveGround_10_10u"], out["heightAboveGround_10_10v"])
        out["ws10_pow2"] = out["ws10"] ** 2
        out["ws10_pow3"] = np.clip(out["ws10"], 0, 25) ** 3
        out["wd10_sin"] = out["heightAboveGround_10_10v"] / (out["ws10"] + EPS)
        out["wd10_cos"] = out["heightAboveGround_10_10u"] / (out["ws10"] + EPS)

    if source == "ldaps":
        u50_cols = {"heightAboveGround_50_50MUmax", "heightAboveGround_50_50MUmin"}
        v50_cols = {"heightAboveGround_50_50MVmax", "heightAboveGround_50_50MVmin"}
        if u50_cols.issubset(out.columns) and v50_cols.issubset(out.columns):
            out["u50_mean"] = (
                out["heightAboveGround_50_50MUmax"] + out["heightAboveGround_50_50MUmin"]
            ) / 2
            out["v50_mean"] = (
                out["heightAboveGround_50_50MVmax"] + out["heightAboveGround_50_50MVmin"]
            ) / 2
            out["ws50"] = safe_norm(out["u50_mean"], out["v50_mean"])
            out["ws50_pow2"] = out["ws50"] ** 2
            out["ws50_pow3"] = np.clip(out["ws50"], 0, 25) ** 3
            out["wd50_sin"] = out["v50_mean"] / (out["ws50"] + EPS)
            out["wd50_cos"] = out["u50_mean"] / (out["ws50"] + EPS)
            if "ws10" in out.columns:
                out["shear_10_50"] = out["ws50"] - out["ws10"]

    if source == "gfs":
        if {"heightAboveGround_80_u", "heightAboveGround_80_v"}.issubset(out.columns):
            out["ws80"] = safe_norm(out["heightAboveGround_80_u"], out["heightAboveGround_80_v"])
            out["ws80_pow2"] = out["ws80"] ** 2
            out["ws80_pow3"] = np.clip(out["ws80"], 0, 25) ** 3
            out["wd80_sin"] = out["heightAboveGround_80_v"] / (out["ws80"] + EPS)
            out["wd80_cos"] = out["heightAboveGround_80_u"] / (out["ws80"] + EPS)
        if {"heightAboveGround_100_100u", "heightAboveGround_100_100v"}.issubset(out.columns):
            out["ws100"] = safe_norm(out["heightAboveGround_100_100u"], out["heightAboveGround_100_100v"])
            out["ws100_pow2"] = out["ws100"] ** 2
            out["ws100_pow3"] = np.clip(out["ws100"], 0, 25) ** 3
            out["wd100_sin"] = out["heightAboveGround_100_100v"] / (out["ws100"] + EPS)
            out["wd100_cos"] = out["heightAboveGround_100_100u"] / (out["ws100"] + EPS)
            if "ws10" in out.columns:
                out["shear_10_100"] = out["ws100"] - out["ws10"]
            if "ws80" in out.columns:
                out["shear_80_100"] = out["ws100"] - out["ws80"]

    return out


def calendar_features(dt_series: pd.Series) -> pd.DataFrame:
    dt = pd.to_datetime(dt_series)
    out = pd.DataFrame(index=dt.index)
    out["month"] = dt.dt.month
    out["day"] = dt.dt.day
    out["hour"] = dt.dt.hour
    out["dayofweek"] = dt.dt.dayofweek
    out["dayofyear"] = dt.dt.dayofyear
    out["is_weekend"] = dt.dt.dayofweek.isin([5, 6]).astype(int)
    out["hour_sin"] = np.sin(2 * np.pi * out["hour"] / 24)
    out["hour_cos"] = np.cos(2 * np.pi * out["hour"] / 24)
    out["month_sin"] = np.sin(2 * np.pi * out["month"] / 12)
    out["month_cos"] = np.cos(2 * np.pi * out["month"] / 12)
    out["doy_sin"] = np.sin(2 * np.pi * out["dayofyear"] / 366)
    out["doy_cos"] = np.cos(2 * np.pi * out["dayofyear"] / 366)
    return out


def flatten_columns(df: pd.DataFrame, prefix: str) -> pd.DataFrame:
    df.columns = [
        "forecast_kst_dtm" if col[0] == "forecast_kst_dtm" else f"{prefix}_{col[0]}_{col[1]}"
        for col in df.columns
    ]
    return df


def aggregate_weather(df: pd.DataFrame, prefix: str, source: str) -> pd.DataFrame:
    weather = add_wind_features(df, source)
    weather["forecast_kst_dtm"] = pd.to_datetime(weather["forecast_kst_dtm"])
    weather["data_available_kst_dtm"] = pd.to_datetime(weather["data_available_kst_dtm"])
    weather["forecast_horizon_h"] = (
        weather["forecast_kst_dtm"] - weather["data_available_kst_dtm"]
    ).dt.total_seconds() / 3600

    drop_cols = {"forecast_kst_dtm", "data_available_kst_dtm", "grid_id", "latitude", "longitude"}
    value_cols = [col for col in weather.columns if col not in drop_cols]
    value_cols = [col for col in value_cols if pd.api.types.is_numeric_dtype(weather[col])]
    agg = weather.groupby("forecast_kst_dtm", sort=True)[value_cols].agg(["mean", "std", "min", "max"])
    return flatten_columns(agg.reset_index(), prefix)


def spatial_features(df: pd.DataFrame, prefix: str, source: str, target: str) -> pd.DataFrame:
    weather = add_wind_features(df, source)
    weather["forecast_kst_dtm"] = pd.to_datetime(weather["forecast_kst_dtm"])
    nearby = LDAPS_NEARBY_GRIDS[target] if source == "ldaps" else GFS_NEARBY_GRIDS[target]
    part = weather[weather["grid_id"].isin(nearby)].copy()
    cols = [col for col in KEY_SPATIAL_COLS if col in part.columns]
    if not cols:
        return pd.DataFrame({"forecast_kst_dtm": sorted(weather["forecast_kst_dtm"].unique())})

    agg = part.groupby("forecast_kst_dtm", sort=True)[cols].agg(["mean", "std", "min", "max"])
    agg = flatten_columns(agg.reset_index(), f"{prefix}_{target}_near")

    pivot_cols = [col for col in cols if col.startswith("ws") or col.startswith("shear")]
    pivot_cols = pivot_cols[:8]
    for col in pivot_cols:
        pivot = part.pivot_table(index="forecast_kst_dtm", columns="grid_id", values=col, aggfunc="mean")
        pivot = pivot.rename(columns={grid: f"{prefix}_{target}_grid{int(grid)}_{col}" for grid in pivot.columns})
        agg = agg.merge(pivot.reset_index(), on="forecast_kst_dtm", how="left")

    if len(nearby) >= 2 and "ws50" in pivot_cols:
        first, second = nearby[0], nearby[1]
        a = f"{prefix}_{target}_grid{first}_ws50"
        b = f"{prefix}_{target}_grid{second}_ws50"
        if a in agg.columns and b in agg.columns:
            agg[f"{prefix}_{target}_grid{first}_minus_grid{second}_ws50"] = agg[a] - agg[b]

    return agg


def add_weather_cross_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    pairs = [
        ("ldaps_ws50_mean", "gfs_ws100_mean", "ldaps50_minus_gfs100"),
        ("ldaps_ws10_mean", "gfs_ws10_mean", "ldaps10_minus_gfs10"),
        ("ldaps_ws50_pow3_mean", "gfs_ws100_pow3_mean", "ldaps50pow3_minus_gfs100pow3"),
    ]
    for left, right, name in pairs:
        if left in out.columns and right in out.columns:
            out[name] = out[left] - out[right]
            out[f"{name}_ratio"] = out[left] / (out[right] + 1e-3)
    return out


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
        result = result.merge(keys[group_cols].join(keys[["forecast_kst_dtm"]]).merge(
            stats, on=group_cols, how="left"
        )[["forecast_kst_dtm", f"clim_{name}_mean", f"clim_{name}_median"]], on="forecast_kst_dtm", how="left")

    for col in result.columns:
        if col != "forecast_kst_dtm":
            result[col] = result[col].fillna(global_mean)
    return result.drop(columns=["forecast_kst_dtm"])


def target_features(
    train_or_test: pd.DataFrame,
    spatial: pd.DataFrame,
    target: str,
    labels_for_climatology: pd.DataFrame | None,
    climatology_mask: pd.Series | None,
    is_test: bool,
) -> pd.DataFrame:
    frame = train_or_test.merge(spatial, on="forecast_kst_dtm", how="left")
    drop_cols = ["forecast_kst_dtm", *TARGET_COLS]
    if is_test:
        drop_cols = ["forecast_id", "forecast_kst_dtm"]

    features = pd.concat(
        [
            calendar_features(frame["forecast_kst_dtm"]),
            frame.drop(columns=[col for col in drop_cols if col in frame.columns]),
        ],
        axis=1,
    )
    features["group_id"] = GROUP_ID[target]
    features["group_capacity"] = CAPACITY_KWH[target]

    if labels_for_climatology is not None and climatology_mask is not None:
        clim = climatology_features(labels_for_climatology, target, climatology_mask, frame["forecast_kst_dtm"])
        features = pd.concat([features.reset_index(drop=True), clim.reset_index(drop=True)], axis=1)

    return features


def impute_fit_transform(
    x_fit: pd.DataFrame,
    x_valid: pd.DataFrame | None = None,
    x_test: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame | None, pd.DataFrame | None, SimpleImputer]:
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    x_fit_imp = pd.DataFrame(imputer.fit_transform(x_fit), columns=x_fit.columns, index=x_fit.index)
    x_valid_imp = None
    if x_valid is not None:
        x_valid_imp = pd.DataFrame(imputer.transform(x_valid), columns=x_valid.columns, index=x_valid.index)
    x_test_imp = None
    if x_test is not None:
        x_test_imp = pd.DataFrame(imputer.transform(x_test), columns=x_test.columns, index=x_test.index)
    return x_fit_imp, x_valid_imp, x_test_imp, imputer


def make_lgb(objective: str, n_estimators: int) -> lgb.LGBMRegressor:
    return lgb.LGBMRegressor(
        objective=objective,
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


def make_cat(iterations: int) -> CatBoostRegressor:
    return CatBoostRegressor(
        loss_function="MAE",
        eval_metric="MAE",
        iterations=iterations,
        learning_rate=0.035,
        depth=6,
        l2_leaf_reg=6.0,
        random_seed=RANDOM_STATE,
        verbose=False,
        allow_writing_files=False,
        thread_count=-1,
        **catboost_accelerator_params(),
    )


def best_iterations(model: Any, fallback: int) -> int:
    value = getattr(model, "best_iteration_", None)
    if value is None and hasattr(model, "get_best_iteration"):
        value = model.get_best_iteration()
    if value is None or value <= 0:
        return fallback
    return int(value)


def official_metrics(actual: np.ndarray, prediction: np.ndarray, capacity: int) -> dict[str, Any]:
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


def blend_group_predictions(preds: dict[str, np.ndarray]) -> np.ndarray:
    total = np.zeros_like(next(iter(preds.values())), dtype=float)
    for name, weight in GROUP_MODEL_WEIGHTS.items():
        total += weight * preds[name]
    return total


def train_shared_validation(
    train_df: pd.DataFrame,
    train_spatial: dict[str, pd.DataFrame],
) -> tuple[lgb.LGBMRegressor, SimpleImputer, dict[str, np.ndarray], int]:
    fit_parts = []
    valid_parts = []
    y_fit = []
    y_valid = []
    valid_index: dict[str, pd.Index] = {}
    fit_source_mask = train_df["forecast_kst_dtm"] < VALID_START

    for target in TARGET_COLS:
        has_label = train_df[target].notna()
        fit_mask = has_label & fit_source_mask
        valid_mask = has_label & ~fit_source_mask
        features = target_features(train_df, train_spatial[target], target, train_df, fit_source_mask, False)
        fit_parts.append(features.loc[fit_mask])
        valid_parts.append(features.loc[valid_mask])
        y_fit.append(train_df.loc[fit_mask, target] / CAPACITY_KWH[target])
        y_valid.append(train_df.loc[valid_mask, target] / CAPACITY_KWH[target])
        valid_index[target] = train_df.index[valid_mask]

    x_fit = pd.concat(fit_parts, ignore_index=True)
    x_valid = pd.concat(valid_parts, ignore_index=True)
    y_fit_s = pd.concat(y_fit, ignore_index=True)
    y_valid_s = pd.concat(y_valid, ignore_index=True)
    x_fit_imp, x_valid_imp, _, imputer = impute_fit_transform(x_fit, x_valid)

    model = make_lgb("regression_l1", 2500)
    model.fit(
        x_fit_imp,
        y_fit_s,
        eval_set=[(x_valid_imp, y_valid_s)],
        eval_metric="mae",
        callbacks=[lgb.early_stopping(stopping_rounds=100, verbose=False)],
    )
    valid_pred_all = np.clip(model.predict(x_valid_imp), 0, 1)

    shared_valid: dict[str, np.ndarray] = {}
    offset = 0
    for target in TARGET_COLS:
        count = len(valid_index[target])
        shared_valid[target] = valid_pred_all[offset : offset + count]
        offset += count

    return model, imputer, shared_valid, best_iterations(model, 2500)


def train_shared_final(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    train_spatial: dict[str, pd.DataFrame],
    test_spatial: dict[str, pd.DataFrame],
    n_estimators: int,
) -> tuple[lgb.LGBMRegressor, SimpleImputer, dict[str, np.ndarray]]:
    train_parts = []
    y_train = []
    test_features: dict[str, pd.DataFrame] = {}
    all_source_mask = pd.Series(True, index=train_df.index)
    for target in TARGET_COLS:
        has_label = train_df[target].notna()
        x_train = target_features(train_df, train_spatial[target], target, train_df, all_source_mask, False)
        x_test = target_features(test_df, test_spatial[target], target, train_df, all_source_mask, True)
        train_parts.append(x_train.loc[has_label])
        y_train.append(train_df.loc[has_label, target] / CAPACITY_KWH[target])
        test_features[target] = x_test

    x_train_all = pd.concat(train_parts, ignore_index=True)
    y_train_all = pd.concat(y_train, ignore_index=True)
    x_fit_imp, _, _, imputer = impute_fit_transform(x_train_all)
    model = make_lgb("regression_l1", max(100, n_estimators))
    model.fit(x_fit_imp, y_train_all)

    preds: dict[str, np.ndarray] = {}
    for target in TARGET_COLS:
        aligned = test_features[target].reindex(columns=x_fit_imp.columns)
        x_test_imp = pd.DataFrame(imputer.transform(aligned), columns=x_fit_imp.columns)
        preds[target] = np.clip(model.predict(x_test_imp), 0, 1)
    return model, imputer, preds


def train_group_validation(
    target: str,
    train_df: pd.DataFrame,
    train_spatial: dict[str, pd.DataFrame],
    shared_valid_pred: np.ndarray,
) -> tuple[dict[str, Any], pd.DataFrame, dict[str, int]]:
    has_label = train_df[target].notna()
    fit_source_mask = train_df["forecast_kst_dtm"] < VALID_START
    fit_mask = has_label & fit_source_mask
    valid_mask = has_label & ~fit_source_mask

    features = target_features(train_df, train_spatial[target], target, train_df, fit_source_mask, False)
    x_fit, x_valid, _, _ = impute_fit_transform(features.loc[fit_mask], features.loc[valid_mask])
    y_fit = train_df.loc[fit_mask, target] / CAPACITY_KWH[target]
    y_valid = train_df.loc[valid_mask, target] / CAPACITY_KWH[target]

    lgb_l1 = make_lgb("regression_l1", 2500)
    lgb_l1.fit(
        x_fit,
        y_fit,
        eval_set=[(x_valid, y_valid)],
        eval_metric="mae",
        callbacks=[lgb.early_stopping(stopping_rounds=100, verbose=False)],
    )
    lgb_l2 = make_lgb("regression_l2", 2500)
    lgb_l2.fit(
        x_fit,
        y_fit,
        eval_set=[(x_valid, y_valid)],
        eval_metric="mae",
        callbacks=[lgb.early_stopping(stopping_rounds=100, verbose=False)],
    )
    cat = make_cat(1600)
    cat.fit(x_fit, y_fit, eval_set=(x_valid, y_valid), early_stopping_rounds=100, use_best_model=True)

    group_cf = blend_group_predictions(
        {
            "lgb_l1": np.clip(lgb_l1.predict(x_valid), 0, 1),
            "lgb_l2": np.clip(lgb_l2.predict(x_valid), 0, 1),
            "cat_mae": np.clip(cat.predict(x_valid), 0, 1),
        }
    )
    final_cf = np.clip(FINAL_GROUP_WEIGHT * group_cf + FINAL_SHARED_WEIGHT * shared_valid_pred, 0, 1)
    actual = train_df.loc[valid_mask, target].to_numpy(dtype=float)
    prediction = final_cf * CAPACITY_KWH[target]
    abs_error = np.abs(prediction - actual)
    rmse = float(np.sqrt(np.mean((prediction - actual) ** 2)))
    metrics = {
        "target": target,
        "train_rows": int(fit_mask.sum()),
        "valid_rows": int(valid_mask.sum()),
        "best_iteration": best_iterations(lgb_l1, 2500),
        "lgb_l1_best_iteration": best_iterations(lgb_l1, 2500),
        "lgb_l2_best_iteration": best_iterations(lgb_l2, 2500),
        "cat_best_iteration": best_iterations(cat, 1600),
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

    best = {
        "lgb_l1": metrics["lgb_l1_best_iteration"],
        "lgb_l2": metrics["lgb_l2_best_iteration"],
        "cat_mae": metrics["cat_best_iteration"],
    }
    return metrics, validation_predictions, best


def train_group_final(
    target: str,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    train_spatial: dict[str, pd.DataFrame],
    test_spatial: dict[str, pd.DataFrame],
    best: dict[str, int],
) -> tuple[dict[str, Any], np.ndarray]:
    all_source_mask = pd.Series(True, index=train_df.index)
    has_label = train_df[target].notna()
    x_train = target_features(train_df, train_spatial[target], target, train_df, all_source_mask, False)
    x_test = target_features(test_df, test_spatial[target], target, train_df, all_source_mask, True)
    x_fit, _, x_test_imp, imputer = impute_fit_transform(x_train.loc[has_label], None, x_test)
    y_fit = train_df.loc[has_label, target] / CAPACITY_KWH[target]

    lgb_l1 = make_lgb("regression_l1", max(100, best["lgb_l1"]))
    lgb_l2 = make_lgb("regression_l2", max(100, best["lgb_l2"]))
    cat = make_cat(max(100, best["cat_mae"]))
    lgb_l1.fit(x_fit, y_fit)
    lgb_l2.fit(x_fit, y_fit)
    cat.fit(x_fit, y_fit)

    preds = blend_group_predictions(
        {
            "lgb_l1": np.clip(lgb_l1.predict(x_test_imp), 0, 1),
            "lgb_l2": np.clip(lgb_l2.predict(x_test_imp), 0, 1),
            "cat_mae": np.clip(cat.predict(x_test_imp), 0, 1),
        }
    )
    target_dir = MODEL_DIR / target
    target_dir.mkdir(parents=True, exist_ok=True)
    lgb_l1.booster_.save_model(target_dir / "lgb_l1.txt")
    lgb_l2.booster_.save_model(target_dir / "lgb_l2.txt")
    cat.save_model(target_dir / "cat_mae.cbm")
    joblib.dump(imputer, target_dir / "imputer.joblib")
    pd.Series(x_fit.columns, name="feature").to_csv(target_dir / "features.csv", index=False)
    return {"lgb_l1": lgb_l1, "lgb_l2": lgb_l2, "cat_mae": cat, "imputer": imputer}, preds


def model_description() -> str:
    return """This run implements the requested `gbdt_ensemble` model family. It uses capacity factor as the target, trains separate models for each KPX group, and blends those group-specific models with a shared capacity-factor model.

Model structure:
- Target transformation: each group target is converted to capacity factor (`generation_kWh / group_capacity_kWh`) during training.
- Group models: one LightGBM L1, one LightGBM L2, and one CatBoost MAE model are trained independently for each of `kpx_group_1`, `kpx_group_2`, and `kpx_group_3`.
- Shared model: one LightGBM L1 model is trained on vertically stacked `(timestamp, group)` rows with `group_id` and `group_capacity` features.
- Final blend: `0.70 * group_model_blend + 0.30 * shared_model`, where the group blend is `0.50 * lgb_l1 + 0.25 * lgb_l2 + 0.25 * cat_mae`.

Feature engineering:
- LDAPS and GFS grid forecasts are aggregated by forecast timestamp using mean, std, min, and max.
- Wind-vector features are added from U/V components: wind speed magnitude, direction sine/cosine, squared speed, clipped cubed speed, and shear features.
- Hub-height proxy features include GFS 80m/100m wind speed and LDAPS 50m mean wind estimates.
- Spatial features include recommended nearby LDAPS grids per group and GFS grid 5, with selected grid-level wind features and nearby-grid statistics.
- LDAPS/GFS disagreement features are added for wind-speed differences and ratios.
- Time features include hour, month, day, day of week, day of year, cyclic hour/month/day-of-year encodings, and weekend flag.
- Historical climatology features are added from past labels by month-hour, day-of-year-hour, month, and hour. For 2024 validation these are built only from pre-2024 labels to avoid validation leakage.

Validation:
- Validation is a time holdout, not random split.
- Rows before `2024-01-01 01:00:00` are used for validation training and rows at or after that timestamp are used for validation scoring.
- Group 3 naturally uses only rows with available labels, so its 2022 missing-label period is excluded.
- Reported local validation metrics use the public DACON-style 10% capacity filter and FiCR thresholds.

Artifacts:
- Submission CSV: `open/gbdt_ensemble_submit.csv`
- Model directory: `open/gbdt_ensemble_models`
- Validation metrics: `open/gbdt_ensemble_models/validation_metrics.csv`
- Validation residuals: `open/gbdt_ensemble_models/validation_predictions.csv`
"""


def main() -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    train_df, test_df, train_spatial, test_spatial = build_base_frames()
    print(f"train rows: {len(train_df)}")
    print(f"test rows: {len(test_df)}")

    shared_model, shared_imputer, shared_valid, shared_best = train_shared_validation(train_df, train_spatial)
    print(f"shared model best_iteration={shared_best}")

    validation_rows = []
    validation_prediction_rows = []
    best_by_target: dict[str, dict[str, int]] = {}
    for target in TARGET_COLS:
        metrics, validation_predictions, best = train_group_validation(
            target,
            train_df,
            train_spatial,
            shared_valid[target],
        )
        validation_rows.append(metrics)
        validation_prediction_rows.append(validation_predictions)
        best_by_target[target] = best
        print(
            f"{target}: mae={metrics['mae']:.3f}, "
            f"rmse={metrics['rmse']:.3f}, "
            f"official_1_nmae={metrics['official_one_minus_nmae']:.5f}, "
            f"official_ficr={metrics['official_ficr']:.5f}, "
            f"official_score={metrics['official_score']:.5f}, "
            f"best={best}"
        )

    shared_final, shared_final_imputer, shared_test_pred = train_shared_final(
        train_df,
        test_df,
        train_spatial,
        test_spatial,
        shared_best,
    )
    shared_final.booster_.save_model(MODEL_DIR / "shared_lgb_l1.txt")
    joblib.dump(shared_final_imputer, MODEL_DIR / "shared_imputer.joblib")

    submission = read_csv(DATA_DIR / "sample_submission.csv")
    for target in TARGET_COLS:
        _, group_test_cf = train_group_final(
            target,
            train_df,
            test_df,
            train_spatial,
            test_spatial,
            best_by_target[target],
        )
        final_cf = np.clip(
            FINAL_GROUP_WEIGHT * group_test_cf + FINAL_SHARED_WEIGHT * shared_test_pred[target],
            0,
            1,
        )
        submission[target] = final_cf * CAPACITY_KWH[target]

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
    pd.DataFrame(best_by_target).to_json(MODEL_DIR / "best_iterations.json", indent=2)
    submission.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")

    from report_results import create_run_report

    run = create_run_report(
        run_name="GBDT Ensemble",
        model_name="GBDT Ensemble",
        model_version=MODEL_VERSION,
        model_description=model_description(),
        run_id="gbdt_ensemble",
        prediction_path=OUTPUT_PATH,
        validation_metrics_path=VALIDATION_METRICS_PATH,
        validation_predictions_path=VALIDATION_PREDICTIONS_PATH,
    )
    print(f"Saved submission: {OUTPUT_PATH}")
    print(f"Updated dashboard: reports/dashboard.html ({run['run_id']})")
    print(submission.head().to_string(index=False))


if __name__ == "__main__":
    main()
