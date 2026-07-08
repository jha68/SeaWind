from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

from analyze_scada_regimes import (
    CAPACITY_KWH,
    REGIME_KO,
    REGIME_ORDER,
    TARGET_COLS,
    build_hourly_relation,
    build_power_curve,
    fmt,
    fmt_pct,
    label_regimes,
    load_scada_long,
    round_float,
)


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


def utc_now_string() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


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

    pivot_cols = [col for col in cols if col.startswith("ws") or col.startswith("shear")][:8]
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


def build_train_weather_features(train_dir: Path) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    train_labels = read_csv(train_dir / "train_labels.csv")
    train_labels["kst_dtm"] = pd.to_datetime(train_labels["kst_dtm"])
    ldaps_train = read_csv(train_dir / "ldaps_train.csv")
    gfs_train = read_csv(train_dir / "gfs_train.csv")

    train_weather = aggregate_weather(ldaps_train, "ldaps", "ldaps").merge(
        aggregate_weather(gfs_train, "gfs", "gfs"), on="forecast_kst_dtm", how="inner"
    )
    train_weather = add_weather_cross_features(train_weather)

    train_base = train_labels.rename(columns={"kst_dtm": "forecast_kst_dtm"})
    train_df = train_base.merge(train_weather, on="forecast_kst_dtm", how="left")
    if train_df.drop(columns=["forecast_kst_dtm", *TARGET_COLS]).isna().all(axis=1).any():
        raise ValueError("Some training timestamps did not match aggregated weather features.")

    train_spatial = {}
    for target in TARGET_COLS:
        train_spatial[target] = spatial_features(ldaps_train, "ldaps", "ldaps", target).merge(
            spatial_features(gfs_train, "gfs", "gfs", target), on="forecast_kst_dtm", how="left"
        )
    return train_df, train_spatial


def target_features(train_df: pd.DataFrame, spatial: pd.DataFrame, target: str) -> pd.DataFrame:
    frame = train_df.merge(spatial, on="forecast_kst_dtm", how="left")
    features = pd.concat(
        [
            calendar_features(frame["forecast_kst_dtm"]),
            frame.drop(columns=[col for col in ["forecast_kst_dtm", *TARGET_COLS] if col in frame.columns]),
        ],
        axis=1,
    )
    features["group_id"] = GROUP_ID[target]
    features["group_capacity"] = CAPACITY_KWH[target]
    return features


def build_scada_regime_labels(train_dir: Path) -> pd.DataFrame:
    scada = load_scada_long(train_dir)
    curve = build_power_curve(scada)
    labeled = label_regimes(scada, curve)
    hourly = build_hourly_relation(labeled, train_dir / "train_labels.csv")
    return hourly[
        [
            "group",
            "hour_kst",
            "dominant_regime",
            "dominant_regime_ko",
            "dominant_regime_share",
            "scada_generation_kwh",
            "actual_kwh",
            "actual_capacity_factor",
            *REGIME_ORDER,
        ]
    ].copy()


def build_dataset(train_dir: Path) -> tuple[pd.DataFrame, list[str]]:
    train_df, train_spatial = build_train_weather_features(train_dir)
    scada_labels = build_scada_regime_labels(train_dir)

    parts = []
    for target in TARGET_COLS:
        features = target_features(train_df, train_spatial[target], target)
        meta = pd.DataFrame(
            {
                "forecast_kst_dtm": train_df["forecast_kst_dtm"],
                "group": target,
            }
        )
        part = pd.concat([meta.reset_index(drop=True), features.reset_index(drop=True)], axis=1)
        part = part.merge(
            scada_labels,
            left_on=["forecast_kst_dtm", "group"],
            right_on=["hour_kst", "group"],
            how="inner",
        )
        parts.append(part)

    data = pd.concat(parts, ignore_index=True)
    data = data[data["dominant_regime"].isin(REGIME_ORDER)].copy()
    exclude = {
        "forecast_kst_dtm",
        "group",
        "hour_kst",
        "dominant_regime",
        "dominant_regime_ko",
        "dominant_regime_share",
        "scada_generation_kwh",
        "actual_kwh",
        "actual_capacity_factor",
        *REGIME_ORDER,
    }
    feature_cols = [col for col in data.columns if col not in exclude]
    feature_cols = [col for col in feature_cols if pd.api.types.is_numeric_dtype(data[col])]
    return data, feature_cols


def metric_row(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float | int]:
    return {
        "rows": int(len(y_true)),
        "accuracy": round_float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": round_float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": round_float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": round_float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
    }


def train_and_evaluate(data: pd.DataFrame, feature_cols: list[str]) -> dict[str, Any]:
    class_to_id = {name: idx for idx, name in enumerate(REGIME_ORDER)}
    id_to_class = {idx: name for name, idx in class_to_id.items()}
    data = data.copy()
    data["class_id"] = data["dominant_regime"].map(class_to_id)

    train_mask = data["forecast_kst_dtm"] < VALID_START
    valid_mask = ~train_mask
    x_train = data.loc[train_mask, feature_cols]
    x_valid = data.loc[valid_mask, feature_cols]
    y_train = data.loc[train_mask, "class_id"].to_numpy(dtype=int)
    y_valid = data.loc[valid_mask, "class_id"].to_numpy(dtype=int)

    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    x_train_imp = pd.DataFrame(imputer.fit_transform(x_train), columns=feature_cols, index=x_train.index)
    x_valid_imp = pd.DataFrame(imputer.transform(x_valid), columns=feature_cols, index=x_valid.index)

    model = lgb.LGBMClassifier(
        objective="multiclass",
        num_class=len(REGIME_ORDER),
        n_estimators=1200,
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
    model.fit(
        x_train_imp,
        y_train,
        eval_set=[(x_valid_imp, y_valid)],
        eval_metric="multi_logloss",
        callbacks=[lgb.early_stopping(stopping_rounds=80, verbose=False)],
    )
    proba = model.predict_proba(x_valid_imp)
    y_pred = np.asarray(proba).argmax(axis=1)

    valid = data.loc[valid_mask, ["forecast_kst_dtm", "group", "dominant_regime"]].copy()
    valid["predicted_regime"] = [id_to_class[int(value)] for value in y_pred]
    valid["is_correct"] = valid["dominant_regime"] == valid["predicted_regime"]
    for idx, regime in id_to_class.items():
        valid[f"proba_{regime}"] = proba[:, idx]

    overall_metrics = metric_row(y_valid, y_pred)
    overall_metrics["train_rows"] = int(train_mask.sum())
    overall_metrics["valid_rows"] = int(valid_mask.sum())
    overall_metrics["feature_count"] = int(len(feature_cols))
    overall_metrics["best_iteration"] = int(getattr(model, "best_iteration_", 0) or model.n_estimators)
    overall_metrics["valid_start"] = VALID_START.strftime("%Y-%m-%d %H:%M:%S")

    group_metrics = []
    for group, group_valid in valid.groupby("group"):
        idx = group_valid.index
        metrics = metric_row(data.loc[idx, "class_id"].to_numpy(dtype=int), y_pred[valid.index.get_indexer(idx)])
        metrics["group"] = group
        group_metrics.append(metrics)

    precision, recall, f1, support = precision_recall_fscore_support(
        y_valid,
        y_pred,
        labels=list(range(len(REGIME_ORDER))),
        zero_division=0,
    )
    class_metrics = []
    for idx, regime in id_to_class.items():
        pred_count = int((y_pred == idx).sum())
        class_metrics.append(
            {
                "regime": regime,
                "regime_ko": REGIME_KO[regime],
                "precision": round_float(precision[idx]),
                "recall": round_float(recall[idx]),
                "f1": round_float(f1[idx]),
                "support": int(support[idx]),
                "predicted_count": pred_count,
            }
        )

    cm = confusion_matrix(y_valid, y_pred, labels=list(range(len(REGIME_ORDER))))
    confusion_rows = []
    for actual_idx, actual_regime in id_to_class.items():
        actual_total = int(cm[actual_idx].sum())
        for pred_idx, pred_regime in id_to_class.items():
            count = int(cm[actual_idx, pred_idx])
            confusion_rows.append(
                {
                    "actual_regime": actual_regime,
                    "actual_regime_ko": REGIME_KO[actual_regime],
                    "predicted_regime": pred_regime,
                    "predicted_regime_ko": REGIME_KO[pred_regime],
                    "count": count,
                    "row_share": round_float(count / actual_total if actual_total else 0.0),
                }
            )

    distribution_rows = []
    for group, group_valid in valid.groupby("group"):
        group_total = len(group_valid)
        for regime in REGIME_ORDER:
            actual_count = int((group_valid["dominant_regime"] == regime).sum())
            pred_count = int((group_valid["predicted_regime"] == regime).sum())
            distribution_rows.append(
                {
                    "group": group,
                    "regime": regime,
                    "regime_ko": REGIME_KO[regime],
                    "actual_count": actual_count,
                    "predicted_count": pred_count,
                    "actual_share": round_float(actual_count / group_total if group_total else 0.0),
                    "predicted_share": round_float(pred_count / group_total if group_total else 0.0),
                }
            )

    importance = []
    if hasattr(model, "feature_importances_"):
        for name, value in sorted(zip(feature_cols, model.feature_importances_), key=lambda x: x[1], reverse=True)[:40]:
            importance.append({"feature": name, "importance": int(value)})

    return {
        "model": model,
        "validation_predictions": valid,
        "overall_metrics": overall_metrics,
        "group_metrics": group_metrics,
        "class_metrics": class_metrics,
        "confusion_matrix": confusion_rows,
        "regime_distribution_comparison": distribution_rows,
        "feature_importance": importance,
    }


def render_report_ko(run: dict[str, Any]) -> str:
    overall = run["overall_metrics"]
    lines = [
        "# Weather Regime Classifier 분석 보고서",
        "",
        "## 분석 모델 설명",
        "- 목적: SCADA와 GFS/LDAPS 기상 데이터가 겹치는 구간에서 SCADA 기반 발전기 상태를 pseudo-label로 만들고, 기상 데이터만으로 그 상태를 얼마나 맞히는지 검증합니다.",
        "- 입력 feature: GFS/LDAPS grid 집계 feature, 그룹별 근접 grid 풍속 feature, LDAPS-GFS 차이 feature, 시간 feature, group id/capacity입니다.",
        "- 타깃: SCADA 10분 데이터로 만든 시간별 dominant regime입니다.",
        "- 검증 방식: `2024-01-01 01:00:00` 이전 겹치는 구간으로 LightGBM multiclass classifier를 학습하고, 2024년 겹치는 구간에서 SCADA 기반 상태와 기상 기반 예측 상태의 일치율을 계산합니다.",
        "- 주의: `normal_ramp_up` 이름은 기존 SCADA 분석 라벨을 그대로 쓴 것이며, 실제 의미는 정상 부분부하/정상 운전 구간에 가깝습니다.",
        "",
        "## 요약",
        f"- Train rows: {overall['train_rows']:,}",
        f"- Validation rows: {overall['valid_rows']:,}",
        f"- Feature count: {overall['feature_count']:,}",
        f"- Overall accuracy: {fmt_pct(overall['accuracy'], 2)}",
        f"- Balanced accuracy: {fmt_pct(overall['balanced_accuracy'], 2)}",
        f"- Macro F1: {fmt(overall['macro_f1'], 4)}",
        f"- Weighted F1: {fmt(overall['weighted_f1'], 4)}",
        "",
        "## 그룹별 일치율",
        "| Group | Rows | Accuracy | Balanced accuracy | Macro F1 | Weighted F1 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in run["group_metrics"]:
        lines.append(
            "| {group} | {rows:,} | {acc} | {bal} | {macro} | {weighted} |".format(
                group=row["group"],
                rows=row["rows"],
                acc=fmt_pct(row["accuracy"], 2),
                bal=fmt_pct(row["balanced_accuracy"], 2),
                macro=fmt(row["macro_f1"], 4),
                weighted=fmt(row["weighted_f1"], 4),
            )
        )

    lines.extend(
        [
            "",
            "## 상태별 성능",
            "| Regime | Support | Predicted | Precision | Recall | F1 |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in run["class_metrics"]:
        lines.append(
            "| {regime} | {support:,} | {predicted_count:,} | {precision} | {recall} | {f1} |".format(
                regime=row["regime_ko"],
                support=row["support"],
                predicted_count=row["predicted_count"],
                precision=fmt(row["precision"], 4),
                recall=fmt(row["recall"], 4),
                f1=fmt(row["f1"], 4),
            )
        )

    lines.extend(
        [
            "",
            "## 해석",
            "- Overall accuracy는 전체 시간 중 기상 기반 예측 상태가 SCADA 기반 상태와 정확히 일치한 비율입니다.",
            "- Balanced accuracy와 Macro F1은 저빈도 상태까지 같은 비중으로 반영하므로, class imbalance가 큰 regime 문제에서는 accuracy보다 더 엄격한 지표입니다.",
            "- 이 분석의 결과가 충분히 좋으면, 다음 단계에서 classifier의 class probability를 발전량 예측 모델의 추가 feature로 사용할 수 있습니다.",
        ]
    )
    return "\n".join(lines) + "\n"


def render_report_en(run: dict[str, Any]) -> str:
    overall = run["overall_metrics"]
    lines = [
        "# Weather Regime Classifier Analysis Report",
        "",
        "## Analysis Model",
        "- Objective: use overlapping SCADA and GFS/LDAPS weather periods to create SCADA-derived regime pseudo-labels, then test how well weather-only features can predict those regimes.",
        "- Input features: GFS/LDAPS grid aggregates, group-specific nearby-grid wind features, LDAPS-GFS disagreement features, calendar features, group id, and group capacity.",
        "- Target: hourly dominant regime derived from 10-minute SCADA records.",
        "- Validation: train a LightGBM multiclass classifier before `2024-01-01 01:00:00` and evaluate agreement against SCADA-derived regimes in 2024.",
        "- Note: `normal_ramp_up` keeps the existing SCADA label name, but its meaning is closer to normal partial-load operation.",
        "",
        "## Summary",
        f"- Train rows: {overall['train_rows']:,}",
        f"- Validation rows: {overall['valid_rows']:,}",
        f"- Feature count: {overall['feature_count']:,}",
        f"- Overall accuracy: {fmt_pct(overall['accuracy'], 2)}",
        f"- Balanced accuracy: {fmt_pct(overall['balanced_accuracy'], 2)}",
        f"- Macro F1: {fmt(overall['macro_f1'], 4)}",
        f"- Weighted F1: {fmt(overall['weighted_f1'], 4)}",
        "",
        "## Group Agreement",
        "| Group | Rows | Accuracy | Balanced accuracy | Macro F1 | Weighted F1 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in run["group_metrics"]:
        lines.append(
            "| {group} | {rows:,} | {acc} | {bal} | {macro} | {weighted} |".format(
                group=row["group"],
                rows=row["rows"],
                acc=fmt_pct(row["accuracy"], 2),
                bal=fmt_pct(row["balanced_accuracy"], 2),
                macro=fmt(row["macro_f1"], 4),
                weighted=fmt(row["weighted_f1"], 4),
            )
        )

    lines.extend(
        [
            "",
            "## Class Metrics",
            "| Regime | Support | Predicted | Precision | Recall | F1 |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in run["class_metrics"]:
        lines.append(
            "| {regime} | {support:,} | {predicted_count:,} | {precision} | {recall} | {f1} |".format(
                regime=row["regime"],
                support=row["support"],
                predicted_count=row["predicted_count"],
                precision=fmt(row["precision"], 4),
                recall=fmt(row["recall"], 4),
                f1=fmt(row["f1"], 4),
            )
        )

    lines.extend(
        [
            "",
            "## Interpretation",
            "- Overall accuracy is the exact-match rate between weather-predicted regimes and SCADA-derived regimes.",
            "- Balanced accuracy and Macro F1 give rare regimes equal weight, so they are stricter than raw accuracy for this imbalanced classification problem.",
            "- If this analysis is strong enough, the next step is to use classifier probabilities as extra features in the final power forecasting model.",
        ]
    )
    return "\n".join(lines) + "\n"


def create_analysis_run(train_dir: Path, report_dir: Path, run_id: str) -> dict[str, Any]:
    analysis_dir = report_dir / "analysis_runs"
    analysis_dir.mkdir(parents=True, exist_ok=True)
    data, feature_cols = build_dataset(train_dir)
    results = train_and_evaluate(data, feature_cols)

    predictions_path = analysis_dir / f"{run_id}_validation_predictions.csv"
    group_metrics_path = analysis_dir / f"{run_id}_group_metrics.csv"
    class_metrics_path = analysis_dir / f"{run_id}_class_metrics.csv"
    confusion_path = analysis_dir / f"{run_id}_confusion_matrix.csv"
    distribution_path = analysis_dir / f"{run_id}_distribution_comparison.csv"
    importance_path = analysis_dir / f"{run_id}_feature_importance.csv"
    json_path = analysis_dir / f"{run_id}.json"
    report_path = report_dir / f"{run_id}_report.md"
    report_ko_path = report_dir / f"{run_id}_report_ko.md"
    report_en_path = report_dir / f"{run_id}_report_en.md"

    export_predictions = results["validation_predictions"].copy()
    export_predictions["forecast_kst_dtm"] = export_predictions["forecast_kst_dtm"].dt.strftime("%Y-%m-%d %H:%M:%S")
    export_predictions.to_csv(predictions_path, index=False, encoding="utf-8-sig")
    pd.DataFrame(results["group_metrics"]).to_csv(group_metrics_path, index=False, encoding="utf-8-sig")
    pd.DataFrame(results["class_metrics"]).to_csv(class_metrics_path, index=False, encoding="utf-8-sig")
    pd.DataFrame(results["confusion_matrix"]).to_csv(confusion_path, index=False, encoding="utf-8-sig")
    pd.DataFrame(results["regime_distribution_comparison"]).to_csv(
        distribution_path, index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(results["feature_importance"]).to_csv(importance_path, index=False, encoding="utf-8-sig")

    overall = results["overall_metrics"]
    summary_cards = [
        {"label": "Validation rows", "value": overall["valid_rows"], "note": "2024 overlap rows", "format": "integer"},
        {"label": "Accuracy", "value": overall["accuracy"], "note": "exact regime match", "format": "percent"},
        {
            "label": "Balanced Accuracy",
            "value": overall["balanced_accuracy"],
            "note": "class-balanced agreement",
            "format": "percent",
        },
        {"label": "Macro F1", "value": overall["macro_f1"], "note": "rare regimes weighted equally", "format": "number"},
        {"label": "Feature Count", "value": overall["feature_count"], "note": "weather/time/group features", "format": "integer"},
    ]

    run = {
        "run_id": run_id,
        "run_name": "Weather Regime Classifier Analysis",
        "run_type": "analysis",
        "analysis_type": "weather_regime_classifier",
        "created_at_utc": utc_now_string(),
        "description": "Weather-only multiclass classifier agreement against SCADA-derived regime pseudo-labels.",
        "method": {
            "target": "Hourly dominant regime from SCADA pseudo-labels.",
            "features": "GFS/LDAPS aggregate weather, nearby-grid wind features, forecast horizon, time features, group id, group capacity.",
            "split": f"train < {VALID_START}, validation >= {VALID_START}",
            "model": "LightGBM LGBMClassifier objective=multiclass, class_weight=balanced",
        },
        "summary_cards": summary_cards,
        "overall_metrics": overall,
        "group_metrics": results["group_metrics"],
        "class_metrics": results["class_metrics"],
        "confusion_matrix": results["confusion_matrix"],
        "regime_distribution_comparison": results["regime_distribution_comparison"],
        "feature_importance": results["feature_importance"],
        "artifacts": {
            "run_json_path": str(json_path),
            "validation_predictions_csv_path": str(predictions_path),
            "group_metrics_csv_path": str(group_metrics_path),
            "class_metrics_csv_path": str(class_metrics_path),
            "confusion_matrix_csv_path": str(confusion_path),
            "distribution_comparison_csv_path": str(distribution_path),
            "feature_importance_csv_path": str(importance_path),
            "report_path": str(report_path),
            "report_ko_path": str(report_ko_path),
            "report_en_path": str(report_en_path),
        },
    }
    run["report_markdown_ko"] = render_report_ko(run)
    run["report_markdown_en"] = render_report_en(run)
    run["report_markdown"] = run["report_markdown_ko"]

    report_path.write_text(run["report_markdown_ko"], encoding="utf-8")
    report_ko_path.write_text(run["report_markdown_ko"], encoding="utf-8")
    report_en_path.write_text(run["report_markdown_en"], encoding="utf-8")
    json_path.write_text(json.dumps(run, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    return run


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze weather-only classifier agreement with SCADA regimes.")
    parser.add_argument("--train-dir", type=Path, default=Path("open/train"), help="Directory with train CSV files.")
    parser.add_argument("--report-dir", type=Path, default=Path("reports"), help="Dashboard report directory.")
    parser.add_argument("--run-id", default="weather_regime_classifier", help="Stable analysis run id.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run = create_analysis_run(args.train_dir, args.report_dir, args.run_id)
    print(json.dumps({"run_id": run["run_id"], "run_json_path": run["artifacts"]["run_json_path"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
