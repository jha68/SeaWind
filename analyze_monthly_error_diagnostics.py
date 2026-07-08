from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from analyze_scada_regimes import (
    CAPACITY_KWH,
    GROUP_CONFIG,
    TARGET_COLS,
    fmt,
    fmt_pct,
    load_scada_long,
    round_float,
)
from analyze_weather_regime_classifier import GFS_NEARBY_GRIDS, LDAPS_NEARBY_GRIDS, read_csv
from report_results import build_dashboard


REPORT_DIR = Path("reports")
ANALYSIS_DIR = REPORT_DIR / "analysis_runs"
RUN_ID = "monthly_error_diagnostics"
DEFAULT_VALIDATION_PREDICTIONS = Path("open/lightgbm_regime_models/validation_predictions.csv")
DEFAULT_TRAIN_DIR = Path("open/train")
DEFAULT_SOURCE_RUN_ID = "lightgbm_regime"
HIGH_MONTHS = {1, 3, 6, 12}
VALID_START = pd.Timestamp("2024-01-01 01:00:00")
VALID_END = pd.Timestamp("2025-01-01 00:00:00")


def utc_now_string() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def month_label(month: int) -> str:
    return f"{int(month):02d}"


def weighted_mean(values: pd.Series, weights: pd.Series) -> float | None:
    mask = values.notna() & weights.notna() & weights.gt(0)
    if not mask.any():
        return None
    return float(np.average(values[mask], weights=weights[mask]))


def angle_diff_deg(a: pd.Series, b: pd.Series) -> pd.Series:
    diff = (a.astype(float) - b.astype(float) + 180.0) % 360.0 - 180.0
    return diff.abs()


def load_validation_predictions(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="utf-8-sig")
    required = ["forecast_kst_dtm", "target", "actual", "prediction", "residual", "abs_error", "error_rate"]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"{path} is missing required columns: {missing}")
    df["forecast_kst_dtm"] = pd.to_datetime(df["forecast_kst_dtm"])
    df["month"] = df["forecast_kst_dtm"].dt.month
    df["hour"] = df["forecast_kst_dtm"].dt.hour
    df["capacity"] = df["target"].map(CAPACITY_KWH).astype(float)
    df["actual_capacity_factor"] = df["actual"] / df["capacity"]
    df["prediction_capacity_factor"] = df["prediction"] / df["capacity"]
    df["bias_kwh"] = df["residual"]
    return df


def build_monthly_target_distribution(validation: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (month, target), part in validation.groupby(["month", "target"], sort=True):
        cf = part["actual_capacity_factor"]
        rows.append(
            {
                "month": int(month),
                "month_label": month_label(month),
                "target": target,
                "rows": int(len(part)),
                "mae_kwh": round_float(part["abs_error"].mean(), 6),
                "bias_kwh": round_float(part["bias_kwh"].mean(), 6),
                "actual_mean_kwh": round_float(part["actual"].mean(), 6),
                "actual_median_kwh": round_float(part["actual"].median(), 6),
                "actual_std_kwh": round_float(part["actual"].std(ddof=0), 6),
                "cf_mean": round_float(cf.mean(), 6),
                "cf_median": round_float(cf.median(), 6),
                "cf_std": round_float(cf.std(ddof=0), 6),
                "near_zero_share": round_float((cf <= 0.01).mean(), 6),
                "low_generation_share": round_float((cf < 0.05).mean(), 6),
                "rated_generation_share": round_float((cf > 0.85).mean(), 6),
                "middle_generation_share": round_float(((cf >= 0.20) & (cf <= 0.70)).mean(), 6),
                "is_focus_month": int(month in HIGH_MONTHS),
            }
        )
    return pd.DataFrame(rows)


def build_group_weather(train_dir: Path) -> pd.DataFrame:
    ldaps = read_csv(train_dir / "ldaps_train.csv")
    gfs = read_csv(train_dir / "gfs_train.csv")
    ldaps["forecast_kst_dtm"] = pd.to_datetime(ldaps["forecast_kst_dtm"])
    gfs["forecast_kst_dtm"] = pd.to_datetime(gfs["forecast_kst_dtm"])

    ldaps["u50_mean"] = (
        ldaps["heightAboveGround_50_50MUmax"].astype(float)
        + ldaps["heightAboveGround_50_50MUmin"].astype(float)
    ) / 2.0
    ldaps["v50_mean"] = (
        ldaps["heightAboveGround_50_50MVmax"].astype(float)
        + ldaps["heightAboveGround_50_50MVmin"].astype(float)
    ) / 2.0
    gfs["u100"] = gfs["heightAboveGround_100_100u"].astype(float)
    gfs["v100"] = gfs["heightAboveGround_100_100v"].astype(float)

    parts = []
    for target in TARGET_COLS:
        lpart = ldaps[ldaps["grid_id"].isin(LDAPS_NEARBY_GRIDS[target])]
        gpart = gfs[gfs["grid_id"].isin(GFS_NEARBY_GRIDS[target])]
        lagg = (
            lpart.groupby("forecast_kst_dtm", as_index=False)
            .agg(ldaps_u50=("u50_mean", "mean"), ldaps_v50=("v50_mean", "mean"))
            .sort_values("forecast_kst_dtm")
        )
        gagg = (
            gpart.groupby("forecast_kst_dtm", as_index=False)
            .agg(gfs_u100=("u100", "mean"), gfs_v100=("v100", "mean"))
            .sort_values("forecast_kst_dtm")
        )
        weather = lagg.merge(gagg, on="forecast_kst_dtm", how="inner")
        weather["target"] = target
        weather["ldaps_ws50"] = np.sqrt(weather["ldaps_u50"] ** 2 + weather["ldaps_v50"] ** 2)
        weather["gfs_ws100"] = np.sqrt(weather["gfs_u100"] ** 2 + weather["gfs_v100"] ** 2)
        weather["ldaps_wd50"] = (np.degrees(np.arctan2(weather["ldaps_v50"], weather["ldaps_u50"])) + 360) % 360
        weather["gfs_wd100"] = (np.degrees(np.arctan2(weather["gfs_v100"], weather["gfs_u100"])) + 360) % 360
        weather["ws_diff"] = weather["ldaps_ws50"] - weather["gfs_ws100"]
        weather["abs_ws_diff"] = weather["ws_diff"].abs()
        weather["ws_ratio"] = weather["ldaps_ws50"] / (weather["gfs_ws100"] + 1e-3)
        weather["direction_angle_diff"] = angle_diff_deg(weather["ldaps_wd50"], weather["gfs_wd100"])
        weather["nwp_ws_mean"] = (weather["ldaps_ws50"] + weather["gfs_ws100"]) / 2.0
        weather["month"] = weather["forecast_kst_dtm"].dt.month
        parts.append(weather)
    return pd.concat(parts, ignore_index=True)


def add_weather_diagnostics(validation: pd.DataFrame, weather: pd.DataFrame) -> pd.DataFrame:
    merged = validation.merge(
        weather[
            [
                "forecast_kst_dtm",
                "target",
                "ldaps_ws50",
                "gfs_ws100",
                "ws_diff",
                "abs_ws_diff",
                "ws_ratio",
                "direction_angle_diff",
                "nwp_ws_mean",
            ]
        ],
        on=["forecast_kst_dtm", "target"],
        how="left",
    )
    if merged["abs_ws_diff"].isna().all():
        raise ValueError("Validation rows did not match LDAPS/GFS weather diagnostics.")

    merged["high_disagreement"] = False
    for target, part in merged.groupby("target", sort=False):
        threshold = part["abs_ws_diff"].quantile(0.90)
        merged.loc[part.index, "high_disagreement"] = part["abs_ws_diff"] >= threshold
    return merged


def build_monthly_weather_disagreement(data: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (month, target), part in data.groupby(["month", "target"], sort=True):
        high = part[part["high_disagreement"]]
        low = part[~part["high_disagreement"]]
        rows.append(
            {
                "month": int(month),
                "month_label": month_label(month),
                "target": target,
                "rows": int(len(part)),
                "ws_diff_mean": round_float(part["ws_diff"].mean(), 6),
                "ws_diff_std": round_float(part["ws_diff"].std(ddof=0), 6),
                "abs_ws_diff_mean": round_float(part["abs_ws_diff"].mean(), 6),
                "abs_ws_diff_std": round_float(part["abs_ws_diff"].std(ddof=0), 6),
                "ws_ratio_mean": round_float(part["ws_ratio"].mean(), 6),
                "direction_angle_diff_mean": round_float(part["direction_angle_diff"].mean(), 6),
                "high_disagreement_share": round_float(part["high_disagreement"].mean(), 6),
                "high_disagreement_mae_kwh": round_float(high["abs_error"].mean(), 6),
                "low_disagreement_mae_kwh": round_float(low["abs_error"].mean(), 6),
                "mae_gap_high_minus_low": round_float(high["abs_error"].mean() - low["abs_error"].mean(), 6),
                "is_focus_month": int(month in HIGH_MONTHS),
            }
        )
    return pd.DataFrame(rows)


def add_ramp_diagnostics(data: pd.DataFrame) -> pd.DataFrame:
    out = data.sort_values(["target", "forecast_kst_dtm"]).copy()
    grouped = out.groupby("target", sort=False)
    out["wind_ramp_1h"] = grouped["nwp_ws_mean"].diff(1).abs()
    out["wind_ramp_3h"] = grouped["nwp_ws_mean"].diff(3).abs()
    out["power_ramp_1h"] = grouped["actual_capacity_factor"].diff(1).abs()
    out["power_ramp_3h"] = grouped["actual_capacity_factor"].diff(3).abs()
    out["ramp_event"] = False
    for target, part in out.groupby("target", sort=False):
        thresholds = {
            col: part[col].quantile(0.90)
            for col in ["wind_ramp_1h", "wind_ramp_3h", "power_ramp_1h", "power_ramp_3h"]
        }
        is_ramp = pd.Series(False, index=part.index)
        for col, threshold in thresholds.items():
            is_ramp = is_ramp | (part[col] >= threshold)
            out.loc[part.index, f"{col}_top10"] = part[col] >= threshold
        out.loc[part.index, "ramp_event"] = is_ramp
    return out


def build_monthly_ramp_summary(data: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (month, target), part in data.groupby(["month", "target"], sort=True):
        ramp = part[part["ramp_event"]]
        non_ramp = part[~part["ramp_event"]]
        rows.append(
            {
                "month": int(month),
                "month_label": month_label(month),
                "target": target,
                "rows": int(len(part)),
                "wind_ramp_1h_top10_share": round_float(part["wind_ramp_1h_top10"].mean(), 6),
                "wind_ramp_3h_top10_share": round_float(part["wind_ramp_3h_top10"].mean(), 6),
                "power_ramp_1h_top10_share": round_float(part["power_ramp_1h_top10"].mean(), 6),
                "power_ramp_3h_top10_share": round_float(part["power_ramp_3h_top10"].mean(), 6),
                "ramp_event_share": round_float(part["ramp_event"].mean(), 6),
                "ramp_mae_kwh": round_float(ramp["abs_error"].mean(), 6),
                "non_ramp_mae_kwh": round_float(non_ramp["abs_error"].mean(), 6),
                "mae_gap_ramp_minus_non": round_float(ramp["abs_error"].mean() - non_ramp["abs_error"].mean(), 6),
                "is_focus_month": int(month in HIGH_MONTHS),
            }
        )
    return pd.DataFrame(rows)


def build_month_hour_error(data: pd.DataFrame) -> pd.DataFrame:
    grouped = (
        data.groupby(["month", "hour", "target"], as_index=False)
        .agg(
            rows=("abs_error", "size"),
            mae_kwh=("abs_error", "mean"),
            bias_kwh=("bias_kwh", "mean"),
            actual_mean_kwh=("actual", "mean"),
            cf_mean=("actual_capacity_factor", "mean"),
        )
        .sort_values("mae_kwh", ascending=False)
    )
    grouped["month_label"] = grouped["month"].map(month_label)
    grouped["is_focus_month"] = grouped["month"].isin(HIGH_MONTHS).astype(int)
    for col in ["mae_kwh", "bias_kwh", "actual_mean_kwh", "cf_mean"]:
        grouped[col] = grouped[col].map(lambda value: round_float(value, 6))
    return grouped


def build_scada_monthly_operations(train_dir: Path, weather: pd.DataFrame) -> pd.DataFrame:
    scada = load_scada_long(train_dir)
    scada["hour_kst"] = scada["kst_dtm"].dt.ceil("h")
    scada = scada[(scada["hour_kst"] >= VALID_START) & (scada["hour_kst"] <= VALID_END)].copy()
    scada["month"] = scada["hour_kst"].dt.month
    scada["power_norm"] = scada["power_clipped_kwh_10m"] / scada["turbine_energy_limit_kwh_10m"]
    scada["missing_or_extreme"] = scada["sensor_extreme"]
    scada["negative_or_outlier"] = (
        scada["power_raw_kwh_10m"].lt(0)
        | scada["power_raw_kwh_10m"].gt(scada["turbine_energy_limit_kwh_10m"] * 1.20)
        | scada["power_raw_kwh_10m"].isna()
    )
    scada["near_zero_power"] = scada["power_norm"].le(0.03)
    scada["high_wind_low_power"] = scada["wind_speed"].ge(6.0) & scada["power_norm"].le(0.05)
    scada["rated_power"] = scada["power_norm"].ge(0.80)
    scada["available_proxy"] = (~scada["sensor_extreme"]) & ~(scada["wind_speed"].ge(4.0) & scada["power_norm"].le(0.03))

    hourly_scada = (
        scada.groupby(["group", "hour_kst"], as_index=False)
        .agg(scada_wind_speed=("wind_speed", "mean"))
        .rename(columns={"group": "target", "hour_kst": "forecast_kst_dtm"})
    )
    hourly_weather = weather[["forecast_kst_dtm", "target", "nwp_ws_mean"]].copy()
    wind_compare = hourly_scada.merge(hourly_weather, on=["forecast_kst_dtm", "target"], how="left")
    wind_compare["nwp_over_scada"] = (wind_compare["nwp_ws_mean"] - wind_compare["scada_wind_speed"]) >= 3.0
    wind_compare["nwp_under_scada"] = (wind_compare["scada_wind_speed"] - wind_compare["nwp_ws_mean"]) >= 3.0
    wind_compare["month"] = wind_compare["forecast_kst_dtm"].dt.month
    wind_summary = (
        wind_compare.groupby(["month", "target"], as_index=False)
        .agg(
            nwp_over_scada_share=("nwp_over_scada", "mean"),
            nwp_under_scada_share=("nwp_under_scada", "mean"),
            scada_wind_mean=("scada_wind_speed", "mean"),
            nwp_wind_mean=("nwp_ws_mean", "mean"),
        )
    )

    rows = []
    for (month, target), part in scada.groupby(["month", "group"], sort=True):
        turbines = int(part["turbine"].nunique())
        rows.append(
            {
                "month": int(month),
                "month_label": month_label(month),
                "target": target,
                "turbines": turbines,
                "points": int(len(part)),
                "missing_or_extreme_share": round_float(part["missing_or_extreme"].mean(), 6),
                "negative_or_outlier_share": round_float(part["negative_or_outlier"].mean(), 6),
                "near_zero_power_share": round_float(part["near_zero_power"].mean(), 6),
                "high_wind_low_power_share": round_float(part["high_wind_low_power"].mean(), 6),
                "rated_power_share": round_float(part["rated_power"].mean(), 6),
                "availability_proxy": round_float(part["available_proxy"].mean(), 6),
                "is_focus_month": int(month in HIGH_MONTHS),
            }
        )
    out = pd.DataFrame(rows).merge(wind_summary, on=["month", "target"], how="left")
    for col in ["nwp_over_scada_share", "nwp_under_scada_share", "scada_wind_mean", "nwp_wind_mean"]:
        out[col] = out[col].map(lambda value: round_float(value, 6))
    return out


def build_monthly_overall(
    target_dist: pd.DataFrame,
    disagreement: pd.DataFrame,
    ramp: pd.DataFrame,
    scada_ops: pd.DataFrame,
) -> pd.DataFrame:
    base_rows = []
    for month, part in target_dist.groupby("month", sort=True):
        total_rows = part["rows"].sum()
        row = {
            "month": int(month),
            "month_label": month_label(month),
            "rows": int(total_rows),
            "mae_kwh": round_float(weighted_mean(part["mae_kwh"], part["rows"]), 6),
            "bias_kwh": round_float(weighted_mean(part["bias_kwh"], part["rows"]), 6),
            "cf_mean": round_float(weighted_mean(part["cf_mean"], part["rows"]), 6),
            "cf_std": round_float(weighted_mean(part["cf_std"], part["rows"]), 6),
            "low_generation_share": round_float(weighted_mean(part["low_generation_share"], part["rows"]), 6),
            "rated_generation_share": round_float(weighted_mean(part["rated_generation_share"], part["rows"]), 6),
            "middle_generation_share": round_float(weighted_mean(part["middle_generation_share"], part["rows"]), 6),
            "is_focus_month": int(month in HIGH_MONTHS),
        }
        base_rows.append(row)

    overall = pd.DataFrame(base_rows)
    for name, source, cols in [
        (
            "weather",
            disagreement,
            [
                "abs_ws_diff_mean",
                "direction_angle_diff_mean",
                "high_disagreement_share",
                "mae_gap_high_minus_low",
            ],
        ),
        (
            "ramp",
            ramp,
            ["ramp_event_share", "mae_gap_ramp_minus_non"],
        ),
        (
            "scada",
            scada_ops,
            [
                "missing_or_extreme_share",
                "high_wind_low_power_share",
                "availability_proxy",
                "nwp_over_scada_share",
                "nwp_under_scada_share",
            ],
        ),
    ]:
        agg_rows = []
        for month, part in source.groupby("month", sort=True):
            item = {"month": int(month)}
            weights = part["rows"] if "rows" in part.columns else part.get("points", pd.Series(1, index=part.index))
            for col in cols:
                item[col] = round_float(weighted_mean(part[col], weights), 6)
            agg_rows.append(item)
        overall = overall.merge(pd.DataFrame(agg_rows), on="month", how="left")
    return overall


def high_month_comparison(monthly_overall: pd.DataFrame) -> dict[str, Any]:
    focus = monthly_overall[monthly_overall["month"].isin(HIGH_MONTHS)]
    others = monthly_overall[~monthly_overall["month"].isin(HIGH_MONTHS)]
    metrics = [
        "mae_kwh",
        "low_generation_share",
        "rated_generation_share",
        "middle_generation_share",
        "abs_ws_diff_mean",
        "high_disagreement_share",
        "ramp_event_share",
        "high_wind_low_power_share",
        "nwp_over_scada_share",
        "nwp_under_scada_share",
    ]
    out: dict[str, Any] = {"focus_months": sorted(HIGH_MONTHS)}
    for metric in metrics:
        out[f"focus_{metric}"] = round_float(focus[metric].mean(), 6)
        out[f"other_{metric}"] = round_float(others[metric].mean(), 6)
        out[f"gap_{metric}"] = round_float(focus[metric].mean() - others[metric].mean(), 6)
    worst = monthly_overall.sort_values("mae_kwh", ascending=False).head(1).iloc[0]
    out["worst_month"] = int(worst["month"])
    out["worst_month_mae_kwh"] = round_float(worst["mae_kwh"], 6)
    return out


def render_report_ko(run: dict[str, Any]) -> str:
    comp = run["high_month_comparison"]
    worst_rows = run["month_hour_error_top"]
    lines = [
        "# 월별 MAE 원인 진단 보고서",
        "",
        "## 분석 목적",
        f"- 기준 prediction run: `{run['source_prediction_run_id']}`",
        "- 2024 validation residual에서 1/3/6/12월 MAE가 높은 이유를 target 분포, LDAPS/GFS 불일치, ramp event, 시간대별 오차, SCADA 운영상태 proxy로 분해합니다.",
        "- hidden test 정답을 쓰는 분석이 아니라, train/validation 기간에서 발생한 오차 원인을 설명하기 위한 진단 분석입니다.",
        "",
        "## 핵심 비교",
        f"- Focus months: {', '.join(str(m) for m in comp['focus_months'])}",
        f"- Focus months 평균 MAE: {fmt(comp['focus_mae_kwh'], 2)} kWh",
        f"- Other months 평균 MAE: {fmt(comp['other_mae_kwh'], 2)} kWh",
        f"- MAE gap: {fmt(comp['gap_mae_kwh'], 2)} kWh",
        f"- Focus months LDAPS/GFS 평균 절대 풍속 차이 gap: {fmt(comp['gap_abs_ws_diff_mean'], 3)} m/s",
        f"- Focus months ramp event share gap: {fmt_pct(comp['gap_ramp_event_share'], 2)}",
        f"- Focus months SCADA high-wind-low-power share gap: {fmt_pct(comp['gap_high_wind_low_power_share'], 2)}",
        "",
        "## 해석 가이드",
        "- `low_generation_share`가 높으면 실제로 발전이 거의 없는 구간이 많다는 뜻입니다. 이때 모델이 작은 발전량을 과대예측하면 MAE가 커질 수 있습니다.",
        "- `middle_generation_share`가 높으면 풍속-발전량 비선형 구간이 많아 상대적으로 예측이 어려울 수 있습니다.",
        "- `high_disagreement_share`와 `abs_ws_diff_mean`이 높으면 LDAPS와 GFS가 서로 다른 풍속을 예보한 구간이 많다는 뜻입니다.",
        "- `ramp_event_share`가 높고 ramp MAE gap이 크면 갑작스러운 기상/발전량 변화가 오차를 키웠을 가능성이 큽니다.",
        "- `high_wind_low_power_share`가 높으면 풍속은 충분한데 SCADA 발전량이 낮은 운영상태, 출력제한, 정지, 착빙 가능성을 의심할 수 있습니다.",
        "",
        "## Month x Hour worst cells",
        "| Month | Hour | Group | Rows | MAE kWh | Bias kWh | Actual mean kWh | CF mean |",
        "|---:|---:|---|---:|---:|---:|---:|---:|",
    ]
    for row in worst_rows[:12]:
        lines.append(
            "| {month} | {hour} | {target} | {rows} | {mae} | {bias} | {actual} | {cf} |".format(
                month=row["month"],
                hour=row["hour"],
                target=row["target"],
                rows=row["rows"],
                mae=fmt(row["mae_kwh"], 2),
                bias=fmt(row["bias_kwh"], 2),
                actual=fmt(row["actual_mean_kwh"], 2),
                cf=fmt_pct(row["cf_mean"], 2),
            )
        )
    return "\n".join(lines) + "\n"


def render_report_en(run: dict[str, Any]) -> str:
    comp = run["high_month_comparison"]
    lines = [
        "# Monthly MAE Diagnostics Report",
        "",
        "## Objective",
        f"- Source prediction run: `{run['source_prediction_run_id']}`",
        "- Diagnose why January, March, June, and December validation MAE is high by comparing target distribution, LDAPS/GFS disagreement, ramp events, month-hour error, and SCADA operation proxies.",
        "",
        "## Key Comparison",
        f"- Focus months: {', '.join(str(m) for m in comp['focus_months'])}",
        f"- Focus-month mean MAE: {fmt(comp['focus_mae_kwh'], 2)} kWh",
        f"- Other-month mean MAE: {fmt(comp['other_mae_kwh'], 2)} kWh",
        f"- MAE gap: {fmt(comp['gap_mae_kwh'], 2)} kWh",
        f"- LDAPS/GFS absolute wind-speed difference gap: {fmt(comp['gap_abs_ws_diff_mean'], 3)} m/s",
        f"- Ramp event share gap: {fmt_pct(comp['gap_ramp_event_share'], 2)}",
        f"- SCADA high-wind-low-power share gap: {fmt_pct(comp['gap_high_wind_low_power_share'], 2)}",
    ]
    return "\n".join(lines) + "\n"


def write_frame(frame: pd.DataFrame, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding="utf-8-sig")
    return str(path)


def create_analysis_run(
    train_dir: Path,
    report_dir: Path,
    validation_predictions_path: Path,
    run_id: str,
    source_prediction_run_id: str,
) -> dict[str, Any]:
    analysis_dir = report_dir / "analysis_runs"
    analysis_dir.mkdir(parents=True, exist_ok=True)

    validation = load_validation_predictions(validation_predictions_path)
    target_dist = build_monthly_target_distribution(validation)
    weather = build_group_weather(train_dir)
    enriched = add_weather_diagnostics(validation, weather)
    disagreement = build_monthly_weather_disagreement(enriched)
    enriched = add_ramp_diagnostics(enriched)
    ramp = build_monthly_ramp_summary(enriched)
    month_hour = build_month_hour_error(enriched)
    scada_ops = build_scada_monthly_operations(train_dir, weather)
    monthly_overall = build_monthly_overall(target_dist, disagreement, ramp, scada_ops)
    comparison = high_month_comparison(monthly_overall)
    month_hour_top = month_hour.head(36)

    paths = {
        "monthly_overall_csv_path": write_frame(monthly_overall, analysis_dir / f"{run_id}_monthly_overall.csv"),
        "monthly_target_distribution_csv_path": write_frame(
            target_dist, analysis_dir / f"{run_id}_monthly_target_distribution.csv"
        ),
        "monthly_weather_disagreement_csv_path": write_frame(
            disagreement, analysis_dir / f"{run_id}_monthly_weather_disagreement.csv"
        ),
        "monthly_ramp_summary_csv_path": write_frame(ramp, analysis_dir / f"{run_id}_monthly_ramp_summary.csv"),
        "month_hour_error_csv_path": write_frame(month_hour, analysis_dir / f"{run_id}_month_hour_error.csv"),
        "scada_monthly_operations_csv_path": write_frame(
            scada_ops, analysis_dir / f"{run_id}_scada_monthly_operations.csv"
        ),
    }

    run = {
        "run_id": run_id,
        "run_name": "Monthly Error Diagnostics",
        "run_type": "analysis",
        "analysis_type": "monthly_error_diagnostics",
        "created_at_utc": utc_now_string(),
        "source_prediction_run_id": source_prediction_run_id,
        "source_validation_predictions_path": str(validation_predictions_path),
        "description": "Monthly diagnostics for high validation MAE months using target distribution, LDAPS/GFS disagreement, ramp events, month-hour residuals, and SCADA operation proxies.",
        "method": {
            "focus_months": sorted(HIGH_MONTHS),
            "validation_period": "2024-01-01 01:00:00 ~ 2025-01-01 00:00:00",
            "prediction_residual_source": str(validation_predictions_path),
            "weather_disagreement": "Group-nearby LDAPS 50m mean wind versus GFS 100m wind at grid 5.",
            "ramp_event": "Top 10% by target for 1h/3h NWP wind ramp or actual capacity-factor ramp.",
            "scada_operation_proxy": "10-minute SCADA turbine points aggregated by month and group.",
        },
        "summary_cards": [
            {
                "label": "Source run",
                "value": source_prediction_run_id,
                "note": "validation residual 기준",
                "format": "text",
            },
            {
                "label": "Focus MAE",
                "value": comparison["focus_mae_kwh"],
                "note": "1/3/6/12월 평균",
                "format": "number",
            },
            {
                "label": "Other MAE",
                "value": comparison["other_mae_kwh"],
                "note": "그 외 월 평균",
                "format": "number",
            },
            {
                "label": "MAE Gap",
                "value": comparison["gap_mae_kwh"],
                "note": "focus - other",
                "format": "number",
            },
            {
                "label": "Worst Month",
                "value": month_label(comparison["worst_month"]),
                "note": f"MAE {fmt(comparison['worst_month_mae_kwh'], 1)} kWh",
                "format": "text",
            },
        ],
        "high_month_comparison": comparison,
        "monthly_overall": monthly_overall.to_dict(orient="records"),
        "monthly_target_distribution": target_dist.to_dict(orient="records"),
        "monthly_weather_disagreement": disagreement.to_dict(orient="records"),
        "monthly_ramp_summary": ramp.to_dict(orient="records"),
        "month_hour_error_top": month_hour_top.to_dict(orient="records"),
        "scada_monthly_operations": scada_ops.to_dict(orient="records"),
        "artifacts": {
            "run_json_path": str(analysis_dir / f"{run_id}.json"),
            "report_path": str(report_dir / f"{run_id}_report.md"),
            "report_ko_path": str(report_dir / f"{run_id}_report_ko.md"),
            "report_en_path": str(report_dir / f"{run_id}_report_en.md"),
            **paths,
        },
    }
    run["report_markdown_ko"] = render_report_ko(run)
    run["report_markdown_en"] = render_report_en(run)
    run["report_markdown"] = run["report_markdown_ko"]

    report_path = Path(run["artifacts"]["report_path"])
    report_ko_path = Path(run["artifacts"]["report_ko_path"])
    report_en_path = Path(run["artifacts"]["report_en_path"])
    report_path.write_text(run["report_markdown_ko"], encoding="utf-8")
    report_ko_path.write_text(run["report_markdown_ko"], encoding="utf-8")
    report_en_path.write_text(run["report_markdown_en"], encoding="utf-8")
    Path(run["artifacts"]["run_json_path"]).write_text(
        json.dumps(run, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    build_dashboard()
    return run


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze monthly validation MAE drivers.")
    parser.add_argument("--train-dir", type=Path, default=DEFAULT_TRAIN_DIR)
    parser.add_argument("--report-dir", type=Path, default=REPORT_DIR)
    parser.add_argument("--validation-predictions", type=Path, default=DEFAULT_VALIDATION_PREDICTIONS)
    parser.add_argument("--source-run-id", default=DEFAULT_SOURCE_RUN_ID)
    parser.add_argument("--run-id", default=RUN_ID)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run = create_analysis_run(
        train_dir=args.train_dir,
        report_dir=args.report_dir,
        validation_predictions_path=args.validation_predictions,
        run_id=args.run_id,
        source_prediction_run_id=args.source_run_id,
    )
    print(json.dumps({"run_id": run["run_id"], "run_json_path": run["artifacts"]["run_json_path"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
