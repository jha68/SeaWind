from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


TARGET_COLS = ["kpx_group_1", "kpx_group_2", "kpx_group_3"]
CAPACITY_KWH = {
    "kpx_group_1": 21600.0,
    "kpx_group_2": 21600.0,
    "kpx_group_3": 21000.0,
}
REGIME_ORDER = [
    "low_wind",
    "normal_ramp_up",
    "rated_or_saturated",
    "curtailment_suspected",
    "stopped_or_fault",
    "unstable_or_sensor_abnormal",
]
REGIME_KO = {
    "low_wind": "저풍속",
    "normal_ramp_up": "정상 증가 구간",
    "rated_or_saturated": "정격/포화 구간",
    "curtailment_suspected": "출력제한 의심",
    "stopped_or_fault": "정지/고장 의심",
    "unstable_or_sensor_abnormal": "불안정/센서 이상",
}
GROUP_CONFIG = {
    "kpx_group_1": {
        "source": "vestas",
        "prefix": "vestas",
        "turbines": range(1, 7),
        "turbine_energy_limit_kwh_10m": 600.0,
    },
    "kpx_group_2": {
        "source": "vestas",
        "prefix": "vestas",
        "turbines": range(7, 13),
        "turbine_energy_limit_kwh_10m": 600.0,
    },
    "kpx_group_3": {
        "source": "unison",
        "prefix": "unison",
        "turbines": range(1, 6),
        "turbine_energy_limit_kwh_10m": 700.0,
    },
}


def utc_now_string() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def finite_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        converted = float(value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(converted):
        return None
    return converted


def round_float(value: Any, digits: int = 6) -> float | None:
    converted = finite_float(value)
    if converted is None:
        return None
    return round(converted, digits)


def fmt(value: Any, digits: int = 3) -> str:
    converted = finite_float(value)
    if converted is None:
        return "N/A"
    return f"{converted:.{digits}f}"


def fmt_pct(value: Any, digits: int = 1) -> str:
    converted = finite_float(value)
    if converted is None:
        return "N/A"
    return f"{converted * 100:.{digits}f}%"


def load_scada_group(path: Path, group: str, config: dict[str, Any]) -> pd.DataFrame:
    prefix = config["prefix"]
    turbines = list(config["turbines"])
    usecols = ["kst_dtm"]
    for turbine_id in turbines:
        usecols.extend(
            [
                f"{prefix}_wtg{turbine_id:02d}_power_kw10m",
                f"{prefix}_wtg{turbine_id:02d}_ws",
                f"{prefix}_wtg{turbine_id:02d}_wd",
            ]
        )

    raw = pd.read_csv(path, usecols=usecols, parse_dates=["kst_dtm"])
    frames = []
    for turbine_id in turbines:
        frame = pd.DataFrame(
            {
                "kst_dtm": raw["kst_dtm"],
                "group": group,
                "turbine": f"{prefix}_wtg{turbine_id:02d}",
                "source": config["source"],
                "turbine_energy_limit_kwh_10m": config["turbine_energy_limit_kwh_10m"],
                "power_raw_kwh_10m": pd.to_numeric(
                    raw[f"{prefix}_wtg{turbine_id:02d}_power_kw10m"], errors="coerce"
                ),
                "wind_speed": pd.to_numeric(raw[f"{prefix}_wtg{turbine_id:02d}_ws"], errors="coerce"),
                "wind_direction": pd.to_numeric(raw[f"{prefix}_wtg{turbine_id:02d}_wd"], errors="coerce"),
            }
        )
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def load_scada_long(train_dir: Path) -> pd.DataFrame:
    source_paths = {
        "vestas": train_dir / "scada_vestas_train.csv",
        "unison": train_dir / "scada_unison_train.csv",
    }
    frames = []
    for group, config in GROUP_CONFIG.items():
        frames.append(load_scada_group(source_paths[config["source"]], group, config))

    data = pd.concat(frames, ignore_index=True)
    limit = data["turbine_energy_limit_kwh_10m"]
    data["power_clipped_kwh_10m"] = data["power_raw_kwh_10m"].clip(lower=0, upper=limit)
    data.loc[data["power_raw_kwh_10m"].isna(), "power_clipped_kwh_10m"] = np.nan
    data["power_norm"] = data["power_clipped_kwh_10m"] / limit

    data["sensor_extreme"] = (
        data["power_raw_kwh_10m"].lt(-50)
        | data["power_raw_kwh_10m"].gt(limit * 1.20)
        | data["wind_speed"].lt(0)
        | data["wind_speed"].gt(40)
        | data["wind_speed"].isna()
        | data["power_raw_kwh_10m"].isna()
    )
    data["ws_bin"] = (data["wind_speed"].clip(lower=0, upper=30) * 2).round() / 2
    return data


def build_power_curve(scada: pd.DataFrame) -> pd.DataFrame:
    curve_source = scada[
        (~scada["sensor_extreme"])
        & scada["wind_speed"].between(0, 30, inclusive="both")
        & scada["power_norm"].notna()
    ].copy()
    curve = (
        curve_source.groupby(["group", "ws_bin"], as_index=False)
        .agg(
            median_power_norm=("power_norm", "median"),
            mean_power_norm=("power_norm", "mean"),
            samples=("power_norm", "size"),
        )
        .sort_values(["group", "ws_bin"])
    )
    smoothed = []
    for group, group_curve in curve.groupby("group", sort=False):
        group_curve = group_curve.sort_values("ws_bin").copy()
        group_curve["expected_power_norm"] = (
            group_curve["median_power_norm"].rolling(window=5, center=True, min_periods=1).median()
        )
        smoothed.append(group_curve)
    return pd.concat(smoothed, ignore_index=True)


def label_regimes(scada: pd.DataFrame, curve: pd.DataFrame) -> pd.DataFrame:
    labeled = scada.merge(
        curve[["group", "ws_bin", "expected_power_norm"]],
        on=["group", "ws_bin"],
        how="left",
    )
    labeled["residual_norm"] = labeled["power_norm"] - labeled["expected_power_norm"]

    regime = pd.Series("normal_ramp_up", index=labeled.index, dtype="object")
    valid = (~labeled["sensor_extreme"]) & labeled["power_norm"].notna() & labeled["wind_speed"].notna()
    low_wind = valid & labeled["wind_speed"].lt(3.0) & labeled["power_norm"].lt(0.05)
    stopped = valid & labeled["wind_speed"].ge(4.0) & labeled["power_norm"].le(0.03)
    rated = valid & labeled["wind_speed"].ge(11.5) & labeled["power_norm"].ge(0.80)
    curtailment = (
        valid
        & regime.eq("normal_ramp_up")
        & labeled["wind_speed"].ge(6.0)
        & labeled["expected_power_norm"].ge(0.25)
        & labeled["residual_norm"].le(-0.25)
        & labeled["power_norm"].gt(0.03)
    )
    inconsistent = valid & labeled["wind_speed"].lt(3.0) & labeled["power_norm"].gt(0.20)

    regime.loc[low_wind] = "low_wind"
    regime.loc[stopped] = "stopped_or_fault"
    regime.loc[rated] = "rated_or_saturated"
    regime.loc[curtailment] = "curtailment_suspected"
    regime.loc[inconsistent | labeled["sensor_extreme"]] = "unstable_or_sensor_abnormal"

    labeled["regime"] = pd.Categorical(regime, categories=REGIME_ORDER, ordered=True)
    labeled["regime_ko"] = labeled["regime"].astype(str).map(REGIME_KO)
    labeled["hour_kst"] = labeled["kst_dtm"].dt.ceil("h")
    return labeled


def eta_squared(frame: pd.DataFrame, category_col: str, value_col: str) -> float | None:
    valid = frame[[category_col, value_col]].dropna()
    if valid.empty or valid[value_col].nunique() <= 1:
        return None
    overall_mean = valid[value_col].mean()
    total_ss = ((valid[value_col] - overall_mean) ** 2).sum()
    if total_ss <= 0:
        return None
    group_stats = valid.groupby(category_col, observed=False)[value_col].agg(["mean", "size"])
    between_ss = (group_stats["size"] * (group_stats["mean"] - overall_mean) ** 2).sum()
    return float(between_ss / total_ss)


def build_hourly_relation(labeled: pd.DataFrame, labels_path: Path) -> pd.DataFrame:
    group_hour = (
        labeled.groupby(["group", "hour_kst"], observed=False)
        .agg(
            scada_generation_kwh=("power_clipped_kwh_10m", "sum"),
            mean_wind_speed=("wind_speed", "mean"),
            median_wind_speed=("wind_speed", "median"),
            turbine_points=("regime", "size"),
            extreme_sensor_points=("sensor_extreme", "sum"),
        )
        .reset_index()
    )
    counts = (
        labeled.groupby(["group", "hour_kst", "regime"], observed=False)
        .size()
        .rename("points")
        .reset_index()
    )
    total_points = counts.groupby(["group", "hour_kst"], observed=False)["points"].transform("sum")
    counts["share"] = counts["points"] / total_points
    share_wide = counts.pivot_table(
        index=["group", "hour_kst"],
        columns="regime",
        values="share",
        fill_value=0.0,
        observed=False,
    ).reset_index()
    for regime in REGIME_ORDER:
        if regime not in share_wide.columns:
            share_wide[regime] = 0.0
    share_wide = share_wide[["group", "hour_kst", *REGIME_ORDER]]

    dominant_idx = counts.groupby(["group", "hour_kst"], observed=False)["share"].idxmax()
    dominant = counts.loc[dominant_idx, ["group", "hour_kst", "regime", "share"]].rename(
        columns={"regime": "dominant_regime", "share": "dominant_regime_share"}
    )
    hourly = group_hour.merge(share_wide, on=["group", "hour_kst"], how="left")
    hourly = hourly.merge(dominant, on=["group", "hour_kst"], how="left")

    labels = pd.read_csv(labels_path, parse_dates=["kst_dtm"])
    labels_long = labels.melt(id_vars="kst_dtm", value_vars=TARGET_COLS, var_name="group", value_name="actual_kwh")
    hourly = hourly.merge(labels_long, left_on=["hour_kst", "group"], right_on=["kst_dtm", "group"], how="left")
    hourly.drop(columns=["kst_dtm"], inplace=True)
    hourly["capacity_kwh"] = hourly["group"].map(CAPACITY_KWH)
    hourly["actual_capacity_factor"] = hourly["actual_kwh"] / hourly["capacity_kwh"]
    hourly["scada_capacity_factor"] = hourly["scada_generation_kwh"] / hourly["capacity_kwh"]
    hourly["dominant_regime"] = hourly["dominant_regime"].astype(str)
    hourly["dominant_regime_ko"] = hourly["dominant_regime"].map(REGIME_KO)
    return hourly.sort_values(["group", "hour_kst"])


def relation_summaries(labeled: pd.DataFrame, hourly: pd.DataFrame, curve: pd.DataFrame) -> dict[str, Any]:
    point_counts = (
        labeled.groupby(["group", "regime"], observed=False)
        .size()
        .rename("points")
        .reset_index()
    )
    point_counts["group_points"] = point_counts.groupby("group", observed=False)["points"].transform("sum")
    point_counts["point_share"] = point_counts["points"] / point_counts["group_points"]
    regime_distribution = [
        {
            "group": row.group,
            "regime": str(row.regime),
            "regime_ko": REGIME_KO[str(row.regime)],
            "points": int(row.points),
            "point_share": round_float(row.point_share),
        }
        for row in point_counts.itertuples(index=False)
    ]

    valid_hourly = hourly.dropna(subset=["actual_kwh", "actual_capacity_factor"]).copy()
    generation_by_regime = (
        valid_hourly.groupby(["group", "dominant_regime"], observed=False)
        .agg(
            hours=("actual_kwh", "size"),
            mean_generation_kwh=("actual_kwh", "mean"),
            median_generation_kwh=("actual_kwh", "median"),
            mean_capacity_factor=("actual_capacity_factor", "mean"),
            median_capacity_factor=("actual_capacity_factor", "median"),
            mean_scada_generation_kwh=("scada_generation_kwh", "mean"),
            mean_dominant_regime_share=("dominant_regime_share", "mean"),
        )
        .reset_index()
    )
    generation_by_regime["dominant_regime_ko"] = generation_by_regime["dominant_regime"].map(REGIME_KO)

    generation_rows = []
    for row in generation_by_regime.itertuples(index=False):
        generation_rows.append(
            {
                "group": row.group,
                "regime": row.dominant_regime,
                "regime_ko": row.dominant_regime_ko,
                "hours": int(row.hours),
                "mean_generation_kwh": round_float(row.mean_generation_kwh, 3),
                "median_generation_kwh": round_float(row.median_generation_kwh, 3),
                "mean_capacity_factor": round_float(row.mean_capacity_factor),
                "median_capacity_factor": round_float(row.median_capacity_factor),
                "mean_scada_generation_kwh": round_float(row.mean_scada_generation_kwh, 3),
                "mean_dominant_regime_share": round_float(row.mean_dominant_regime_share),
            }
        )

    correlation_rows = []
    group_relation_rows = []
    for group, group_hourly in valid_hourly.groupby("group"):
        scada_corr = group_hourly["scada_generation_kwh"].corr(group_hourly["actual_kwh"])
        regime_eta = eta_squared(group_hourly, "dominant_regime", "actual_capacity_factor")
        mean_cf_by_regime = group_hourly.groupby("dominant_regime", observed=False)["actual_capacity_factor"].mean()
        cf_spread = mean_cf_by_regime.max() - mean_cf_by_regime.min()
        top_abs_corr = None
        for regime in REGIME_ORDER:
            if group_hourly[regime].nunique(dropna=True) <= 1:
                corr = None
            else:
                corr = group_hourly[regime].corr(group_hourly["actual_capacity_factor"])
            item = {
                "group": group,
                "regime": regime,
                "regime_ko": REGIME_KO[regime],
                "correlation_with_capacity_factor": round_float(corr),
            }
            correlation_rows.append(item)
            if corr is not None and np.isfinite(corr):
                if top_abs_corr is None or abs(corr) > abs(top_abs_corr["correlation_with_capacity_factor"]):
                    top_abs_corr = item
        group_relation_rows.append(
            {
                "group": group,
                "hours_with_label": int(group_hourly.shape[0]),
                "scada_actual_corr": round_float(scada_corr),
                "dominant_regime_eta_squared": round_float(regime_eta),
                "capacity_factor_spread_by_regime": round_float(cf_spread),
                "strongest_regime_relation": None if top_abs_corr is None else top_abs_corr["regime"],
                "strongest_regime_relation_ko": None if top_abs_corr is None else top_abs_corr["regime_ko"],
                "strongest_regime_corr": None
                if top_abs_corr is None
                else top_abs_corr["correlation_with_capacity_factor"],
            }
        )

    power_curve_rows = []
    for row in curve.itertuples(index=False):
        power_curve_rows.append(
            {
                "group": row.group,
                "ws_bin": round_float(row.ws_bin, 2),
                "median_power_norm": round_float(row.median_power_norm),
                "mean_power_norm": round_float(row.mean_power_norm),
                "expected_power_norm": round_float(row.expected_power_norm),
                "samples": int(row.samples),
            }
        )

    mean_scada_corr = np.nanmean(
        [row["scada_actual_corr"] for row in group_relation_rows if row["scada_actual_corr"] is not None]
    )
    mean_eta = np.nanmean(
        [
            row["dominant_regime_eta_squared"]
            for row in group_relation_rows
            if row["dominant_regime_eta_squared"] is not None
        ]
    )
    most_common = point_counts.sort_values("points", ascending=False).iloc[0]
    summary_cards = [
        {
            "label": "Analyzed SCADA points",
            "value": int(labeled.shape[0]),
            "note": "turbine x 10-minute rows",
            "format": "integer",
        },
        {
            "label": "Hourly group rows",
            "value": int(hourly.shape[0]),
            "note": "group x hour rows",
            "format": "integer",
        },
        {
            "label": "Mean SCADA-label corr",
            "value": round_float(mean_scada_corr),
            "note": "hourly generation check",
            "format": "number",
        },
        {
            "label": "Mean regime eta^2",
            "value": round_float(mean_eta),
            "note": "generation variance explained",
            "format": "number",
        },
        {
            "label": "Most common regime",
            "value": REGIME_KO[str(most_common.regime)],
            "note": f"{most_common.group} / {most_common.point_share:.1%}",
            "format": "text",
        },
    ]

    return {
        "summary_cards": summary_cards,
        "regime_distribution": regime_distribution,
        "generation_by_regime": generation_rows,
        "correlation_by_regime": correlation_rows,
        "group_relation_summary": group_relation_rows,
        "power_curve": power_curve_rows,
    }


def render_report_ko(run: dict[str, Any]) -> str:
    cards = {item["label"]: item for item in run["summary_cards"]}
    group_rows = run["group_relation_summary"]
    generation_rows = [row for row in run["generation_by_regime"] if row["hours"] > 0]
    top_corr_rows = sorted(
        [row for row in run["correlation_by_regime"] if row["correlation_with_capacity_factor"] is not None],
        key=lambda row: (row["group"], -abs(row["correlation_with_capacity_factor"])),
    )
    top_corr_rows = [
        next(row for row in top_corr_rows if row["group"] == group)
        for group in TARGET_COLS
        if any(row["group"] == group for row in top_corr_rows)
    ]

    lines = [
        "# SCADA 발전기 상태 분석 보고서",
        "",
        "## 분석 모델 설명",
        "- 목적: SCADA 10분 실측값으로 발전기 상태(regime)를 추정하고, 이 상태가 시간별 KPX 발전량과 직접적인 관련이 있는지 확인합니다.",
        "- 입력: VESTAS/UNISON SCADA 발전량, 풍속, 풍향과 `train_labels.csv`의 kpx_group 발전량입니다.",
        "- 정제: VESTAS 발전기는 10분당 0~600kWh, UNISON 발전기는 0~700kWh 범위로 발전량을 clip했습니다. 매우 큰 음수/양수와 비정상 풍속은 센서 이상 후보로 분리했습니다.",
        "- 상태 라벨링: 그룹별 SCADA 풍속 bin의 median power curve를 만들고, 풍속/발전량/기대 발전량 대비 residual을 이용해 저풍속, 정상 증가, 정격/포화, 출력제한 의심, 정지/고장 의심, 불안정/센서 이상으로 라벨링했습니다.",
        "- 시간 결합: 발전기별 10분 상태를 `ceil('h')` 기준으로 시간별 그룹 상태 비중으로 집계한 뒤 KPX 시간별 라벨과 결합했습니다.",
        "",
        "## 요약",
        f"- 분석한 발전기-10분 row: {cards['Analyzed SCADA points']['value']:,}",
        f"- 시간별 그룹 row: {cards['Hourly group rows']['value']:,}",
        f"- SCADA 집계 발전량과 KPX 라벨의 평균 상관계수: {fmt(cards['Mean SCADA-label corr']['value'], 4)}",
        f"- dominant regime만으로 설명되는 발전량 분산 비율 eta^2 평균: {fmt(cards['Mean regime eta^2']['value'], 4)}",
        f"- 가장 흔한 상태: {cards['Most common regime']['value']} ({cards['Most common regime']['note']})",
        "",
        "## 그룹별 관계 요약",
        "| Group | Label hours | SCADA-label corr | Regime eta^2 | CF spread by regime | Strongest regime relation | Corr |",
        "|---|---:|---:|---:|---:|---|---:|",
    ]
    for row in group_rows:
        lines.append(
            "| {group} | {hours_with_label:,} | {corr} | {eta} | {spread} | {regime} | {regime_corr} |".format(
                group=row["group"],
                hours_with_label=row["hours_with_label"],
                corr=fmt(row["scada_actual_corr"], 4),
                eta=fmt(row["dominant_regime_eta_squared"], 4),
                spread=fmt(row["capacity_factor_spread_by_regime"], 4),
                regime=row["strongest_regime_relation_ko"] or "N/A",
                regime_corr=fmt(row["strongest_regime_corr"], 4),
            )
        )

    lines.extend(
        [
            "",
            "## 상태별 평균 발전량",
            "| Group | Dominant regime | Hours | Mean kWh | Median kWh | Mean CF | Dominant share |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in generation_rows:
        lines.append(
            "| {group} | {regime} | {hours:,} | {mean_kwh} | {median_kwh} | {mean_cf} | {share} |".format(
                group=row["group"],
                regime=row["regime_ko"],
                hours=row["hours"],
                mean_kwh=fmt(row["mean_generation_kwh"], 1),
                median_kwh=fmt(row["median_generation_kwh"], 1),
                mean_cf=fmt_pct(row["mean_capacity_factor"], 1),
                share=fmt_pct(row["mean_dominant_regime_share"], 1),
            )
        )

    lines.extend(
        [
            "",
            "## 가장 강한 상태 비중 상관",
            "| Group | Regime share | Corr with capacity factor |",
            "|---|---|---:|",
        ]
    )
    for row in top_corr_rows:
        lines.append(
            f"| {row['group']} | {row['regime_ko']} | {fmt(row['correlation_with_capacity_factor'], 4)} |"
        )

    lines.extend(
        [
            "",
            "## 해석",
            "- SCADA 집계 발전량과 KPX 라벨의 상관이 매우 높으면 SCADA 기반 상태 라벨이 KPX 발전량을 설명하는 데 쓸 수 있는 신호라는 뜻입니다.",
            "- `rated_or_saturated` 비중은 보통 발전량과 양의 관계를 보이고, `low_wind`와 `stopped_or_fault` 비중은 낮은 발전량과 연결됩니다.",
            "- `curtailment_suspected`는 풍속 대비 발전량이 기대 power curve보다 낮은 구간입니다. 이후에는 GFS/LDAPS만으로 이 상태 확률을 예측하는 classifier를 만들고, 그 확률을 발전량 예측 모델 feature로 넣는 실험이 가능합니다.",
        ]
    )
    return "\n".join(lines) + "\n"


def render_report_en(run: dict[str, Any]) -> str:
    cards = {item["label"]: item for item in run["summary_cards"]}
    group_rows = run["group_relation_summary"]
    generation_rows = [row for row in run["generation_by_regime"] if row["hours"] > 0]
    top_corr_rows = sorted(
        [row for row in run["correlation_by_regime"] if row["correlation_with_capacity_factor"] is not None],
        key=lambda row: (row["group"], -abs(row["correlation_with_capacity_factor"])),
    )
    top_corr_rows = [
        next(row for row in top_corr_rows if row["group"] == group)
        for group in TARGET_COLS
        if any(row["group"] == group for row in top_corr_rows)
    ]

    lines = [
        "# SCADA Generator Regime Analysis Report",
        "",
        "## Analysis Model",
        "- Objective: estimate generator operating regimes from 10-minute SCADA records and test whether those regimes are directly related to hourly KPX generation.",
        "- Inputs: VESTAS/UNISON SCADA power, wind speed, wind direction, and `train_labels.csv` KPX group generation.",
        "- Cleaning: VESTAS power was clipped to 0-600kWh per 10 minutes and UNISON power to 0-700kWh per 10 minutes. Extreme raw power and invalid wind-speed records were separated as sensor-abnormal candidates.",
        "- Regime labeling: group-level median power curves were built by SCADA wind-speed bins. Wind speed, clipped power, and residual to expected power were then used to label low wind, normal ramp-up, rated/saturated, curtailment suspected, stopped/fault suspected, and unstable/sensor-abnormal regimes.",
        "- Hourly join: turbine-level 10-minute regimes were aggregated with `ceil('h')` and joined to the hourly KPX labels.",
        "",
        "## Summary",
        f"- Analyzed turbine-10-minute rows: {cards['Analyzed SCADA points']['value']:,}",
        f"- Hourly group rows: {cards['Hourly group rows']['value']:,}",
        f"- Mean correlation between SCADA aggregated generation and KPX labels: {fmt(cards['Mean SCADA-label corr']['value'], 4)}",
        f"- Mean eta^2 of dominant regime against capacity factor: {fmt(cards['Mean regime eta^2']['value'], 4)}",
        f"- Most common regime: {cards['Most common regime']['value']} ({cards['Most common regime']['note']})",
        "",
        "## Group Relationship Summary",
        "| Group | Label hours | SCADA-label corr | Regime eta^2 | CF spread by regime | Strongest regime relation | Corr |",
        "|---|---:|---:|---:|---:|---|---:|",
    ]
    for row in group_rows:
        lines.append(
            "| {group} | {hours_with_label:,} | {corr} | {eta} | {spread} | {regime} | {regime_corr} |".format(
                group=row["group"],
                hours_with_label=row["hours_with_label"],
                corr=fmt(row["scada_actual_corr"], 4),
                eta=fmt(row["dominant_regime_eta_squared"], 4),
                spread=fmt(row["capacity_factor_spread_by_regime"], 4),
                regime=row["strongest_regime_relation"] or "N/A",
                regime_corr=fmt(row["strongest_regime_corr"], 4),
            )
        )

    lines.extend(
        [
            "",
            "## Generation By Regime",
            "| Group | Dominant regime | Hours | Mean kWh | Median kWh | Mean CF | Dominant share |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in generation_rows:
        lines.append(
            "| {group} | {regime} | {hours:,} | {mean_kwh} | {median_kwh} | {mean_cf} | {share} |".format(
                group=row["group"],
                regime=row["regime"],
                hours=row["hours"],
                mean_kwh=fmt(row["mean_generation_kwh"], 1),
                median_kwh=fmt(row["median_generation_kwh"], 1),
                mean_cf=fmt_pct(row["mean_capacity_factor"], 1),
                share=fmt_pct(row["mean_dominant_regime_share"], 1),
            )
        )

    lines.extend(
        [
            "",
            "## Strongest Regime-Share Correlation",
            "| Group | Regime share | Corr with capacity factor |",
            "|---|---|---:|",
        ]
    )
    for row in top_corr_rows:
        lines.append(f"| {row['group']} | {row['regime']} | {fmt(row['correlation_with_capacity_factor'], 4)} |")

    lines.extend(
        [
            "",
            "## Interpretation",
            "- High correlation between SCADA aggregated generation and KPX labels means the SCADA-derived regime labels are aligned with the target generation signal.",
            "- `rated_or_saturated` usually carries a positive relationship with generation, while `low_wind` and `stopped_or_fault` are tied to low generation.",
            "- `curtailment_suspected` marks cases where power is lower than the empirical SCADA power curve would expect for the observed wind speed. The next modeling step is to train a GFS/LDAPS-only regime classifier and feed predicted regime probabilities into the power forecasting model.",
        ]
    )
    return "\n".join(lines) + "\n"


def create_analysis_run(train_dir: Path, report_dir: Path, run_id: str) -> dict[str, Any]:
    analysis_dir = report_dir / "analysis_runs"
    analysis_dir.mkdir(parents=True, exist_ok=True)

    scada = load_scada_long(train_dir)
    curve = build_power_curve(scada)
    labeled = label_regimes(scada, curve)
    hourly = build_hourly_relation(labeled, train_dir / "train_labels.csv")
    summaries = relation_summaries(labeled, hourly, curve)

    hourly_path = analysis_dir / f"{run_id}_hourly.csv"
    distribution_path = analysis_dir / f"{run_id}_regime_distribution.csv"
    generation_path = analysis_dir / f"{run_id}_generation_by_regime.csv"
    correlation_path = analysis_dir / f"{run_id}_correlation_by_regime.csv"
    curve_path = analysis_dir / f"{run_id}_power_curve.csv"
    json_path = analysis_dir / f"{run_id}.json"
    report_path = report_dir / f"{run_id}_report.md"
    report_en_path = report_dir / f"{run_id}_report_en.md"
    report_ko_path = report_dir / f"{run_id}_report_ko.md"

    hourly_export = hourly.copy()
    hourly_export["hour_kst"] = hourly_export["hour_kst"].dt.strftime("%Y-%m-%d %H:%M:%S")
    hourly_export.to_csv(hourly_path, index=False, encoding="utf-8-sig")
    pd.DataFrame(summaries["regime_distribution"]).to_csv(distribution_path, index=False, encoding="utf-8-sig")
    pd.DataFrame(summaries["generation_by_regime"]).to_csv(generation_path, index=False, encoding="utf-8-sig")
    pd.DataFrame(summaries["correlation_by_regime"]).to_csv(correlation_path, index=False, encoding="utf-8-sig")
    pd.DataFrame(summaries["power_curve"]).to_csv(curve_path, index=False, encoding="utf-8-sig")

    run = {
        "run_id": run_id,
        "run_name": "SCADA Regime Analysis",
        "run_type": "analysis",
        "analysis_type": "scada_regime",
        "created_at_utc": utc_now_string(),
        "description": "SCADA rule-based generator regime analysis and relation to KPX group generation.",
        "method": {
            "power_cleaning": "VESTAS clipped to 0-600kWh/10m, UNISON clipped to 0-700kWh/10m; extreme raw records flagged separately.",
            "power_curve": "Group-level median SCADA power_norm by 0.5m/s wind-speed bins with centered rolling median smoothing.",
            "regime_rules": {
                "low_wind": "wind_speed < 3.0 and power_norm < 0.05",
                "stopped_or_fault": "wind_speed >= 4.0 and power_norm <= 0.03",
                "rated_or_saturated": "wind_speed >= 11.5 and power_norm >= 0.80",
                "curtailment_suspected": "wind_speed >= 6.0, expected_power_norm >= 0.25, residual_norm <= -0.25, and power_norm > 0.03",
                "unstable_or_sensor_abnormal": "extreme raw power, invalid wind speed, or physically inconsistent low wind with high power",
            },
        },
        **summaries,
        "artifacts": {
            "run_json_path": str(json_path),
            "hourly_csv_path": str(hourly_path),
            "regime_distribution_csv_path": str(distribution_path),
            "generation_by_regime_csv_path": str(generation_path),
            "correlation_by_regime_csv_path": str(correlation_path),
            "power_curve_csv_path": str(curve_path),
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
    parser = argparse.ArgumentParser(description="Analyze SCADA generator regimes and dashboard artifacts.")
    parser.add_argument("--train-dir", type=Path, default=Path("open/train"), help="Directory with train CSV files.")
    parser.add_argument("--report-dir", type=Path, default=Path("reports"), help="Dashboard report directory.")
    parser.add_argument("--run-id", default="scada_regime_analysis", help="Stable analysis run id.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run = create_analysis_run(args.train_dir, args.report_dir, args.run_id)
    print(json.dumps({"run_id": run["run_id"], "run_json_path": run["artifacts"]["run_json_path"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
