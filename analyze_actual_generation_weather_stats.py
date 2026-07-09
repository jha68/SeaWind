from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from analyze_scada_regimes import CAPACITY_KWH, TARGET_COLS, load_scada_long, round_float
from report_results import build_dashboard


RUN_ID = "actual_generation_weather_stats"
REPORT_DIR = Path("reports")
DEFAULT_TRAIN_DIR = Path("open/train")
WIND_SPEED_BINS = [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 25, 30, np.inf]
WIND_SPEED_LABELS = [
    "0-2",
    "2-4",
    "4-6",
    "6-8",
    "8-10",
    "10-12",
    "12-14",
    "14-16",
    "16-18",
    "18-20",
    "20-25",
    "25-30",
    "30+",
]
DIRECTION_LABELS = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
DIRECTION_KO = {
    "N": "북",
    "NE": "북동",
    "E": "동",
    "SE": "남동",
    "S": "남",
    "SW": "남서",
    "W": "서",
    "NW": "북서",
}


def utc_now_string() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def fmt(value: Any, digits: int = 2) -> str:
    if value is None:
        return "N/A"
    try:
        converted = float(value)
    except (TypeError, ValueError):
        return "N/A"
    if not np.isfinite(converted):
        return "N/A"
    return f"{converted:.{digits}f}"


def fmt_pct(value: Any, digits: int = 1) -> str:
    if value is None:
        return "N/A"
    try:
        converted = float(value)
    except (TypeError, ValueError):
        return "N/A"
    if not np.isfinite(converted):
        return "N/A"
    return f"{converted * 100:.{digits}f}%"


def load_labels_long(labels_path: Path) -> pd.DataFrame:
    labels = pd.read_csv(labels_path, parse_dates=["kst_dtm"])
    long = labels.melt(id_vars="kst_dtm", value_vars=TARGET_COLS, var_name="group", value_name="generation_kwh")
    long = long.dropna(subset=["generation_kwh"]).copy()
    long["generation_kwh"] = pd.to_numeric(long["generation_kwh"], errors="coerce")
    long = long.dropna(subset=["generation_kwh"]).copy()
    long["capacity_kwh"] = long["group"].map(CAPACITY_KWH).astype(float)
    long["capacity_factor"] = long["generation_kwh"] / long["capacity_kwh"]
    long["month"] = long["kst_dtm"].dt.month
    long["month_label"] = long["month"].map(lambda value: f"{int(value):02d}월")
    return long


def summarize_generation(frame: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    if frame.empty:
        return pd.DataFrame()

    def low_share(values: pd.Series) -> float:
        return float((values < 0.05).mean())

    def middle_share(values: pd.Series) -> float:
        return float(((values >= 0.20) & (values <= 0.70)).mean())

    def rated_share(values: pd.Series) -> float:
        return float((values > 0.85).mean())

    grouped = (
        frame.groupby(group_cols, observed=False)
        .agg(
            rows=("generation_kwh", "size"),
            total_mwh=("generation_kwh", lambda values: values.sum() / 1000),
            mean_generation_kwh=("generation_kwh", "mean"),
            median_generation_kwh=("generation_kwh", "median"),
            std_generation_kwh=("generation_kwh", "std"),
            min_generation_kwh=("generation_kwh", "min"),
            max_generation_kwh=("generation_kwh", "max"),
            mean_capacity_factor=("capacity_factor", "mean"),
            median_capacity_factor=("capacity_factor", "median"),
            low_generation_share=("capacity_factor", low_share),
            middle_generation_share=("capacity_factor", middle_share),
            rated_generation_share=("capacity_factor", rated_share),
        )
        .reset_index()
    )
    return grouped


def build_hourly_scada_weather(train_dir: Path) -> pd.DataFrame:
    scada = load_scada_long(train_dir)
    valid = scada[
        (~scada["sensor_extreme"])
        & scada["wind_speed"].notna()
        & scada["wind_direction"].notna()
        & scada["wind_speed"].between(0, 40, inclusive="both")
    ].copy()
    valid["hour_kst"] = valid["kst_dtm"].dt.ceil("h")
    direction_rad = np.deg2rad(valid["wind_direction"] % 360)
    valid["wd_sin"] = np.sin(direction_rad)
    valid["wd_cos"] = np.cos(direction_rad)

    hourly = (
        valid.groupby(["group", "hour_kst"], observed=False)
        .agg(
            mean_wind_speed=("wind_speed", "mean"),
            median_wind_speed=("wind_speed", "median"),
            wind_speed_std=("wind_speed", "std"),
            mean_wd_sin=("wd_sin", "mean"),
            mean_wd_cos=("wd_cos", "mean"),
            turbine_points=("wind_speed", "size"),
        )
        .reset_index()
    )
    hourly["mean_wind_direction"] = (
        np.degrees(np.arctan2(hourly["mean_wd_sin"], hourly["mean_wd_cos"])) + 360
    ) % 360
    return hourly.drop(columns=["mean_wd_sin", "mean_wd_cos"])


def direction_sector(degrees: pd.Series) -> pd.Series:
    idx = np.floor(((degrees.astype(float) + 22.5) % 360) / 45).astype("Int64")
    return idx.map(lambda value: DIRECTION_LABELS[int(value)] if pd.notna(value) else None)


def add_weather_bins(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out["wind_speed_bin"] = pd.cut(
        out["mean_wind_speed"],
        bins=WIND_SPEED_BINS,
        labels=WIND_SPEED_LABELS,
        right=False,
        include_lowest=True,
    )
    out["wind_direction_sector"] = direction_sector(out["mean_wind_direction"])
    out["wind_direction_ko"] = out["wind_direction_sector"].map(DIRECTION_KO)
    return out


def summarize_weather_generation(frame: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    if frame.empty:
        return pd.DataFrame()
    summary = summarize_generation(frame, group_cols)
    weather = (
        frame.groupby(group_cols, observed=False)
        .agg(
            mean_wind_speed=("mean_wind_speed", "mean"),
            median_wind_speed=("median_wind_speed", "median"),
            mean_wind_direction=("mean_wind_direction", "mean"),
            turbine_points=("turbine_points", "sum"),
        )
        .reset_index()
    )
    merged = summary.merge(weather, on=group_cols, how="left")
    return merged


def clean_records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    records = []
    for record in frame.to_dict(orient="records"):
        cleaned = {}
        for key, value in record.items():
            if pd.isna(value):
                cleaned[key] = None
            elif isinstance(value, (np.integer,)):
                cleaned[key] = int(value)
            elif isinstance(value, (np.floating,)):
                cleaned[key] = round_float(float(value), 6)
            else:
                cleaned[key] = value
        records.append(cleaned)
    return records


def render_report_ko(run: dict[str, Any]) -> str:
    monthly = run["monthly_generation"]
    speed = run["wind_speed_bin_overall"]
    direction = run["wind_direction_overall"]

    monthly_rows = [
        f"| {row['month_label']} | {fmt(row['total_mwh'], 1)} | {fmt(row['mean_generation_kwh'], 1)} | "
        f"{fmt(row['median_generation_kwh'], 1)} | {fmt_pct(row['mean_capacity_factor'])} | "
        f"{fmt_pct(row['low_generation_share'])} | {fmt_pct(row['rated_generation_share'])} |"
        for row in monthly
    ]
    speed_rows = [
        f"| {row['wind_speed_bin']} m/s | {fmt(row['rows'], 0)} | {fmt(row['mean_wind_speed'], 2)} | "
        f"{fmt(row['mean_generation_kwh'], 1)} | {fmt(row['total_mwh'], 1)} | {fmt_pct(row['mean_capacity_factor'])} |"
        for row in speed
    ]
    direction_rows = [
        f"| {row['wind_direction_ko']}({row['wind_direction_sector']}) | {fmt(row['rows'], 0)} | "
        f"{fmt(row['mean_wind_speed'], 2)} | {fmt(row['mean_generation_kwh'], 1)} | "
        f"{fmt(row['total_mwh'], 1)} | {fmt_pct(row['mean_capacity_factor'])} |"
        for row in direction
    ]

    return f"""# 월별·풍속·풍향별 실 발전량 분석

## 분석 개요

- Run ID: `{run['run_id']}`
- 생성 시각: {run['created_at_utc']}
- 대상 데이터: `open/train/train_labels.csv`의 실제 KPX 발전량, `open/train/scada_*_train.csv`의 SCADA 실측 풍속/풍향
- 풍속/풍향 통계는 SCADA를 시간 단위로 집계한 뒤 같은 시각의 실제 KPX 발전량과 결합해 계산했습니다.

## 요약

| 항목 | 값 | 설명 |
|---|---:|---|
{chr(10).join(f"| {card['label']} | {card['value']} | {card.get('note', '')} |" for card in run['summary_cards'])}

## 월별 실 발전량

| 월 | 총 발전량 MWh | 평균 kWh | 중앙값 kWh | 평균 CF | 저발전 비율 | 정격근처 비율 |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(monthly_rows)}

## 풍속 bin별 발전량

| 풍속 bin | row 수 | 평균 풍속 m/s | 평균 발전량 kWh | 총 발전량 MWh | 평균 CF |
|---|---:|---:|---:|---:|---:|
{chr(10).join(speed_rows)}

## 풍향별 발전량

| 풍향 | row 수 | 평균 풍속 m/s | 평균 발전량 kWh | 총 발전량 MWh | 평균 CF |
|---|---:|---:|---:|---:|---:|
{chr(10).join(direction_rows)}
"""


def create_analysis_run(train_dir: Path, report_dir: Path, run_id: str) -> dict[str, Any]:
    analysis_dir = report_dir / "analysis_runs"
    analysis_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    labels = load_labels_long(train_dir / "train_labels.csv")
    monthly_generation = summarize_generation(labels, ["month", "month_label"]).sort_values("month")
    monthly_by_group = summarize_generation(labels, ["month", "month_label", "group"]).sort_values(["month", "group"])

    hourly_scada = build_hourly_scada_weather(train_dir)
    merged = labels.merge(
        hourly_scada,
        left_on=["group", "kst_dtm"],
        right_on=["group", "hour_kst"],
        how="inner",
    )
    merged = add_weather_bins(merged)

    speed_by_group = summarize_weather_generation(
        merged.dropna(subset=["wind_speed_bin"]),
        ["wind_speed_bin", "group"],
    ).sort_values(["wind_speed_bin", "group"])
    speed_overall = summarize_weather_generation(
        merged.dropna(subset=["wind_speed_bin"]),
        ["wind_speed_bin"],
    ).sort_values("wind_speed_bin")
    direction_by_group = summarize_weather_generation(
        merged.dropna(subset=["wind_direction_sector"]),
        ["wind_direction_sector", "wind_direction_ko", "group"],
    )
    direction_overall = summarize_weather_generation(
        merged.dropna(subset=["wind_direction_sector"]),
        ["wind_direction_sector", "wind_direction_ko"],
    )

    direction_order = {label: idx for idx, label in enumerate(DIRECTION_LABELS)}
    direction_by_group["direction_order"] = direction_by_group["wind_direction_sector"].map(direction_order)
    direction_overall["direction_order"] = direction_overall["wind_direction_sector"].map(direction_order)
    direction_by_group = direction_by_group.sort_values(["direction_order", "group"]).drop(columns=["direction_order"])
    direction_overall = direction_overall.sort_values("direction_order").drop(columns=["direction_order"])

    total_mwh = round_float(labels["generation_kwh"].sum() / 1000, 3)
    highest_month = monthly_generation.sort_values("total_mwh", ascending=False).iloc[0]
    highest_speed = speed_overall.sort_values("mean_capacity_factor", ascending=False).iloc[0]
    highest_direction = direction_overall.sort_values("mean_capacity_factor", ascending=False).iloc[0]
    summary_cards = [
        {"label": "Total Actual MWh", "value": total_mwh, "note": "train label 전체 실제 발전량", "format": "number"},
        {
            "label": "Peak Month",
            "value": str(highest_month["month_label"]),
            "note": f"{fmt(highest_month['total_mwh'], 1)} MWh",
            "format": "text",
        },
        {
            "label": "Best Wind Bin",
            "value": f"{highest_speed['wind_speed_bin']} m/s",
            "note": f"mean CF {fmt_pct(highest_speed['mean_capacity_factor'])}",
            "format": "text",
        },
        {
            "label": "Best Direction",
            "value": f"{highest_direction['wind_direction_ko']}({highest_direction['wind_direction_sector']})",
            "note": f"mean CF {fmt_pct(highest_direction['mean_capacity_factor'])}",
            "format": "text",
        },
        {
            "label": "SCADA Joined Rows",
            "value": int(len(merged)),
            "note": "실 발전량과 SCADA 풍속/풍향 결합 row",
            "format": "integer",
        },
    ]

    paths = {
        "run_json_path": str(analysis_dir / f"{run_id}.json"),
        "monthly_generation_csv_path": str(analysis_dir / f"{run_id}_monthly_generation.csv"),
        "monthly_generation_by_group_csv_path": str(analysis_dir / f"{run_id}_monthly_generation_by_group.csv"),
        "wind_speed_bin_generation_csv_path": str(analysis_dir / f"{run_id}_wind_speed_bin_generation.csv"),
        "wind_direction_generation_csv_path": str(analysis_dir / f"{run_id}_wind_direction_generation.csv"),
        "report_path": str(report_dir / f"{run_id}_report.md"),
        "report_ko_path": str(report_dir / f"{run_id}_report_ko.md"),
    }

    monthly_generation.to_csv(paths["monthly_generation_csv_path"], index=False, encoding="utf-8-sig")
    monthly_by_group.to_csv(paths["monthly_generation_by_group_csv_path"], index=False, encoding="utf-8-sig")
    speed_by_group.to_csv(paths["wind_speed_bin_generation_csv_path"], index=False, encoding="utf-8-sig")
    direction_by_group.to_csv(paths["wind_direction_generation_csv_path"], index=False, encoding="utf-8-sig")

    run = {
        "run_id": run_id,
        "run_name": "Actual Generation Weather Stats",
        "run_type": "analysis",
        "analysis_type": "actual_generation_weather_stats",
        "created_at_utc": utc_now_string(),
        "description": "월별 실제 KPX 발전량, SCADA 풍속 bin별 발전량, SCADA 풍향별 발전량 통계.",
        "method": {
            "actual_generation": "train_labels.csv의 kpx_group_1/2/3 실제 발전량을 long format으로 변환해 월별로 집계.",
            "wind_speed": "SCADA 발전기별 실측 풍속을 시간 단위 평균으로 집계하고 실제 발전량과 결합한 뒤 2m/s 중심 bin으로 통계.",
            "wind_direction": "SCADA 발전기별 실측 풍향을 sin/cos 평균으로 시간 단위 원형 평균 처리 후 8방위 sector로 통계.",
        },
        "summary_cards": summary_cards,
        "monthly_generation": clean_records(monthly_generation),
        "monthly_generation_by_group": clean_records(monthly_by_group),
        "wind_speed_bin_overall": clean_records(speed_overall),
        "wind_speed_bin_generation": clean_records(speed_by_group),
        "wind_direction_overall": clean_records(direction_overall),
        "wind_direction_generation": clean_records(direction_by_group),
        "artifacts": paths,
    }
    run["report_markdown_ko"] = render_report_ko(run)
    run["report_markdown"] = run["report_markdown_ko"]

    Path(paths["report_path"]).write_text(run["report_markdown_ko"], encoding="utf-8")
    Path(paths["report_ko_path"]).write_text(run["report_markdown_ko"], encoding="utf-8")
    Path(paths["run_json_path"]).write_text(
        json.dumps(run, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    build_dashboard()
    return run


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze actual generation by month, SCADA wind-speed bin, and wind direction.")
    parser.add_argument("--train-dir", type=Path, default=DEFAULT_TRAIN_DIR)
    parser.add_argument("--report-dir", type=Path, default=REPORT_DIR)
    parser.add_argument("--run-id", default=RUN_ID)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run = create_analysis_run(args.train_dir, args.report_dir, args.run_id)
    print(json.dumps({"run_id": run["run_id"], "run_json_path": run["artifacts"]["run_json_path"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
