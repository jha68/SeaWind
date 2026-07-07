from __future__ import annotations

import argparse
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


TARGET_COLS = ["kpx_group_1", "kpx_group_2", "kpx_group_3"]
CAPACITY_KWH = {
    "kpx_group_1": 21600,
    "kpx_group_2": 21600,
    "kpx_group_3": 21000,
}
REPORT_DIR = Path("reports")
RUN_DIR = REPORT_DIR / "runs"
DASHBOARD_PATH = REPORT_DIR / "dashboard.html"
MANIFEST_PATH = REPORT_DIR / "results_manifest.json"
OFFICIAL_SCORES_PATH = Path(os.environ.get("OFFICIAL_SCORES_PATH", REPORT_DIR / "official_scores.json"))
DACON_EVAL_URL = "https://dacon.io/competitions/official/236727/overview/evaluation"


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def slugify(value: str) -> str:
    value = value.lower().strip()
    value = re.sub(r"[^a-z0-9]+", "_", value)
    value = value.strip("_")
    return value or "run"


def finite_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        converted = float(value)
    except (TypeError, ValueError):
        return None
    if converted != converted:
        return None
    return converted


def fmt(value: float | None, digits: int = 4) -> str:
    if value is None:
        return "N/A"
    return f"{value:.{digits}f}"


def read_prediction(path: Path) -> pd.DataFrame:
    import pandas as pd

    df = pd.read_csv(path, encoding="utf-8-sig")
    required_cols = ["forecast_id", "forecast_kst_dtm", *TARGET_COLS]
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ValueError(f"{path} is missing required columns: {missing}")
    df = df[required_cols].copy()
    df["forecast_kst_dtm"] = pd.to_datetime(df["forecast_kst_dtm"])
    for target in TARGET_COLS:
        df[target] = pd.to_numeric(df[target], errors="raise")
    return df


def competition_metric_from_arrays(answer: pd.DataFrame, prediction: pd.DataFrame) -> dict[str, Any]:
    import numpy as np

    group_nmae = []
    group_ficr = []
    groups = []

    for target in TARGET_COLS:
        actual = answer[target].to_numpy(dtype=float)
        forecast = prediction[target].to_numpy(dtype=float)
        capacity = CAPACITY_KWH[target]
        valid = actual >= capacity * 0.10

        actual = actual[valid]
        forecast = forecast[valid]

        if len(actual) == 0:
            groups.append(
                {
                    "target": target,
                    "rows": 0,
                    "nmae": None,
                    "one_minus_nmae": None,
                    "ficr": None,
                    "earned_settlement": None,
                    "max_settlement": None,
                }
            )
            continue

        error_rate = np.abs(forecast - actual) / capacity
        nmae = float(np.mean(error_rate))

        unit_price = np.select(
            [error_rate <= 0.06, error_rate <= 0.08],
            [4.0, 3.0],
            default=0.0,
        )
        earned_settlement = float(np.sum(actual * unit_price))
        max_settlement = float(np.sum(actual * 4.0))
        ficr = float(earned_settlement / max_settlement)

        group_nmae.append(nmae)
        group_ficr.append(ficr)
        groups.append(
            {
                "target": target,
                "rows": int(len(actual)),
                "nmae": nmae,
                "one_minus_nmae": float(1 - nmae),
                "ficr": ficr,
                "earned_settlement": earned_settlement,
                "max_settlement": max_settlement,
            }
        )

    if not group_nmae or not group_ficr:
        return {
            "mean_nmae": None,
            "one_minus_nmae": None,
            "ficr": None,
            "score": None,
            "groups": groups,
        }

    one_minus_nmae = float(1 - np.mean(group_nmae))
    ficr = float(np.mean(group_ficr))
    score = float(0.5 * one_minus_nmae + 0.5 * ficr)
    return {
        "mean_nmae": float(np.mean(group_nmae)),
        "one_minus_nmae": one_minus_nmae,
        "ficr": ficr,
        "score": score,
        "groups": groups,
    }


def compute_actual_metrics(prediction: pd.DataFrame, actual_path: Path) -> dict[str, Any]:
    import pandas as pd

    actual = pd.read_csv(actual_path, encoding="utf-8-sig")
    time_col = "forecast_kst_dtm" if "forecast_kst_dtm" in actual.columns else "kst_dtm"
    if time_col not in actual.columns:
        raise ValueError("Actual file must contain forecast_kst_dtm or kst_dtm.")
    missing = [col for col in TARGET_COLS if col not in actual.columns]
    if missing:
        raise ValueError(f"Actual file is missing target columns: {missing}")

    actual = actual[[time_col, *TARGET_COLS]].copy()
    actual[time_col] = pd.to_datetime(actual[time_col])
    merged = prediction.merge(actual, left_on="forecast_kst_dtm", right_on=time_col, suffixes=("_pred", "_true"))

    actual_aligned = pd.DataFrame({target: merged[f"{target}_true"] for target in TARGET_COLS})
    prediction_aligned = pd.DataFrame({target: merged[f"{target}_pred"] for target in TARGET_COLS})
    metrics = competition_metric_from_arrays(actual_aligned, prediction_aligned)

    return {
        "available": True,
        "source": str(actual_path),
        "mean_nmae": metrics["mean_nmae"],
        "one_minus_nmae": metrics["one_minus_nmae"],
        "ficr": metrics["ficr"],
        "score": metrics["score"],
        "groups": metrics["groups"],
        "note": "Matches the public DACON metric formula, including the 10% capacity filter and FICR unit prices.",
    }


def summarize_predictions(df: pd.DataFrame) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    import pandas as pd

    pred = df.copy()
    pred["date"] = pred["forecast_kst_dtm"].dt.date.astype(str)
    pred["month"] = pred["forecast_kst_dtm"].dt.to_period("M").astype(str)
    pred["hour"] = pred["forecast_kst_dtm"].dt.hour
    pred["weekday"] = pred["forecast_kst_dtm"].dt.day_name()
    pred["total"] = pred[TARGET_COLS].sum(axis=1)

    groups: dict[str, Any] = {}
    for target in TARGET_COLS:
        cap = CAPACITY_KWH[target]
        series = pred[target]
        groups[target] = {
            "capacity_kwh": cap,
            "min": finite_float(series.min()),
            "p10": finite_float(series.quantile(0.10)),
            "mean": finite_float(series.mean()),
            "median": finite_float(series.median()),
            "p90": finite_float(series.quantile(0.90)),
            "max": finite_float(series.max()),
            "total_mwh": finite_float(series.sum() / 1000),
            "mean_capacity_factor": finite_float(series.mean() / cap),
            "zero_hours": int((series <= 1e-9).sum()),
            "above_capacity_hours": int((series > cap).sum()),
        }

    peak_idx = pred["total"].idxmax()
    summary = {
        "row_count": int(len(pred)),
        "date_start": pred["forecast_kst_dtm"].min().strftime("%Y-%m-%d %H:%M:%S"),
        "date_end": pred["forecast_kst_dtm"].max().strftime("%Y-%m-%d %H:%M:%S"),
        "groups": groups,
        "portfolio": {
            "total_mwh": finite_float(pred["total"].sum() / 1000),
            "mean_hourly_kwh": finite_float(pred["total"].mean()),
            "max_hourly_kwh": finite_float(pred["total"].max()),
            "peak_time": pred.loc[peak_idx, "forecast_kst_dtm"].strftime("%Y-%m-%d %H:%M:%S"),
            "peak_value_kwh": finite_float(pred.loc[peak_idx, "total"]),
        },
        "quality_checks": {
            "nan_cells": int(pred[TARGET_COLS].isna().sum().sum()),
            "negative_values": int((pred[TARGET_COLS] < 0).sum().sum()),
            "above_capacity_values": int(
                sum((pred[target] > CAPACITY_KWH[target]).sum() for target in TARGET_COLS)
            ),
        },
    }

    daily = pred.groupby("date", as_index=False)[[*TARGET_COLS, "total"]].agg(["mean", "sum"])
    daily.columns = ["date", *[f"{col}_{stat}" for col, stat in daily.columns[1:]]]

    monthly = pred.groupby("month", as_index=False)[[*TARGET_COLS, "total"]].mean()
    hourly = pred.groupby("hour", as_index=False)[[*TARGET_COLS, "total"]].mean()
    weekday_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    weekday = pred.groupby("weekday", as_index=False)[[*TARGET_COLS, "total"]].mean()
    weekday["weekday"] = pd.Categorical(weekday["weekday"], categories=weekday_order, ordered=True)
    weekday = weekday.sort_values("weekday")

    return summary, daily, monthly, hourly.merge(weekday, how="outer") if False else hourly


def load_validation_metrics(path: Path | None) -> dict[str, Any]:
    if path is None or not path.exists():
        return {
            "available": False,
            "note": "Validation metrics were not provided for this run.",
            "targets": [],
            "local_validation_one_minus_nmae": None,
            "local_validation_ficr": None,
            "local_validation_score": None,
        }

    import numpy as np
    import pandas as pd

    df = pd.read_csv(path)
    targets = []
    nmae_values = []
    ficr_values = []
    for _, row in df.iterrows():
        nmae = finite_float(row.get("official_nmae"))
        if nmae is None:
            nmae = finite_float(row.get("normalized_mae"))
        ficr = finite_float(row.get("official_ficr"))
        if nmae is not None:
            nmae_values.append(nmae)
        if ficr is not None:
            ficr_values.append(ficr)
        targets.append(
            {
                "target": str(row.get("target")),
                "train_rows": int(row.get("train_rows", 0)),
                "valid_rows": int(row.get("valid_rows", 0)),
                "official_eval_rows": int(row.get("official_eval_rows", row.get("valid_rows", 0))),
                "best_iteration": int(row.get("best_iteration", 0)),
                "mae": finite_float(row.get("mae")),
                "rmse": finite_float(row.get("rmse")),
                "normalized_mae": finite_float(row.get("normalized_mae")),
                "official_nmae": nmae,
                "one_minus_nmae": None if nmae is None else float(1 - nmae),
                "ficr": ficr,
                "score": score_from_official(None if nmae is None else float(1 - nmae), ficr),
            }
        )

    average_nmae = float(np.mean(nmae_values)) if nmae_values else None
    average_ficr = float(np.mean(ficr_values)) if ficr_values else None
    one_minus_nmae = None if average_nmae is None else float(1 - average_nmae)
    return {
        "available": True,
        "source": str(path),
        "targets": targets,
        "average_normalized_mae": average_nmae,
        "local_validation_one_minus_nmae": one_minus_nmae,
        "local_validation_ficr": average_ficr,
        "local_validation_score": score_from_official(one_minus_nmae, average_ficr),
        "note": (
            "This is a local 2024 holdout summary from the training run. "
            "When official_nmae and official_ficr are present, it uses the same formula as DACON. "
            "It is still not the hidden DACON test score."
        ),
    }


def score_from_official(one_minus_nmae: float | None, ficr: float | None) -> float | None:
    if one_minus_nmae is None or ficr is None:
        return None
    return float(0.5 * one_minus_nmae + 0.5 * ficr)


def empty_official() -> dict[str, Any]:
    return {
        "one_minus_nmae": None,
        "ficr": None,
        "score": None,
        "updated_at_utc": None,
        "source": None,
        "note": "Official values can be entered after DACON submission.",
    }


def load_official_scores() -> dict[str, Any]:
    if not OFFICIAL_SCORES_PATH.exists():
        return {}
    with OFFICIAL_SCORES_PATH.open(encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"{OFFICIAL_SCORES_PATH} must contain a JSON object.")
    return data


def write_official_scores(scores: dict[str, Any]) -> None:
    OFFICIAL_SCORES_PATH.parent.mkdir(parents=True, exist_ok=True)
    OFFICIAL_SCORES_PATH.write_text(
        json.dumps(scores, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )


def normalize_official_score(
    one_minus_nmae: float | None = None,
    ficr: float | None = None,
    score: float | None = None,
    source: str | None = None,
    note: str | None = None,
    updated_at_utc: str | None = None,
) -> dict[str, Any]:
    one_minus_nmae = finite_float(one_minus_nmae)
    ficr = finite_float(ficr)
    score = finite_float(score)
    if score is None:
        score = score_from_official(one_minus_nmae, ficr)
    return {
        "one_minus_nmae": one_minus_nmae,
        "ficr": ficr,
        "score": score,
        "updated_at_utc": updated_at_utc or utc_now().strftime("%Y-%m-%d %H:%M:%S UTC"),
        "source": source or "manual",
        "note": note or "Saved official DACON submission result.",
    }


def save_official_score(
    run_id: str,
    one_minus_nmae: float | None = None,
    ficr: float | None = None,
    score: float | None = None,
    source: str | None = None,
    note: str | None = None,
    rebuild: bool = True,
) -> dict[str, Any]:
    scores = load_official_scores()
    scores[run_id] = normalize_official_score(
        one_minus_nmae=one_minus_nmae,
        ficr=ficr,
        score=score,
        source=source,
        note=note,
    )
    write_official_scores(scores)
    if rebuild:
        build_dashboard()
    return scores[run_id]


def official_for_run(run_id: str, fallback: dict[str, Any] | None = None) -> dict[str, Any]:
    official = empty_official()
    if fallback:
        official.update(fallback)
    stored = load_official_scores().get(run_id)
    if stored:
        official.update(stored)
    return official


def apply_official_scores(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    scores = load_official_scores()
    for run in runs:
        official = empty_official()
        official.update(run.get("official") or {})
        if run.get("run_id") in scores:
            official.update(scores[run["run_id"]])
        run["official"] = official
    return runs


def write_markdown_report(run: dict[str, Any], path: Path) -> None:
    validation = run["validation"]
    official = run["official"]
    actual = run["actual_metrics"]
    group_rows = []
    for target in TARGET_COLS:
        g = run["prediction_summary"]["groups"][target]
        group_rows.append(
            "| {target} | {mean:.2f} | {max:.2f} | {total:.2f} | {cf:.2%} |".format(
                target=target,
                mean=g["mean"],
                max=g["max"],
                total=g["total_mwh"],
                cf=g["mean_capacity_factor"],
            )
        )

    validation_rows = []
    if validation["available"]:
        for item in validation["targets"]:
            validation_rows.append(
                "| {target} | {rows} | {mae} | {rmse} | {nmae} | {one_minus} | {ficr} |".format(
                    target=item["target"],
                    rows=item.get("official_eval_rows", "N/A"),
                    mae=fmt(item["mae"], 3),
                    rmse=fmt(item["rmse"], 3),
                    nmae=fmt(item.get("official_nmae"), 5),
                    one_minus=fmt(item["one_minus_nmae"], 5),
                    ficr=fmt(item.get("ficr"), 5),
                )
            )
    else:
        validation_rows.append("| N/A | N/A | N/A | N/A | N/A | N/A | N/A |")

    text = f"""# {run['run_name']} Result Report

Generated at: {run['created_at_utc']}

## Summary

- Prediction file: `{run['prediction_path']}`
- Rows: {run['prediction_summary']['row_count']}
- Period: {run['prediction_summary']['date_start']} ~ {run['prediction_summary']['date_end']}
- Portfolio total prediction: {run['prediction_summary']['portfolio']['total_mwh']:.2f} MWh
- Peak total hour: {run['prediction_summary']['portfolio']['peak_time']} ({run['prediction_summary']['portfolio']['peak_value_kwh']:.2f} kWh)

## Official Score Status

The hidden test labels are not available locally, so the actual test `1-nMAE` and `FiCR` cannot be calculated before DACON scoring.

Official scoring reference: {DACON_EVAL_URL}

| Metric | Value |
|---|---:|
| Official 1-nMAE | {fmt(official['one_minus_nmae'], 5)} |
| Official FiCR | {fmt(official['ficr'], 5)} |
| Official Score | {fmt(official['score'], 5)} |
| Local actual-file 1-nMAE | {fmt(actual.get('one_minus_nmae'), 5)} |
| Local actual-file FiCR | {fmt(actual.get('ficr'), 5)} |
| Local actual-file Score | {fmt(actual.get('score'), 5)} |
| Local validation 1-nMAE | {fmt(validation.get('local_validation_one_minus_nmae'), 5)} |
| Local validation FiCR | {fmt(validation.get('local_validation_ficr'), 5)} |
| Local validation Score | {fmt(validation.get('local_validation_score'), 5)} |

## Prediction Distribution

| Group | Mean kWh | Max kWh | Total MWh | Mean Capacity Factor |
|---|---:|---:|---:|---:|
{chr(10).join(group_rows)}

## Local Validation

| Group | Eval rows | MAE | RMSE | nMAE | 1-nMAE | FiCR |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(validation_rows)}

## Output Files

- Dashboard: `{DASHBOARD_PATH}`
- Run JSON: `{run['run_json_path']}`
- Daily aggregate CSV: `{run['daily_csv_path']}`
- Monthly aggregate CSV: `{run['monthly_csv_path']}`
- Report Markdown: `{path}`
"""
    path.write_text(text, encoding="utf-8")


def build_dashboard_html(data: dict[str, Any]) -> str:
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False)
    payload = payload.replace("</", "<\\/")
    return f"""<!doctype html>
<html lang="ko">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>SeaWind Results Dashboard</title>
  <style>
    :root {{
      --bg: #f7f8fa;
      --panel: #ffffff;
      --text: #1f2933;
      --muted: #697586;
      --line: #d9e2ec;
      --accent: #0f766e;
      --accent-2: #2563eb;
      --accent-3: #b45309;
      --danger: #b42318;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      background: var(--bg);
      color: var(--text);
      font: 14px/1.45 -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    }}
    header {{
      position: sticky;
      top: 0;
      z-index: 10;
      background: rgba(255,255,255,.94);
      border-bottom: 1px solid var(--line);
      backdrop-filter: blur(8px);
    }}
    .topbar {{
      max-width: 1280px;
      margin: 0 auto;
      padding: 14px 20px;
      display: flex;
      gap: 16px;
      align-items: center;
      justify-content: space-between;
    }}
    h1 {{
      margin: 0;
      font-size: 20px;
      font-weight: 700;
      letter-spacing: 0;
    }}
    main {{
      max-width: 1280px;
      margin: 0 auto;
      padding: 20px;
    }}
    select {{
      min-width: 260px;
      max-width: 100%;
      padding: 8px 10px;
      border: 1px solid var(--line);
      border-radius: 6px;
      background: #fff;
      color: var(--text);
    }}
    .score-form {{
      display: grid;
      grid-template-columns: repeat(3, minmax(120px, 1fr)) auto;
      gap: 8px;
      align-items: end;
      margin-bottom: 14px;
      padding: 12px;
      border: 1px solid var(--line);
      border-radius: 8px;
      background: #fbfcfd;
    }}
    .score-form label {{
      display: grid;
      gap: 5px;
      color: var(--muted);
      font-size: 12px;
    }}
    .score-form input {{
      width: 100%;
      padding: 8px 9px;
      border: 1px solid var(--line);
      border-radius: 6px;
      background: #fff;
      color: var(--text);
      font: inherit;
    }}
    .score-form button {{
      padding: 9px 12px;
      border: 0;
      border-radius: 6px;
      background: var(--accent);
      color: #fff;
      font-weight: 700;
      cursor: pointer;
    }}
    .score-form button:disabled {{
      cursor: wait;
      opacity: .7;
    }}
    .save-status {{
      grid-column: 1 / -1;
      min-height: 18px;
      color: var(--muted);
      font-size: 12px;
    }}
    .grid {{
      display: grid;
      gap: 14px;
    }}
    .cards {{
      grid-template-columns: repeat(5, minmax(150px, 1fr));
    }}
    .two {{
      grid-template-columns: minmax(0, 1.15fr) minmax(0, .85fr);
      margin-top: 14px;
    }}
    .panel, .card {{
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 8px;
    }}
    .card {{
      padding: 14px;
    }}
    .label {{
      color: var(--muted);
      font-size: 12px;
      margin-bottom: 6px;
    }}
    .value {{
      font-size: 22px;
      font-weight: 750;
      white-space: nowrap;
    }}
    .sub {{
      color: var(--muted);
      font-size: 12px;
      margin-top: 4px;
    }}
    .panel h2 {{
      margin: 0;
      padding: 14px 14px 0;
      font-size: 15px;
    }}
    .panel-body {{
      padding: 12px 14px 14px;
    }}
    .note {{
      padding: 10px 12px;
      background: #eef6f5;
      border: 1px solid #cce7e3;
      border-radius: 6px;
      color: #134e4a;
      margin-bottom: 14px;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 13px;
    }}
    th, td {{
      padding: 8px 6px;
      border-bottom: 1px solid var(--line);
      text-align: right;
      vertical-align: top;
    }}
    th:first-child, td:first-child {{
      text-align: left;
    }}
    th {{
      color: var(--muted);
      font-weight: 650;
      background: #fbfcfd;
    }}
    .chart {{
      min-height: 280px;
    }}
    svg {{
      width: 100%;
      height: 280px;
      display: block;
    }}
    .legend {{
      display: flex;
      gap: 12px;
      flex-wrap: wrap;
      color: var(--muted);
      font-size: 12px;
      margin-top: 8px;
    }}
    .legend span::before {{
      content: "";
      display: inline-block;
      width: 10px;
      height: 10px;
      border-radius: 2px;
      margin-right: 5px;
      vertical-align: -1px;
      background: var(--c);
    }}
    .links {{
      display: flex;
      gap: 10px;
      flex-wrap: wrap;
      margin-top: 8px;
    }}
    .links a {{
      color: var(--accent-2);
      text-decoration: none;
      border-bottom: 1px solid transparent;
    }}
    .links a:hover {{
      border-color: var(--accent-2);
    }}
    @media (max-width: 980px) {{
      .cards, .two {{ grid-template-columns: 1fr; }}
      .score-form {{ grid-template-columns: 1fr; }}
      .topbar {{ align-items: stretch; flex-direction: column; }}
      .value {{ font-size: 19px; }}
    }}
  </style>
</head>
<body>
  <header>
    <div class="topbar">
      <h1>SeaWind Results Dashboard</h1>
      <select id="runSelect" aria-label="run selector"></select>
    </div>
  </header>
  <main>
    <div id="notice" class="note"></div>
    <section class="grid cards" id="cards"></section>
    <section class="grid two">
      <div class="panel">
        <h2>월별 평균 예측 발전량</h2>
        <div class="panel-body">
          <div id="monthlyChart" class="chart"></div>
          <div class="legend">
            <span style="--c:#0f766e">group 1</span>
            <span style="--c:#2563eb">group 2</span>
            <span style="--c:#b45309">group 3</span>
            <span style="--c:#475569">total</span>
          </div>
        </div>
      </div>
      <div class="panel">
        <h2>시간대별 평균 예측 발전량</h2>
        <div class="panel-body">
          <div id="hourlyChart" class="chart"></div>
          <div class="legend">
            <span style="--c:#0f766e">group 1</span>
            <span style="--c:#2563eb">group 2</span>
            <span style="--c:#b45309">group 3</span>
          </div>
        </div>
      </div>
    </section>
    <section class="grid two">
      <div class="panel">
        <h2>그룹별 예측 요약</h2>
        <div class="panel-body" id="groupSummary"></div>
      </div>
      <div class="panel">
        <h2>대회 점수 / 검증 지표</h2>
        <div class="panel-body" id="scoreSummary"></div>
      </div>
    </section>
    <section class="grid two">
      <div class="panel">
        <h2>처음 24시간 예측값</h2>
        <div class="panel-body" id="sampleRows"></div>
      </div>
      <div class="panel">
        <h2>파일</h2>
        <div class="panel-body" id="files"></div>
      </div>
    </section>
  </main>
  <script id="dashboard-data" type="application/json">{payload}</script>
  <script>
    let data = JSON.parse(document.getElementById('dashboard-data').textContent);
    let selectedRunId = null;
    const colors = {{
      kpx_group_1: '#0f766e',
      kpx_group_2: '#2563eb',
      kpx_group_3: '#b45309',
      total: '#475569'
    }};
    const targets = ['kpx_group_1', 'kpx_group_2', 'kpx_group_3'];

    function num(value, digits = 2) {{
      if (value === null || value === undefined || Number.isNaN(value)) return 'N/A';
      return Number(value).toLocaleString('ko-KR', {{ maximumFractionDigits: digits, minimumFractionDigits: digits }});
    }}
    function pct(value, digits = 2) {{
      if (value === null || value === undefined || Number.isNaN(value)) return 'N/A';
      return (Number(value) * 100).toLocaleString('ko-KR', {{ maximumFractionDigits: digits, minimumFractionDigits: digits }}) + '%';
    }}
    function esc(value) {{
      return String(value).replace(/[&<>"']/g, m => ({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}}[m]));
    }}
    function inputValue(value) {{
      return value === null || value === undefined || Number.isNaN(value) ? '' : String(value);
    }}
    function parseOptionalFloat(value) {{
      const trimmed = String(value || '').trim();
      if (!trimmed) return null;
      const parsed = Number(trimmed);
      if (!Number.isFinite(parsed)) throw new Error('숫자만 입력할 수 있습니다.');
      return parsed;
    }}
    function table(headers, rows) {{
      return '<table><thead><tr>' + headers.map(h => '<th>' + esc(h) + '</th>').join('') +
        '</tr></thead><tbody>' + rows.map(row => '<tr>' + row.map(v => '<td>' + v + '</td>').join('') + '</tr>').join('') +
        '</tbody></table>';
    }}
    function renderLineChart(el, rows, xKey, series, yLabel) {{
      if (!rows.length) {{
        el.innerHTML = '<div class="sub">No chart data</div>';
        return;
      }}
      const width = 840, height = 280, left = 48, right = 16, top = 18, bottom = 42;
      const plotW = width - left - right;
      const plotH = height - top - bottom;
      const values = rows.flatMap(r => series.map(s => Number(r[s.key] || 0)));
      const maxY = Math.max(...values, 1) * 1.08;
      const minY = 0;
      const x = i => left + (rows.length === 1 ? plotW / 2 : i * plotW / (rows.length - 1));
      const y = v => top + (maxY - v) * plotH / (maxY - minY);
      const grid = [0, .25, .5, .75, 1].map(t => {{
        const yy = top + plotH * t;
        const val = maxY * (1 - t);
        return `<line x1="${{left}}" y1="${{yy}}" x2="${{width-right}}" y2="${{yy}}" stroke="#d9e2ec"/><text x="${{left-8}}" y="${{yy+4}}" text-anchor="end" fill="#697586" font-size="11">${{Math.round(val/1000)}}k</text>`;
      }}).join('');
      const paths = series.map(s => {{
        const d = rows.map((r, i) => `${{i ? 'L' : 'M'}} ${{x(i).toFixed(1)}} ${{y(Number(r[s.key] || 0)).toFixed(1)}}`).join(' ');
        return `<path d="${{d}}" fill="none" stroke="${{s.color}}" stroke-width="2.2"/>`;
      }}).join('');
      const ticks = rows.map((r, i) => {{
        if (rows.length > 16 && i % Math.ceil(rows.length / 12) !== 0 && i !== rows.length - 1) return '';
        return `<text x="${{x(i)}}" y="${{height-16}}" text-anchor="middle" fill="#697586" font-size="11">${{esc(r[xKey])}}</text>`;
      }}).join('');
      el.innerHTML = `<svg viewBox="0 0 ${{width}} ${{height}}" role="img" aria-label="${{esc(yLabel)}}">${{grid}}${{paths}}${{ticks}}<line x1="${{left}}" y1="${{top}}" x2="${{left}}" y2="${{height-bottom}}" stroke="#aab7c4"/><line x1="${{left}}" y1="${{height-bottom}}" x2="${{width-right}}" y2="${{height-bottom}}" stroke="#aab7c4"/></svg>`;
    }}
    function render(run) {{
      document.getElementById('notice').innerHTML = 'test 실제 발전량은 공개되지 않았기 때문에 test의 실제 1-nMAE와 FiCR은 로컬에서 계산할 수 없습니다. 이 대시보드는 예측 분포, local validation, DACON 제출 후 기록한 공식 점수를 함께 관리합니다.';
      const ps = run.prediction_summary;
      const val = run.validation;
      const actual = run.actual_metrics;
      const official = run.official;
      document.getElementById('cards').innerHTML = [
        ['Run', esc(run.run_name), esc(run.created_at_utc)],
        ['Rows', num(ps.row_count, 0), `${{esc(ps.date_start)}} ~ ${{esc(ps.date_end)}}`],
        ['Total Prediction', num(ps.portfolio.total_mwh, 1) + ' MWh', '2025 test period'],
        ['Local Val 1-nMAE', num(val.local_validation_one_minus_nmae, 5), 'holdout proxy'],
        ['Official Score', num(official.score, 5), 'after DACON submission']
      ].map(c => `<div class="card"><div class="label">${{c[0]}}</div><div class="value">${{c[1]}}</div><div class="sub">${{c[2]}}</div></div>`).join('');

      renderLineChart(document.getElementById('monthlyChart'), run.monthly, 'month', [
        {{key:'kpx_group_1', color: colors.kpx_group_1}},
        {{key:'kpx_group_2', color: colors.kpx_group_2}},
        {{key:'kpx_group_3', color: colors.kpx_group_3}},
        {{key:'total', color: colors.total}},
      ], 'monthly mean generation');
      renderLineChart(document.getElementById('hourlyChart'), run.hourly.map(r => ({{...r, hour:String(r.hour)}})), 'hour', [
        {{key:'kpx_group_1', color: colors.kpx_group_1}},
        {{key:'kpx_group_2', color: colors.kpx_group_2}},
        {{key:'kpx_group_3', color: colors.kpx_group_3}},
      ], 'hourly mean generation');

      document.getElementById('groupSummary').innerHTML = table(
        ['Group','Mean kWh','P90 kWh','Max kWh','Total MWh','Mean CF','Zero hours'],
        targets.map(t => {{
          const g = ps.groups[t];
          return [esc(t), num(g.mean), num(g.p90), num(g.max), num(g.total_mwh, 1), pct(g.mean_capacity_factor), num(g.zero_hours, 0)];
        }})
      );
      const scoreRows = [
        ['Official 1-nMAE', num(official.one_minus_nmae, 5), 'DACON 제출 후 입력'],
        ['Official FiCR', num(official.ficr, 5), 'DACON 제출 후 입력'],
        ['Official Score', num(official.score, 5), '0.5 x 1-nMAE + 0.5 x FiCR'],
        ['Actual-file 1-nMAE', num(actual.one_minus_nmae, 5), actual.available ? 'actual file 기준' : 'actual file 없음'],
        ['Actual-file FiCR', num(actual.ficr, 5), actual.available ? 'actual file 기준' : 'actual file 없음'],
        ['Actual-file Score', num(actual.score, 5), actual.available ? '공식 산식 기준' : 'actual file 없음'],
        ['Local Val 1-nMAE', num(val.local_validation_one_minus_nmae, 5), '2024 holdout, 공식 필터 기준'],
        ['Local Val FiCR', num(val.local_validation_ficr, 5), '2024 holdout, 공식 정산 단가 기준'],
        ['Local Val Score', num(val.local_validation_score, 5), '0.5 x 1-nMAE + 0.5 x FiCR']
      ];
      const valRows = val.targets.map(t => [esc(t.target), num(t.mae, 3), num(t.rmse, 3), num(t.official_nmae, 5), num(t.one_minus_nmae, 5), num(t.ficr, 5), num(t.official_eval_rows, 0)]);
      const officialForm = `
        <div class="score-form">
          <label>공식 1-nMAE
            <input id="officialOneMinusNmae" inputmode="decimal" placeholder="예: 0.87111" value="${{esc(inputValue(official.one_minus_nmae))}}">
          </label>
          <label>공식 FiCR
            <input id="officialFicr" inputmode="decimal" placeholder="예: 0.42009" value="${{esc(inputValue(official.ficr))}}">
          </label>
          <label>공식 총점
            <input id="officialScore" inputmode="decimal" placeholder="자동 계산 가능" value="${{esc(inputValue(official.score))}}">
          </label>
          <button id="saveOfficialScore" type="button">저장</button>
          <div class="save-status" id="officialSaveStatus">${{official.updated_at_utc ? '저장됨: ' + esc(official.updated_at_utc) : 'DACON 제출 결과를 입력하고 저장하세요. 총점은 비워두면 1-nMAE와 FiCR로 계산됩니다.'}}</div>
        </div>`;
      document.getElementById('scoreSummary').innerHTML =
        officialForm +
        table(['Metric','Value','Note'], scoreRows) +
        '<h2 style="padding:16px 0 6px">Validation by group</h2>' +
        table(['Group','MAE','RMSE','nMAE','1-nMAE','FiCR','Eval rows'], valRows);
      document.getElementById('saveOfficialScore').addEventListener('click', () => saveOfficialScore(run));
      document.getElementById('sampleRows').innerHTML = table(
        ['Time','Group 1','Group 2','Group 3','Total'],
        run.sample_predictions.map(r => [esc(r.forecast_kst_dtm), num(r.kpx_group_1), num(r.kpx_group_2), num(r.kpx_group_3), num(r.total)])
      );
      document.getElementById('files').innerHTML =
        '<div class="links">' +
        `<a href="../${{esc(run.prediction_path)}}">prediction CSV</a>` +
        `<a href="${{esc(run.report_path.split('/').pop())}}">markdown report</a>` +
        `<a href="runs/${{esc(run.run_id)}}.json">run JSON</a>` +
        `<a href="runs/${{esc(run.run_id)}}_daily.csv">daily CSV</a>` +
        `<a href="runs/${{esc(run.run_id)}}_monthly.csv">monthly CSV</a>` +
        '</div>' +
        `<p class="sub">Official formula reference: <a href="${{esc(data.dacon_evaluation_url)}}">${{esc(data.dacon_evaluation_url)}}</a></p>`;
    }}
    function renderRunOptions() {{
      const select = document.getElementById('runSelect');
      select.innerHTML = '';
      data.runs.forEach((run, idx) => {{
        const option = document.createElement('option');
        option.value = String(idx);
        option.textContent = `${{run.run_name}} (${{run.run_id}})`;
        if (run.run_id === selectedRunId) option.selected = true;
        select.appendChild(option);
      }});
      if (!selectedRunId && data.runs.length) selectedRunId = data.runs[0].run_id;
    }}
    function renderSelectedRun() {{
      if (!data.runs.length) return;
      const selected = data.runs.find(run => run.run_id === selectedRunId) || data.runs[0];
      selectedRunId = selected.run_id;
      const select = document.getElementById('runSelect');
      const idx = data.runs.findIndex(run => run.run_id === selectedRunId);
      if (idx >= 0) select.value = String(idx);
      render(selected);
    }}
    async function loadLatestData() {{
      try {{
        const response = await fetch('/api/results', {{headers: {{'Accept': 'application/json'}}}});
        if (response.ok) data = await response.json();
      }} catch (error) {{
        // Static file mode: use embedded data.
      }}
      renderRunOptions();
      renderSelectedRun();
    }}
    async function saveOfficialScore(run) {{
      const status = document.getElementById('officialSaveStatus');
      const button = document.getElementById('saveOfficialScore');
      try {{
        const oneMinusNmae = parseOptionalFloat(document.getElementById('officialOneMinusNmae').value);
        const ficr = parseOptionalFloat(document.getElementById('officialFicr').value);
        const score = parseOptionalFloat(document.getElementById('officialScore').value);
        status.textContent = '저장 중...';
        button.disabled = true;
        const response = await fetch(`/api/runs/${{encodeURIComponent(run.run_id)}}/official`, {{
          method: 'POST',
          headers: {{'Content-Type': 'application/json', 'Accept': 'application/json'}},
          body: JSON.stringify({{one_minus_nmae: oneMinusNmae, ficr, score}})
        }});
        const payload = await response.json();
        if (!response.ok) throw new Error(payload.error || '저장 실패');
        data = payload;
        selectedRunId = run.run_id;
        renderRunOptions();
        renderSelectedRun();
      }} catch (error) {{
        status.textContent = `저장 실패: ${{error.message}}`;
      }} finally {{
        button.disabled = false;
      }}
    }}
    document.getElementById('runSelect').addEventListener('change', event => {{
      selectedRunId = data.runs[Number(event.target.value)].run_id;
      renderSelectedRun();
    }});
    loadLatestData();
  </script>
</body>
</html>
"""


def build_dashboard() -> None:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    runs = []
    for path in sorted(RUN_DIR.glob("*.json"), reverse=True):
        with path.open(encoding="utf-8") as f:
            runs.append(json.load(f))
    runs = apply_official_scores(runs)
    for run in runs:
        run_path = RUN_DIR / f"{run['run_id']}.json"
        if run_path.exists():
            run_path.write_text(json.dumps(run, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")

    data = {
        "generated_at_utc": utc_now().strftime("%Y-%m-%d %H:%M:%S UTC"),
        "dacon_evaluation_url": DACON_EVAL_URL,
        "official_scores_path": str(OFFICIAL_SCORES_PATH),
        "runs": runs,
    }
    MANIFEST_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    DASHBOARD_PATH.write_text(build_dashboard_html(data), encoding="utf-8")


def create_run_report(
    run_name: str,
    prediction_path: Path,
    validation_metrics_path: Path | None = None,
    run_id: str | None = None,
    model_name: str | None = None,
    actual_path: Path | None = None,
    official_one_minus_nmae: float | None = None,
    official_ficr: float | None = None,
    official_score: float | None = None,
) -> dict[str, Any]:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    RUN_DIR.mkdir(parents=True, exist_ok=True)

    created_at = utc_now()
    run_id = run_id or f"{slugify(run_name)}_{created_at.strftime('%Y%m%d_%H%M%S')}"

    prediction = read_prediction(prediction_path)
    summary, daily, monthly, hourly = summarize_predictions(prediction)
    validation = load_validation_metrics(validation_metrics_path)
    actual_metrics = (
        compute_actual_metrics(prediction, actual_path)
        if actual_path is not None
        else {
            "available": False,
            "source": None,
            "mean_nmae": None,
            "one_minus_nmae": None,
            "ficr": None,
            "score": None,
            "groups": [],
            "note": "No actual labels were provided. Hidden test labels are not available locally.",
        }
    )

    provided_official = any(
        value is not None for value in [official_one_minus_nmae, official_ficr, official_score]
    )
    if provided_official:
        official = save_official_score(
            run_id,
            one_minus_nmae=official_one_minus_nmae,
            ficr=official_ficr,
            score=official_score,
            source="report_results.py",
            rebuild=False,
        )
    else:
        official = official_for_run(run_id)

    daily_path = RUN_DIR / f"{run_id}_daily.csv"
    monthly_path = RUN_DIR / f"{run_id}_monthly.csv"
    hourly_path = RUN_DIR / f"{run_id}_hourly.csv"
    run_json_path = RUN_DIR / f"{run_id}.json"
    report_path = REPORT_DIR / f"{run_id}_report.md"

    daily.to_csv(daily_path, index=False, encoding="utf-8-sig")
    monthly.to_csv(monthly_path, index=False, encoding="utf-8-sig")
    hourly.to_csv(hourly_path, index=False, encoding="utf-8-sig")

    display_prediction = prediction.copy()
    display_prediction["total"] = display_prediction[TARGET_COLS].sum(axis=1)
    display_prediction["forecast_kst_dtm"] = display_prediction["forecast_kst_dtm"].dt.strftime("%Y-%m-%d %H:%M:%S")
    sample_predictions = display_prediction.head(24).to_dict(orient="records")

    run = {
        "run_id": run_id,
        "run_name": run_name,
        "model_name": model_name or run_name,
        "created_at_utc": created_at.strftime("%Y-%m-%d %H:%M:%S UTC"),
        "prediction_path": str(prediction_path),
        "validation_metrics_path": None if validation_metrics_path is None else str(validation_metrics_path),
        "prediction_summary": summary,
        "validation": validation,
        "actual_metrics": actual_metrics,
        "official": official,
        "monthly": monthly.to_dict(orient="records"),
        "hourly": hourly.to_dict(orient="records"),
        "sample_predictions": sample_predictions,
        "run_json_path": str(run_json_path),
        "report_path": str(report_path),
        "daily_csv_path": str(daily_path),
        "monthly_csv_path": str(monthly_path),
        "hourly_csv_path": str(hourly_path),
    }

    run_json_path.write_text(json.dumps(run, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    write_markdown_report(run, report_path)
    build_dashboard()

    return run


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create SeaWind prediction report and dashboard artifacts.")
    parser.add_argument("--run-name", required=True, help="Human-readable run name.")
    parser.add_argument("--prediction", required=True, type=Path, help="Submission-style prediction CSV.")
    parser.add_argument("--validation-metrics", type=Path, help="Optional validation_metrics.csv.")
    parser.add_argument("--run-id", help="Stable run id. Existing run with the same id is overwritten.")
    parser.add_argument("--model-name", help="Model name shown in the dashboard.")
    parser.add_argument("--actual", type=Path, help="Optional actual labels CSV for local 1-nMAE calculation.")
    parser.add_argument("--official-one-minus-nmae", type=float, help="Official DACON 1-nMAE after submission.")
    parser.add_argument("--official-ficr", type=float, help="Official DACON FiCR after submission.")
    parser.add_argument("--official-score", type=float, help="Official DACON total score after submission.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run = create_run_report(
        run_name=args.run_name,
        prediction_path=args.prediction,
        validation_metrics_path=args.validation_metrics,
        run_id=args.run_id,
        model_name=args.model_name,
        actual_path=args.actual,
        official_one_minus_nmae=args.official_one_minus_nmae,
        official_ficr=args.official_ficr,
        official_score=args.official_score,
    )
    print(f"Created report: {run['report_path']}")
    print(f"Updated dashboard: {DASHBOARD_PATH}")


if __name__ == "__main__":
    main()
