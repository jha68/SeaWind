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

from analyze_scada_regimes import CAPACITY_KWH, TARGET_COLS, fmt, fmt_pct, round_float
from analyze_weather_regime_classifier import (
    GFS_NEARBY_GRIDS,
    GROUP_ID,
    LDAPS_NEARBY_GRIDS,
    VALID_START,
    aggregate_weather,
    calendar_features,
    read_csv,
    spatial_features,
)
from report_results import build_dashboard


DATA_DIR = Path("open")
TRAIN_DIR = DATA_DIR / "train"
REPORT_DIR = Path("reports")
RUN_ID = "forecast_source_comparison"
FOCUS_MONTHS = {1, 2, 5, 7, 12}
RANDOM_STATE = 42
SOURCES = ["ldaps", "gfs"]


def utc_now_string() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def month_label(month: int) -> str:
    return f"{int(month):02d}"


def source_title(source: str) -> str:
    return "LDAPS" if source == "ldaps" else "GFS"


def source_grids(source: str, target: str) -> list[int]:
    return LDAPS_NEARBY_GRIDS[target] if source == "ldaps" else GFS_NEARBY_GRIDS[target]


def load_source_frames(train_dir: Path, source: str) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    train_labels = read_csv(train_dir / "train_labels.csv")
    train_labels["kst_dtm"] = pd.to_datetime(train_labels["kst_dtm"])
    weather_raw = read_csv(train_dir / f"{source}_train.csv")
    weather = aggregate_weather(weather_raw, source, source)
    train_df = train_labels.rename(columns={"kst_dtm": "forecast_kst_dtm"}).merge(
        weather,
        on="forecast_kst_dtm",
        how="left",
    )
    if train_df.drop(columns=["forecast_kst_dtm", *TARGET_COLS]).isna().all(axis=1).any():
        raise ValueError(f"Some training timestamps did not match {source.upper()} features.")

    spatial = {
        target: spatial_features(weather_raw, source, source, target)
        for target in TARGET_COLS
    }
    return train_df, spatial


def target_features(base_df: pd.DataFrame, spatial: pd.DataFrame, target: str) -> pd.DataFrame:
    frame = base_df.merge(spatial, on="forecast_kst_dtm", how="left")
    drop_cols = {"forecast_kst_dtm", *TARGET_COLS}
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


def make_model() -> lgb.LGBMRegressor:
    return lgb.LGBMRegressor(
        objective="regression_l1",
        metric="mae",
        boosting_type="gbdt",
        n_estimators=1800,
        learning_rate=0.035,
        num_leaves=63,
        max_depth=-1,
        min_child_samples=40,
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


def train_source_target(source: str, target: str, train_df: pd.DataFrame, spatial: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, dict[str, Any]]:
    has_label = train_df[target].notna()
    fit_mask = has_label & (train_df["forecast_kst_dtm"] < VALID_START)
    valid_mask = has_label & (train_df["forecast_kst_dtm"] >= VALID_START)
    if not fit_mask.any() or not valid_mask.any():
        raise ValueError(f"{source} {target}: not enough rows for validation.")

    features = target_features(train_df, spatial[target], target)
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    x_fit = pd.DataFrame(imputer.fit_transform(features.loc[fit_mask]), columns=features.columns, index=features.loc[fit_mask].index)
    x_valid = pd.DataFrame(imputer.transform(features.loc[valid_mask]), columns=features.columns, index=features.loc[valid_mask].index)
    y_fit = train_df.loc[fit_mask, target] / CAPACITY_KWH[target]
    y_valid = train_df.loc[valid_mask, target] / CAPACITY_KWH[target]

    model = make_model()
    model.fit(
        x_fit,
        y_fit,
        eval_set=[(x_valid, y_valid)],
        eval_metric="mae",
        callbacks=[lgb.early_stopping(stopping_rounds=80, verbose=False)],
    )
    pred_cf = np.clip(model.predict(x_valid), 0, 1)
    actual = train_df.loc[valid_mask, target].to_numpy(dtype=float)
    prediction = pred_cf * CAPACITY_KWH[target]
    abs_error = np.abs(prediction - actual)
    out = pd.DataFrame(
        {
            "forecast_kst_dtm": train_df.loc[valid_mask, "forecast_kst_dtm"].to_numpy(),
            "source": source,
            "source_label": source_title(source),
            "target": target,
            "actual": actual,
            "prediction": prediction,
            "residual": prediction - actual,
            "abs_error": abs_error,
            "error_rate": abs_error / CAPACITY_KWH[target],
            "actual_capacity_factor": actual / CAPACITY_KWH[target],
            "month": train_df.loc[valid_mask, "forecast_kst_dtm"].dt.month.to_numpy(),
            "hour": train_df.loc[valid_mask, "forecast_kst_dtm"].dt.hour.to_numpy(),
            "is_focus_month": train_df.loc[valid_mask, "forecast_kst_dtm"].dt.month.isin(FOCUS_MONTHS).astype(int).to_numpy(),
        }
    )
    metrics = {
        "source": source,
        "target": target,
        "train_rows": int(fit_mask.sum()),
        "valid_rows": int(valid_mask.sum()),
        "feature_count": int(len(features.columns)),
        "best_iteration": int(getattr(model, "best_iteration_", 0) or model.n_estimators),
        "mae_kwh": round_float(out["abs_error"].mean(), 6),
        "bias_kwh": round_float(out["residual"].mean(), 6),
        "normalized_mae": round_float(out["error_rate"].mean(), 6),
        "focus_mae_kwh": round_float(out.loc[out["is_focus_month"].eq(1), "abs_error"].mean(), 6),
    }
    return out, metrics


def train_all(train_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    prediction_parts = []
    metrics = []
    for source in SOURCES:
        train_df, spatial = load_source_frames(train_dir, source)
        for target in TARGET_COLS:
            predictions, row = train_source_target(source, target, train_df, spatial)
            prediction_parts.append(predictions)
            metrics.append(row)
            print(
                f"{source_title(source)} {target}: mae={row['mae_kwh']:.2f}, "
                f"focus_mae={row['focus_mae_kwh']:.2f}, best_iteration={row['best_iteration']}",
                flush=True,
            )
    return pd.concat(prediction_parts, ignore_index=True), pd.DataFrame(metrics)


def build_monthly_comparison(predictions: pd.DataFrame) -> pd.DataFrame:
    monthly = (
        predictions.groupby(["month", "source", "source_label"], as_index=False)
        .agg(
            rows=("abs_error", "size"),
            mae_kwh=("abs_error", "mean"),
            bias_kwh=("residual", "mean"),
            normalized_mae=("error_rate", "mean"),
            actual_cf_mean=("actual_capacity_factor", "mean"),
            focus_rows=("is_focus_month", "sum"),
        )
    )
    pivot = monthly.pivot(index="month", columns="source", values=["mae_kwh", "bias_kwh", "normalized_mae", "rows"])
    rows = []
    for month in sorted(predictions["month"].unique()):
        ldaps_mae = float(pivot.loc[month, ("mae_kwh", "ldaps")])
        gfs_mae = float(pivot.loc[month, ("mae_kwh", "gfs")])
        rows.append(
            {
                "month": int(month),
                "month_label": month_label(month),
                "is_focus_month": int(month in FOCUS_MONTHS),
                "ldaps_mae_kwh": round_float(ldaps_mae, 6),
                "gfs_mae_kwh": round_float(gfs_mae, 6),
                "mae_diff_ldaps_minus_gfs": round_float(ldaps_mae - gfs_mae, 6),
                "winner": "LDAPS" if ldaps_mae < gfs_mae else "GFS",
                "winner_margin_kwh": round_float(abs(ldaps_mae - gfs_mae), 6),
                "ldaps_bias_kwh": round_float(pivot.loc[month, ("bias_kwh", "ldaps")], 6),
                "gfs_bias_kwh": round_float(pivot.loc[month, ("bias_kwh", "gfs")], 6),
                "ldaps_normalized_mae": round_float(pivot.loc[month, ("normalized_mae", "ldaps")], 6),
                "gfs_normalized_mae": round_float(pivot.loc[month, ("normalized_mae", "gfs")], 6),
                "rows": int(pivot.loc[month, ("rows", "ldaps")]),
            }
        )
    return pd.DataFrame(rows)


def build_month_target_comparison(predictions: pd.DataFrame) -> pd.DataFrame:
    grouped = (
        predictions.groupby(["month", "target", "source"], as_index=False)
        .agg(
            rows=("abs_error", "size"),
            mae_kwh=("abs_error", "mean"),
            bias_kwh=("residual", "mean"),
            normalized_mae=("error_rate", "mean"),
        )
    )
    rows = []
    for (month, target), part in grouped.groupby(["month", "target"], sort=True):
        lookup = part.set_index("source")
        ldaps_mae = float(lookup.loc["ldaps", "mae_kwh"])
        gfs_mae = float(lookup.loc["gfs", "mae_kwh"])
        rows.append(
            {
                "month": int(month),
                "month_label": month_label(month),
                "target": target,
                "is_focus_month": int(month in FOCUS_MONTHS),
                "ldaps_mae_kwh": round_float(ldaps_mae, 6),
                "gfs_mae_kwh": round_float(gfs_mae, 6),
                "mae_diff_ldaps_minus_gfs": round_float(ldaps_mae - gfs_mae, 6),
                "winner": "LDAPS" if ldaps_mae < gfs_mae else "GFS",
                "winner_margin_kwh": round_float(abs(ldaps_mae - gfs_mae), 6),
                "ldaps_bias_kwh": round_float(float(lookup.loc["ldaps", "bias_kwh"]), 6),
                "gfs_bias_kwh": round_float(float(lookup.loc["gfs", "bias_kwh"]), 6),
                "ldaps_normalized_mae": round_float(float(lookup.loc["ldaps", "normalized_mae"]), 6),
                "gfs_normalized_mae": round_float(float(lookup.loc["gfs", "normalized_mae"]), 6),
                "rows": int(lookup.loc["ldaps", "rows"]),
            }
        )
    return pd.DataFrame(rows)


def build_focus_summary(monthly: pd.DataFrame, month_target: pd.DataFrame) -> dict[str, Any]:
    focus = monthly[monthly["month"].isin(FOCUS_MONTHS)]
    all_ldaps = float(focus["ldaps_mae_kwh"].mean())
    all_gfs = float(focus["gfs_mae_kwh"].mean())
    focus_target = month_target[month_target["month"].isin(FOCUS_MONTHS)]
    winner_counts = focus_target["winner"].value_counts().to_dict()
    month_winners = {str(int(row.month)): row.winner for row in focus.itertuples(index=False)}
    return {
        "focus_months": sorted(FOCUS_MONTHS),
        "focus_ldaps_mae_kwh": round_float(all_ldaps, 6),
        "focus_gfs_mae_kwh": round_float(all_gfs, 6),
        "focus_winner": "LDAPS" if all_ldaps < all_gfs else "GFS",
        "focus_margin_kwh": round_float(abs(all_ldaps - all_gfs), 6),
        "focus_month_winners": month_winners,
        "focus_target_winner_counts": {
            "LDAPS": int(winner_counts.get("LDAPS", 0)),
            "GFS": int(winner_counts.get("GFS", 0)),
        },
        "all_month_ldaps_mae_kwh": round_float(monthly["ldaps_mae_kwh"].mean(), 6),
        "all_month_gfs_mae_kwh": round_float(monthly["gfs_mae_kwh"].mean(), 6),
    }


def render_report_ko(run: dict[str, Any]) -> str:
    summary = run["focus_summary"]
    focus_rows = [row for row in run["monthly_comparison"] if row["is_focus_month"]]
    lines = [
        "# LDAPS-only vs GFS-only LightGBM 비교 분석",
        "",
        "## 분석 목적",
        "- LDAPS와 GFS 예보 격차가 큰 1/2/5/7/12월에서 어느 예보원만 사용한 LightGBM이 실제 발전량에 더 가까운지 비교합니다.",
        "- 두 모델 모두 SCADA, regime feature, 다른 예보원을 사용하지 않습니다.",
        "- 학습은 `2024-01-01 01:00:00` 이전, 평가는 2024 validation 기간으로 고정했습니다.",
        "",
        "## 핵심 결과",
        f"- Focus months: {', '.join(str(m) for m in summary['focus_months'])}",
        f"- Focus months LDAPS 평균 MAE: {fmt(summary['focus_ldaps_mae_kwh'], 2)} kWh",
        f"- Focus months GFS 평균 MAE: {fmt(summary['focus_gfs_mae_kwh'], 2)} kWh",
        f"- Focus months winner: **{summary['focus_winner']}** ({fmt(summary['focus_margin_kwh'], 2)} kWh 차이)",
        f"- Month-target winner count: LDAPS {summary['focus_target_winner_counts']['LDAPS']}개, GFS {summary['focus_target_winner_counts']['GFS']}개",
        "",
        "## Focus month별 결과",
        "| Month | LDAPS MAE | GFS MAE | Winner | Margin | LDAPS Bias | GFS Bias |",
        "|---:|---:|---:|---|---:|---:|---:|",
    ]
    for row in focus_rows:
        lines.append(
            "| {month} | {ldaps} | {gfs} | {winner} | {margin} | {ldaps_bias} | {gfs_bias} |".format(
                month=row["month_label"],
                ldaps=fmt(row["ldaps_mae_kwh"], 2),
                gfs=fmt(row["gfs_mae_kwh"], 2),
                winner=row["winner"],
                margin=fmt(row["winner_margin_kwh"], 2),
                ldaps_bias=fmt(row["ldaps_bias_kwh"], 2),
                gfs_bias=fmt(row["gfs_bias_kwh"], 2),
            )
        )
    lines.extend(
        [
            "",
            "## 해석",
            "- MAE가 낮은 예보원이 해당 월 validation 실제 발전량에 더 가깝게 예측한 것입니다.",
            "- Bias가 양수이면 과대예측, 음수이면 과소예측입니다.",
            "- 이 결과는 2024 validation 기준 source-only LightGBM 비교이며, 두 예보원을 함께 쓰는 ensemble이 항상 더 나쁠 것이라는 뜻은 아닙니다.",
        ]
    )
    return "\n".join(lines) + "\n"


def render_report_en(run: dict[str, Any]) -> str:
    summary = run["focus_summary"]
    lines = [
        "# LDAPS-only vs GFS-only LightGBM Comparison",
        "",
        "## Objective",
        "- Compare which source-only LightGBM model is closer to actual validation generation in high LDAPS/GFS disagreement months: January, February, May, July, and December.",
        "- Both models use only one forecast source plus calendar/group features. SCADA, regime features, and the other forecast source are excluded.",
        "",
        "## Key Result",
        f"- Focus months LDAPS mean MAE: {fmt(summary['focus_ldaps_mae_kwh'], 2)} kWh",
        f"- Focus months GFS mean MAE: {fmt(summary['focus_gfs_mae_kwh'], 2)} kWh",
        f"- Focus winner: {summary['focus_winner']} ({fmt(summary['focus_margin_kwh'], 2)} kWh margin)",
    ]
    return "\n".join(lines) + "\n"


def write_frame(frame: pd.DataFrame, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding="utf-8-sig")
    return str(path)


def create_analysis_run(train_dir: Path, report_dir: Path, run_id: str) -> dict[str, Any]:
    analysis_dir = report_dir / "analysis_runs"
    analysis_dir.mkdir(parents=True, exist_ok=True)
    predictions, target_metrics = train_all(train_dir)
    monthly = build_monthly_comparison(predictions)
    month_target = build_month_target_comparison(predictions)
    summary = build_focus_summary(monthly, month_target)
    focus_month_target = month_target[month_target["month"].isin(FOCUS_MONTHS)].copy()

    paths = {
        "validation_predictions_csv_path": write_frame(
            predictions,
            analysis_dir / f"{run_id}_validation_predictions.csv",
        ),
        "target_metrics_csv_path": write_frame(
            target_metrics,
            analysis_dir / f"{run_id}_target_metrics.csv",
        ),
        "monthly_comparison_csv_path": write_frame(
            monthly,
            analysis_dir / f"{run_id}_monthly_comparison.csv",
        ),
        "month_target_comparison_csv_path": write_frame(
            month_target,
            analysis_dir / f"{run_id}_month_target_comparison.csv",
        ),
    }

    run = {
        "run_id": run_id,
        "run_name": "Forecast Source Comparison",
        "run_type": "analysis",
        "analysis_type": "forecast_source_comparison",
        "created_at_utc": utc_now_string(),
        "description": "LDAPS-only versus GFS-only LightGBM validation comparison for high forecast-disagreement months.",
        "method": {
            "focus_months": sorted(FOCUS_MONTHS),
            "split": f"train < {VALID_START}, validation >= {VALID_START}",
            "models": "Independent LightGBM regression_l1 models per source and KPX group.",
            "ldaps_features": "LDAPS aggregate weather, LDAPS nearby grid features, calendar, group id, group capacity.",
            "gfs_features": "GFS aggregate weather, GFS nearby grid features, calendar, group id, group capacity.",
            "excluded": "SCADA, regime features, hidden test labels, and the other forecast source are excluded.",
        },
        "summary_cards": [
            {"label": "Focus Winner", "value": summary["focus_winner"], "note": "1/2/5/7/12월 평균 MAE", "format": "text"},
            {"label": "LDAPS MAE", "value": summary["focus_ldaps_mae_kwh"], "note": "focus months", "format": "number"},
            {"label": "GFS MAE", "value": summary["focus_gfs_mae_kwh"], "note": "focus months", "format": "number"},
            {"label": "Winner Margin", "value": summary["focus_margin_kwh"], "note": "lower MAE gap", "format": "number"},
            {
                "label": "Target Wins",
                "value": f"L {summary['focus_target_winner_counts']['LDAPS']} / G {summary['focus_target_winner_counts']['GFS']}",
                "note": "month-target cells",
                "format": "text",
            },
        ],
        "focus_summary": summary,
        "target_metrics": target_metrics.to_dict(orient="records"),
        "monthly_comparison": monthly.to_dict(orient="records"),
        "month_target_comparison": month_target.to_dict(orient="records"),
        "focus_month_target_comparison": focus_month_target.to_dict(orient="records"),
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

    for key, text_key in [
        ("report_path", "report_markdown_ko"),
        ("report_ko_path", "report_markdown_ko"),
        ("report_en_path", "report_markdown_en"),
    ]:
        Path(run["artifacts"][key]).write_text(run[text_key], encoding="utf-8")
    Path(run["artifacts"]["run_json_path"]).write_text(
        json.dumps(run, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    build_dashboard()
    return run


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare LDAPS-only and GFS-only LightGBM validation performance.")
    parser.add_argument("--train-dir", type=Path, default=TRAIN_DIR)
    parser.add_argument("--report-dir", type=Path, default=REPORT_DIR)
    parser.add_argument("--run-id", default=RUN_ID)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run = create_analysis_run(args.train_dir, args.report_dir, args.run_id)
    print(json.dumps({"run_id": run["run_id"], "run_json_path": run["artifacts"]["run_json_path"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
