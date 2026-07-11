from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from report_results import build_dashboard
from train_gbdt_weighted_ensemble import CANDIDATE_RUNS
from validation_gbdt_v2 import (
    FOLD_SCHEMA_VERSION,
    TARGET_COLS,
    fold_plan_frame,
    rolling_fold_definitions,
    score_prediction_frame,
)


DATA_DIR = Path("open")
REPORT_DIR = Path("reports")
ANALYSIS_DIR = REPORT_DIR / "analysis_runs"
RUN_ID = "gbdt_validation_audit"
ROBUST_STD_PENALTY = 0.3


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig")


def utc_now_string() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def finite(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (float, np.floating)):
        if not np.isfinite(value):
            return None
        return float(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    return value


def clean_records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    records = []
    for row in frame.replace({np.nan: None}).to_dict(orient="records"):
        records.append({key: finite(value) for key, value in row.items()})
    return records


def metric_row(candidate: str, source_run_id: str, target: str, window_id: str, window_label: str, status: str, part: pd.DataFrame) -> dict[str, Any]:
    metrics = score_prediction_frame(part, target)
    return {
        "candidate": candidate,
        "source_run_id": source_run_id,
        "target": target,
        "window_id": window_id,
        "window_label": window_label,
        "window_status": status,
        **metrics,
    }


def load_candidate_predictions() -> dict[str, pd.DataFrame]:
    predictions: dict[str, pd.DataFrame] = {}
    base_keys: pd.DataFrame | None = None
    for candidate, spec in CANDIDATE_RUNS.items():
        path = spec["validation_predictions_path"]
        if not path.exists():
            raise FileNotFoundError(path)
        df = read_csv(path)
        df["forecast_kst_dtm"] = pd.to_datetime(df["forecast_kst_dtm"])
        df = df.sort_values(["target", "forecast_kst_dtm"]).reset_index(drop=True)
        keys = df[["forecast_kst_dtm", "target", "actual"]].copy()
        if base_keys is None:
            base_keys = keys
        elif not base_keys.equals(keys):
            raise ValueError(f"{candidate}: validation rows do not align with the baseline run.")
        predictions[candidate] = df
    return predictions


def build_window_metrics(predictions: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    folds = rolling_fold_definitions()
    for candidate, df in predictions.items():
        source_run_id = CANDIDATE_RUNS[candidate]["run_id"]
        for target in TARGET_COLS:
            target_df = df.loc[df["target"] == target].copy()
            rows.append(
                metric_row(
                    candidate,
                    source_run_id,
                    target,
                    "2024_full",
                    "2024 full current validation",
                    "current_saved_validation",
                    target_df,
                )
            )
            for half_id, start, end in [
                ("2024_h1", pd.Timestamp("2024-01-01"), pd.Timestamp("2024-07-01")),
                ("2024_h2", pd.Timestamp("2024-07-01"), pd.Timestamp("2025-01-01")),
            ]:
                part = target_df.loc[(target_df["forecast_kst_dtm"] >= start) & (target_df["forecast_kst_dtm"] < end)]
                rows.append(
                    metric_row(candidate, source_run_id, target, half_id, half_id.upper(), "audit_window", part)
                )

        for fold in folds:
            target_df = df.loc[df["target"] == fold.target].copy()
            part = target_df.loc[
                (target_df["forecast_kst_dtm"] >= fold.valid_start)
                & (target_df["forecast_kst_dtm"] < fold.valid_end)
            ]
            rows.append(
                metric_row(
                    candidate,
                    source_run_id,
                    fold.target,
                    fold.fold_id,
                    f"{fold.fold_id} planned validation",
                    fold.current_prediction_status,
                    part,
                )
            )
    return pd.DataFrame(rows)


def build_candidate_summary(metrics: pd.DataFrame) -> pd.DataFrame:
    true_windows = metrics[metrics["window_status"].eq("available_true_holdout") & metrics["official_score"].notna()]
    current_full = metrics[metrics["window_id"].eq("2024_full") & metrics["official_score"].notna()]

    rows = []
    for candidate, part in current_full.groupby("candidate"):
        true_part = true_windows[true_windows["candidate"].eq(candidate)]
        score_values = true_part["official_score"].to_numpy(dtype=float)
        full_score_values = part["official_score"].to_numpy(dtype=float)
        rows.append(
            {
                "candidate": candidate,
                "source_run_id": CANDIDATE_RUNS[candidate]["run_id"],
                "current_2024_mean_score": float(np.mean(full_score_values)),
                "current_2024_mean_mae": float(part["mae"].mean()),
                "true_holdout_windows": int(len(true_part)),
                "true_holdout_mean_score": None if len(score_values) == 0 else float(np.mean(score_values)),
                "true_holdout_score_std": None if len(score_values) <= 1 else float(np.std(score_values, ddof=0)),
                "true_holdout_robust_score": None
                if len(score_values) == 0
                else float(np.mean(score_values) - ROBUST_STD_PENALTY * np.std(score_values, ddof=0)),
                "true_holdout_mean_mae": None if true_part.empty else float(true_part["mae"].mean()),
            }
        )
    out = pd.DataFrame(rows)
    return out.sort_values(["true_holdout_robust_score", "current_2024_mean_score"], ascending=False, na_position="last")


def build_fold_plan(train_labels_path: Path, baseline_predictions: pd.DataFrame) -> pd.DataFrame:
    labels = read_csv(train_labels_path).rename(columns={"kst_dtm": "forecast_kst_dtm"})
    plan = fold_plan_frame(labels)
    availability = []
    for row in plan.itertuples(index=False):
        target_df = baseline_predictions[baseline_predictions["target"].eq(row.target)]
        pred_rows = target_df[
            (target_df["forecast_kst_dtm"] >= pd.Timestamp(row.valid_start))
            & (target_df["forecast_kst_dtm"] < pd.Timestamp(row.valid_end))
        ]
        availability.append(int(len(pred_rows)))
    plan["current_saved_prediction_rows"] = availability
    return plan


def render_report_ko(run: dict[str, Any]) -> str:
    summary = run["summary"]
    top = run["candidate_summary"][:8]
    lines = [
        "# GBDT Weighted Ensemble 검증체계 1단계 감사",
        "",
        "## 목적",
        "- `gbdt_weighted_ensemble` 업그레이드 계획의 1단계로 rolling validation 체계를 정의했습니다.",
        "- 현재 저장된 16개 후보의 2024 validation prediction을 새 fold 관점에서 감사했습니다.",
        "- 기본 fold schema는 학습 시간을 줄이기 위해 2-fold로 조정했습니다.",
        "- 아직 2023 fold의 진짜 OOF prediction은 없으므로, 이번 결과는 재학습 전 검증체계 감사입니다.",
        "",
        "## 핵심 결과",
        f"- 현재 저장 후보 수: {summary['candidate_count']}개",
        f"- fold schema: `{summary['fold_schema_version']}`",
        f"- planned fold 수: {summary['planned_fold_count']}개",
        f"- 현재 prediction으로 true holdout 감사가 가능한 planned window: {summary['true_holdout_window_count']}개",
        f"- 현재 2024 full 기준 최고 후보: `{summary['best_current_2024_candidate']}` ({summary['best_current_2024_score']:.6f})",
        f"- true holdout window 기준 robust 최고 후보: `{summary['best_true_holdout_candidate']}` ({summary['best_true_holdout_robust_score']:.6f})",
        "",
        "## Top 후보 요약",
        "| candidate | 2024 score | true holdout robust | true holdout mean | true holdout std | 2024 MAE |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in top:
        lines.append(
            "| {candidate} | {s2024:.6f} | {robust:.6f} | {mean:.6f} | {std:.6f} | {mae:.2f} |".format(
                candidate=row["candidate"],
                s2024=row["current_2024_mean_score"],
                robust=row["true_holdout_robust_score"],
                mean=row["true_holdout_mean_score"],
                std=row["true_holdout_score_std"] or 0,
                mae=row["current_2024_mean_mae"],
            )
        )
    lines.extend(
        [
            "",
            "## 해석",
            "- 2024 full score는 기존 validation score와 같은 성격입니다.",
            "- true holdout robust score는 현재 저장된 prediction으로 train/valid window가 맞는 planned fold만 사용했습니다.",
            "- group 1/2의 2023 full-year fold와 group 3의 2023 H2 fold는 아직 prediction이 없으므로 다음 단계에서 base model을 fold별로 재학습해 OOF를 생성해야 합니다.",
            "- 이 단계의 결론은 최종 모델 선택이 아니라, 2024 단일 validation 의존도를 줄이기 위한 검증 체계가 준비됐다는 것입니다.",
        ]
    )
    return "\n".join(lines) + "\n"


def write_frame(frame: pd.DataFrame, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding="utf-8-sig")
    return str(path)


def create_analysis_run(report_dir: Path, run_id: str) -> dict[str, Any]:
    analysis_dir = report_dir / "analysis_runs"
    analysis_dir.mkdir(parents=True, exist_ok=True)
    predictions = load_candidate_predictions()
    first_predictions = next(iter(predictions.values()))
    fold_plan = build_fold_plan(DATA_DIR / "train" / "train_labels.csv", first_predictions)
    window_metrics = build_window_metrics(predictions)
    candidate_summary = build_candidate_summary(window_metrics)

    best_current = candidate_summary.sort_values("current_2024_mean_score", ascending=False).iloc[0]
    best_true = candidate_summary.sort_values("true_holdout_robust_score", ascending=False).iloc[0]
    summary = {
        "candidate_count": int(len(CANDIDATE_RUNS)),
        "fold_schema_version": FOLD_SCHEMA_VERSION,
        "planned_fold_count": int(len(fold_plan)),
        "true_holdout_window_count": int(fold_plan["current_prediction_status"].eq("available_true_holdout").sum()),
        "missing_oof_fold_count": int(fold_plan["current_prediction_status"].eq("missing").sum()),
        "audit_only_fold_count": int(fold_plan["current_prediction_status"].eq("available_audit_only").sum()),
        "best_current_2024_candidate": str(best_current["candidate"]),
        "best_current_2024_score": float(best_current["current_2024_mean_score"]),
        "best_true_holdout_candidate": str(best_true["candidate"]),
        "best_true_holdout_robust_score": float(best_true["true_holdout_robust_score"]),
        "robust_std_penalty": ROBUST_STD_PENALTY,
    }

    paths = {
        "fold_plan_csv_path": write_frame(fold_plan, analysis_dir / f"{run_id}_fold_plan.csv"),
        "window_metrics_csv_path": write_frame(window_metrics, analysis_dir / f"{run_id}_window_metrics.csv"),
        "candidate_summary_csv_path": write_frame(candidate_summary, analysis_dir / f"{run_id}_candidate_summary.csv"),
    }

    run = {
        "run_id": run_id,
        "run_name": "GBDT Validation Audit",
        "run_type": "analysis",
        "analysis_type": "gbdt_validation_audit",
        "created_at_utc": utc_now_string(),
        "description": "Rolling validation plan and current GBDT candidate validation-prediction audit.",
        "method": {
            "scope": "Step 1 of gbdt_weighted_ensemble upgrade plan.",
            "important_limitation": "Current candidate files mostly contain 2024 validation predictions only. 2023 folds require later model retraining.",
            "robust_score": f"mean(true holdout fold scores) - {ROBUST_STD_PENALTY} * std(true holdout fold scores)",
            "candidate_source": "train_gbdt_weighted_ensemble.CANDIDATE_RUNS",
        },
        "summary_cards": [
            {"label": "Candidates", "value": summary["candidate_count"], "note": "current GBDT ensemble 후보", "format": "number"},
            {"label": "Planned Folds", "value": summary["planned_fold_count"], "note": "target별 rolling fold", "format": "number"},
            {"label": "Missing OOF", "value": summary["missing_oof_fold_count"], "note": "다음 단계 재학습 필요", "format": "number"},
            {"label": "Best 2024", "value": summary["best_current_2024_candidate"], "note": f"{summary['best_current_2024_score']:.6f}", "format": "text"},
            {"label": "Best Robust", "value": summary["best_true_holdout_candidate"], "note": f"{summary['best_true_holdout_robust_score']:.6f}", "format": "text"},
        ],
        "summary": summary,
        "fold_plan": clean_records(fold_plan),
        "window_metrics": clean_records(window_metrics),
        "candidate_summary": clean_records(candidate_summary),
        "artifacts": {
            "run_json_path": str(analysis_dir / f"{run_id}.json"),
            "report_path": str(report_dir / f"{run_id}_report_ko.md"),
            "report_ko_path": str(report_dir / f"{run_id}_report_ko.md"),
            **paths,
        },
    }
    run["report_markdown_ko"] = render_report_ko(run)
    run["report_markdown"] = run["report_markdown_ko"]

    Path(run["artifacts"]["report_ko_path"]).write_text(run["report_markdown_ko"], encoding="utf-8")
    Path(run["artifacts"]["run_json_path"]).write_text(
        json.dumps(run, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    build_dashboard()
    return run


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit current GBDT candidate validation predictions against v2 fold plan.")
    parser.add_argument("--report-dir", type=Path, default=REPORT_DIR)
    parser.add_argument("--run-id", default=RUN_ID)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run = create_analysis_run(args.report_dir, args.run_id)
    print(json.dumps({"run_id": run["run_id"], "run_json_path": run["artifacts"]["run_json_path"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
