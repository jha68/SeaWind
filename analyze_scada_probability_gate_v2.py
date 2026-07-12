from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from analyze_scada_regimes import build_hourly_relation, build_power_curve, label_regimes, load_scada_long
from features_gbdt_v2 import DATA_DIR, TARGET_COLS, build_feature_bundle
from report_results import build_dashboard
from train_gbdt_candidates_v2 import select_feature_frame
from validation_gbdt_v2 import rolling_fold_definitions


REPORT_DIR = Path("reports")
ANALYSIS_DIR = REPORT_DIR / "analysis_runs"
RANDOM_STATE = 42


def utc_now_string() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def safe_float(value: Any) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(out):
        return None
    return out


def build_scada_hourly(train_dir: Path) -> pd.DataFrame:
    scada = load_scada_long(train_dir)
    curve = build_power_curve(scada)
    labeled = label_regimes(scada, curve)
    hourly = build_hourly_relation(labeled, train_dir / "train_labels.csv")
    hourly["hour_kst"] = pd.to_datetime(hourly["hour_kst"])
    hourly["stopped_label"] = (
        (hourly["stopped_or_fault"].fillna(0.0) >= 0.45)
        | ((hourly["mean_wind_speed"].ge(4.0)) & (hourly["scada_capacity_factor"].le(0.03)))
    ).astype(int)
    hourly["cutout_label"] = (
        hourly["group"].eq("kpx_group_3")
        & (hourly["mean_wind_speed"].ge(20.0))
        & (
            hourly["scada_capacity_factor"].le(0.10)
            | hourly["stopped_or_fault"].fillna(0.0).ge(0.35)
        )
    ).astype(int)
    return hourly


def make_classifier() -> lgb.LGBMClassifier:
    return lgb.LGBMClassifier(
        objective="binary",
        metric="binary_logloss",
        n_estimators=500,
        learning_rate=0.035,
        num_leaves=31,
        min_child_samples=80,
        subsample=0.9,
        subsample_freq=1,
        colsample_bytree=0.75,
        reg_alpha=0.05,
        reg_lambda=2.0,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
        force_col_wise=True,
        verbosity=-1,
    )


def target_dataset(bundle: Any, hourly: pd.DataFrame, target: str, feature_family: str) -> tuple[pd.DataFrame, list[str]]:
    features = select_feature_frame(bundle.x_train[target], feature_family)
    feature_cols = list(features.columns)
    keyed = features.copy()
    keyed.insert(0, "forecast_kst_dtm", pd.to_datetime(bundle.base.train_df["forecast_kst_dtm"]))
    data = hourly[hourly["group"].eq(target)].merge(
        keyed,
        left_on="hour_kst",
        right_on="forecast_kst_dtm",
        how="inner",
    )
    return data, feature_cols


def fold_metrics_for_label(label: str, feature_family: str, targets: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    train_dir = DATA_DIR / "train"
    hourly = build_scada_hourly(train_dir)
    bundle = build_feature_bundle(DATA_DIR)
    prediction_rows: list[dict[str, Any]] = []
    metric_rows: list[dict[str, Any]] = []

    for target in targets:
        data, feature_cols = target_dataset(bundle, hourly, target, feature_family)
        folds = [fold for fold in rolling_fold_definitions() if fold.target == target]
        for fold in folds:
            train_mask = (
                data["hour_kst"].ge(fold.train_start)
                & data["hour_kst"].lt(fold.train_end)
                & data[label].notna()
            )
            valid_mask = (
                data["hour_kst"].ge(fold.valid_start)
                & data["hour_kst"].lt(fold.valid_end)
                & data[label].notna()
            )
            if not train_mask.any() or not valid_mask.any():
                metric_rows.append(
                    {
                        "candidate": f"{label}_{target}",
                        "target": target,
                        "fold_id": fold.fold_id,
                        "train_rows": int(train_mask.sum()),
                        "valid_rows": int(valid_mask.sum()),
                        "positive_rate": None,
                        "official_score": None,
                        "mae": None,
                        "roc_auc": None,
                        "average_precision": None,
                        "ap_lift": None,
                        "brier": None,
                        "best_iteration": None,
                        "note": "empty train or validation rows",
                    }
                )
                continue

            y_train = data.loc[train_mask, label].astype(int)
            y_valid = data.loc[valid_mask, label].astype(int)
            if y_train.nunique() < 2 or y_valid.nunique() < 2:
                positive_rate = safe_float(y_valid.mean())
                metric_rows.append(
                    {
                        "candidate": f"{label}_{target}",
                        "target": target,
                        "fold_id": fold.fold_id,
                        "train_rows": int(train_mask.sum()),
                        "valid_rows": int(valid_mask.sum()),
                        "positive_rate": positive_rate,
                        "official_score": None,
                        "mae": None,
                        "roc_auc": None,
                        "average_precision": None,
                        "ap_lift": None,
                        "brier": None,
                        "best_iteration": None,
                        "note": "single-class train or validation fold",
                    }
                )
                continue

            model = make_classifier()
            model.fit(
                data.loc[train_mask, feature_cols],
                y_train,
                eval_set=[(data.loc[valid_mask, feature_cols], y_valid)],
                eval_metric="binary_logloss",
                callbacks=[lgb.early_stopping(60, verbose=False)],
            )
            proba = np.asarray(model.predict_proba(data.loc[valid_mask, feature_cols])[:, 1], dtype=float)
            pred = (proba >= 0.5).astype(int)
            roc_auc = safe_float(roc_auc_score(y_valid, proba))
            ap = safe_float(average_precision_score(y_valid, proba))
            brier = safe_float(brier_score_loss(y_valid, proba))
            positive_rate = safe_float(y_valid.mean())
            ap_lift = None if positive_rate in (None, 0.0) or ap is None else safe_float(ap / positive_rate)
            best_iter = getattr(model, "best_iteration_", None)
            metric_rows.append(
                {
                    "candidate": f"{label}_{target}",
                    "target": target,
                    "fold_id": fold.fold_id,
                    "train_rows": int(train_mask.sum()),
                    "valid_rows": int(valid_mask.sum()),
                    "positive_rate": positive_rate,
                    "official_score": roc_auc,
                    "mae": brier,
                    "roc_auc": roc_auc,
                    "average_precision": ap,
                    "ap_lift": ap_lift,
                    "brier": brier,
                    "predicted_positive_rate": safe_float(pred.mean()),
                    "best_iteration": int(best_iter) if best_iter else None,
                    "note": "valid",
                }
            )
            for dt, actual, prob, predicted in zip(data.loc[valid_mask, "hour_kst"], y_valid, proba, pred):
                prediction_rows.append(
                    {
                        "forecast_kst_dtm": dt.strftime("%Y-%m-%d %H:%M:%S"),
                        "target": target,
                        "fold_id": fold.fold_id,
                        "actual_label": int(actual),
                        "predicted_label": int(predicted),
                        "predicted_probability": float(prob),
                    }
                )

    return pd.DataFrame(metric_rows), pd.DataFrame(prediction_rows)


def summary_from_metrics(metrics: pd.DataFrame, label: str, run_id: str) -> pd.DataFrame:
    rows = []
    for target, part in metrics.groupby("target", sort=False):
        valid_auc = pd.to_numeric(part["roc_auc"], errors="coerce").dropna()
        valid_brier = pd.to_numeric(part["brier"], errors="coerce").dropna()
        valid_ap_lift = pd.to_numeric(part["ap_lift"], errors="coerce").dropna()
        mean_auc = safe_float(valid_auc.mean()) if len(valid_auc) else None
        std_auc = safe_float(valid_auc.std(ddof=0)) if len(valid_auc) else None
        robust_auc = None if mean_auc is None or std_auc is None else mean_auc - 0.3 * std_auc
        mean_ap_lift = safe_float(valid_ap_lift.mean()) if len(valid_ap_lift) else None
        gate_pass = bool(
            mean_auc is not None
            and mean_auc >= 0.70
            and mean_ap_lift is not None
            and mean_ap_lift >= 2.0
            and len(valid_auc) >= 2
        )
        rows.append(
            {
                "candidate": f"{label}_{target}",
                "family": "lightgbm_classifier",
                "objective": "binary",
                "feature_family": "group_highwind" if label == "cutout_label" else "spatial_core",
                "clip_policy": "n/a",
                "mean_score": mean_auc,
                "mean_mae": safe_float(valid_brier.mean()) if len(valid_brier) else None,
                "fold_score_mean": mean_auc,
                "fold_score_std": std_auc,
                "fold_robust_score": robust_auc,
                "mean_ap_lift": mean_ap_lift,
                "valid_fold_count": int(len(valid_auc)),
                "gate_pass": gate_pass,
                "submit_path": "",
                "oof_predictions_path": str(ANALYSIS_DIR / f"{run_id}_predictions.csv"),
            }
        )
    return pd.DataFrame(rows)


def render_report(run: dict[str, Any]) -> str:
    lines = [
        f"# {run['run_name']}",
        "",
        "## 목적",
        "- SCADA pseudo-label을 기준으로 기상 feature만으로 cutout/stopped 상태가 예측 가능한지 rolling fold로 검증했습니다.",
        "- gate 기준은 mean ROC-AUC >= 0.70, mean AP lift >= 2.0, 유효 fold 2개 이상입니다.",
        "- gate를 통과하지 못하면 probability feature를 발전량 모델에 넣지 않고 보류합니다.",
        "",
        "## 요약",
    ]
    for row in run["candidate_summary"]:
        lines.append(
            f"- {row['candidate']}: AUC={row.get('mean_score')}, AP lift={row.get('mean_ap_lift')}, gate_pass={row.get('gate_pass')}"
        )
    lines.extend(
        [
            "",
            "## 해석",
            "- ROC-AUC가 높아도 positive rate가 매우 낮으면 실제 발전량 feature로는 불안정할 수 있으므로 AP lift를 같이 봅니다.",
            "- 이 분석은 hidden test 정답이나 test SCADA를 사용하지 않습니다.",
        ]
    )
    return "\n".join(lines) + "\n"


def create_run(label: str, run_id: str, run_name: str, targets: list[str], feature_family: str) -> dict[str, Any]:
    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    metrics, predictions = fold_metrics_for_label(label, feature_family, targets)
    summary = summary_from_metrics(metrics, label, run_id)
    metrics_path = ANALYSIS_DIR / f"{run_id}_fold_metrics.csv"
    summary_path = ANALYSIS_DIR / f"{run_id}_summary.csv"
    predictions_path = ANALYSIS_DIR / f"{run_id}_predictions.csv"
    run_path = ANALYSIS_DIR / f"{run_id}.json"
    report_path = REPORT_DIR / f"{run_id}_report_ko.md"

    metrics.to_csv(metrics_path, index=False, encoding="utf-8-sig")
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")
    predictions.to_csv(predictions_path, index=False, encoding="utf-8-sig")

    best = summary.sort_values("fold_robust_score", ascending=False, na_position="last").iloc[0]
    run = {
        "run_id": run_id,
        "run_name": run_name,
        "run_type": "analysis",
        "analysis_type": "gbdt_candidates_v2_audit",
        "created_at_utc": utc_now_string(),
        "description": "SCADA pseudo-label probability gate for GBDT v2 upgrade.",
        "summary": {
            "candidate_count": int(len(summary)),
            "best_candidate": str(best["candidate"]),
            "best_robust_score": safe_float(best["fold_robust_score"]),
            "best_mean_score": safe_float(best["mean_score"]),
            "best_mean_mae": safe_float(best["mean_mae"]),
            "gate_pass_count": int(summary["gate_pass"].sum()),
        },
        "summary_cards": [
            {"label": "Targets", "value": int(len(summary)), "note": "classifier groups", "format": "integer"},
            {"label": "Gate pass", "value": int(summary["gate_pass"].sum()), "note": "eligible probability features", "format": "integer"},
            {"label": "Best AUC", "value": safe_float(best["mean_score"]), "note": str(best["candidate"]), "format": "number"},
            {"label": "Best AP lift", "value": safe_float(best["mean_ap_lift"]), "note": "vs positive rate", "format": "number"},
        ],
        "candidate_summary": summary.where(pd.notna(summary), None).to_dict(orient="records"),
        "fold_metrics": metrics.where(pd.notna(metrics), None).to_dict(orient="records"),
        "artifacts": {
            "candidate_summary_csv_path": str(summary_path),
            "fold_metrics_csv_path": str(metrics_path),
            "validation_predictions_csv_path": str(predictions_path),
            "report_path": str(report_path),
            "report_ko_path": str(report_path),
        },
    }
    report = render_report(run)
    run["report_path"] = str(report_path)
    run["report_ko_path"] = str(report_path)
    run["report_markdown"] = report
    run["report_markdown_ko"] = report
    report_path.write_text(report, encoding="utf-8")
    run_path.write_text(json.dumps(run, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    return run


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SCADA probability gates for GBDT v2.")
    parser.add_argument("--label", choices=["cutout", "stopped", "all"], default="all")
    args = parser.parse_args()

    if args.label in {"cutout", "all"}:
        create_run(
            "cutout_label",
            "scada_cutout_classifier_v2_audit",
            "SCADA Cutout Classifier V2 Audit",
            ["kpx_group_3"],
            "group_highwind",
        )
    if args.label in {"stopped", "all"}:
        create_run(
            "stopped_label",
            "scada_stopped_classifier_v2_audit",
            "SCADA Stopped Classifier V2 Audit",
            TARGET_COLS,
            "spatial_core",
        )
    build_dashboard()
    print(json.dumps({"label": args.label, "analysis_dir": str(ANALYSIS_DIR)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
