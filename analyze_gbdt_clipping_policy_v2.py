from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from features_gbdt_v2 import CAPACITY_KWH, DATA_DIR, TARGET_COLS, read_csv
from report_results import build_dashboard
from train_gbdt_candidates_v2 import CANDIDATES, parse_candidates
from validation_gbdt_v2 import official_group_metrics, rolling_fold_definitions


REPORT_DIR = Path("reports")
ANALYSIS_DIR = REPORT_DIR / "analysis_runs"
POLICIES = ["capacity", "capacity_1005", "capacity_101", "empirical_max"]


def utc_now_string() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def clean_records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    return frame.replace({np.nan: None}).to_dict(orient="records")


def clip_upper(target: str, policy: str, fold_id: str, labels: pd.DataFrame) -> float:
    capacity = CAPACITY_KWH[target]
    if policy == "capacity":
        return float(capacity)
    if policy == "capacity_1005":
        return float(capacity * 1.005)
    if policy == "capacity_101":
        return float(capacity * 1.01)
    if policy == "empirical_max":
        folds = [fold for fold in rolling_fold_definitions() if fold.target == target and fold.fold_id == fold_id]
        if not folds:
            return float(capacity)
        fold = folds[0]
        train_mask = (
            labels[target].notna()
            & (labels["forecast_kst_dtm"] >= fold.train_start)
            & (labels["forecast_kst_dtm"] < fold.train_end)
        )
        value = labels.loc[train_mask, target].max()
        return float(value) if pd.notna(value) else float(capacity)
    raise ValueError(f"Unknown clip policy: {policy}")


def score_candidate_policy(candidate: str, model_dir: Path, labels: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    oof_path = model_dir / "oof_predictions.csv"
    if not oof_path.exists():
        raise FileNotFoundError(f"Missing OOF predictions: {oof_path}")
    oof = read_csv(oof_path)
    if "prediction_raw" not in oof.columns:
        raise ValueError(f"{candidate} OOF does not contain prediction_raw. Retrain with Phase 4 script first.")
    oof["forecast_kst_dtm"] = pd.to_datetime(oof["forecast_kst_dtm"])

    fold_rows = []
    full_rows = []
    for policy in POLICIES:
        scored_parts = []
        for (target, fold_id), part in oof.groupby(["target", "fold_id"], sort=True):
            upper = clip_upper(str(target), policy, str(fold_id), labels)
            prediction = np.clip(part["prediction_raw"].to_numpy(dtype=float), 0.0, upper)
            metrics = official_group_metrics(str(target), part["actual"].to_numpy(dtype=float), prediction)
            fold_rows.append(
                {
                    "candidate": candidate,
                    "target": target,
                    "fold_id": fold_id,
                    "policy": policy,
                    "upper_bound": upper,
                    "rows": int(len(part)),
                    "one_minus_nmae": metrics.get("official_one_minus_nmae"),
                    "ficr": metrics.get("official_ficr"),
                    **metrics,
                }
            )
            scored = part[["target", "fold_id", "forecast_kst_dtm", "actual", "prediction_raw"]].copy()
            scored["candidate"] = candidate
            scored["policy"] = policy
            scored["prediction"] = prediction
            scored_parts.append(scored)

        scored_all = pd.concat(scored_parts, ignore_index=True)
        for target in TARGET_COLS:
            part = scored_all[scored_all["target"].eq(target)]
            metrics = official_group_metrics(
                target,
                part["actual"].to_numpy(dtype=float),
                part["prediction"].to_numpy(dtype=float),
            )
            full_rows.append(
                {
                    "candidate": candidate,
                    "target": target,
                    "policy": policy,
                    "rows": int(len(part)),
                    "one_minus_nmae": metrics.get("official_one_minus_nmae"),
                    "ficr": metrics.get("official_ficr"),
                    **metrics,
                }
            )
    return pd.DataFrame(fold_rows), pd.DataFrame(full_rows)


def render_report_ko(run: dict[str, Any]) -> str:
    lines = [
        "# GBDT v2 Clipping 정책 검증",
        "",
        "## 목적",
        "- Phase 4 후보들의 OOF raw prediction을 사용해 예측값 상한 clipping 정책을 비교했습니다.",
        "- 최종 제출 파일은 아직 기본 `capacity` clipping을 유지하며, 이 결과는 다음 ensemble 단계에서 정책 선택 근거로 사용합니다.",
        "",
        "## 정책별 후보 요약",
        "| candidate | best policy | best score | capacity score | delta | mean MAE | robust |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in run["candidate_policy_summary"]:
        lines.append(
            "| {candidate} | {best_policy} | {best_score:.6f} | {capacity_score:.6f} | {delta_vs_capacity:.6f} | {best_mean_mae:.2f} | {best_robust_score:.6f} |".format(
                **row
            )
        )
    lines.extend(
        [
            "",
            "## 해석 기준",
            "- `capacity`: 기존과 동일하게 설비용량으로 clip합니다.",
            "- `capacity_1005`, `capacity_101`: 설비용량보다 0.5%, 1.0% 높은 상한을 허용합니다.",
            "- `empirical_max`: 각 rolling fold의 train 구간에서 관측된 최대 발전량을 상한으로 사용합니다. validation actual을 직접 쓰지 않습니다.",
            "- 단일 fold 개선이 아니라 target 평균 score와 fold robust score를 같이 봐야 합니다.",
        ]
    )
    return "\n".join(lines) + "\n"


def create_analysis_run(candidates: list[str], output_root: Path, report_dir: Path, run_id: str) -> dict[str, Any]:
    analysis_dir = report_dir / "analysis_runs"
    analysis_dir.mkdir(parents=True, exist_ok=True)

    labels = read_csv(DATA_DIR / "train" / "train_labels.csv").rename(columns={"kst_dtm": "forecast_kst_dtm"})
    labels["forecast_kst_dtm"] = pd.to_datetime(labels["forecast_kst_dtm"])

    fold_frames = []
    target_frames = []
    for candidate in candidates:
        fold_metrics, target_metrics = score_candidate_policy(candidate, output_root / f"{candidate}_models", labels)
        fold_frames.append(fold_metrics)
        target_frames.append(target_metrics)

    fold_metrics = pd.concat(fold_frames, ignore_index=True)
    target_metrics = pd.concat(target_frames, ignore_index=True)

    policy_rows = []
    for (candidate, policy), target_part in target_metrics.groupby(["candidate", "policy"], sort=True):
        fold_part = fold_metrics[(fold_metrics["candidate"].eq(candidate)) & (fold_metrics["policy"].eq(policy))]
        policy_rows.append(
            {
                "candidate": candidate,
                "policy": policy,
                "mean_score": float(target_part["official_score"].mean()),
                "mean_mae": float(target_part["mae"].mean()),
                "fold_score_mean": float(fold_part["official_score"].mean()),
                "fold_score_std": float(fold_part["official_score"].std(ddof=0)),
                "fold_robust_score": float(
                    fold_part["official_score"].mean() - 0.3 * fold_part["official_score"].std(ddof=0)
                ),
            }
        )
    policy_summary = pd.DataFrame(policy_rows)

    candidate_rows = []
    for candidate, part in policy_summary.groupby("candidate", sort=True):
        best = part.sort_values(["mean_score", "fold_robust_score"], ascending=False).iloc[0]
        capacity = part[part["policy"].eq("capacity")].iloc[0]
        candidate_rows.append(
            {
                "candidate": candidate,
                "family": CANDIDATES[candidate].family,
                "feature_family": CANDIDATES[candidate].feature_family,
                "best_policy": str(best["policy"]),
                "best_score": float(best["mean_score"]),
                "capacity_score": float(capacity["mean_score"]),
                "delta_vs_capacity": float(best["mean_score"] - capacity["mean_score"]),
                "best_mean_mae": float(best["mean_mae"]),
                "best_robust_score": float(best["fold_robust_score"]),
            }
        )
    candidate_summary = pd.DataFrame(candidate_rows).sort_values("best_score", ascending=False)
    best = candidate_summary.iloc[0]

    fold_path = analysis_dir / f"{run_id}_fold_metrics.csv"
    target_path = analysis_dir / f"{run_id}_target_metrics.csv"
    policy_path = analysis_dir / f"{run_id}_policy_summary.csv"
    candidate_path = analysis_dir / f"{run_id}_candidate_summary.csv"
    fold_metrics.to_csv(fold_path, index=False, encoding="utf-8-sig")
    target_metrics.to_csv(target_path, index=False, encoding="utf-8-sig")
    policy_summary.to_csv(policy_path, index=False, encoding="utf-8-sig")
    candidate_summary.to_csv(candidate_path, index=False, encoding="utf-8-sig")

    run = {
        "run_id": run_id,
        "run_name": "GBDT V2 Clipping Policy Audit",
        "run_type": "analysis",
        "analysis_type": "gbdt_clipping_policy_v2_audit",
        "created_at_utc": utc_now_string(),
        "description": "Phase 4.5 clipping policy comparison using Phase 4 OOF raw predictions.",
        "summary": {
            "candidate_count": int(len(candidate_summary)),
            "policy_count": int(len(POLICIES)),
            "best_candidate": str(best["candidate"]),
            "best_policy": str(best["best_policy"]),
            "best_score": float(best["best_score"]),
            "best_delta_vs_capacity": float(best["delta_vs_capacity"]),
        },
        "summary_cards": [
            {"label": "Candidates", "value": int(len(candidate_summary)), "note": "Phase 4 후보", "format": "number"},
            {"label": "Best Candidate", "value": str(best["candidate"]), "note": "policy 포함", "format": "text"},
            {"label": "Best Policy", "value": str(best["best_policy"]), "note": "OOF 기준", "format": "text"},
            {"label": "Best Score", "value": float(best["best_score"]), "note": "target mean", "format": "number"},
            {"label": "Delta", "value": float(best["delta_vs_capacity"]), "note": "vs capacity", "format": "number"},
        ],
        "candidate_policy_summary": clean_records(candidate_summary),
        "policy_summary": clean_records(policy_summary),
        "target_policy_metrics": clean_records(target_metrics),
        "fold_policy_metrics": clean_records(fold_metrics),
        "artifacts": {
            "fold_policy_metrics_csv_path": str(fold_path),
            "target_policy_metrics_csv_path": str(target_path),
            "policy_summary_csv_path": str(policy_path),
            "candidate_policy_summary_csv_path": str(candidate_path),
        },
    }
    report = render_report_ko(run)
    report_path = report_dir / f"{run_id}_report_ko.md"
    report_path.write_text(report, encoding="utf-8")
    run["report_path"] = str(report_path)
    run["report_ko_path"] = str(report_path)
    run["report_markdown"] = report
    run["report_markdown_ko"] = report

    run_json_path = analysis_dir / f"{run_id}.json"
    run["run_json_path"] = str(run_json_path)
    run_json_path.write_text(json.dumps(run, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    return run


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare clipping policies for GBDT v2 candidates.")
    parser.add_argument("--candidates", default="phase4", help="'phase4', 'all', or comma-separated candidate ids.")
    parser.add_argument("--output-root", default=str(DATA_DIR), help="Output root containing candidate model folders.")
    parser.add_argument("--report-dir", default=str(REPORT_DIR), help="Dashboard report directory.")
    parser.add_argument("--run-id", default="gbdt_clipping_policy_v2_audit", help="Stable analysis run id.")
    args = parser.parse_args()

    selected = parse_candidates(args.candidates)
    run = create_analysis_run(selected, Path(args.output_root), Path(args.report_dir), args.run_id)
    build_dashboard()
    print(json.dumps({"run_id": run["run_id"], "run_json_path": run["run_json_path"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
