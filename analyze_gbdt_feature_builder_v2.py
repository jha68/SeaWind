from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from features_gbdt_v2 import DATA_DIR, smoke_test
from report_results import build_dashboard


REPORT_DIR = Path("reports")
ANALYSIS_DIR = REPORT_DIR / "analysis_runs"
RUN_ID = "gbdt_feature_builder_v2_audit"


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


def write_frame(frame: pd.DataFrame, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding="utf-8-sig")
    return str(path)


def render_report_ko(run: dict[str, Any]) -> str:
    summary = run["summary"]
    target_summary = run["target_feature_summary"]
    forbidden = run["forbidden_feature_checks"]
    family_counts = run["feature_family_counts"]
    lines = [
        "# GBDT v2 Feature Builder 감사",
        "",
        "## 목적",
        "- `gbdt_weighted_ensemble` 업그레이드 계획의 2단계로 공통 feature builder를 만들었습니다.",
        "- 이번 단계는 모델 재학습이 아니라, 다음 단계의 LightGBM/CatBoost/XGBoost 후보들이 같은 feature generator를 공유할 수 있는지 확인하는 smoke test입니다.",
        "- 기존 run 산출물은 덮어쓰지 않았고, v2 학습 스크립트에서 import할 수 있는 `features_gbdt_v2.py`를 추가했습니다.",
        "",
        "## 핵심 결과",
        f"- Smoke test 통과 여부: `{summary['passed']}`",
        f"- target별 feature 수: {summary['feature_count']}개",
        f"- spatial feature 수: {summary['spatial_feature_count']}개",
        f"- forbidden feature match 수: {summary['forbidden_match_count']}개",
        f"- 실행 시간: {summary['elapsed_seconds']:.1f}초",
        "",
        "## Target별 Feature Summary",
        "| target | train rows | test rows | feature count | spatial features | train all-NA rows | test all-NA rows |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in target_summary:
        lines.append(
            "| {target} | {train_rows} | {test_rows} | {feature_count} | {spatial_feature_count} | {train_all_na_rows} | {test_all_na_rows} |".format(
                **row
            )
        )

    lines.extend(
        [
            "",
            "## 제거/금지 Feature Check",
            "| check | matched count | status |",
            "|---|---:|---|",
        ]
    )
    for row in forbidden:
        status = "PASS" if row["matched_count"] == 0 else "FAIL"
        lines.append(f"| {row['check']} | {row['matched_count']} | {status} |")

    lines.extend(
        [
            "",
            "## Feature Family Count",
            "| family | feature count |",
            "|---|---:|",
        ]
    )
    for row in family_counts:
        lines.append(f"| {row['family']} | {row['feature_count']} |")

    lines.extend(
        [
            "",
            "## 다음 단계",
            "- `train_gbdt_candidates_v2.py`에서 이 feature builder를 사용해 최소 atomic 후보를 fold별로 재학습합니다.",
            "- 생성된 OOF prediction으로 `gbdt_validation_audit`에서 비어 있던 2023 fold를 채웁니다.",
            "- 이 단계에서는 제출 파일을 새로 만들지 않았습니다.",
        ]
    )
    return "\n".join(lines) + "\n"


def create_analysis_run(report_dir: Path, run_id: str, data_dir: Path) -> dict[str, Any]:
    analysis_dir = report_dir / "analysis_runs"
    analysis_dir.mkdir(parents=True, exist_ok=True)

    started = time.perf_counter()
    audit = smoke_test(data_dir=data_dir)
    elapsed = time.perf_counter() - started

    target_summary = pd.DataFrame(audit["target_feature_summary"])
    forbidden = pd.DataFrame(audit["forbidden_feature_checks"])
    family_counts = pd.DataFrame(audit["feature_family_counts"])
    spatial = pd.DataFrame(audit["spatial_metadata"])
    missing_checks = pd.DataFrame(audit["raw_high_wind_missing_checks"])

    feature_count = int(target_summary["feature_count"].iloc[0]) if not target_summary.empty else 0
    spatial_feature_count = int(target_summary["spatial_feature_count"].iloc[0]) if not target_summary.empty else 0
    forbidden_match_count = int(forbidden["matched_count"].sum()) if not forbidden.empty else 0
    raw_flag_nan_rows = int(missing_checks["flag_nan_rows"].sum()) if not missing_checks.empty else 0

    summary = {
        "passed": bool(audit["passed"]),
        "target_count": int(len(target_summary)),
        "feature_count": feature_count,
        "spatial_feature_count": spatial_feature_count,
        "global_feature_count": int(target_summary["global_feature_count"].iloc[0]) if not target_summary.empty else 0,
        "forbidden_match_count": forbidden_match_count,
        "raw_high_wind_flag_nan_rows": raw_flag_nan_rows,
        "elapsed_seconds": float(elapsed),
    }

    paths = {
        "target_feature_summary_csv_path": write_frame(
            target_summary, analysis_dir / f"{run_id}_target_feature_summary.csv"
        ),
        "forbidden_feature_checks_csv_path": write_frame(
            forbidden.drop(columns=["matched_columns"], errors="ignore"),
            analysis_dir / f"{run_id}_forbidden_feature_checks.csv",
        ),
        "feature_family_counts_csv_path": write_frame(
            family_counts, analysis_dir / f"{run_id}_feature_family_counts.csv"
        ),
        "spatial_metadata_csv_path": write_frame(spatial, analysis_dir / f"{run_id}_spatial_metadata.csv"),
        "high_wind_missing_checks_csv_path": write_frame(
            missing_checks, analysis_dir / f"{run_id}_high_wind_missing_checks.csv"
        ),
    }

    run = {
        "run_id": run_id,
        "run_name": "GBDT Feature Builder V2 Audit",
        "run_type": "analysis",
        "analysis_type": "gbdt_feature_builder_v2_audit",
        "created_at_utc": utc_now_string(),
        "description": "Phase 2 smoke test for the common GBDT v2 feature builder.",
        "method": {
            "scope": "Step 2 of gbdt_weighted_ensemble upgrade plan.",
            "important_limitation": "This run validates feature generation only. It does not retrain models or create a submission file.",
            "feature_module": "features_gbdt_v2.py",
            "interpolation": "Weather train/test frames are interpolated independently by grid_id before feature derivation.",
        },
        "summary": summary,
        "summary_cards": [
            {"label": "Smoke Test", "value": "PASS" if summary["passed"] else "FAIL", "note": "feature builder 상태", "format": "text"},
            {"label": "Features", "value": summary["feature_count"], "note": "target별 feature 수", "format": "number"},
            {"label": "Spatial", "value": summary["spatial_feature_count"], "note": "local spatial features", "format": "number"},
            {"label": "Forbidden", "value": summary["forbidden_match_count"], "note": "0이어야 함", "format": "number"},
            {"label": "Elapsed", "value": summary["elapsed_seconds"], "note": "seconds", "format": "number"},
        ],
        "target_feature_summary": clean_records(target_summary),
        "forbidden_feature_checks": clean_records(forbidden.drop(columns=["matched_columns"], errors="ignore")),
        "feature_family_counts": clean_records(family_counts),
        "spatial_metadata": clean_records(spatial),
        "high_wind_missing_checks": clean_records(missing_checks),
        "artifacts": paths,
    }

    report = render_report_ko(run)
    report_path = report_dir / f"{run_id}_report.md"
    report_ko_path = report_dir / f"{run_id}_report_ko.md"
    report_path.write_text(report, encoding="utf-8")
    report_ko_path.write_text(report, encoding="utf-8")
    run["report_path"] = str(report_path)
    run["report_ko_path"] = str(report_ko_path)
    run["report_markdown"] = report
    run["report_markdown_ko"] = report

    run_json_path = analysis_dir / f"{run_id}.json"
    run["run_json_path"] = str(run_json_path)
    run_json_path.write_text(json.dumps(run, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    return run


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit the common GBDT v2 feature builder.")
    parser.add_argument("--data-dir", default=str(DATA_DIR), help="SeaWind open data directory.")
    parser.add_argument("--report-dir", default=str(REPORT_DIR), help="Report output directory.")
    parser.add_argument("--run-id", default=RUN_ID, help="Stable analysis run id.")
    args = parser.parse_args()

    report_dir = Path(args.report_dir)
    run = create_analysis_run(report_dir, args.run_id, Path(args.data_dir))
    build_dashboard()
    print(json.dumps({"run_id": run["run_id"], "run_json_path": run["run_json_path"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
