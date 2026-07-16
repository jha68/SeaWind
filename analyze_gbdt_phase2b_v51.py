from __future__ import annotations

import argparse
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Final

import pandas as pd

from evaluate_gbdt_regime_detectability_v5 import _phase2_context
from phase2b_gbdt_v51 import (
    ACTIONABILITY_SUMMARY_COLUMNS,
    NESTED_POLICY_COLUMNS,
    PEAK_ACTIONABILITY_COLUMNS,
    PEAK_CATALOG_COLUMNS,
    action_cohort_catalog,
    build_v51_freeze,
    derive_official_peak_catalog,
    evaluate_high_wind_nested,
    summarize_high_wind_actionability,
    summarize_peak_actionability,
    validate_v51_freeze,
)
from report_results import utc_now, write_strict_json


RUN_ID: Final[str] = "gbdt_v51_phase2b_review"
ANCHOR_RUN_ID: Final[str] = "gbdt_weighted_ensemble_v3"
OUTPUT_SCHEMAS: Final[dict[str, tuple[str, ...]]] = {
    "gbdt_v51_official_peak_catalog.csv": PEAK_CATALOG_COLUMNS,
    "gbdt_v51_peak_actionability.csv": PEAK_ACTIONABILITY_COLUMNS,
    "gbdt_v51_high_wind_nested_policy.csv": NESTED_POLICY_COLUMNS,
    "gbdt_v51_high_wind_actionability_summary.csv": ACTIONABILITY_SUMMARY_COLUMNS,
}


@dataclass
class Phase2BResult:
    tables: dict[str, pd.DataFrame]
    freeze: dict[str, object]
    review: dict[str, object]
    report: str


def _write_table(path: Path, table: pd.DataFrame) -> None:
    table.to_csv(path, index=False, encoding="utf-8-sig")


def _source_paths(root: Path) -> dict[str, Path]:
    analysis_dir = root / "reports/analysis_runs"
    return {
        "year_month": analysis_dir / "gbdt_v5_official_year_month.csv",
        "prior_detector": analysis_dir / "gbdt_v5_high_wind_proxy.csv",
        "parent_freeze": analysis_dir / "gbdt_v5_hypothesis_freeze.json",
    }


def _review_payload(
    tables: dict[str, pd.DataFrame],
    freeze: dict[str, object],
    parent_hash: str,
) -> dict[str, object]:
    peaks = tables["gbdt_v51_official_peak_catalog.csv"]
    actionability = tables["gbdt_v51_peak_actionability.csv"]
    nested = tables["gbdt_v51_high_wind_nested_policy.csv"]
    summary = tables["gbdt_v51_high_wind_actionability_summary.csv"]
    criterion_disagreement = (
        peaks.groupby(["target", "year"], sort=True)["year_month"].nunique().gt(1)
    )
    gate_counts = summary["status"].value_counts().sort_index().to_dict()
    peak_view = peaks[
        ["target", "year", "criterion", "year_month", "official_nmae", "official_ficr", "official_score"]
    ]
    action_view = actionability[
        [
            "target",
            "year_month",
            "role",
            "official_rows",
            "target_year_mass_share",
            "mass_status",
            "capacity_normalized_bias",
            "high_wind_actual_share",
            "high_wind_ficr_loss_share",
            "family_winner",
            "family_class_disagreement",
        ]
    ]
    nested_view = nested[
        [
            "target",
            "valid_block",
            "evaluation_kind",
            "evaluable",
            "coverage_budget",
            "delta_fraction",
            "correction_direction",
            "official_score_gain",
            "official_ficr_gain",
            "one_minus_nmae_delta",
            "migration_net",
            "action_cohort_count",
            "worst_action_cohort_score_gain",
        ]
    ]
    summary_view = summary[
        [
            "target",
            "prior_detector_status",
            "evaluable_folds",
            "fold_directions",
            "mean_score_gain",
            "mean_ficr_gain",
            "worst_score_gain",
            "mean_nmae_delta",
            "migration_net",
            "action_cohort_count",
            "worst_action_cohort_score_gain",
            "global_mean_score_gain",
            "global_mean_ficr_gain",
            "control_score_advantage",
            "control_ficr_advantage",
            "selected_policies",
            "status",
            "reason",
        ]
    ]
    return {
        "run_id": RUN_ID,
        "created_at_utc": utc_now().isoformat(),
        "analysis_type": "gbdt_v51_phase2b_review",
        "phase": "2B",
        "report_ko_path": "reports/gbdt_v51_phase2b_report_ko.md",
        "anchor": {
            "run_id": ANCHOR_RUN_ID,
            "canonical_oof_rows": 48_265,
            "canonical_oof_key_fingerprint": (
                "25382f80b81c835dbfedf4713ce8375014cc9598d4cc74159db2d42c18dce100"
            ),
            "official_rule": "generation >= 0.10 * capacity",
        },
        "parent_v5_freeze_sha256": parent_hash,
        "v51_freeze_sha256": freeze["freeze_sha256"],
        "official_metric_disagreement": {
            "target_year_cells": int(len(criterion_disagreement)),
            "cells_with_different_peak_months": int(criterion_disagreement.sum()),
            "catalog_rows": int(len(peaks)),
            "action_cohort_rows": int(len(actionability)),
        },
        "gate_counts": {str(key): int(value) for key, value in gate_counts.items()},
        "phase3_authorized_slots": int(freeze["phase3_authorized_slots"]),
        "run_budget": {
            "forecast_training_runs": 0,
            "submission_files": 0,
            "public_submissions": 0,
            "phase3_max_target_slots": 3,
        },
        "official_peak_catalog": peak_view.to_dict("records"),
        "peak_actionability": action_view.to_dict("records"),
        "nested_policy_evidence": nested_view.to_dict("records"),
        "high_wind_actionability": summary_view.to_dict("records"),
        "artifacts": [
            *OUTPUT_SCHEMAS,
            "gbdt_v51_hypothesis_freeze.json",
            "gbdt_v51_phase2b_review.json",
            "../gbdt_v51_phase2b_report_ko.md",
        ],
        "caveats": [
            "SCADA wind is an outer-train teacher signal only.",
            "No forecast model, submission file, or public submission was created.",
            "A strong detector does not reopen Phase 3 unless nested correction and matched-control gates pass.",
        ],
    }


def _render_report(review: dict[str, object]) -> str:
    summary = pd.DataFrame(review["high_wind_actionability"])
    lines = [
        "# GBDT V5.1 Phase 2B 공식 지표·High-wind Actionability 검토",
        "",
        "## 검증 범위",
        "",
        "- Anchor: `gbdt_weighted_ensemble_v3`",
        "- 공식 평가지표의 nMAE peak, FiCR peak, total-score peak를 독립 재계산했다.",
        "- High-wind proxy correction은 `F1→F2`, `F1+F2→F3` forward-nested OOF로만 평가했다.",
        "- 신규 forecast 학습, 제출 CSV, public 제출은 수행하지 않았다.",
        "",
        "## 공식 peak 재정렬",
        "",
        f"- target×year 6개 중 peak 기준이 서로 다른 cell: "
        f"{review['official_metric_disagreement']['cells_with_different_peak_months']}개",
        f"- 설명용 peak catalog: {review['official_metric_disagreement']['catalog_rows']}행",
        f"- score-primary/FiCR-secondary action cohort: "
        f"{review['official_metric_disagreement']['action_cohort_rows']}행",
        "",
        "## Target별 high-wind correction gate",
        "",
    ]
    for row in summary.to_dict("records"):
        lines.append(
            f"- {row['target']}: `{row['status']}` — mean score {row['mean_score_gain']:+.6f}, "
            f"mean FiCR {row['mean_ficr_gain']:+.6f}, global 대비 score "
            f"{row['control_score_advantage']:+.6f}; {row['reason']}"
        )
    lines.extend(
        [
            "",
            "## Freeze 결론",
            "",
            f"- Phase 3 허가 slot: **{review['phase3_authorized_slots']} / 3**",
            f"- Parent V5 freeze SHA256: `{review['parent_v5_freeze_sha256']}`",
            f"- V5.1 freeze SHA256: `{review['v51_freeze_sha256']}`",
            "- 기존 V5 freeze와 실제 제출로 닫힌 세 탐색축은 변경하지 않았다.",
            "- `diagnostic_only` target은 탐지 신호가 있더라도 correction mechanism으로 재개하지 않는다.",
        ]
    )
    return "\n".join(lines) + "\n"


def build_phase2b(root: Path) -> Phase2BResult:
    root = Path(root).resolve()
    sources = _source_paths(root)
    missing = [str(path) for path in sources.values() if not path.exists()]
    if missing:
        raise FileNotFoundError(f"V5 Phase 2B source artifacts are missing: {missing}")
    parent_before = sources["parent_freeze"].read_bytes()
    parent_hash = sha256(parent_before).hexdigest()

    year_month = pd.read_csv(sources["year_month"])
    peaks = derive_official_peak_catalog(year_month, ANCHOR_RUN_ID)
    action_catalog = action_cohort_catalog(peaks)
    context, core, _ = _phase2_context(root)
    peak_actionability = summarize_peak_actionability(context, core, action_catalog)
    nested = evaluate_high_wind_nested(context, action_catalog)
    prior_detector = pd.read_csv(sources["prior_detector"])
    actionability_summary = summarize_high_wind_actionability(nested, prior_detector)
    tables = {
        "gbdt_v51_official_peak_catalog.csv": peaks,
        "gbdt_v51_peak_actionability.csv": peak_actionability,
        "gbdt_v51_high_wind_nested_policy.csv": nested,
        "gbdt_v51_high_wind_actionability_summary.csv": actionability_summary,
    }
    for filename, columns in OUTPUT_SCHEMAS.items():
        if list(tables[filename].columns) != list(columns):
            raise ValueError(f"{filename} schema mismatch: {list(tables[filename].columns)}")

    with TemporaryDirectory(prefix="gbdt_v51_phase2b_") as temporary:
        temporary_root = Path(temporary)
        peak_path = temporary_root / "gbdt_v51_official_peak_catalog.csv"
        nested_path = temporary_root / "gbdt_v51_high_wind_nested_policy.csv"
        _write_table(peak_path, peaks)
        _write_table(nested_path, nested)
        freeze = build_v51_freeze(
            sources["parent_freeze"],
            peak_path,
            nested_path,
            actionability_summary,
        )
    if sources["parent_freeze"].read_bytes() != parent_before:
        raise RuntimeError("Parent V5 freeze changed during V5.1 build")
    review = _review_payload(tables, freeze, parent_hash)
    return Phase2BResult(tables=tables, freeze=freeze, review=review, report=_render_report(review))


def publish_phase2b(result: Phase2BResult, root: Path) -> None:
    root = Path(root).resolve()
    analysis_dir = root / "reports/analysis_runs"
    analysis_dir.mkdir(parents=True, exist_ok=True)
    parent_path = analysis_dir / "gbdt_v5_hypothesis_freeze.json"
    parent_before = parent_path.read_bytes()
    for filename, table in result.tables.items():
        _write_table(analysis_dir / filename, table)
    expected_sources = result.freeze["source_evidence_sha256"]
    for filename, digest in expected_sources.items():
        actual_digest = sha256((analysis_dir / filename).read_bytes()).hexdigest()
        if actual_digest != digest:
            raise RuntimeError(f"Published V5.1 source hash changed for {filename}")
    validate_v51_freeze(result.freeze)
    write_strict_json(analysis_dir / "gbdt_v51_hypothesis_freeze.json", result.freeze)
    write_strict_json(analysis_dir / "gbdt_v51_phase2b_review.json", result.review)
    (root / "reports/gbdt_v51_phase2b_report_ko.md").write_text(result.report, encoding="utf-8")
    if parent_path.read_bytes() != parent_before:
        raise RuntimeError("Parent V5 freeze changed during V5.1 publish")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run GBDT V5.1 Phase 2B aggregate diagnostics")
    parser.add_argument("--workspace", type=Path, default=Path(__file__).resolve().parent)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = build_phase2b(args.workspace)
    publish_phase2b(result, args.workspace)
    print(
        json.dumps(
            {
                "status": "complete",
                "phase3_authorized_slots": result.freeze["phase3_authorized_slots"],
                "gate_counts": result.review["gate_counts"],
                "artifact_rows": {name: len(table) for name, table in result.tables.items()},
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
