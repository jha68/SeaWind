from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from compose_gbdt_submission_v4 import blend_oof_target, blend_submission_target, compose_oof_target
from meta_validate_gbdt_v4 import CandidateArtifact, MetaValidationResult, run_meta_validation
from selection_gbdt_v4 import robust_score
from validation_gbdt_v3 import TARGET_COLS, official_group_metrics


OPEN_DIR = Path("open")
REPORT_DIR = Path("reports")
META_DIR = REPORT_DIR / "meta_validation"
PARENT_RUN_ID = "gbdt_weighted_ensemble_v3"
PARENT_OOF_PATH = REPORT_DIR / "artifacts" / PARENT_RUN_ID / "oof_predictions.csv"
PARENT_SUBMIT_PATH = OPEN_DIR / f"{PARENT_RUN_ID}_submit.csv"


@dataclass(frozen=True)
class InformationRunSpec:
    run_id: str
    target: str
    source_weights: Mapping[str, float]
    question: str
    changed_factor: str


INFORMATION_RUNS = (
    InformationRunSpec(
        "gbdt_v4_info_g1_basic_restore",
        "kpx_group_1",
        {
            "cat_spatial_mae_genw_a225_v3": 0.70,
            "xgb_group3_target_composed_v3": 0.10,
            "lgb_spatial_l1_mixed_a225_b025_v3": 0.20,
        },
        "G1 CatBoost hardened를 basic으로 복원할 때 ensemble 기여가 개선되는가?",
        "catboost_backbone",
    ),
    InformationRunSpec(
        "gbdt_v4_info_g2_no_lgb_mixed",
        "kpx_group_2",
        {"cat_group3_target_composed_v3": 0.50, "xgb_group3_target_composed_v3": 0.50},
        "G2 LGB Mixed를 제거해도 성능이 유지되는가?",
        "family_presence",
    ),
    InformationRunSpec(
        "gbdt_v4_info_g2_lgb_mixed_only",
        "kpx_group_2",
        {"lgb_spatial_l1_mixed_a225_b025_v3": 1.00},
        "G2 LGB Mixed 단독 성능과 family interaction은 어떠한가?",
        "family_presence",
    ),
    InformationRunSpec(
        "gbdt_v4_info_g2_lgb_b050_component",
        "kpx_group_2",
        {
            "cat_group3_target_composed_v3": 0.25,
            "xgb_group3_target_composed_v3": 0.25,
            "lgb_spatial_l1_mixed_a225_b050_v3": 0.50,
        },
        "G2 LGB Mixed beta를 B0.25에서 B0.50으로 완화해야 하는가?",
        "lgb_beta",
    ),
    InformationRunSpec(
        "gbdt_v4_info_g3_no_lgb_mixed",
        "kpx_group_3",
        {
            "cat_group3_target_composed_v3": 12.0 / 19.0,
            "xgb_group3_target_composed_v3": 7.0 / 19.0,
        },
        "G3 LGB Mixed 5%를 제거해야 하는가?",
        "family_presence",
    ),
    InformationRunSpec(
        "gbdt_v4_info_g3_cat_a275_only",
        "kpx_group_3",
        {"cat_group3_target_composed_v3": 1.00},
        "G3 XGB diversity 없이 Cat A2.75만 사용하는 편이 나은가?",
        "family_presence",
    ),
    InformationRunSpec(
        "gbdt_v4_info_g3_xgb_a225_component",
        "kpx_group_3",
        {
            "cat_group3_target_composed_v3": 0.60,
            "xgb_spatial_abs_genw_a225_v3": 0.35,
            "lgb_spatial_l1_mixed_a225_b025_v3": 0.05,
        },
        "G3 XGB A2.75 대신 global A2.25 component가 더 안정적인가?",
        "xgb_alpha",
    ),
)


ALPHA_DECISIONS: dict[str, tuple[str, tuple[str, ...], str]] = {
    "cat_g1_alpha_selection": (
        "kpx_group_1",
        (
            "cat_spatial_mae_genw_a150_v3",
            "cat_spatial_mae_genw_a185_v3",
            "cat_spatial_mae_genw_a225_v3",
        ),
        "cat_spatial_mae_genw_a225_v3",
    ),
    "cat_g2_alpha_selection": (
        "kpx_group_2",
        (
            "cat_spatial_mae_genw_a150_v3",
            "cat_spatial_mae_genw_a185_v3",
            "cat_spatial_mae_genw_a225_v3",
        ),
        "cat_spatial_mae_genw_a225_v3",
    ),
    "xgb_g2_alpha_selection": (
        "kpx_group_2",
        (
            "xgb_spatial_abs_genw_a150_v3",
            "xgb_spatial_abs_genw_a185_v3",
            "xgb_spatial_abs_genw_a225_v3",
        ),
        "xgb_spatial_abs_genw_a225_v3",
    ),
    "cat_g3_existing_alpha_selection": (
        "kpx_group_3",
        (
            "cat_g3_genw_a175_v3",
            "cat_spatial_mae_genw_a225_v3",
            "cat_g3_genw_a275_v3",
        ),
        "cat_g3_genw_a275_v3",
    ),
    "xgb_g3_existing_alpha_selection": (
        "kpx_group_3",
        (
            "xgb_g3_genw_a175_v3",
            "xgb_spatial_abs_genw_a225_v3",
            "xgb_g3_genw_a275_v3",
        ),
        "xgb_g3_genw_a275_v3",
    ),
}


def core_gate_decision(
    meta_summary: Mapping[str, Any],
    *,
    full_target_balanced_robust_delta: float,
    f3_delta: float,
    test_target_total_movement: float,
) -> tuple[str, list[str]]:
    checks = {
        "meta_target_balanced_robust_delta": float(meta_summary["meta_target_balanced_robust_delta"]) >= 0.0003,
        "positive_heldout_temporal_folds": int(meta_summary["positive_heldout_temporal_folds"]) >= 2,
        "worst_target_meta_robust_delta": float(meta_summary["worst_target_meta_robust_delta"]) >= -0.0010,
        "full_target_balanced_robust_delta": full_target_balanced_robust_delta >= -0.0005,
        "f3_delta": f3_delta >= -0.0015,
        "test_target_total_movement": test_target_total_movement <= 0.05,
    }
    reasons = [name for name, passed in checks.items() if not passed]
    return ("PASS" if not reasons else "FAIL"), reasons


def _read_oof(run_id: str) -> pd.DataFrame:
    path = OPEN_DIR / f"{run_id}_models" / "oof_predictions.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing OOF artifact: {path}")
    return pd.read_csv(path, encoding="utf-8-sig")


def _read_submit(run_id: str) -> pd.DataFrame:
    path = OPEN_DIR / f"{run_id}_submit.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing submission artifact: {path}")
    return pd.read_csv(path, encoding="utf-8-sig")


def _target_frame(frame: pd.DataFrame, target: str) -> pd.DataFrame:
    return frame.loc[frame["target"].astype(str).eq(target)].copy().reset_index(drop=True)


def _target_fold_scores(frame: pd.DataFrame, target: str) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for fold_id, part in _target_frame(frame, target).groupby("fold_id", sort=True):
        metrics = official_group_metrics(
            target,
            part["actual"].to_numpy(dtype=float),
            part["prediction"].to_numpy(dtype=float),
        )
        rows.append({"target": target, "fold_id": str(fold_id), **metrics})
    return pd.DataFrame(rows)


def _write_meta_result(decision_id: str, result: MetaValidationResult) -> None:
    META_DIR.mkdir(parents=True, exist_ok=True)
    result.selection_trace.to_csv(META_DIR / f"{decision_id}_selection_trace.csv", index=False, encoding="utf-8-sig")
    result.heldout_metrics.to_csv(META_DIR / f"{decision_id}_heldout_metrics.csv", index=False, encoding="utf-8-sig")
    (META_DIR / f"{decision_id}_summary.json").write_text(
        json.dumps(dict(result.summary), ensure_ascii=False, indent=2), encoding="utf-8"
    )


def _config_hash(payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def build_information_run(
    spec: InformationRunSpec,
    parent_oof: pd.DataFrame,
    parent_submit: pd.DataFrame,
) -> dict[str, Any]:
    source_oof = {run_id: _read_oof(run_id) for run_id in spec.source_weights}
    source_submit = {run_id: _read_submit(run_id) for run_id in spec.source_weights}
    blended_target_oof = blend_oof_target(source_oof, dict(spec.source_weights), spec.target)
    candidate_oof = compose_oof_target(parent_oof, blended_target_oof, spec.target)
    candidate_submit = parent_submit.copy()
    candidate_submit[spec.target] = blend_submission_target(source_submit, dict(spec.source_weights), spec.target)

    output_model_dir = OPEN_DIR / f"{spec.run_id}_models"
    output_model_dir.mkdir(parents=True, exist_ok=True)
    output_oof_path = output_model_dir / "oof_predictions.csv"
    output_submit_path = OPEN_DIR / f"{spec.run_id}_submit.csv"
    candidate_oof.to_csv(output_oof_path, index=False, encoding="utf-8-sig")
    candidate_submit.to_csv(output_submit_path, index=False, encoding="utf-8-sig")

    parent_target = _target_frame(parent_oof, spec.target)
    candidate_target = _target_frame(candidate_oof, spec.target)
    anchor = CandidateArtifact(PARENT_RUN_ID, parent_target, {"family": "ensemble"})
    candidate = CandidateArtifact(spec.run_id, candidate_target, {"family": "ensemble"})
    meta = run_meta_validation("target_source_selection", [anchor, candidate], anchor)
    _write_meta_result(spec.run_id, meta)

    parent_folds = _target_fold_scores(parent_oof, spec.target)
    candidate_folds = _target_fold_scores(candidate_oof, spec.target)
    merged = parent_folds[["fold_id", "official_score"]].merge(
        candidate_folds[["fold_id", "official_score"]], on="fold_id", suffixes=("_parent", "_candidate")
    )
    merged["delta"] = merged["official_score_candidate"] - merged["official_score_parent"]
    parent_robust = robust_score(parent_folds["official_score"])
    candidate_robust = robust_score(candidate_folds["official_score"])
    f3_delta = float(merged.loc[merged["fold_id"].str.endswith("F3"), "delta"].iloc[0])
    movement = abs(
        float(candidate_submit[spec.target].sum()) / float(parent_submit[spec.target].sum()) - 1.0
    )
    gate, reasons = core_gate_decision(
        meta.summary,
        full_target_balanced_robust_delta=candidate_robust - parent_robust,
        f3_delta=f3_delta,
        test_target_total_movement=movement,
    )
    config = {
        "run_id": spec.run_id,
        "parent_run_id": PARENT_RUN_ID,
        "target": spec.target,
        "source_weights": dict(spec.source_weights),
        "question": spec.question,
        "changed_factor": spec.changed_factor,
    }
    config["config_sha256"] = _config_hash(config)
    (output_model_dir / "candidate_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return {
        **asdict(spec),
        "parent_target_robust": parent_robust,
        "candidate_target_robust": candidate_robust,
        "full_target_balanced_robust_delta": candidate_robust - parent_robust,
        "mean_fold_delta": float(merged["delta"].mean()),
        "f3_delta": f3_delta,
        "test_target_total_movement": movement,
        **dict(meta.summary),
        "selection_frequency": meta.selection_trace["selected_candidate"].value_counts().to_dict(),
        "core_gate": gate,
        "gate_failure_reasons": reasons,
        "submission_path": str(output_submit_path),
        "oof_path": str(output_oof_path),
    }


def evaluate_alpha_decision(
    decision_id: str,
    target: str,
    run_ids: tuple[str, ...],
    anchor_run_id: str,
) -> dict[str, Any]:
    artifacts = [
        CandidateArtifact(
            run_id,
            _target_frame(_read_oof(run_id), target),
            {"family": run_id.split("_", 1)[0]},
        )
        for run_id in run_ids
    ]
    anchor = next(item for item in artifacts if item.candidate_id == anchor_run_id)
    result = run_meta_validation("alpha_selection", artifacts, anchor)
    _write_meta_result(decision_id, result)
    return {
        "decision_id": decision_id,
        "target": target,
        "anchor_run_id": anchor_run_id,
        **dict(result.summary),
        "selection_frequency": result.selection_trace["selected_candidate"].value_counts().to_dict(),
        "selected_by_split": dict(
            zip(result.selection_trace["heldout_slot"], result.selection_trace["selected_candidate"], strict=True)
        ),
    }


def _report(info_rows: list[dict[str, Any]], alpha_rows: list[dict[str, Any]]) -> str:
    lines = [
        "# GBDT V4 Phase 2 기존 artifact 분해 보고서",
        "",
        "## Target/component 정보 run",
        "",
        "| run | target | full robust Δ | meta robust Δ | F3 Δ | test movement | gate |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for row in info_rows:
        lines.append(
            f"| {row['run_id']} | {row['target']} | {row['full_target_balanced_robust_delta']:+.6f} | "
            f"{row['meta_target_balanced_robust_delta']:+.6f} | {row['f3_delta']:+.6f} | "
            f"{row['test_target_total_movement']:.2%} | {row['core_gate']} |"
        )
    lines.extend(
        [
            "",
            "## Alpha LOFO 선택",
            "",
            "| decision | target | meta robust Δ | positive folds | split별 선택 |",
            "|---|---|---:|---:|---|",
        ]
    )
    for row in alpha_rows:
        lines.append(
            f"| {row['decision_id']} | {row['target']} | {row['meta_target_balanced_robust_delta']:+.6f} | "
            f"{row['positive_heldout_temporal_folds']} | {row['selected_by_split']} |"
        )
    lines.extend(
        [
            "",
            "## 해석 원칙",
            "",
            "- 이 결과는 frozen OOF를 다시 사용하는 selection-bias guard이며 완전 독립 holdout이 아닙니다.",
            "- 실제 제출은 Phase 4에서 한 target·한 factor confirmatory run만 선택합니다.",
            "- Phase 3 신규 학습은 이 결과와 사전 고정 catalog가 허용하는 축만 엽니다.",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    parent_oof = pd.read_csv(PARENT_OOF_PATH, encoding="utf-8-sig")
    parent_submit = pd.read_csv(PARENT_SUBMIT_PATH, encoding="utf-8-sig")
    info_rows = [build_information_run(spec, parent_oof, parent_submit) for spec in INFORMATION_RUNS]
    alpha_rows = [
        evaluate_alpha_decision(decision_id, target, run_ids, anchor)
        for decision_id, (target, run_ids, anchor) in ALPHA_DECISIONS.items()
    ]
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(info_rows).to_csv(
        REPORT_DIR / "gbdt_v4_phase2_component_metrics.csv", index=False, encoding="utf-8-sig"
    )
    (REPORT_DIR / "gbdt_v4_phase2_alpha_decisions.json").write_text(
        json.dumps(alpha_rows, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (REPORT_DIR / "gbdt_v4_phase2_report_ko.md").write_text(
        _report(info_rows, alpha_rows), encoding="utf-8"
    )
    analysis_dir = REPORT_DIR / "analysis_runs"
    analysis_dir.mkdir(parents=True, exist_ok=True)
    (analysis_dir / "gbdt_v4_candidate_diagnostics.json").write_text(
        json.dumps(
            {
                "run_id": "gbdt_v4_candidate_diagnostics",
                "run_type": "analysis",
                "analysis_type": "gbdt_v4_candidate_diagnostics",
                "information_runs": info_rows,
                "alpha_decisions": alpha_rows,
                "report_path": "reports/gbdt_v4_phase2_report_ko.md",
                "report_ko_path": "reports/gbdt_v4_phase2_report_ko.md",
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(json.dumps({"information_runs": len(info_rows), "alpha_decisions": len(alpha_rows)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
