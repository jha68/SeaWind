from __future__ import annotations

import argparse
import json
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from evaluate_gbdt_external_candidates_v6 import (
    _diversity_diagnostics,
    _hard_cohort_deltas,
    _read_oof,
    _read_submit,
    _volume_shift,
    component_delta,
    fixed_slot_predictions,
)
from features_gbdt_v2 import TARGET_COLS
from train_gbdt_external_family_v6 import (
    TARGET,
    Phase3FamilyCandidate,
    load_phase3a_catalog,
)


def family_slot_predictions(
    ensemble_oof: pd.DataFrame,
    family_anchor_oof: pd.DataFrame,
    candidate_oof: pd.DataFrame,
    *,
    slot_weight: float,
) -> pd.DataFrame:
    if not 0.0 < slot_weight <= 1.0:
        raise ValueError("Family slot weight must be in (0, 1]")
    return fixed_slot_predictions(
        ensemble_oof,
        family_anchor_oof,
        candidate_oof,
        {TARGET: float(slot_weight)},
    )


def classify_family_transfer(row: Mapping[str, Any]) -> str:
    matched_positive = (
        float(row["matched_f2_official_score_delta"]) > 0.0
        and float(row["matched_f3_official_score_delta"]) > 0.0
    )
    material = (
        float(row["matched_f3_official_score_delta"]) >= 0.0003
        or float(row["matched_f3_ficr_delta"]) >= 0.0006
    )
    base_guards = (
        float(row["full_f3_official_score_delta"]) > 0.0
        and abs(float(row["volume_shift"])) <= 0.10
    )
    if not (matched_positive and material and base_guards):
        return "STOP_DIRECT_MODEL_ROUTE"
    direct_guards = (
        float(row["f3_fixed_slot_score_delta"]) > 0.0
        and float(row["worst_hard_cohort_delta"]) >= -0.0020
    )
    if direct_guards:
        return "FAMILY_TRANSFER_CONFIRMED"
    return "CONDITIONAL_ONLY"


def _fold_token(series: pd.Series) -> pd.Series:
    return series.astype(str).str.extract(r"(F[123])$")[0]


def _untouched_text_parity(
    candidate_path: Path,
    anchor_path: Path,
) -> bool:
    candidate = pd.read_csv(
        candidate_path,
        dtype=str,
        keep_default_na=False,
        encoding="utf-8-sig",
    )
    anchor = pd.read_csv(
        anchor_path,
        dtype=str,
        keep_default_na=False,
        encoding="utf-8-sig",
    )
    if not candidate.loc[:, ["forecast_id", "forecast_kst_dtm"]].equals(
        anchor.loc[:, ["forecast_id", "forecast_kst_dtm"]]
    ):
        return False
    return all(
        candidate[target].equals(anchor[target])
        for target in TARGET_COLS
        if target != TARGET
    )


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )


def _control_by_family(
    candidates: tuple[Phase3FamilyCandidate, ...],
) -> dict[str, Phase3FamilyCandidate]:
    controls = {
        candidate.family: candidate
        for candidate in candidates
        if candidate.training_mode == "matched_control"
    }
    if set(controls) != {"catboost", "xgboost"}:
        raise ValueError("Phase 3A requires one matched control per family")
    return controls


def evaluate_phase3a(root: Path) -> dict[str, Any]:
    root = root.resolve()
    catalog_path = root / "configs/gbdt_v6_phase3a_execution_catalog.json"
    candidates = load_phase3a_catalog(
        catalog_path,
        root / "reports/analysis_runs/gbdt_v6_external_source_audit.csv",
    )
    primary = tuple(
        candidate for candidate in candidates if candidate.training_mode == "full"
    )
    controls = _control_by_family(candidates)
    ensemble_oof = _read_oof(root, "gbdt_weighted_ensemble_v3")
    ensemble_g3 = ensemble_oof.loc[ensemble_oof["target"].eq(TARGET)].copy()
    atomic_rows: list[pd.DataFrame] = []
    matched_rows: list[pd.DataFrame] = []
    fixed_rows: list[pd.DataFrame] = []
    decisions: list[dict[str, Any]] = []

    for candidate in primary:
        candidate_oof = _read_oof(root, candidate.run_id)
        anchor_oof = _read_oof(root, candidate.anchor_run_id)
        component = component_delta(candidate_oof, anchor_oof)
        component["fold_id"] = _fold_token(component["fold_id"])
        component.insert(0, "candidate", candidate.run_id)
        component.insert(1, "family", candidate.family)
        component.insert(2, "block_id", candidate.block_id)
        atomic_rows.append(component)

        matched_id = f"{candidate.run_id}__matched"
        control = controls[candidate.family]
        matched = component_delta(
            _read_oof(root, matched_id), _read_oof(root, control.run_id)
        )
        matched["fold_id"] = _fold_token(matched["fold_id"])
        matched.insert(0, "candidate", candidate.run_id)
        matched.insert(1, "matched_run_id", matched_id)
        matched.insert(2, "control_run_id", control.run_id)
        matched.insert(3, "family", candidate.family)
        matched.insert(4, "block_id", candidate.block_id)
        matched_rows.append(matched)

        replaced = family_slot_predictions(
            ensemble_oof,
            anchor_oof,
            candidate_oof,
            slot_weight=candidate.slot_weight,
        )
        fixed = component_delta(
            replaced.loc[replaced["target"].eq(TARGET)], ensemble_g3
        )
        fixed["fold_id"] = _fold_token(fixed["fold_id"])
        fixed.insert(0, "candidate", candidate.run_id)
        fixed.insert(1, "family", candidate.family)
        fixed.insert(2, "block_id", candidate.block_id)
        fixed.insert(3, "slot_weight", candidate.slot_weight)
        fixed_rows.append(fixed)

        component_indexed = component.set_index("fold_id")
        matched_indexed = matched.set_index("fold_id")
        fixed_indexed = fixed.set_index("fold_id")
        diversity = _diversity_diagnostics(candidate_oof, anchor_oof, TARGET)
        hard = _hard_cohort_deltas(candidate_oof, anchor_oof, TARGET)
        candidate_submit = _read_submit(root, candidate.run_id)
        anchor_submit = _read_submit(root, candidate.anchor_run_id)
        volume_shift = _volume_shift(candidate_submit, anchor_submit, TARGET)
        untouched_parity = _untouched_text_parity(
            root / "open" / f"{candidate.run_id}_submit.csv",
            root / "open" / f"{candidate.anchor_run_id}_submit.csv",
        )
        row: dict[str, Any] = {
            "candidate": candidate.run_id,
            "family": candidate.family,
            "block_id": candidate.block_id,
            "source_id": candidate.source_id,
            "anchor_run_id": candidate.anchor_run_id,
            "matched_run_id": matched_id,
            "matched_control_run_id": control.run_id,
            "slot_weight": candidate.slot_weight,
            "full_f1_official_score_delta": float(
                component_indexed.loc["F1", "official_score_delta"]
            ),
            "full_f2_official_score_delta": float(
                component_indexed.loc["F2", "official_score_delta"]
            ),
            "full_f3_official_score_delta": float(
                component_indexed.loc["F3", "official_score_delta"]
            ),
            "full_f3_ficr_delta": float(
                component_indexed.loc["F3", "ficr_delta"]
            ),
            "matched_f1_official_score_delta": float(
                matched_indexed.loc["F1", "official_score_delta"]
            ),
            "matched_f2_official_score_delta": float(
                matched_indexed.loc["F2", "official_score_delta"]
            ),
            "matched_f3_official_score_delta": float(
                matched_indexed.loc["F3", "official_score_delta"]
            ),
            "matched_f3_ficr_delta": float(
                matched_indexed.loc["F3", "ficr_delta"]
            ),
            "f3_fixed_slot_score_delta": float(
                fixed_indexed.loc["F3", "official_score_delta"]
            ),
            "f3_fixed_slot_ficr_delta": float(
                fixed_indexed.loc["F3", "ficr_delta"]
            ),
            "hard_cohort_deltas": hard,
            "worst_hard_cohort_delta": float(hard["worst"]),
            "volume_shift": float(volume_shift),
            "untouched_target_text_parity": bool(untouched_parity),
            **{key: float(value) for key, value in diversity.items()},
            "local_experiment_only": True,
            "submission_authorized": False,
        }
        if not untouched_parity:
            row["decision"] = "INTEGRITY_FAIL"
        else:
            row["decision"] = classify_family_transfer(row)
        decisions.append(row)

    atomic = pd.concat(atomic_rows, ignore_index=True)
    matched = pd.concat(matched_rows, ignore_index=True)
    fixed = pd.concat(fixed_rows, ignore_index=True)
    analysis_dir = root / "reports/analysis_runs"
    analysis_dir.mkdir(parents=True, exist_ok=True)
    atomic.to_csv(
        analysis_dir / "gbdt_v6_phase3a_family_atomic_metrics.csv",
        index=False,
        encoding="utf-8-sig",
    )
    matched.to_csv(
        analysis_dir / "gbdt_v6_phase3a_matched_sensitivity.csv",
        index=False,
        encoding="utf-8-sig",
    )
    fixed.to_csv(
        analysis_dir / "gbdt_v6_phase3a_fixed_slot_metrics.csv",
        index=False,
        encoding="utf-8-sig",
    )
    generated_at = datetime.now(timezone.utc).isoformat()
    decision_payload = {
        "version": "gbdt_v6_phase3a_decisions_v1",
        "generated_at_utc": generated_at,
        "local_experiment_only": True,
        "submission_authorized": False,
        "primary_candidate_count": len(primary),
        "family_transfer_confirmed_count": sum(
            row["decision"] == "FAMILY_TRANSFER_CONFIRMED"
            for row in decisions
        ),
        "conditional_only_count": sum(
            row["decision"] == "CONDITIONAL_ONLY" for row in decisions
        ),
        "decisions": decisions,
    }
    decision_path = root / "reports/gbdt_v6_phase3a_decisions.json"
    _write_json(decision_path, decision_payload)

    report_lines = [
        "# GBDT V6 Phase 3A Family Transfer 결과",
        "",
        f"- 생성 시각(UTC): `{generated_at}`",
        f"- 주 후보: **{len(primary)}개**",
        f"- Family transfer confirmed: **{decision_payload['family_transfer_confirmed_count']}개**",
        f"- Conditional only: **{decision_payload['conditional_only_count']}개**",
        "- Submission authorization: **BLOCKED**",
        "",
        "## 후보별 판정",
        "",
        "| Candidate | Matched F2 Δ | Matched F3 Δ | Matched F3 FiCR Δ | F3 slot Δ | Worst hard cohort Δ | Decision |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for row in decisions:
        report_lines.append(
            f"| `{row['candidate']}` | "
            f"{row['matched_f2_official_score_delta']:+.6f} | "
            f"{row['matched_f3_official_score_delta']:+.6f} | "
            f"{row['matched_f3_ficr_delta']:+.6f} | "
            f"{row['f3_fixed_slot_score_delta']:+.6f} | "
            f"{row['worst_hard_cohort_delta']:+.6f} | "
            f"{row['decision']} |"
        )
    by_id = {row["candidate"]: row for row in decisions}
    cat_det = by_id["gbdt_v6_cat_g3_ecmwf_det"]
    cat_enfo = by_id["gbdt_v6_cat_g3_ecmwf_enfo"]
    xgb_det = by_id["gbdt_v6_xgb_g3_ecmwf_det"]
    xgb_enfo = by_id["gbdt_v6_xgb_g3_ecmwf_enfo"]
    report_lines.extend(
        [
            "",
            "## 핵심 인사이트",
            "",
            "1. ECMWF feature-only 신호는 family를 넘어 재현됐다. 네 후보 모두 matched-control 대비 F2/F3 total delta가 양수였고, 특히 ENFO F3는 "
            f"CatBoost {cat_enfo['matched_f3_official_score_delta']:+.6f}, XGBoost {xgb_enfo['matched_f3_official_score_delta']:+.6f}였다.",
            "2. CatBoost는 가용기간 밖 결측 regime과 test distribution에 민감했다. matched에서는 좋아졌지만 full F3가 deterministic "
            f"{cat_det['full_f3_official_score_delta']:+.6f}, ENFO {cat_enfo['full_f3_official_score_delta']:+.6f}로 모두 악화했고 test volume도 약 -7% 이동했다. Cat direct route는 닫는다.",
            "3. XGBoost는 full standalone까지 살아남았다. deterministic/ENFO F3는 각각 "
            f"{xgb_det['full_f3_official_score_delta']:+.6f}/{xgb_enfo['full_f3_official_score_delta']:+.6f}였지만, 같은 slot 교체는 "
            f"{xgb_det['f3_fixed_slot_score_delta']:+.6f}/{xgb_enfo['f3_fixed_slot_score_delta']:+.6f}로 음수였다.",
            "4. XGB ENFO는 slot delta가 사실상 중립에 가깝지만 G3 2023-11/2024-01 hard-cohort guard가 실패했다. 따라서 전역 교체가 아니라 외부 regime detector로 발화 구간을 제한해야 한다.",
            "",
            "## 다음 단계",
            "",
            "- Phase 4 primary: `xgb_g3_ecmwf_enfo`를 이용한 paired external-regime detector와 capped conditional blend.",
            "- Phase 4 secondary: `xgb_g3_ecmwf_det` detector. ENFO와 별도 가설로 유지하고 조합은 아직 열지 않는다.",
            "- CatBoost external direct-model branch와 모든 fixed global slot replacement는 종료한다.",
            "- Phase 4에서도 provenance gate는 계속 BLOCKED이며 제출 파일을 만들지 않는다.",
        ]
    )
    report_lines.extend(
        [
            "",
            "## 해석 계약",
            "",
            "- matched delta는 같은 family·같은 ECMWF 가용 training row control 대비 feature-only evidence다.",
            "- fixed-slot delta는 V3 ensemble에서 기존 family G3 slot을 같은 weight로 교체한 결과다.",
            "- 모든 후보는 provenance gate가 해제되기 전까지 local-only이며 제출할 수 없다.",
            "",
        ]
    )
    report_text = "\n".join(report_lines)
    report_path = root / "reports/gbdt_v6_phase3a_report_ko.md"
    report_path.write_text(report_text, encoding="utf-8")
    _write_json(
        analysis_dir / "gbdt_v6_phase3a_review.json",
        {
            "run_id": "gbdt_v6_phase3a_review",
            "run_name": "GBDT V6 Phase 3A Family Transfer",
            "run_type": "analysis",
            "analysis_type": "gbdt_v6_phase3a_review",
            "created_at_utc": generated_at,
            "status": (
                "FAMILY_TRANSFER_AVAILABLE"
                if decision_payload["family_transfer_confirmed_count"]
                else "NO_DIRECT_FAMILY_TRANSFER"
            ),
            "summary": {
                "primary_candidate_count": len(primary),
                "family_transfer_confirmed_count": decision_payload[
                    "family_transfer_confirmed_count"
                ],
                "conditional_only_count": decision_payload[
                    "conditional_only_count"
                ],
                "submission_authorized": False,
            },
            "artifacts": {
                "report_path": str(report_path.relative_to(root)),
                "decision_path": str(decision_path.relative_to(root)),
                "atomic_metrics_path": "reports/analysis_runs/gbdt_v6_phase3a_family_atomic_metrics.csv",
                "matched_metrics_path": "reports/analysis_runs/gbdt_v6_phase3a_matched_sensitivity.csv",
                "fixed_slot_metrics_path": "reports/analysis_runs/gbdt_v6_phase3a_fixed_slot_metrics.csv",
            },
            "report_path": str(report_path.relative_to(root)),
            "report_markdown_ko": report_text,
        },
    )
    return decision_payload


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate GBDT V6 Phase 3A family transfer"
    )
    parser.add_argument("--root", default=".")
    args = parser.parse_args()
    result = evaluate_phase3a(Path(args.root))
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
