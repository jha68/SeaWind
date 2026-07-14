from __future__ import annotations

import json
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from compose_gbdt_submission_v4 import (
    blend_oof_target,
    blend_submission_target,
    compose_oof_target,
)
from analyze_gbdt_v4_phase2 import core_gate_decision
from meta_validate_gbdt_v4 import CandidateArtifact, MetaValidationResult, run_meta_validation
from record_gbdt_submission_v4 import (
    append_submission_record,
    file_sha256,
    refresh_pending_submission_hash,
    write_registry,
)
from selection_gbdt_v4 import robust_score
from validation_gbdt_v3 import CAPACITY_KWH, TARGET_COLS, official_group_metrics, oof_key_fingerprint


PARENT_RUN_ID = "gbdt_weighted_ensemble_v3"
PARENT_ACTUAL_TOTAL_SCORE = 0.6291529638
OPEN_DIR = Path("open")
REPORT_DIR = Path("reports")
META_DIR = REPORT_DIR / "meta_validation"
REGISTRY_CSV_PATH = REPORT_DIR / "submissions" / "gbdt_v4_submission_registry.csv"
REGISTRY_JSON_PATH = REPORT_DIR / "submissions" / "gbdt_v4_submission_registry.json"
PARENT_OOF_PATH = REPORT_DIR / "artifacts" / PARENT_RUN_ID / "oof_predictions.csv"
PARENT_SUBMIT_PATH = OPEN_DIR / f"{PARENT_RUN_ID}_submit.csv"

PARENT_SOURCE_WEIGHTS: dict[str, dict[str, float]] = {
    "kpx_group_1": {
        "cat_group3_target_composed_v3": 0.70,
        "xgb_group3_target_composed_v3": 0.10,
        "lgb_spatial_l1_mixed_a225_b025_v3": 0.20,
    },
    "kpx_group_2": {
        "cat_group3_target_composed_v3": 0.25,
        "xgb_group3_target_composed_v3": 0.25,
        "lgb_spatial_l1_mixed_a225_b025_v3": 0.50,
    },
    "kpx_group_3": {
        "cat_group3_target_composed_v3": 0.60,
        "xgb_group3_target_composed_v3": 0.35,
        "lgb_spatial_l1_mixed_a225_b025_v3": 0.05,
    },
}

SOURCE_FAMILIES = {
    "cat_group3_target_composed_v3": "catboost",
    "cat_spatial_mae_genw_a185_v3": "catboost",
    "xgb_group3_target_composed_v3": "xgboost",
    "xgb_g3_a250_v4": "xgboost",
    "lgb_spatial_l1_mixed_a225_b025_v3": "lightgbm",
    "lgb_spatial_l1_mixed_a225_b010_v4": "lightgbm",
}


@dataclass(frozen=True)
class ConfirmatoryRunSpec:
    run_id: str
    hypothesis_id: str
    target: str
    changed_factor: str
    contrast_run_id: str
    source_weights: Mapping[str, float]
    information_role: str
    question: str
    possible_outcomes: tuple[str, str, str]
    decision_unlocked: str
    next_if_positive: str
    next_if_neutral: str
    next_if_negative: str


CONFIRMATORY_RUNS = (
    ConfirmatoryRunSpec(
        run_id="gbdt_v4_confirm_g3_xgb_a250",
        hypothesis_id="v4_h_g3_xgb_alpha_250",
        target="kpx_group_3",
        changed_factor="xgb_alpha",
        contrast_run_id="xgb_g3_a250_v4",
        source_weights={
            "cat_group3_target_composed_v3": 0.60,
            "xgb_g3_a250_v4": 0.35,
            "lgb_spatial_l1_mixed_a225_b025_v3": 0.05,
        },
        information_role="confirmatory",
        question="G3 XGB alpha를 2.75에서 2.50으로 낮춘 이득이 V3 ensemble 안에서도 유지되는가?",
        possible_outcomes=("positive: A2.50 채택", "neutral: A2.75 유지", "negative: XGB alpha 축 종료"),
        decision_unlocked="G3 XGB source와 alpha bracket을 확정하고 A3.00 후보를 제거",
        next_if_positive="G3 XGB A2.50을 source anchor로 승격",
        next_if_neutral="G3 XGB A2.75 유지, alpha refinement 종료",
        next_if_negative="G3 XGB A2.75 유지, A2.50/A3.00 폐기",
    ),
    ConfirmatoryRunSpec(
        run_id="gbdt_v4_confirm_g2_cat_a185",
        hypothesis_id="v4_h_g2_cat_alpha_185",
        target="kpx_group_2",
        changed_factor="catboost_alpha",
        contrast_run_id="cat_spatial_mae_genw_a185_v3",
        source_weights={
            "cat_spatial_mae_genw_a185_v3": 0.25,
            "xgb_group3_target_composed_v3": 0.25,
            "lgb_spatial_l1_mixed_a225_b025_v3": 0.50,
        },
        information_role="confirmatory",
        question="G2 CatBoost alpha A1.85의 LOFO 이득이 V3 ensemble의 25% component에서도 유지되는가?",
        possible_outcomes=("positive: A1.85 채택", "neutral: A2.25 유지", "negative: G2 alpha 축 종료"),
        decision_unlocked="G2 CatBoost alpha source를 확정하고 추가 fine alpha 후보를 제거",
        next_if_positive="G2 CatBoost A1.85를 source anchor로 승격",
        next_if_neutral="G2 CatBoost A2.25 유지, alpha refinement 종료",
        next_if_negative="G2 CatBoost A2.25 유지, A1.85 폐기",
    ),
    ConfirmatoryRunSpec(
        run_id="gbdt_v4_confirm_g1_lgb_b010",
        hypothesis_id="v4_h_g1_lgb_beta_010",
        target="kpx_group_1",
        changed_factor="lightgbm_beta",
        contrast_run_id="lgb_spatial_l1_mixed_a225_b010_v4",
        source_weights={
            "cat_group3_target_composed_v3": 0.70,
            "xgb_group3_target_composed_v3": 0.10,
            "lgb_spatial_l1_mixed_a225_b010_v4": 0.20,
        },
        information_role="confirmatory",
        question="LGB Mixed beta B0.10의 G1 이득이 V3 ensemble의 20% component에서도 유지되는가?",
        possible_outcomes=("positive: B0.10 채택", "neutral: B0.25 유지", "negative: beta 축 종료"),
        decision_unlocked="G1 LGB Mixed beta source를 확정하고 B0.25/B0.10 중 하나를 제거",
        next_if_positive="G1 LGB Mixed B0.10을 source anchor로 승격",
        next_if_neutral="G1 LGB Mixed B0.25 유지, beta refinement 종료",
        next_if_negative="G1 LGB Mixed B0.25 유지, B0.10 폐기",
    ),
)


def validate_one_factor_replacement(
    parent_weights: Mapping[str, float],
    candidate_weights: Mapping[str, float],
    families: Mapping[str, str],
) -> tuple[str, str]:
    parent = {str(name): float(weight) for name, weight in parent_weights.items() if float(weight) > 0.0}
    candidate = {str(name): float(weight) for name, weight in candidate_weights.items() if float(weight) > 0.0}
    if not np.isclose(sum(parent.values()), 1.0) or not np.isclose(sum(candidate.values()), 1.0):
        raise ValueError("Parent and candidate weights must each sum to one")
    removed = sorted(set(parent) - set(candidate))
    added = sorted(set(candidate) - set(parent))
    if len(removed) != 1 or len(added) != 1:
        raise ValueError("Confirmatory run must replace exactly one source")
    unchanged = set(parent) & set(candidate)
    if any(not np.isclose(parent[name], candidate[name]) for name in unchanged):
        raise ValueError("Source replacement must preserve all other weights and use the same weight")
    old, new = removed[0], added[0]
    if not np.isclose(parent[old], candidate[new]):
        raise ValueError("Source replacement must use the same weight")
    if families.get(old) != families.get(new):
        raise ValueError("Source replacement must stay within one model family")
    return old, new


def submit_ready_decision(
    *,
    core_gate: str,
    parent_hash: str,
    candidate_hash: str,
    decisions_unlocked: int,
) -> tuple[str, list[str]]:
    checks = {
        "core_gate": core_gate == "PASS",
        "submission_hash": bool(parent_hash) and bool(candidate_hash) and parent_hash != candidate_hash,
        "decision_value": int(decisions_unlocked) >= 1,
    }
    reasons = [name for name, passed in checks.items() if not passed]
    return ("READY" if not reasons else "HOLD"), reasons


def error_class_migration(frame: pd.DataFrame, *, capacity: float) -> dict[str, int]:
    required = {"actual", "parent_prediction", "candidate_prediction"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Error migration frame missing columns: {sorted(missing)}")
    values = frame.loc[:, sorted(required)].apply(pd.to_numeric, errors="coerce")
    if capacity <= 0 or not np.isfinite(values.to_numpy(dtype=float)).all():
        raise ValueError("Error migration requires positive capacity and finite values")
    actual = values["actual"].to_numpy(dtype=float)
    official = actual >= 0.10 * float(capacity)
    parent_error = np.abs(values["parent_prediction"].to_numpy(dtype=float) - actual) / float(capacity)
    candidate_error = np.abs(values["candidate_prediction"].to_numpy(dtype=float) - actual) / float(capacity)
    parent_6, candidate_6 = parent_error <= 0.06, candidate_error <= 0.06
    parent_8, candidate_8 = parent_error <= 0.08, candidate_error <= 0.08
    return {
        "official_rows": int(official.sum()),
        "to_within_8": int((official & ~parent_8 & candidate_8).sum()),
        "to_within_6": int((official & ~parent_6 & candidate_6).sum()),
        "away_from_within_8": int((official & parent_8 & ~candidate_8).sum()),
        "away_from_within_6": int((official & parent_6 & ~candidate_6).sum()),
    }


def build_pending_registry_record(spec: ConfirmatoryRunSpec, submission_sha256: str) -> dict[str, Any]:
    if spec.target not in TARGET_COLS:
        raise ValueError(f"Unknown target: {spec.target}")
    return {
        "submission_id": "pending",
        "run_id": spec.run_id,
        "hypothesis_id": spec.hypothesis_id,
        "parent_run_id": PARENT_RUN_ID,
        "contrast_run_id": spec.contrast_run_id,
        "changed_target": spec.target,
        "changed_factor": spec.changed_factor,
        "information_role": spec.information_role,
        "question": spec.question,
        "possible_outcomes": json.dumps(spec.possible_outcomes, ensure_ascii=False),
        "decision_unlocked": spec.decision_unlocked,
        "next_if_positive": spec.next_if_positive,
        "next_if_neutral": spec.next_if_neutral,
        "next_if_negative": spec.next_if_negative,
        "submission_sha256": submission_sha256,
        "actual_total_score": None,
        "actual_one_minus_nmae": None,
        "actual_ficr": None,
        "parent_actual_total_score": PARENT_ACTUAL_TOTAL_SCORE,
        "actual_total_delta": None,
        "decision": "pending_actual",
        "interpretation": "LOFO/meta 평가 후 실제 제출 대기",
    }


def compose_confirmatory_frames(
    spec: ConfirmatoryRunSpec,
    parent_oof: pd.DataFrame,
    parent_submit: pd.DataFrame,
    source_oof: Mapping[str, pd.DataFrame],
    source_submit: Mapping[str, pd.DataFrame],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if set(source_oof) != set(spec.source_weights) or set(source_submit) != set(spec.source_weights):
        raise ValueError("Confirmatory source frames must match declared source weights")
    blended_oof = blend_oof_target(dict(source_oof), dict(spec.source_weights), spec.target)
    candidate_oof = compose_oof_target(parent_oof, blended_oof, spec.target)
    candidate_submit = parent_submit.copy()
    candidate_submit[spec.target] = blend_submission_target(
        dict(source_submit), dict(spec.source_weights), spec.target
    ).to_numpy(dtype=float)
    return candidate_oof, candidate_submit


def rank_submit_queue(rows: list[Mapping[str, Any]]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame()
    frame = pd.DataFrame(rows)
    ready = frame.loc[frame["submit_readiness"].eq("READY")].copy()
    ready.sort_values(
        ["meta_target_balanced_robust_delta", "run_id"],
        ascending=[False, True],
        kind="mergesort",
        inplace=True,
    )
    ready.reset_index(drop=True, inplace=True)
    ready.insert(0, "submission_priority", np.arange(1, len(ready) + 1, dtype=int))
    return ready


def write_confirmatory_submission(
    parent_path: Path,
    candidate: pd.DataFrame,
    *,
    target: str,
    output_path: Path,
) -> pd.DataFrame:
    if target not in TARGET_COLS:
        raise ValueError(f"Unknown target: {target}")
    raw_parent = pd.read_csv(parent_path, dtype=str, encoding="utf-8-sig")
    keys = ["forecast_id", "forecast_kst_dtm"]
    if list(candidate.columns) != list(raw_parent.columns) or len(candidate) != len(raw_parent):
        raise ValueError("Confirmatory submission schema does not match parent")
    if not candidate[keys].astype(str).reset_index(drop=True).equals(raw_parent[keys].reset_index(drop=True)):
        raise ValueError("Confirmatory submission keys do not align with parent")
    values = pd.to_numeric(candidate[target], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values < 0).any() or (values > CAPACITY_KWH[target]).any():
        raise ValueError(f"Confirmatory submission {target} values violate bounds")
    raw_output = raw_parent.copy()
    raw_output[target] = values
    output_path.parent.mkdir(parents=True, exist_ok=True)
    raw_output.to_csv(output_path, index=False, encoding="utf-8-sig")
    return pd.read_csv(output_path, encoding="utf-8-sig")


def _read_oof(run_id: str) -> pd.DataFrame:
    path = OPEN_DIR / f"{run_id}_models" / "oof_predictions.csv"
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_csv(path, encoding="utf-8-sig")


def _read_submit(run_id: str) -> pd.DataFrame:
    path = OPEN_DIR / f"{run_id}_submit.csv"
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_csv(path, encoding="utf-8-sig")


def _target_frame(frame: pd.DataFrame, target: str) -> pd.DataFrame:
    return frame.loc[frame["target"].astype(str).eq(target)].copy().reset_index(drop=True)


def _target_fold_scores(frame: pd.DataFrame, target: str) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for fold_id, part in _target_frame(frame, target).groupby("fold_id", sort=True):
        rows.append(
            {
                "target": target,
                "fold_id": str(fold_id),
                **official_group_metrics(
                    target,
                    part["actual"].to_numpy(dtype=float),
                    part["prediction"].to_numpy(dtype=float),
                ),
            }
        )
    return pd.DataFrame(rows)


def _write_meta_result(run_id: str, result: MetaValidationResult) -> None:
    META_DIR.mkdir(parents=True, exist_ok=True)
    stem = META_DIR / f"{run_id}_confirmatory"
    result.selection_trace.to_csv(f"{stem}_selection_trace.csv", index=False, encoding="utf-8-sig")
    result.heldout_metrics.to_csv(f"{stem}_heldout_metrics.csv", index=False, encoding="utf-8-sig")
    Path(f"{stem}_summary.json").write_text(
        json.dumps(dict(result.summary), ensure_ascii=False, indent=2), encoding="utf-8"
    )


def _config_hash(payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _prediction_correlation(parent: pd.DataFrame, candidate: pd.DataFrame) -> float:
    if len(parent) != len(candidate):
        raise ValueError("Correlation frames do not align")
    values = np.corrcoef(
        parent["prediction"].to_numpy(dtype=float),
        candidate["prediction"].to_numpy(dtype=float),
    )
    return float(values[0, 1])


def evaluate_confirmatory_run(
    spec: ConfirmatoryRunSpec,
    parent_oof: pd.DataFrame,
    parent_submit: pd.DataFrame,
) -> dict[str, Any]:
    removed_source, added_source = validate_one_factor_replacement(
        PARENT_SOURCE_WEIGHTS[spec.target], spec.source_weights, SOURCE_FAMILIES
    )
    source_oof = {run_id: _read_oof(run_id) for run_id in spec.source_weights}
    source_submit = {run_id: _read_submit(run_id) for run_id in spec.source_weights}
    candidate_oof, candidate_submit = compose_confirmatory_frames(
        spec, parent_oof, parent_submit, source_oof, source_submit
    )

    model_dir = OPEN_DIR / f"{spec.run_id}_models"
    model_dir.mkdir(parents=True, exist_ok=True)
    oof_path = model_dir / "oof_predictions.csv"
    submit_path = OPEN_DIR / f"{spec.run_id}_submit.csv"
    candidate_oof.to_csv(oof_path, index=False, encoding="utf-8-sig")
    candidate_submit = write_confirmatory_submission(
        PARENT_SUBMIT_PATH,
        candidate_submit,
        target=spec.target,
        output_path=submit_path,
    )

    parent_target = _target_frame(parent_oof, spec.target)
    candidate_target = _target_frame(candidate_oof, spec.target)
    anchor = CandidateArtifact(PARENT_RUN_ID, parent_target, {"family": "ensemble"})
    candidate = CandidateArtifact(spec.run_id, candidate_target, {"family": "ensemble"})
    meta = run_meta_validation("target_source_selection", [anchor, candidate], anchor)
    _write_meta_result(spec.run_id, meta)

    parent_folds = _target_fold_scores(parent_oof, spec.target)
    candidate_folds = _target_fold_scores(candidate_oof, spec.target)
    fold_deltas = parent_folds[["fold_id", "official_score"]].merge(
        candidate_folds[["fold_id", "official_score"]],
        on="fold_id",
        suffixes=("_parent", "_candidate"),
    )
    fold_deltas["delta"] = fold_deltas["official_score_candidate"] - fold_deltas["official_score_parent"]
    full_delta = robust_score(candidate_folds["official_score"]) - robust_score(parent_folds["official_score"])
    f3_delta = float(fold_deltas.loc[fold_deltas["fold_id"].str.endswith("F3"), "delta"].iloc[0])
    target_movement = abs(
        float(candidate_submit[spec.target].sum()) / float(parent_submit[spec.target].sum()) - 1.0
    )
    portfolio_movement = abs(
        float(candidate_submit[TARGET_COLS].to_numpy(dtype=float).sum())
        / float(parent_submit[TARGET_COLS].to_numpy(dtype=float).sum())
        - 1.0
    )
    core_gate, core_reasons = core_gate_decision(
        meta.summary,
        full_target_balanced_robust_delta=full_delta,
        f3_delta=f3_delta,
        test_target_total_movement=target_movement,
    )
    parent_hash = file_sha256(PARENT_SUBMIT_PATH)
    candidate_hash = file_sha256(submit_path)
    readiness, readiness_reasons = submit_ready_decision(
        core_gate=core_gate,
        parent_hash=parent_hash,
        candidate_hash=candidate_hash,
        decisions_unlocked=2,
    )
    migration_frame = pd.DataFrame(
        {
            "actual": parent_target["actual"].to_numpy(dtype=float),
            "parent_prediction": parent_target["prediction"].to_numpy(dtype=float),
            "candidate_prediction": candidate_target["prediction"].to_numpy(dtype=float),
        }
    )
    migration = error_class_migration(migration_frame, capacity=CAPACITY_KWH[spec.target])
    config: dict[str, Any] = {
        "run_id": spec.run_id,
        "hypothesis_id": spec.hypothesis_id,
        "parent_run_id": PARENT_RUN_ID,
        "contrast_run_id": spec.contrast_run_id,
        "target": spec.target,
        "changed_factor": spec.changed_factor,
        "information_role": spec.information_role,
        "source_weights": dict(spec.source_weights),
        "removed_source": removed_source,
        "added_source": added_source,
        "question": spec.question,
        "possible_outcomes": list(spec.possible_outcomes),
        "decision_unlocked": spec.decision_unlocked,
        "next_if_positive": spec.next_if_positive,
        "next_if_neutral": spec.next_if_neutral,
        "next_if_negative": spec.next_if_negative,
        "oof_key_fingerprint": oof_key_fingerprint(candidate_oof),
        "parent_submission_sha256": parent_hash,
        "submission_sha256": candidate_hash,
    }
    config["config_sha256"] = _config_hash(config)
    (model_dir / "candidate_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    fold_deltas.to_csv(model_dir / "fold_deltas.csv", index=False, encoding="utf-8-sig")
    row = {
        **config,
        **dict(meta.summary),
        "parent_target_robust": robust_score(parent_folds["official_score"]),
        "candidate_target_robust": robust_score(candidate_folds["official_score"]),
        "full_target_balanced_robust_delta": full_delta,
        "mean_fold_delta": float(fold_deltas["delta"].mean()),
        "f3_delta": f3_delta,
        "fold_deltas": dict(zip(fold_deltas["fold_id"], fold_deltas["delta"], strict=True)),
        "test_target_total_movement": target_movement,
        "test_portfolio_total_movement": portfolio_movement,
        "prediction_correlation": _prediction_correlation(parent_target, candidate_target),
        "ficr_class_migration": migration,
        "core_gate": core_gate,
        "core_gate_reasons": core_reasons,
        "submit_readiness": readiness,
        "submit_readiness_reasons": readiness_reasons,
        "submission_path": str(submit_path),
        "oof_path": str(oof_path),
    }
    (model_dir / "evaluation.json").write_text(
        json.dumps(row, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return row


def _report(rows: list[dict[str, Any]], queue: pd.DataFrame) -> str:
    lines = [
        "# GBDT V4 Phase 4 Confirmatory 제출 준비 보고서",
        "",
        "| run | target | full robust Δ | meta robust Δ | positive folds | F3 Δ | target movement | core | submit |",
        "|---|---|---:|---:|---:|---:|---:|---|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row['run_id']} | {row['target']} | {row['full_target_balanced_robust_delta']:+.6f} | "
            f"{row['meta_target_balanced_robust_delta']:+.6f} | {row['positive_heldout_temporal_folds']} | "
            f"{row['f3_delta']:+.6f} | {row['test_target_total_movement']:.2%} | "
            f"{row['core_gate']} | {row['submit_readiness']} |"
        )
    lines.extend(["", "## 실제 제출 queue", ""])
    if queue.empty:
        lines.append("- 현재 submit-ready 후보가 없습니다.")
    else:
        for item in queue.to_dict(orient="records"):
            lines.append(
                f"{int(item['submission_priority'])}. `{item['run_id']}` — {item['question']}"
            )
    lines.extend(
        [
            "",
            "## 해석",
            "",
            "- Atomic 후보의 개선은 ensemble 내부 한계 기여를 보장하지 않습니다.",
            "- HOLD 후보는 실제 제출하지 않고 해당 source/alpha 축을 기본적으로 종료합니다.",
            "- READY 후보의 actual 결과가 들어오기 전에는 active ensemble weight search를 열지 않습니다.",
            "",
            "## Actual 결과 반영",
            "",
            "제출 후 `run_id`, `submission_id`, `actual_total_score`, `actual_one_minus_nmae`, `actual_ficr`를 JSON으로 저장하고 다음 명령으로 pending registry를 갱신합니다.",
            "",
            "```text",
            "uv run python record_gbdt_submission_v4.py --actual-result-json <result.json>",
            "```",
            "",
            "공식식 오차가 `1e-7`을 넘거나 이미 결과가 기록된 run이면 갱신을 거부합니다.",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    parent_oof = pd.read_csv(PARENT_OOF_PATH, encoding="utf-8-sig")
    parent_submit = pd.read_csv(PARENT_SUBMIT_PATH, encoding="utf-8-sig")
    rows = [evaluate_confirmatory_run(spec, parent_oof, parent_submit) for spec in CONFIRMATORY_RUNS]
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    serializable_rows = [
        {
            **row,
            "source_weights": json.dumps(row["source_weights"], ensure_ascii=False, sort_keys=True),
            "possible_outcomes": json.dumps(row["possible_outcomes"], ensure_ascii=False),
            "fold_deltas": json.dumps(row["fold_deltas"], ensure_ascii=False, sort_keys=True),
            "ficr_class_migration": json.dumps(row["ficr_class_migration"], ensure_ascii=False, sort_keys=True),
            "core_gate_reasons": json.dumps(row["core_gate_reasons"], ensure_ascii=False),
            "submit_readiness_reasons": json.dumps(row["submit_readiness_reasons"], ensure_ascii=False),
        }
        for row in rows
    ]
    metrics = pd.DataFrame(serializable_rows)
    metrics.to_csv(REPORT_DIR / "gbdt_v4_phase4_confirmatory_metrics.csv", index=False, encoding="utf-8-sig")
    queue = rank_submit_queue(serializable_rows)
    queue_path = REPORT_DIR / "submissions" / "gbdt_v4_phase4_submit_queue.csv"
    queue_json_path = REPORT_DIR / "submissions" / "gbdt_v4_phase4_submit_queue.json"
    queue_path.parent.mkdir(parents=True, exist_ok=True)
    queue.to_csv(queue_path, index=False, encoding="utf-8-sig")
    queue_json_path.write_text(
        json.dumps(queue.where(pd.notna(queue), None).to_dict(orient="records"), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    registry = pd.read_csv(REGISTRY_CSV_PATH, encoding="utf-8-sig") if REGISTRY_CSV_PATH.exists() else pd.DataFrame()
    existing_run_ids = set(registry["run_id"].astype(str)) if not registry.empty else set()
    for ready in queue.to_dict(orient="records"):
        spec = next(item for item in CONFIRMATORY_RUNS if item.run_id == ready["run_id"])
        if spec.run_id in existing_run_ids:
            existing = registry.loc[registry["run_id"].astype(str).eq(spec.run_id)].iloc[0]
            if str(existing["submission_sha256"]) != str(ready["submission_sha256"]):
                registry = refresh_pending_submission_hash(
                    registry, spec.run_id, str(ready["submission_sha256"])
                )
            continue
        registry = append_submission_record(
            registry, build_pending_registry_record(spec, str(ready["submission_sha256"]))
        )
        existing_run_ids.add(spec.run_id)
    write_registry(registry, REGISTRY_CSV_PATH, REGISTRY_JSON_PATH)

    report_path = REPORT_DIR / "gbdt_v4_phase4_confirmatory_report_ko.md"
    report_path.write_text(_report(rows, queue), encoding="utf-8")
    analysis_dir = REPORT_DIR / "analysis_runs"
    analysis_dir.mkdir(parents=True, exist_ok=True)
    (analysis_dir / "gbdt_v4_phase4_confirmatory.json").write_text(
        json.dumps(
            {
                "run_id": "gbdt_v4_phase4_confirmatory",
                "run_type": "analysis",
                "analysis_type": "gbdt_v4_phase4_confirmatory",
                "candidate_count": len(rows),
                "submit_ready_count": len(queue),
                "candidates": rows,
                "submit_queue": queue.where(pd.notna(queue), None).to_dict(orient="records"),
                "report_path": str(report_path),
                "report_ko_path": str(report_path),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(json.dumps({"evaluated": len(rows), "submit_ready": queue["run_id"].tolist()}, ensure_ascii=False))


if __name__ == "__main__":
    main()
