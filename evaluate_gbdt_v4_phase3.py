from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from analyze_gbdt_v4_phase2 import core_gate_decision
from meta_validate_gbdt_v4 import CandidateArtifact, MetaValidationResult, run_meta_validation
from selection_gbdt_v4 import aggregate_candidate_metrics
from train_gbdt_candidates_v4 import CATALOG_PATH, load_candidate_catalog, phase3_wave_one_ids, select_catalog_candidates
from validation_gbdt_v3 import CAPACITY_KWH, official_group_metrics


OPEN_DIR = Path("open")
REPORT_DIR = Path("reports")
META_DIR = REPORT_DIR / "meta_validation"
ANCHORS = {
    "xgb_g3_a250_v4": "xgb_g3_genw_a275_v3",
    "xgb_g3_a300_v4": "xgb_g3_genw_a275_v3",
    "cat_spatial_mae_mixed_a225_b025_v4": "cat_spatial_mae_genw_a225_v3",
    "cat_g3_mixed_a275_b025_v4": "cat_g3_genw_a275_v3",
    "lgb_spatial_l1_mixed_a225_b010_v4": "lgb_spatial_l1_mixed_a225_b025_v3",
    "lgb_spatial_huber_a020_genw_a225_v4": "lgb_spatial_l1_genw_a225_v3",
    "cat_spatial_rmse_genw_a225_v4": "cat_spatial_mae_genw_a225_v3",
    "xgb_spatial_pseudohuber_genw_a225_v4": "xgb_spatial_abs_genw_a225_v3",
    "cat_spatial_mae_mixed_a225_b010_v4": "cat_spatial_mae_mixed_a225_b025_v4",
    "cat_spatial_mae_power15_a225_b025_v4": "cat_spatial_mae_mixed_a225_b025_v4",
    "cat_spatial_mae_power20_a225_b025_v4": "cat_spatial_mae_mixed_a225_b025_v4",
}
SUBMISSION_ALIASES = {
    "cat_g3_genw_a275_v3": "cat_group3_target_composed_v3",
    "xgb_g3_genw_a275_v3": "xgb_group3_target_composed_v3",
}


def objective_pool_decision(
    *,
    atomic_robust_gap: float,
    residual_pearson: float,
    pair_gain: float,
    positive_meta_pair_folds: int,
) -> tuple[str, list[str]]:
    checks = {
        "atomic_robust_gap": atomic_robust_gap <= 0.010,
        "diversity_or_pair_gain": residual_pearson < 0.98 or pair_gain >= 0.0005,
        "positive_meta_pair_folds": positive_meta_pair_folds >= 2,
    }
    reasons = [name for name, passed in checks.items() if not passed]
    return ("PASS" if not reasons else "FAIL"), reasons


def _read_oof(run_id: str) -> pd.DataFrame:
    path = OPEN_DIR / f"{run_id}_models" / "oof_predictions.csv"
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_csv(path, encoding="utf-8-sig")


def submit_run_id(run_id: str) -> str:
    return SUBMISSION_ALIASES.get(run_id, run_id)


def _read_submit(run_id: str) -> pd.DataFrame:
    path = OPEN_DIR / f"{submit_run_id(run_id)}_submit.csv"
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_csv(path, encoding="utf-8-sig")


def _scope(frame: pd.DataFrame, target_scope: str) -> pd.DataFrame:
    if target_scope == "all":
        return frame.copy()
    return frame.loc[frame["target"].astype(str).eq(target_scope)].copy()


def _fold_metrics(candidate_id: str, frame: pd.DataFrame, prediction: np.ndarray | None = None) -> pd.DataFrame:
    frame = frame.copy()
    if prediction is not None:
        frame["prediction"] = prediction
    rows: list[dict[str, Any]] = []
    for (target, fold_id), part in frame.groupby(["target", "fold_id"], sort=True):
        metrics = official_group_metrics(
            str(target), part["actual"].to_numpy(dtype=float), part["prediction"].to_numpy(dtype=float)
        )
        rows.append({"candidate": candidate_id, "target": target, "fold_id": fold_id, **metrics})
    return pd.DataFrame(rows)


def _aligned(anchor: pd.DataFrame, candidate: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    keys = ["target", "fold_id", "forecast_kst_dtm"]
    left = anchor.copy()
    right = candidate.copy()
    for frame in (left, right):
        frame["forecast_kst_dtm"] = pd.to_datetime(frame["forecast_kst_dtm"])
        frame.sort_values(keys, inplace=True)
        frame.reset_index(drop=True, inplace=True)
    if not left[keys].equals(right[keys]):
        raise ValueError("Phase 3 OOF keys do not align")
    if not np.allclose(left["actual"], right["actual"], rtol=0.0, atol=1e-9):
        raise ValueError("Phase 3 OOF actual values do not align")
    return left, right


def _best_pair_gain(anchor: pd.DataFrame, candidate: pd.DataFrame) -> float:
    anchor, candidate = _aligned(anchor, candidate)
    anchor_summary = aggregate_candidate_metrics(_fold_metrics("anchor", anchor)).iloc[0]
    best = float(anchor_summary["target_balanced_robust"])
    for candidate_weight in np.arange(0.1, 1.0, 0.1):
        prediction = (
            (1.0 - candidate_weight) * anchor["prediction"].to_numpy(dtype=float)
            + candidate_weight * candidate["prediction"].to_numpy(dtype=float)
        )
        for target in anchor["target"].unique():
            mask = anchor["target"].eq(target).to_numpy()
            prediction[mask] = np.clip(prediction[mask], 0.0, CAPACITY_KWH[str(target)])
        summary = aggregate_candidate_metrics(_fold_metrics("pair", anchor, prediction)).iloc[0]
        best = max(best, float(summary["target_balanced_robust"]))
    return best - float(anchor_summary["target_balanced_robust"])


def _official_residual_correlation(anchor: pd.DataFrame, candidate: pd.DataFrame) -> float:
    anchor, candidate = _aligned(anchor, candidate)
    capacity = anchor["target"].map(CAPACITY_KWH).to_numpy(dtype=float)
    mask = anchor["actual"].to_numpy(dtype=float) >= 0.10 * capacity
    anchor_residual = anchor.loc[mask, "prediction"].to_numpy(dtype=float) - anchor.loc[mask, "actual"].to_numpy(dtype=float)
    candidate_residual = candidate.loc[mask, "prediction"].to_numpy(dtype=float) - candidate.loc[mask, "actual"].to_numpy(dtype=float)
    return float(np.corrcoef(anchor_residual, candidate_residual)[0, 1])


def _write_meta(decision_id: str, suffix: str, result: MetaValidationResult) -> None:
    META_DIR.mkdir(parents=True, exist_ok=True)
    stem = META_DIR / f"{decision_id}_{suffix}"
    result.selection_trace.to_csv(f"{stem}_selection_trace.csv", index=False, encoding="utf-8-sig")
    result.heldout_metrics.to_csv(f"{stem}_heldout_metrics.csv", index=False, encoding="utf-8-sig")
    Path(f"{stem}_summary.json").write_text(
        json.dumps(dict(result.summary), ensure_ascii=False, indent=2), encoding="utf-8"
    )


def evaluate_candidate(candidate_id: str, target_scope: str, decision_scope: str) -> dict[str, Any]:
    anchor_id = ANCHORS[candidate_id]
    candidate_oof = _scope(_read_oof(candidate_id), target_scope)
    anchor_oof = _scope(_read_oof(anchor_id), target_scope)
    anchor_oof, candidate_oof = _aligned(anchor_oof, candidate_oof)
    family = candidate_id.split("_", 1)[0]
    anchor_artifact = CandidateArtifact(anchor_id, anchor_oof, {"family": family})
    candidate_artifact = CandidateArtifact(candidate_id, candidate_oof, {"family": family})
    source_meta = run_meta_validation(
        "alpha_selection" if decision_scope == "alpha_selection" else "target_source_selection",
        [anchor_artifact, candidate_artifact],
        anchor_artifact,
    )
    pair_meta = run_meta_validation(
        "ensemble_weight_selection",
        [anchor_artifact, candidate_artifact],
        anchor_artifact,
        ensemble_step=0.25,
    )
    _write_meta(candidate_id, "source", source_meta)
    _write_meta(candidate_id, "pair", pair_meta)
    anchor_folds = _fold_metrics(anchor_id, anchor_oof)
    candidate_folds = _fold_metrics(candidate_id, candidate_oof)
    anchor_summary = aggregate_candidate_metrics(anchor_folds).iloc[0]
    candidate_summary = aggregate_candidate_metrics(candidate_folds).iloc[0]
    merged = anchor_folds[["target", "fold_id", "official_score"]].merge(
        candidate_folds[["target", "fold_id", "official_score"]],
        on=["target", "fold_id"],
        suffixes=("_anchor", "_candidate"),
    )
    merged["delta"] = merged["official_score_candidate"] - merged["official_score_anchor"]
    f3_delta = float(merged.loc[merged["fold_id"].str.endswith("F3"), "delta"].mean())
    anchor_submit = _read_submit(anchor_id)
    candidate_submit = _read_submit(candidate_id)
    targets = list(CAPACITY_KWH) if target_scope == "all" else [target_scope]
    movements = [
        abs(float(candidate_submit[target].sum()) / float(anchor_submit[target].sum()) - 1.0)
        for target in targets
    ]
    full_delta = float(
        candidate_summary["target_balanced_robust"] - anchor_summary["target_balanced_robust"]
    )
    gate, gate_reasons = core_gate_decision(
        source_meta.summary,
        full_target_balanced_robust_delta=full_delta,
        f3_delta=f3_delta,
        test_target_total_movement=max(movements),
    )
    residual_pearson = _official_residual_correlation(anchor_oof, candidate_oof)
    pair_gain = _best_pair_gain(anchor_oof, candidate_oof)
    objective_gate = None
    objective_reasons: list[str] = []
    if decision_scope == "objective_diversity":
        objective_gate, objective_reasons = objective_pool_decision(
            atomic_robust_gap=float(anchor_summary["target_balanced_robust"] - candidate_summary["target_balanced_robust"]),
            residual_pearson=residual_pearson,
            pair_gain=pair_gain,
            positive_meta_pair_folds=int(pair_meta.summary["positive_heldout_temporal_folds"]),
        )
    return {
        "candidate": candidate_id,
        "anchor": anchor_id,
        "target_scope": target_scope,
        "decision_scope": decision_scope,
        "target_balanced_robust": float(candidate_summary["target_balanced_robust"]),
        "full_target_balanced_robust_delta": full_delta,
        "meta_target_balanced_robust_delta": float(source_meta.summary["meta_target_balanced_robust_delta"]),
        "positive_heldout_temporal_folds": int(source_meta.summary["positive_heldout_temporal_folds"]),
        "worst_target_meta_robust_delta": float(source_meta.summary["worst_target_meta_robust_delta"]),
        "f3_delta": f3_delta,
        "test_target_total_movement": max(movements),
        "residual_pearson": residual_pearson,
        "pair_gain": pair_gain,
        "positive_meta_pair_folds": int(pair_meta.summary["positive_heldout_temporal_folds"]),
        "core_gate": gate,
        "core_gate_reasons": gate_reasons,
        "objective_pool_gate": objective_gate,
        "objective_pool_reasons": objective_reasons,
    }


def main() -> None:
    catalog = load_candidate_catalog(CATALOG_PATH)
    candidates = select_catalog_candidates(catalog, phase3_wave_one_ids(catalog))
    rows = [
        evaluate_candidate(candidate.candidate_id, candidate.target_scope, candidate.decision_scope)
        for candidate in candidates
        if (OPEN_DIR / f"{candidate.candidate_id}_models" / "oof_predictions.csv").exists()
    ]
    if len(rows) != len(candidates):
        missing = [
            item.candidate_id
            for item in candidates
            if not (OPEN_DIR / f"{item.candidate_id}_models" / "oof_predictions.csv").exists()
        ]
        raise FileNotFoundError(f"Phase 3 wave one artifacts missing: {missing}")
    frame = pd.DataFrame(rows).sort_values("full_target_balanced_robust_delta", ascending=False)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    frame.to_csv(REPORT_DIR / "gbdt_v4_phase3_evaluation.csv", index=False, encoding="utf-8-sig")
    cat_mixed_pass = bool(
        frame.loc[frame["candidate"].eq("cat_spatial_mae_mixed_a225_b025_v4"), "core_gate"].eq("PASS").any()
    )
    wave_two = (
        [
            "cat_spatial_mae_mixed_a225_b010_v4",
            "cat_spatial_mae_power15_a225_b025_v4",
            "cat_spatial_mae_power20_a225_b025_v4",
        ]
        if cat_mixed_pass
        else []
    )
    (REPORT_DIR / "gbdt_v4_phase3_wave2_decision.json").write_text(
        json.dumps({"candidate_ids": wave_two, "reason": "Cat Mixed core gate"}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    lines = [
        "# GBDT V4 Phase 3 후보 평가 보고서",
        "",
        "| candidate | robust Δ | meta Δ | F3 Δ | residual corr | pair gain | core | objective pool |",
        "|---|---:|---:|---:|---:|---:|---|---|",
    ]
    for row in frame.to_dict(orient="records"):
        lines.append(
            f"| {row['candidate']} | {row['full_target_balanced_robust_delta']:+.6f} | "
            f"{row['meta_target_balanced_robust_delta']:+.6f} | {row['f3_delta']:+.6f} | "
            f"{row['residual_pearson']:.4f} | {row['pair_gain']:+.6f} | {row['core_gate']} | "
            f"{row['objective_pool_gate'] or '-'} |"
        )
    lines.extend(["", f"- 조건부 2차 wave: `{wave_two}`", ""])
    (REPORT_DIR / "gbdt_v4_phase3_report_ko.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"evaluated": len(rows), "wave_two": wave_two}, ensure_ascii=False))


if __name__ == "__main__":
    main()
