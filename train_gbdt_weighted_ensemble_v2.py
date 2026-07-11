from __future__ import annotations

from dataclasses import asdict
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from features_gbdt_v2 import CAPACITY_KWH, DATA_DIR, TARGET_COLS, read_csv
from report_results import create_run_report
from train_gbdt_candidates_v2 import CANDIDATES
from validation_gbdt_v2 import FOLD_SCHEMA_VERSION, official_group_metrics


RUN_ID = "gbdt_weighted_ensemble_v2"
RUN_NAME = "GBDT Weighted Ensemble V2"
MODEL_VERSION = "gbdt_weighted_ensemble_v2"
MODEL_DIR = DATA_DIR / f"{RUN_ID}_models"
OUTPUT_PATH = DATA_DIR / f"{RUN_ID}_submit.csv"
VALIDATION_PREDICTIONS_PATH = MODEL_DIR / "validation_predictions.csv"
OOF_PREDICTIONS_PATH = MODEL_DIR / "oof_predictions.csv"

RANDOM_STATE = 42
ROBUST_STD_PENALTY = 0.3
ROBUST_DROP_TOLERANCE = 0.015
FAMILY_EXTREME_DROP_TOLERANCE = 0.04
RESIDUAL_CORR_LIMIT = 0.985
MAX_CANDIDATE_WEIGHT = 0.65
MAX_FAMILY_WEIGHT = 0.85
MAX_NONZERO = 5
PAIR_SWEEP_STEP = 0.02
SPARSE_SIMPLEX_STEP = 0.05
RANDOM_SAMPLES = 20000
REFINE_SAMPLES = 20000


def candidate_model_dir(candidate: str) -> Path:
    return DATA_DIR / f"{candidate}_models"


def candidate_submit_path(candidate: str) -> Path:
    return DATA_DIR / f"{candidate}_submit.csv"


def clip_target(target: str, prediction: np.ndarray) -> np.ndarray:
    return np.clip(prediction.astype(float), 0.0, CAPACITY_KWH[target])


def score_batch(target: str, actual: np.ndarray, predictions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    capacity = CAPACITY_KWH[target]
    official_valid = actual >= capacity * 0.10
    actual_eval = actual[official_valid]
    pred_eval = predictions[:, official_valid]
    if len(actual_eval) == 0:
        score = np.full(predictions.shape[0], np.nan, dtype=float)
    else:
        error_rate = np.abs(pred_eval - actual_eval[None, :]) / capacity
        one_minus_nmae = 1.0 - error_rate.mean(axis=1)
        unit_price = np.select(
            [error_rate <= 0.06, error_rate <= 0.08],
            [4.0, 3.0],
            default=0.0,
        )
        ficr = (unit_price * actual_eval[None, :]).sum(axis=1) / np.sum(actual_eval * 4.0)
        score = 0.5 * one_minus_nmae + 0.5 * ficr
    mae = np.abs(predictions - actual[None, :]).mean(axis=1)
    return score, mae


def fold_robust_summary(scores: np.ndarray, maes: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    mean_score = np.nanmean(scores, axis=1)
    score_std = np.nanstd(scores, axis=1)
    robust_score = mean_score - ROBUST_STD_PENALTY * score_std
    mean_mae = np.nanmean(maes, axis=1)
    return robust_score, mean_score, score_std, mean_mae


def normalize_weight(row: np.ndarray) -> np.ndarray | None:
    out = np.clip(row.astype(float), 0.0, None)
    total = out.sum()
    if total <= 0:
        return None
    out = out / total
    out[out < 1e-12] = 0.0
    total = out.sum()
    if total <= 0:
        return None
    return out / total


def weight_passes_constraints(weight: np.ndarray, families: list[str]) -> bool:
    nonzero = int((weight > 1e-8).sum())
    if nonzero == 0 or nonzero > MAX_NONZERO:
        return False
    if float(weight.max()) > MAX_CANDIDATE_WEIGHT + 1e-9:
        return False
    for family in sorted(set(families)):
        family_weight = float(weight[[idx for idx, item in enumerate(families) if item == family]].sum())
        if family_weight > MAX_FAMILY_WEIGHT + 1e-9:
            return False
    return abs(float(weight.sum()) - 1.0) <= 1e-8


def constrained_rows(rows: list[np.ndarray], families: list[str]) -> np.ndarray:
    accepted: list[np.ndarray] = []
    seen: set[tuple[float, ...]] = set()
    for row in rows:
        weight = normalize_weight(row)
        if weight is None or not weight_passes_constraints(weight, families):
            continue
        key = tuple(np.round(weight, 8))
        if key in seen:
            continue
        seen.add(key)
        accepted.append(weight)
    if not accepted:
        raise ValueError("No constrained weight rows were generated.")
    return np.vstack(accepted)


def load_candidate_oof(candidates: list[str]) -> dict[str, pd.DataFrame]:
    loaded: dict[str, pd.DataFrame] = {}
    base_keys: pd.DataFrame | None = None
    for candidate in candidates:
        path = candidate_model_dir(candidate) / "oof_predictions.csv"
        if not path.exists():
            raise FileNotFoundError(path)
        frame = read_csv(path)
        frame["forecast_kst_dtm"] = pd.to_datetime(frame["forecast_kst_dtm"])
        frame = frame.sort_values(["target", "fold_id", "forecast_kst_dtm"]).reset_index(drop=True)
        keys = frame[["target", "fold_id", "forecast_kst_dtm", "actual"]].copy()
        if base_keys is None:
            base_keys = keys
        elif not base_keys.equals(keys):
            raise ValueError(f"{candidate}: OOF rows do not align with the baseline candidate.")
        loaded[candidate] = frame
    return loaded


def load_candidate_submissions(candidates: list[str]) -> dict[str, pd.DataFrame]:
    loaded: dict[str, pd.DataFrame] = {}
    base_keys: pd.DataFrame | None = None
    for candidate in candidates:
        path = candidate_submit_path(candidate)
        if not path.exists():
            raise FileNotFoundError(path)
        frame = read_csv(path)
        frame["forecast_kst_dtm"] = pd.to_datetime(frame["forecast_kst_dtm"])
        keys = frame[["forecast_id", "forecast_kst_dtm"]].copy()
        if base_keys is None:
            base_keys = keys
        elif not base_keys.equals(keys):
            raise ValueError(f"{candidate}: submission rows do not align with the baseline candidate.")
        loaded[candidate] = frame
    return loaded


def candidate_fold_summary(oof_by_candidate: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame]:
    fold_rows: list[dict[str, Any]] = []
    target_rows: list[dict[str, Any]] = []
    for candidate, frame in oof_by_candidate.items():
        spec = CANDIDATES[candidate]
        for (target, fold_id), part in frame.groupby(["target", "fold_id"], sort=True):
            metrics = official_group_metrics(
                str(target),
                part["actual"].to_numpy(dtype=float),
                part["prediction"].to_numpy(dtype=float),
            )
            fold_rows.append(
                {
                    "candidate": candidate,
                    "family": spec.family,
                    "objective": spec.objective,
                    "feature_family": spec.feature_family,
                    "target": target,
                    "fold_id": fold_id,
                    "rows": int(len(part)),
                    **metrics,
                }
            )
        for target, part in frame.groupby("target", sort=True):
            fold_part = [row for row in fold_rows if row["candidate"] == candidate and row["target"] == target]
            fold_scores = np.asarray([row["official_score"] for row in fold_part], dtype=float)
            fold_maes = np.asarray([row["mae"] for row in fold_part], dtype=float)
            metrics = official_group_metrics(
                str(target),
                part["actual"].to_numpy(dtype=float),
                part["prediction"].to_numpy(dtype=float),
            )
            target_rows.append(
                {
                    "candidate": candidate,
                    "family": spec.family,
                    "objective": spec.objective,
                    "feature_family": spec.feature_family,
                    "target": target,
                    "fold_score_mean": float(np.nanmean(fold_scores)),
                    "fold_score_std": float(np.nanstd(fold_scores)),
                    "fold_score_robust": float(
                        np.nanmean(fold_scores) - ROBUST_STD_PENALTY * np.nanstd(fold_scores)
                    ),
                    "fold_mae_mean": float(np.nanmean(fold_maes)),
                    **metrics,
                }
            )
    return pd.DataFrame(fold_rows), pd.DataFrame(target_rows)


def filter_candidates_for_target(
    target: str,
    candidates: list[str],
    source_target_metrics: pd.DataFrame,
    oof_by_candidate: dict[str, pd.DataFrame],
) -> tuple[list[str], pd.DataFrame]:
    target_metrics = source_target_metrics[source_target_metrics["target"].eq(target)].copy()
    target_metrics = target_metrics[target_metrics["candidate"].isin(candidates)].copy()
    best_robust = float(target_metrics["fold_score_robust"].max())
    target_metrics["filter_reason"] = ""

    keep = set(
        target_metrics.loc[
            target_metrics["fold_score_robust"] >= best_robust - ROBUST_DROP_TOLERANCE,
            "candidate",
        ]
    )
    for family, part in target_metrics.groupby("family", sort=True):
        best_family = part.sort_values("fold_score_robust", ascending=False).iloc[0]
        if float(best_family["fold_score_robust"]) >= best_robust - FAMILY_EXTREME_DROP_TOLERANCE:
            keep.add(str(best_family["candidate"]))

    target_metrics.loc[~target_metrics["candidate"].isin(keep), "filter_reason"] = "low_robust_score"

    changed = True
    while changed:
        changed = False
        kept = [candidate for candidate in candidates if candidate in keep]
        if len(kept) <= 2:
            break
        residuals = {}
        for candidate in kept:
            part = oof_by_candidate[candidate]
            part = part[part["target"].eq(target)].sort_values(["fold_id", "forecast_kst_dtm"])
            residuals[candidate] = part["prediction"].to_numpy(dtype=float) - part["actual"].to_numpy(dtype=float)
        for left, right in combinations(kept, 2):
            corr = float(np.corrcoef(residuals[left], residuals[right])[0, 1])
            if not np.isfinite(corr) or corr <= RESIDUAL_CORR_LIMIT:
                continue
            left_row = target_metrics[target_metrics["candidate"].eq(left)].iloc[0]
            right_row = target_metrics[target_metrics["candidate"].eq(right)].iloc[0]
            drop = right if float(left_row["fold_score_robust"]) >= float(right_row["fold_score_robust"]) else left
            drop_family = str(target_metrics.loc[target_metrics["candidate"].eq(drop), "family"].iloc[0])
            family_count = int(target_metrics[target_metrics["candidate"].isin(keep)].query("family == @drop_family").shape[0])
            if family_count <= 1:
                continue
            keep.remove(drop)
            target_metrics.loc[target_metrics["candidate"].eq(drop), "filter_reason"] = (
                f"residual_corr_gt_{RESIDUAL_CORR_LIMIT}"
            )
            changed = True
            break

    selected = [candidate for candidate in candidates if candidate in keep]
    if len(selected) < 2:
        selected = (
            target_metrics.sort_values("fold_score_robust", ascending=False)["candidate"]
            .head(2)
            .astype(str)
            .tolist()
        )
    target_metrics["selected_for_ensemble"] = target_metrics["candidate"].isin(selected)
    return selected, target_metrics


def sparse_simplex_for_indices(indices: tuple[int, ...], n_models: int, step: float) -> list[np.ndarray]:
    units = int(round(1.0 / step))
    rows: list[np.ndarray] = []

    def rec(remaining: int, depth: int, current: list[int]) -> None:
        if depth == len(indices) - 1:
            values = [*current, remaining]
            row = np.zeros(n_models, dtype=float)
            for idx, value in zip(indices, values):
                row[idx] = value / units
            rows.append(row)
            return
        for value in range(remaining + 1):
            rec(remaining - value, depth + 1, [*current, value])

    rec(units, 0, [])
    return rows


def random_weight_rows(n_models: int, families: list[str], rng: np.random.Generator, n_samples: int) -> list[np.ndarray]:
    rows: list[np.ndarray] = []
    max_support = min(MAX_NONZERO, n_models)
    if max_support < 2:
        return rows
    for _ in range(n_samples):
        support_size = int(rng.integers(2, max_support + 1))
        support = rng.choice(n_models, size=support_size, replace=False)
        row = np.zeros(n_models, dtype=float)
        row[support] = rng.dirichlet(np.ones(support_size) * 0.8)
        if weight_passes_constraints(row, families):
            rows.append(row)
    return rows


def build_weight_candidates(
    selected_metrics: pd.DataFrame,
    selected_candidates: list[str],
    families: list[str],
    rng: np.random.Generator,
) -> np.ndarray:
    n_models = len(selected_candidates)
    rows: list[np.ndarray] = []
    order = (
        selected_metrics.set_index("candidate")
        .loc[selected_candidates]
        .sort_values("fold_score_robust", ascending=False)
        .index.tolist()
    )
    ranked_indices = [selected_candidates.index(candidate) for candidate in order]

    for size in range(2, min(MAX_NONZERO, n_models) + 1):
        row = np.zeros(n_models, dtype=float)
        row[ranked_indices[:size]] = 1.0 / size
        rows.append(row)

    pair_grid = np.arange(0.0, 1.0 + 1e-9, PAIR_SWEEP_STEP)
    for left, right in combinations(ranked_indices[: min(8, n_models)], 2):
        for value in pair_grid:
            row = np.zeros(n_models, dtype=float)
            row[left] = value
            row[right] = 1.0 - value
            rows.append(row)

    for support_size in range(3, min(MAX_NONZERO, n_models, 5) + 1):
        for combo in combinations(ranked_indices[: min(7, n_models)], support_size):
            rows.extend(sparse_simplex_for_indices(tuple(combo), n_models, SPARSE_SIMPLEX_STEP))

    rows.extend(random_weight_rows(n_models, families, rng, RANDOM_SAMPLES))
    return constrained_rows(rows, families)


def evaluate_weight_candidates(
    target: str,
    base: pd.DataFrame,
    pred_matrix: np.ndarray,
    weights: np.ndarray,
    families: list[str],
    batch_size: int = 256,
) -> tuple[np.ndarray, dict[str, float]]:
    fold_ids = base["fold_id"].astype(str).to_numpy()
    actual = base["actual"].to_numpy(dtype=float)
    unique_folds = list(dict.fromkeys(fold_ids.tolist()))

    best_weight: np.ndarray | None = None
    best = {
        "robust_score": -np.inf,
        "mean_score": -np.inf,
        "score_std": np.inf,
        "mean_mae": np.inf,
        "nonzero_count": np.inf,
    }

    for start in range(0, len(weights), batch_size):
        batch = weights[start : start + batch_size]
        predictions = clip_target(target, batch @ pred_matrix)
        fold_scores = []
        fold_maes = []
        for fold_id in unique_folds:
            mask = fold_ids == fold_id
            score, mae = score_batch(target, actual[mask], predictions[:, mask])
            fold_scores.append(score)
            fold_maes.append(mae)
        score_array = np.vstack(fold_scores).T
        mae_array = np.vstack(fold_maes).T
        robust, mean_score, score_std, mean_mae = fold_robust_summary(score_array, mae_array)
        nonzero = (batch > 1e-8).sum(axis=1)
        order = np.lexsort((nonzero, score_std, mean_mae, -robust))
        idx = int(order[0])
        current = {
            "robust_score": float(robust[idx]),
            "mean_score": float(mean_score[idx]),
            "score_std": float(score_std[idx]),
            "mean_mae": float(mean_mae[idx]),
            "nonzero_count": int(nonzero[idx]),
        }
        if (
            current["robust_score"] > best["robust_score"] + 1e-12
            or (
                abs(current["robust_score"] - best["robust_score"]) <= 1e-12
                and (
                    current["mean_mae"],
                    current["score_std"],
                    current["nonzero_count"],
                )
                < (best["mean_mae"], best["score_std"], best["nonzero_count"])
            )
        ):
            best = current
            best_weight = batch[idx].copy()

    if best_weight is None:
        raise ValueError(f"{target}: no weight candidate was evaluated.")
    if not weight_passes_constraints(best_weight, families):
        raise ValueError(f"{target}: selected weight violates constraints.")
    return best_weight, best


def refine_weights(
    target: str,
    base: pd.DataFrame,
    pred_matrix: np.ndarray,
    initial_weight: np.ndarray,
    families: list[str],
    rng: np.random.Generator,
) -> tuple[np.ndarray, dict[str, float]]:
    rows: list[np.ndarray] = [initial_weight]
    support = np.where(initial_weight > 1e-8)[0]
    if len(support) >= 2:
        for strength, sigma in [(500.0, 0.035), (1500.0, 0.018), (4000.0, 0.009)]:
            alpha = np.maximum(initial_weight[support] * strength, 0.25)
            for draw in rng.dirichlet(alpha, size=REFINE_SAMPLES // 3):
                row = np.zeros(len(initial_weight), dtype=float)
                row[support] = draw
                rows.append(row)
            for _ in range(REFINE_SAMPLES // 3):
                row = initial_weight + rng.normal(0.0, sigma, size=len(initial_weight))
                rows.append(row)
    rows.extend(random_weight_rows(len(initial_weight), families, rng, REFINE_SAMPLES // 2))
    candidates = constrained_rows(rows, families)
    return evaluate_weight_candidates(target, base, pred_matrix, candidates, families)


def optimize_target_weights(
    target: str,
    selected_candidates: list[str],
    oof_by_candidate: dict[str, pd.DataFrame],
    selected_metrics: pd.DataFrame,
) -> tuple[np.ndarray, dict[str, float]]:
    rng = np.random.default_rng(RANDOM_STATE + TARGET_COLS.index(target) * 1000)
    base = (
        oof_by_candidate[selected_candidates[0]]
        .loc[lambda frame: frame["target"].eq(target)]
        .sort_values(["fold_id", "forecast_kst_dtm"])
        .reset_index(drop=True)
    )
    pred_matrix = np.vstack(
        [
            oof_by_candidate[candidate]
            .loc[lambda frame: frame["target"].eq(target)]
            .sort_values(["fold_id", "forecast_kst_dtm"])["prediction"]
            .to_numpy(dtype=float)
            for candidate in selected_candidates
        ]
    )
    families = [CANDIDATES[candidate].family for candidate in selected_candidates]
    initial_candidates = build_weight_candidates(selected_metrics, selected_candidates, families, rng)
    initial_weight, initial_score = evaluate_weight_candidates(target, base, pred_matrix, initial_candidates, families)
    refined_weight, refined_score = refine_weights(target, base, pred_matrix, initial_weight, families, rng)
    if refined_score["robust_score"] + 1e-12 < initial_score["robust_score"]:
        return initial_weight, initial_score
    return refined_weight, refined_score


def build_ensemble_oof(
    weights: pd.DataFrame,
    oof_by_candidate: dict[str, pd.DataFrame],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    prediction_parts = []
    fold_metric_rows = []
    validation_metric_rows = []
    for target in TARGET_COLS:
        target_weights = weights[weights["target"].eq(target)].copy()
        selected = target_weights[target_weights["weight"] > 0]["candidate"].tolist()
        weight_vector = target_weights[target_weights["weight"] > 0]["weight"].to_numpy(dtype=float)
        base = (
            oof_by_candidate[selected[0]]
            .loc[lambda frame: frame["target"].eq(target)]
            .sort_values(["fold_id", "forecast_kst_dtm"])
            .reset_index(drop=True)
        )
        pred_matrix = np.vstack(
            [
                oof_by_candidate[candidate]
                .loc[lambda frame: frame["target"].eq(target)]
                .sort_values(["fold_id", "forecast_kst_dtm"])["prediction"]
                .to_numpy(dtype=float)
                for candidate in selected
            ]
        )
        prediction = clip_target(target, weight_vector @ pred_matrix)
        scored = base[["fold_id", "forecast_kst_dtm", "target", "actual"]].copy()
        scored["prediction"] = prediction
        scored["residual"] = scored["prediction"] - scored["actual"]
        scored["abs_error"] = scored["residual"].abs()
        scored["error_rate"] = scored["abs_error"] / CAPACITY_KWH[target]
        scored["is_official_eval"] = scored["actual"] >= CAPACITY_KWH[target] * 0.10
        scored["month"] = scored["forecast_kst_dtm"].dt.month
        scored["hour"] = scored["forecast_kst_dtm"].dt.hour
        prediction_parts.append(scored)

        for fold_id, part in scored.groupby("fold_id", sort=True):
            metrics = official_group_metrics(
                target,
                part["actual"].to_numpy(dtype=float),
                part["prediction"].to_numpy(dtype=float),
            )
            fold_metric_rows.append(
                {
                    "candidate": RUN_ID,
                    "target": target,
                    "fold_id": fold_id,
                    "rows": int(len(part)),
                    **metrics,
                }
            )

        fold_scores = np.asarray(
            [row["official_score"] for row in fold_metric_rows if row["target"] == target],
            dtype=float,
        )
        fold_maes = np.asarray([row["mae"] for row in fold_metric_rows if row["target"] == target], dtype=float)
        metrics = official_group_metrics(
            target,
            scored["actual"].to_numpy(dtype=float),
            scored["prediction"].to_numpy(dtype=float),
        )
        validation_metric_rows.append(
            {
                "target": target,
                "train_rows": 0,
                "valid_rows": int(len(scored)),
                "official_eval_rows": metrics["official_eval_rows"],
                "best_iteration": 0,
                "fold_score_mean": float(np.nanmean(fold_scores)),
                "fold_score_std": float(np.nanstd(fold_scores)),
                "fold_score_robust": float(
                    np.nanmean(fold_scores) - ROBUST_STD_PENALTY * np.nanstd(fold_scores)
                ),
                "fold_mae_mean": float(np.nanmean(fold_maes)),
                **metrics,
            }
        )
    return (
        pd.concat(prediction_parts, ignore_index=True),
        pd.DataFrame(fold_metric_rows),
        pd.DataFrame(validation_metric_rows),
    )


def build_submission(weights: pd.DataFrame, submissions: dict[str, pd.DataFrame]) -> pd.DataFrame:
    all_candidates = list(submissions)
    first = submissions[all_candidates[0]]
    output = first[["forecast_id", "forecast_kst_dtm"]].copy()
    for target in TARGET_COLS:
        target_weights = weights[weights["target"].eq(target)].set_index("candidate")
        pred_rows = []
        weight_values = []
        for candidate in all_candidates:
            weight = float(target_weights["weight"].get(candidate, 0.0))
            if weight <= 0:
                continue
            pred_rows.append(submissions[candidate][target].to_numpy(dtype=float))
            weight_values.append(weight)
        if not pred_rows:
            raise ValueError(f"{target}: no positive submission weights.")
        pred_matrix = np.vstack(pred_rows)
        output[target] = clip_target(target, np.asarray(weight_values, dtype=float) @ pred_matrix)
    return output


def markdown_table(frame: pd.DataFrame, float_format: str = ".5f") -> str:
    if frame.empty:
        return "_No rows._"
    columns = list(frame.columns)
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for _, row in frame.iterrows():
        cells = []
        for col in columns:
            value = row[col]
            if isinstance(value, float):
                cells.append(format(value, float_format))
            else:
                cells.append(str(value))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def model_description(
    weights: pd.DataFrame,
    validation_metrics: pd.DataFrame,
    source_target_metrics: pd.DataFrame,
    selected_summary: pd.DataFrame,
) -> str:
    weight_pivot = weights.pivot(index="target", columns="candidate", values="weight").fillna(0.0).reset_index()
    source_summary = (
        source_target_metrics.groupby(["candidate", "family", "feature_family"], as_index=False)
        .agg(
            robust_score=("fold_score_robust", "mean"),
            mean_score=("fold_score_mean", "mean"),
            score_std=("fold_score_std", "mean"),
            mean_mae=("fold_mae_mean", "mean"),
        )
        .sort_values("robust_score", ascending=False)
    )
    metrics_view = validation_metrics[
        [
            "target",
            "fold_score_mean",
            "fold_score_std",
            "fold_score_robust",
            "mae",
            "official_one_minus_nmae",
            "official_ficr",
            "official_score",
        ]
    ]
    mean_robust = float(validation_metrics["fold_score_robust"].mean())
    mean_score = float(validation_metrics["official_score"].mean())
    mean_mae = float(validation_metrics["mae"].mean())
    return f"""`gbdt_weighted_ensemble_v2`는 업그레이드 계획의 Phase 5 결과입니다.

구조:
- 기존 weighted ensemble run은 후보에서 제외하고, v2 atomic GBDT 후보만 사용했습니다.
- 후보 모델을 다시 학습하지 않고 각 후보의 3-fold OOF prediction과 2025 test prediction을 조합했습니다.
- target별로 독립적인 non-negative weight를 찾았습니다.
- 최적화 목표는 `mean(fold_score) - {ROBUST_STD_PENALTY} * std(fold_score)`입니다.
- 제약은 candidate 최대 `{MAX_CANDIDATE_WEIGHT}`, family 최대 `{MAX_FAMILY_WEIGHT}`, non-zero weight 최대 `{MAX_NONZERO}`입니다.
- clipping은 Phase 4.5 결과를 반영해 기본 `capacity` 상한을 유지했습니다.

최종 OOF 요약:
- 평균 robust score: `{mean_robust:.6f}`
- 평균 official score: `{mean_score:.6f}`
- 평균 MAE: `{mean_mae:.2f}` kWh

그룹별 최종 weight:

{markdown_table(weight_pivot, ".4f")}

그룹별 validation 성능:

{markdown_table(metrics_view, ".5f")}

후보 선택 요약:

{markdown_table(selected_summary, ".5f")}

후보별 평균 OOF 성능:

{markdown_table(source_summary, ".5f")}

생성 산출물:
- 제출 파일: `open/gbdt_weighted_ensemble_v2_submit.csv`
- weight 파일: `open/gbdt_weighted_ensemble_v2_models/weights.csv`
- OOF prediction: `open/gbdt_weighted_ensemble_v2_models/oof_predictions.csv`
- validation metrics: `open/gbdt_weighted_ensemble_v2_models/validation_metrics.csv`
"""


def write_outputs(
    weights: pd.DataFrame,
    source_fold_metrics: pd.DataFrame,
    source_target_metrics: pd.DataFrame,
    selected_summary: pd.DataFrame,
    ensemble_oof: pd.DataFrame,
    ensemble_fold_metrics: pd.DataFrame,
    validation_metrics: pd.DataFrame,
    submission: pd.DataFrame,
) -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    weights.to_csv(MODEL_DIR / "weights.csv", index=False, encoding="utf-8-sig")
    source_fold_metrics.to_csv(MODEL_DIR / "source_fold_metrics.csv", index=False, encoding="utf-8-sig")
    source_target_metrics.to_csv(MODEL_DIR / "source_run_metrics.csv", index=False, encoding="utf-8-sig")
    selected_summary.to_csv(MODEL_DIR / "candidate_filter_summary.csv", index=False, encoding="utf-8-sig")
    ensemble_fold_metrics.to_csv(MODEL_DIR / "fold_metrics.csv", index=False, encoding="utf-8-sig")
    validation_metrics.to_csv(MODEL_DIR / "validation_metrics.csv", index=False, encoding="utf-8-sig")
    ensemble_oof.to_csv(OOF_PREDICTIONS_PATH, index=False, encoding="utf-8-sig")
    ensemble_oof.to_csv(VALIDATION_PREDICTIONS_PATH, index=False, encoding="utf-8-sig")
    submission.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")


def main() -> None:
    candidates = [candidate for candidate in CANDIDATES if (candidate_model_dir(candidate) / "oof_predictions.csv").exists()]
    if len(candidates) < 3:
        raise ValueError("At least three atomic v2 candidates are required.")

    oof_by_candidate = load_candidate_oof(candidates)
    submissions = load_candidate_submissions(candidates)
    source_fold_metrics, source_target_metrics = candidate_fold_summary(oof_by_candidate)

    weight_rows: list[dict[str, Any]] = []
    filter_frames: list[pd.DataFrame] = []
    for target in TARGET_COLS:
        selected, filter_summary = filter_candidates_for_target(
            target,
            candidates,
            source_target_metrics,
            oof_by_candidate,
        )
        weight_vector, score = optimize_target_weights(
            target,
            selected,
            oof_by_candidate,
            filter_summary[filter_summary["selected_for_ensemble"]],
        )
        filter_frames.append(filter_summary.assign(optimized_target=target))
        selected_weight_map = dict(zip(selected, weight_vector))
        for candidate in candidates:
            spec = CANDIDATES[candidate]
            weight_rows.append(
                {
                    "target": target,
                    "candidate": candidate,
                    "source_run_id": candidate,
                    "family": spec.family,
                    "objective": spec.objective,
                    "feature_family": spec.feature_family,
                    "weight": float(selected_weight_map.get(candidate, 0.0)),
                    "selected_for_search": candidate in selected,
                    "robust_score": score["robust_score"],
                    "mean_score": score["mean_score"],
                    "score_std": score["score_std"],
                    "mean_mae": score["mean_mae"],
                    "nonzero_count": int(score["nonzero_count"]),
                    "fold_schema_version": FOLD_SCHEMA_VERSION,
                }
            )
        nonzero = {key: round(value, 4) for key, value in selected_weight_map.items() if value > 1e-4}
        print(
            f"{target}: robust={score['robust_score']:.6f}, mean={score['mean_score']:.6f}, "
            f"std={score['score_std']:.6f}, mae={score['mean_mae']:.2f}, weights={nonzero}"
        )

    weights = pd.DataFrame(weight_rows)
    selected_summary = pd.concat(filter_frames, ignore_index=True)
    ensemble_oof, ensemble_fold_metrics, validation_metrics = build_ensemble_oof(weights, oof_by_candidate)
    submission = build_submission(weights, submissions)

    if submission[TARGET_COLS].isna().any().any():
        raise ValueError("Submission contains NaN predictions.")
    for target in TARGET_COLS:
        if (submission[target] < 0).any() or (submission[target] > CAPACITY_KWH[target]).any():
            raise ValueError(f"{target}: submission predictions exceed capacity bounds.")
        target_weights = weights[weights["target"].eq(target)]
        if abs(float(target_weights["weight"].sum()) - 1.0) > 1e-8:
            raise ValueError(f"{target}: weights do not sum to 1.")
        if float(target_weights["weight"].max()) > MAX_CANDIDATE_WEIGHT + 1e-9:
            raise ValueError(f"{target}: max candidate weight constraint failed.")

    write_outputs(
        weights,
        source_fold_metrics,
        source_target_metrics,
        selected_summary,
        ensemble_oof,
        ensemble_fold_metrics,
        validation_metrics,
        submission,
    )

    report_run = create_run_report(
        run_name=RUN_NAME,
        run_id=RUN_ID,
        model_name="GBDT Weighted Ensemble",
        model_version=MODEL_VERSION,
        model_description=model_description(weights, validation_metrics, source_target_metrics, selected_summary),
        prediction_path=OUTPUT_PATH,
        validation_metrics_path=MODEL_DIR / "validation_metrics.csv",
        validation_predictions_path=VALIDATION_PREDICTIONS_PATH,
    )
    print(f"Saved: {OUTPUT_PATH}")
    print(f"Updated dashboard: reports/dashboard.html ({report_run['run_id']})")


if __name__ == "__main__":
    main()
