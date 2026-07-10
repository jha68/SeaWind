from __future__ import annotations

from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from train_lightgbm_weighted_ensemble import (
    CAPACITY_KWH,
    DATA_DIR,
    RANDOM_STATE,
    TARGET_COLS,
    evaluate_weight_candidates,
    markdown_table,
    official_group_metrics,
    read_csv,
)


MODEL_DIR = DATA_DIR / "gbdt_weighted_ensemble_models"
OUTPUT_PATH = DATA_DIR / "gbdt_weighted_ensemble_submit.csv"
VALIDATION_PREDICTIONS_PATH = MODEL_DIR / "validation_predictions.csv"
MODEL_VERSION = "gbdt_weighted_ensemble_v1"
RUN_ID = "gbdt_weighted_ensemble"

BROAD_RANDOM_SAMPLES = 60000
PRIOR_RANDOM_SAMPLES = 60000
REFINE_SAMPLES = 90000
PAIR_SWEEP_STEP = 0.01
TRIPLE_GRID_STEP = 0.05
TOP_PAIR_COUNT = 10
TOP_TRIPLE_COUNT = 7

CANDIDATE_RUNS = {
    "lightgbm_initial": {
        "run_id": "lightgbm_initial",
        "submit_path": DATA_DIR / "lightgbm_submit.csv",
        "validation_predictions_path": DATA_DIR / "lightgbm_models" / "validation_predictions.csv",
        "validation_metrics_path": DATA_DIR / "lightgbm_models" / "validation_metrics.csv",
    },
    "lightgbm_time_features": {
        "run_id": "lightgbm_time_features",
        "submit_path": DATA_DIR / "lightgbm_time_features_submit.csv",
        "validation_predictions_path": DATA_DIR / "lightgbm_time_features_models" / "validation_predictions.csv",
        "validation_metrics_path": DATA_DIR / "lightgbm_time_features_models" / "validation_metrics.csv",
    },
    "lightgbm_wind_features": {
        "run_id": "lightgbm_wind_features",
        "submit_path": DATA_DIR / "lightgbm_wind_features_submit.csv",
        "validation_predictions_path": DATA_DIR / "lightgbm_wind_features_models" / "validation_predictions.csv",
        "validation_metrics_path": DATA_DIR / "lightgbm_wind_features_models" / "validation_metrics.csv",
    },
    "lightgbm_high_wind_features": {
        "run_id": "lightgbm_high_wind_features",
        "submit_path": DATA_DIR / "lightgbm_high_wind_features_submit.csv",
        "validation_predictions_path": DATA_DIR / "lightgbm_high_wind_features_models" / "validation_predictions.csv",
        "validation_metrics_path": DATA_DIR / "lightgbm_high_wind_features_models" / "validation_metrics.csv",
    },
    "lightgbm_disagreement_features": {
        "run_id": "lightgbm_disagreement_features",
        "submit_path": DATA_DIR / "lightgbm_disagreement_features_submit.csv",
        "validation_predictions_path": DATA_DIR / "lightgbm_disagreement_features_models" / "validation_predictions.csv",
        "validation_metrics_path": DATA_DIR / "lightgbm_disagreement_features_models" / "validation_metrics.csv",
    },
    "lightgbm_regime": {
        "run_id": "lightgbm_regime",
        "submit_path": DATA_DIR / "lightgbm_regime_submit.csv",
        "validation_predictions_path": DATA_DIR / "lightgbm_regime_models" / "validation_predictions.csv",
        "validation_metrics_path": DATA_DIR / "lightgbm_regime_models" / "validation_metrics.csv",
    },
    "gbdt_ensemble": {
        "run_id": "gbdt_ensemble",
        "submit_path": DATA_DIR / "gbdt_ensemble_submit.csv",
        "validation_predictions_path": DATA_DIR / "gbdt_ensemble_models" / "validation_predictions.csv",
        "validation_metrics_path": DATA_DIR / "gbdt_ensemble_models" / "validation_metrics.csv",
    },
    "catboost_wind_features": {
        "run_id": "catboost_wind_features",
        "submit_path": DATA_DIR / "catboost_wind_features_submit.csv",
        "validation_predictions_path": DATA_DIR / "catboost_wind_features_models" / "validation_predictions.csv",
        "validation_metrics_path": DATA_DIR / "catboost_wind_features_models" / "validation_metrics.csv",
    },
    "catboost_high_wind_features": {
        "run_id": "catboost_high_wind_features",
        "submit_path": DATA_DIR / "catboost_high_wind_features_submit.csv",
        "validation_predictions_path": DATA_DIR / "catboost_high_wind_features_models" / "validation_predictions.csv",
        "validation_metrics_path": DATA_DIR / "catboost_high_wind_features_models" / "validation_metrics.csv",
    },
    "catboost_disagreement_features": {
        "run_id": "catboost_disagreement_features",
        "submit_path": DATA_DIR / "catboost_disagreement_features_submit.csv",
        "validation_predictions_path": DATA_DIR / "catboost_disagreement_features_models" / "validation_predictions.csv",
        "validation_metrics_path": DATA_DIR / "catboost_disagreement_features_models" / "validation_metrics.csv",
    },
    "xgboost_wind_features": {
        "run_id": "xgboost_wind_features",
        "submit_path": DATA_DIR / "xgboost_wind_features_submit.csv",
        "validation_predictions_path": DATA_DIR / "xgboost_wind_features_models" / "validation_predictions.csv",
        "validation_metrics_path": DATA_DIR / "xgboost_wind_features_models" / "validation_metrics.csv",
    },
    "xgboost_high_wind_features": {
        "run_id": "xgboost_high_wind_features",
        "submit_path": DATA_DIR / "xgboost_high_wind_features_submit.csv",
        "validation_predictions_path": DATA_DIR / "xgboost_high_wind_features_models" / "validation_predictions.csv",
        "validation_metrics_path": DATA_DIR / "xgboost_high_wind_features_models" / "validation_metrics.csv",
    },
    "xgboost_disagreement_features": {
        "run_id": "xgboost_disagreement_features",
        "submit_path": DATA_DIR / "xgboost_disagreement_features_submit.csv",
        "validation_predictions_path": DATA_DIR / "xgboost_disagreement_features_models" / "validation_predictions.csv",
        "validation_metrics_path": DATA_DIR / "xgboost_disagreement_features_models" / "validation_metrics.csv",
    },
    "lightgbm_weighted_ensemble": {
        "run_id": "lightgbm_weighted_ensemble",
        "submit_path": DATA_DIR / "lightgbm_weighted_ensemble_submit.csv",
        "validation_predictions_path": DATA_DIR / "lightgbm_weighted_ensemble_models" / "validation_predictions.csv",
        "validation_metrics_path": DATA_DIR / "lightgbm_weighted_ensemble_models" / "validation_metrics.csv",
    },
    "catboost_weighted_ensemble": {
        "run_id": "catboost_weighted_ensemble",
        "submit_path": DATA_DIR / "catboost_weighted_ensemble_submit.csv",
        "validation_predictions_path": DATA_DIR / "catboost_weighted_ensemble_models" / "validation_predictions.csv",
        "validation_metrics_path": DATA_DIR / "catboost_weighted_ensemble_models" / "validation_metrics.csv",
    },
    "xgboost_weighted_ensemble": {
        "run_id": "xgboost_weighted_ensemble",
        "submit_path": DATA_DIR / "xgboost_weighted_ensemble_submit.csv",
        "validation_predictions_path": DATA_DIR / "xgboost_weighted_ensemble_models" / "validation_predictions.csv",
        "validation_metrics_path": DATA_DIR / "xgboost_weighted_ensemble_models" / "validation_metrics.csv",
    },
}


def normalize_weights(weights: np.ndarray) -> np.ndarray:
    out = np.clip(weights.astype(float), 0, None)
    total = out.sum()
    if total <= 0:
        out[:] = 1.0 / len(out)
        return out
    return out / total


def load_validation_stack() -> dict[str, pd.DataFrame]:
    validation_by_run: dict[str, pd.DataFrame] = {}
    base_keys: pd.DataFrame | None = None

    for label, spec in CANDIDATE_RUNS.items():
        path = spec["validation_predictions_path"]
        if not path.exists():
            raise FileNotFoundError(path)
        df = read_csv(path)
        df["forecast_kst_dtm"] = pd.to_datetime(df["forecast_kst_dtm"])
        df = df.sort_values(["target", "forecast_kst_dtm"]).reset_index(drop=True)
        validation_by_run[label] = df

        keys = df[["forecast_kst_dtm", "target", "actual"]].copy()
        if base_keys is None:
            base_keys = keys
        elif not base_keys.equals(keys):
            raise ValueError(f"{label}: validation rows do not align with the baseline run.")

    return validation_by_run


def summarize_source_metrics() -> pd.DataFrame:
    rows = []
    for label, spec in CANDIDATE_RUNS.items():
        metrics = read_csv(spec["validation_metrics_path"])
        for _, row in metrics.iterrows():
            rows.append(
                {
                    "candidate": label,
                    "source_run_id": spec["run_id"],
                    "target": row["target"],
                    "mae": row["mae"],
                    "official_one_minus_nmae": row["official_one_minus_nmae"],
                    "official_ficr": row["official_ficr"],
                    "official_score": row["official_score"],
                }
            )
    return pd.DataFrame(rows)


def target_source_scores(source_metrics: pd.DataFrame, target: str, candidate_labels: list[str]) -> np.ndarray:
    target_metrics = source_metrics.loc[source_metrics["target"] == target].set_index("candidate")
    return target_metrics.loc[candidate_labels, "official_score"].to_numpy(dtype=float)


def metric_prior_weights(source_scores: np.ndarray) -> np.ndarray:
    shifted = source_scores - np.nanmin(source_scores)
    if np.nanmax(shifted) <= 0:
        return np.ones_like(source_scores) / len(source_scores)
    powered = np.maximum(shifted, 0) ** 2
    return normalize_weights(powered)


def sparse_grid(indices: list[int], n_models: int, step: float) -> np.ndarray:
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
    return np.asarray(rows, dtype=float)


def pair_sweeps(top_indices: list[int], n_models: int) -> np.ndarray:
    rows = []
    grid = np.linspace(0, 1, int(round(1.0 / PAIR_SWEEP_STEP)) + 1)
    for left, right in combinations(top_indices, 2):
        for value in grid:
            row = np.zeros(n_models, dtype=float)
            row[left] = value
            row[right] = 1.0 - value
            rows.append(row)
    return np.asarray(rows, dtype=float)


def build_initial_candidates(target: str, source_metrics: pd.DataFrame) -> np.ndarray:
    candidate_labels = list(CANDIDATE_RUNS)
    n_models = len(candidate_labels)
    rng = np.random.default_rng(RANDOM_STATE + 1000 + TARGET_COLS.index(target))
    scores = target_source_scores(source_metrics, target, candidate_labels)
    score_order = np.argsort(-scores)
    top_pair = score_order[:TOP_PAIR_COUNT].tolist()
    top_triple = score_order[:TOP_TRIPLE_COUNT].tolist()
    prior = metric_prior_weights(scores)

    rows: list[np.ndarray] = [
        np.eye(n_models),
        prior[None, :],
        np.ones((1, n_models), dtype=float) / n_models,
    ]

    for top_n in range(2, min(9, n_models) + 1):
        row = np.zeros(n_models, dtype=float)
        row[score_order[:top_n]] = 1.0 / top_n
        rows.append(row[None, :])

    rows.append(pair_sweeps(top_pair, n_models))
    for combo in combinations(top_triple, 3):
        rows.append(sparse_grid(list(combo), n_models, TRIPLE_GRID_STEP))

    rows.append(rng.dirichlet(np.ones(n_models) * 0.35, size=BROAD_RANDOM_SAMPLES))
    rows.append(rng.dirichlet(np.maximum(prior * 120.0, 0.25), size=PRIOR_RANDOM_SAMPLES))

    return np.vstack(rows)


def coordinate_sweep(current_weight: np.ndarray) -> np.ndarray:
    n_models = len(current_weight)
    rows = [current_weight[None, :]]
    mix_values = np.linspace(0, 0.6, 121)
    for idx in range(n_models):
        eye = np.zeros(n_models, dtype=float)
        eye[idx] = 1.0
        rows.append(np.asarray([(1.0 - mix) * current_weight + mix * eye for mix in mix_values]))
    return np.vstack(rows)


def refine_weights(
    target: str,
    actual: np.ndarray,
    candidate_predictions: np.ndarray,
    initial_weight: np.ndarray,
) -> tuple[np.ndarray, float, float]:
    rng = np.random.default_rng(RANDOM_STATE + 2000 + TARGET_COLS.index(target))
    best_weight = normalize_weights(initial_weight)
    best_score = -np.inf
    best_mae = np.inf

    search_sets = [coordinate_sweep(best_weight)]
    for round_idx, (strength, sigma) in enumerate([(500.0, 0.035), (1500.0, 0.018), (4000.0, 0.009)]):
        alpha = np.maximum(best_weight * strength, 0.25)
        dirichlet = rng.dirichlet(alpha, size=REFINE_SAMPLES // 3)
        jitter = best_weight[None, :] + rng.normal(0, sigma, size=(REFINE_SAMPLES // 3, len(best_weight)))
        jitter = np.asarray([normalize_weights(row) for row in jitter])
        sparse = []
        for row in dirichlet[: REFINE_SAMPLES // 9]:
            cutoff = np.quantile(row, 0.65 + round_idx * 0.08)
            sparse.append(normalize_weights(np.where(row >= cutoff, row, 0.0)))
        search_sets.append(np.vstack([best_weight[None, :], dirichlet, jitter, np.asarray(sparse)]))

        candidates = np.vstack(search_sets[-1])
        round_weight, round_score, round_mae = evaluate_weight_candidates(target, actual, candidate_predictions, candidates)
        if round_score > best_score + 1e-12 or (abs(round_score - best_score) <= 1e-12 and round_mae < best_mae):
            best_weight = round_weight
            best_score = round_score
            best_mae = round_mae
            search_sets.append(coordinate_sweep(best_weight))

    final_candidates = np.vstack([best_weight[None, :], coordinate_sweep(best_weight)])
    return evaluate_weight_candidates(target, actual, candidate_predictions, final_candidates)


def optimize_group_weights(
    validation_by_run: dict[str, pd.DataFrame],
    source_metrics: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    candidate_labels = list(CANDIDATE_RUNS)
    weight_rows = []
    metric_rows = []
    validation_prediction_rows = []

    for target in TARGET_COLS:
        base = validation_by_run[candidate_labels[0]]
        target_mask = base["target"] == target
        actual = base.loc[target_mask, "actual"].to_numpy(dtype=float)
        candidate_predictions = np.vstack(
            [
                validation_by_run[label].loc[target_mask, "prediction"].to_numpy(dtype=float)
                for label in candidate_labels
            ]
        )

        initial_candidates = build_initial_candidates(target, source_metrics)
        initial_weight, initial_score, initial_mae = evaluate_weight_candidates(
            target,
            actual,
            candidate_predictions,
            initial_candidates,
        )
        best_weight, best_score, best_mae = refine_weights(target, actual, candidate_predictions, initial_weight)

        ensemble_pred = np.clip(best_weight @ candidate_predictions, 0, CAPACITY_KWH[target])
        metrics = official_group_metrics(target, actual, ensemble_pred)
        metric_rows.append(
            {
                "target": target,
                "train_rows": 0,
                "valid_rows": int(len(actual)),
                "official_eval_rows": metrics["official_eval_rows"],
                "best_iteration": 0,
                "mae": metrics["mae"],
                "rmse": metrics["rmse"],
                "normalized_mae": metrics["normalized_mae"],
                "official_nmae": metrics["official_nmae"],
                "official_one_minus_nmae": metrics["official_one_minus_nmae"],
                "official_ficr": metrics["official_ficr"],
                "official_score": metrics["official_score"],
            }
        )

        for label, weight in zip(candidate_labels, best_weight):
            weight_rows.append(
                {
                    "target": target,
                    "candidate": label,
                    "source_run_id": CANDIDATE_RUNS[label]["run_id"],
                    "weight": float(weight),
                    "initial_best_score": initial_score,
                    "initial_best_mae": initial_mae,
                    "refined_best_score": best_score,
                    "refined_best_mae": best_mae,
                }
            )

        target_predictions = pd.DataFrame(
            {
                "forecast_kst_dtm": base.loc[target_mask, "forecast_kst_dtm"].to_numpy(),
                "target": target,
                "actual": actual,
                "prediction": ensemble_pred,
                "residual": ensemble_pred - actual,
                "abs_error": np.abs(ensemble_pred - actual),
                "error_rate": np.abs(ensemble_pred - actual) / CAPACITY_KWH[target],
                "is_official_eval": actual >= CAPACITY_KWH[target] * 0.10,
            }
        )
        target_predictions["month"] = pd.to_datetime(target_predictions["forecast_kst_dtm"]).dt.month
        target_predictions["hour"] = pd.to_datetime(target_predictions["forecast_kst_dtm"]).dt.hour
        validation_prediction_rows.append(target_predictions)

        nonzero = {
            label: round(float(weight), 4)
            for label, weight in zip(candidate_labels, best_weight)
            if weight >= 0.001
        }
        print(
            f"{target}: score={metrics['official_score']:.6f}, mae={metrics['mae']:.3f}, "
            f"weights={nonzero}"
        )

    return (
        pd.DataFrame(weight_rows),
        pd.DataFrame(metric_rows),
        pd.concat(validation_prediction_rows, ignore_index=True),
    )


def build_submission(weights: pd.DataFrame) -> pd.DataFrame:
    candidate_labels = list(CANDIDATE_RUNS)
    submissions = {}
    for label, spec in CANDIDATE_RUNS.items():
        path = spec["submit_path"]
        if not path.exists():
            raise FileNotFoundError(path)
        df = read_csv(path)
        df["forecast_kst_dtm"] = pd.to_datetime(df["forecast_kst_dtm"])
        submissions[label] = df

    first = submissions[candidate_labels[0]]
    output = first[["forecast_id", "forecast_kst_dtm"]].copy()
    for label in candidate_labels[1:]:
        if not first[["forecast_id", "forecast_kst_dtm"]].equals(
            submissions[label][["forecast_id", "forecast_kst_dtm"]]
        ):
            raise ValueError(f"{label}: submission rows do not align with the baseline run.")

    for target in TARGET_COLS:
        target_weights = (
            weights.loc[weights["target"] == target]
            .set_index("candidate")
            .loc[candidate_labels, "weight"]
            .to_numpy(dtype=float)
        )
        pred_matrix = np.vstack([submissions[label][target].to_numpy(dtype=float) for label in candidate_labels])
        output[target] = np.clip(target_weights @ pred_matrix, 0, CAPACITY_KWH[target])
    return output


def model_description(weights: pd.DataFrame, metrics: pd.DataFrame, source_metrics: pd.DataFrame) -> str:
    mean_score = metrics["official_score"].mean()
    mean_mae = metrics["mae"].mean()
    candidate_list = "\n".join(
        f"- `{spec['run_id']}` as `{label}`" for label, spec in CANDIDATE_RUNS.items()
    )
    weight_md = markdown_table(weights.pivot(index="target", columns="candidate", values="weight").reset_index(), ".4f")
    source_summary = (
        source_metrics.groupby("candidate")
        .agg(mean_mae=("mae", "mean"), mean_score=("official_score", "mean"))
        .reset_index()
        .sort_values("mean_score", ascending=False)
    )
    source_md = markdown_table(source_summary, ".5f")
    metrics_md = markdown_table(
        metrics[["target", "mae", "official_one_minus_nmae", "official_ficr", "official_score"]],
        ".5f",
    )

    return f"""이 run은 현재 생성되어 있는 GBDT 계열 prediction run을 모두 후보로 올린 그룹별 weighted ensemble입니다.

후보 run:
{candidate_list}

기본 구조:
- 새 모델을 다시 학습하지 않고, 각 후보 run의 2024 validation prediction과 2025 test prediction을 조합합니다.
- `kpx_group_1`, `kpx_group_2`, `kpx_group_3` 각각 독립적으로 non-negative, sum=1 weight를 최적화합니다.
- 기존 weighted ensemble 후보도 포함했습니다. 이는 중복 후보이지만 one-hot baseline 역할을 하므로 기존 최고 후보보다 validation 성능이 나빠지지 않도록 합니다.

Weight 최적화 방식:
- 2024 holdout validation prediction을 기준으로 DACON local group score를 직접 최대화했습니다.
- 후보가 16개라 full simplex grid는 쓰지 않았고, one-hot, score prior, top 후보 균등 평균, pair sweep, top triple sparse grid, random Dirichlet, best 주변 refinement, coordinate sweep을 사용했습니다.
- 같은 score에서는 validation MAE가 더 낮은 weight를 선택했습니다.
- 최종 test 제출 예측에는 validation에서 선택된 그룹별 weight를 그대로 적용했습니다.

최종 validation 요약:
- 평균 MAE: `{mean_mae:.3f}`
- 평균 local validation score: `{mean_score:.6f}`

그룹별 최종 weight:

{weight_md}

후보 run 평균 validation 성능:

{source_md}

Ensemble 그룹별 validation 성능:

{metrics_md}

생성 산출물:
- 제출 파일: `open/gbdt_weighted_ensemble_submit.csv`
- 모델/메타 디렉터리: `open/gbdt_weighted_ensemble_models`
- weight 파일: `open/gbdt_weighted_ensemble_models/weights.csv`
- 후보 run metric 요약: `open/gbdt_weighted_ensemble_models/source_run_metrics.csv`
- validation metrics: `open/gbdt_weighted_ensemble_models/validation_metrics.csv`
- validation residuals: `open/gbdt_weighted_ensemble_models/validation_predictions.csv`
"""


def main() -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    validation_by_run = load_validation_stack()
    source_metrics = summarize_source_metrics()
    weights, validation_metrics, validation_predictions = optimize_group_weights(validation_by_run, source_metrics)
    submission = build_submission(weights)

    if submission[TARGET_COLS].isna().any().any():
        raise ValueError("Submission contains NaN predictions.")
    for target in TARGET_COLS:
        if (submission[target] < 0).any() or (submission[target] > CAPACITY_KWH[target]).any():
            raise ValueError(f"{target}: predictions exceed clipping bounds.")

    weights.to_csv(MODEL_DIR / "weights.csv", index=False, encoding="utf-8-sig")
    source_metrics.to_csv(MODEL_DIR / "source_run_metrics.csv", index=False, encoding="utf-8-sig")
    validation_metrics.to_csv(MODEL_DIR / "validation_metrics.csv", index=False)
    validation_predictions.to_csv(VALIDATION_PREDICTIONS_PATH, index=False, encoding="utf-8-sig")
    submission.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")

    print(f"Saved: {OUTPUT_PATH}")
    print(submission.head().to_string(index=False))
    print("\nWeights:")
    print(weights.pivot(index="target", columns="candidate", values="weight").to_string())

    from report_results import create_run_report

    report_run = create_run_report(
        run_name="GBDT Weighted Ensemble",
        run_id=RUN_ID,
        model_name="GBDT Weighted Ensemble",
        model_version=MODEL_VERSION,
        model_description=model_description(weights, validation_metrics, source_metrics),
        prediction_path=OUTPUT_PATH,
        validation_metrics_path=MODEL_DIR / "validation_metrics.csv",
        validation_predictions_path=VALIDATION_PREDICTIONS_PATH,
    )
    print(f"Updated dashboard: reports/dashboard.html ({report_run['run_id']})")


if __name__ == "__main__":
    main()
