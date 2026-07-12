from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from features_gbdt_v2 import CAPACITY_KWH, DATA_DIR, TARGET_COLS, build_feature_bundle, read_csv
from report_results import build_dashboard, create_run_report
from train_gbdt_candidates_v2 import (
    CANDIDATES,
    aggregate_target_metrics,
    best_iteration,
    candidate_config_matches,
    clip_kwh,
    metrics_from_predictions,
    prediction_frame,
    select_feature_frame,
    utc_now_string,
)
from validation_gbdt_v2 import FOLD_SCHEMA_VERSION, rolling_fold_definitions


RUN_ID = "gbdt_shared_capacity_v2"
RUN_NAME = "GBDT Shared Capacity-Factor V2"
MODEL_VERSION = "gbdt_shared_capacity_v2"
MODEL_DIR = DATA_DIR / f"{RUN_ID}_models"
SUBMIT_PATH = DATA_DIR / f"{RUN_ID}_submit.csv"
RANDOM_STATE = 42
GROUP_ID = {"kpx_group_1": 1.0, "kpx_group_2": 2.0, "kpx_group_3": 3.0}
SPEC = CANDIDATES[RUN_ID]


def make_shared_model(n_estimators: int, early_stopping: bool) -> lgb.LGBMRegressor:
    return lgb.LGBMRegressor(
        objective="regression_l1",
        metric="mae",
        boosting_type="gbdt",
        n_estimators=n_estimators,
        learning_rate=0.035,
        num_leaves=63,
        max_depth=-1,
        min_child_samples=70,
        subsample=0.9,
        subsample_freq=1,
        colsample_bytree=0.80,
        reg_alpha=0.05,
        reg_lambda=2.0,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        force_col_wise=True,
        verbosity=-1,
    )


def add_group_columns(frame: pd.DataFrame, target: str) -> pd.DataFrame:
    out = frame.copy()
    out["shared_group_id"] = GROUP_ID[target]
    out["shared_group_capacity"] = CAPACITY_KWH[target]
    return out


def target_feature_frame(bundle: Any, target: str, split: str) -> pd.DataFrame:
    source = bundle.x_train[target] if split == "train" else bundle.x_test[target]
    return add_group_columns(select_feature_frame(source, SPEC.feature_family), target)


def long_fit_frame(
    bundle: Any,
    labels: pd.DataFrame,
    before: pd.Timestamp | None,
    full: bool = False,
) -> tuple[pd.DataFrame, pd.Series]:
    x_parts: list[pd.DataFrame] = []
    y_parts: list[pd.Series] = []
    for target in TARGET_COLS:
        mask = labels[target].notna()
        if before is not None and not full:
            mask &= labels["forecast_kst_dtm"].lt(before)
        x_parts.append(target_feature_frame(bundle, target, "train").loc[mask])
        y_parts.append(labels.loc[mask, target] / CAPACITY_KWH[target])
    x = pd.concat(x_parts, axis=0, ignore_index=True, sort=False)
    y = pd.concat(y_parts, axis=0, ignore_index=True)
    return x, y


def model_description(validation_metrics: pd.DataFrame, fold_metrics: pd.DataFrame) -> str:
    mean_score = float(validation_metrics["official_score"].mean())
    mean_mae = float(validation_metrics["mae"].mean())
    robust = float(fold_metrics["official_score"].mean() - 0.3 * fold_metrics["official_score"].std(ddof=0))
    return f"""이 run은 `gbdt_weighted_ensemble` 업그레이드 계획 v2의 shared capacity-factor 후보입니다.

핵심 구조:
- 세 KPX group을 `(timestamp, group)` row로 세로로 쌓아 하나의 LightGBM L1 모델을 학습합니다.
- target은 발전량 원값이 아니라 capacity factor입니다.
- feature family는 `{SPEC.feature_family}`이며, 각 group의 target-specific spatial feature에 `shared_group_id`, `shared_group_capacity`를 추가합니다.
- rolling OOF에서는 각 validation fold 시작 전 시점의 모든 group label만 학습에 사용합니다.
- 최종 제출 모델은 사용 가능한 전체 label row를 함께 학습합니다.

로컬 OOF 요약:
- 평균 official-style score: {mean_score:.6f}
- 평균 MAE: {mean_mae:.2f} kWh
- fold robust score: {robust:.6f}
"""


def main() -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    validation_predictions_path = MODEL_DIR / "validation_predictions.csv"
    oof_predictions_path = MODEL_DIR / "oof_predictions.csv"
    fold_metrics_path = MODEL_DIR / "fold_metrics.csv"
    validation_metrics_path = MODEL_DIR / "validation_metrics.csv"
    config_path = MODEL_DIR / "candidate_config.json"
    existing_outputs = [
        SUBMIT_PATH,
        validation_predictions_path,
        oof_predictions_path,
        fold_metrics_path,
        validation_metrics_path,
        config_path,
    ]
    if all(path.exists() for path in existing_outputs) and candidate_config_matches(config_path, SPEC):
        print(f"{RUN_ID}: reusing existing artifacts", flush=True)
        create_run_report(
            prediction_path=SUBMIT_PATH,
            run_id=RUN_ID,
            run_name=RUN_NAME,
            validation_metrics_path=validation_metrics_path,
            validation_predictions_path=validation_predictions_path,
            model_name=RUN_NAME,
            model_version=MODEL_VERSION,
            model_description=model_description(pd.read_csv(validation_metrics_path), pd.read_csv(fold_metrics_path)),
        )
        build_dashboard()
        return

    bundle = build_feature_bundle(DATA_DIR)
    labels = bundle.base.train_df[["forecast_kst_dtm", *TARGET_COLS]].copy()
    labels["forecast_kst_dtm"] = pd.to_datetime(labels["forecast_kst_dtm"])
    sample_submission = read_csv(DATA_DIR / "sample_submission.csv")
    sample_submission["forecast_kst_dtm"] = pd.to_datetime(sample_submission["forecast_kst_dtm"])
    oof_rows: list[pd.DataFrame] = []
    fold_metric_rows: list[dict[str, Any]] = []
    best_iterations: dict[str, list[int]] = {target: [] for target in TARGET_COLS}

    for fold in rolling_fold_definitions():
        target = fold.target
        valid_mask = (
            labels[target].notna()
            & labels["forecast_kst_dtm"].ge(fold.valid_start)
            & labels["forecast_kst_dtm"].lt(fold.valid_end)
        )
        if not valid_mask.any():
            raise ValueError(f"{target} {fold.fold_id}: empty validation mask")

        x_fit, y_fit = long_fit_frame(bundle, labels, before=fold.train_end)
        x_valid = target_feature_frame(bundle, target, "train").loc[valid_mask].reindex(columns=x_fit.columns)
        y_valid = labels.loc[valid_mask, target] / CAPACITY_KWH[target]

        model = make_shared_model(1400, early_stopping=True)
        model.fit(
            x_fit,
            y_fit,
            eval_set=[(x_valid, y_valid)],
            eval_metric="mae",
            callbacks=[lgb.early_stopping(80, verbose=False)],
        )
        best_iter = best_iteration(model, 1400)
        best_iterations[target].append(best_iter)
        pred_cf_raw = np.asarray(model.predict(x_valid), dtype=float)
        pred_raw_kwh = pred_cf_raw * CAPACITY_KWH[target]
        pred_kwh = clip_kwh(pred_raw_kwh, target, SPEC.clip_policy)
        pred_frame = prediction_frame(
            labels,
            target,
            valid_mask,
            pred_kwh,
            fold.fold_id,
            pred_raw_kwh=pred_raw_kwh,
            pred_cf_raw=pred_cf_raw,
        )
        oof_rows.append(pred_frame)
        metrics = metrics_from_predictions(target, pred_frame)
        fold_metric_rows.append(
            {
                "candidate": RUN_ID,
                "target": target,
                "fold_id": fold.fold_id,
                "train_rows": int(len(x_fit)),
                "valid_rows": int(valid_mask.sum()),
                "best_iteration": int(best_iter),
                "one_minus_nmae": metrics.get("official_one_minus_nmae"),
                "ficr": metrics.get("official_ficr"),
                **metrics,
            }
        )
        print(
            f"{RUN_ID} {target} {fold.fold_id}: score={metrics['official_score']:.5f} "
            f"mae={metrics['mae']:.1f} best_iter={best_iter}",
            flush=True,
        )

    final_iter = max(100, int(np.median([item for values in best_iterations.values() for item in values])))
    x_final, y_final = long_fit_frame(bundle, labels, before=None, full=True)
    final_model = make_shared_model(final_iter, early_stopping=False)
    final_model.fit(x_final, y_final)
    final_model.booster_.save_model(str(MODEL_DIR / "shared_capacity.txt"))
    pd.Series(x_final.columns, name="feature").to_csv(MODEL_DIR / "feature_schema.csv", index=False)

    submission = sample_submission[["forecast_id", "forecast_kst_dtm"]].copy()
    raw_submission = submission.copy()
    for target in TARGET_COLS:
        x_test = target_feature_frame(bundle, target, "test").reindex(columns=x_final.columns)
        pred_cf_raw = np.asarray(final_model.predict(x_test), dtype=float)
        pred_raw = pred_cf_raw * CAPACITY_KWH[target]
        submission[target] = clip_kwh(pred_raw, target, SPEC.clip_policy)
        raw_submission[target] = pred_raw

    oof = pd.concat(oof_rows, ignore_index=True).sort_values(["target", "forecast_kst_dtm", "fold_id"])
    fold_metrics = pd.DataFrame(fold_metric_rows)
    final_n_estimators = {target: int(np.median(values)) for target, values in best_iterations.items()}
    validation_metrics = aggregate_target_metrics(fold_metrics, oof, final_n_estimators)

    oof.to_csv(oof_predictions_path, index=False, encoding="utf-8-sig")
    oof.to_csv(validation_predictions_path, index=False, encoding="utf-8-sig")
    fold_metrics.to_csv(fold_metrics_path, index=False, encoding="utf-8-sig")
    validation_metrics.to_csv(validation_metrics_path, index=False, encoding="utf-8-sig")
    submission.to_csv(SUBMIT_PATH, index=False, encoding="utf-8-sig")
    raw_submission.to_csv(MODEL_DIR / "test_raw_predictions.csv", index=False, encoding="utf-8-sig")
    config_path.write_text(
        json.dumps(
            {
                "run_id": RUN_ID,
                "family": SPEC.family,
                "objective": SPEC.objective,
                "feature_family": SPEC.feature_family,
                "clip_policy": SPEC.clip_policy,
                "sample_weight_policy": SPEC.sample_weight_policy,
                "interpolate": SPEC.interpolate,
                "regularization_profile": SPEC.regularization_profile,
                "fold_schema_version": FOLD_SCHEMA_VERSION,
                "max_estimators": SPEC.max_estimators,
                "learning_rate": SPEC.learning_rate,
                "final_n_estimators": final_n_estimators,
                "created_at_utc": utc_now_string(),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    create_run_report(
        prediction_path=SUBMIT_PATH,
        run_id=RUN_ID,
        run_name=RUN_NAME,
        validation_metrics_path=validation_metrics_path,
        validation_predictions_path=validation_predictions_path,
        model_name=RUN_NAME,
        model_version=MODEL_VERSION,
        model_description=model_description(validation_metrics, fold_metrics),
    )
    build_dashboard()
    print(json.dumps({"run_id": RUN_ID, "submit_path": str(SUBMIT_PATH)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
