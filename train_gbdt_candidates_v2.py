from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from xgboost import XGBRegressor

from accelerator_config import catboost_accelerator_params, xgboost_accelerator_params
from features_gbdt_v2 import CAPACITY_KWH, DATA_DIR, TARGET_COLS, build_feature_bundle, read_csv
from report_results import build_dashboard, create_run_report
from validation_gbdt_v2 import FOLD_SCHEMA_VERSION, official_group_metrics, rolling_fold_definitions


RANDOM_STATE = 42
REPORT_DIR = Path("reports")
EPS = 1e-9


@dataclass(frozen=True)
class CandidateSpec:
    run_id: str
    run_name: str
    family: str
    objective: str
    model_version: str
    max_estimators: int
    learning_rate: float
    feature_family: str = "spatial_full"
    clip_policy: str = "capacity"
    sample_weight_policy: str = "uniform"
    interpolate: bool = False
    regularization_profile: str = "default"


CANDIDATES: dict[str, CandidateSpec] = {
    "lgb_spatial_l1_v2_hardened": CandidateSpec(
        run_id="lgb_spatial_l1_v2_hardened",
        run_name="LightGBM Spatial L1 V2 Hardened",
        family="lightgbm",
        objective="regression_l1",
        model_version="lgb_spatial_l1_v2_hardened",
        max_estimators=1400,
        learning_rate=0.035,
        feature_family="spatial_full_hardened",
    ),
    "cat_spatial_mae_v2_hardened": CandidateSpec(
        run_id="cat_spatial_mae_v2_hardened",
        run_name="CatBoost Spatial MAE V2 Hardened",
        family="catboost",
        objective="MAE",
        model_version="cat_spatial_mae_v2_hardened",
        max_estimators=900,
        learning_rate=0.04,
        feature_family="spatial_full_hardened",
    ),
    "xgb_spatial_abs_v2_hardened": CandidateSpec(
        run_id="xgb_spatial_abs_v2_hardened",
        run_name="XGBoost Spatial Absolute Error V2 Hardened",
        family="xgboost",
        objective="reg:absoluteerror",
        model_version="xgb_spatial_abs_v2_hardened",
        max_estimators=1000,
        learning_rate=0.04,
        feature_family="spatial_full_hardened",
    ),
    "lgb_time_interaction_l1_v2": CandidateSpec(
        run_id="lgb_time_interaction_l1_v2",
        run_name="LightGBM Time Interaction L1 V2",
        family="lightgbm",
        objective="regression_l1",
        model_version="lgb_time_interaction_l1_v2",
        max_estimators=1400,
        learning_rate=0.035,
        feature_family="time_interaction",
    ),
    "lgb_direction_interaction_l1_v2": CandidateSpec(
        run_id="lgb_direction_interaction_l1_v2",
        run_name="LightGBM Direction Interaction L1 V2",
        family="lightgbm",
        objective="regression_l1",
        model_version="lgb_direction_interaction_l1_v2",
        max_estimators=1400,
        learning_rate=0.035,
        feature_family="direction_interaction",
    ),
    "lgb_gfs_only_l1_v2": CandidateSpec(
        run_id="lgb_gfs_only_l1_v2",
        run_name="LightGBM GFS Only L1 V2",
        family="lightgbm",
        objective="regression_l1",
        model_version="lgb_gfs_only_l1_v2",
        max_estimators=1400,
        learning_rate=0.035,
        feature_family="gfs_only",
    ),
    "lgb_ldaps_only_l1_v2": CandidateSpec(
        run_id="lgb_ldaps_only_l1_v2",
        run_name="LightGBM LDAPS Only L1 V2",
        family="lightgbm",
        objective="regression_l1",
        model_version="lgb_ldaps_only_l1_v2",
        max_estimators=1400,
        learning_rate=0.035,
        feature_family="ldaps_only",
    ),
    "lgb_gfs_plus_disagreement_l1_v2": CandidateSpec(
        run_id="lgb_gfs_plus_disagreement_l1_v2",
        run_name="LightGBM GFS Plus Disagreement L1 V2",
        family="lightgbm",
        objective="regression_l1",
        model_version="lgb_gfs_plus_disagreement_l1_v2",
        max_estimators=1400,
        learning_rate=0.035,
        feature_family="gfs_plus_disagreement",
    ),
    "lgb_lowwind_l1_v2": CandidateSpec(
        run_id="lgb_lowwind_l1_v2",
        run_name="LightGBM Low-Wind L1 V2",
        family="lightgbm",
        objective="regression_l1",
        model_version="lgb_lowwind_l1_v2",
        max_estimators=1400,
        learning_rate=0.035,
        feature_family="lowwind",
    ),
    "lgb_group_highwind_l1_v2": CandidateSpec(
        run_id="lgb_group_highwind_l1_v2",
        run_name="LightGBM Group High-Wind L1 V2",
        family="lightgbm",
        objective="regression_l1",
        model_version="lgb_group_highwind_l1_v2",
        max_estimators=1400,
        learning_rate=0.035,
        feature_family="group_highwind",
    ),
    "lgb_spatial_l1_official_focus_v2": CandidateSpec(
        run_id="lgb_spatial_l1_official_focus_v2",
        run_name="LightGBM Spatial L1 Official-Focus V2",
        family="lightgbm",
        objective="regression_l1",
        model_version="lgb_spatial_l1_official_focus_v2",
        max_estimators=1400,
        learning_rate=0.035,
        feature_family="spatial_full_hardened",
        sample_weight_policy="official_focus",
    ),
    "lgb_spatial_l1_generation_weighted_v2": CandidateSpec(
        run_id="lgb_spatial_l1_generation_weighted_v2",
        run_name="LightGBM Spatial L1 Generation-Weighted V2",
        family="lightgbm",
        objective="regression_l1",
        model_version="lgb_spatial_l1_generation_weighted_v2",
        max_estimators=1400,
        learning_rate=0.035,
        feature_family="spatial_full_hardened",
        sample_weight_policy="generation_weighted",
    ),
    "lgb_spatial_core_l1_v2": CandidateSpec(
        run_id="lgb_spatial_core_l1_v2",
        run_name="LightGBM Spatial Core L1 V2",
        family="lightgbm",
        objective="regression_l1",
        model_version="lgb_spatial_core_l1_v2",
        max_estimators=1400,
        learning_rate=0.035,
        feature_family="spatial_core",
    ),
    "lgb_spatial_l1_forward_interp_v2": CandidateSpec(
        run_id="lgb_spatial_l1_forward_interp_v2",
        run_name="LightGBM Spatial L1 Forward Interpolation V2",
        family="lightgbm",
        objective="regression_l1",
        model_version="lgb_spatial_l1_forward_interp_v2",
        max_estimators=1400,
        learning_rate=0.035,
        feature_family="spatial_full_hardened",
        interpolate=True,
    ),
    "lgb_spatial_l1_g3_regularized_v2": CandidateSpec(
        run_id="lgb_spatial_l1_g3_regularized_v2",
        run_name="LightGBM Spatial L1 Group3-Regularized V2",
        family="lightgbm",
        objective="regression_l1",
        model_version="lgb_spatial_l1_g3_regularized_v2",
        max_estimators=1400,
        learning_rate=0.035,
        feature_family="spatial_full_hardened",
        regularization_profile="g3_stronger",
    ),
    "gbdt_shared_capacity_v2": CandidateSpec(
        run_id="gbdt_shared_capacity_v2",
        run_name="GBDT Shared Capacity-Factor V2",
        family="lightgbm",
        objective="regression_l1",
        model_version="gbdt_shared_capacity_v2",
        max_estimators=1400,
        learning_rate=0.035,
        feature_family="shared_capacity",
    ),
    "lgb_spatial_l1_v2": CandidateSpec(
        run_id="lgb_spatial_l1_v2",
        run_name="LightGBM Spatial L1 V2",
        family="lightgbm",
        objective="regression_l1",
        model_version="lgb_spatial_l1_v2",
        max_estimators=1400,
        learning_rate=0.035,
    ),
    "cat_spatial_mae_v2": CandidateSpec(
        run_id="cat_spatial_mae_v2",
        run_name="CatBoost Spatial MAE V2",
        family="catboost",
        objective="MAE",
        model_version="cat_spatial_mae_v2",
        max_estimators=900,
        learning_rate=0.04,
    ),
    "xgb_spatial_abs_v2": CandidateSpec(
        run_id="xgb_spatial_abs_v2",
        run_name="XGBoost Spatial Absolute Error V2",
        family="xgboost",
        objective="reg:absoluteerror",
        model_version="xgb_spatial_abs_v2",
        max_estimators=1000,
        learning_rate=0.04,
    ),
    "lgb_spatial_l2_v2": CandidateSpec(
        run_id="lgb_spatial_l2_v2",
        run_name="LightGBM Spatial L2 V2",
        family="lightgbm",
        objective="regression",
        model_version="lgb_spatial_l2_v2",
        max_estimators=1400,
        learning_rate=0.035,
    ),
    "lgb_spatial_huber_v2": CandidateSpec(
        run_id="lgb_spatial_huber_v2",
        run_name="LightGBM Spatial Huber V2",
        family="lightgbm",
        objective="huber",
        model_version="lgb_spatial_huber_v2",
        max_estimators=1400,
        learning_rate=0.035,
    ),
    "lgb_highwind_l1_v2": CandidateSpec(
        run_id="lgb_highwind_l1_v2",
        run_name="LightGBM High-Wind L1 V2",
        family="lightgbm",
        objective="regression_l1",
        model_version="lgb_highwind_l1_v2",
        max_estimators=1400,
        learning_rate=0.035,
        feature_family="highwind",
    ),
    "lgb_disagreement_l1_v2": CandidateSpec(
        run_id="lgb_disagreement_l1_v2",
        run_name="LightGBM Disagreement L1 V2",
        family="lightgbm",
        objective="regression_l1",
        model_version="lgb_disagreement_l1_v2",
        max_estimators=1400,
        learning_rate=0.035,
        feature_family="disagreement",
    ),
    "cat_spatial_rmse_v2": CandidateSpec(
        run_id="cat_spatial_rmse_v2",
        run_name="CatBoost Spatial RMSE V2",
        family="catboost",
        objective="RMSE",
        model_version="cat_spatial_rmse_v2",
        max_estimators=900,
        learning_rate=0.04,
    ),
    "cat_highwind_mae_v2": CandidateSpec(
        run_id="cat_highwind_mae_v2",
        run_name="CatBoost High-Wind MAE V2",
        family="catboost",
        objective="MAE",
        model_version="cat_highwind_mae_v2",
        max_estimators=900,
        learning_rate=0.04,
        feature_family="highwind",
    ),
    "cat_disagreement_mae_v2": CandidateSpec(
        run_id="cat_disagreement_mae_v2",
        run_name="CatBoost Disagreement MAE V2",
        family="catboost",
        objective="MAE",
        model_version="cat_disagreement_mae_v2",
        max_estimators=900,
        learning_rate=0.04,
        feature_family="disagreement",
    ),
    "xgb_spatial_pseudohuber_v2": CandidateSpec(
        run_id="xgb_spatial_pseudohuber_v2",
        run_name="XGBoost Spatial Pseudo-Huber V2",
        family="xgboost",
        objective="reg:pseudohubererror",
        model_version="xgb_spatial_pseudohuber_v2",
        max_estimators=1000,
        learning_rate=0.04,
    ),
    "xgb_highwind_abs_v2": CandidateSpec(
        run_id="xgb_highwind_abs_v2",
        run_name="XGBoost High-Wind Absolute Error V2",
        family="xgboost",
        objective="reg:absoluteerror",
        model_version="xgb_highwind_abs_v2",
        max_estimators=1000,
        learning_rate=0.04,
        feature_family="highwind",
    ),
    "xgb_disagreement_abs_v2": CandidateSpec(
        run_id="xgb_disagreement_abs_v2",
        run_name="XGBoost Disagreement Absolute Error V2",
        family="xgboost",
        objective="reg:absoluteerror",
        model_version="xgb_disagreement_abs_v2",
        max_estimators=1000,
        learning_rate=0.04,
        feature_family="disagreement",
    ),
}


def utc_now_string() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def clip_capacity_factor(pred_cf: np.ndarray, target: str) -> np.ndarray:
    return clip_kwh(pred_cf.astype(float) * CAPACITY_KWH[target], target, "capacity")


def clip_upper_bound(target: str, policy: str) -> float:
    capacity = CAPACITY_KWH[target]
    if policy == "capacity":
        return float(capacity)
    if policy == "capacity_1005":
        return float(capacity * 1.005)
    if policy == "capacity_101":
        return float(capacity * 1.01)
    raise ValueError(f"Unknown clip policy: {policy}")


def clip_kwh(pred_kwh: np.ndarray, target: str, policy: str = "capacity") -> np.ndarray:
    return np.clip(pred_kwh.astype(float), 0.0, clip_upper_bound(target, policy))


def feature_family_columns(columns: list[str], family: str) -> list[str]:
    if family == "spatial_full":
        return columns

    stage1_tokens = (
        "_x_daytime_10_19",
        "_x_sector_W",
        "_x_sector_SW",
        "_x_wd_sin",
        "_x_wd_cos",
    )
    hard_weight_tokens = (
        "forecast_disagreement_index_weighted",
        "is_high_disagreement_month",
        "is_extreme_disagreement_month",
        "is_any_disagreement_month",
        "high_month_x_disagreement",
        "extreme_month_x_disagreement",
    )
    weak_direction_tokens = ("sector_NW", "is_favorable_wind_dir")
    if family == "spatial_full_hardened":
        return [
            col
            for col in columns
            if not any(token in col for token in stage1_tokens)
            and not col == "is_jan_or_dec"
        ]

    calendar_prefixes = (
        "month",
        "day",
        "hour",
        "dayofweek",
        "dayofyear",
        "season",
        "is_weekend",
        "is_winter",
        "is_jan_or_dec",
        "is_daytime_10_19",
        "doy_",
    )
    core_tokens = (
        "forecast_horizon_h",
        "ws10",
        "ws50",
        "ws80",
        "ws100",
        "wd10_",
        "wd50_",
        "wd80_",
        "wd100_",
        "shear",
        "gust",
        "surface_0_sp",
        "meanSea_0_prmsl",
        "etc_0_blh",
        "air_density",
        "wind_power_density",
        "heightAboveGround_100_100u",
        "heightAboveGround_100_100v",
        "heightAboveGround_80_u",
        "heightAboveGround_80_v",
        "heightAboveGround_10_10u",
        "heightAboveGround_10_10v",
        "heightAboveGround_2_t",
        "heightAboveGround_2_2t",
        "u50_mid",
        "v50_mid",
        "wind_component_spread",
        "local_",
    )
    highwind_tokens = ("high_wind", "cutout_risk", "gust_high")
    group_lowwind_tokens = ("low_wind",)
    group_highwind_tokens = ("_highwind_", "_cutout_risk_", "preferred_highwind_risk")
    disagreement_tokens = ("disagreement", "gfs_ldaps", "is_high_disagreement", "is_extreme_disagreement")
    time_interaction_tokens = ("is_jan_or_dec", "_x_daytime_10_19")
    direction_interaction_tokens = ("_x_sector_W", "_x_sector_SW", "_x_wd_sin", "_x_wd_cos")

    selected = []
    for col in columns:
        is_stage1_interaction = any(token in col for token in stage1_tokens)
        is_calendar = col.startswith(calendar_prefixes)
        is_group_lowwind = any(token in col for token in group_lowwind_tokens)
        is_group_highwind = any(token in col for token in group_highwind_tokens) and col.startswith(("g1_", "g2_", "g3_"))
        is_stage2_group_wind = is_group_lowwind or is_group_highwind
        is_disagreement = any(token in col for token in disagreement_tokens)
        is_core = (
            (is_calendar and not is_disagreement)
            or any(token in col for token in core_tokens)
        ) and not is_stage1_interaction and not is_stage2_group_wind
        is_highwind = any(token in col for token in highwind_tokens)
        is_hard_weighted_disagreement = any(token in col for token in hard_weight_tokens)
        is_clean_base_disagreement = is_disagreement and not is_hard_weighted_disagreement and not is_stage1_interaction
        is_weak_direction = any(token in col for token in weak_direction_tokens)
        is_time_interaction = any(token in col for token in time_interaction_tokens)
        is_direction_interaction = any(token in col for token in direction_interaction_tokens)
        is_gfs = col.startswith(("gfs_", "g1_gfs_", "g2_gfs_", "g3_gfs_")) or "_gfs_" in col
        is_ldaps = col.startswith(("ldaps_", "g1_ldaps_", "g2_ldaps_", "g3_ldaps_")) or "_ldaps_" in col
        is_gfs_signal = is_gfs and not is_disagreement and not is_stage2_group_wind
        is_ldaps_signal = is_ldaps and not is_disagreement and not is_stage2_group_wind
        if family in {"spatial_core", "shared_capacity"} and is_core:
            selected.append(col)
        elif family == "highwind" and (is_core or is_highwind):
            selected.append(col)
        elif family == "disagreement" and (is_core or is_disagreement):
            selected.append(col)
        elif family == "gfs_only" and ((is_calendar and not is_disagreement) or is_gfs_signal):
            selected.append(col)
        elif family == "ldaps_only" and ((is_calendar and not is_disagreement) or is_ldaps_signal):
            selected.append(col)
        elif family == "gfs_plus_disagreement" and (
            is_calendar
            or is_gfs_signal
            or is_clean_base_disagreement
        ):
            selected.append(col)
        elif family == "lowwind" and (is_core or is_group_lowwind):
            selected.append(col)
        elif family == "group_highwind" and (is_core or is_group_highwind):
            selected.append(col)
        elif family == "time_interaction" and (
            (is_core and not is_weak_direction)
            or is_clean_base_disagreement
            or is_time_interaction
        ):
            selected.append(col)
        elif family == "direction_interaction" and (
            (is_core and not is_weak_direction)
            or is_clean_base_disagreement
            or is_direction_interaction
        ):
            selected.append(col)
    if not selected:
        raise ValueError(f"Feature family {family} selected no columns")
    return selected


def select_feature_frame(frame: pd.DataFrame, family: str) -> pd.DataFrame:
    selected = frame.loc[:, feature_family_columns(list(frame.columns), family)].copy()
    return coerce_numeric_frame(selected)


def coerce_numeric_frame(frame: pd.DataFrame) -> pd.DataFrame:
    selected = frame.copy()
    for col in selected.columns:
        if not pd.api.types.is_numeric_dtype(selected[col]):
            selected[col] = pd.to_numeric(selected[col], errors="coerce")
    return selected


def fold_masks(labels: pd.DataFrame, target: str, fold: Any) -> tuple[pd.Series, pd.Series]:
    train_mask = (
        labels[target].notna()
        & (labels["forecast_kst_dtm"] >= fold.train_start)
        & (labels["forecast_kst_dtm"] < fold.train_end)
    )
    valid_mask = (
        labels[target].notna()
        & (labels["forecast_kst_dtm"] >= fold.valid_start)
        & (labels["forecast_kst_dtm"] < fold.valid_end)
    )
    return train_mask, valid_mask


def target_hyperparams(target: str, family: str, profile: str = "default") -> dict[str, Any]:
    if family == "lightgbm":
        if profile == "g3_stronger_lambda" and target == "kpx_group_3":
            return {"num_leaves": 31, "min_child_samples": 120, "reg_lambda": 6.0, "colsample_bytree": 0.70}
        if profile == "g3_stronger" and target == "kpx_group_3":
            return {"num_leaves": 31, "min_child_samples": 120, "reg_lambda": 4.0, "colsample_bytree": 0.70}
        if target == "kpx_group_3":
            return {"num_leaves": 47, "min_child_samples": 80, "reg_lambda": 2.0, "colsample_bytree": 0.78}
        return {"num_leaves": 79, "min_child_samples": 45, "reg_lambda": 1.0, "colsample_bytree": 0.85}
    if family == "catboost":
        if target == "kpx_group_3":
            return {"depth": 5, "l2_leaf_reg": 10.0}
        return {"depth": 6, "l2_leaf_reg": 7.0}
    if family == "xgboost":
        if target == "kpx_group_3":
            return {"max_depth": 5, "min_child_weight": 12.0, "reg_lambda": 3.0, "colsample_bytree": 0.78}
        return {"max_depth": 6, "min_child_weight": 6.0, "reg_lambda": 2.0, "colsample_bytree": 0.85}
    return {}


def make_model(spec: CandidateSpec, target: str, n_estimators: int, early_stopping: bool) -> Any:
    params = target_hyperparams(target, spec.family, spec.regularization_profile)
    if spec.family == "lightgbm":
        return lgb.LGBMRegressor(
            objective=spec.objective,
            metric="mae",
            boosting_type="gbdt",
            n_estimators=n_estimators,
            learning_rate=spec.learning_rate,
            max_depth=-1,
            subsample=0.9,
            subsample_freq=1,
            reg_alpha=0.05,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            force_col_wise=True,
            verbosity=-1,
            **params,
        )
    if spec.family == "catboost":
        cat_params = {
            "loss_function": spec.objective,
            "eval_metric": "MAE",
            "iterations": n_estimators,
            "learning_rate": spec.learning_rate,
            "random_seed": RANDOM_STATE,
            "verbose": False,
            "allow_writing_files": False,
            "thread_count": -1,
            **catboost_accelerator_params(),
            **params,
        }
        if early_stopping:
            cat_params.update({"od_type": "Iter", "od_wait": 80})
        return CatBoostRegressor(**cat_params)
    if spec.family == "xgboost":
        return XGBRegressor(
            objective=spec.objective,
            eval_metric="mae",
            n_estimators=n_estimators,
            learning_rate=spec.learning_rate,
            subsample=0.9,
            reg_alpha=0.05,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            tree_method="hist",
            early_stopping_rounds=80 if early_stopping else None,
            verbosity=0,
            **xgboost_accelerator_params(),
            **params,
        )
    raise ValueError(f"Unknown family: {spec.family}")


def fit_model(
    spec: CandidateSpec,
    target: str,
    x_fit: pd.DataFrame,
    y_fit: pd.Series,
    x_valid: pd.DataFrame | None,
    y_valid: pd.Series | None,
    n_estimators: int,
    early_stopping: bool,
    sample_weight_fit: np.ndarray | None = None,
    sample_weight_valid: np.ndarray | None = None,
) -> Any:
    model = make_model(spec, target, n_estimators=n_estimators, early_stopping=early_stopping)
    if spec.family == "lightgbm":
        callbacks = []
        eval_set = None
        if early_stopping and x_valid is not None and y_valid is not None:
            callbacks = [lgb.early_stopping(80, verbose=False)]
            eval_set = [(x_valid, y_valid)]
        eval_sample_weight = [sample_weight_valid] if eval_set is not None and sample_weight_valid is not None else None
        model.fit(
            x_fit,
            y_fit,
            sample_weight=sample_weight_fit,
            eval_set=eval_set,
            eval_sample_weight=eval_sample_weight,
            eval_metric="mae",
            callbacks=callbacks,
        )
        return model
    if spec.family == "catboost":
        eval_set = (x_valid, y_valid) if early_stopping and x_valid is not None and y_valid is not None else None
        model.fit(
            x_fit,
            y_fit,
            sample_weight=sample_weight_fit,
            eval_set=eval_set,
            use_best_model=eval_set is not None,
            verbose=False,
        )
        return model
    if spec.family == "xgboost":
        eval_set = [(x_valid, y_valid)] if early_stopping and x_valid is not None and y_valid is not None else None
        eval_sample_weight = [sample_weight_valid] if eval_set is not None and sample_weight_valid is not None else None
        model.fit(
            x_fit,
            y_fit,
            sample_weight=sample_weight_fit,
            eval_set=eval_set,
            sample_weight_eval_set=eval_sample_weight,
            verbose=False,
        )
        return model
    raise ValueError(f"Unknown family: {spec.family}")


def best_iteration(model: Any, fallback: int) -> int:
    for attr in ["best_iteration_", "best_iteration"]:
        value = getattr(model, attr, None)
        if value is not None:
            try:
                ivalue = int(value)
            except Exception:
                continue
            if ivalue >= 0:
                return ivalue + 1 if attr == "best_iteration" else max(1, ivalue)
    if hasattr(model, "get_best_iteration"):
        value = model.get_best_iteration()
        if value is not None and int(value) >= 0:
            return int(value) + 1
    return fallback


def prediction_frame(
    labels: pd.DataFrame,
    target: str,
    mask: pd.Series,
    pred_kwh: np.ndarray,
    fold_id: str,
    pred_raw_kwh: np.ndarray | None = None,
    pred_cf_raw: np.ndarray | None = None,
) -> pd.DataFrame:
    actual = labels.loc[mask, target].to_numpy(dtype=float)
    out = pd.DataFrame(
        {
            "fold_id": fold_id,
            "forecast_kst_dtm": labels.loc[mask, "forecast_kst_dtm"].to_numpy(),
            "target": target,
            "actual": actual,
            "prediction": pred_kwh.astype(float),
        }
    )
    if pred_raw_kwh is not None:
        out["prediction_raw"] = pred_raw_kwh.astype(float)
    if pred_cf_raw is not None:
        out["prediction_cf_raw"] = pred_cf_raw.astype(float)
    out["residual"] = out["prediction"] - out["actual"]
    out["abs_error"] = out["residual"].abs()
    out["error_rate"] = out["abs_error"] / CAPACITY_KWH[target]
    out["is_official_eval"] = out["actual"] >= CAPACITY_KWH[target] * 0.10
    out["month"] = pd.to_datetime(out["forecast_kst_dtm"]).dt.month
    out["hour"] = pd.to_datetime(out["forecast_kst_dtm"]).dt.hour
    return out


def metrics_from_predictions(target: str, pred: pd.DataFrame) -> dict[str, Any]:
    metrics = official_group_metrics(
        target,
        pred["actual"].to_numpy(dtype=float),
        pred["prediction"].to_numpy(dtype=float),
    )
    return metrics


def sample_weights(labels: pd.DataFrame, target: str, mask: pd.Series, policy: str) -> np.ndarray | None:
    if policy == "uniform":
        return None

    cf = (labels.loc[mask, target].to_numpy(dtype=float) / CAPACITY_KWH[target]).clip(0.0, 1.2)
    if policy == "official_focus":
        return np.where(cf < 0.10, 0.25, 1.0).astype(float)
    if policy == "generation_weighted":
        return (0.35 + 0.65 * np.clip(cf, 0.0, 1.0)).astype(float)

    raise ValueError(f"Unknown sample weight policy: {policy}")


def candidate_config_matches(path: Path, spec: CandidateSpec) -> bool:
    if not path.exists():
        return False
    try:
        config = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return False
    expected = {
        "run_id": spec.run_id,
        "family": spec.family,
        "objective": spec.objective,
        "feature_family": spec.feature_family,
        "clip_policy": spec.clip_policy,
        "sample_weight_policy": spec.sample_weight_policy,
        "interpolate": spec.interpolate,
        "regularization_profile": spec.regularization_profile,
    }
    defaults = {
        "sample_weight_policy": "uniform",
        "interpolate": False,
        "regularization_profile": "default",
    }
    if not all(config.get(key, defaults.get(key)) == value for key, value in expected.items()):
        return False

    config_schema = config.get("fold_schema_version")
    if config_schema == FOLD_SCHEMA_VERSION:
        return True

    # Early v2 artifacts were produced with the original 3-fold schema before
    # this metadata field existed. Keep them reusable so Phase 5 does not
    # retrain identical 3-fold candidates just to rewrite config metadata.
    if config_schema is None and FOLD_SCHEMA_VERSION == "rolling_3fold_v1":
        return True

    return False


def train_candidate(spec: CandidateSpec, bundle: Any, output_root: Path, report_dir: Path) -> dict[str, Any]:
    labels = bundle.base.train_df[["forecast_kst_dtm", *TARGET_COLS]].copy()
    sample_submission = read_csv(DATA_DIR / "sample_submission.csv")
    model_dir = output_root / f"{spec.run_id}_models"
    model_dir.mkdir(parents=True, exist_ok=True)
    submit_path = output_root / f"{spec.run_id}_submit.csv"
    validation_predictions_path = model_dir / "validation_predictions.csv"
    oof_predictions_path = model_dir / "oof_predictions.csv"
    fold_metrics_path = model_dir / "fold_metrics.csv"
    validation_metrics_path = model_dir / "validation_metrics.csv"

    existing_outputs = [
        submit_path,
        validation_predictions_path,
        oof_predictions_path,
        fold_metrics_path,
        validation_metrics_path,
        model_dir / "candidate_config.json",
    ]
    if all(path.exists() for path in existing_outputs) and candidate_config_matches(model_dir / "candidate_config.json", spec):
        print(f"{spec.run_id}: reusing existing artifacts", flush=True)
        validation_metrics = pd.read_csv(validation_metrics_path)
        fold_metrics = pd.read_csv(fold_metrics_path)
        model_info = {
            "model_name": spec.run_name,
            "model_version": spec.model_version,
            "description": model_description(spec, validation_metrics, fold_metrics),
        }
        run = create_run_report(
            prediction_path=submit_path,
            run_id=spec.run_id,
            run_name=spec.run_name,
            validation_metrics_path=validation_metrics_path,
            validation_predictions_path=validation_predictions_path,
            model_name=model_info["model_name"],
            model_version=model_info["model_version"],
            model_description=model_info["description"],
        )
        return {
            "run": run,
            "validation_metrics": validation_metrics,
            "fold_metrics": fold_metrics,
            "paths": {
                "submit_path": str(submit_path),
                "model_dir": str(model_dir),
                "oof_predictions_path": str(oof_predictions_path),
                "fold_metrics_path": str(fold_metrics_path),
                "validation_metrics_path": str(validation_metrics_path),
            },
        }

    oof_rows = []
    fold_metric_rows = []
    final_predictions = sample_submission[["forecast_id", "forecast_kst_dtm"]].copy()
    raw_final_predictions = sample_submission[["forecast_id", "forecast_kst_dtm"]].copy()
    final_n_estimators: dict[str, int] = {}
    selected_feature_columns: dict[str, list[str]] = {}

    for target in TARGET_COLS:
        x_train = select_feature_frame(bundle.x_train[target], spec.feature_family)
        x_test = coerce_numeric_frame(bundle.x_test[target].loc[:, x_train.columns])
        selected_feature_columns[target] = list(x_train.columns)
        target_best_iterations = []
        target_folds = [fold for fold in rolling_fold_definitions() if fold.target == target]

        for fold in target_folds:
            train_mask, valid_mask = fold_masks(labels, target, fold)
            if not train_mask.any() or not valid_mask.any():
                raise ValueError(f"{spec.run_id} {target} {fold.fold_id}: empty train or validation mask")

            y_fit = labels.loc[train_mask, target] / CAPACITY_KWH[target]
            y_valid = labels.loc[valid_mask, target] / CAPACITY_KWH[target]
            fit_weight = sample_weights(labels, target, train_mask, spec.sample_weight_policy)
            valid_weight = sample_weights(labels, target, valid_mask, spec.sample_weight_policy)
            model = fit_model(
                spec,
                target,
                x_train.loc[train_mask],
                y_fit,
                x_train.loc[valid_mask],
                y_valid,
                n_estimators=spec.max_estimators,
                early_stopping=True,
                sample_weight_fit=fit_weight,
                sample_weight_valid=valid_weight,
            )
            best_iter = best_iteration(model, spec.max_estimators)
            target_best_iterations.append(best_iter)
            pred_cf_raw = np.asarray(model.predict(x_train.loc[valid_mask]), dtype=float)
            pred_raw_kwh = pred_cf_raw * CAPACITY_KWH[target]
            pred_kwh = clip_kwh(pred_raw_kwh, target, spec.clip_policy)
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
                    "candidate": spec.run_id,
                    "target": target,
                    "fold_id": fold.fold_id,
                    "train_rows": int(train_mask.sum()),
                    "valid_rows": int(valid_mask.sum()),
                    "best_iteration": int(best_iter),
                    "one_minus_nmae": metrics.get("official_one_minus_nmae"),
                    "ficr": metrics.get("official_ficr"),
                    **metrics,
                }
            )
            print(
                f"{spec.run_id} {target} {fold.fold_id}: "
                f"score={metrics['official_score']:.5f} mae={metrics['mae']:.1f} best_iter={best_iter}",
                flush=True,
            )

        final_iter = max(80, int(np.median(target_best_iterations)))
        final_n_estimators[target] = final_iter
        full_mask = labels[target].notna()
        final_y = labels.loc[full_mask, target] / CAPACITY_KWH[target]
        final_weight = sample_weights(labels, target, full_mask, spec.sample_weight_policy)
        final_model = fit_model(
            spec,
            target,
            x_train.loc[full_mask],
            final_y,
            None,
            None,
            n_estimators=final_iter,
            early_stopping=False,
            sample_weight_fit=final_weight,
        )
        pred_test_cf_raw = np.asarray(final_model.predict(x_test), dtype=float)
        pred_test_raw = pred_test_cf_raw * CAPACITY_KWH[target]
        pred_test = clip_kwh(pred_test_raw, target, spec.clip_policy)
        final_predictions[target] = pred_test
        raw_final_predictions[target] = pred_test_raw
        save_model(final_model, spec, model_dir / f"{target}")

    oof = pd.concat(oof_rows, ignore_index=True).sort_values(["target", "forecast_kst_dtm", "fold_id"])
    fold_metrics = pd.DataFrame(fold_metric_rows)
    validation_metrics = aggregate_target_metrics(fold_metrics, oof, final_n_estimators)

    oof.to_csv(oof_predictions_path, index=False, encoding="utf-8-sig")
    oof.to_csv(validation_predictions_path, index=False, encoding="utf-8-sig")
    fold_metrics.to_csv(fold_metrics_path, index=False, encoding="utf-8-sig")
    validation_metrics.to_csv(validation_metrics_path, index=False, encoding="utf-8-sig")
    final_predictions.to_csv(submit_path, index=False, encoding="utf-8-sig")
    raw_final_predictions.to_csv(model_dir / "test_raw_predictions.csv", index=False, encoding="utf-8-sig")
    for target in TARGET_COLS:
        pd.Series(selected_feature_columns[target], name="feature").to_csv(
            model_dir / f"feature_schema_{target}.csv", index=False
        )
    pd.Series(selected_feature_columns[TARGET_COLS[0]], name="feature").to_csv(
        model_dir / "feature_schema.csv", index=False
    )
    (model_dir / "candidate_config.json").write_text(
        json.dumps(
            {
                "run_id": spec.run_id,
                "family": spec.family,
                "objective": spec.objective,
                "feature_family": spec.feature_family,
                "clip_policy": spec.clip_policy,
                "sample_weight_policy": spec.sample_weight_policy,
                "interpolate": spec.interpolate,
                "regularization_profile": spec.regularization_profile,
                "fold_schema_version": FOLD_SCHEMA_VERSION,
                "max_estimators": spec.max_estimators,
                "learning_rate": spec.learning_rate,
                "final_n_estimators": final_n_estimators,
                "selected_feature_counts": {target: len(cols) for target, cols in selected_feature_columns.items()},
                "created_at_utc": utc_now_string(),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    if final_predictions[TARGET_COLS].isna().any().any():
        raise ValueError(f"{spec.run_id}: submission has NaN predictions")
    for target in TARGET_COLS:
        if (final_predictions[target] < -EPS).any() or (final_predictions[target] > CAPACITY_KWH[target] + EPS).any():
            raise ValueError(f"{spec.run_id}: {target} predictions outside capacity clip range")

    model_info = {
        "model_name": spec.run_name,
        "model_version": spec.model_version,
        "description": model_description(spec, validation_metrics, fold_metrics),
    }
    run = create_run_report(
        prediction_path=submit_path,
        run_id=spec.run_id,
        run_name=spec.run_name,
        validation_metrics_path=validation_metrics_path,
        validation_predictions_path=validation_predictions_path,
        model_name=model_info["model_name"],
        model_version=model_info["model_version"],
        model_description=model_info["description"],
    )
    return {
        "run": run,
        "validation_metrics": validation_metrics,
        "fold_metrics": fold_metrics,
        "paths": {
            "submit_path": str(submit_path),
            "model_dir": str(model_dir),
            "oof_predictions_path": str(oof_predictions_path),
            "fold_metrics_path": str(fold_metrics_path),
            "validation_metrics_path": str(validation_metrics_path),
        },
    }


def save_model(model: Any, spec: CandidateSpec, path_prefix: Path) -> None:
    if spec.family == "lightgbm":
        model.booster_.save_model(str(path_prefix.with_suffix(".txt")))
    elif spec.family == "catboost":
        model.save_model(str(path_prefix.with_suffix(".cbm")))
    elif spec.family == "xgboost":
        model.save_model(str(path_prefix.with_suffix(".json")))
    else:
        joblib.dump(model, path_prefix.with_suffix(".joblib"))


def aggregate_target_metrics(
    fold_metrics: pd.DataFrame,
    oof: pd.DataFrame,
    final_n_estimators: dict[str, int],
) -> pd.DataFrame:
    rows = []
    for target in TARGET_COLS:
        part = oof[oof["target"].eq(target)].copy()
        metrics = metrics_from_predictions(target, part)
        target_folds = fold_metrics[fold_metrics["target"].eq(target)]
        rows.append(
            {
                "target": target,
                "train_rows": int(target_folds["train_rows"].max()),
                "valid_rows": int(len(part)),
                "official_eval_rows": int(metrics["official_eval_rows"]),
                "best_iteration": int(final_n_estimators[target]),
                "fold_score_mean": float(target_folds["official_score"].mean()),
                "fold_score_std": float(target_folds["official_score"].std(ddof=0)),
                "fold_score_robust": float(
                    target_folds["official_score"].mean() - 0.3 * target_folds["official_score"].std(ddof=0)
                ),
                "one_minus_nmae": metrics.get("official_one_minus_nmae"),
                "ficr": metrics.get("official_ficr"),
                **metrics,
            }
        )
    return pd.DataFrame(rows)


def model_description(spec: CandidateSpec, validation_metrics: pd.DataFrame, fold_metrics: pd.DataFrame) -> str:
    mean_score = float(validation_metrics["official_score"].mean())
    mean_mae = float(validation_metrics["mae"].mean())
    robust = float(
        fold_metrics["official_score"].mean() - 0.3 * fold_metrics["official_score"].std(ddof=0)
    )
    return f"""이 run은 `gbdt_weighted_ensemble` 업그레이드 계획의 v2 atomic 후보입니다.

핵심 구조:
- 모델 family: `{spec.family}`
- objective/loss: `{spec.objective}`
- feature family: `{spec.feature_family}`
- clip policy: `{spec.clip_policy}`
- sample weight policy: `{spec.sample_weight_policy}`
- weather interpolation: `{spec.interpolate}`
- regularization profile: `{spec.regularization_profile}`
- feature 생성: `features_gbdt_v2.py`
- target: 발전량 원값이 아니라 capacity factor
- 학습 단위: `kpx_group_1`, `kpx_group_2`, `kpx_group_3`별 독립 모델
- 검증 방식: `validation_gbdt_v2.py`의 target별 rolling fold
- 최종 제출 모델: 사용 가능한 전체 label row로 다시 학습

사용 feature:
- 시간 feature: hour/month/dayofyear sin/cos, winter/daytime flag 등
- GFS/LDAPS global weather 통계 및 선택된 feature family
- 터빈 좌표 기반 group별 nearest grid 및 inverse-distance weighted spatial feature
- highwind 후보는 cleaned high-wind/cutout-risk feature를 강조
- disagreement 후보는 LDAPS-GFS disagreement feature를 강조

로컬 OOF 요약:
- 평균 official-style score: {mean_score:.6f}
- 평균 MAE: {mean_mae:.2f} kWh
- fold robust score: {robust:.6f}

주의:
- 이 값은 hidden test 점수가 아니라 rolling OOF local validation 결과입니다.
- 이번 단계는 최소 후보 재학습이며, 아직 최종 v2 weighted ensemble은 만들지 않았습니다.
"""


def create_candidates_summary(
    results: list[dict[str, Any]],
    report_dir: Path,
    run_id: str = "gbdt_candidates_v2_audit",
    run_name: str = "GBDT Candidates V2 Audit",
    description: str = "Phase 3 summary for minimum atomic GBDT v2 candidates.",
) -> None:
    analysis_dir = report_dir / "analysis_runs"
    analysis_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    fold_rows = []
    for result in results:
        candidate_id = result["run"]["run_id"]
        validation_metrics = result["validation_metrics"].copy()
        fold_metrics = result["fold_metrics"].copy()
        robust = float(fold_metrics["official_score"].mean() - 0.3 * fold_metrics["official_score"].std(ddof=0))
        rows.append(
            {
                "candidate": candidate_id,
                "family": CANDIDATES[candidate_id].family,
                "objective": CANDIDATES[candidate_id].objective,
                "feature_family": CANDIDATES[candidate_id].feature_family,
                "clip_policy": CANDIDATES[candidate_id].clip_policy,
                "sample_weight_policy": CANDIDATES[candidate_id].sample_weight_policy,
                "interpolate": CANDIDATES[candidate_id].interpolate,
                "regularization_profile": CANDIDATES[candidate_id].regularization_profile,
                "mean_score": float(validation_metrics["official_score"].mean()),
                "mean_mae": float(validation_metrics["mae"].mean()),
                "fold_score_mean": float(fold_metrics["official_score"].mean()),
                "fold_score_std": float(fold_metrics["official_score"].std(ddof=0)),
                "fold_robust_score": robust,
                "submit_path": result["paths"]["submit_path"],
                "oof_predictions_path": result["paths"]["oof_predictions_path"],
            }
        )
        fold_rows.append(fold_metrics)

    summary = pd.DataFrame(rows).sort_values("fold_robust_score", ascending=False)
    all_folds = pd.concat(fold_rows, ignore_index=True)
    summary_path = analysis_dir / f"{run_id}_summary.csv"
    fold_path = analysis_dir / f"{run_id}_fold_metrics.csv"
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")
    all_folds.to_csv(fold_path, index=False, encoding="utf-8-sig")

    best = summary.iloc[0]
    run = {
        "run_id": run_id,
        "run_name": run_name,
        "run_type": "analysis",
        "analysis_type": "gbdt_candidates_v2_audit",
        "created_at_utc": utc_now_string(),
        "description": description,
        "summary": {
            "candidate_count": int(len(summary)),
            "best_candidate": str(best["candidate"]),
            "best_robust_score": float(best["fold_robust_score"]),
            "best_mean_score": float(best["mean_score"]),
            "best_mean_mae": float(best["mean_mae"]),
        },
        "summary_cards": [
            {"label": "Candidates", "value": int(len(summary)), "note": "minimum atomic v2", "format": "number"},
            {"label": "Best", "value": str(best["candidate"]), "note": "robust score 기준", "format": "text"},
            {"label": "Best Robust", "value": float(best["fold_robust_score"]), "note": "mean - 0.3*std", "format": "number"},
            {"label": "Best Score", "value": float(best["mean_score"]), "note": "OOF target mean", "format": "number"},
            {"label": "Best MAE", "value": float(best["mean_mae"]), "note": "kWh", "format": "number"},
        ],
        "candidate_summary": summary.to_dict(orient="records"),
        "fold_metrics": all_folds.to_dict(orient="records"),
        "artifacts": {
            "candidate_summary_csv_path": str(summary_path),
            "fold_metrics_csv_path": str(fold_path),
        },
    }
    report = render_candidates_report(run)
    report_ko_path = report_dir / f"{run_id}_report_ko.md"
    report_ko_path.write_text(report, encoding="utf-8")
    run["report_path"] = str(report_ko_path)
    run["report_ko_path"] = str(report_ko_path)
    run["report_markdown"] = report
    run["report_markdown_ko"] = report
    run_path = analysis_dir / f"{run_id}.json"
    run["run_json_path"] = str(run_path)
    run_path.write_text(json.dumps(run, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def render_candidates_report(run: dict[str, Any]) -> str:
    title = run.get("run_name", "GBDT v2 후보 비교 결과")
    description = run.get("description", "지정된 GBDT v2 후보를 rolling fold 기준으로 비교했습니다.")
    lines = [
        f"# {title}",
        "",
        "## 목적",
        f"- {description}",
        "- 각 후보의 rolling OOF prediction, validation metric, submit 파일을 생성하거나 기존 산출물을 재사용했습니다.",
        "- 이 결과는 최종 weighted ensemble이 아니라 후보 비교용 분석 run입니다.",
        "",
        "## 후보 요약",
        "| candidate | family | feature family | objective | clip | mean score | robust score | mean MAE |",
        "|---|---|---|---|---|---:|---:|---:|",
    ]
    for row in run["candidate_summary"]:
        lines.append(
            "| {candidate} | {family} | {feature_family} | {objective} | {clip_policy} | {mean_score:.6f} | {fold_robust_score:.6f} | {mean_mae:.2f} |".format(
                **row
            )
        )
    lines.extend(
        [
            "",
            "## 해석",
            "- 이번 결과는 hidden test 점수가 아니라 rolling OOF local validation입니다.",
            "- robust score는 `mean(fold_score) - 0.3 * std(fold_score)`입니다.",
            "- 최종 ensemble 후보 포함 여부는 robust score, fold 안정성, residual diversity를 함께 보고 결정합니다.",
        ]
    )
    return "\n".join(lines) + "\n"


def parse_candidates(value: str) -> list[str]:
    if value == "stage1":
        return [
            "lgb_spatial_l1_v2_hardened",
            "cat_spatial_mae_v2_hardened",
            "xgb_spatial_abs_v2_hardened",
            "lgb_time_interaction_l1_v2",
            "lgb_direction_interaction_l1_v2",
        ]
    if value == "stage2":
        return [
            "lgb_gfs_only_l1_v2",
            "lgb_ldaps_only_l1_v2",
            "lgb_gfs_plus_disagreement_l1_v2",
            "lgb_lowwind_l1_v2",
            "lgb_group_highwind_l1_v2",
        ]
    if value == "stage3":
        return [
            "lgb_spatial_l1_official_focus_v2",
            "lgb_spatial_l1_generation_weighted_v2",
            "lgb_spatial_core_l1_v2",
            "lgb_spatial_l1_forward_interp_v2",
            "lgb_spatial_l1_g3_regularized_v2",
        ]
    if value == "minimal":
        return ["lgb_spatial_l1_v2", "cat_spatial_mae_v2", "xgb_spatial_abs_v2"]
    if value == "phase4":
        return [
            "lgb_spatial_l2_v2",
            "lgb_spatial_huber_v2",
            "lgb_highwind_l1_v2",
            "lgb_disagreement_l1_v2",
            "cat_spatial_rmse_v2",
            "cat_highwind_mae_v2",
            "cat_disagreement_mae_v2",
            "xgb_spatial_pseudohuber_v2",
            "xgb_highwind_abs_v2",
            "xgb_disagreement_abs_v2",
        ]
    if value == "all":
        return list(CANDIDATES.keys())
    selected = [item.strip() for item in value.split(",") if item.strip()]
    unknown = [item for item in selected if item not in CANDIDATES]
    if unknown:
        raise ValueError(f"Unknown candidates: {unknown}")
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(description="Train minimum atomic GBDT v2 candidates with rolling OOF folds.")
    parser.add_argument("--candidates", default="minimal", help="'minimal', 'stage1', 'stage2', 'stage3', 'phase4', 'all', or comma-separated candidate ids.")
    parser.add_argument("--output-root", default=str(DATA_DIR), help="Output root for submit/model files.")
    parser.add_argument("--report-dir", default=str(REPORT_DIR), help="Dashboard report directory.")
    parser.add_argument("--analysis-run-id", default="gbdt_candidates_v2_audit", help="Analysis run id for candidate summary.")
    parser.add_argument("--analysis-run-name", default="GBDT Candidates V2 Audit", help="Analysis run name for candidate summary.")
    args = parser.parse_args()

    selected = parse_candidates(args.candidates)
    output_root = Path(args.output_root)
    report_dir = Path(args.report_dir)

    results = []
    bundles: dict[bool, Any] = {}
    for candidate in selected:
        spec = CANDIDATES[candidate]
        if spec.interpolate not in bundles:
            print(f"Building v2 feature bundle (interpolate={spec.interpolate})...", flush=True)
            bundles[spec.interpolate] = build_feature_bundle(DATA_DIR, interpolate=spec.interpolate)
            bundle = bundles[spec.interpolate]
            print(
                f"Feature bundle ready: {bundle.x_train[TARGET_COLS[0]].shape[0]} train rows, "
                f"{bundle.x_test[TARGET_COLS[0]].shape[0]} test rows, "
                f"{len(bundle.feature_columns[TARGET_COLS[0]])} features",
                flush=True,
            )
        print(f"Training {candidate}...", flush=True)
        results.append(train_candidate(spec, bundles[spec.interpolate], output_root, report_dir))

    create_candidates_summary(
        results,
        report_dir,
        run_id=args.analysis_run_id,
        run_name=args.analysis_run_name,
        description=f"`{args.candidates}` 선택 후보를 rolling OOF 기준으로 비교했습니다.",
    )
    build_dashboard()
    print(json.dumps({"trained_candidates": selected, "report_dir": str(report_dir)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
