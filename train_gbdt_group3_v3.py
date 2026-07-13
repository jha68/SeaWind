from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from features_gbdt_v2 import DATA_DIR, TARGET_COLS
from weights_gbdt_v3 import WeightPolicy


@dataclass(frozen=True)
class TargetCandidateSpec:
    run_id: str
    family: str
    target: str
    objective: str
    feature_family: str
    alpha: float
    regularization_profile: str = "default"
    max_estimators: int = 1400
    learning_rate: float = 0.035

    @property
    def policy(self) -> WeightPolicy:
        return WeightPolicy(kind="generation", alpha=self.alpha)


def phase2_target_specs() -> list[TargetCandidateSpec]:
    specs = [
        TargetCandidateSpec(
            run_id="lgb_g1_basic_genw_a225_v3",
            family="lightgbm",
            target="kpx_group_1",
            objective="regression_l1",
            feature_family="spatial_full",
            alpha=2.25,
        ),
        TargetCandidateSpec(
            run_id="cat_g1_hardened_genw_a225_v3",
            family="catboost",
            target="kpx_group_1",
            objective="MAE",
            feature_family="spatial_full_hardened",
            alpha=2.25,
            max_estimators=900,
            learning_rate=0.04,
        ),
        TargetCandidateSpec(
            run_id="xgb_g1_hardened_genw_a225_v3",
            family="xgboost",
            target="kpx_group_1",
            objective="reg:absoluteerror",
            feature_family="spatial_full_hardened",
            alpha=2.25,
            max_estimators=1000,
            learning_rate=0.04,
        ),
        TargetCandidateSpec(
            run_id="lgb_g3_genw_a175_v3",
            family="lightgbm",
            target="kpx_group_3",
            objective="regression_l1",
            feature_family="spatial_full_hardened",
            alpha=1.75,
        ),
        TargetCandidateSpec(
            run_id="lgb_g3_genw_a275_v3",
            family="lightgbm",
            target="kpx_group_3",
            objective="regression_l1",
            feature_family="spatial_full_hardened",
            alpha=2.75,
        ),
        TargetCandidateSpec(
            run_id="cat_g3_genw_a175_v3",
            family="catboost",
            target="kpx_group_3",
            objective="MAE",
            feature_family="spatial_full",
            alpha=1.75,
            max_estimators=900,
            learning_rate=0.04,
        ),
        TargetCandidateSpec(
            run_id="cat_g3_genw_a275_v3",
            family="catboost",
            target="kpx_group_3",
            objective="MAE",
            feature_family="spatial_full",
            alpha=2.75,
            max_estimators=900,
            learning_rate=0.04,
        ),
        TargetCandidateSpec(
            run_id="xgb_g3_genw_a175_v3",
            family="xgboost",
            target="kpx_group_3",
            objective="reg:absoluteerror",
            feature_family="spatial_full",
            alpha=1.75,
            max_estimators=1000,
            learning_rate=0.04,
        ),
        TargetCandidateSpec(
            run_id="xgb_g3_genw_a275_v3",
            family="xgboost",
            target="kpx_group_3",
            objective="reg:absoluteerror",
            feature_family="spatial_full",
            alpha=2.75,
            max_estimators=1000,
            learning_rate=0.04,
        ),
        TargetCandidateSpec(
            run_id="lgb_g3_stronger_genw_a225_v3",
            family="lightgbm",
            target="kpx_group_3",
            objective="regression_l1",
            feature_family="spatial_full_hardened",
            alpha=2.25,
            regularization_profile="g3_stronger",
        ),
        TargetCandidateSpec(
            run_id="lgb_g3_stronger_lambda_genw_a225_v3",
            family="lightgbm",
            target="kpx_group_3",
            objective="regression_l1",
            feature_family="spatial_full_hardened",
            alpha=2.25,
            regularization_profile="g3_stronger_lambda",
        ),
    ]
    if len({spec.run_id for spec in specs}) != len(specs):
        raise ValueError("Duplicate Phase 2 target candidate run id")
    if any(spec.target not in TARGET_COLS for spec in specs):
        raise ValueError("Unknown Phase 2 target")
    return specs


def target_artifact_paths(
    spec: TargetCandidateSpec,
    output_root: Path = DATA_DIR,
) -> dict[str, Path]:
    model_dir = output_root / f"{spec.run_id}_models"
    return {
        "model_dir": model_dir,
        "oof": model_dir / "oof_predictions.csv",
        "fold_metrics": model_dir / "fold_metrics.csv",
        "test_raw_predictions": model_dir / "test_raw_predictions.csv",
        "test_predictions": model_dir / "test_predictions.csv",
        "feature_schema": model_dir / "feature_schema.csv",
        "config": model_dir / "candidate_config.json",
    }
