from __future__ import annotations

from features_gbdt_v2 import DATA_DIR

import train_gbdt_weighted_ensemble_v2 as base


base.RUN_ID = "gbdt_weighted_ensemble_v2_insight"
base.RUN_NAME = "GBDT Weighted Ensemble V2 Insight"
base.MODEL_VERSION = "gbdt_weighted_ensemble_v2_insight"
base.MODEL_DIR = DATA_DIR / f"{base.RUN_ID}_models"
base.OUTPUT_PATH = DATA_DIR / f"{base.RUN_ID}_submit.csv"
base.VALIDATION_PREDICTIONS_PATH = base.MODEL_DIR / "validation_predictions.csv"
base.OOF_PREDICTIONS_PATH = base.MODEL_DIR / "oof_predictions.csv"


if __name__ == "__main__":
    base.main()
