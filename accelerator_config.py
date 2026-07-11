from __future__ import annotations

import os


TRUE_VALUES = {"1", "true", "yes", "y", "on"}


def use_gpu() -> bool:
    value = os.environ.get("SEAWIND_USE_GPU", "")
    return value.strip().lower() in TRUE_VALUES


def xgboost_accelerator_params() -> dict[str, str]:
    if not use_gpu():
        return {}
    return {"device": os.environ.get("SEAWIND_XGBOOST_DEVICE", "cuda")}


def catboost_accelerator_params() -> dict[str, str]:
    if not use_gpu():
        return {}
    return {
        "task_type": "GPU",
        "devices": os.environ.get("SEAWIND_CATBOOST_DEVICES", "0"),
    }
