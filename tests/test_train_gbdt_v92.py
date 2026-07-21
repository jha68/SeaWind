from __future__ import annotations

from pathlib import Path

import pandas as pd

from gbdt_v92 import load_family_manifest, load_v92_contract
from train_gbdt_v92 import make_v92_model, training_row_fingerprint


ROOT = Path(__file__).resolve().parents[1]
CONTRACT = load_v92_contract(ROOT / "configs/gbdt_v92_contract.json")
FAMILIES = load_family_manifest(ROOT / "configs/gbdt_v92_family_manifest.json", CONTRACT)


def test_models_inherit_signed_incumbent_contract() -> None:
    cat = make_v92_model(FAMILIES["catboost"], 42)
    xgb = make_v92_model(FAMILIES["xgboost"], 42)
    assert cat.get_param("loss_function") == "MAE"
    assert cat.get_param("random_seed") == 42
    assert xgb.get_xgb_params()["objective"] == "reg:absoluteerror"
    assert xgb.get_xgb_params()["random_state"] == 42
    assert xgb.get_params()["early_stopping_rounds"] == 80


def test_seed_is_explicitly_replaced_for_confirmation() -> None:
    assert make_v92_model(FAMILIES["catboost"], 137).get_param("random_seed") == 137
    assert make_v92_model(FAMILIES["xgboost"], 137).get_xgb_params()["random_state"] == 137


def test_training_row_fingerprint_is_label_sensitive() -> None:
    labels = pd.DataFrame(
        {
            "forecast_kst_dtm": pd.to_datetime(["2023-01-01", "2023-01-02"]),
            "kpx_group_1": [1.0, 2.0],
        }
    )
    mask = pd.Series([True, True])
    original = training_row_fingerprint(labels, mask)
    changed = labels.copy()
    changed.loc[1, "kpx_group_1"] = 3.0
    assert training_row_fingerprint(changed, mask) != original
