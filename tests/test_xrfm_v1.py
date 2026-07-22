from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from features_xrfm_v1 import XRFMFeaturePreprocessor
from resolve_xrfm_runtime import _configured_for_target
from train_xrfm_v1 import _build_model_contract, _load_candidate
from xrfm_v1_contract import resolve_windows


ROOT = Path(__file__).resolve().parents[1]
CATALOG_PATH = ROOT / "configs/xrfm_v1_candidate_catalog_semantic.json"


def test_typed_preprocessor_does_not_scale_binary_or_one_hot() -> None:
    frame = pd.DataFrame(
        {
            "wind_speed": [1.0, 2.0, np.nan, 4.0],
            "availability_flag": [0.0, 1.0, np.nan, 0.0],
            "hour_sin": [0.0, 1.0, 0.0, -1.0],
            "hour": [0, 1, 2, 1],
            "constant": [3.0, 3.0, 3.0, 3.0],
        }
    )
    preprocessor = XRFMFeaturePreprocessor().fit(frame)
    transformed = preprocessor.transform(frame)
    metadata = preprocessor.metadata()
    rows = {row["input_column"]: row for row in metadata["feature_schema"]}

    assert rows["wind_speed"]["scaled"] is True
    assert rows["hour_sin"]["feature_type"] == "cyclic_encoded"
    assert rows["availability_flag"]["scaled"] is False
    assert rows["hour"]["feature_type"] == "categorical_raw"
    assert "constant" in metadata["dropped_constant"]
    binary_index = preprocessor.output_columns.index("availability_flag")
    assert set(transformed[:, binary_index]) <= {0.0, 1.0}
    for group in preprocessor.categorical_output_groups:
        assert np.allclose(transformed[:, group].sum(axis=1), 1.0)
    assert np.isfinite(transformed).all()


def test_inner_tune_and_score_windows_are_strictly_separate() -> None:
    timestamps = pd.date_range("2022-01-01", periods=365 * 24, freq="h")
    labels = pd.DataFrame(
        {
            "forecast_kst_dtm": timestamps,
            "kpx_group_1": np.full(len(timestamps), 8000.0),
        }
    )
    features = pd.DataFrame(
        {
            "gfs_ws100_mean": np.tile([3.0, 19.0], len(timestamps) // 2),
            "forecast_disagreement": np.linspace(0.0, 1.0, len(timestamps)),
            "gfs_source": np.ones(len(timestamps)),
        }
    )
    outer_train = pd.Series(True, index=labels.index)
    outer_valid = pd.Series(False, index=labels.index)
    outer_valid.iloc[-24:] = True
    outer_train.iloc[-24:] = False
    selection = {
        "score_window_day_candidates": [60],
        "w1_tune_days": 30,
        "coverage": {
            "minimum_score_rows": 1000,
            "minimum_eligible_rows": 300,
            "minimum_eligible_generation_mass_kwh": 1_000_000.0,
            "minimum_low_wind_rows": 25,
            "minimum_high_wind_rows": 5,
            "minimum_high_disagreement_rows": 50,
        },
    }

    windows = resolve_windows(
        labels,
        features,
        outer_train,
        outer_valid,
        target="kpx_group_1",
        selection_contract=selection,
    )

    assert not (windows.w1_train & windows.w1_tune).any()
    assert not (windows.w1_tune & windows.w1_score).any()
    assert not (windows.w2_tune & windows.w2_score).any()
    assert windows.w2_tune.equals(windows.w1_score)
    assert windows.outer_score.equals(outer_valid)
    assert labels.loc[windows.w1_tune, "forecast_kst_dtm"].max() < labels.loc[
        windows.w1_score, "forecast_kst_dtm"
    ].min()
    assert labels.loc[windows.outer_tune, "forecast_kst_dtm"].max() < labels.loc[
        windows.outer_score, "forecast_kst_dtm"
    ].min()


def test_catalog_shares_profile_across_global_and_local_and_freezes_diag() -> None:
    catalog = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    candidates = {row["candidate_id"]: row for row in catalog["candidates"]}

    for family in ("compact", "full"):
        for kernel in ("l2", "lpq"):
            global_candidate = candidates[f"{family}_global_{kernel}"]
            local_candidate = candidates[f"{family}_local_{kernel}"]
            assert global_candidate["profile"] == local_candidate["profile"]
    assert catalog["shared_constructor"]["diag"] is True
    assert all(profile["diag"] is True for profile in catalog["profiles"].values())
    assert catalog["confirmation_contract"]["g2_reselect_candidates"] is False


def test_runtime_leaf_configuration_targets_resolved_value() -> None:
    configured = _configured_for_target(1024, np.sqrt(2.0))
    resolved = int(configured * np.sqrt(2.0))

    assert abs(resolved - 1024) <= 1


def test_model_contract_uses_explicit_constructor_and_deep_copies_params() -> None:
    semantic = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    runtime = {
        "structures": {
            "global": {"configured_max_leaf_size": 42426},
            "local": {"configured_max_leaf_size": 724},
        },
        "m_batch_size": {
            "neural_compact_v1:l2_reference": 4096,
            "neural_compact_v1:lpq_reference": 256,
            "spatial_full:l2_reference": 2048,
            "spatial_full:lpq_reference": 128,
        },
    }
    candidate = _load_candidate(semantic, "compact_local_l2")
    first_params, constructor = _build_model_contract(
        semantic, runtime, candidate, seed=42
    )
    first_params["fit"]["reg"] = -1.0
    second_params, _ = _build_model_contract(
        semantic, runtime, candidate, seed=42
    )

    assert second_params["fit"]["reg"] == 0.001
    assert constructor["max_leaf_size"] == 724
    assert constructor["n_trees"] == 1
    assert constructor["n_tree_iters"] == 0
    assert constructor["number_of_splits"] is None
    assert constructor["split_method"] == "top_vector_agop_on_subset"
    assert constructor["tuning_metric"] == "mae"
    assert constructor["refill_size"] == 256
    assert constructor["overlap_fraction"] == 0.0
    assert constructor["use_temperature_tuning"] is False
    assert constructor["split_temperature"] is None
    assert constructor["time_limit_s"] is None
    assert constructor["random_state"] == 42
    assert constructor["verbose"] is True
    assert constructor["default_rfm_params"]["model"]["kernel"] == "l2"
    assert constructor["default_rfm_params"]["model"]["diag"] is True
    assert constructor["default_rfm_params"]["fit"]["iters"] == 0
