from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from features_gbdt_v2 import CAPACITY_KWH, TARGET_COLS
from validation_gbdt_v3 import rolling_fold_definitions


ANCHOR_CONFIG = Path(
    "open/lgb_spatial_l1_mixed_a225_b025_v3_models/candidate_config.json"
)
OOF_KEYS = ["target", "fold_id", "forecast_kst_dtm"]


def _module():
    import replay_gbdt_lgb_masking_v7 as replay

    return replay


def test_load_frozen_lgb_spec_matches_anchor_objective_schema_and_weights(tmp_path):
    replay = _module()

    spec = replay.load_frozen_lgb_spec(ANCHOR_CONFIG)

    assert spec.run_id == "lgb_spatial_l1_mixed_a225_b025_v3"
    assert spec.family == "lightgbm"
    assert spec.objective == "regression_l1"
    assert spec.feature_family == "spatial_full_hardened"
    assert spec.max_estimators == 1400
    assert spec.learning_rate == pytest.approx(0.035)
    assert (spec.policy.kind, spec.policy.alpha, spec.policy.beta) == (
        "mixed",
        2.25,
        0.25,
    )
    assert set(spec.feature_schema_hashes) == set(TARGET_COLS)
    assert spec.feature_counts == {
        "kpx_group_1": 1310,
        "kpx_group_2": 1310,
        "kpx_group_3": 1311,
    }

    drifted = json.loads(ANCHOR_CONFIG.read_text(encoding="utf-8"))
    drifted["candidate"]["objective"] = "regression"
    path = tmp_path / "drifted.json"
    path.write_text(json.dumps(drifted), encoding="utf-8")
    with pytest.raises(ValueError, match="frozen.*objective"):
        replay.load_frozen_lgb_spec(path)


def _natural_grid_rows() -> pd.DataFrame:
    rows = []
    patterns = {
        "2023-01-01 00:00": {"g0", "g2"},
        "2023-01-01 01:00": {"g1"},
        "2023-01-01 02:00": set(),
        "2023-01-01 03:00": {"g3"},
    }
    for timestamp, missing in patterns.items():
        for grid_id in ("g0", "g1", "g2", "g3"):
            rows.append(
                {
                    "target": "kpx_group_1",
                    "source": "GFS",
                    "fold_id": "G12-F1",
                    "forecast_kst_dtm": timestamp,
                    "grid_id": grid_id,
                    "raw_available": grid_id not in missing,
                }
            )
    return pd.DataFrame(rows)


def test_mask_prototypes_use_only_history_and_preserve_block_and_grid_pattern():
    replay = _module()
    natural = _natural_grid_rows()
    future = natural.assign(fold_id="G12-F2", raw_available=False)

    blocks = replay.derive_mask_blocks(
        pd.concat([natural, future], ignore_index=True), ["G12-F1"]
    )

    assert blocks[["block_length_hours", "grid_pattern"]].to_dict("records") == [
        {
            "block_length_hours": 2,
            "grid_pattern": (("g0", "g2"), ("g1",)),
        },
        {"block_length_hours": 1, "grid_pattern": (("g3",),)},
    ]
    poisoned = future.assign(actual=1e12, residual=-1e12)
    with pytest.raises(ValueError, match="teacher-blind"):
        replay.derive_mask_blocks(poisoned, ["G12-F2"])


def test_apply_source_mask_changes_only_copy_of_selected_raw_validation_source():
    replay = _module()
    timestamps = pd.to_datetime(["2024-01-01 00:00", "2024-01-01 01:00"])
    raw = pd.DataFrame(
        [
            {
                "source": source,
                "forecast_kst_dtm": timestamp,
                "grid_id": grid,
                "data_available_kst_dtm": timestamp - pd.Timedelta(hours=12),
                "latitude": 33.0,
                "longitude": 126.0,
                "u": float(index + 1),
                "v": float(index + 10),
            }
            for source in ("GFS", "LDAPS")
            for timestamp in timestamps
            for index, grid in enumerate(("g0", "g1"))
        ]
    )
    original = raw.copy(deep=True)
    blocks = pd.DataFrame(
        {
            "target": ["kpx_group_1"],
            "source": ["GFS"],
            "apply_start": [timestamps[0]],
            "block_length_hours": [2],
            "grid_pattern": [(('g0',), ('g1',))],
        }
    )

    masked = replay.apply_source_mask(raw, blocks, "GFS")

    pd.testing.assert_frame_equal(raw, original)
    assert masked.loc[
        masked["source"].eq("LDAPS"), ["u", "v"]
    ].notna().all().all()
    expected = {
        (timestamps[0], "g0"),
        (timestamps[1], "g1"),
    }
    actual = set(
        masked.loc[masked["u"].isna(), ["forecast_kst_dtm", "grid_id"]]
        .itertuples(index=False, name=None)
    )
    assert actual == expected
    assert masked.loc[masked["u"].isna(), "v"].isna().all()
    assert masked.loc[masked["u"].isna(), "latitude"].notna().all()


class _Booster:
    params = {"objective": "regression_l1"}


class _SignalModel:
    booster_ = _Booster()

    def predict(self, frame):
        return frame["signal"].to_numpy(dtype=float)


def _spec_without_schema_contract():
    from train_gbdt_weight_sweep_v3 import WeightSweepSpec
    from weights_gbdt_v3 import WeightPolicy

    return WeightSweepSpec(
        run_id="lgb_spatial_l1_mixed_a225_b025_v3",
        run_name="anchor",
        family="lightgbm",
        objective="regression_l1",
        feature_family="spatial_full_hardened",
        max_estimators=1400,
        learning_rate=0.035,
        policy=WeightPolicy(kind="mixed", alpha=2.25, beta=0.25),
    )


def test_train_unmasked_replay_uses_one_outer_fit_and_no_final_refit():
    replay = _module()
    fold = rolling_fold_definitions()[0]
    calls = []

    def feature_builder(*, fold, target, mask_blocks=None, source=None):
        assert mask_blocks is None
        return replay.ReplayFoldFeatures(
            x_fit=pd.DataFrame({"signal": [0.1, 0.2]}),
            y_fit_kwh=pd.Series([2160.0, 4320.0]),
            x_valid=pd.DataFrame({"signal": [0.3, 0.4]}),
            y_valid_kwh=pd.Series([6480.0, 8640.0]),
            valid_keys=pd.DataFrame(
                {"forecast_kst_dtm": [fold.valid_start, fold.valid_start + pd.Timedelta(hours=1)]}
            ),
        )

    def fit_model_fn(**kwargs):
        calls.append(kwargs)
        return _SignalModel()

    result = replay.train_unmasked_replay(
        fold,
        fold.target,
        _spec_without_schema_contract(),
        feature_builder,
        fit_model_fn=fit_model_fn,
    )

    assert len(calls) == 1
    assert calls[0]["early_stopping"] is True
    assert calls[0]["n_estimators"] == 1400
    assert result.loc[:, OOF_KEYS].to_dict("records") == [
        {
            "target": fold.target,
            "fold_id": fold.fold_id,
            "forecast_kst_dtm": fold.valid_start,
        },
        {
            "target": fold.target,
            "fold_id": fold.fold_id,
            "forecast_kst_dtm": fold.valid_start + pd.Timedelta(hours=1),
        },
    ]
    np.testing.assert_allclose(result["prediction"], [6480.0, 8640.0])


def test_replay_parity_requires_exact_oof_keys_and_1e9_kwh_tolerance():
    replay = _module()
    anchor = pd.DataFrame(
        {
            "target": ["kpx_group_1"],
            "fold_id": ["G12-F1"],
            "forecast_kst_dtm": ["2023-01-01"],
            "prediction": [100.0],
        }
    )
    replay.assert_replay_parity(anchor, anchor.assign(prediction=100.0 + 5e-10))
    with pytest.raises(ValueError, match="prediction parity"):
        replay.assert_replay_parity(anchor, anchor.assign(prediction=100.0 + 2e-9))
    with pytest.raises(ValueError, match="OOF key"):
        replay.assert_replay_parity(
            anchor,
            anchor.assign(forecast_kst_dtm="2023-01-01 01:00"),
        )


def _oof(values):
    rows = []
    for index, (target, prediction) in enumerate(values.items()):
        rows.append(
            {
                "target": target,
                "fold_id": "F1",
                "forecast_kst_dtm": pd.Timestamp("2024-01-01")
                + pd.Timedelta(hours=index),
                "actual": 100.0,
                "prediction": prediction,
                "capacity": CAPACITY_KWH[target],
            }
        )
    return pd.DataFrame(rows)


def test_masked_baseline_replaces_only_lgb_slot_and_clips_capacity():
    replay = _module()
    ensemble = _oof(
        {"kpx_group_1": 21590.0, "kpx_group_2": 20.0, "kpx_group_3": 30.0}
    )
    anchor_lgb = _oof(
        {"kpx_group_1": 100.0, "kpx_group_2": 22.0, "kpx_group_3": 32.0}
    )
    masked_lgb = _oof(
        {"kpx_group_1": 1000.0, "kpx_group_2": 42.0, "kpx_group_3": 12.0}
    )

    result = replay.build_masked_slot_baseline(ensemble, anchor_lgb, masked_lgb)
    expected = ensemble["prediction"] + ensemble["target"].map(
        replay.LGB_SLOT_WEIGHTS
    ) * (masked_lgb["prediction"] - anchor_lgb["prediction"])
    np.testing.assert_allclose(
        result["prediction"],
        np.minimum(np.maximum(expected, 0.0), result["capacity"]),
        atol=1e-12,
    )
    pd.testing.assert_frame_equal(
        result.drop(columns="prediction"), ensemble.drop(columns="prediction")
    )


def test_parity_failure_emits_no_masked_fold_or_artifact(tmp_path):
    replay = _module()
    fold = rolling_fold_definitions()[0]
    anchor = pd.DataFrame(
        {
            "target": [fold.target],
            "fold_id": [fold.fold_id],
            "forecast_kst_dtm": [fold.valid_start],
            "actual": [100.0],
            "prediction": [100.0],
        }
    )
    builder_calls = []

    def feature_builder(*, fold, target, mask_blocks=None, source=None):
        builder_calls.append(mask_blocks is not None)
        signal = 0.2 if mask_blocks is None else 0.3
        return replay.ReplayFoldFeatures(
            x_fit=pd.DataFrame({"signal": [0.1]}),
            y_fit_kwh=pd.Series([100.0]),
            x_valid=pd.DataFrame({"signal": [signal]}),
            y_valid_kwh=pd.Series([100.0]),
            valid_keys=pd.DataFrame({"forecast_kst_dtm": [fold.valid_start]}),
        )

    natural = pd.DataFrame(
        {
            "target": [fold.target],
            "source": ["GFS"],
            "fold_id": ["history"],
            "forecast_kst_dtm": [fold.valid_start - pd.Timedelta(days=1)],
            "missing_grid_ids": [("g0",)],
        }
    )
    with pytest.raises(ValueError, match="prediction parity"):
        replay.run_masked_replay_control(
            anchor,
            _spec_without_schema_contract(),
            natural,
            feature_builder,
            output_root=tmp_path,
            source="GFS",
            fold_definitions=[fold],
            history_folds_by_fold={fold.fold_id: ("history",)},
            fit_model_fn=lambda **_kwargs: _SignalModel(),
        )

    assert builder_calls == [False]
    assert not (tmp_path / "reports/artifacts/gbdt_v7_lgb_masked_replay").exists()


def test_successful_control_has_nine_fits_zero_refits_and_atomic_split_artifacts(
    tmp_path,
):
    replay = _module()
    folds = rolling_fold_definitions()
    anchor_rows = []
    natural_rows = []
    history = {}
    for index, fold in enumerate(folds):
        signal = 0.10 + index * 0.01
        anchor_rows.append(
            {
                "target": fold.target,
                "fold_id": fold.fold_id,
                "forecast_kst_dtm": fold.valid_start,
                "actual": signal * CAPACITY_KWH[fold.target],
                "prediction": signal * CAPACITY_KWH[fold.target],
            }
        )
        history_id = f"history-{index}"
        history[(fold.target, fold.fold_id)] = (history_id,)
        natural_rows.append(
            {
                "target": fold.target,
                "source": "GFS",
                "fold_id": history_id,
                "forecast_kst_dtm": fold.valid_start - pd.Timedelta(days=1),
                "missing_grid_ids": ("g0",),
            }
        )
    fit_calls = []

    def feature_builder(*, fold, target, mask_blocks=None, source=None):
        index = folds.index(fold)
        base_signal = 0.10 + index * 0.01
        signal = base_signal + (0.01 if mask_blocks is not None else 0.0)
        return replay.ReplayFoldFeatures(
            x_fit=pd.DataFrame({"signal": [0.05]}),
            y_fit_kwh=pd.Series([0.05 * CAPACITY_KWH[target]]),
            x_valid=pd.DataFrame({"signal": [signal]}),
            y_valid_kwh=pd.Series([base_signal * CAPACITY_KWH[target]]),
            valid_keys=pd.DataFrame({"forecast_kst_dtm": [fold.valid_start]}),
        )

    result = replay.run_masked_replay_control(
        pd.DataFrame(anchor_rows),
        _spec_without_schema_contract(),
        pd.DataFrame(natural_rows),
        feature_builder,
        output_root=tmp_path,
        source="GFS",
        fold_definitions=folds,
        history_folds_by_fold=history,
        fit_model_fn=lambda **kwargs: fit_calls.append(kwargs) or _SignalModel(),
    )

    assert len(fit_calls) == 9
    assert result["fit_count"] == 9
    assert result["final_refit_count"] == 0
    artifact_root = tmp_path / "reports/artifacts/gbdt_v7_lgb_masked_replay"
    assert sorted(path.name for path in artifact_root.iterdir()) == [
        "mask_blocks.csv",
        "masked_predictions.csv",
        "parity.csv",
    ]
    assert not list(tmp_path.rglob("*submit*.csv"))
    assert not list(tmp_path.rglob("submission.csv"))
