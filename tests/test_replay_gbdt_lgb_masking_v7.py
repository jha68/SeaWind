from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import source_quality_gbdt_v7 as source_quality
from features_gbdt_v2 import CAPACITY_KWH, TARGET_COLS
from validation_gbdt_v3 import rolling_fold_definitions


ANCHOR_CONFIG = Path(
    "open/lgb_spatial_l1_mixed_a225_b025_v3_models/candidate_config.json"
)
OOF_KEYS = ["target", "fold_id", "forecast_kst_dtm"]


def _module():
    import replay_gbdt_lgb_masking_v7 as replay

    return replay


def test_replay_cli_closes_normally_when_no_teacher_blind_outage_prototype(
    tmp_path, monkeypatch, capsys
):
    replay = _module()
    anchor_config = tmp_path / "candidate_config.json"
    anchor_config.write_text("{}", encoding="utf-8")
    anchor_oof = tmp_path / "oof.csv"
    pd.DataFrame([{"target": "kpx_group_1"}]).to_csv(anchor_oof, index=False)
    monkeypatch.setattr(replay, "load_frozen_lgb_spec", lambda path: object())
    monkeypatch.setattr(
        replay,
        "load_teacher_blind_replay_availability",
        lambda *args, **kwargs: pd.DataFrame(),
    )
    monkeypatch.setattr(
        replay,
        "run_masked_replay_control",
        lambda *args, **kwargs: pytest.fail("no prototype must not train replay"),
    )

    assert (
        replay.main(
            [
                "--anchor-config",
                str(anchor_config),
                "--anchor-oof",
                str(anchor_oof),
                "--contract",
                str(tmp_path / "contract.json"),
                "--data-dir",
                str(tmp_path / "open"),
                "--output-root",
                str(tmp_path),
            ]
        )
        == 0
    )
    output = json.loads(capsys.readouterr().out)
    assert output == {
        "fit_count": 0,
        "final_refit_count": 0,
        "state": "SYNTHETIC_BASELINE_UNAVAILABLE",
    }
    closure = json.loads(
        (
            tmp_path
            / "reports/artifacts/gbdt_v7_lgb_masked_replay/closure.json"
        ).read_text(encoding="utf-8")
    )
    assert closure == {
        "eligible_sources": [],
        "fit_count": 0,
        "final_refit_count": 0,
        "reason": "NO_TEACHER_BLIND_OUTAGE_PROTOTYPE",
        "state": "SYNTHETIC_BASELINE_UNAVAILABLE",
        "version": "gbdt_v7_masked_replay_closure_v1",
    }


def test_replay_cli_executes_one_frozen_teacher_blind_source(
    tmp_path, monkeypatch, capsys
):
    replay = _module()
    anchor_config = tmp_path / "candidate_config.json"
    anchor_config.write_text("{}", encoding="utf-8")
    anchor_oof = tmp_path / "oof.csv"
    pd.DataFrame([{"target": "kpx_group_1"}]).to_csv(anchor_oof, index=False)
    availability = pd.DataFrame([{"source": "GFS"}])
    sentinel_spec = object()
    sentinel_builder = object()
    monkeypatch.setattr(replay, "load_frozen_lgb_spec", lambda path: sentinel_spec)
    monkeypatch.setattr(
        replay,
        "load_teacher_blind_replay_availability",
        lambda *args, **kwargs: availability,
    )
    monkeypatch.setattr(replay, "eligible_replay_sources", lambda rows: ["GFS"])
    monkeypatch.setattr(
        replay, "V3RawReplayFeatureBuilder", lambda data_dir: sentinel_builder
    )

    def fake_run(anchor, spec, natural, builder, **kwargs):
        assert spec is sentinel_spec
        assert natural is availability
        assert builder is sentinel_builder
        assert kwargs["source"] == "GFS"
        return {
            "fit_count": 9,
            "final_refit_count": 0,
            "artifact_root": str(tmp_path / "reports/artifacts/replay"),
        }

    monkeypatch.setattr(replay, "run_masked_replay_control", fake_run)
    assert (
        replay.main(
            [
                "--anchor-config",
                str(anchor_config),
                "--anchor-oof",
                str(anchor_oof),
                "--contract",
                str(tmp_path / "contract.json"),
                "--data-dir",
                str(tmp_path / "open"),
                "--output-root",
                str(tmp_path),
            ]
        )
        == 0
    )
    output = json.loads(capsys.readouterr().out)
    assert output["state"] == "TRAINED"
    assert output["source"] == "GFS"
    assert output["fit_count"] == 9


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
            "actual": [50.0],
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


@pytest.mark.parametrize(
    ("mutator", "message"),
    [
        (lambda frame: frame.drop(columns="actual"), "actual"),
        (lambda frame: frame.assign(actual=np.nan), "finite actual"),
        (lambda frame: frame.assign(actual=50.0 + 1e-12), "actual parity"),
    ],
)
def test_replay_parity_requires_finite_exact_actuals(mutator, message):
    replay = _module()
    anchor = pd.DataFrame(
        {
            "target": ["kpx_group_1"],
            "fold_id": ["G12-F1"],
            "forecast_kst_dtm": ["2023-01-01"],
            "actual": [50.0],
            "prediction": [100.0],
        }
    )

    with pytest.raises(ValueError, match=message):
        replay.assert_replay_parity(anchor, mutator(anchor.copy()))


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


@pytest.mark.parametrize("input_name", ["ensemble", "anchor_lgb", "masked_lgb"])
def test_masked_baseline_requires_actual_in_every_input(input_name):
    replay = _module()
    frames = {
        "ensemble": _oof({"kpx_group_1": 100.0}),
        "anchor_lgb": _oof({"kpx_group_1": 100.0}),
        "masked_lgb": _oof({"kpx_group_1": 100.0}),
    }
    frames[input_name] = frames[input_name].drop(columns="actual")

    with pytest.raises(ValueError, match="actual"):
        replay.build_masked_slot_baseline(
            frames["ensemble"], frames["anchor_lgb"], frames["masked_lgb"]
        )


def test_masked_baseline_requires_finite_exact_actuals():
    replay = _module()
    ensemble = _oof({"kpx_group_1": 100.0})
    anchor_lgb = _oof({"kpx_group_1": 100.0})
    masked_lgb = _oof({"kpx_group_1": 100.0})
    with pytest.raises(ValueError, match="finite actual"):
        replay.build_masked_slot_baseline(
            ensemble, anchor_lgb.assign(actual=np.inf), masked_lgb
        )
    with pytest.raises(ValueError, match="actual values differ"):
        replay.build_masked_slot_baseline(
            ensemble, anchor_lgb.assign(actual=100.0 + 1e-12), masked_lgb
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
            "fold_id": ["pre_oof"],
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
            history_folds_by_fold=replay.REPLAY_HISTORY_FOLDS,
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
    for target in TARGET_COLS:
        for index, history_id in enumerate(("pre_oof", "F1", "F2")):
            natural_rows.append(
                {
                    "target": target,
                    "source": "GFS",
                    "fold_id": history_id,
                    "forecast_kst_dtm": pd.Timestamp("2022-01-01")
                    + pd.Timedelta(days=index),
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
        history_folds_by_fold=replay.REPLAY_HISTORY_FOLDS,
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


def test_last_fold_parity_failure_runs_nine_fits_but_zero_masked_builds(tmp_path):
    replay = _module()
    folds = rolling_fold_definitions()
    anchor_rows = []
    natural_rows = []
    for index, fold in enumerate(folds):
        signal = 0.10 + index * 0.01
        anchor_rows.append(
            {
                "target": fold.target,
                "fold_id": fold.fold_id,
                "forecast_kst_dtm": fold.valid_start,
                "actual": signal * CAPACITY_KWH[fold.target],
                "prediction": signal * CAPACITY_KWH[fold.target]
                + (1.0 if index == len(folds) - 1 else 0.0),
            }
        )
    for target in TARGET_COLS:
        for index, history_id in enumerate(("pre_oof", "F1", "F2")):
            natural_rows.append(
                {
                    "target": target,
                    "source": "GFS",
                    "fold_id": history_id,
                    "forecast_kst_dtm": pd.Timestamp("2022-01-01")
                    + pd.Timedelta(days=index),
                    "missing_grid_ids": ("g0",),
                }
            )
    fit_calls = []
    masked_calls = []

    def feature_builder(*, fold, target, mask_blocks=None, source=None):
        index = folds.index(fold)
        masked_calls.append(mask_blocks is not None)
        signal = 0.10 + index * 0.01
        return replay.ReplayFoldFeatures(
            x_fit=pd.DataFrame({"signal": [0.05]}),
            y_fit_kwh=pd.Series([0.05 * CAPACITY_KWH[target]]),
            x_valid=pd.DataFrame({"signal": [signal]}),
            y_valid_kwh=pd.Series([signal * CAPACITY_KWH[target]]),
            valid_keys=pd.DataFrame({"forecast_kst_dtm": [fold.valid_start]}),
        )

    with pytest.raises(ValueError, match="prediction parity"):
        replay.run_masked_replay_control(
            pd.DataFrame(anchor_rows),
            _spec_without_schema_contract(),
            pd.DataFrame(natural_rows),
            feature_builder,
            output_root=tmp_path,
            source="GFS",
            fold_definitions=folds,
            history_folds_by_fold=replay.REPLAY_HISTORY_FOLDS,
            fit_model_fn=lambda **kwargs: fit_calls.append(kwargs) or _SignalModel(),
        )

    assert len(fit_calls) == 9
    assert masked_calls == [False] * 9
    assert not (tmp_path / "reports/artifacts/gbdt_v7_lgb_masked_replay").exists()


def _forecast_frame(source: str) -> pd.DataFrame:
    timestamps = pd.to_datetime(
        [
            "2022-12-31 23:00",
            "2023-01-01 00:00",
            "2023-07-01 00:00",
            "2024-01-01 00:00",
            "2024-07-01 00:00",
        ]
    )
    rows = []
    for timestamp in timestamps:
        for index, grid_id in enumerate(("g0", "g1", "g2", "g3")):
            rows.append(
                {
                    "forecast_kst_dtm": timestamp,
                    "data_available_kst_dtm": pd.Timestamp("2020-01-01 00:00"),
                    "grid_id": grid_id,
                    "latitude": 33.0 + index * 0.01,
                    "longitude": 126.0 + index * 0.01,
                    "heightAboveGround_10_10u": 1.0,
                    "heightAboveGround_10_10v": 2.0,
                    "heightAboveGround_100_100u": 3.0,
                    "heightAboveGround_100_100v": 4.0,
                    "heightAboveGround_50_50MUmax": 5.0,
                    "heightAboveGround_50_50MUmin": 4.0,
                    "heightAboveGround_50_50MVmax": 3.0,
                    "heightAboveGround_50_50MVmin": 2.0,
                }
            )
    frame = pd.DataFrame(rows)
    if source == "GFS":
        frame.loc[
            frame["forecast_kst_dtm"].eq(timestamps[0])
            & frame["grid_id"].eq("g0"),
            "heightAboveGround_100_100v",
        ] = np.nan
    return source_quality._capture_raw_provenance(frame)


def _phase0a_inputs():
    turbine_info = pd.DataFrame(
        {
            "target": TARGET_COLS,
            "turbine_latitude": [33.0, 33.0, 33.0],
            "turbine_longitude": [126.0, 126.0, 126.0],
        }
    )
    return source_quality.ForecastOnlyInputs(
        train={"GFS": _forecast_frame("GFS"), "LDAPS": _forecast_frame("LDAPS")},
        test={"GFS": _forecast_frame("GFS"), "LDAPS": _forecast_frame("LDAPS")},
        turbine_info=turbine_info,
    )


def _phase0a_contract():
    seed = json.loads(
        Path("configs/gbdt_v7_source_quality_contract_seed.json").read_text(
            encoding="utf-8"
        )
    )
    seed["availability_sha256"] = "a" * 64
    seed["config_sha256"] = "b" * 64
    return seed


def test_teacher_blind_adapter_reconstructs_raw_grid_evidence_and_frozen_folds():
    replay = _module()
    loader_calls = []

    evidence = replay.load_teacher_blind_replay_availability(
        Path("unused-open"),
        Path("unused-contract.json"),
        forecast_loader_fn=lambda path: loader_calls.append(path) or _phase0a_inputs(),
        contract_loader_fn=lambda _path: _phase0a_contract(),
    )

    assert loader_calls == [Path("unused-open")]
    assert len(evidence) == len(TARGET_COLS) * 2 * 5 * 4
    assert set(
        [
            "target",
            "source",
            "fold_id",
            "forecast_kst_dtm",
            "grid_id",
            "raw_available",
            "cutoff_ok",
            "required_vector_complete",
        ]
    ).issubset(evidence.columns)
    assert not any(
        token in column.lower()
        for column in evidence.columns
        for token in ("actual", "label", "residual", "prediction")
    )
    missing = evidence.loc[
        evidence["target"].eq("kpx_group_1")
        & evidence["source"].eq("GFS")
        & evidence["grid_id"].eq("g0")
        & evidence["forecast_kst_dtm"].dt.tz_localize(None).eq(
            pd.Timestamp("2022-12-31 23:00")
        )
    ].iloc[0]
    assert missing["required_vector_complete"] == (True, False)
    assert bool(missing["cutoff_ok"]) is True
    assert bool(missing["raw_available"]) is False
    assert set(
        evidence.loc[evidence["target"].eq("kpx_group_1"), "fold_id"]
    ) == {"pre_oof", "F1", "F2", "F3"}
    assert set(
        evidence.loc[evidence["target"].eq("kpx_group_3"), "fold_id"]
    ) == {"pre_oof", "F1", "F2", "F3"}


def test_teacher_blind_adapter_and_history_contract_are_public():
    replay = _module()
    assert "load_teacher_blind_replay_availability" in replay.__all__
    assert "REPLAY_HISTORY_FOLDS" in replay.__all__


@pytest.mark.parametrize(
    "drifted",
    [
        {"F1": ("pre_oof",), "F2": ("F1", "F2"), "F3": ("F1", "F2")},
        {"F1": ("pre_oof",), "F2": ("F1",), "F3": ("F2",)},
        {"F1": ("pre_oof",), "F2": ("F1",), "F3": ("F1", "F2", "F4")},
    ],
)
def test_teacher_blind_adapter_rejects_replay_history_drift(drifted):
    replay = _module()
    with pytest.raises(ValueError, match="history.*frozen"):
        replay.load_teacher_blind_replay_availability(
            Path("unused-open"),
            Path("unused-contract.json"),
            history_folds_by_fold=drifted,
            forecast_loader_fn=lambda _path: pytest.fail("loader must not run"),
            contract_loader_fn=lambda _path: pytest.fail("loader must not run"),
        )


def test_teacher_blind_adapter_rejects_raw_mask_provenance_drift():
    replay = _module()
    inputs = _phase0a_inputs()
    inputs.train["GFS"].loc[0, "grid_id"] = "mutated"
    with pytest.raises(ValueError, match="provenance"):
        replay.load_teacher_blind_replay_availability(
            Path("unused-open"),
            Path("unused-contract.json"),
            forecast_loader_fn=lambda _path: inputs,
            contract_loader_fn=lambda _path: _phase0a_contract(),
        )


def test_teacher_blind_adapter_rejects_missing_requested_history_fold():
    replay = _module()
    inputs = _phase0a_inputs()
    for source in ("GFS", "LDAPS"):
        shortened = inputs.train[source].loc[
            inputs.train[source]["forecast_kst_dtm"].lt(pd.Timestamp("2023-07-01"))
        ].reset_index(drop=True)
        shortened.attrs.clear()
        inputs.train[source] = source_quality._capture_raw_provenance(shortened)

    with pytest.raises(ValueError, match="missing requested history folds"):
        replay.load_teacher_blind_replay_availability(
            Path("unused-open"),
            Path("unused-contract.json"),
            forecast_loader_fn=lambda _path: inputs,
            contract_loader_fn=lambda _path: _phase0a_contract(),
        )


def test_teacher_blind_adapter_excludes_frozen_oof_terminal_boundary_row():
    replay = _module()
    inputs = _phase0a_inputs()
    terminal = pd.Timestamp("2025-01-01 00:00")
    for source in ("GFS", "LDAPS"):
        boundary = inputs.train[source].tail(4).copy()
        boundary["forecast_kst_dtm"] = terminal
        combined = pd.concat([inputs.train[source], boundary], ignore_index=True)
        inputs.train[source] = source_quality._capture_raw_provenance(combined)

    evidence = replay.load_teacher_blind_replay_availability(
        Path("unused-open"),
        Path("unused-contract.json"),
        forecast_loader_fn=lambda _path: inputs,
        contract_loader_fn=lambda _path: _phase0a_contract(),
    )

    assert evidence["forecast_kst_dtm"].dt.tz_localize(None).lt(terminal).all()


def test_derive_mask_blocks_rejects_missing_requested_history_fold():
    replay = _module()
    rows = _natural_grid_rows().assign(fold_id="F1")
    with pytest.raises(ValueError, match="missing requested history folds"):
        replay.derive_mask_blocks(rows, ("F1", "F2"))


def _artifact_frames():
    parity = pd.DataFrame(
        {
            "target": ["kpx_group_1"],
            "fold_id": ["G12-F1"],
            "forecast_kst_dtm": [pd.Timestamp("2023-01-01")],
            "actual": [100.0],
            "anchor_prediction": [110.0],
            "replay_prediction": [110.0],
            "prediction_delta_kwh": [0.0],
            "atol_kwh": [1e-9],
            "parity_status": ["PASS"],
        }
    )
    blocks = pd.DataFrame(
        {
            "target": ["kpx_group_1"],
            "source": ["GFS"],
            "prototype_fold_id": ["pre_oof"],
            "block_start": [pd.Timestamp("2022-01-01")],
            "block_end": [pd.Timestamp("2022-01-01")],
            "block_length_hours": [1],
            "grid_pattern": [(('g0',),)],
            "apply_start": [pd.Timestamp("2023-01-01")],
            "evaluation_fold_id": ["G12-F1"],
        }
    )
    masked = pd.DataFrame(
        {
            "target": ["kpx_group_1"],
            "fold_id": ["G12-F1"],
            "forecast_kst_dtm": [pd.Timestamp("2023-01-01")],
            "actual": [100.0],
            "prediction": [120.0],
            "capacity": [21600.0],
            "masked_source": ["GFS"],
        }
    )
    return parity, blocks, masked


@pytest.mark.parametrize(
    "corruptor",
    [
        lambda parity, blocks, masked: (parity.assign(parity_status="FAIL"), blocks, masked),
        lambda parity, blocks, masked: (parity, blocks.assign(block_length_hours=2), masked),
        lambda parity, blocks, masked: (parity, blocks, masked.assign(prediction=np.nan)),
        lambda parity, blocks, masked: (
            pd.concat([parity, parity], ignore_index=True),
            blocks,
            masked,
        ),
    ],
)
def test_artifact_publisher_validates_complete_staged_bundle(tmp_path, corruptor):
    replay = _module()
    frames = corruptor(*_artifact_frames())
    with pytest.raises(ValueError):
        replay._publish_artifacts(tmp_path, *frames)
    assert not (tmp_path / "reports/artifacts/gbdt_v7_lgb_masked_replay").exists()
    assert not list(tmp_path.rglob("*.tmp"))


def test_artifact_publisher_accepts_nonzero_near_tolerance_csv_round_trip(tmp_path):
    replay = _module()
    parity, blocks, masked = _artifact_frames()
    anchor_prediction = 12_345.6789012345
    replay_prediction = anchor_prediction + 8.99e-10
    parity = parity.assign(
        anchor_prediction=anchor_prediction,
        replay_prediction=replay_prediction,
        prediction_delta_kwh=replay_prediction - anchor_prediction,
    )

    destination = replay._publish_artifacts(tmp_path, parity, blocks, masked)

    published = pd.read_csv(destination / "parity.csv")
    assert published.loc[0, "prediction_delta_kwh"] != 0.0
    assert abs(
        published.loc[0, "replay_prediction"]
        - published.loc[0, "anchor_prediction"]
    ) <= published.loc[0, "atol_kwh"]


@pytest.mark.parametrize(
    ("evaluation_fold_id", "prototype_fold_id"),
    [
        ("G12-F1", "F1"),
        ("G12-F2", "F2"),
        ("G12-F4", "pre_oof"),
    ],
)
def test_artifact_publisher_rejects_prototype_outside_evaluation_history(
    tmp_path, evaluation_fold_id, prototype_fold_id
):
    replay = _module()
    parity, blocks, masked = _artifact_frames()
    parity = parity.assign(fold_id=evaluation_fold_id)
    blocks = blocks.assign(
        evaluation_fold_id=evaluation_fold_id,
        prototype_fold_id=prototype_fold_id,
    )
    masked = masked.assign(fold_id=evaluation_fold_id)

    with pytest.raises(ValueError, match="evaluation history"):
        replay._publish_artifacts(tmp_path, parity, blocks, masked)

    assert not (tmp_path / "reports/artifacts/gbdt_v7_lgb_masked_replay").exists()
    assert not list(tmp_path.rglob("*.tmp"))


def test_artifact_publisher_rechecks_destination_after_validation(monkeypatch, tmp_path):
    replay = _module()
    destination = tmp_path / "reports/artifacts/gbdt_v7_lgb_masked_replay"
    original_validate = replay._validate_staged_artifacts

    def racing_validate(staging):
        original_validate(staging)
        destination.mkdir(parents=True)
        (destination / "rival.txt").write_text("keep", encoding="utf-8")

    monkeypatch.setattr(replay, "_validate_staged_artifacts", racing_validate)
    with pytest.raises(FileExistsError, match="appeared during staging"):
        replay._publish_artifacts(tmp_path, *_artifact_frames())

    assert (destination / "rival.txt").read_text(encoding="utf-8") == "keep"
    assert not list(destination.parent.glob(".*.tmp"))
