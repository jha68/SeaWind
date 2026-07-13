import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import stopped_probability_v3 as stopped
from stopped_probability_v3 import (
    build_stopped_probability_bundle,
    chronological_inner_blocks,
    expanding_crossfit_probability,
    stopped_classifier_metrics,
)


class RecordingClassifier:
    def __init__(self, calls):
        self.calls = calls

    def fit(self, x, y):
        self.train_times = pd.DatetimeIndex(x.index)
        self.probability = float(np.mean(y))
        return self

    def predict_proba(self, x):
        predict_times = pd.DatetimeIndex(x.index)
        self.calls.append((self.train_times, predict_times))
        probability = np.full(len(x), self.probability, dtype=float)
        return np.column_stack([1.0 - probability, probability])


class MeanClassifier:
    def fit(self, x, y):
        self.probability = float(np.mean(y))
        return self

    def predict_proba(self, x):
        probability = np.full(len(x), self.probability, dtype=float)
        return np.column_stack([1.0 - probability, probability])


def test_inner_blocks_never_train_on_current_or_future_rows():
    blocks = chronological_inner_blocks(
        pd.date_range("2023-01-01", periods=12, freq="h"),
        block_count=3,
    )

    assert [len(predict_index) for _, predict_index in blocks] == [4, 4, 4]
    for train_index, predict_index in blocks:
        if len(train_index):
            assert max(train_index) < min(predict_index)


def test_inner_blocks_keep_equal_timestamps_out_of_training_rows():
    times = pd.to_datetime(
        ["2023-01-01 00:00", "2023-01-01 00:00", "2023-01-01 01:00", "2023-01-01 02:00"]
    )

    for train_index, predict_index in chronological_inner_blocks(times, block_count=3):
        if len(train_index):
            assert times.take(train_index).max() < times.take(predict_index).min()


def test_first_block_uses_prior_without_label_leakage():
    times = pd.date_range("2023-01-01", periods=12, freq="h")
    frame = pd.DataFrame({"wind": np.arange(12, dtype=float)}, index=times)
    labels = pd.Series([0, 1] * 6, index=times, dtype=float)
    calls = []

    result = expanding_crossfit_probability(
        x=frame,
        labels=labels,
        times=times,
        model_factory=lambda: RecordingClassifier(calls),
        block_count=3,
    )

    assert result.iloc[:4].eq(0.0).all()
    assert result.between(0.0, 1.0).all()
    assert all(train_times.max() < predict_times.min() for train_times, predict_times in calls)


def test_classifier_metrics_are_bounded_and_handle_single_class():
    metrics = stopped_classifier_metrics(
        pd.Series([0, 0, 1, 1]),
        pd.Series([0.1, 0.2, 0.8, 0.9]),
    )
    single_class = stopped_classifier_metrics(pd.Series([0, 0]), pd.Series([0.1, 0.2]))

    assert metrics["roc_auc"] == pytest.approx(1.0)
    assert metrics["average_precision"] == pytest.approx(1.0)
    assert 0.0 <= metrics["brier"] <= 1.0
    assert single_class["roc_auc"] is None
    assert single_class["average_precision"] is None


def _tiny_inputs():
    train_times = pd.date_range("2023-01-01", periods=12, freq="h")
    test_times = pd.date_range("2023-01-01 12:00", periods=2, freq="h")
    labels = pd.DataFrame(
        {
            "forecast_kst_dtm": train_times,
            "kpx_group_1": np.arange(12, dtype=float),
            "kpx_group_2": np.arange(12, dtype=float),
            "kpx_group_3": np.arange(12, dtype=float),
        }
    )
    bundle = SimpleNamespace(
        base=SimpleNamespace(
            train_df=labels,
            test_df=pd.DataFrame({"forecast_id": [1, 2], "forecast_kst_dtm": test_times}),
        ),
        x_train={
            target: pd.DataFrame({"wind": np.arange(12, dtype=float)})
            for target in stopped.TARGET_COLS
        },
        x_test={
            target: pd.DataFrame({"wind": [12.0, 13.0]})
            for target in stopped.TARGET_COLS
        },
    )
    scada = pd.concat(
        [
            pd.DataFrame(
                {
                    "target": target,
                    "forecast_kst_dtm": train_times,
                    "stopped_label": [0, 1] * 6,
                }
            )
            for target in stopped.TARGET_COLS
        ],
        ignore_index=True,
    )
    folds = []
    for target in stopped.TARGET_COLS:
        for number, (train_end, valid_end) in enumerate([(3, 6), (6, 9), (9, 12)], start=1):
            folds.append(
                SimpleNamespace(
                    target=target,
                    fold_id=f"{target}-F{number}",
                    train_start=train_times[0],
                    train_end=train_times[train_end],
                    valid_start=train_times[train_end],
                    valid_end=(train_times[valid_end] if valid_end < len(train_times) else test_times[0]),
                )
            )
    return bundle, scada, folds


def test_probability_bundle_is_complete_bounded_and_cache_is_strict(tmp_path, monkeypatch):
    bundle, scada, folds = _tiny_inputs()
    calls = []
    monkeypatch.setattr(stopped, "load_stopped_hourly", lambda train_dir: scada.copy())
    monkeypatch.setattr(stopped, "rolling_fold_definitions", lambda: folds)
    monkeypatch.setattr(stopped, "select_feature_frame", lambda frame, family: frame.copy())
    monkeypatch.setattr(stopped, "make_classifier", lambda: RecordingClassifier(calls))
    cache_dir = tmp_path / "gbdt_stopped_probability_v3_models"

    result = build_stopped_probability_bundle(bundle, tmp_path / "train", cache_dir)
    expected_target_fold_keys = {(fold.target, fold.fold_id) for fold in folds}

    assert result.fold_train.keys() == expected_target_fold_keys
    assert result.fold_valid.keys() == expected_target_fold_keys
    for values in [
        *result.fold_train.values(),
        *result.fold_valid.values(),
        *result.final_train.values(),
        *result.test.values(),
    ]:
        assert values.notna().all()
        assert values.between(0.0, 1.0).all()
    assert result.fold_train_prior_fallback[("kpx_group_1", "kpx_group_1-F1")].any()
    assert result.cache_signature
    assert not result.classifier_metrics.empty
    assert all(
        pd.Timestamp(row["train_end"]) < pd.Timestamp(row["predict_start"])
        for row in result.fit_intervals
    )
    assert calls
    assert all(train_times.max() < predict_times.min() for train_times, predict_times in calls)
    assert (cache_dir / "probabilities.csv").exists()
    assert (cache_dir / "stopped_classifier_metrics.csv").exists()
    assert (cache_dir / "cache_config.json").exists()

    reused = build_stopped_probability_bundle(bundle, tmp_path / "train", cache_dir)
    assert reused.cache_signature == result.cache_signature
    assert reused.reused is True


def test_truncated_probability_cache_is_rejected(tmp_path, monkeypatch):
    bundle, scada, folds = _tiny_inputs()
    monkeypatch.setattr(stopped, "load_stopped_hourly", lambda train_dir: scada.copy())
    monkeypatch.setattr(stopped, "rolling_fold_definitions", lambda: folds)
    monkeypatch.setattr(stopped, "select_feature_frame", lambda frame, family: frame.copy())
    monkeypatch.setattr(stopped, "make_classifier", lambda: MeanClassifier())
    cache_dir = tmp_path / "gbdt_stopped_probability_v3_models"

    build_stopped_probability_bundle(bundle, tmp_path / "train", cache_dir)
    probabilities = pd.read_csv(cache_dir / "probabilities.csv", encoding="utf-8-sig")
    probabilities.iloc[:-1].to_csv(
        cache_dir / "probabilities.csv", index=False, encoding="utf-8-sig"
    )
    config_path = cache_dir / "cache_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["probabilities_file_hash"] = stopped._file_hash(
        cache_dir / "probabilities.csv"
    )
    config_path.write_text(json.dumps(config), encoding="utf-8")

    rebuilt = build_stopped_probability_bundle(bundle, tmp_path / "train", cache_dir)

    assert rebuilt.reused is False


def test_target_availability_change_invalidates_cache(tmp_path, monkeypatch):
    bundle, scada, folds = _tiny_inputs()
    monkeypatch.setattr(stopped, "load_stopped_hourly", lambda train_dir: scada.copy())
    monkeypatch.setattr(stopped, "rolling_fold_definitions", lambda: folds)
    monkeypatch.setattr(stopped, "select_feature_frame", lambda frame, family: frame.copy())
    monkeypatch.setattr(stopped, "make_classifier", lambda: MeanClassifier())
    cache_dir = tmp_path / "gbdt_stopped_probability_v3_models"

    first = build_stopped_probability_bundle(bundle, tmp_path / "train", cache_dir)
    bundle.base.train_df.loc[0, "kpx_group_1"] = np.nan
    second = build_stopped_probability_bundle(bundle, tmp_path / "train", cache_dir)

    assert first.cache_signature != second.cache_signature
    assert second.reused is False


def test_unexpected_metric_schema_is_rejected_with_recomputed_hash(tmp_path, monkeypatch):
    bundle, scada, folds = _tiny_inputs()
    monkeypatch.setattr(stopped, "load_stopped_hourly", lambda train_dir: scada.copy())
    monkeypatch.setattr(stopped, "rolling_fold_definitions", lambda: folds)
    monkeypatch.setattr(stopped, "select_feature_frame", lambda frame, family: frame.copy())
    monkeypatch.setattr(stopped, "make_classifier", lambda: MeanClassifier())
    cache_dir = tmp_path / "gbdt_stopped_probability_v3_models"

    build_stopped_probability_bundle(bundle, tmp_path / "train", cache_dir)
    metrics_path = cache_dir / "stopped_classifier_metrics.csv"
    metrics = pd.read_csv(metrics_path, encoding="utf-8-sig")
    metrics["unexpected"] = "tampered"
    metrics.to_csv(metrics_path, index=False, encoding="utf-8-sig")
    config_path = cache_dir / "cache_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["metrics_file_hash"] = stopped._file_hash(metrics_path)
    config_path.write_text(json.dumps(config), encoding="utf-8")

    rebuilt = build_stopped_probability_bundle(bundle, tmp_path / "train", cache_dir)

    assert rebuilt.reused is False


def test_cache_signature_changes_when_scada_labels_change(tmp_path, monkeypatch):
    bundle, scada, folds = _tiny_inputs()
    state = {"scada": scada.copy()}
    monkeypatch.setattr(stopped, "load_stopped_hourly", lambda train_dir: state["scada"].copy())
    monkeypatch.setattr(stopped, "rolling_fold_definitions", lambda: folds)
    monkeypatch.setattr(stopped, "select_feature_frame", lambda frame, family: frame.copy())
    monkeypatch.setattr(stopped, "make_classifier", lambda: MeanClassifier())
    cache_dir = tmp_path / "gbdt_stopped_probability_v3_models"

    first = build_stopped_probability_bundle(bundle, tmp_path / "train", cache_dir)
    state["scada"].loc[0, "stopped_label"] = 1 - state["scada"].loc[0, "stopped_label"]
    second = build_stopped_probability_bundle(bundle, tmp_path / "train", cache_dir)

    assert first.cache_signature != second.cache_signature
    assert second.reused is False


def test_cache_payload_records_runtime_versions_and_versions_change_signature(monkeypatch):
    bundle, scada, folds = _tiny_inputs()
    monkeypatch.setattr(stopped, "select_feature_frame", lambda frame, family: frame.copy())
    first = stopped._cache_payload(bundle, scada, folds)

    assert set(first["software_versions"]) == {
        "python",
        "numpy",
        "pandas",
        "lightgbm",
        "scikit_learn",
    }

    changed = {**first["software_versions"], "lightgbm": "changed-for-test"}
    monkeypatch.setattr(stopped, "stopped_software_versions", lambda: changed)
    second = stopped._cache_payload(bundle, scada, folds)

    assert stopped.canonical_sha256(first) != stopped.canonical_sha256(second)
