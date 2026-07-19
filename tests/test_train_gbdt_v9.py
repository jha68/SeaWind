from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from features_gbdt_v2 import BaseFeatureFrames, FeatureBundle, TARGET_COLS
from features_gbdt_v9 import build_v9_bundle, materialize_v9_candidate_target_schema
from gbdt_v9 import load_v9_catalog, load_v9_contract
from train_gbdt_weight_sweep_v3 import fit_fold_weights
from validation_gbdt_v3 import FoldDefinition
from weights_gbdt_v3 import WeightPolicy

from train_gbdt_v9 import (
    CandidateArtifact,
    fit_row_masks,
    train_v9_candidate,
    train_v9_fold,
    v9_lgb_spec,
)


ROOT = Path(__file__).resolve().parents[1]
CONTRACT_PATH = ROOT / "configs/gbdt_v9_contract.json"
CATALOG_PATH = ROOT / "configs/gbdt_v9_candidate_catalog.json"
SOURCE_MANIFEST_PATH = ROOT / "configs/gbdt_v9_feature_manifest.json"
FINAL_SCHEMA_PATH = ROOT / "configs/gbdt_v9_final_feature_schema.json"


class _FakeBooster:
    params = {"objective": "regression_l1"}


class _FakeModel:
    booster_ = _FakeBooster()
    best_iteration_ = 7

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        return np.full(len(frame), 0.25, dtype=float)


def _frame_from_schema(target: str, rows: int) -> pd.DataFrame:
    schema = materialize_v9_candidate_target_schema(FINAL_SCHEMA_PATH, "C0", target)
    data: dict[str, Any] = {}
    for entry in schema:
        dtype = str(entry["dtype"])
        if dtype.startswith("int"):
            data[str(entry["feature"])] = np.zeros(rows, dtype=dtype)
        elif dtype.startswith("bool"):
            data[str(entry["feature"])] = np.zeros(rows, dtype=bool)
        else:
            data[str(entry["feature"])] = np.zeros(rows, dtype=dtype)
    return pd.DataFrame(data)


def _tiny_c0_bundle(candidate_id: str = "C0") -> FeatureBundle:
    train_times = pd.date_range("2023-01-01", periods=4, freq="D")
    test_times = pd.date_range("2025-01-01", periods=2, freq="D")
    labels = pd.DataFrame(
        {
            "forecast_kst_dtm": train_times,
            "kpx_group_1": [1_000.0, 5_000.0, 0.0, 6_000.0],
            "kpx_group_2": [4_000.0] * 4,
            "kpx_group_3": [4_000.0] * 4,
        }
    )
    base = BaseFeatureFrames(
        train_df=labels,
        test_df=pd.DataFrame({"forecast_kst_dtm": test_times}),
        train_spatial={},
        test_spatial={},
        spatial_metadata=pd.DataFrame(),
    )
    native = FeatureBundle(
        base=base,
        x_train={target: _frame_from_schema(target, 4) for target in TARGET_COLS},
        x_test={target: _frame_from_schema(target, 2) for target in TARGET_COLS},
        feature_columns={
            target: [
                str(entry["feature"])
                for entry in materialize_v9_candidate_target_schema(
                    FINAL_SCHEMA_PATH, "C0", target
                )
            ]
            for target in TARGET_COLS
        },
        audit={},
    )
    contract = load_v9_contract(CONTRACT_PATH)
    candidate = load_v9_catalog(CATALOG_PATH, contract).by_id(candidate_id)
    return build_v9_bundle(
        native,
        candidate,
        {},
        SOURCE_MANIFEST_PATH,
    )


def _fold() -> FoldDefinition:
    return FoldDefinition(
        fold_id="G12-F1",
        target="kpx_group_1",
        train_start=pd.Timestamp("2023-01-01"),
        train_end=pd.Timestamp("2023-01-03"),
        valid_start=pd.Timestamp("2023-01-03"),
        valid_end=pd.Timestamp("2023-01-05"),
    )


def _candidate(candidate_id: str):
    contract = load_v9_contract(CONTRACT_PATH)
    return load_v9_catalog(CATALOG_PATH, contract).by_id(candidate_id)


def test_v9_c0_and_c1_specs_inherit_the_exact_frozen_lgb_contract() -> None:
    c0 = v9_lgb_spec(_candidate("C0"))
    c1 = v9_lgb_spec(_candidate("C1"))

    for spec in (c0, c1):
        assert spec.family == "lightgbm"
        assert spec.objective == "regression_l1"
        assert spec.feature_family == "spatial_full_hardened"
        assert spec.max_estimators == 1400
        assert spec.learning_rate == pytest.approx(0.035)
        assert spec.policy == WeightPolicy(kind="mixed", alpha=2.25, beta=0.25)
        assert spec.seed == 42
        assert spec.clip_policy == "capacity"
    assert c0.run_id == "v9_lgb_native_replay"
    assert c1.run_id == "v9_lgb_official_only_control"
    with pytest.raises(ValueError, match="C0/C1"):
        v9_lgb_spec(_candidate("C2"))


def test_c1_changes_only_outer_fit_eligibility_and_keeps_full_validation() -> None:
    labels = _tiny_c0_bundle().base.train_df
    c0_train, c0_valid = fit_row_masks(labels, _fold(), "kpx_group_1", "C0")
    c1_train, c1_valid = fit_row_masks(labels, _fold(), "kpx_group_1", "C1")

    assert c0_train.tolist() == [True, True, False, False]
    assert c1_train.tolist() == [False, True, False, False]
    assert c0_valid.tolist() == [False, False, True, True]
    assert c1_valid.equals(c0_valid)


def test_v3_fold_weights_are_fit_from_outer_training_labels_and_mean_one() -> None:
    fit, valid, normalization = fit_fold_weights(
        np.array([1_000.0, 5_000.0]),
        np.array([0.0, 6_000.0]),
        "kpx_group_1",
        WeightPolicy(kind="mixed", alpha=2.25, beta=0.25),
    )

    assert fit.mean() == pytest.approx(1.0)
    assert np.isfinite(valid).all()
    assert normalization > 0.0


def test_train_fold_writes_exact_partition_artifacts_and_signature(
    tmp_path: Path,
) -> None:
    bundle = _tiny_c0_bundle("C1")
    seen: dict[str, Any] = {}

    def fit_weights(
        train_actual: pd.Series,
        valid_actual: pd.Series,
        target: str,
        policy: WeightPolicy,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        seen["train_actual"] = train_actual.tolist()
        seen["valid_actual"] = valid_actual.tolist()
        return fit_fold_weights(train_actual, valid_actual, target, policy)

    def fit_model(**kwargs: Any) -> _FakeModel:
        seen["selected_columns"] = list(kwargs["x_fit"].columns)
        seen["fit_weights"] = np.asarray(kwargs["sample_weight_fit"])
        return _FakeModel()

    def save_model(_model: Any, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("fake model\n", encoding="utf-8")

    artifact = train_v9_fold(
        _candidate("C1"),
        "kpx_group_1",
        _fold(),
        bundle,
        tmp_path,
        root=ROOT,
        fit_model_fn=fit_model,
        fit_weights_fn=fit_weights,
        model_saver_fn=save_model,
    )

    expected_dir = (
        tmp_path
        / "gbdt_v9_v9_lgb_official_only_control"
        / "G12-F1"
        / "kpx_group_1"
    )
    assert artifact.artifact_dir == expected_dir
    assert {path.name for path in expected_dir.iterdir()} == {
        "prediction.parquet",
        "metrics.json",
        "feature_schema.csv",
        "model",
        "artifact_signature.json",
    }
    assert {path.name for path in (expected_dir / "model").iterdir()} == {
        "model.txt"
    }
    prediction = pd.read_parquet(expected_dir / "prediction.parquet")
    assert list(prediction.columns) == [
        "target",
        "fold_id",
        "forecast_kst_dtm",
        "actual",
        "prediction",
        "capacity",
    ]
    assert len(prediction) == 2
    assert prediction["actual"].tolist() == [0.0, 6_000.0]
    assert prediction["prediction"].between(0.0, 21_600.0).all()
    assert seen["train_actual"] == [5_000.0]
    assert seen["valid_actual"] == [0.0, 6_000.0]
    assert seen["fit_weights"].mean() == pytest.approx(1.0)

    expected_columns = [
        entry["feature"]
        for entry in materialize_v9_candidate_target_schema(
            FINAL_SCHEMA_PATH, "C1", "kpx_group_1"
        )
    ]
    assert seen["selected_columns"] == expected_columns
    schema = pd.read_csv(expected_dir / "feature_schema.csv")
    assert schema["feature"].tolist() == expected_columns
    signature = json.loads(
        (expected_dir / "artifact_signature.json").read_text(encoding="utf-8")
    )
    required = {
        "artifact_signature",
        "candidate_id",
        "run_id",
        "fold_id",
        "target",
        "contract_sha256",
        "catalog_sha256",
        "fold_schema",
        "fold_schema_fingerprint",
        "source_manifest_sha256",
        "final_candidate_schema_sha256",
        "code_hashes",
        "software_versions",
        "training_row_fingerprint",
        "validation_key_fingerprint",
        "selected_columns",
        "objective",
        "seed",
        "clipping_policy",
        "native_feature_hash",
        "final_feature_schema_hash",
    }
    assert set(signature) == required
    assert signature["selected_columns"] == expected_columns
    assert signature["source_manifest_sha256"] == (
        json.loads(SOURCE_MANIFEST_PATH.read_text())["config_sha256"]
    )
    assert signature["final_candidate_schema_sha256"] == (
        json.loads(FINAL_SCHEMA_PATH.read_text())["config_sha256"]
    )


def _copy_gate_configs(destination: Path) -> None:
    configs = destination / "configs"
    configs.mkdir(parents=True)
    for source in (
        CONTRACT_PATH,
        CATALOG_PATH,
        SOURCE_MANIFEST_PATH,
        FINAL_SCHEMA_PATH,
    ):
        shutil.copy2(source, configs / source.name)


@pytest.mark.parametrize("mutation", ["final_gate", "source_reference"])
def test_training_fails_closed_before_fit_when_final_schema_gate_is_not_frozen(
    tmp_path: Path, mutation: str
) -> None:
    root = tmp_path / "root"
    _copy_gate_configs(root)
    if mutation == "final_gate":
        path = root / "configs/gbdt_v9_final_feature_schema.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["gate_state"] = "FAIL"
        path.write_text(json.dumps(payload), encoding="utf-8")
    else:
        path = root / "configs/gbdt_v9_feature_manifest.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["config_sha256"] = "0" * 64
        path.write_text(json.dumps(payload), encoding="utf-8")
    called = False

    def fit_model(**_kwargs: Any) -> _FakeModel:
        nonlocal called
        called = True
        return _FakeModel()

    with pytest.raises(ValueError, match="schema|manifest|hash|gate"):
        train_v9_fold(
            _candidate("C0"),
            "kpx_group_1",
            _fold(),
            _tiny_c0_bundle(),
            tmp_path / "artifacts",
            root=root,
            fit_model_fn=fit_model,
        )
    assert called is False
    assert not (tmp_path / "artifacts").exists()


def test_training_rejects_selected_column_order_drift_before_fit(
    tmp_path: Path,
) -> None:
    bundle = _tiny_c0_bundle()
    columns = list(bundle.x_train["kpx_group_1"].columns)
    columns[0], columns[1] = columns[1], columns[0]
    bundle.x_train["kpx_group_1"] = bundle.x_train["kpx_group_1"].loc[:, columns]
    called = False

    def fit_model(**_kwargs: Any) -> _FakeModel:
        nonlocal called
        called = True
        return _FakeModel()

    with pytest.raises(ValueError, match="schema|column|order"):
        train_v9_fold(
            _candidate("C0"),
            "kpx_group_1",
            _fold(),
            bundle,
            tmp_path,
            root=ROOT,
            fit_model_fn=fit_model,
        )
    assert called is False


def test_candidate_entrypoint_requires_explicit_folds_and_never_final_refits() -> None:
    with pytest.raises(ValueError, match="explicit"):
        train_v9_candidate("C0", [])
    with pytest.raises(ValueError, match="F1|F2|F3"):
        train_v9_candidate("C0", ["F4"])
    with pytest.raises(PermissionError, match="promotion"):
        train_v9_candidate("C0", ["F1"], final_refit=True)


def test_candidate_artifact_is_a_frozen_fold_collection() -> None:
    artifact = CandidateArtifact(
        candidate_id="C0",
        run_id="v9_lgb_native_replay",
        folds=(),
        final_refit=False,
    )

    with pytest.raises(Exception):
        artifact.folds += ()
