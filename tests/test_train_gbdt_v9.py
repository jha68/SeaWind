from __future__ import annotations

import json
import shutil
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from features_gbdt_v2 import BaseFeatureFrames, FeatureBundle, TARGET_COLS
from features_gbdt_v9 import build_v9_bundle, materialize_v9_candidate_target_schema
from features_gbdt_v7 import feature_schema_hash as lineage_schema_hash
from gbdt_v9 import load_v9_catalog, load_v9_contract, load_v9_mos_contract
from mos_gbdt_v9 import MOS_COLUMNS
from train_gbdt_weight_sweep_v3 import fit_fold_weights
from validation_gbdt_v3 import FoldDefinition, rolling_fold_definitions
from weights_gbdt_v3 import WeightPolicy

from train_gbdt_v9 import (
    C6Authorization,
    CandidateArtifact,
    fit_row_masks,
    train_v9_candidate,
    train_v9_fold,
    train_v9_stage,
    v9_lgb_spec,
)


ROOT = Path(__file__).resolve().parents[1]
CONTRACT_PATH = ROOT / "configs/gbdt_v9_contract.json"
CATALOG_PATH = ROOT / "configs/gbdt_v9_candidate_catalog.json"
SOURCE_MANIFEST_PATH = ROOT / "configs/gbdt_v9_feature_manifest.json"
FINAL_SCHEMA_PATH = ROOT / "configs/gbdt_v9_final_feature_schema.json"


class _FakeBooster:
    def __init__(self, seed: int = 42) -> None:
        self.params = {"objective": "regression_l1", "random_state": seed}


class _FakeModel:
    best_iteration_ = 7

    def __init__(self, seed: int = 42) -> None:
        self.booster_ = _FakeBooster(seed)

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
    train_times = pd.to_datetime(
        ["2022-06-01", "2022-12-31", "2023-01-01", "2023-06-30"]
    )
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
    return next(
        fold
        for fold in rolling_fold_definitions()
        if fold.fold_id == "G12-F1" and fold.target == "kpx_group_1"
    )


def _fold_f2() -> FoldDefinition:
    return next(
        fold
        for fold in rolling_fold_definitions()
        if fold.fold_id == "G12-F2" and fold.target == "kpx_group_1"
    )


def _candidate(candidate_id: str):
    contract = load_v9_contract(CONTRACT_PATH)
    return load_v9_catalog(CATALOG_PATH, contract).by_id(candidate_id)


def _write_test_training_root(root: Path, bundle: FeatureBundle) -> None:
    _copy_gate_configs(root)
    train_dir = root / "open/train"
    train_dir.mkdir(parents=True)
    labels = bundle.base.train_df.rename(
        columns={"forecast_kst_dtm": "kst_dtm"}
    )
    labels.to_csv(train_dir / "train_labels.csv", index=False)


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


def test_prepare_native_v9_bundle_applies_frozen_family_and_numeric_dtype_contract() -> None:
    import train_gbdt_v9 as trainer

    train_df = pd.DataFrame(
        {
            "forecast_kst_dtm": pd.date_range("2022-01-01", periods=2, freq="h"),
            **{target: [1.0, 2.0] for target in TARGET_COLS},
        }
    )
    test_df = pd.DataFrame(
        {"forecast_kst_dtm": pd.date_range("2025-01-01", periods=2, freq="h")}
    )
    base = BaseFeatureFrames(
        train_df=train_df,
        test_df=test_df,
        train_spatial={},
        test_spatial={},
        spatial_metadata=pd.DataFrame(),
    )
    columns = {
        "stable": pd.Series([1.0, 2.0], dtype="float64"),
        "numeric_object": pd.Series([3.0, 4.0], dtype="float64"),
        "signed_float": pd.Series([5, 6], dtype="int64"),
        "drop_x_daytime_10_19": pd.Series([5.0, 6.0], dtype="float64"),
    }
    native = FeatureBundle(
        base=base,
        x_train={target: pd.DataFrame(columns) for target in TARGET_COLS},
        x_test={
            target: pd.DataFrame(
                {
                    "stable": pd.Series([7.0, 8.0], dtype="float64"),
                    "numeric_object": pd.Series([9.0, np.nan], dtype="object"),
                    "signed_float": pd.Series([10, 11], dtype="int64"),
                    "drop_x_daytime_10_19": pd.Series(
                        [10.0, 11.0], dtype="float64"
                    ),
                }
            )
            for target in TARGET_COLS
        },
        feature_columns={target: list(columns) for target in TARGET_COLS},
        audit={"original": True},
    )
    expected_schema = {
        target: [
            {"feature": "stable", "dtype": "float64"},
            {"feature": "numeric_object", "dtype": "float64"},
            {"feature": "signed_float", "dtype": "float64"},
        ]
        for target in TARGET_COLS
    }

    prepared = trainer._prepare_native_v9_bundle(native, expected_schema)

    for target in TARGET_COLS:
        assert prepared.feature_columns[target] == [
            "stable",
            "numeric_object",
            "signed_float",
        ]
        assert list(prepared.x_train[target].columns) == [
            "stable",
            "numeric_object",
            "signed_float",
        ]
        assert list(prepared.x_test[target].columns) == [
            "stable",
            "numeric_object",
            "signed_float",
        ]
        assert prepared.x_train[target].dtypes.astype(str).tolist() == [
            "float64",
            "float64",
            "float64",
        ]
        assert prepared.x_test[target].dtypes.astype(str).tolist() == [
            "float64",
            "float64",
            "float64",
        ]
    assert native.feature_columns["kpx_group_1"] == list(columns)
    assert native.x_test["kpx_group_1"]["numeric_object"].dtype == object


def _write_external_loader_root(
    tmp_path: Path, *, symlink_external_root: bool
) -> tuple[Path, Path]:
    import train_gbdt_v9 as trainer

    root = tmp_path / "root"
    (root / "configs").mkdir(parents=True)
    external_root = root / "data/external"
    if symlink_external_root:
        shared = tmp_path / "shared_external"
        shared.mkdir()
        external_root.parent.mkdir(parents=True)
        external_root.symlink_to(shared, target_is_directory=True)
    else:
        external_root.mkdir(parents=True)
    (root / "configs/gbdt_v6_external_data_contract.json").write_text(
        json.dumps({"external_root": "data/external"}), encoding="utf-8"
    )
    rows = []
    for source_id in ("kma_safe", "gefs", "ecmwf_det"):
        source_path = external_root / f"{source_id}.csv"
        pd.DataFrame({"forecast_kst_dtm": ["2023-01-01 00:00:00"]}).to_csv(
            source_path, index=False
        )
        rows.append(
            {
                "source_id": source_id,
                "wide_path": f"data/external/{source_id}.csv",
                "model_scope_state": "MODEL_ELIGIBLE",
            }
        )
    report_dir = root / "reports/analysis_runs"
    report_dir.mkdir(parents=True)
    inventory_path = report_dir / "gbdt_v9_source_inventory.csv"
    pd.DataFrame(rows).to_csv(inventory_path, index=False)
    audit = {
        "version": "gbdt_v9_integrity_audit_v1",
        "status": "PASS",
        "teacher_blind": True,
        "artifact_sha256": {
            "reports/analysis_runs/gbdt_v9_source_inventory.csv": trainer.file_sha256(
                inventory_path
            )
        },
    }
    audit["config_sha256"] = trainer.canonical_sha256(audit)
    (report_dir / "gbdt_v9_integrity_audit.json").write_text(
        json.dumps(audit), encoding="utf-8"
    )
    return root, inventory_path


def test_external_source_loader_accepts_phase0_audited_root_symlink(
    tmp_path: Path,
) -> None:
    import train_gbdt_v9 as trainer

    root, _ = _write_external_loader_root(tmp_path, symlink_external_root=True)

    frames = trainer._load_external_source_frames(root)

    assert set(frames) == {"kma_safe", "gefs", "ecmwf_det"}
    assert all(len(frame) == 1 for frame in frames.values())


def test_external_source_loader_rejects_inventory_not_bound_by_phase0(
    tmp_path: Path,
) -> None:
    import train_gbdt_v9 as trainer

    root, inventory_path = _write_external_loader_root(
        tmp_path, symlink_external_root=False
    )
    inventory = pd.read_csv(inventory_path)
    inventory.loc[inventory["source_id"].eq("kma_safe"), "wide_path"] = (
        "data/external/gefs.csv"
    )
    inventory.to_csv(inventory_path, index=False)

    with pytest.raises(ValueError, match="inventory.*hash|Phase 0"):
        trainer._load_external_source_frames(root)


def test_c1_changes_only_outer_fit_eligibility_and_keeps_full_validation() -> None:
    labels = _tiny_c0_bundle().base.train_df
    c0_train, c0_valid = fit_row_masks(labels, _fold(), "kpx_group_1", "C0")
    c1_train, c1_valid = fit_row_masks(labels, _fold(), "kpx_group_1", "C1")

    assert c0_train.tolist() == [True, True, False, False]
    assert c1_train.tolist() == [False, True, False, False]
    assert c0_valid.tolist() == [False, False, True, True]
    assert c1_valid.equals(c0_valid)


def test_train_fold_rejects_forged_dates_for_a_real_fold_id_before_fit(
    tmp_path: Path,
) -> None:
    forged = replace(_fold(), train_end=pd.Timestamp("2023-01-04"))
    called = False

    def fit_model(**_kwargs: Any) -> _FakeModel:
        nonlocal called
        called = True
        return _FakeModel()

    with pytest.raises(ValueError, match="frozen fold|definition"):
        train_v9_fold(
            _candidate("C0"),
            "kpx_group_1",
            forged,
            _tiny_c0_bundle(),
            tmp_path,
            root=ROOT,
            fit_model_fn=fit_model,
    )
    assert called is False
    assert list(tmp_path.iterdir()) == []


def test_direct_train_fold_requires_surface_authorization_for_f2(
    tmp_path: Path,
) -> None:
    called = False

    def fit_model(**_kwargs: Any) -> _FakeModel:
        nonlocal called
        called = True
        return _FakeModel()

    with pytest.raises(PermissionError, match="surface authorization"):
        train_v9_fold(
            _candidate("C0"),
            "kpx_group_1",
            _fold_f2(),
            _tiny_c0_bundle(),
            tmp_path,
            root=ROOT,
            fit_model_fn=fit_model,
        )
    assert called is False
    assert list(tmp_path.iterdir()) == []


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
    test_root = tmp_path / "root"
    _write_test_training_root(test_root, bundle)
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
        root=test_root,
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
        "fold_definition",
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
        "verified_model_seed",
        "candidate_spec",
        "artifact_contents",
    }
    assert set(signature) == required
    assert signature["selected_columns"] == expected_columns
    assert signature["source_manifest_sha256"] == (
        json.loads(SOURCE_MANIFEST_PATH.read_text())["config_sha256"]
    )
    assert signature["final_candidate_schema_sha256"] == (
        json.loads(FINAL_SCHEMA_PATH.read_text())["config_sha256"]
    )
    assert set(signature["artifact_contents"]) == {
        "prediction.parquet",
        "metrics.json",
        "feature_schema.csv",
        "model/model.txt",
    }
    for evidence in signature["artifact_contents"].values():
        assert isinstance(evidence["sha256"], str) and len(evidence["sha256"]) == 64
        assert evidence["size_bytes"] > 0
    prediction_evidence = signature["artifact_contents"]["prediction.parquet"]
    assert prediction_evidence["row_count"] == 2
    assert prediction_evidence["columns"] == list(prediction.columns)

    import evaluate_gbdt_v9 as evaluator

    expected_keys = prediction.loc[:, ["target", "fold_id", "forecast_kst_dtm"]]
    loaded = evaluator.load_v9_fold_artifact(
        tmp_path,
        "C1",
        "kpx_group_1",
        "F1",
        root=test_root,
        expected_keys=expected_keys,
    )
    pd.testing.assert_frame_equal(loaded.reset_index(drop=True), prediction)
    wrong_keys = expected_keys.copy()
    wrong_keys.loc[0, "forecast_kst_dtm"] += pd.Timedelta(hours=1)
    with pytest.raises(ValueError, match="key|fingerprint"):
        evaluator.load_v9_fold_artifact(
            tmp_path,
            "C1",
            "kpx_group_1",
            "F1",
            root=test_root,
            expected_keys=wrong_keys,
        )
    signature_path = expected_dir / "artifact_signature.json"
    original_signature = json.loads(signature_path.read_text(encoding="utf-8"))
    unsigned = dict(original_signature)
    unsigned["artifact_signature"] = "0" * 64
    signature_path.write_text(json.dumps(unsigned), encoding="utf-8")
    with pytest.raises(ValueError, match="signature hash"):
        evaluator.load_v9_fold_artifact(
            tmp_path,
            "C1",
            "kpx_group_1",
            "F1",
            root=test_root,
            expected_keys=expected_keys,
        )
    for field, value in (
        ("contract_sha256", "0" * 64),
        ("catalog_sha256", "0" * 64),
        ("source_manifest_sha256", "0" * 64),
        ("final_candidate_schema_sha256", "0" * 64),
        ("fold_schema_fingerprint", "0" * 64),
        ("fold_definition", {**original_signature["fold_definition"], "valid_end": "2099-01-01"}),
        ("validation_key_fingerprint", "0" * 64),
        ("objective", "regression"),
        ("seed", 7),
        ("clipping_policy", "capacity_101"),
    ):
        mutated = dict(original_signature)
        mutated[field] = value
        mutated["artifact_signature"] = evaluator._signature_hash(mutated)
        signature_path.write_text(json.dumps(mutated), encoding="utf-8")
        with pytest.raises(
            ValueError,
            match="contract|fingerprint|validation|signature",
        ):
            evaluator.load_v9_fold_artifact(
                tmp_path,
                "C1",
                "kpx_group_1",
                "F1",
                root=test_root,
                expected_keys=expected_keys,
            )
    signature_path.write_text(json.dumps(original_signature), encoding="utf-8")
    for relative in (
        "prediction.parquet",
        "metrics.json",
        "feature_schema.csv",
        "model/model.txt",
    ):
        path = expected_dir / relative
        original = path.read_bytes()
        path.write_bytes(original + b"tamper")
        with pytest.raises(ValueError, match="content|hash|size"):
            evaluator.load_v9_fold_artifact(
                tmp_path,
                "C1",
                "kpx_group_1",
                "F1",
                root=test_root,
                expected_keys=expected_keys,
            )
        path.write_bytes(original)
    extra = expected_dir / "model/extra.txt"
    extra.write_text("unexpected", encoding="utf-8")
    with pytest.raises(ValueError, match="artifact set|content manifest"):
        evaluator.load_v9_fold_artifact(
            tmp_path,
            "C1",
            "kpx_group_1",
            "F1",
            root=test_root,
            expected_keys=expected_keys,
        )


@pytest.fixture(scope="module")
def _artifact_template(tmp_path_factory):
    output_root = tmp_path_factory.mktemp("v9_artifact_template")
    bundle = _tiny_c0_bundle("C1")
    test_root = output_root / "root"
    _write_test_training_root(test_root, bundle)
    artifact_root = output_root / "artifacts"
    train_v9_fold(
        _candidate("C1"),
        "kpx_group_1",
        _fold(),
        bundle,
        artifact_root,
        root=test_root,
        fit_model_fn=lambda **_kwargs: _FakeModel(),
        model_saver_fn=lambda _model, path: path.write_text(
            "fake model\n", encoding="utf-8"
        ),
    )
    return artifact_root, test_root


@pytest.fixture
def _artifact_copy(_artifact_template, tmp_path: Path):
    template, test_root = _artifact_template
    artifact_root = tmp_path / "artifacts"
    shutil.copytree(template, artifact_root)
    directory = (
        artifact_root
        / "gbdt_v9_v9_lgb_official_only_control/G12-F1/kpx_group_1"
    )
    prediction = pd.read_parquet(directory / "prediction.parquet")
    expected_keys = prediction.loc[
        :, ["target", "fold_id", "forecast_kst_dtm"]
    ]
    return artifact_root, directory, test_root, expected_keys


@pytest.mark.parametrize(
    "field",
    ["code_hashes", "software_versions", "training_row_fingerprint"],
)
def test_reader_rejects_rehashed_arbitrary_frozen_evidence(
    _artifact_copy, field: str
) -> None:
    import evaluate_gbdt_v9 as evaluator

    artifact_root, directory, test_root, expected_keys = _artifact_copy
    signature_path = directory / "artifact_signature.json"
    signature = json.loads(signature_path.read_text(encoding="utf-8"))
    if field == "code_hashes":
        signature[field] = {key: "0" * 64 for key in signature[field]}
    elif field == "software_versions":
        signature[field] = {}
    else:
        signature[field] = "0" * 64
    signature["artifact_signature"] = evaluator._signature_hash(signature)
    signature_path.write_text(json.dumps(signature), encoding="utf-8")

    with pytest.raises(ValueError, match="code|software|training|fingerprint"):
        evaluator.load_v9_fold_artifact(
            artifact_root,
            "C1",
            "kpx_group_1",
            "F1",
            root=test_root,
            expected_keys=expected_keys,
        )


def test_reader_does_not_exclude_nested_artifact_signature_basename(
    _artifact_copy,
) -> None:
    import evaluate_gbdt_v9 as evaluator

    artifact_root, directory, test_root, expected_keys = _artifact_copy
    (directory / "model/artifact_signature.json").write_text(
        "unexpected nested signature\n", encoding="utf-8"
    )

    with pytest.raises(ValueError, match="artifact set|content manifest"):
        evaluator.load_v9_fold_artifact(
            artifact_root,
            "C1",
            "kpx_group_1",
            "F1",
            root=test_root,
            expected_keys=expected_keys,
        )


def test_reader_rejects_symbolic_link_artifact_directory(_artifact_copy) -> None:
    import evaluate_gbdt_v9 as evaluator

    artifact_root, directory, test_root, expected_keys = _artifact_copy
    real_directory = directory.with_name("kpx_group_1_real")
    directory.rename(real_directory)
    directory.symlink_to(real_directory, target_is_directory=True)

    with pytest.raises(ValueError, match="symbolic|symlink"):
        evaluator.load_v9_fold_artifact(
            artifact_root,
            "C1",
            "kpx_group_1",
            "F1",
            root=test_root,
            expected_keys=expected_keys,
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


def test_c6_entrypoint_is_f3_only_and_requires_current_signed_authorization(
    tmp_path: Path,
) -> None:
    with pytest.raises(PermissionError, match="signed|authorization|C6"):
        train_v9_candidate(
            "C6", ["F3"], root=ROOT, output_root=tmp_path, bundle=_tiny_c0_bundle()
        )
    with pytest.raises(ValueError, match="F3"):
        train_v9_candidate(
            "C6", ["F2"], root=ROOT, output_root=tmp_path, bundle=_tiny_c0_bundle()
        )


def test_c6_entrypoint_dispatches_exact_three_f3_targets_after_verification(
    tmp_path: Path,
) -> None:
    import train_gbdt_v9 as trainer

    authorization = C6Authorization(
        selection_path="selection.json",
        root=str(ROOT),
        artifact_root="artifacts",
        surface_decision_path="surface.json",
        selected_parent_id="C4",
        evidence_json="{}",
        authorization_sha256="a" * 64,
    )
    c6 = trainer._load_training_gate(ROOT).catalog.by_id("C6")
    calls: list[tuple[str, str]] = []

    def fake_fold(candidate: object, target: str, fold: FoldDefinition, *_args: object, **_kwargs: object) -> trainer.FoldArtifact:
        assert candidate == c6
        calls.append((target, fold.fold_id))
        directory = tmp_path / target
        return trainer.FoldArtifact("C6", "v9_lgb_full_mos", fold.fold_id, target, directory, directory / "prediction.parquet", directory / "artifact_signature.json")

    with patch.object(trainer, "verify_c6_authorization", return_value=authorization), patch.object(
        trainer, "train_v9_fold", side_effect=fake_fold
    ):
        result = train_v9_candidate(
            "C6",
            ["F3"],
            root=ROOT,
            output_root=tmp_path,
            bundle=_tiny_c0_bundle(),
            c6_authorization=authorization,
        )

    assert result.candidate_id == "C6"
    assert calls == [
        ("kpx_group_1", "G12-F3"),
        ("kpx_group_2", "G12-F3"),
        ("kpx_group_3", "G3-F3"),
    ]


def test_c6_dynamic_schema_is_exact_selected_parent_plus_six_mos_columns() -> None:
    import train_gbdt_v9 as trainer

    gate = trainer._load_training_gate(ROOT)
    mos_contract = load_v9_mos_contract(ROOT / "configs/gbdt_v9_mos_contract.json")
    train_matrices: dict[str, pd.DataFrame] = {}
    test_matrices: dict[str, pd.DataFrame] = {}
    lineages: dict[str, dict[str, list[str]]] = {}
    memberships: dict[str, dict[str, str]] = {}
    for target in TARGET_COLS:
        parent_schema = materialize_v9_candidate_target_schema(
            FINAL_SCHEMA_PATH, "C4", target
        )
        data = {
            str(row["feature"]): np.zeros(2, dtype=str(row["dtype"]))
            for row in parent_schema
        }
        data.update({column: np.zeros(2, dtype="float64") for column in MOS_COLUMNS})
        train_matrices[target] = pd.DataFrame(data)
        test_matrices[target] = pd.DataFrame(data).iloc[:1].copy()
        lineages[target] = {
            **{str(row["feature"]): list(row["source_lineage"]) for row in parent_schema},
            **{column: list(mos_contract.feature_sources) for column in MOS_COLUMNS},
        }
        memberships[target] = {
            **{str(row["feature"]): str(row["block_id"]) for row in parent_schema},
            **{column: "mos" for column in MOS_COLUMNS},
        }
    bundle = FeatureBundle(
        base=BaseFeatureFrames(
            train_df=pd.DataFrame({
                "forecast_kst_dtm": pd.to_datetime(["2023-01-01", "2024-01-01"]),
                **{target: [1.0, 2.0] for target in TARGET_COLS},
            }),
            test_df=pd.DataFrame({"forecast_kst_dtm": [pd.Timestamp("2025-01-01")]}),
            train_spatial={}, test_spatial={}, spatial_metadata=pd.DataFrame(),
        ),
        x_train=train_matrices,
        x_test=test_matrices,
        feature_columns={target: list(frame.columns) for target, frame in train_matrices.items()},
        audit={
            "v9": {
                "candidate_id": "C6", "run_id": "v9_lgb_full_mos",
                "source_manifest_sha256": gate.source_manifest["config_sha256"],
                "lineage": lineages, "block_membership": memberships,
                "schema_hashes": {
                    target: lineage_schema_hash(train_matrices[target], lineages[target])
                    for target in TARGET_COLS
                },
            },
            "v9_mos": {
                "parent_candidate_id": "C4",
                "contract_sha256": mos_contract.config_sha256,
                "columns": list(MOS_COLUMNS),
                "authorization_sha256": "a" * 64,
            },
        },
    )

    schema = trainer._validate_bundle_schema(
        bundle, gate.catalog.by_id("C6"), "kpx_group_1", gate
    )

    assert [row["feature"] for row in schema[-6:]] == list(MOS_COLUMNS)
    assert all(row["block_id"] == "mos" for row in schema[-6:])


def test_availability_ablation_uses_actual_c6_and_manifest_complete_flags(
    tmp_path: Path,
) -> None:
    import train_gbdt_v9 as trainer

    times = pd.to_datetime(
        ["2023-06-01", "2023-12-01", "2024-03-01", "2024-08-01"]
    )
    labels = pd.DataFrame(
        {
            "forecast_kst_dtm": times,
            **{target: [5_000.0] * len(times) for target in TARGET_COLS},
        }
    )
    quality_columns = [
        "kma_cheoram_selected_variable_count",
        "kma_east_wind_component_was_missing",
        "kma_north_wind_component_was_missing",
        "kma_selected_variable_count",
        "kma_wind_direction_was_missing",
        "kma_wind_speed_was_missing",
    ]
    columns = ["gfs_wind", *quality_columns]
    matrices = {
        target: pd.DataFrame({column: np.ones(4) for column in columns})
        for target in TARGET_COLS
    }
    bundle = FeatureBundle(
        base=BaseFeatureFrames(
            train_df=labels,
            test_df=pd.DataFrame({"forecast_kst_dtm": [pd.Timestamp("2025-01-01")]}),
            train_spatial={},
            test_spatial={},
            spatial_metadata=pd.DataFrame(),
        ),
        x_train=matrices,
        x_test={target: frame.iloc[:1].copy() for target, frame in matrices.items()},
        feature_columns={target: list(columns) for target in TARGET_COLS},
        audit={"v9_mos": {"source_quality_flags": ["gfs_wind"]}},
    )
    parent_rows: list[dict[str, object]] = []
    for target in TARGET_COLS:
        fold = next(
            item for item in rolling_fold_definitions()
            if item.target == target and item.fold_id.endswith("-F3")
        )
        mask = times.to_series(index=labels.index).ge(fold.valid_start) & times.to_series(index=labels.index).lt(fold.valid_end)
        for timestamp in times[mask]:
            parent_rows.append(
                {
                    "candidate_id": "C4",
                    "target": target,
                    "fold_id": fold.fold_id,
                    "forecast_kst_dtm": timestamp,
                    "actual": 5_000.0,
                    "prediction": 0.25 * trainer.CAPACITY_KWH[target],
                }
            )
    parent = pd.DataFrame(parent_rows)
    parent.attrs["canonical_parent_keys"] = parent.loc[:, ["target", "fold_id", "forecast_kst_dtm"]].copy()
    parent.attrs["signed_artifact_signatures"] = ["a" * 64] * 3
    authorization = C6Authorization(
        "selection.json", str(ROOT), "artifacts", "surface.json", "C4", "{}", "a" * 64
    )
    actual_c6 = CandidateArtifact("C6", "v9_lgb_full_mos", ())
    actual_primary = parent.assign(candidate_id="C6")
    actual_identity = {"config_sha256": "c" * 64}
    fit_calls = 0

    def fit_model(**_kwargs: object) -> _FakeModel:
        nonlocal fit_calls
        fit_calls += 1
        return _FakeModel()

    with patch.object(trainer, "verify_c6_authorization", return_value=authorization), patch.object(
        trainer, "_validate_bundle_schema", return_value=[]
    ), patch.object(
        trainer, "_load_signed_parent_f3", return_value=parent
    ), patch.object(
        trainer,
        "_load_actual_c6_f3",
        return_value=(actual_primary, actual_identity),
    ), patch.object(
        trainer, "_surface_payload", return_value={"selected_candidate_id": "C0"}
    ), patch.object(
        trainer, "validate_surface_authorization", return_value={}
    ):
        result = trainer.evaluate_mos_availability_ablation(
            bundle,
            c6_artifact=actual_c6,
            c6_authorization=authorization,
            root=ROOT,
            output_root=tmp_path,
            fit_model_fn=fit_model,
            model_saver_fn=lambda _model, path: path.write_text("model\n", encoding="utf-8"),
        )

    assert fit_calls == 3
    assert result["removed_columns"] == quality_columns
    assert result["primary_signature_sha256"] == "c" * 64
    assert not (tmp_path / "gbdt_v9_c6_primary").exists()
    ablated_signature = json.loads(
        (tmp_path / "gbdt_v9_c6_availability_ablated/signature.json").read_text()
    )
    assert ablated_signature["actual_c6_identity_sha256"] == "c" * 64


@pytest.mark.parametrize("candidate_id", ["C0", "C1"])
def test_non_f1_surface_training_requires_frozen_surface_authorization(
    tmp_path: Path, candidate_id: str
) -> None:
    with pytest.raises(PermissionError, match="surface authorization"):
        train_v9_candidate(
            candidate_id,
            ["F2"],
            root=ROOT,
            output_root=tmp_path,
            bundle=_tiny_c0_bundle(candidate_id),
        )


def test_cli_direct_non_f1_training_requires_surface_control_path(
    tmp_path: Path,
) -> None:
    import train_gbdt_v9 as trainer

    with pytest.raises(PermissionError, match="surface authorization"):
        trainer.main(
            [
                "--candidates",
                "C1",
                "--folds",
                "F2",
                "--root",
                str(ROOT),
                "--output-root",
                str(tmp_path),
            ]
        )


def test_v9_model_constructor_and_signature_use_the_verified_requested_seed(
    tmp_path: Path,
) -> None:
    import train_gbdt_v9 as trainer

    spec = v9_lgb_spec(_candidate("C0"), seed=7)
    model = trainer.make_v9_lgb_model(
        spec, "kpx_group_1", n_estimators=3, early_stopping=True
    )
    assert model.get_params()["random_state"] == 7

    def fit_model(**kwargs: Any) -> _FakeModel:
        assert kwargs["spec"].seed == 7
        return _FakeModel(seed=7)

    artifact = train_v9_fold(
        _candidate("C0"),
        "kpx_group_1",
        _fold(),
        _tiny_c0_bundle(),
        tmp_path,
        root=ROOT,
        seed=7,
        fit_model_fn=fit_model,
        model_saver_fn=lambda _model, path: path.write_text(
            "seeded model\n", encoding="utf-8"
        ),
    )
    signature = json.loads(artifact.signature_path.read_text(encoding="utf-8"))
    assert signature["seed"] == 7
    assert signature["verified_model_seed"] == 7


def test_candidate_artifact_is_a_frozen_fold_collection() -> None:
    artifact = CandidateArtifact(
        candidate_id="C0",
        run_id="v9_lgb_native_replay",
        folds=(),
        final_refit=False,
    )

    with pytest.raises(Exception):
        artifact.folds += ()


def test_train_v9_stage_validates_surface_before_any_candidate_training(
    tmp_path: Path,
) -> None:
    import train_gbdt_v9 as trainer

    decision = {"selected_candidate_id": "C0"}
    with patch.object(
        trainer,
        "validate_surface_authorization",
        side_effect=PermissionError("surface denied"),
    ) as authorize, patch.object(trainer, "train_v9_candidate") as train:
        with pytest.raises(PermissionError, match="surface denied"):
            train_v9_stage(
                ["C2"], ["F1"], decision, ROOT, tmp_path
            )
        authorize.assert_called_once()
        train.assert_not_called()


def test_train_v9_stage_dispatches_cumulative_candidates_on_frozen_surface(
    tmp_path: Path,
) -> None:
    import train_gbdt_v9 as trainer

    decision = {"selected_candidate_id": "C1"}
    artifacts = [
        CandidateArtifact("C2", "v9_lgb_kma_compact", ()),
        CandidateArtifact("C3", "v9_lgb_kma_gefs", ()),
    ]
    with patch.object(
        trainer,
        "validate_surface_authorization",
        return_value={"selected_candidate_id": "C1"},
    ), patch.object(trainer, "train_v9_candidate", side_effect=artifacts) as train:
        result = train_v9_stage(
            ["C2", "C3"], ["F1"], decision, ROOT, tmp_path
        )

    assert result == artifacts
    assert [call.args[:2] for call in train.call_args_list] == [
        ("C2", ("F1",)),
        ("C3", ("F1",)),
    ]
    assert all(
        call.kwargs["surface_decision"] is decision for call in train.call_args_list
    )


def test_train_v9_stage_allows_only_one_forward_candidate_after_f1(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="single forward-selected"):
        train_v9_stage(
            ["C2", "C3"], ["F2"], {"selected_candidate_id": "C0"}, ROOT, tmp_path
        )
