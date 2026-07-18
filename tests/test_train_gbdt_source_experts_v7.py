from __future__ import annotations

import importlib
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import features_gbdt_v7 as features
from features_gbdt_v2 import CAPACITY_KWH, TARGET_COLS
from validation_gbdt_v3 import (
    assert_oof_keys,
    canonical_sha256,
    expected_oof_keys,
    oof_key_fingerprint,
)


ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "train_gbdt_source_experts_v7.py"
SEED_PATH = ROOT / "configs/gbdt_v7_expert_catalog_seed.json"
ANCHOR_OOF_KEY_FINGERPRINT = (
    "25382f80b81c835dbfedf4713ce8375014cc9598d4cc74159db2d42c18dce100"
)


def _trainer():
    assert MODULE_PATH.exists(), "Task 5 trainer module has not been implemented"
    return importlib.import_module("train_gbdt_source_experts_v7")


def test_training_cli_builds_bundle_once_and_executes_active_catalog_rows(
    tmp_path, monkeypatch, capsys
):
    module = _trainer()
    catalog_path = tmp_path / "configs/gbdt_v7_expert_catalog.json"
    catalog_path.parent.mkdir(parents=True)
    catalog_payload = {
                "version": "gbdt_v7_expert_catalog_v1",
                "state": "READY",
                "anchor_oof_key_fingerprint": ANCHOR_OOF_KEY_FINGERPRINT,
                "feature_lineage_content_sha256": "lineage-sha",
                "candidates": [
                    {"run_id": "active", "role": "P_gfs_lgb", "target_scope": ["kpx_group_1"]},
                    {"run_id": "other", "role": "P_ldaps_lgb", "target_scope": ["kpx_group_1"]},
                    {"run_id": "closed", "role": "P_ext_only_lgb", "target_scope": []},
                ],
                "submission_output_allowed": False,
            }
    catalog_payload["catalog_sha256"] = canonical_sha256(catalog_payload)
    catalog_path.write_text(json.dumps(catalog_payload), encoding="utf-8")
    contract_path = tmp_path / "configs/gbdt_v7_source_quality_contract.json"
    contract_path.write_text("{}", encoding="utf-8")
    selection_path = tmp_path / "reports/analysis_runs/gbdt_v7_external_source_selection.csv"
    selection_path.parent.mkdir(parents=True)
    selection_path.write_text("source_id\nsource\n", encoding="utf-8")
    external_contract_path = tmp_path / "configs/gbdt_v6_external_data_contract.json"
    external_contract_path.write_text("{}", encoding="utf-8")
    sentinel_bundle = SimpleNamespace(lineage_manifest=pd.DataFrame())
    calls = {"build": 0, "lineage": 0, "train": []}

    monkeypatch.setattr(
        module,
        "load_frozen_phase0a_contract",
        lambda path: {
            "contract": str(path),
            "source_selection_sha256": hashlib.sha256(
                selection_path.read_bytes()
            ).hexdigest(),
        },
    )
    monkeypatch.setattr(module, "load_external_contract", lambda path: {"external": str(path)})

    def fake_build(data_dir, external_contract, selection):
        calls["build"] += 1
        assert external_contract["external"].endswith("gbdt_v6_external_data_contract.json")
        assert list(selection["source_id"]) == ["source"]
        return sentinel_bundle

    monkeypatch.setattr(module, "build_v7_feature_bundle", fake_build)

    def fake_lineage_hash(frame):
        assert frame is sentinel_bundle.lineage_manifest
        calls["lineage"] += 1
        return "lineage-sha"

    monkeypatch.setattr(module, "feature_lineage_content_sha256", fake_lineage_hash)

    def fake_train(row, bundle, output_root, **kwargs):
        assert bundle is sentinel_bundle
        calls["train"].append((row["run_id"], Path(output_root)))
        return {"run_id": row["run_id"], "fit_budget": {"outer_fold_fits": 3}}

    monkeypatch.setattr(module, "train_source_expert", fake_train)

    result = module.main(
        [
            "--catalog",
            str(catalog_path),
            "--contract",
            str(contract_path),
            "--source-selection",
            str(selection_path),
            "--external-contract",
            str(external_contract_path),
            "--data-dir",
            str(tmp_path / "open"),
            "--output-root",
            str(tmp_path),
            "--roles",
            "P_gfs_lgb",
        ]
    )

    assert result == 0
    assert calls == {"build": 1, "lineage": 1, "train": [("active", tmp_path)]}
    output = json.loads(capsys.readouterr().out)
    assert output["state"] == "TRAINED"
    assert output["trained_run_ids"] == ["active"]


def test_training_cli_closes_without_building_when_catalog_has_no_active_roles(
    tmp_path, monkeypatch, capsys
):
    module = _trainer()
    catalog_path = tmp_path / "catalog.json"
    catalog_payload = {
                "version": "gbdt_v7_expert_catalog_v1",
                "state": "CLOSED_NO_USABLE_FALLBACK_SOURCE",
                "candidates": [],
                "submission_output_allowed": False,
            }
    catalog_payload["catalog_sha256"] = canonical_sha256(catalog_payload)
    catalog_path.write_text(json.dumps(catalog_payload), encoding="utf-8")
    monkeypatch.setattr(
        module,
        "build_v7_feature_bundle",
        lambda *args, **kwargs: pytest.fail("closed catalog must not build features"),
    )

    assert module.main(["--catalog", str(catalog_path), "--output-root", str(tmp_path)]) == 0
    assert json.loads(capsys.readouterr().out)["state"] == "CLOSED_NO_USABLE_FALLBACK_SOURCE"


def _phase0_decision() -> dict[str, object]:
    safety_rows = [
        {
            "target": target,
            "route": route,
            "status": "SAFETY_ONLY_INSUFFICIENT_NATURAL_EVIDENCE",
        }
        for target in TARGET_COLS
        for route in ("LDAPS_UNAVAILABLE", "GFS_UNAVAILABLE", "BOTH_UNAVAILABLE")
    ]
    return {
        "version": "gbdt_v7_phase0_decision_v1",
        "target_route_evidence": safety_rows,
        "arbitration_readiness": {
            target: {"state": "INDEPENDENT_CONSENSUS_UNAVAILABLE"}
            for target in TARGET_COLS
        },
        "phase1_role_budget": {
            "reused_zero_run_roles": ["P_both_lgb"],
            "new_source_expert_roles": [
                "P_gfs_lgb",
                "P_ldaps_lgb",
                "P_gfs_ext_lgb",
                "P_ldaps_ext_lgb",
                "P_ext_only_lgb",
            ],
            "masked_replay_control_roles": ["P_both_masked_replay_control"],
        },
        "fit_budget": {
            "artifact_runs_total": 6,
            "reused_anchor_roles": 1,
            "reused_anchor_artifact_runs": 0,
            "new_source_expert_roles": 5,
            "masked_replay_controls": 1,
            "source_expert_outer_fold_fits": 45,
            "masked_replay_outer_fold_fits": 9,
            "outer_fold_fits": 54,
            "source_expert_final_refits": 15,
            "masked_replay_final_refits": 0,
            "final_refits": 15,
        },
    }


def _source_selection(*, external_available: bool = True) -> pd.DataFrame:
    rows = []
    for target in TARGET_COLS:
        for source_id, family in (
            ("gefs", "NOAA_GFS_FAMILY"),
            ("kma_safe", "KMA_FAMILY"),
            ("ecmwf_det", "ECMWF_FAMILY"),
        ):
            rows.append(
                {
                    "target": target,
                    "source_id": source_id,
                    "independence_family": family,
                    "eligible_for_fallback": external_available,
                }
            )
    return pd.DataFrame(rows)


def _manifest(*, include_external: bool = True) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    roles = [
        "P_gfs_lgb",
        "P_ldaps_lgb",
        "P_gfs_ext_lgb",
        "P_ldaps_ext_lgb",
        "P_ext_only_lgb",
    ]
    for role in roles:
        for target in TARGET_COLS:
            schema_hash = canonical_sha256({"role": role, "target": target})
            features_for_pair = [("hour", "TIME", "", "")]
            if role.startswith("P_gfs"):
                features_for_pair.append(("gfs_wind", "GFS", "", ""))
            if role.startswith("P_ldaps"):
                features_for_pair.append(("ldaps_wind", "LDAPS", "", ""))
            if include_external and "ext" in role:
                features_for_pair.append(
                    (
                        "external_gefs_wind",
                        "EXTERNAL|EXTERNAL:gefs",
                        "gefs",
                        "NOAA_GFS_FAMILY",
                    )
                )
                if target == "kpx_group_3":
                    features_for_pair.append(
                        (
                            "external_ecmwf_wind",
                            "EXTERNAL|EXTERNAL:ecmwf_det",
                            "ecmwf_det",
                            "ECMWF_FAMILY",
                        )
                    )
            for feature, lineage, source_id, family in features_for_pair:
                rows.append(
                    {
                        "role": role,
                        "target": target,
                        "feature": feature,
                        "source_lineage": lineage,
                        "external_source_id": source_id,
                        "independence_family": family,
                        "dtype": "float64",
                        "train_missing_rate": 0.0,
                        "test_missing_rate": 0.0,
                        "schema_hash": schema_hash,
                    }
                )
    return pd.DataFrame(rows, columns=features.MANIFEST_COLUMNS)


def _finalized_catalog(
    *, external_available: bool = True, include_external: bool = True
) -> dict[str, object]:
    trainer = _trainer()
    return trainer.finalize_expert_catalog(
        trainer.load_expert_catalog_seed(SEED_PATH),
        _phase0_decision(),
        _source_selection(external_available=external_available),
        _manifest(include_external=include_external),
    )


def test_seed_matches_frozen_task5_contract() -> None:
    seed = json.loads(SEED_PATH.read_text(encoding="utf-8"))

    assert seed == {
        "version": "gbdt_v7_expert_catalog_seed_v1",
        "anchor_lgb_run_id": "lgb_spatial_l1_mixed_a225_b025_v3",
        "fold_schema": "rolling_3fold_v3_frozen",
        "family": "lightgbm",
        "objective": "regression_l1",
        "max_estimators": 1400,
        "learning_rate": 0.035,
        "weight_policy": {"kind": "mixed", "alpha": 2.25, "beta": 0.25},
        "roles": [
            {"run_id": "gbdt_v7_gfs_lgb", "role": "P_gfs_lgb"},
            {"run_id": "gbdt_v7_ldaps_lgb", "role": "P_ldaps_lgb"},
            {"run_id": "gbdt_v7_gfs_ext_lgb", "role": "P_gfs_ext_lgb"},
            {"run_id": "gbdt_v7_ldaps_ext_lgb", "role": "P_ldaps_ext_lgb"},
            {"run_id": "gbdt_v7_ext_only_lgb", "role": "P_ext_only_lgb"},
        ],
        "local_test_artifact_name": "test_predictions.parquet",
        "submission_output_allowed": False,
    }


def test_catalog_finalizer_preserves_safety_only_fallbacks_and_exact_budget() -> None:
    catalog = _finalized_catalog()

    assert [row["role"] for row in catalog["candidates"]] == [
        "P_gfs_lgb",
        "P_ldaps_lgb",
        "P_gfs_ext_lgb",
        "P_ldaps_ext_lgb",
        "P_ext_only_lgb",
    ]
    assert "P_both_lgb" not in {row["role"] for row in catalog["candidates"]}
    assert catalog["fit_budget"] == _phase0_decision()["fit_budget"]
    assert catalog["anchor_oof_key_fingerprint"] == ANCHOR_OOF_KEY_FINGERPRINT
    for row in catalog["candidates"]:
        assert row["anchor_oof_key_fingerprint"] == ANCHOR_OOF_KEY_FINGERPRINT
        assert row["scope_oof_key_fingerprint"] == ANCHOR_OOF_KEY_FINGERPRINT
        assert row["target_scope"] == TARGET_COLS
        assert set(row["feature_schema_hashes"]) == set(TARGET_COLS)
        assert set(row["target_status"].values()) == {"READY"}
        spec = _trainer().source_expert_spec(row)
        assert spec.family == "lightgbm"
        assert spec.objective == "regression_l1"
        assert spec.max_estimators == 1400
        assert spec.learning_rate == pytest.approx(0.035)
        assert spec.policy.kind == "mixed"
        assert spec.policy.alpha == pytest.approx(2.25)
        assert spec.policy.beta == pytest.approx(0.25)


def test_partial_target_catalog_keeps_full_anchor_and_derives_scope_fingerprint() -> None:
    trainer = _trainer()
    manifest = _manifest()
    manifest = manifest.loc[
        ~(
            manifest["role"].eq("P_gfs_lgb")
            & manifest["target"].eq("kpx_group_3")
        )
    ].reset_index(drop=True)

    catalog = trainer.finalize_expert_catalog(
        trainer.load_expert_catalog_seed(SEED_PATH),
        _phase0_decision(),
        _source_selection(),
        manifest,
    )
    row = next(
        candidate
        for candidate in catalog["candidates"]
        if candidate["role"] == "P_gfs_lgb"
    )
    anchor = pd.read_csv(
        ROOT
        / "open/lgb_spatial_l1_mixed_a225_b025_v3_models/oof_predictions.csv",
        encoding="utf-8-sig",
    )
    scoped = anchor.loc[anchor["target"].isin(TARGET_COLS[:2])]

    assert catalog["anchor_oof_key_fingerprint"] == ANCHOR_OOF_KEY_FINGERPRINT
    assert row["anchor_oof_key_fingerprint"] == ANCHOR_OOF_KEY_FINGERPRINT
    assert row["scope_oof_key_fingerprint"] == oof_key_fingerprint(scoped)
    assert row["target_scope"] == TARGET_COLS[:2]
    assert row["target_status"]["kpx_group_3"] == "BLOCKED_SOURCE_UNAVAILABLE"


def test_finalizer_excludes_only_blocked_target_roles_from_budget() -> None:
    catalog = _finalized_catalog(
        external_available=False, include_external=False
    )
    by_role = {row["role"]: row for row in catalog["candidates"]}

    for role in ("P_gfs_lgb", "P_ldaps_lgb"):
        assert by_role[role]["target_scope"] == TARGET_COLS
    for role in ("P_gfs_ext_lgb", "P_ldaps_ext_lgb", "P_ext_only_lgb"):
        assert by_role[role]["target_scope"] == []
        assert set(by_role[role]["target_status"].values()) == {
            "BLOCKED_SOURCE_UNAVAILABLE"
        }
    assert catalog["fit_budget"] == {
        "artifact_runs_total": 3,
        "reused_anchor_roles": 1,
        "reused_anchor_artifact_runs": 0,
        "new_source_expert_roles": 2,
        "masked_replay_controls": 1,
        "source_expert_outer_fold_fits": 18,
        "masked_replay_outer_fold_fits": 9,
        "outer_fold_fits": 27,
        "source_expert_final_refits": 6,
        "masked_replay_final_refits": 0,
        "final_refits": 6,
    }


def test_finalizer_rejects_phase0_budget_drift() -> None:
    trainer = _trainer()
    phase0 = _phase0_decision()
    phase0["fit_budget"] = {**phase0["fit_budget"], "outer_fold_fits": 55}

    with pytest.raises(ValueError, match="fit budget"):
        trainer.finalize_expert_catalog(
            trainer.load_expert_catalog_seed(SEED_PATH),
            phase0,
            _source_selection(),
            _manifest(),
        )


def test_finalizer_rejects_manifest_schema_hash_drift_and_noneligible_sources() -> None:
    trainer = _trainer()
    manifest = _manifest()
    pair = manifest["role"].eq("P_gfs_lgb") & manifest["target"].eq(
        "kpx_group_1"
    )
    manifest.loc[manifest.index[pair][0], "schema_hash"] = "0" * 64
    with pytest.raises(ValueError, match="schema hash"):
        trainer.finalize_expert_catalog(
            trainer.load_expert_catalog_seed(SEED_PATH),
            _phase0_decision(),
            _source_selection(),
            manifest,
        )

    selection = _source_selection()
    selection.loc[selection["source_id"].eq("gefs"), "eligible_for_fallback"] = False
    with pytest.raises(ValueError, match="eligible"):
        trainer.finalize_expert_catalog(
            trainer.load_expert_catalog_seed(SEED_PATH),
            _phase0_decision(),
            selection,
            _manifest(),
        )


def test_finalizer_allows_ecmwf_selection_for_all_targets_but_manifest_only_g3() -> None:
    catalog = _finalized_catalog()
    assert len(catalog["candidates"]) == 5

    trainer = _trainer()
    poisoned = _manifest()
    source_row = poisoned.loc[
        poisoned["external_source_id"].eq("ecmwf_det")
        & poisoned["target"].eq("kpx_group_3")
    ].iloc[0].copy()
    source_row["target"] = "kpx_group_1"
    source_row["schema_hash"] = poisoned.loc[
        poisoned["role"].eq(source_row["role"])
        & poisoned["target"].eq("kpx_group_1"),
        "schema_hash",
    ].iloc[0]
    poisoned = pd.concat([poisoned, source_row.to_frame().T], ignore_index=True)
    with pytest.raises(ValueError, match="ECMWF.*kpx_group_3"):
        trainer.finalize_expert_catalog(
            trainer.load_expert_catalog_seed(SEED_PATH),
            _phase0_decision(),
            _source_selection(),
            poisoned,
        )


def test_finalizer_validates_anchor_oof_fingerprint_contract(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    trainer = _trainer()
    anchor_dir = tmp_path / "lgb_spatial_l1_mixed_a225_b025_v3_models"
    anchor_dir.mkdir()
    pd.DataFrame(
        {
            "target": ["kpx_group_1"],
            "fold_id": ["G12-F1"],
            "forecast_kst_dtm": ["2023-01-01 01:00:00"],
        }
    ).to_csv(anchor_dir / "oof_predictions.csv", index=False)
    (anchor_dir / "candidate_config.json").write_text(
        json.dumps(
            {
                "candidate": {
                    "run_id": "lgb_spatial_l1_mixed_a225_b025_v3",
                    "family": "lightgbm",
                    "objective": "regression_l1",
                    "max_estimators": 1400,
                    "learning_rate": 0.035,
                    "policy": {"kind": "mixed", "alpha": 2.25, "beta": 0.25},
                },
                "fold_schema_version": "rolling_3fold_v3_frozen",
                "oof_key_fingerprint": ANCHOR_OOF_KEY_FINGERPRINT,
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(trainer, "ANCHOR_ARTIFACT_ROOT", tmp_path)

    with pytest.raises(ValueError, match="anchor OOF key fingerprint"):
        trainer.finalize_expert_catalog(
            trainer.load_expert_catalog_seed(SEED_PATH),
            _phase0_decision(),
            _source_selection(),
            _manifest(),
        )


def _tiny_bundle() -> features.V7FeatureBundle:
    timestamps = pd.to_datetime(
        [
            "2022-02-01 01:00:00",
            "2023-02-01 01:00:00",
            "2023-08-01 01:00:00",
            "2024-03-01 01:00:00",
            "2024-08-01 01:00:00",
        ]
    )
    labels = pd.DataFrame({"forecast_kst_dtm": timestamps})
    for index, target in enumerate(TARGET_COLS, start=1):
        labels[target] = np.linspace(1000.0 * index, 2000.0 * index, len(labels))
    sample_keys = pd.DataFrame(
        {
            "forecast_kst_dtm": pd.to_datetime(
                ["2025-01-01 01:00:00", "2025-01-01 02:00:00"]
            )
        }
    )
    train = {
        target: pd.DataFrame(
            {"gfs_wind": np.arange(len(labels), dtype=float), "hour": [1] * len(labels)}
        )
        for target in TARGET_COLS
    }
    test = {
        target: pd.DataFrame(
            {"gfs_wind": [5.0, 6.0], "hour": [1, 2]}
        )
        for target in TARGET_COLS
    }
    lineage = {
        "gfs_wind": frozenset({"GFS"}),
        "hour": frozenset({"TIME"}),
    }
    hashes = {
        target: features.feature_schema_hash(train[target], lineage)
        for target in TARGET_COLS
    }
    role_frames = features.RoleFeatureFrames(
        train=train,
        test=test,
        columns={target: tuple(train[target].columns) for target in TARGET_COLS},
        schema_hash=hashes,
    )
    manifest = features.build_lineage_manifest(
        {"P_gfs_lgb": role_frames}, lineage, {}
    )
    return features.V7FeatureBundle(
        labels=labels,
        sample_keys=sample_keys,
        roles={"P_gfs_lgb": role_frames},
        lineage=lineage,
        lineage_manifest=manifest,
    )


def _tiny_catalog_row(bundle: features.V7FeatureBundle) -> dict[str, object]:
    expected = expected_oof_keys(bundle.labels)
    fingerprint = oof_key_fingerprint(expected)
    return {
        "run_id": "gbdt_v7_gfs_lgb",
        "role": "P_gfs_lgb",
        "family": "lightgbm",
        "objective": "regression_l1",
        "max_estimators": 1400,
        "learning_rate": 0.035,
        "weight_policy": {"kind": "mixed", "alpha": 2.25, "beta": 0.25},
        "target_scope": list(TARGET_COLS),
        "target_status": {target: "READY" for target in TARGET_COLS},
        "feature_schema_hashes": dict(
            bundle.roles["P_gfs_lgb"].schema_hash
        ),
        "anchor_oof_key_fingerprint": fingerprint,
        "scope_oof_key_fingerprint": fingerprint,
        "external_sources": {target: [] for target in TARGET_COLS},
        "local_test_artifact_name": "test_predictions.parquet",
        "submission_output_allowed": False,
    }


class _FakeBooster:
    params = {"objective": "regression_l1"}

    def save_model(self, path: str) -> None:
        Path(path).write_text("fake lightgbm model", encoding="utf-8")


class _FakeModel:
    booster_ = _FakeBooster()
    best_iteration_ = 7

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        return np.full(len(frame), 0.5, dtype=float)


def test_lightweight_injected_trainer_writes_only_contract_artifacts(tmp_path: Path) -> None:
    trainer = _trainer()
    bundle = _tiny_bundle()
    row = _tiny_catalog_row(bundle)
    fit_calls: list[dict[str, object]] = []

    def fake_fit_model(**kwargs):
        fit_calls.append(kwargs)
        return _FakeModel()

    def pickle_parquet(frame: pd.DataFrame, path: Path) -> None:
        frame.to_pickle(path)

    result = trainer.train_source_expert(
        row,
        bundle,
        tmp_path,
        fit_model_fn=fake_fit_model,
        fit_weights_fn=trainer.fit_fold_weights,
        parquet_writer_fn=pickle_parquet,
        expected_anchor_oof_fingerprint=row["anchor_oof_key_fingerprint"],
    )

    run_dir = tmp_path / "reports/artifacts/gbdt_v7_gfs_lgb"
    assert len(fit_calls) == 12
    assert set(path.name for path in run_dir.iterdir()) == {
        "oof_predictions.parquet",
        "fold_metrics.csv",
        "feature_lineage.csv",
        "candidate_config.json",
        "test_predictions.parquet",
        "models",
    }
    oof = pd.read_pickle(run_dir / "oof_predictions.parquet")
    assert list(oof.columns) == [
        "target",
        "fold_id",
        "forecast_kst_dtm",
        "actual",
        "prediction",
        "capacity",
    ]
    assert_oof_keys(oof, expected_oof_keys(bundle.labels))
    assert oof_key_fingerprint(oof) == row["scope_oof_key_fingerprint"]
    test = pd.read_pickle(run_dir / "test_predictions.parquet")
    assert list(test.columns) == ["forecast_kst_dtm", *TARGET_COLS]
    assert "actual" not in test
    assert not test[TARGET_COLS].isna().any().any()
    assert not list(tmp_path.rglob("*_submit.csv"))
    assert not list(tmp_path.rglob("submission.csv"))
    expected_models = {
        f"{fold.target}_{fold.fold_id}.txt"
        for fold in trainer.rolling_fold_definitions()
    } | {f"{target}_final.txt" for target in TARGET_COLS}
    assert {path.name for path in (run_dir / "models").iterdir()} == expected_models
    config = json.loads((run_dir / "candidate_config.json").read_text())
    assert config["anchor_oof_key_fingerprint"] == row["anchor_oof_key_fingerprint"]
    assert config["scope_oof_key_fingerprint"] == row["scope_oof_key_fingerprint"]
    assert config["fit_budget"] == {
        "artifact_runs": 1,
        "outer_fold_fits": 9,
        "final_refits": 3,
    }
    assert result["paths"]["test"] == str(run_dir / "test_predictions.parquet")


def test_trainer_rejects_bundle_schema_drift_before_fitting(tmp_path: Path) -> None:
    trainer = _trainer()
    bundle = _tiny_bundle()
    row = _tiny_catalog_row(bundle)
    row["feature_schema_hashes"] = {
        **row["feature_schema_hashes"],
        "kpx_group_1": "0" * 64,
    }

    with pytest.raises(ValueError, match="feature schema hash"):
        trainer.train_source_expert(
            row,
            bundle,
            tmp_path,
            fit_model_fn=lambda **_kwargs: pytest.fail("fit must not start"),
            expected_anchor_oof_fingerprint=row["anchor_oof_key_fingerprint"],
        )
    assert not (tmp_path / "reports/artifacts").exists()


def test_local_test_writer_enforces_parquet_name_and_schema(tmp_path: Path) -> None:
    trainer = _trainer()
    valid = pd.DataFrame(
        {
            "forecast_kst_dtm": ["2025-01-01 01:00:00"],
            **{target: [0.0] for target in TARGET_COLS},
        }
    )
    writer = lambda frame, path: frame.to_pickle(path)
    trainer.write_local_test_predictions(
        valid, tmp_path / "test_predictions.parquet", parquet_writer_fn=writer
    )
    assert (tmp_path / "test_predictions.parquet").exists()

    with pytest.raises(ValueError, match="actual|schema"):
        trainer.write_local_test_predictions(
            valid.assign(actual=1.0),
            tmp_path / "nested/test_predictions.parquet",
            parquet_writer_fn=writer,
        )
    with pytest.raises(ValueError, match="test_predictions.parquet"):
        trainer.write_local_test_predictions(
            valid, tmp_path / "submission.csv", parquet_writer_fn=writer
        )


def test_local_test_writer_real_parquet_round_trip(tmp_path: Path) -> None:
    trainer = _trainer()
    frame = pd.DataFrame(
        {
            "forecast_kst_dtm": pd.to_datetime(["2025-01-01 01:00:00"]),
            **{target: [float(index)] for index, target in enumerate(TARGET_COLS)},
        }
    )
    path = tmp_path / "test_predictions.parquet"

    trainer.write_local_test_predictions(frame, path)

    actual = pd.read_parquet(path)
    pd.testing.assert_frame_equal(actual, frame)


def test_partial_target_scope_trains_with_scope_fingerprint(tmp_path: Path) -> None:
    trainer = _trainer()
    bundle = _tiny_bundle()
    row = _tiny_catalog_row(bundle)
    row["target_scope"] = list(TARGET_COLS[:2])
    row["target_status"]["kpx_group_3"] = "BLOCKED_SOURCE_UNAVAILABLE"
    row["feature_schema_hashes"].pop("kpx_group_3")
    scoped_keys = expected_oof_keys(bundle.labels)
    scoped_keys = scoped_keys.loc[scoped_keys["target"].isin(TARGET_COLS[:2])]
    row["scope_oof_key_fingerprint"] = oof_key_fingerprint(scoped_keys)
    fit_calls: list[str] = []

    def fake_fit(**kwargs):
        fit_calls.append(str(kwargs["target"]))
        return _FakeModel()

    result = trainer.train_source_expert(
        row,
        bundle,
        tmp_path,
        fit_model_fn=fake_fit,
        parquet_writer_fn=lambda frame, path: frame.to_pickle(path),
        expected_anchor_oof_fingerprint=row["anchor_oof_key_fingerprint"],
    )

    assert len(fit_calls) == 8
    assert result["target_scope"] == TARGET_COLS[:2]
    test = pd.read_pickle(
        tmp_path / "reports/artifacts/gbdt_v7_gfs_lgb/test_predictions.parquet"
    )
    assert test["kpx_group_3"].isna().all()


@pytest.mark.parametrize(
    ("field", "forged", "message"),
    [
        ("source_lineage", "LDAPS", "lineage"),
        ("dtype", "float32", "dtype"),
        ("external_source_id", "gefs", "provenance"),
        ("independence_family", "NOAA_GFS_FAMILY", "provenance"),
    ],
)
def test_trainer_reconciles_every_manifest_row_before_fit(
    field: str,
    forged: str,
    message: str,
    tmp_path: Path,
) -> None:
    trainer = _trainer()
    bundle = _tiny_bundle()
    poisoned_manifest = bundle.lineage_manifest.copy()
    mask = poisoned_manifest["feature"].eq("gfs_wind")
    poisoned_manifest.loc[mask, field] = forged
    poisoned = features.V7FeatureBundle(
        labels=bundle.labels,
        sample_keys=bundle.sample_keys,
        roles=bundle.roles,
        lineage=bundle.lineage,
        lineage_manifest=poisoned_manifest,
    )
    row = _tiny_catalog_row(bundle)

    with pytest.raises(ValueError, match=message):
        trainer.train_source_expert(
            row,
            poisoned,
            tmp_path,
            fit_model_fn=lambda **_kwargs: pytest.fail("fit must not start"),
            parquet_writer_fn=lambda frame, path: frame.to_pickle(path),
            expected_anchor_oof_fingerprint=row["anchor_oof_key_fingerprint"],
        )

    assert not (tmp_path / "reports/artifacts").exists()


def _tiny_ecmwf_bundle() -> features.V7FeatureBundle:
    base = _tiny_bundle()
    train = {
        target: frame.rename(columns={"gfs_wind": "ecmwf_wind"})
        for target, frame in base.roles["P_gfs_lgb"].train.items()
    }
    test = {
        target: frame.rename(columns={"gfs_wind": "ecmwf_wind"})
        for target, frame in base.roles["P_gfs_lgb"].test.items()
    }
    lineage = {
        "ecmwf_wind": frozenset({"EXTERNAL", "EXTERNAL:ecmwf_det"}),
        "hour": frozenset({"TIME"}),
    }
    hashes = {
        target: features.feature_schema_hash(frame, lineage)
        for target, frame in train.items()
    }
    role_frames = features.RoleFeatureFrames(
        train=train,
        test=test,
        columns={target: tuple(frame.columns) for target, frame in train.items()},
        schema_hash=hashes,
    )
    manifest = features.build_lineage_manifest(
        {"P_ext_only_lgb": role_frames},
        lineage,
        {
            "ecmwf_wind": {
                "source_id": "ecmwf_det",
                "independence_family": "ECMWF_FAMILY",
            }
        },
    )
    return features.V7FeatureBundle(
        labels=base.labels,
        sample_keys=base.sample_keys,
        roles={"P_ext_only_lgb": role_frames},
        lineage=lineage,
        lineage_manifest=manifest,
    )


def test_trainer_rejects_ecmwf_outside_g3_before_fit(tmp_path: Path) -> None:
    trainer = _trainer()
    bundle = _tiny_ecmwf_bundle()
    expected = expected_oof_keys(bundle.labels)
    fingerprint = oof_key_fingerprint(expected)
    row = {
        **_tiny_catalog_row(_tiny_bundle()),
        "run_id": "gbdt_v7_ext_only_lgb",
        "role": "P_ext_only_lgb",
        "feature_schema_hashes": dict(
            bundle.roles["P_ext_only_lgb"].schema_hash
        ),
        "anchor_oof_key_fingerprint": fingerprint,
        "scope_oof_key_fingerprint": fingerprint,
        "external_sources": {
            target: ["ecmwf_det"] for target in TARGET_COLS
        },
    }

    with pytest.raises(ValueError, match="ECMWF.*kpx_group_3"):
        trainer.train_source_expert(
            row,
            bundle,
            tmp_path,
            fit_model_fn=lambda **_kwargs: pytest.fail("fit must not start"),
            parquet_writer_fn=lambda frame, path: frame.to_pickle(path),
            expected_anchor_oof_fingerprint=fingerprint,
        )

    assert not (tmp_path / "reports/artifacts").exists()


def test_late_artifact_failure_cleans_staging_and_retry_succeeds(
    tmp_path: Path,
) -> None:
    trainer = _trainer()
    bundle = _tiny_bundle()
    row = _tiny_catalog_row(bundle)
    writes = 0

    def fail_second_write(frame: pd.DataFrame, path: Path) -> None:
        nonlocal writes
        writes += 1
        if writes == 2:
            raise RuntimeError("late parquet failure")
        frame.to_pickle(path)

    with pytest.raises(RuntimeError, match="late parquet failure"):
        trainer.train_source_expert(
            row,
            bundle,
            tmp_path,
            fit_model_fn=lambda **_kwargs: _FakeModel(),
            parquet_writer_fn=fail_second_write,
            expected_anchor_oof_fingerprint=row["anchor_oof_key_fingerprint"],
        )

    artifact_root = tmp_path / "reports/artifacts"
    canonical = artifact_root / "gbdt_v7_gfs_lgb"
    assert not canonical.exists()
    assert not list(artifact_root.glob(".gbdt_v7_gfs_lgb.*.tmp"))

    result = trainer.train_source_expert(
        row,
        bundle,
        tmp_path,
        fit_model_fn=lambda **_kwargs: _FakeModel(),
        parquet_writer_fn=lambda frame, path: frame.to_pickle(path),
        expected_anchor_oof_fingerprint=row["anchor_oof_key_fingerprint"],
    )
    assert canonical.is_dir()
    assert result["paths"]["config"] == str(canonical / "candidate_config.json")


def test_dry_run_finalizes_without_writing_catalog(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    trainer = _trainer()
    analysis = tmp_path / "reports/analysis_runs"
    analysis.mkdir(parents=True)
    phase0_path = analysis / "gbdt_v7_phase0_decision.json"
    phase0_path.write_text(json.dumps(_phase0_decision()), encoding="utf-8")
    _source_selection().to_csv(
        analysis / "gbdt_v7_external_source_selection.csv", index=False
    )
    manifest_path = analysis / "gbdt_v7_feature_lineage_manifest.csv"
    _manifest().to_csv(manifest_path, index=False)
    output = tmp_path / "configs/gbdt_v7_expert_catalog.json"

    assert (
        trainer.main(
            [
                "--phase0-decision",
                str(phase0_path),
                "--feature-lineage",
                str(manifest_path),
                "--catalog-seed",
                str(SEED_PATH),
                "--output-catalog",
                str(output),
                "--dry-run",
            ]
        )
        == 0
    )
    assert not output.exists()
    assert "gbdt_v7_expert_catalog_v1" in capsys.readouterr().out
