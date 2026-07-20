from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import pandas as pd
import pytest

from train_g3_external_version_a import (
    CONFIRMATION_BOOTSTRAP_REPLICATES,
    CONFIRMATION_RANDOM_STATE,
    FrozenLGBSurvivors,
    _candidate_artifact_reusable,
    _repository_relative_artifact_path,
    build_family_transfer_catalog,
    classify_replay,
    family_artifact_reproducibility_contract_complete,
    family_artifact_signature,
    family_spec,
    confirmation_environment_fingerprint,
    require_matching_confirmation_environment,
    _temporary_model_random_state,
    native_reproducibility_contract_complete,
    phase_alias_command,
    confirmation_plan,
    replay_gate,
    write_candidate_artifacts,
)


def test_confirmation_manifest_artifact_paths_are_repository_relative(
    tmp_path: Path,
) -> None:
    root = tmp_path.resolve()
    artifact = root / "reports/artifacts/g3a_confirm"

    assert _repository_relative_artifact_path(root, artifact) == (
        "reports/artifacts/g3a_confirm"
    )
    with pytest.raises(ValueError, match="outside repository"):
        _repository_relative_artifact_path(root, root.parent / "other")


def test_a5_confirmation_contract_is_frozen_before_outcomes() -> None:
    decision = {
        "status": "A4_COMPLETE",
        "final_decision": "PROMOTE_LOCAL_ONLY",
        "selected_composition": "cat_only",
        "eligible_candidates": ["cat_only"],
    }

    plan = confirmation_plan(decision)

    assert CONFIRMATION_RANDOM_STATE == 20260718
    assert CONFIRMATION_BOOTSTRAP_REPLICATES == 1000
    assert len(plan) == 2
    assert [row.run_id for row in plan] == [
        "g3a_cat_diversity_confirm_control_seed_42_current_env",
        "g3a_cat_diversity_confirm_seed_20260718",
    ]
    assert [row.random_state for row in plan] == [42, 20260718]
    assert all(row.family == "catboost" for row in plan)
    assert all(row.target == "kpx_group_3" for row in plan)


def test_confirmation_environment_mismatch_is_rejected() -> None:
    control = {
        "software_versions": {"numpy": "2.5.1", "pandas": "3.0.3"},
        "training_row_fingerprint": "rows",
        "feature_schema_hashes_by_stage": {"F3": "schema"},
        "feature_dtype_hashes_by_stage": {"F3": "dtype"},
        "fold_schema_fingerprint": "folds",
        "catalog_sha256": "catalog",
        "selection_sha256": "selection",
    }
    confirmation = {
        **control,
        "software_versions": {"numpy": "2.0.2", "pandas": "2.2.2"},
    }

    with pytest.raises(ValueError, match="environment"):
        require_matching_confirmation_environment(control, confirmation)
    assert confirmation_environment_fingerprint(control) != (
        confirmation_environment_fingerprint(confirmation)
    )


def test_confirmation_seed_reaches_catboost_constructor() -> None:
    from train_gbdt_candidates_v2 import make_model

    candidate = _Candidate(
        run_id="g3a_cat_diversity_confirm_seed_20260718",
        family="catboost",
        blocks=("ecmwf_enfo_g3",),
    )
    spec = family_spec(candidate)
    with _temporary_model_random_state(CONFIRMATION_RANDOM_STATE):
        model = make_model(
            spec.model_spec(), "kpx_group_3", n_estimators=3, early_stopping=False
        )
    assert model.get_params()["random_seed"] == CONFIRMATION_RANDOM_STATE


def test_a5_confirmation_does_not_fit_when_a4_has_no_cat_winner() -> None:
    assert confirmation_plan(
        {
            "status": "A4_COMPLETE",
            "final_decision": "NO_PROMOTION",
            "selected_composition": "",
            "eligible_candidates": [],
        }
    ) == ()


def test_native_reuse_requires_full_reproducibility_contract() -> None:
    complete = {
        "training_row_fingerprint": "rows",
        "feature_dtype_hashes": {"kpx_group_3": "dtypes"},
        "seed_thread_contract": {"random_state": 42},
        "software_versions": {"lightgbm": "4.6.0"},
    }

    assert native_reproducibility_contract_complete(complete)
    for key in complete:
        assert not native_reproducibility_contract_complete(
            {name: value for name, value in complete.items() if name != key}
        )


def test_native_reuse_rejects_recorded_failed_replay(tmp_path: Path) -> None:
    from validation_gbdt_v3 import canonical_sha256, oof_key_fingerprint

    candidate = _Candidate(
        run_id="g3a_cat_native_replay", family="catboost", blocks=()
    )
    oof = pd.DataFrame(
        {
            "target": ["kpx_group_3"] * 3,
            "fold_id": ["G3-F1", "G3-F2", "G3-F3"],
            "forecast_kst_dtm": pd.date_range("2024-01-01", periods=3, freq="h"),
            "actual": [1000.0, 1100.0, 1200.0],
            "prediction": [1001.0, 1101.0, 1201.0],
        }
    )
    test = pd.DataFrame(
        {
            "target": ["kpx_group_3"],
            "forecast_kst_dtm": ["2025-01-01 00:00:00"],
            "prediction": [1300.0],
        }
    )
    feature_columns = ["hour", "gfs_speed"]
    schema_hash = canonical_sha256(feature_columns)
    source_files = []
    for name in (
        "kpx_group_3_G3-F1.cbm",
        "kpx_group_3_G3-F2.cbm",
        "kpx_group_3_G3-F3.cbm",
        "kpx_group_3_final.cbm",
    ):
        path = tmp_path / name
        path.write_text("model", encoding="utf-8")
        source_files.append(path)
    schema_path = tmp_path / "feature_schema_kpx_group_3.csv"
    pd.Series(feature_columns, name="feature").to_csv(schema_path, index=False)
    source_files.append(schema_path)
    catalog_sha256 = "a" * 64
    write_candidate_artifacts(
        run_id=candidate.run_id,
        output_root=tmp_path / "artifacts",
        oof=oof,
        test_predictions=test,
        fold_metrics=pd.DataFrame(
            {
                "fold_id": oof["fold_id"],
                "official_score": [0.5, 0.5, 0.5],
            }
        ),
        validation_metrics=pd.DataFrame(
            {"target": ["kpx_group_3"], "official_score": [0.5]}
        ),
        config={
            "candidate": {
                "run_id": candidate.run_id,
                "family": candidate.family,
                "blocks": [],
            },
            "catalog_sha256": catalog_sha256,
            "artifact_origin": "G3A_NATIVE_TRAINING",
            "training_row_fingerprint": "rows",
            "feature_dtype_hashes": {"kpx_group_3": "dtypes"},
            "seed_thread_contract": {"random_state": 42},
            "software_versions": {"catboost": "1.2.10"},
            "feature_schema_hashes": {"kpx_group_3": schema_hash},
            "oof_key_fingerprint": oof_key_fingerprint(oof),
            "replay_state": "FAIL_CLIPPING",
        },
        model_files=source_files,
    )

    assert not _candidate_artifact_reusable(
        candidate, tmp_path / "artifacts", catalog_sha256
    )


@dataclass(frozen=True)
class _Candidate:
    run_id: str
    family: str
    blocks: tuple[str, ...]


def test_lgb_spec_reuses_frozen_incumbent_policy() -> None:
    candidate = _Candidate(
        run_id="g3a_lgb_both_ecmwf_det",
        family="lightgbm",
        blocks=("ecmwf_det_g3",),
    )

    spec = family_spec(candidate)

    assert spec.family == "lightgbm"
    assert spec.objective == "regression_l1"
    assert spec.feature_family == "spatial_full_hardened"
    assert spec.policy.kind == "mixed"
    assert spec.policy.alpha == 2.25
    assert spec.policy.beta == 0.25


@pytest.mark.parametrize(
    ("family", "objective", "estimators", "learning_rate"),
    (
        ("catboost", "MAE", 900, 0.04),
        ("xgboost", "reg:absoluteerror", 1000, 0.04),
    ),
)
def test_family_spec_matches_actual_g3_incumbent(
    family: str,
    objective: str,
    estimators: int,
    learning_rate: float,
) -> None:
    spec = family_spec(
        _Candidate(run_id=f"g3a_{family}_native_replay", family=family, blocks=())
    )

    assert spec.objective == objective
    assert spec.feature_family == "spatial_full"
    assert spec.max_estimators == estimators
    assert spec.learning_rate == learning_rate
    assert spec.policy.kind == "generation"
    assert spec.policy.alpha == 2.75


def test_replay_classification_checks_tail_and_clipping() -> None:
    diagnostics = {
        "prediction_correlation": 0.9995,
        "mean_abs_prediction_delta_capacity_fraction": 0.0005,
        "p99_abs_prediction_delta_capacity_fraction": 0.003,
        "max_abs_prediction_delta_capacity_fraction": 0.01,
        "official_score_abs_delta": 0.0002,
        "volume_shift_abs": 0.005,
        "mean_abs_prediction_delta_kwh": 10.5,
        "p99_abs_prediction_delta_kwh": 63.0,
        "max_abs_prediction_delta_kwh": 210.0,
        "same_clipping_count": True,
        "same_feature_schema_hash": True,
        "same_training_row_fingerprint": True,
        "same_oof_keys": True,
    }

    assert classify_replay(diagnostics) == "COMPATIBILITY_REPLAY"

    diagnostics["same_clipping_count"] = False
    assert classify_replay(diagnostics) == "REPLAY_FAILED"


def test_exact_replay_requires_near_identity() -> None:
    diagnostics = {
        "prediction_correlation": 0.9999999999,
        "mean_abs_prediction_delta_capacity_fraction": 1e-10,
        "p99_abs_prediction_delta_capacity_fraction": 1e-9,
        "max_abs_prediction_delta_capacity_fraction": 1e-8,
        "official_score_abs_delta": 1e-13,
        "volume_shift_abs": 1e-10,
        "mean_abs_prediction_delta_kwh": 1e-7,
        "p99_abs_prediction_delta_kwh": 1e-6,
        "max_abs_prediction_delta_kwh": 1e-5,
        "same_clipping_count": True,
        "same_feature_schema_hash": True,
        "same_training_row_fingerprint": True,
        "same_oof_keys": True,
        "same_software_versions": True,
        "same_objective_policy": True,
        "same_seed_thread_contract": True,
        "same_feature_dtype_contract": True,
    }

    assert classify_replay(diagnostics) == "EXACT_REPLAY"

    diagnostics["same_software_versions"] = False
    assert classify_replay(diagnostics) == "COMPATIBILITY_REPLAY"


def test_replay_gate_reports_prediction_correlation_failure() -> None:
    assert replay_gate(
        {
            "prediction_correlation": 0.9989,
            "same_feature_schema_hash": True,
            "same_training_row_fingerprint": True,
            "same_clipping_count": True,
            "same_oof_keys": True,
            "official_score_abs_delta": 0.0001,
            "mean_abs_prediction_delta_capacity_fraction": 0.0005,
            "p99_abs_prediction_delta_capacity_fraction": 0.002,
            "max_abs_prediction_delta_capacity_fraction": 0.01,
            "volume_shift_abs": 0.001,
        }
    ) == "FAIL_PREDICTION_CORRELATION"


def _frozen_lgb_survivors() -> FrozenLGBSurvivors:
    return FrozenLGBSurvivors(
        parent_catalog_sha256="a" * 64,
        selection_sha256="b" * 64,
        selection_history={
            "F2": ("F1",),
            "F3": ("F1", "F2"),
            "FINAL": ("F1", "F2", "F3"),
        },
        direct_block_map={
            "F2": ("ecmwf_det_g3",),
            "F3": ("ecmwf_enfo_g3",),
            "FINAL": ("ecmwf_enfo_g3",),
        },
        direct_source_atomic_evidence={
            "run_id": "g3a_lgb_both_ecmwf_enfo",
            "pooled_score_delta": 0.012,
            "official_residual_correlation": 0.9745,
        },
        diversity_block_map={
            "F2": (),
            "F3": (
                "gefs_mean",
                "gefs_spread",
                "kma_safe",
                "ecmwf_det_g3",
                "ecmwf_enfo_g3",
                "ecmwf_thermo_g3",
            ),
            "FINAL": (
                "gefs_mean",
                "gefs_spread",
                "kma_safe",
                "ecmwf_det_g3",
                "ecmwf_enfo_g3",
                "ecmwf_thermo_g3",
            ),
        },
        diversity_source_atomic_evidence={
            "run_id": "g3a_lgb_both_full_ext",
            "f2_residual_correlation_improvement": 0.003785,
            "f3_residual_correlation_improvement": 0.005,
        },
    )


def _family_schema_hashes() -> dict[str, dict[str, dict[str, str]]]:
    return {
        family: {
            "native": {stage: family[0] * 64 for stage in ("F2", "F3", "FINAL")},
            "direct": {stage: "d" * 64 for stage in ("F2", "F3", "FINAL")},
            "diversity": {
                stage: "v" * 64 for stage in ("F2", "F3", "FINAL")
            },
        }
        for family in ("catboost", "xgboost")
    }


def test_transfer_catalog_caps_two_external_survivors_per_family() -> None:
    survivors = _frozen_lgb_survivors()

    catalog = build_family_transfer_catalog(
        survivors,
        expected_schema_hashes_by_family=_family_schema_hashes(),
    )

    for family in ("catboost", "xgboost"):
        external = [
            row
            for row in catalog.candidates
            if row.family == family and row.survivor_role != "native"
        ]
        assert len(external) == 2
    assert catalog.direct_block_map["F2"] == survivors.selected_from(("F1",))
    assert catalog.direct_block_map["F3"] == survivors.selected_from(("F1", "F2"))
    assert catalog.direct_block_map["FINAL"] == survivors.selected_from(
        ("F1", "F2", "F3")
    )
    assert {row.target for row in catalog.candidates} == {"kpx_group_3"}
    assert {row.run_id for row in catalog.candidates if row.survivor_role == "native"} == {
        "g3a_cat_native_replay",
        "g3a_xgb_native_replay",
    }


def test_transfer_catalog_rejects_f2_selection_that_used_f2_labels() -> None:
    survivors = _frozen_lgb_survivors()
    survivors = replace(
        survivors,
        selection_history={
            **survivors.selection_history,
            "F2": ("F1", "F2"),
        },
    )

    with pytest.raises(ValueError, match="F2 transfer selection must use F1 only"):
        build_family_transfer_catalog(
            survivors,
            expected_schema_hashes_by_family=_family_schema_hashes(),
        )


def test_family_artifact_signature_binds_frozen_selection_and_reproducibility() -> None:
    payload = {
        "catalog_sha256": "a" * 64,
        "selection_sha256": "b" * 64,
        "candidate": {"run_id": "g3a_cat_direct", "family": "catboost"},
        "model_spec": {"objective": "MAE", "max_estimators": 900},
        "blocks_by_stage": {"F2": ["ecmwf_det_g3"]},
        "feature_schema_hashes_by_stage": {"F2": "c" * 64},
        "feature_dtype_hashes_by_stage": {"F2": "d" * 64},
        "training_row_fingerprint": "e" * 64,
        "fold_schema_fingerprint": "f" * 64,
        "expected_oof_key_fingerprint": "1" * 64,
        "software_versions": {"catboost": "1.2.10"},
        "seed_thread_contract": {"random_state": 42, "thread_count": "runtime_default"},
    }

    signature = family_artifact_signature(payload)

    assert len(signature) == 64
    assert family_artifact_reproducibility_contract_complete(
        {**payload, "artifact_signature": signature}
    )
    changed = {**payload, "selection_sha256": "2" * 64}
    assert family_artifact_signature(changed) != signature
    assert not family_artifact_reproducibility_contract_complete(
        {key: value for key, value in payload.items() if key != "software_versions"}
    )


def test_artifact_contract_is_g3_only_and_not_submission(tmp_path: Path) -> None:
    oof = pd.DataFrame(
        {
            "target": ["kpx_group_3"],
            "fold_id": ["F1"],
            "forecast_kst_dtm": ["2024-01-01 00:00:00"],
            "actual_kwh": [1000.0],
            "prediction_kwh": [1100.0],
        }
    )
    test = pd.DataFrame(
        {
            "forecast_id": [1],
            "forecast_kst_dtm": ["2025-01-01 00:00:00"],
            "target": ["kpx_group_3"],
            "prediction_kwh": [1200.0],
        }
    )

    paths = write_candidate_artifacts(
        run_id="g3a_test",
        output_root=tmp_path,
        oof=oof,
        test_predictions=test,
        fold_metrics=pd.DataFrame({"fold_id": ["F1"], "official_score": [0.6]}),
        validation_metrics=pd.DataFrame(
            {"target": ["kpx_group_3"], "official_score": [0.6]}
        ),
        config={"catalog_sha256": "abc"},
    )

    stored = pd.read_parquet(paths["oof"])
    assert set(stored["target"]) == {"kpx_group_3"}
    assert paths["test"].name == "test_predictions.parquet"
    assert not list(tmp_path.rglob("*_submit.csv"))


def test_phase_aliases_expand_to_hashed_catalog_commands() -> None:
    command = phase_alias_command(
        "g3a-lgb-atomic",
        Path("configs/gbdt_g3_version_a_catalog.json"),
    )

    assert command[:3] == ["python", "train_g3_external_version_a.py", "--phase"]
    assert "lgb-atomic" in command
    assert command[-2:] == [
        "--catalog",
        "configs/gbdt_g3_version_a_catalog.json",
    ]

    assert phase_alias_command("g3a-lgb-packages")[3] == "lgb-packages"
