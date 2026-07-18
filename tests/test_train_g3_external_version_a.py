from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from train_g3_external_version_a import (
    classify_replay,
    family_spec,
    native_reproducibility_contract_complete,
    phase_alias_command,
    write_candidate_artifacts,
)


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
