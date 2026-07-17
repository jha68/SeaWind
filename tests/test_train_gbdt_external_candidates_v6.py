from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from train_gbdt_external_candidates_v6 import (
    compare_control_to_anchor,
    compose_target_scoped_submission,
    external_control_spec,
    load_phase2_catalog,
    phase2_candidate_spec,
    phase2_fit_mask,
    phase2_internal_variants,
    write_submission_preserving_anchor_text,
)
from validation_gbdt_v3 import TARGET_COLS


def test_external_control_spec_preserves_v3_policy() -> None:
    spec = external_control_spec()

    assert spec.run_id == "gbdt_v6_lgb_external_control"
    assert spec.family == "lightgbm"
    assert spec.objective == "regression_l1"
    assert spec.feature_family == "spatial_full_hardened"
    assert spec.policy.kind == "mixed"
    assert spec.policy.alpha == 2.25
    assert spec.policy.beta == 0.25
    assert spec.max_estimators == 1400
    assert spec.learning_rate == 0.035


def _write_candidate_fixture(
    root: Path,
    run_id: str,
    *,
    prediction_offset: float = 0.0,
    schema_suffix: str = "",
) -> Path:
    model_dir = root / f"{run_id}_models"
    model_dir.mkdir(parents=True)
    rows = []
    fold_rows = []
    for target_index, target in enumerate(TARGET_COLS):
        timestamp = pd.Timestamp("2024-01-01") + pd.Timedelta(
            hours=target_index
        )
        prediction = 1000.0 + target_index + prediction_offset
        rows.append(
            {
                "fold_id": f"F{target_index + 1}",
                "forecast_kst_dtm": timestamp,
                "target": target,
                "actual": 1200.0 + target_index,
                "prediction": prediction,
            }
        )
        fold_rows.append(
            {
                "candidate": run_id,
                "target": target,
                "fold_id": f"F{target_index + 1}",
                "official_one_minus_nmae": 0.86 + target_index * 0.001,
                "official_ficr": 0.38 + target_index * 0.001,
                "official_score": 0.62 + target_index * 0.001,
            }
        )
        pd.Series(
            ["feature_a", f"feature_b{schema_suffix}"], name="feature"
        ).to_csv(
            model_dir / f"feature_schema_{target}.csv",
            index=False,
            encoding="utf-8-sig",
        )
    pd.DataFrame(rows).to_csv(
        model_dir / "oof_predictions.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(fold_rows).to_csv(
        model_dir / "fold_metrics.csv", index=False, encoding="utf-8-sig"
    )
    config = {
        "candidate": {
            "run_id": run_id,
            "run_name": run_id,
            "family": "lightgbm",
            "objective": "regression_l1",
            "feature_family": "spatial_full_hardened",
            "max_estimators": 1400,
            "learning_rate": 0.035,
            "policy": {"kind": "mixed", "alpha": 2.25, "beta": 0.25},
            "regularization_profile": "default",
            "clip_policy": "capacity",
        },
        "oof_key_fingerprint": "fixture",
        "actual_model_objectives": {
            target: "regression_l1" for target in TARGET_COLS
        },
    }
    (model_dir / "candidate_config.json").write_text(
        json.dumps(config), encoding="utf-8"
    )
    submission = pd.DataFrame(
        {
            "forecast_id": [1],
            "forecast_kst_dtm": ["2025-01-01 01:00:00"],
            **{
                target: [1000.0 + index + prediction_offset]
                for index, target in enumerate(TARGET_COLS)
            },
        }
    )
    submission.to_csv(
        root / f"{run_id}_submit.csv", index=False, encoding="utf-8-sig"
    )
    return model_dir


def test_parity_passes_for_semantically_identical_artifacts(tmp_path: Path) -> None:
    anchor = _write_candidate_fixture(tmp_path, "anchor")
    control = _write_candidate_fixture(tmp_path, "control")

    metrics, decision = compare_control_to_anchor(control, anchor)

    assert decision["status"] == "PASS"
    assert metrics["passed"].all()


def test_parity_allows_sub_nanokwh_prediction_noise(tmp_path: Path) -> None:
    anchor = _write_candidate_fixture(tmp_path, "anchor")
    control = _write_candidate_fixture(
        tmp_path, "control", prediction_offset=2e-10
    )

    metrics, decision = compare_control_to_anchor(control, anchor)

    assert decision["status"] == "PASS"
    prediction = metrics.loc[metrics["check"].eq("oof_prediction")].iloc[0]
    assert prediction["max_abs_delta"] > 1e-12
    assert bool(prediction["passed"])


def test_parity_fails_when_one_prediction_moves(tmp_path: Path) -> None:
    anchor = _write_candidate_fixture(tmp_path, "anchor")
    control = _write_candidate_fixture(
        tmp_path, "control", prediction_offset=1e-6
    )

    metrics, decision = compare_control_to_anchor(control, anchor)

    assert decision["status"] == "FAIL"
    prediction = metrics.loc[metrics["check"].eq("oof_prediction")].iloc[0]
    assert prediction["max_abs_delta"] > 1e-12
    assert not bool(prediction["passed"])


def test_parity_fails_when_feature_schema_changes(tmp_path: Path) -> None:
    anchor = _write_candidate_fixture(tmp_path, "anchor")
    control = _write_candidate_fixture(
        tmp_path, "control", schema_suffix="_changed"
    )

    metrics, decision = compare_control_to_anchor(control, anchor)

    assert decision["status"] == "FAIL"
    schemas = metrics.loc[metrics["check"].str.startswith("feature_schema")]
    assert not schemas["passed"].all()


def test_phase2_catalog_excludes_blocked_station_mos() -> None:
    root = Path(__file__).resolve().parents[1]

    candidates = load_phase2_catalog(
        root / "configs/gbdt_v6_phase2_execution_catalog.json",
        root / "reports/analysis_runs/gbdt_v6_external_source_audit.csv",
    )

    assert len(candidates) == 10
    assert not any(
        candidate.block_id == "station_mos_compact"
        for candidate in candidates
    )
    assert {
        candidate.batch for candidate in candidates
    } == {"weather_ensemble", "station_terrain", "ecmwf"}


def test_phase2_catalog_rejects_self_hash_change(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    payload = json.loads(
        (root / "configs/gbdt_v6_phase2_execution_catalog.json").read_text()
    )
    payload["candidates"][0]["run_id"] = "tampered"
    catalog = tmp_path / "catalog.json"
    catalog.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="SHA256"):
        load_phase2_catalog(
            catalog,
            root / "reports/analysis_runs/gbdt_v6_external_source_audit.csv",
        )


def test_target_scoped_submission_preserves_atomic_anchor_columns() -> None:
    sample = pd.DataFrame(
        {
            "forecast_id": [1, 2],
            "forecast_kst_dtm": ["2025-01-01 00:00", "2025-01-01 01:00"],
            "kpx_group_1": [0.0, 0.0],
            "kpx_group_2": [0.0, 0.0],
            "kpx_group_3": [0.0, 0.0],
        }
    )
    anchor = sample.copy()
    anchor["kpx_group_1"] = [10.0, 11.0]
    anchor["kpx_group_2"] = [20.0, 21.0]
    anchor["kpx_group_3"] = [30.0, 31.0]

    result = compose_target_scoped_submission(
        sample,
        anchor,
        "kpx_group_3",
        pd.Series([40.0, 41.0]),
    )

    pd.testing.assert_series_equal(
        result["kpx_group_1"], anchor["kpx_group_1"]
    )
    pd.testing.assert_series_equal(
        result["kpx_group_2"], anchor["kpx_group_2"]
    )
    assert result["kpx_group_3"].tolist() == [40.0, 41.0]


def test_persisted_target_scoped_submission_preserves_anchor_text(
    tmp_path: Path,
) -> None:
    anchor_path = tmp_path / "anchor.csv"
    anchor_path.write_text(
        "forecast_id,forecast_kst_dtm,kpx_group_1,kpx_group_2,kpx_group_3\n"
        "forecast_0001,2025-01-01 01:00:00,16218.464879192597,"
        "13468.158602399295,100.0\n",
        encoding="utf-8-sig",
    )
    anchor = pd.read_csv(anchor_path, encoding="utf-8-sig")
    candidate = anchor.copy()
    candidate["kpx_group_3"] = [123.45678901234567]
    output_path = tmp_path / "candidate.csv"

    write_submission_preserving_anchor_text(
        candidate,
        output_path,
        anchor_path,
        ("kpx_group_3",),
    )

    anchor_text = pd.read_csv(
        anchor_path, dtype=str, keep_default_na=False, encoding="utf-8-sig"
    )
    output_text = pd.read_csv(
        output_path, dtype=str, keep_default_na=False, encoding="utf-8-sig"
    )
    assert output_text.loc[0, "kpx_group_1"] == anchor_text.loc[0, "kpx_group_1"]
    assert output_text.loc[0, "kpx_group_2"] == anchor_text.loc[0, "kpx_group_2"]
    assert output_text.loc[0, "kpx_group_3"] != anchor_text.loc[0, "kpx_group_3"]


def test_matched_training_mask_applies_only_to_fit_rows() -> None:
    labels = pd.DataFrame(
        {
            "forecast_kst_dtm": pd.date_range(
                "2024-01-01", periods=5, freq="h"
            ),
            "kpx_group_3": [1.0, 2.0, float("nan"), 4.0, 5.0],
        }
    )
    fold = SimpleNamespace(
        train_start=pd.Timestamp("2024-01-01 00:00"),
        train_end=pd.Timestamp("2024-01-01 03:00"),
        valid_start=pd.Timestamp("2024-01-01 03:00"),
        valid_end=pd.Timestamp("2024-01-01 05:00"),
    )
    availability = pd.Series([True, False, True, True, False])

    train_mask, valid_mask = phase2_fit_mask(
        labels, fold, "kpx_group_3", availability, "matched"
    )

    assert train_mask.tolist() == [True, False, False, False, False]
    assert valid_mask.tolist() == [False, False, False, True, True]


def test_phase2_candidate_spec_preserves_incumbent_lgb_contract() -> None:
    root = Path(__file__).resolve().parents[1]
    candidate = load_phase2_catalog(
        root / "configs/gbdt_v6_phase2_execution_catalog.json",
        root / "reports/analysis_runs/gbdt_v6_external_source_audit.csv",
    )[0]

    spec = phase2_candidate_spec(candidate)

    assert spec.run_id == candidate.run_id
    assert spec.family == "lightgbm"
    assert spec.objective == "regression_l1"
    assert spec.feature_family == "spatial_full_hardened"
    assert spec.policy.kind == "mixed"
    assert spec.policy.alpha == 2.25
    assert spec.policy.beta == 0.25
    assert spec.max_estimators == 1400
    assert spec.learning_rate == 0.035


def test_ecmwf_candidate_opens_only_frozen_internal_variants() -> None:
    root = Path(__file__).resolve().parents[1]
    candidates = load_phase2_catalog(
        root / "configs/gbdt_v6_phase2_execution_catalog.json",
        root / "reports/analysis_runs/gbdt_v6_external_source_audit.csv",
    )
    ecmwf = next(
        candidate
        for candidate in candidates
        if candidate.run_id == "gbdt_v6_lgb_g3_ecmwf_det"
    )
    weather = candidates[0]

    assert [variant.run_id for variant in phase2_internal_variants(ecmwf)] == [
        "gbdt_v6_lgb_g3_ecmwf_det__matched",
        "gbdt_v6_lgb_g3_ecmwf_det__matched_no_availability_flag",
    ]
    assert phase2_internal_variants(weather) == ()
