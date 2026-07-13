from __future__ import annotations

import json
from dataclasses import FrozenInstanceError, replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from analyze_gbdt_oof_v3 import (
    FROZEN_FOLD_SCHEMA_FINGERPRINT,
    FROZEN_OOF_KEY_FINGERPRINT,
    FROZEN_OOF_ROWS,
    CandidateArtifact,
    candidate_fold_scores,
    candidate_registry,
    load_aligned_oof,
    robust_score,
)
from validation_gbdt_v3 import FOLD_SCHEMA_VERSION, oof_key_fingerprint


EXPECTED_REGISTRY = [
    ("cat_group3_target_composed_v3", "catboost", "base"),
    ("xgb_group3_target_composed_v3", "xgboost", "base"),
    ("lgb_group3_target_composed_v3", "lightgbm", "base"),
    ("lgb_spatial_l1_mixed_a225_b025_v3", "lightgbm", "base"),
    ("lgb_highwind_l1_v2", "lightgbm", "diagnostic"),
    ("lgb_disagreement_l1_v2", "lightgbm", "diagnostic"),
    ("xgb_highwind_abs_v2", "xgboost", "diagnostic"),
    ("xgb_disagreement_abs_v2", "xgboost", "diagnostic"),
]


def frozen_oof() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "target": [
                "kpx_group_3",
                "kpx_group_1",
                "kpx_group_2",
                "kpx_group_1",
                "kpx_group_3",
                "kpx_group_2",
            ],
            "fold_id": ["G3-F1", "G12-F1", "G12-F1", "G12-F1", "G3-F1", "G12-F1"],
            "forecast_kst_dtm": [
                "2023-07-01 01:00:00",
                "2023-01-01 01:00:00",
                "2023-01-01 00:00:00",
                "2023-01-01 00:00:00",
                "2023-07-01 00:00:00",
                "2023-01-01 01:00:00",
            ],
            "actual": [3_000.0, 4_000.0, 5_000.0, 3_000.0, 2_500.0, 4_500.0],
            "prediction": [3_100.0, 3_900.0, 5_200.0, 3_200.0, 2_400.0, 4_400.0],
        }
    )


def synthetic_registry(frame: pd.DataFrame) -> tuple[CandidateArtifact, CandidateArtifact]:
    fingerprint = oof_key_fingerprint(frame)
    common = {
        "expected_oof_rows": len(frame),
        "expected_oof_key_fingerprint": fingerprint,
    }
    return (
        CandidateArtifact("z_candidate", "xgboost", "base", **common),
        CandidateArtifact("a_candidate", "lightgbm", "diagnostic", **common),
    )


def write_candidate(
    data_dir: Path,
    artifact: CandidateArtifact,
    frame: pd.DataFrame,
    *,
    config_updates: dict[str, object] | None = None,
) -> None:
    model_dir = data_dir / artifact.model_dir
    model_dir.mkdir(parents=True)
    config: dict[str, object] = {
        "run_id": artifact.candidate,
        "family": artifact.family,
        "fold_schema_version": FOLD_SCHEMA_VERSION,
        "fold_schema_fingerprint": FROZEN_FOLD_SCHEMA_FINGERPRINT,
        "oof_key_fingerprint": artifact.expected_oof_key_fingerprint,
    }
    config.update(config_updates or {})
    (model_dir / artifact.config_file).write_text(json.dumps(config), encoding="utf-8")
    frame.to_csv(model_dir / artifact.oof_file, index=False, encoding="utf-8-sig")


def write_artifacts(
    data_dir: Path,
    frames: tuple[pd.DataFrame, pd.DataFrame] | None = None,
) -> tuple[CandidateArtifact, CandidateArtifact]:
    base = frozen_oof()
    registry = synthetic_registry(base)
    frames = frames or (base, base.assign(prediction=base["prediction"] + 50.0))
    for artifact, frame in zip(registry, frames, strict=True):
        write_candidate(data_dir, artifact, frame)
    return registry


def test_candidate_registry_is_deterministic_and_exactly_frozen() -> None:
    first = candidate_registry()
    second = candidate_registry()

    assert first == second
    assert [(item.candidate, item.family, item.role) for item in first] == EXPECTED_REGISTRY
    assert all(item.expected_oof_rows == FROZEN_OOF_ROWS == 48_265 for item in first)
    assert all(
        item.expected_oof_key_fingerprint
        == FROZEN_OOF_KEY_FINGERPRINT
        == "25382f80b81c835dbfedf4713ce8375014cc9598d4cc74159db2d42c18dce100"
        for item in first
    )
    with pytest.raises(FrozenInstanceError):
        first[0].family = "changed"  # type: ignore[misc]


def test_load_aligned_oof_accepts_exact_frozen_schema_and_registry_order(tmp_path: Path) -> None:
    registry = write_artifacts(tmp_path)

    aligned = load_aligned_oof(registry, tmp_path)

    assert list(aligned) == ["z_candidate", "a_candidate"]
    expected_columns = {
        "candidate",
        "family",
        "target",
        "fold_id",
        "forecast_kst_dtm",
        "prediction",
        "actual",
        "residual",
        "abs_error",
        "error_rate",
        "is_official_eval",
    }
    expected_keys = frozen_oof().loc[:, ["target", "fold_id", "forecast_kst_dtm"]].copy()
    expected_keys["forecast_kst_dtm"] = pd.to_datetime(expected_keys["forecast_kst_dtm"])
    expected_keys = expected_keys.sort_values(["target", "fold_id", "forecast_kst_dtm"]).reset_index(drop=True)
    for artifact in registry:
        frame = aligned[artifact.candidate]
        assert expected_columns.issubset(frame.columns)
        pd.testing.assert_frame_equal(
            frame.loc[:, ["target", "fold_id", "forecast_kst_dtm"]],
            expected_keys,
        )
        assert frame["candidate"].eq(artifact.candidate).all()
        assert frame["family"].eq(artifact.family).all()
        np.testing.assert_allclose(frame["residual"], frame["prediction"] - frame["actual"])
        np.testing.assert_allclose(frame["abs_error"], frame["residual"].abs())
        assert frame["is_official_eval"].all()


@pytest.mark.parametrize("mutation", ["missing", "duplicate"])
def test_load_aligned_oof_rejects_missing_or_duplicate_keys(tmp_path: Path, mutation: str) -> None:
    base = frozen_oof()
    registry = synthetic_registry(base)
    bad = base.iloc[:-1].copy() if mutation == "missing" else pd.concat([base, base.iloc[[0]]], ignore_index=True)
    write_candidate(tmp_path, registry[0], bad)
    write_candidate(tmp_path, registry[1], base)

    match = "OOF key fingerprint mismatch" if mutation == "missing" else "duplicate OOF keys"
    with pytest.raises(ValueError, match=match):
        load_aligned_oof(registry, tmp_path)


def test_load_aligned_oof_rejects_actual_mismatch(tmp_path: Path) -> None:
    base = frozen_oof()
    changed = base.copy()
    changed.loc[0, "actual"] += 1.0
    registry = write_artifacts(tmp_path, (base, changed))

    with pytest.raises(ValueError, match="actual values do not match"):
        load_aligned_oof(registry, tmp_path)


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_load_aligned_oof_rejects_non_finite_predictions(tmp_path: Path, value: float) -> None:
    base = frozen_oof()
    bad = base.copy()
    bad.loc[0, "prediction"] = value
    registry = write_artifacts(tmp_path, (base, bad))

    with pytest.raises(ValueError, match="finite predictions"):
        load_aligned_oof(registry, tmp_path)


@pytest.mark.parametrize(
    ("updates", "message"),
    [
        ({"run_id": "wrong"}, "run identity mismatch"),
        ({"family": "wrong"}, "family identity mismatch"),
        ({"fold_schema_version": "wrong"}, "fold schema version mismatch"),
        ({"fold_schema_fingerprint": "wrong"}, "fold schema fingerprint mismatch"),
        ({"oof_key_fingerprint": "wrong"}, "configured OOF fingerprint mismatch"),
    ],
)
def test_load_aligned_oof_rejects_wrong_fingerprint_or_config_identity(
    tmp_path: Path,
    updates: dict[str, object],
    message: str,
) -> None:
    base = frozen_oof()
    registry = synthetic_registry(base)
    write_candidate(tmp_path, registry[0], base, config_updates=updates)
    write_candidate(tmp_path, registry[1], base)

    with pytest.raises(ValueError, match=message):
        load_aligned_oof(registry, tmp_path)


def test_load_aligned_oof_rejects_non_finite_json_constants(tmp_path: Path) -> None:
    base = frozen_oof()
    registry = synthetic_registry(base)
    write_candidate(tmp_path, registry[0], base)
    config_path = tmp_path / registry[0].model_dir / registry[0].config_file
    config_path.write_text(config_path.read_text(encoding="utf-8")[:-1] + ', "bad": NaN}', encoding="utf-8")
    write_candidate(tmp_path, registry[1], base)

    with pytest.raises(ValueError, match="non-finite JSON constant"):
        load_aligned_oof(registry, tmp_path)


@pytest.mark.parametrize(
    ("target", "prediction", "message"),
    [
        ("kpx_group_1", -0.01, "outside capacity bounds"),
        ("kpx_group_3", 21_000.01, "outside capacity bounds"),
    ],
)
def test_load_aligned_oof_rejects_predictions_outside_capacity(
    tmp_path: Path,
    target: str,
    prediction: float,
    message: str,
) -> None:
    base = frozen_oof()
    bad = base.copy()
    bad.loc[bad["target"].eq(target).idxmax(), "prediction"] = prediction
    registry = write_artifacts(tmp_path, (base, bad))

    with pytest.raises(ValueError, match=message):
        load_aligned_oof(registry, tmp_path)


def test_candidate_fold_scores_use_official_metrics_and_robust_score(tmp_path: Path) -> None:
    registry = write_artifacts(tmp_path)
    aligned = load_aligned_oof(registry, tmp_path)

    scores = candidate_fold_scores(aligned)

    assert list(scores[["candidate", "target", "fold_id"]].itertuples(index=False, name=None)) == [
        (candidate, target, fold_id)
        for candidate in ("a_candidate", "z_candidate")
        for target, fold_id in (
            ("kpx_group_1", "G12-F1"),
            ("kpx_group_2", "G12-F1"),
            ("kpx_group_3", "G3-F1"),
        )
    ]
    assert {
        "rows",
        "official_eval_rows",
        "mae",
        "rmse",
        "normalized_mae",
        "official_nmae",
        "official_one_minus_nmae",
        "official_ficr",
        "official_score",
    }.issubset(scores.columns)
    assert robust_score([0.5, 0.6, 0.7]) == pytest.approx(0.6 - 0.3 * np.std([0.5, 0.6, 0.7]))
    with pytest.raises(ValueError, match="finite fold scores"):
        robust_score([0.5, np.nan])


def test_candidate_artifact_can_select_full_fingerprint_config_field() -> None:
    artifact = CandidateArtifact("candidate", "catboost", "base")

    assert replace(artifact, config_fingerprint_field="full_oof_key_fingerprint").config_fingerprint_field == (
        "full_oof_key_fingerprint"
    )
