from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from evaluate_gbdt_v8_oracle import (
    audit_candidate_inventory,
    audit_native_replay_compatibility,
    canonical_g3_oof,
    persist_phase0_phase1a_evidence,
    run_phase0_phase1a,
    screen_direct_candidates,
    select_f1_survivors,
)
from v8_selective_external_rescue import (
    V8CandidateCatalog,
    load_v8_contract,
)


ROOT = Path(__file__).resolve().parents[1]
CONTRACT = load_v8_contract(ROOT / "configs" / "gbdt_v8_hard_row_contract.json")


def _oof_frame(
    *,
    predictions: tuple[float, ...] = (8_000.0, 7_000.0, 6_000.0),
    actuals: tuple[float, ...] = (5_000.0, 5_000.0, 5_000.0),
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "target": ["kpx_group_3"] * 3,
            "fold_id": ["G3-F1", "G3-F2", "G3-F3"],
            "forecast_kst_dtm": pd.to_datetime(
                ["2023-07-01 00:00:00", "2024-01-01 00:00:00", "2024-07-01 00:00:00"]
            ),
            "actual": actuals,
            "prediction": predictions,
        }
    )


def test_canonical_g3_oof_has_exact_keys_and_clips_predictions() -> None:
    frame = _oof_frame(predictions=(-1.0, 7_000.0, 25_000.0)).sample(
        frac=1.0, random_state=7
    )

    result = canonical_g3_oof(frame, "candidate")

    assert tuple(result.columns[:3]) == (
        "target",
        "fold_id",
        "forecast_kst_dtm",
    )
    assert result["prediction"].tolist() == [0.0, 7_000.0, 21_000.0]
    assert result["prediction_raw"].tolist() == [-1.0, 7_000.0, 25_000.0]
    assert result["was_clipped"].tolist() == [True, False, True]


def test_canonical_g3_oof_rejects_duplicate_timestamps() -> None:
    frame = _oof_frame()
    frame.loc[1, "forecast_kst_dtm"] = frame.loc[0, "forecast_kst_dtm"]

    with pytest.raises(ValueError, match="timestamp.*unique"):
        canonical_g3_oof(frame, "duplicate")


def test_canonical_g3_oof_preserves_actual_above_nominal_capacity() -> None:
    frame = _oof_frame()
    frame.loc[0, "actual"] = 21_130.674

    result = canonical_g3_oof(frame, "historical G3")

    assert result.loc[result["fold_id"].eq("G3-F1"), "actual"].item() == 21_130.674


def test_screen_direct_candidates_requires_exact_oof_keys() -> None:
    candidate = _oof_frame(predictions=(6_000.0, 6_000.0, 6_000.0))
    candidate.loc[2, "forecast_kst_dtm"] += pd.Timedelta(hours=1)

    with pytest.raises(ValueError, match="OOF keys.*exactly match"):
        screen_direct_candidates(_oof_frame(), {"gefs_mean": candidate}, CONTRACT)


def test_exact_oof_keys_ignore_datetime_storage_resolution() -> None:
    anchor = _oof_frame()
    anchor["forecast_kst_dtm"] = anchor["forecast_kst_dtm"].astype("datetime64[us]")
    candidate = _oof_frame(predictions=(6_000.0, 6_000.0, 6_000.0))
    candidate["forecast_kst_dtm"] = candidate["forecast_kst_dtm"].astype(
        "datetime64[ns]"
    )

    metrics, _ = screen_direct_candidates(
        anchor, {"ecmwf_det": candidate}, CONTRACT
    )

    assert metrics["candidate"].tolist() == ["ecmwf_det"]


def test_native_replay_compatibility_accepts_serialization_noise() -> None:
    anchor = _oof_frame()
    replay = _oof_frame(predictions=(8_000.0 + 1e-8, 7_000.0, 6_000.0))

    audit = audit_native_replay_compatibility(anchor, replay)

    assert audit["same_oof_keys"] is True
    assert audit["same_actual"] is True
    assert audit["replay_status"] == "EXACT_REPLAY"
    assert audit["integrity_pass"] is True


def test_native_replay_compatibility_rejects_material_prediction_drift() -> None:
    audit = audit_native_replay_compatibility(
        _oof_frame(),
        _oof_frame(predictions=(10_000.0, 7_000.0, 6_000.0)),
    )

    assert audit["replay_status"] == "REPLAY_FAILED"
    assert audit["integrity_pass"] is False


def test_candidate_inventory_rejects_open_meteo_provenance(tmp_path: Path) -> None:
    artifact = tmp_path / "reports" / "artifacts" / "g3a_lgb_both_gefs_mean"
    artifact.mkdir(parents=True)
    (artifact / "oof_predictions.parquet").write_bytes(b"present")
    (artifact / "candidate_config.json").write_text(
        json.dumps(
            {
                "candidate": {
                    "run_id": "g3a_lgb_both_gefs_mean",
                    "family": "lightgbm",
                    "blocks": ["gefs_mean"],
                    "target": "kpx_group_3",
                }
            }
        ),
        encoding="utf-8",
    )
    pd.DataFrame(
        {
            "run_id": ["g3a_lgb_both_gefs_mean"],
            "target": ["kpx_group_3"],
            "feature": ["forbidden_weather"],
            "block_id": ["gefs_mean"],
            "source_id": ["open_meteo"],
            "source_lineage": ["EXTERNAL|OPEN-METEO"],
        }
    ).to_csv(artifact / "feature_lineage.csv", index=False)
    catalog = V8CandidateCatalog(
        version="test",
        target="kpx_group_3",
        fold_schema="rolling_3fold_v3_frozen",
        direct_blocks=("gefs_mean",),
        max_survivors=2,
        catalog_sha256="test",
    )

    inventory = audit_candidate_inventory(tmp_path, catalog)

    assert inventory.loc[0, "forbidden_source_detected"]
    assert inventory.loc[0, "disposition"] == "REJECTED_FORBIDDEN_SOURCE"
    assert not inventory.loc[0, "audit_pass"]


def test_direct_screen_is_f1_only_and_uses_discovery_provenance() -> None:
    anchor = _oof_frame()
    candidates = {
        "gefs_mean": _oof_frame(predictions=(6_000.0, 12_000.0, 12_000.0)),
        "ecmwf_det": _oof_frame(predictions=(6_500.0, 11_000.0, 11_000.0)),
    }

    metrics, labels = screen_direct_candidates(anchor, candidates, CONTRACT)

    assert set(metrics["fold_id"]) == {"G3-F1"}
    assert set(labels["fold_id"]) == {"G3-F1"}
    assert set(labels["help_label_source"]) == {"direct_external_forecast"}
    assert not labels["detector_target_eligible"].any()
    assert {
        "improved_any_rate",
        "material_gain_rows",
        "material_harm_rows",
        "error_gain_p10",
        "error_gain_median",
        "error_gain_mean",
        "actual_weighted_error_gain",
        "oracle_portfolio_equivalent_gain",
    }.issubset(metrics.columns)


def test_changing_f2_f3_labels_cannot_change_phase1a_outputs() -> None:
    anchor = _oof_frame()
    candidates = {
        "gefs_mean": _oof_frame(predictions=(6_000.0, 12_000.0, 12_000.0)),
        "ecmwf_det": _oof_frame(predictions=(6_500.0, 11_000.0, 11_000.0)),
    }
    expected_metrics, expected_labels = screen_direct_candidates(
        anchor, candidates, CONTRACT
    )

    changed_anchor = anchor.copy()
    changed_anchor.loc[changed_anchor["fold_id"].ne("G3-F1"), "actual"] = [1.0, 20_000.0]
    changed_candidates = {name: frame.copy() for name, frame in candidates.items()}
    for frame in changed_candidates.values():
        frame.loc[frame["fold_id"].ne("G3-F1"), "actual"] = [1.0, 20_000.0]
        frame.loc[frame["fold_id"].ne("G3-F1"), "prediction"] = [21_000.0, 0.0]

    actual_metrics, actual_labels = screen_direct_candidates(
        changed_anchor, changed_candidates, CONTRACT
    )

    pd.testing.assert_frame_equal(actual_metrics, expected_metrics)
    pd.testing.assert_frame_equal(actual_labels, expected_labels)


def _selection_metrics() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "candidate": "gefs_mean",
                "fold_id": "G3-F1",
                "help_positive_rows": 140,
                "help_positive_days": 30,
                "oracle_portfolio_equivalent_gain": 0.0005,
                "actual_weighted_error_gain": 0.02,
            },
            {
                "candidate": "ecmwf_det",
                "fold_id": "G3-F1",
                "help_positive_rows": 120,
                "help_positive_days": 25,
                "oracle_portfolio_equivalent_gain": 0.0004,
                "actual_weighted_error_gain": 0.03,
            },
            {
                "candidate": "kma_safe",
                "fold_id": "G3-F1",
                "help_positive_rows": 110,
                "help_positive_days": 22,
                "oracle_portfolio_equivalent_gain": 0.00035,
                "actual_weighted_error_gain": 0.01,
            },
            {
                "candidate": "late_fold_only",
                "fold_id": "G3-F2",
                "help_positive_rows": 10_000,
                "help_positive_days": 1_000,
                "oracle_portfolio_equivalent_gain": 0.5,
                "actual_weighted_error_gain": 0.5,
            },
        ]
    )


def test_select_f1_survivors_ignores_f2_f3_and_caps_at_two() -> None:
    metrics = _selection_metrics()
    expected = select_f1_survivors(metrics, CONTRACT)
    mutated = metrics.copy()
    mutated.loc[mutated["fold_id"].ne("G3-F1"), "help_positive_rows"] = 0
    mutated.loc[
        mutated["fold_id"].ne("G3-F1"), "oracle_portfolio_equivalent_gain"
    ] = -10.0

    actual = select_f1_survivors(mutated, CONTRACT)

    assert actual == expected
    assert actual["status"] == "PROMOTE_F1_SURVIVORS"
    assert actual["promote_to_phase_1b"] is True
    assert actual["survivors"] == ["gefs_mean", "ecmwf_det"]


def test_high_value_but_fewer_than_100_positives_is_not_promoted() -> None:
    metrics = pd.DataFrame(
        [
            {
                "candidate": "ecmwf_det",
                "fold_id": "G3-F1",
                "help_positive_rows": 99,
                "help_positive_days": 30,
                "oracle_portfolio_equivalent_gain": 0.0003,
                "actual_weighted_error_gain": 0.02,
            }
        ]
    )

    result = select_f1_survivors(metrics, CONTRACT)

    assert result["status"] == "INSUFFICIENT_FREQUENCY_HIGH_VALUE"
    assert result["promote_to_phase_1b"] is False
    assert result["survivors"] == []


def test_persist_evidence_writes_exact_phase0_phase1a_outputs(tmp_path: Path) -> None:
    metrics, labels = screen_direct_candidates(
        _oof_frame(),
        {"gefs_mean": _oof_frame(predictions=(6_000.0, 12_000.0, 12_000.0))},
        CONTRACT,
    )
    inventory = pd.DataFrame(
        [
            {
                "candidate": "gefs_mean",
                "audit_pass": True,
                "disposition": "ACCEPTED_PHASE_1A_INPUT",
            }
        ]
    )
    analysis = tmp_path / "reports" / "analysis_runs"
    analysis.mkdir(parents=True)
    (analysis / "gbdt_v8_integrity_audit.json").write_text(
        "stale report from a prior task", encoding="utf-8"
    )

    paths = persist_phase0_phase1a_evidence(
        tmp_path,
        integrity={"version": "gbdt_v8_integrity_audit_v1", "phase0_status": "PASS"},
        inventory=inventory,
        metrics=metrics,
        labels=labels,
    )

    assert set(paths) == {
        "integrity",
        "inventory",
        "metrics",
        "migration",
        "labels",
    }
    assert json.loads(paths["integrity"].read_text(encoding="utf-8"))[
        "phase0_status"
    ] == "PASS"
    stored_labels = pd.read_parquet(paths["labels"])
    assert set(stored_labels["help_label_source"]) == {
        "direct_external_forecast"
    }
    assert not stored_labels["detector_target_eligible"].any()
    migration = pd.read_csv(paths["migration"])
    assert {
        "candidate",
        "fold_id",
        "anchor_ficr_unit_price",
        "direct_external_ficr_unit_price",
        "row_count",
        "actual_weighted_ficr_gain_mass",
    }.issubset(migration.columns)


def test_run_phase0_phase1a_uses_existing_artifacts_without_training(
    tmp_path: Path,
) -> None:
    configs = tmp_path / "configs"
    configs.mkdir()
    for filename in (
        "gbdt_v8_hard_row_contract.json",
        "gbdt_v8_external_candidate_catalog.json",
    ):
        (configs / filename).write_text(
            (ROOT / "configs" / filename).read_text(encoding="utf-8"),
            encoding="utf-8",
        )
    anchor_path = (
        tmp_path
        / "open"
        / "lgb_spatial_l1_mixed_a225_b025_v3_models"
        / "oof_predictions.csv"
    )
    anchor_path.parent.mkdir(parents=True)
    _oof_frame().to_csv(anchor_path, index=False)
    artifact_root = tmp_path / "reports" / "artifacts"
    native_root = artifact_root / "g3a_lgb_native_replay"
    native_root.mkdir(parents=True)
    _oof_frame().to_parquet(native_root / "oof_predictions.parquet", index=False)
    upstream_analysis = tmp_path / "reports" / "analysis_runs"
    upstream_analysis.mkdir(parents=True)
    pd.DataFrame(
        [
            {
                "run_id": "g3a_lgb_native_replay",
                "replay_state": "COMPATIBILITY_REPLAY",
                "same_oof_keys": True,
            }
        ]
    ).to_csv(
        upstream_analysis / "gbdt_g3_version_a_replay_metrics.csv", index=False
    )
    run_specs = {
        "gefs_mean": ("g3a_lgb_both_gefs_mean", ["gefs_mean"]),
        "gefs_spread": ("g3a_lgb_both_gefs_spread", ["gefs_spread"]),
        "kma_safe": ("g3a_lgb_both_kma_safe", ["kma_safe"]),
        "ecmwf_det": ("g3a_lgb_both_ecmwf_det", ["ecmwf_det_g3"]),
        "ecmwf_enfo": ("g3a_lgb_both_ecmwf_enfo", ["ecmwf_enfo_g3"]),
        "ecmwf_det_enfo": (
            "g3a_lgb_both_ecmwf_det_enfo",
            ["ecmwf_det_g3", "ecmwf_enfo_g3"],
        ),
    }
    for _, (run_id, blocks) in run_specs.items():
        artifact = artifact_root / run_id
        artifact.mkdir(parents=True)
        _oof_frame(predictions=(6_000.0, 12_000.0, 12_000.0)).to_parquet(
            artifact / "oof_predictions.parquet", index=False
        )
        (artifact / "candidate_config.json").write_text(
            json.dumps(
                {
                    "candidate": {
                        "run_id": run_id,
                        "family": "lightgbm",
                        "blocks": blocks,
                        "target": "kpx_group_3",
                    }
                }
            ),
            encoding="utf-8",
        )
        pd.DataFrame(
            {
                "run_id": [run_id] * len(blocks),
                "target": ["kpx_group_3"] * len(blocks),
                "feature": [f"{block}_feature" for block in blocks],
                "block_id": blocks,
                "source_id": blocks,
                "source_lineage": [f"EXTERNAL:{block}" for block in blocks],
            }
        ).to_csv(artifact / "feature_lineage.csv", index=False)

    result = run_phase0_phase1a(tmp_path)

    assert result["phase0_status"] == "PASS"
    assert result["phase1a_executed"] is True
    assert result["selection"]["status"] == "INSUFFICIENT_FREQUENCY_HIGH_VALUE"
    assert set(result["paths"]) == {
        "integrity",
        "inventory",
        "metrics",
        "migration",
        "labels",
    }
    labels = pd.read_parquet(result["paths"]["labels"])
    assert len(labels) == 6
    assert set(labels["fold_id"]) == {"G3-F1"}
    integrity = json.loads(result["paths"]["integrity"].read_text(encoding="utf-8"))
    assert integrity["native_replay"]["prediction_replay_status"] == "EXACT_REPLAY"
    assert integrity["native_replay"]["replay_status"] == "COMPATIBILITY_REPLAY"
