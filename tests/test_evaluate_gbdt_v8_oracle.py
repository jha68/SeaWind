from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from evaluate_gbdt_v8_oracle import (
    _reconcile_upstream_replay_evidence,
    _write_phase0_failure,
    audit_candidate_inventory,
    audit_native_replay_compatibility,
    canonical_g3_oof,
    evaluate_matched_residual_pairs,
    persist_phase0_phase1a_evidence,
    run_phase1b_matched_residual_evaluation,
    run_phase0_phase1a,
    screen_direct_candidates,
    select_phase2_survivors,
    select_f1_survivors,
)
from v8_selective_external_rescue import (
    V8CandidateCatalog,
    load_v8_contract,
    official_metrics_on_aligned_rows,
)


ROOT = Path(__file__).resolve().parents[1]
CONTRACT = load_v8_contract(ROOT / "configs" / "gbdt_v8_hard_row_contract.json")


def _matched_frame(
    *,
    run_id: str,
    f2_predictions: tuple[float, ...],
    f3_predictions: tuple[float, ...],
) -> pd.DataFrame:
    timestamps = pd.to_datetime(
        [
            "2024-01-01 00:00:00",
            "2024-01-01 01:00:00",
            "2024-07-01 00:00:00",
            "2024-07-01 01:00:00",
        ]
    )
    return pd.DataFrame(
        {
            "run_id": run_id,
            "stage": ["F2", "F2", "F3", "F3"],
            "target": ["kpx_group_3"] * 4,
            "fold_id": ["G3-F2", "G3-F2", "G3-F3", "G3-F3"],
            "forecast_kst_dtm": timestamps,
            "actual": [10_000.0, 5_000.0, 12_000.0, 4_000.0],
            "anchor_prediction": [12_100.0, 7_100.0, 14_100.0, 6_100.0],
            "prediction": [*f2_predictions, *f3_predictions],
        }
    )


def _matched_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    base = _matched_frame(
        run_id="v8_g3_residual_base_only_seed42",
        f2_predictions=(11_900.0, 7_000.0),
        f3_predictions=(13_900.0, 6_000.0),
    )
    external = _matched_frame(
        run_id="v8_g3_residual_ext_ecmwf_det_seed42",
        f2_predictions=(11_500.0, 5_900.0),
        f3_predictions=(13_700.0, 5_700.0),
    )
    anchor = base.loc[
        :, ["target", "fold_id", "forecast_kst_dtm", "actual", "anchor_prediction"]
    ].rename(columns={"anchor_prediction": "prediction"})
    return anchor, base, external


def _phase2_metric_row(
    candidate: str,
    *,
    score_delta: float,
    weighted_gain: float,
    migration: float,
    help_mass: float,
    harm_mass: float,
) -> dict[str, object]:
    return {
        "candidate": candidate,
        "stage": "F2",
        "stage_role": "selection",
        "external_minus_base_official_score_delta": score_delta,
        "actual_weighted_error_gain": weighted_gain,
        "incremental_ficr_migration_net_value": migration,
        "material_help_actual_mass": help_mass,
        "material_harm_actual_mass": harm_mass,
    }


def test_matched_residual_evaluation_builds_deployment_labels_only() -> None:
    anchor, base, external = _matched_inputs()

    labels, metrics = evaluate_matched_residual_pairs(
        anchor, base, external, CONTRACT
    )

    assert set(labels["stage"]) == {"F2", "F3"}
    assert set(labels["stage_role"]) == {"selection", "held_out"}
    assert set(labels["help_label_source"]) == {"matched_external_residual"}
    assert labels["detector_target_eligible"].all()
    assert not any(
        column.startswith("discovery_") or "direct_external" in column
        for column in labels.columns
    )
    assert set(metrics["stage"]) == {"F2", "F3", "F2_F3_DESCRIPTIVE"}
    assert metrics.set_index("stage").loc["F2", "stage_role"] == "selection"
    assert metrics.set_index("stage").loc["F3", "stage_role"] == "held_out"
    assert (
        metrics.set_index("stage").loc["F2_F3_DESCRIPTIVE", "stage_role"]
        == "descriptive_only"
    )


def test_matched_residual_evaluation_accepts_csv_parquet_roundtrip_noise() -> None:
    anchor, base, external = _matched_inputs()
    anchor["prediction"] += 2e-12

    labels, _ = evaluate_matched_residual_pairs(anchor, base, external, CONTRACT)

    assert len(labels) == 4


def test_matched_residual_labels_separate_ficr_any_from_nmae_material() -> None:
    anchor, base, external = _matched_inputs()
    # On the first F2 row, 8.2% -> 7.9% relative to actual/capacity changes
    # FiCR class but improves nMAE by only 0.3 percentage point.
    base.loc[0, "prediction"] = base.loc[0, "actual"] + 0.082 * 21_000.0
    external.loc[0, "prediction"] = external.loc[0, "actual"] + 0.079 * 21_000.0

    labels, _ = evaluate_matched_residual_pairs(anchor, base, external, CONTRACT)
    row = labels.loc[
        labels["forecast_kst_dtm"].eq(pd.Timestamp("2024-01-01 00:00:00"))
    ].iloc[0]

    assert bool(row["incremental_external_help_vs_base_only_ficr_any"])
    assert not bool(
        row["incremental_external_help_vs_base_only_nmae_material"]
    )
    assert row["incremental_ficr_gain_mass"] == pytest.approx(row["actual"] * 3.0)


def test_non_official_rows_are_not_hard_or_detector_positive() -> None:
    anchor, base, external = _matched_inputs()
    for frame in (anchor, base, external):
        frame.loc[1, "actual"] = 1_000.0
    anchor.loc[1, "prediction"] = 4_000.0
    base.loc[1, "anchor_prediction"] = 4_000.0
    external.loc[1, "anchor_prediction"] = 4_000.0
    base.loc[1, "prediction"] = 4_000.0
    external.loc[1, "prediction"] = 1_000.0

    labels, _ = evaluate_matched_residual_pairs(anchor, base, external, CONTRACT)
    row = labels.loc[
        labels["forecast_kst_dtm"].eq(pd.Timestamp("2024-01-01 01:00:00"))
    ].iloc[0]

    assert not bool(row["official"])
    assert not bool(row["hard_primary"])
    assert not bool(row["incremental_external_help_vs_base_only_ficr_any"])


def test_pooled_metric_is_recomputed_from_rows_not_fold_delta_average() -> None:
    anchor, base, external = _matched_inputs()

    labels, metrics = evaluate_matched_residual_pairs(
        anchor, base, external, CONTRACT
    )

    pooled = metrics.set_index("stage").loc["F2_F3_DESCRIPTIVE"]
    expected_base = official_metrics_on_aligned_rows(
        labels, "base_only_residual_prediction"
    )
    expected_external = official_metrics_on_aligned_rows(
        labels, "external_residual_prediction"
    )
    assert pooled["external_minus_base_official_score_delta"] == pytest.approx(
        expected_external["official_score"] - expected_base["official_score"]
    )
    fold_mean = metrics.loc[
        metrics["stage"].isin(["F2", "F3"]),
        "external_minus_base_official_score_delta",
    ].mean()
    assert pooled["external_minus_base_official_score_delta"] != pytest.approx(
        fold_mean
    )


def test_matched_evaluation_rejects_direct_discovery_columns() -> None:
    anchor, base, external = _matched_inputs()
    external["discovery_help_vs_anchor_ficr_any"] = True

    with pytest.raises(ValueError, match="direct discovery"):
        evaluate_matched_residual_pairs(anchor, base, external, CONTRACT)


def test_phase2_selection_uses_f2_only_and_is_f3_mutation_invariant() -> None:
    f2 = pd.DataFrame(
        [
            _phase2_metric_row(
                "ecmwf_det",
                score_delta=0.006,
                weighted_gain=0.01,
                migration=30_000.0,
                help_mass=100_000.0,
                harm_mass=20_000.0,
            ),
            _phase2_metric_row(
                "ecmwf_det_enfo",
                score_delta=0.004,
                weighted_gain=0.008,
                migration=20_000.0,
                help_mass=80_000.0,
                harm_mass=25_000.0,
            ),
        ]
    )
    f3_a = f2.assign(stage="F3", stage_role="held_out")
    f3_b = f3_a.copy()
    f3_b["external_minus_base_official_score_delta"] = [-0.9, 0.9]
    f3_b["incremental_ficr_migration_net_value"] = [-1e9, 1e9]

    first = select_phase2_survivors(f3_a, f2, CONTRACT)
    mutated = select_phase2_survivors(f3_b, f2, CONTRACT)

    assert first == mutated
    assert first["selected_for_f3"] == "ecmwf_det"
    assert first["exploratory_next_lineage"] == "ecmwf_det_enfo"
    assert first["selection_stage"] == "F2"
    assert len(first["selection_sha256"]) == 64


def test_phase2_opening_requires_all_four_frozen_gates() -> None:
    cases = {
        "negative_score": dict(score_delta=-1e-6, weighted_gain=0.01, migration=1.0, help_mass=2.0, harm_mass=1.0),
        "nonpositive_weighted_gain": dict(score_delta=0.01, weighted_gain=0.0, migration=1.0, help_mass=2.0, harm_mass=1.0),
        "nonpositive_migration": dict(score_delta=0.01, weighted_gain=0.01, migration=0.0, help_mass=2.0, harm_mass=1.0),
        "help_mass_not_favored": dict(score_delta=0.01, weighted_gain=0.01, migration=1.0, help_mass=1.0, harm_mass=1.0),
    }
    for candidate, values in cases.items():
        f2 = pd.DataFrame([_phase2_metric_row(candidate, **values)])
        result = select_phase2_survivors(pd.DataFrame(), f2, CONTRACT)
        assert result["status"] == "PHASE2_CLOSED_NO_ELIGIBLE_SURVIVOR"
        assert result["selected_for_f3"] is None


def test_real_phase1b_persistence_writes_only_small_canonical_outputs(
    tmp_path: Path,
) -> None:
    anchor, base, external = _matched_inputs()
    artifact_root = tmp_path / "reports" / "artifacts"
    base_dir = artifact_root / "v8_g3_residual_base_only_seed42"
    ext_dir = artifact_root / "v8_g3_residual_ext_ecmwf_det_seed42"
    base_dir.mkdir(parents=True)
    ext_dir.mkdir(parents=True)
    base.to_parquet(base_dir / "oof_predictions.parquet", index=False)
    external.to_parquet(ext_dir / "oof_predictions.parquet", index=False)
    analysis = tmp_path / "reports" / "analysis_runs"
    analysis.mkdir(parents=True)
    anchor.to_parquet(analysis / "test_anchor.parquet", index=False)
    configs = tmp_path / "configs"
    configs.mkdir()
    (configs / "gbdt_v8_hard_row_contract.json").write_bytes(
        (ROOT / "configs" / "gbdt_v8_hard_row_contract.json").read_bytes()
    )

    result = run_phase1b_matched_residual_evaluation(
        tmp_path,
        anchor_path=analysis / "test_anchor.parquet",
        external_run_ids=("v8_g3_residual_ext_ecmwf_det_seed42",),
    )

    assert result["selection"]["selection_stage"] == "F2"
    assert (analysis / "gbdt_v8_incremental_residual_help_labels.parquet").is_file()
    assert (analysis / "gbdt_v8_paired_residual_metrics.csv").is_file()
    assert (tmp_path / "configs" / "gbdt_v8_phase2_survivors.json").is_file()
    assert (analysis / "gbdt_v8_phase1b_status.json").is_file()
    forbidden = list(tmp_path.rglob("*FINAL*")) + list(tmp_path.rglob("*_submit.csv"))
    assert forbidden == []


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


def _exact_prediction_replay_audit() -> dict[str, object]:
    return {
        "same_oof_keys": True,
        "same_actual": True,
        "prediction_correlation": 1.0,
        "mean_abs_prediction_delta_kwh": 0.0,
        "p99_abs_prediction_delta_kwh": 0.0,
        "max_abs_prediction_delta_kwh": 0.0,
        "official_score_abs_delta": 0.0,
        "volume_shift_abs": 0.0,
        "replay_status": "EXACT_REPLAY",
        "integrity_pass": True,
    }


def test_missing_upstream_replay_evidence_fails_phase0_reconciliation(
    tmp_path: Path,
) -> None:
    audit = _reconcile_upstream_replay_evidence(
        tmp_path, _exact_prediction_replay_audit()
    )

    assert audit["prediction_replay_status"] == "EXACT_REPLAY"
    assert audit["upstream_replay_status"] == "MISSING_UPSTREAM_REPLAY_EVIDENCE"
    assert audit["replay_status"] == "REPLAY_FAILED"
    assert audit["integrity_pass"] is False


def test_missing_required_upstream_columns_fail_phase0_reconciliation(
    tmp_path: Path,
) -> None:
    analysis = tmp_path / "reports" / "analysis_runs"
    analysis.mkdir(parents=True)
    pd.DataFrame(
        [
            {
                "run_id": "g3a_lgb_native_replay",
                "replay_state": "COMPATIBILITY_REPLAY",
            }
        ]
    ).to_csv(analysis / "gbdt_g3_version_a_replay_metrics.csv", index=False)

    audit = _reconcile_upstream_replay_evidence(
        tmp_path, _exact_prediction_replay_audit()
    )

    assert audit["upstream_replay_status"] == "INVALID_UPSTREAM_EVIDENCE"
    assert "same_oof_keys" in audit["missing_upstream_columns"]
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


def _inventory_catalog() -> V8CandidateCatalog:
    return V8CandidateCatalog(
        version="test",
        target="kpx_group_3",
        fold_schema="rolling_3fold_v3_frozen",
        direct_blocks=("gefs_mean",),
        max_survivors=2,
        catalog_sha256="test",
    )


def _write_inventory_candidate(
    root: Path,
    *,
    source_id: str = "gefs",
    extra_column: str | None = None,
    drop_column: str | None = None,
) -> None:
    artifact = root / "reports" / "artifacts" / "g3a_lgb_both_gefs_mean"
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
    lineage = pd.DataFrame(
        {
            "run_id": ["g3a_lgb_both_gefs_mean"],
            "target": ["kpx_group_3"],
            "feature": ["gefs_feature"],
            "block_id": ["gefs_mean"],
            "source_id": [source_id],
            "independence_family": ["NOAA_GFS_FAMILY"],
            "source_lineage": ["EXTERNAL|EXTERNAL:gefs"],
            "dtype": ["float64"],
        }
    )
    if extra_column is not None:
        lineage[extra_column] = 0
    if drop_column is not None:
        lineage = lineage.drop(columns=drop_column)
    lineage.to_csv(artifact / "feature_lineage.csv", index=False)


@pytest.mark.parametrize(
    "variant", ["openmeteo", "open.meteo", "open_meteo", "open-meteo"]
)
def test_candidate_inventory_rejects_normalized_openmeteo_values(
    tmp_path: Path, variant: str
) -> None:
    _write_inventory_candidate(tmp_path, source_id=variant)

    inventory = audit_candidate_inventory(tmp_path, _inventory_catalog())

    assert inventory.loc[0, "disposition"] == "REJECTED_FORBIDDEN_SOURCE"
    assert not inventory.loc[0, "audit_pass"]


@pytest.mark.parametrize(
    "variant", ["openmeteo", "open.meteo", "open_meteo", "open-meteo"]
)
def test_candidate_inventory_rejects_normalized_openmeteo_column_names(
    tmp_path: Path, variant: str
) -> None:
    _write_inventory_candidate(tmp_path, extra_column=f"{variant}_available")

    inventory = audit_candidate_inventory(tmp_path, _inventory_catalog())

    assert inventory.loc[0, "disposition"] == "REJECTED_FORBIDDEN_SOURCE"
    assert not inventory.loc[0, "audit_pass"]


def test_candidate_inventory_requires_complete_provenance_schema(
    tmp_path: Path,
) -> None:
    _write_inventory_candidate(tmp_path, drop_column="source_lineage")

    inventory = audit_candidate_inventory(tmp_path, _inventory_catalog())

    assert inventory.loc[0, "disposition"] == "REJECTED_PROVENANCE_SCHEMA"
    assert "source_lineage" in inventory.loc[0, "missing_provenance_columns"]
    assert not inventory.loc[0, "audit_pass"]


def test_phase0_failure_removes_all_stale_phase1a_outputs(tmp_path: Path) -> None:
    analysis = tmp_path / "reports" / "analysis_runs"
    analysis.mkdir(parents=True)
    stale_names = (
        "gbdt_v8_hard_row_oracle_metrics.csv",
        "gbdt_v8_hard_row_oracle_migration.csv",
        "gbdt_v8_discovery_help_labels.parquet",
    )
    for name in stale_names:
        (analysis / name).write_bytes(b"stale-success-evidence")

    paths = _write_phase0_failure(
        tmp_path,
        {"version": "gbdt_v8_integrity_audit_v1", "phase0_status": "FAIL"},
        pd.DataFrame([{"candidate": "gefs_mean", "audit_pass": False}]),
    )

    assert set(paths) == {"integrity", "inventory"}
    assert all(not (analysis / name).exists() for name in stale_names)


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


def test_below_official_row_is_not_hard_or_discovery_positive() -> None:
    anchor = _oof_frame(
        predictions=(3_000.0, 7_000.0, 6_000.0),
        actuals=(1_000.0, 5_000.0, 5_000.0),
    )
    candidate = _oof_frame(
        predictions=(1_000.0, 7_000.0, 6_000.0),
        actuals=(1_000.0, 5_000.0, 5_000.0),
    )

    metrics, labels = screen_direct_candidates(
        anchor, {"gefs_mean": candidate}, CONTRACT
    )

    row = labels.iloc[0]
    assert row["anchor_error_rate"] > CONTRACT.ficr_boundaries["partial"]
    assert not bool(row["hard_primary"])
    assert not bool(row["discovery_help_vs_anchor_ficr_any"])
    assert not bool(row["discovery_help_vs_anchor_nmae_material"])
    assert not bool(row["discovery_help_vs_anchor_strong"])
    assert not bool(row["oracle_use_external"])
    assert metrics.loc[0, "hard_rows"] == 0
    assert metrics.loc[0, "help_positive_rows"] == 0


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
    metrics = pd.DataFrame(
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
    metrics["error_gain_mean"] = 0.01
    metrics["actual_weighted_ficr_gain"] = 0.01
    metrics["material_gain_rate"] = 0.60
    metrics["material_harm_rate"] = 0.30
    return metrics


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
                "error_gain_mean": 0.01,
                "actual_weighted_ficr_gain": 0.01,
                "material_gain_rate": 0.60,
                "material_harm_rate": 0.30,
            }
        ]
    )

    result = select_f1_survivors(metrics, CONTRACT)

    assert result["status"] == "INSUFFICIENT_FREQUENCY_HIGH_VALUE"
    assert result["promote_to_phase_1b"] is False
    assert result["survivors"] == []


def test_positive_frequency_and_oracle_do_not_override_nonpositive_mean_gain() -> None:
    metrics = _selection_metrics().iloc[[0]].copy()
    metrics["error_gain_mean"] = 0.0

    result = select_f1_survivors(metrics, CONTRACT)

    assert result["status"] == "FAILED_OPENING_GATES_HIGH_VALUE"
    assert result["promote_to_phase_1b"] is False
    assert result["survivors"] == []


def test_positive_frequency_and_oracle_do_not_override_nonpositive_ficr_net() -> None:
    metrics = _selection_metrics().iloc[[0]].copy()
    metrics["actual_weighted_ficr_gain"] = 0.0

    result = select_f1_survivors(metrics, CONTRACT)

    assert result["status"] == "FAILED_OPENING_GATES_HIGH_VALUE"
    assert result["promote_to_phase_1b"] is False
    assert result["survivors"] == []


def test_positive_frequency_and_oracle_require_material_improvement_dominance() -> None:
    metrics = _selection_metrics().iloc[[0]].copy()
    metrics["material_gain_rate"] = metrics["material_harm_rate"]

    result = select_f1_survivors(metrics, CONTRACT)

    assert result["status"] == "FAILED_OPENING_GATES_HIGH_VALUE"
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
                "same_clipping_count": True,
                "same_feature_schema_hash": True,
                "same_training_row_fingerprint": True,
                "prediction_correlation": 1.0,
                "mean_abs_prediction_delta_kwh": 0.0,
                "p99_abs_prediction_delta_kwh": 0.0,
                "max_abs_prediction_delta_kwh": 0.0,
                "official_score_abs_delta": 0.0,
                "volume_shift_abs": 0.0,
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
                    "independence_family": ["TEST_EXTERNAL"] * len(blocks),
                    "source_lineage": [f"EXTERNAL:{block}" for block in blocks],
                    "dtype": ["float64"] * len(blocks),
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
