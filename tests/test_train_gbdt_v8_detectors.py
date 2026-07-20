from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from train_gbdt_v8_detectors import (
    DetectorSpec,
    EXPECTED_DETECTOR_CATALOG_SHA256,
    assemble_detector_frame,
    availability_dependence_decision,
    binary_detector_metrics,
    build_inference_only_base_feature_bundle,
    detector_calibration_table,
    detector_input_fingerprint,
    detector_evidence_floor,
    detector_selection_decision,
    external_detector_features,
    fit_factorized_gate,
    fit_joint_gate,
    load_detector_catalog,
    load_f2_residual_predictions,
    native_detector_features,
    normalize_detector_targets,
    resolve_detector_evidence,
    read_training_timestamps_only,
    score_detector_operating_points,
    validate_detector_label_frame,
)


ROOT = Path(__file__).resolve().parents[1]
CATALOG_PATH = ROOT / "configs" / "gbdt_v8_detector_catalog.json"


def test_detector_catalog_is_pinned_and_has_only_four_primary_families() -> None:
    catalog = load_detector_catalog(CATALOG_PATH)

    assert catalog.catalog_sha256 == EXPECTED_DETECTOR_CATALOG_SHA256
    assert tuple(catalog.families) == (
        "factorized_logistic",
        "factorized_shallow_lgb",
        "joint_logistic",
        "joint_shallow_lgb",
    )
    assert catalog.predicted_hard_control_state == (
        "NOT_OPENED_UNFROZEN_CONSTRUCTION"
    )
    assert catalog.artifact_run_ceiling == 4


def test_detector_catalog_freezes_chronology_label_and_tie_break() -> None:
    catalog = load_detector_catalog(CATALOG_PATH)

    assert catalog.selection_train == (
        "2024-01-01T00:00:00",
        "2024-05-01T00:00:00",
    )
    assert catalog.selection_valid == (
        "2024-05-01T00:00:00",
        "2024-07-01T00:00:00",
    )
    assert catalog.confirmation == (
        "2024-07-01T00:00:00",
        "2025-01-01T00:00:00",
    )
    assert catalog.primary_target == (
        "incremental_external_help_vs_base_only_ficr_any"
    )
    assert catalog.help_label_source == "matched_external_residual"
    assert catalog.selection_tie_break == (
        "capture_10pct_desc",
        "precision_lift_10pct_desc",
        "pr_auc_lift_desc",
        "roc_auc_desc",
        "brier_asc",
        "ece_asc",
        "model_id_asc",
    )


def test_native_detector_feature_contract_is_exact_and_external_free() -> None:
    catalog = load_detector_catalog(CATALOG_PATH)

    selected = native_detector_features(catalog.native_features)

    assert selected == catalog.native_features
    assert len(selected) == 54
    assert not any(name.startswith("v6_") for name in selected)
    assert "stopped_probability_v2" not in selected


@pytest.mark.parametrize(
    "forbidden",
    [
        "actual",
        "residual_truth",
        "error_rate",
        "ficr_class",
        "scada_wind",
        "issue_kst_dtm",
        "available_kst_dtm",
        "collection_timestamp",
        "absolute_calendar_lead",
    ],
)
def test_feature_contract_rejects_teacher_or_period_identity_columns(
    forbidden: str,
) -> None:
    catalog = load_detector_catalog(CATALOG_PATH)

    with pytest.raises(ValueError, match="forbidden detector feature"):
        native_detector_features((*catalog.native_features, forbidden))


def test_external_detector_primary_schema_is_physical_and_exact() -> None:
    catalog = load_detector_catalog(CATALOG_PATH)

    selected = external_detector_features(
        catalog.external_primary_features,
        include_availability=False,
    )

    assert selected == catalog.external_primary_features
    assert len(selected) == 73
    assert "external_available_flag" not in selected
    assert selected[-4:] == (
        "external_delta_cf_raw",
        "external_corrected_prediction_cf",
        "external_minus_base_delta_cf",
        "external_minus_base_prediction_cf",
    )


def test_availability_ablation_adds_only_frozen_flag() -> None:
    catalog = load_detector_catalog(CATALOG_PATH)
    expected = (*catalog.external_primary_features, "external_available_flag")

    assert external_detector_features(expected, include_availability=True) == expected
    with pytest.raises(ValueError, match="external detector schema"):
        external_detector_features(
            (*catalog.external_primary_features, "fallback_cycle_flag"),
            include_availability=True,
        )


def test_catalog_hash_rejects_any_post_freeze_mutation(tmp_path: Path) -> None:
    payload = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    mutated = copy.deepcopy(payload)
    mutated["gates"]["minimum_positive_rows"] = 49
    path = tmp_path / "mutated.json"
    path.write_text(json.dumps(mutated), encoding="utf-8")

    with pytest.raises(ValueError, match="SHA256 mismatch"):
        load_detector_catalog(path)


def _toy_detector_rows() -> pd.DataFrame:
    rows = pd.DataFrame(
        {
            "forecast_kst_dtm": pd.date_range("2024-05-01", periods=20, freq="h"),
            "x_native": np.linspace(-1.0, 1.0, 20),
            "x_external": np.cos(np.arange(20)),
            "hard_primary": [False, True] * 10,
            "official": True,
            "incremental_external_help_vs_base_only_ficr_any": (
                [False, False, True, False, True] * 4
            ),
            "incremental_ficr_gain_mass": [0, -2, 5, 0, 10] * 4,
            "actual": np.arange(1, 21, dtype=float),
        }
    )
    catalog = load_detector_catalog(CATALOG_PATH)
    for index, feature in enumerate(catalog.external_primary_features):
        rows[feature] = rows["x_native"] + index / 1000.0
    return rows


def test_operating_points_rank_all_rows_and_capture_positive_gain_only() -> None:
    rows = _toy_detector_rows()
    rows["gate_score"] = np.arange(len(rows), dtype=float)

    scored = score_detector_operating_points(rows, budgets=(0.10,))

    row = scored.iloc[0]
    assert row["population_rows"] == 20
    assert row["selected_rows"] == 2
    assert row["gain_mass_denominator"] == 60.0
    # Highest scores are rows 18 and 19: gains 0 and 10.
    assert row["captured_gain_mass"] == 10.0
    assert row["gain_mass_capture"] == pytest.approx(1 / 6)


def test_operating_point_timestamp_is_deterministic_tie_break() -> None:
    rows = _toy_detector_rows().iloc[:10].copy()
    rows["gate_score"] = 0.5
    shuffled = rows.sample(frac=1.0, random_state=7)

    first = score_detector_operating_points(rows, budgets=(0.20,))
    second = score_detector_operating_points(shuffled, budgets=(0.20,))

    pd.testing.assert_frame_equal(first, second)


def test_evidence_floor_uses_positive_rows_and_distinct_days() -> None:
    rows = pd.DataFrame(
        {
            "forecast_kst_dtm": pd.date_range("2024-05-01", periods=60, freq="D"),
            "incremental_external_help_vs_base_only_ficr_any": [True] * 49
            + [False] * 11,
        }
    )

    result = detector_evidence_floor(rows, minimum_rows=50, minimum_days=10)

    assert result["positive_rows"] == 49
    assert result["positive_days"] == 49
    assert result["passed"] is False


def test_availability_dependence_blocks_exact_capture_drop_boundary() -> None:
    primary = {"capture_10pct": 0.31, "eligible": True}
    ablation = {"capture_10pct": 0.41, "eligible": True}

    assert availability_dependence_decision(primary, ablation) == (
        "BLOCKED_AVAILABILITY_PATTERN_DEPENDENCE"
    )
    assert availability_dependence_decision(
        primary, {"capture_10pct": 0.409999, "eligible": True}
    ) == "PASS_NO_MATERIAL_AVAILABILITY_DEPENDENCE"


def test_availability_ablation_cannot_rescue_failing_primary() -> None:
    assert availability_dependence_decision(
        {"capture_10pct": 0.1, "eligible": False},
        {"capture_10pct": 0.9, "eligible": True},
    ) == "BLOCKED_AVAILABILITY_PATTERN_DEPENDENCE"


def test_joint_gate_fails_closed_on_single_class_training_target() -> None:
    rows = _toy_detector_rows()
    rows["incremental_external_help_vs_base_only_ficr_any"] = False
    catalog = load_detector_catalog(CATALOG_PATH)
    spec = DetectorSpec(
        model_id="joint_logistic",
        structure="joint",
        estimator="logistic",
        native_features=catalog.native_features,
        external_features=catalog.external_primary_features,
    )

    result = fit_joint_gate(rows.iloc[:15], rows.iloc[15:], spec)

    assert set(result["status"]) == {"SKIPPED_SINGLE_CLASS_TRAIN"}
    assert result["gate_score"].isna().all()


def test_factorized_gate_fails_closed_on_single_class_conditional_help() -> None:
    rows = _toy_detector_rows()
    rows.loc[rows["hard_primary"], "incremental_external_help_vs_base_only_ficr_any"] = True
    catalog = load_detector_catalog(CATALOG_PATH)
    spec = DetectorSpec(
        model_id="factorized_logistic",
        structure="factorized",
        estimator="logistic",
        native_features=catalog.native_features,
        external_features=catalog.external_primary_features,
    )

    result = fit_factorized_gate(rows.iloc[:15], rows.iloc[15:], spec)

    assert set(result["status"]) == {
        "SKIPPED_SINGLE_CLASS_CONDITIONAL_HELP"
    }
    assert result["gate_score"].isna().all()


def test_fit_rejects_direct_discovery_or_teacher_target_columns() -> None:
    rows = _toy_detector_rows()
    rows["discovery_help_vs_anchor_ficr_any"] = False
    catalog = load_detector_catalog(CATALOG_PATH)
    spec = DetectorSpec(
        model_id="joint_logistic",
        structure="joint",
        estimator="logistic",
        native_features=catalog.native_features,
        external_features=(*catalog.external_primary_features[:-1], "actual"),
    )

    with pytest.raises(ValueError, match="forbidden detector feature"):
        fit_joint_gate(rows.iloc[:15], rows.iloc[15:], spec)


def test_label_frame_rejects_wrong_source_or_direct_label_namespace() -> None:
    rows = _toy_detector_rows()
    rows["candidate"] = "ecmwf_det"
    rows["help_label_source"] = "direct_external_forecast"
    rows["detector_target_eligible"] = True
    rows["stage"] = "F2"
    rows["target"] = "kpx_group_3"
    rows["fold_id"] = "G3-F2"

    with pytest.raises(ValueError, match="matched external residual"):
        validate_detector_label_frame(rows, selected_candidate="ecmwf_det")

    rows["help_label_source"] = "matched_external_residual"
    rows["discovery_help_vs_anchor_ficr_any"] = False
    with pytest.raises(ValueError, match="direct discovery"):
        validate_detector_label_frame(rows, selected_candidate="ecmwf_det")


def test_nonofficial_or_nonhard_rows_are_forced_to_negative_zero_gain() -> None:
    rows = _toy_detector_rows().iloc[:3].copy()
    rows["official"] = [False, True, True]
    rows["hard_primary"] = [True, False, True]
    rows["incremental_external_help_vs_base_only_ficr_any"] = True
    rows["incremental_ficr_gain_mass"] = 10.0

    normalized = normalize_detector_targets(rows)

    assert normalized[
        "incremental_external_help_vs_base_only_ficr_any"
    ].tolist() == [False, False, True]
    assert normalized["incremental_ficr_gain_mass"].tolist() == [0.0, 0.0, 10.0]


def test_detector_input_fingerprint_changes_with_feature_value_not_row_order() -> None:
    rows = _toy_detector_rows().iloc[:5].copy()
    rows["target"] = "kpx_group_3"
    rows["fold_id"] = "G3-F2"
    first = detector_input_fingerprint(rows, ("x_native", "x_external"))
    shuffled = detector_input_fingerprint(
        rows.sample(frac=1.0, random_state=3), ("x_native", "x_external")
    )
    changed = rows.copy()
    changed.loc[0, "x_native"] += 1e-6

    assert first == shuffled
    assert first != detector_input_fingerprint(changed, ("x_native", "x_external"))


def test_evidence_floor_closes_selection_without_f3_and_is_metric_invariant() -> None:
    evidence = {
        "positive_rows": 26,
        "positive_days": 13,
        "passed": False,
    }
    metrics = pd.DataFrame(
        {
            "model_id": ["joint_logistic", "factorized_logistic"],
            "eligible": [True, True],
            "gain_mass_capture_10pct": [0.9, 0.8],
        }
    )

    first = detector_selection_decision(metrics, evidence)
    mutated = detector_selection_decision(
        metrics.assign(gain_mass_capture_10pct=[0.0, 1.0]), evidence
    )

    assert first == mutated
    assert first["status"] == "INSUFFICIENT_CONFIRMATORY_EVIDENCE"
    assert first["selected_detector"] is None
    assert first["phase3_opened"] is False
    assert first["f3_prediction_state"] == (
        "NOT_RUN_INSUFFICIENT_CONFIRMATORY_EVIDENCE"
    )


def test_f2_floor_failure_never_calls_confirmation_loader() -> None:
    f2 = pd.DataFrame(
        {
            "forecast_kst_dtm": pd.date_range("2024-05-01", periods=40, freq="D"),
            "incremental_external_help_vs_base_only_ficr_any": [True] * 26
            + [False] * 14,
        }
    )

    def forbidden_confirmation_loader() -> pd.DataFrame:
        raise AssertionError("F3 labels must not be loaded on F2-floor failure")

    evidence = resolve_detector_evidence(
        f2,
        confirmation_loader=forbidden_confirmation_loader,
        minimum_rows=50,
        minimum_days=10,
    )

    assert evidence["selection_valid"]["passed"] is False
    assert evidence["confirmation"] == {
        "state": "NOT_READ_F2_EVIDENCE_FLOOR_FAILED"
    }


@pytest.mark.parametrize("mutation", ["extra", "omitted", "reordered"])
def test_detector_spec_requires_exact_ordered_catalog_allowlists(mutation: str) -> None:
    rows = _toy_detector_rows()
    catalog = load_detector_catalog(CATALOG_PATH)
    native = catalog.native_features
    external = catalog.external_primary_features
    if mutation == "extra":
        external = (*external, "benign_extra")
        rows["benign_extra"] = 0.0
    elif mutation == "omitted":
        external = external[:-1]
    else:
        external = (*external[1:], external[0])
    spec = DetectorSpec(
        model_id="joint_logistic",
        structure="joint",
        estimator="logistic",
        native_features=native,
        external_features=external,
    )

    with pytest.raises(ValueError, match="exact ordered allowlist"):
        fit_joint_gate(rows.iloc[:15], rows.iloc[15:], spec)


@pytest.mark.parametrize("mutation", ["extra", "omitted", "reordered"])
def test_native_detector_spec_rejects_safe_schema_drift(mutation: str) -> None:
    rows = _toy_detector_rows()
    catalog = load_detector_catalog(CATALOG_PATH)
    native = catalog.native_features
    if mutation == "extra":
        native = (*native, "benign_native_extra")
        rows["benign_native_extra"] = 0.0
    elif mutation == "omitted":
        native = native[:-1]
    else:
        native = (*native[1:], native[0])
    spec = DetectorSpec(
        model_id="factorized_logistic",
        structure="factorized",
        estimator="logistic",
        native_features=native,
        external_features=catalog.external_primary_features,
    )

    with pytest.raises(ValueError, match="exact ordered allowlist"):
        fit_factorized_gate(rows.iloc[:15], rows.iloc[15:], spec)


def test_assemble_detector_frame_uses_forward_predictions_and_exact_keys() -> None:
    catalog = load_detector_catalog(CATALOG_PATH)
    keys = pd.DataFrame(
        {
            "target": ["kpx_group_3", "kpx_group_3"],
            "fold_id": ["G3-F2", "G3-F2"],
            "forecast_kst_dtm": pd.to_datetime(
                ["2024-05-01 00:00", "2024-05-01 01:00"]
            ),
        }
    )
    feature_frame = keys.copy()
    feature_frame["actual"] = [3000.0, 4000.0]
    feature_frame["anchor_prediction"] = [5000.0, 6000.0]
    for index, feature in enumerate(catalog.external_primary_features[:-4]):
        feature_frame[feature] = float(index)
    base = keys.copy()
    base["actual"] = feature_frame["actual"]
    base["anchor_prediction"] = feature_frame["anchor_prediction"]
    base["delta_cf_raw"] = [-0.01, -0.02]
    base["prediction"] = [4790.0, 5580.0]
    external = keys.copy()
    external["actual"] = feature_frame["actual"]
    external["anchor_prediction"] = feature_frame["anchor_prediction"]
    external["delta_cf_raw"] = [-0.03, 0.01]
    external["prediction"] = [4370.0, 6210.0]
    labels = keys.copy()
    labels["candidate"] = "ecmwf_det"
    labels["stage"] = "F2"
    labels["help_label_source"] = "matched_external_residual"
    labels["detector_target_eligible"] = True
    labels["official"] = True
    labels["hard_primary"] = [True, False]
    labels["incremental_external_help_vs_base_only_ficr_any"] = [True, False]
    labels["incremental_ficr_gain_mass"] = [9000.0, 0.0]

    result = assemble_detector_frame(
        feature_frame, base, external, labels, catalog
    )

    assert result["base_only_delta_cf_raw"].tolist() == [-0.01, -0.02]
    assert result["external_delta_cf_raw"].tolist() == [-0.03, 0.01]
    assert result["external_minus_base_delta_cf"].tolist() == pytest.approx(
        [-0.02, 0.03]
    )
    assert result["external_minus_base_prediction_cf"].tolist() == pytest.approx(
        [-0.02, 0.03]
    )
    assert tuple(result.loc[:, catalog.external_primary_features].columns) == (
        catalog.external_primary_features
    )


def test_assemble_detector_frame_rejects_prediction_key_mismatch() -> None:
    catalog = load_detector_catalog(CATALOG_PATH)
    keys = pd.DataFrame(
        {
            "target": ["kpx_group_3"],
            "fold_id": ["G3-F2"],
            "forecast_kst_dtm": pd.to_datetime(["2024-05-01 00:00"]),
        }
    )
    feature_frame = keys.copy()
    feature_frame["actual"] = 3000.0
    feature_frame["anchor_prediction"] = 5000.0
    for index, feature in enumerate(catalog.external_primary_features[:-4]):
        feature_frame[feature] = float(index)
    base = keys.assign(
        actual=3000.0,
        anchor_prediction=5000.0,
        delta_cf_raw=-0.01,
        prediction=4790.0,
    )
    external = base.copy()
    external["forecast_kst_dtm"] += pd.Timedelta(hours=1)
    labels = keys.assign(
        candidate="ecmwf_det",
        stage="F2",
        help_label_source="matched_external_residual",
        detector_target_eligible=True,
        official=True,
        hard_primary=True,
        incremental_external_help_vs_base_only_ficr_any=True,
        incremental_ficr_gain_mass=9000.0,
    )

    with pytest.raises(ValueError, match="keys differ"):
        assemble_detector_frame(feature_frame, base, external, labels, catalog)


def test_binary_detector_metrics_and_calibration_are_exact_for_perfect_scores() -> None:
    rows = pd.DataFrame(
        {
            "incremental_external_help_vs_base_only_ficr_any": [
                False,
                False,
                True,
                True,
            ],
            "gate_score": [0.0, 0.1, 0.9, 1.0],
        }
    )

    metrics = binary_detector_metrics(rows)
    calibration = detector_calibration_table(rows, bins=10)

    assert metrics["roc_auc"] == 1.0
    assert metrics["average_precision"] == 1.0
    assert metrics["pr_auc_lift"] == 2.0
    assert metrics["brier"] == pytest.approx(0.005)
    assert metrics["ece"] == pytest.approx(0.05)
    assert calibration["row_count"].sum() == 4
    assert calibration["positive_rows"].sum() == 2


def test_training_timestamp_reader_never_requests_target_columns(monkeypatch, tmp_path: Path) -> None:
    observed: dict[str, object] = {}

    def guarded_read_csv(path, **kwargs):
        observed.update(kwargs)
        if kwargs.get("usecols") != ["kst_dtm"]:
            raise AssertionError("teacher columns were requested")
        return pd.DataFrame({"kst_dtm": ["2024-05-01 00:00:00"]})

    monkeypatch.setattr(pd, "read_csv", guarded_read_csv)

    result = read_training_timestamps_only(tmp_path / "train_labels.csv")

    assert observed["usecols"] == ["kst_dtm"]
    assert list(result) == ["forecast_kst_dtm"]


def test_inference_only_bundle_builder_masks_all_training_targets(
    monkeypatch, tmp_path: Path
) -> None:
    import features_gbdt_v2 as feature_module

    train_dir = tmp_path / "open" / "train"
    train_dir.mkdir(parents=True)
    pd.DataFrame(
        {
            "kst_dtm": ["2024-05-01 00:00:00", "2024-08-01 00:00:00"],
            "kpx_group_1": [111.0, 9111.0],
            "kpx_group_2": [222.0, 9222.0],
            "kpx_group_3": [333.0, 9333.0],
        }
    ).to_csv(train_dir / "train_labels.csv", index=False)

    def fake_aux_read(path):
        if Path(path).name == "sample_submission.csv":
            return pd.DataFrame(
                {
                    "forecast_id": [1],
                    "forecast_kst_dtm": ["2025-01-01 00:00:00"],
                }
            )
        return pd.DataFrame()

    monkeypatch.setattr(feature_module, "read_csv", fake_aux_read)
    monkeypatch.setattr(feature_module, "load_turbine_info", lambda path: pd.DataFrame())

    def guarded_builder(data_dir, interpolate=False):
        raw = feature_module.load_raw_data(data_dir)
        for target in ("kpx_group_1", "kpx_group_2", "kpx_group_3"):
            assert raw.train_labels[target].isna().all()
        assert 9333.0 not in raw.train_labels.to_numpy()
        return raw

    result = build_inference_only_base_feature_bundle(
        tmp_path,
        bundle_builder=guarded_builder,
    )

    assert result.train_labels["kpx_group_3"].isna().all()


def test_residual_prediction_loader_pushes_down_f2_filter_and_exact_columns(
    monkeypatch, tmp_path: Path
) -> None:
    observed: dict[str, object] = {}

    def guarded_read_parquet(path, **kwargs):
        observed.update(kwargs)
        return pd.DataFrame(
            {
                "target": ["kpx_group_3"],
                "fold_id": ["G3-F2"],
                "forecast_kst_dtm": pd.to_datetime(["2024-05-01"]),
                "actual": [3000.0],
                "anchor_prediction": [5000.0],
                "delta_cf_raw": [-0.01],
                "prediction": [4790.0],
            }
        )

    monkeypatch.setattr(pd, "read_parquet", guarded_read_parquet)

    result = load_f2_residual_predictions(tmp_path / "oof.parquet")

    assert observed["filters"] == [("stage", "==", "F2")]
    assert observed["columns"] == [
        "target",
        "fold_id",
        "forecast_kst_dtm",
        "actual",
        "anchor_prediction",
        "delta_cf_raw",
        "prediction",
    ]
    assert len(result) == 1
    assemble_detector_frame,
