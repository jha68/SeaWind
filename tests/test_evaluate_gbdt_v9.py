from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from features_gbdt_v2 import BaseFeatureFrames, FeatureBundle
from features_gbdt_v9 import materialize_v9_candidate_target_schema
from evaluate_gbdt_v9 import (
    evaluate_standalone_gate,
    ficr_migration,
    load_forward_partition,
    load_forward_selection,
    load_standalone_diagnostics,
    pooled_official_delta,
    replay_parity,
    select_f2_candidate,
    select_f3_candidate,
    select_training_surface,
    standalone_diagnostics,
    write_standalone_diagnostics,
    write_forward_selection,
    train_selected_surface_control,
)
from gbdt_v9 import (
    StageAccess,
    canonical_sha256,
    load_v9_catalog,
    load_v9_contract,
)
from metrics_gbdt_v5 import summarize_official_metrics
from train_gbdt_v9 import CandidateArtifact, FoldArtifact, SIGNATURE_FIELDS
from train_gbdt_backbone_v3 import file_sha256
from validation_gbdt_v3 import fold_schema_fingerprint


ROOT = Path(__file__).resolve().parents[1]
CONTRACT = load_v9_contract(ROOT / "configs/gbdt_v9_contract.json")
CATALOG = load_v9_catalog(ROOT / "configs/gbdt_v9_candidate_catalog.json", CONTRACT)
TARGETS = ("kpx_group_1", "kpx_group_2", "kpx_group_3")


def _pooled_rows(predictions: tuple[float, ...]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "target": ["kpx_group_1"] * len(predictions),
            "fold_id": ["G12-F1"] + ["G12-F2"] * (len(predictions) - 1),
            "forecast_kst_dtm": pd.date_range("2023-01-01", periods=len(predictions), freq="h"),
            "actual": [10_000.0] * len(predictions),
            "prediction": predictions,
            "capacity": [21_600.0] * len(predictions),
        }
    )


def test_pooled_official_delta_recomputes_metrics_from_concatenated_rows() -> None:
    anchor = _pooled_rows((7_000.0, 8_000.0, 8_000.0, 8_000.0))
    candidate = _pooled_rows((10_000.0, 8_500.0, 8_500.0, 8_500.0))

    result = pooled_official_delta(anchor, candidate)
    expected_anchor = summarize_official_metrics(anchor)
    expected_candidate = summarize_official_metrics(candidate)

    assert result["official_score_delta"] == pytest.approx(
        expected_candidate["official_score"] - expected_anchor["official_score"]
    )
    assert result["official_ficr_delta"] == pytest.approx(
        expected_candidate["official_ficr"] - expected_anchor["official_ficr"]
    )
    assert result["official_one_minus_nmae_delta"] == pytest.approx(
        expected_candidate["official_one_minus_nmae"]
        - expected_anchor["official_one_minus_nmae"]
    )


def test_ficr_migration_reconciles_exactly_with_pooled_ficr_delta() -> None:
    anchor = _pooled_rows((7_000.0, 8_500.0, 10_000.0, 12_500.0))
    candidate = _pooled_rows((9_000.0, 9_000.0, 10_000.0, 11_000.0))

    migration = ficr_migration(anchor, candidate)
    delta = pooled_official_delta(anchor, candidate)["official_ficr_delta"]

    assert migration["actual_mass"].sum() == pytest.approx(anchor["actual"].sum())
    assert migration["settlement_delta_numerator"].sum() / (
        4.0 * anchor["actual"].sum()
    ) == pytest.approx(delta, abs=1e-15)


def _selection_rows(
    candidate_id: str,
    stage: str,
    *,
    candidate_prediction: float,
    control_prediction: float = 8_000.0,
    rows_per_target: int = 3,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    candidate_rows: list[dict[str, object]] = []
    control_rows: list[dict[str, object]] = []
    for target_index, target in enumerate(TARGETS):
        capacity = 21_000.0 if target == "kpx_group_3" else 21_600.0
        fold_prefix = "G3" if target == "kpx_group_3" else "G12"
        for offset in range(rows_per_target):
            common = {
                "target": target,
                "fold_id": f"{fold_prefix}-{stage}",
                "forecast_kst_dtm": pd.Timestamp("2024-01-01")
                + pd.Timedelta(days=target_index, hours=offset),
                "actual": 10_000.0,
                "capacity": capacity,
                "candidate_id": candidate_id,
            }
            candidate_rows.append({**common, "prediction": candidate_prediction})
            control_rows.append({**common, "prediction": control_prediction})
    return pd.DataFrame(candidate_rows), pd.DataFrame(control_rows)


def _selection_entry(
    candidate_id: str,
    stages: tuple[str, ...],
    *,
    prediction: float = 9_000.0,
    feature_count: int | None = None,
) -> dict[str, object]:
    frozen_feature_counts = {
        "C2": 4_132,
        "C3": 4_276,
        "C4": 4_312,
        "C5": 4_396,
    }
    return {
        "candidate_id": candidate_id,
        "run_id": CATALOG.by_id(candidate_id).run_id,
        "feature_count": (
            frozen_feature_counts[candidate_id]
            if feature_count is None
            else feature_count
        ),
        "candidate_rows": {
            stage: _selection_rows(
                candidate_id, stage, candidate_prediction=prediction
            )[0]
            for stage in stages
        },
        "control_rows": {
            stage: _selection_rows(
                candidate_id, stage, candidate_prediction=prediction
            )[1]
            for stage in stages
        },
    }


def _prior_f2_selection(selected: str = "C4"):
    predictions = {"C2": 8_200.0, "C3": 8_250.0, "C4": 8_390.0, "C5": 8_300.0}
    if selected != "C4":
        predictions[selected] = 8_390.0
        predictions["C4"] = 8_250.0
    partitions = {
        candidate_id: _selection_entry(
            candidate_id, ("F1",), prediction=predictions[candidate_id]
        )
        for candidate_id in ("C2", "C3", "C4", "C5")
    }
    return select_f2_candidate(partitions, CATALOG, CONTRACT)


def test_f2_selection_reads_only_f1_and_uses_frozen_tie_break() -> None:
    partitions = {
        candidate_id: _selection_entry(candidate_id, ("F1",))
        for candidate_id in ("C2", "C3", "C4", "C5")
    }
    # Identical pooled score and FiCR: lower feature count must win.
    selection = select_f2_candidate(partitions, CATALOG, CONTRACT)

    assert selection.stage == "F2"
    assert selection.selected_candidate_id == "C2"
    assert selection.selected_run_id == "v9_lgb_kma_compact"
    assert selection.selection_history == ("F1",)


def test_f2_selection_is_invariant_to_unread_f2_and_f3_outcomes() -> None:
    baseline = {
        "C2": _selection_entry("C2", ("F1",), prediction=9_000.0),
        "C3": _selection_entry("C3", ("F1",), prediction=8_800.0),
        "C4": _selection_entry("C4", ("F1",), prediction=8_700.0),
        "C5": _selection_entry("C5", ("F1",), prediction=8_600.0),
    }
    mutated = {
        key: {
            **entry,
            "candidate_rows": {
                **entry["candidate_rows"],
                "F2": "must-not-read-F2",
                "F3": "must-not-read-F3",
            },
            "control_rows": {
                **entry["control_rows"],
                "F2": "must-not-read-F2",
                "F3": "must-not-read-F3",
            },
        }
        for key, entry in baseline.items()
    }

    assert select_f2_candidate(baseline, CATALOG, CONTRACT) == select_f2_candidate(
        mutated, CATALOG, CONTRACT
    )


def test_f2_selection_requires_exact_c2_to_c5_catalog_and_schema_counts() -> None:
    partitions = {
        candidate_id: _selection_entry(candidate_id, ("F1",))
        for candidate_id in ("C2", "C3", "C4", "C5")
    }
    missing = dict(partitions)
    missing.pop("C5")
    with pytest.raises(ValueError, match="exact.*C2.*C5"):
        select_f2_candidate(missing, CATALOG, CONTRACT)

    tampered = {key: dict(value) for key, value in partitions.items()}
    tampered["C5"]["feature_count"] = 1
    with pytest.raises(ValueError, match="feature_count.*schema"):
        select_f2_candidate(tampered, CATALOG, CONTRACT)


def test_f3_selection_recomputes_pooled_f1_f2_and_never_reads_f3() -> None:
    partitions = {
        "C4": _selection_entry("C4", ("F1", "F2"), prediction=9_000.0),
    }
    mutated = {
        "C4": {
            **partitions["C4"],
            "candidate_rows": {
                **partitions["C4"]["candidate_rows"],
                "F3": "must-not-read-F3",
            },
            "control_rows": {
                **partitions["C4"]["control_rows"],
                "F3": "must-not-read-F3",
            },
        }
    }

    prior = _prior_f2_selection("C4")
    baseline = select_f3_candidate(partitions, CATALOG, CONTRACT, prior)
    changed = select_f3_candidate(mutated, CATALOG, CONTRACT, prior)

    assert baseline == changed
    assert baseline.stage == "F3"
    assert baseline.selection_history == ("F1", "F2")
    assert baseline.selected_candidate_id == "C4"


@pytest.mark.parametrize(
    ("selector", "stage_key", "forged_suffix"),
    [
        ("F2", "F1", "F3"),
        ("F3", "F2", "F3"),
    ],
)
def test_forward_selection_rejects_rows_forged_under_wrong_stage_key(
    selector: str, stage_key: str, forged_suffix: str
) -> None:
    if selector == "F2":
        partitions = {
            candidate_id: _selection_entry(candidate_id, ("F1",))
            for candidate_id in ("C2", "C3", "C4", "C5")
        }
        partitions["C2"]["candidate_rows"][stage_key]["fold_id"] = (
            "G12-" + forged_suffix
        )
        with pytest.raises(ValueError, match="partition.*suffix"):
            select_f2_candidate(partitions, CATALOG, CONTRACT)
    else:
        partitions = {"C4": _selection_entry("C4", ("F1", "F2"))}
        partitions["C4"]["candidate_rows"][stage_key]["fold_id"] = (
            "G12-" + forged_suffix
        )
        with pytest.raises(ValueError, match="partition.*suffix"):
            select_f3_candidate(
                partitions, CATALOG, CONTRACT, _prior_f2_selection("C4")
            )


def test_f3_selection_rejects_a_sole_lineage_not_selected_by_prior_f2() -> None:
    prior = _prior_f2_selection("C2")
    partitions = {"C5": _selection_entry("C5", ("F1", "F2"))}

    with pytest.raises(ValueError, match="prior F2|lineage"):
        select_f3_candidate(partitions, CATALOG, CONTRACT, prior)


def test_selection_rejects_missing_target_or_empty_official_population() -> None:
    partitions = {
        candidate_id: _selection_entry(candidate_id, ("F1",))
        for candidate_id in ("C2", "C3", "C4", "C5")
    }
    for side in ("candidate_rows", "control_rows"):
        frame = partitions["C2"][side]["F1"]
        partitions["C2"][side]["F1"] = frame.loc[
            frame["target"].ne("kpx_group_3")
        ].copy()
    with pytest.raises(ValueError, match="every frozen target"):
        select_f2_candidate(partitions, CATALOG, CONTRACT)

    anchor = _pooled_rows((1.0, 1.0, 1.0, 1.0))
    candidate = anchor.copy()
    anchor["actual"] = 0.0
    candidate["actual"] = 0.0
    with pytest.raises(ValueError, match="official"):
        pooled_official_delta(anchor, candidate)


def test_pooled_delta_rejects_zero_anchor_official_prediction_volume() -> None:
    anchor = _pooled_rows((0.0, 0.0, 0.0, 0.0))
    candidate = _pooled_rows((1.0, 1.0, 1.0, 1.0))
    with pytest.raises(ValueError, match="anchor official prediction volume"):
        pooled_official_delta(anchor, candidate)


def test_standalone_gate_rejects_stage_suffix_and_missing_target() -> None:
    candidate = {
        stage: _selection_rows("C4", stage, candidate_prediction=8_390.0)[0]
        for stage in ("F2", "F3")
    }
    control = {
        stage: _selection_rows("C4", stage, candidate_prediction=8_390.0)[1]
        for stage in ("F2", "F3")
    }
    candidate["F2"]["fold_id"] = "G12-F3"
    with pytest.raises(ValueError, match="partition.*suffix"):
        evaluate_standalone_gate(candidate, control, CONTRACT)

    candidate = {
        stage: _selection_rows("C4", stage, candidate_prediction=8_390.0)[0]
        for stage in ("F2", "F3")
    }
    control = {
        stage: _selection_rows("C4", stage, candidate_prediction=8_390.0)[1]
        for stage in ("F2", "F3")
    }
    candidate["F3"] = candidate["F3"].loc[
        candidate["F3"]["target"].ne("kpx_group_3")
    ]
    with pytest.raises(ValueError, match="every frozen target|keys differ"):
        evaluate_standalone_gate(candidate, control, CONTRACT)


def test_unselected_f3_partition_is_rejected_before_file_read(tmp_path: Path) -> None:
    access = StageAccess(
        catalog_run_ids=tuple(candidate.run_id for candidate in CATALOG.candidates),
        f1_selected_run_id="v9_lgb_full_source",
        pooled_f1_f2_selected_run_id="v9_lgb_full_source",
    )
    path = tmp_path / "sealed.parquet"

    with patch("evaluate_gbdt_v9.pd.read_parquet") as reader:
        with pytest.raises(PermissionError, match="sealed"):
            load_forward_partition(
                path,
                "v9_lgb_full_interaction",
                "F3",
                access,
            )
        reader.assert_not_called()


def test_standalone_gate_uses_or_materiality_but_keeps_all_guards_mandatory() -> None:
    candidate = {
        stage: _selection_rows("C4", stage, candidate_prediction=8_390.0)[0]
        for stage in ("F2", "F3")
    }
    control = {
        stage: _selection_rows("C4", stage, candidate_prediction=8_390.0)[1]
        for stage in ("F2", "F3")
    }

    result = evaluate_standalone_gate(candidate, control, CONTRACT)

    assert result["gates"]["pooled_materiality"] is True
    assert result["gates"]["f2_total"] is True
    assert result["gates"]["f3_total"] is True
    assert result["status"] == "PASS"

    harmed = {stage: rows.copy() for stage, rows in candidate.items()}
    harmed["F3"]["prediction"] = 7_000.0
    failed = evaluate_standalone_gate(harmed, control, CONTRACT)
    assert failed["gates"]["f3_total"] is False
    assert failed["status"] == "FAIL"


def test_standalone_diagnostics_cover_migration_cf_tail_and_availability() -> None:
    anchor = _selection_rows("C4", "F2", candidate_prediction=8_390.0)[1]
    candidate = _selection_rows("C4", "F2", candidate_prediction=8_390.0)[0]
    candidate["kma_external_available_flag"] = [1, 0, 1] * 3

    diagnostics = standalone_diagnostics(anchor, candidate)

    assert set(diagnostics) == {
        "summary",
        "ficr_migration",
        "direction_cf",
        "hard_cohorts",
        "source_availability",
    }
    assert diagnostics["summary"]["upper_tail_prediction_frequency"] == 0.0
    assert diagnostics["ficr_migration"]["actual_mass"].sum() == pytest.approx(
        anchor["actual"].sum()
    )
    assert set(diagnostics["direction_cf"]["error_direction"]) == {"under"}
    assert diagnostics["source_availability"]["available_rate"].between(0, 1).all()


def test_signed_standalone_diagnostics_api_is_production_reachable() -> None:
    assert callable(write_standalone_diagnostics)
    assert callable(load_standalone_diagnostics)


def _signed_fake_candidate(
    root: Path,
    candidate_id: str,
    run_id: str,
    prediction: float,
    stages: tuple[str, ...] = ("F2", "F3"),
) -> CandidateArtifact:
    time_by_stage_target = {
        ("F2", "kpx_group_1"): pd.to_datetime(["2023-07-02"]),
        ("F2", "kpx_group_2"): pd.to_datetime(["2023-07-02"]),
        ("F2", "kpx_group_3"): pd.to_datetime(["2024-01-02"]),
        ("F3", "kpx_group_1"): pd.to_datetime(["2024-01-02"]),
        ("F3", "kpx_group_2"): pd.to_datetime(["2024-01-02"]),
        ("F3", "kpx_group_3"): pd.to_datetime(["2024-07-02"]),
    }
    folds: list[FoldArtifact] = []
    for stage in stages:
      for target in TARGETS:
        times = time_by_stage_target[(stage, target)]
        fold_id = f"G3-{stage}" if target == "kpx_group_3" else f"G12-{stage}"
        directory = root / f"gbdt_v9_{run_id}" / fold_id / target
        (directory / "model").mkdir(parents=True)
        frame = pd.DataFrame(
            {
                "target": target,
                "fold_id": fold_id,
                "forecast_kst_dtm": times,
                "actual": 10_000.0,
                "prediction": prediction,
                "capacity": 21_000.0 if target == "kpx_group_3" else 21_600.0,
            }
        )
        prediction_path = directory / "prediction.parquet"
        frame.to_parquet(prediction_path, index=False)
        model_path = directory / "model/model.txt"
        model_path.write_text("fake signed model\n", encoding="utf-8")
        evidence = {
            "sha256": file_sha256(prediction_path),
            "size_bytes": prediction_path.stat().st_size,
            "row_count": len(frame),
            "columns": list(frame.columns),
            "dtypes": frame.dtypes.astype(str).tolist(),
        }
        model_evidence = {
            "sha256": file_sha256(model_path),
            "size_bytes": model_path.stat().st_size,
        }
        signature = {field: None for field in SIGNATURE_FIELDS}
        signature.update(
            {
                "candidate_id": candidate_id,
                "run_id": run_id,
                "fold_id": fold_id,
                "target": target,
                "artifact_contents": {
                    "prediction.parquet": evidence,
                    "model/model.txt": model_evidence,
                },
            }
        )
        signature["artifact_signature"] = canonical_sha256(
            {key: value for key, value in signature.items() if key != "artifact_signature"}
        )
        signature_path = directory / "artifact_signature.json"
        signature_path.write_text(json.dumps(signature), encoding="utf-8")
        folds.append(
            FoldArtifact(
                candidate_id,
                run_id,
                fold_id,
                target,
                directory,
                prediction_path,
                signature_path,
            )
        )
    return CandidateArtifact(candidate_id, run_id, tuple(folds))


def _diagnostic_c2_bundle() -> FeatureBundle:
    times = pd.to_datetime(["2023-07-02", "2024-01-02", "2024-07-02"])
    labels = pd.DataFrame(
        {
            "forecast_kst_dtm": times,
            "kpx_group_1": 10_000.0,
            "kpx_group_2": 10_000.0,
            "kpx_group_3": 10_000.0,
        }
    )
    frames = {}
    feature_columns = {}
    for target in TARGETS:
        schema = materialize_v9_candidate_target_schema(
            ROOT / "configs/gbdt_v9_final_feature_schema.json", "C2", target
        )
        frame = pd.DataFrame(
            {
                row["feature"]: np.zeros(len(times), dtype=row["dtype"])
                for row in schema
            }
        )
        external = next(row["feature"] for row in schema if row["block_id"] != "native")
        frame.loc[0, external] = np.nan
        frames[target] = frame
        feature_columns[target] = list(frame.columns)
    base = BaseFeatureFrames(
        train_df=labels,
        test_df=pd.DataFrame({"forecast_kst_dtm": []}),
        train_spatial={},
        test_spatial={},
        spatial_metadata=pd.DataFrame(),
    )
    return FeatureBundle(
        base=base,
        x_train=frames,
        x_test={target: frame.iloc[0:0].copy() for target, frame in frames.items()},
        feature_columns=feature_columns,
        audit={},
    )


def _forward_chain(selected: str = "C2"):
    f2 = _prior_f2_selection(selected)
    partitions = {
        selected: _selection_entry(selected, ("F1", "F2"), prediction=8_390.0)
    }
    f3 = select_f3_candidate(partitions, CATALOG, CONTRACT, f2)
    access = StageAccess(
        catalog_run_ids=tuple(candidate.run_id for candidate in CATALOG.candidates),
        f1_selected_run_id=f2.selected_run_id,
        pooled_f1_f2_selected_run_id=f2.selected_run_id,
    )
    return f2, f3, access


def _forward_evidence(selected: str = "C2") -> dict[str, object]:
    predictions = {"C2": 8_200.0, "C3": 8_250.0, "C4": 8_390.0, "C5": 8_300.0}
    if selected != "C4":
        predictions[selected] = 8_390.0
        predictions["C4"] = 8_250.0
    f1_partitions = {
        candidate_id: _selection_entry(
            candidate_id, ("F1",), prediction=predictions[candidate_id]
        )
        for candidate_id in ("C2", "C3", "C4", "C5")
    }
    f2 = select_f2_candidate(f1_partitions, CATALOG, CONTRACT)
    f1_f2_partitions = {
        f2.selected_candidate_id: _selection_entry(
            f2.selected_candidate_id, ("F1", "F2"), prediction=8_390.0
        )
    }
    row_fingerprints = dict(f2.evidence_hashes)
    selected_f3 = select_f3_candidate(
        f1_f2_partitions, CATALOG, CONTRACT, f2
    )
    row_fingerprints.update(
        {
            key: value
            for key, value in selected_f3.evidence_hashes
            if key != "prior_f2_selection"
        }
    )
    signed_artifacts = []
    for candidate_id in ("C2", "C3", "C4", "C5"):
        for target in TARGETS:
            signed_artifacts.append(
                {
                    "role": "candidate",
                    "candidate_id": candidate_id,
                    "run_id": CATALOG.by_id(candidate_id).run_id,
                    "stage": "F1",
                    "target": target,
                    "fold_id": "G3-F1" if target == "kpx_group_3" else "G12-F1",
                    "artifact_signature": canonical_sha256(
                        {"candidate_id": candidate_id, "stage": "F1", "target": target}
                    ),
                    "validation_key_fingerprint": canonical_sha256(
                        {"stage": "F1", "target": target}
                    ),
                    "prediction_sha256": canonical_sha256(
                        {"prediction": candidate_id, "stage": "F1", "target": target}
                    ),
                }
            )
    for stage in ("F1", "F2"):
        for target in TARGETS:
            signed_artifacts.append(
                {
                    "role": "control",
                    "candidate_id": "C0",
                    "run_id": "v9_lgb_native_replay",
                    "stage": stage,
                    "target": target,
                    "fold_id": f"G3-{stage}" if target == "kpx_group_3" else f"G12-{stage}",
                    "artifact_signature": canonical_sha256(
                        {"candidate_id": "C0", "stage": stage, "target": target}
                    ),
                    "validation_key_fingerprint": canonical_sha256(
                        {"stage": stage, "target": target}
                    ),
                    "prediction_sha256": canonical_sha256(
                        {"prediction": "C0", "stage": stage, "target": target}
                    ),
                }
            )
    for target in TARGETS:
        signed_artifacts.append(
            {
                "role": "candidate",
                "candidate_id": f2.selected_candidate_id,
                "run_id": f2.selected_run_id,
                "stage": "F2",
                "target": target,
                "fold_id": "G3-F2" if target == "kpx_group_3" else "G12-F2",
                "artifact_signature": canonical_sha256(
                    {"candidate_id": f2.selected_candidate_id, "stage": "F2", "target": target}
                ),
                "validation_key_fingerprint": canonical_sha256(
                    {"stage": "F2", "target": target}
                ),
                "prediction_sha256": canonical_sha256(
                    {"prediction": f2.selected_candidate_id, "stage": "F2", "target": target}
                ),
            }
        )
    return {
        "version": "gbdt_v9_forward_evidence_v1",
        "surface_decision_sha256": "a" * 64,
        "control_candidate_id": "C0",
        "control_run_id": "v9_lgb_native_replay",
        "f1_partitions": f1_partitions,
        "f1_f2_partitions": f1_f2_partitions,
        "signed_artifacts": tuple(signed_artifacts),
        "row_fingerprints": row_fingerprints,
    }


def test_signed_standalone_diagnostics_persist_real_artifact_bundle_evidence(
    tmp_path: Path,
) -> None:
    candidate = _signed_fake_candidate(
        tmp_path / "artifacts", "C2", "v9_lgb_kma_compact", 8_390.0
    )
    control = _signed_fake_candidate(
        tmp_path / "artifacts", "C0", "v9_lgb_native_replay", 8_000.0
    )
    bundle = _diagnostic_c2_bundle()
    f2, f3, access = _forward_chain("C2")

    def importance_loader(path: Path) -> pd.DataFrame:
        target = path.parents[1].name
        columns = bundle.feature_columns[target]
        return pd.DataFrame(
            {"feature": columns, "gain": np.ones(len(columns)), "split": 1}
        )

    with patch(
        "evaluate_gbdt_v9._build_forward_evidence_from_artifacts",
        return_value=_forward_evidence("C2"),
    ), patch(
        "evaluate_gbdt_v9._load_strict_candidate_rows",
        side_effect=[
            __import__("evaluate_gbdt_v9")._load_signed_candidate_rows(candidate),
            __import__("evaluate_gbdt_v9")._load_signed_candidate_rows(control),
        ],
    ):
        manifest = write_standalone_diagnostics(
            candidate,
            control,
            bundle,
            tmp_path / "reports",
            f2_selection=f2,
            f3_selection=f3,
            stage_access=access,
            surface_decision={
                "selected_candidate_id": "C0",
                "selected_run_id": "v9_lgb_native_replay",
            },
            root=ROOT,
            importance_loader=importance_loader,
        )
    directory = tmp_path / "reports/gbdt_v9_standalone_diagnostics"
    loaded = load_standalone_diagnostics(directory)
    availability = pd.read_csv(directory / "gbdt_v9_source_availability.csv")
    importance = pd.read_csv(directory / "gbdt_v9_block_importance.csv")

    assert loaded == manifest
    assert not availability.empty
    assert set(availability["block_id"]) == {"kma_compact"}
    assert not importance.empty
    assert {"native", "kma_compact"}.issubset(set(importance["block_id"]))
    assert manifest["candidate_artifact_signatures"]
    assert len(manifest["bundle_external_value_hashes"]) == 6

    canonical_metrics_path = tmp_path / "reports/gbdt_v9_standalone_metrics.csv"
    canonical_migration_path = tmp_path / "reports/gbdt_v9_ficr_migration.csv"
    canonical_manifest_path = tmp_path / "reports/gbdt_v9_standalone_summary.json"
    assert canonical_metrics_path.is_file()
    assert canonical_migration_path.is_file()
    assert canonical_manifest_path.is_file()
    canonical = json.loads(canonical_manifest_path.read_text(encoding="utf-8"))
    assert canonical["version"] == "gbdt_v9_standalone_summary_v1"
    assert canonical["config_sha256"] == canonical_sha256(canonical)
    assert canonical["candidate_id"] == "C2"
    assert canonical["candidate_run_id"] == "v9_lgb_kma_compact"
    assert canonical["control_candidate_id"] == "C0"
    assert canonical["control_run_id"] == "v9_lgb_native_replay"
    assert canonical["stage_access"] == {
        "catalog_run_ids": list(access.catalog_run_ids),
        "f1_selected_run_id": access.f1_selected_run_id,
        "pooled_f1_f2_selected_run_id": access.pooled_f1_f2_selected_run_id,
    }
    metrics = pd.read_csv(canonical_metrics_path)
    migration = pd.read_csv(canonical_migration_path)
    identity_columns = [
        "candidate_id",
        "candidate_run_id",
        "control_candidate_id",
        "control_run_id",
    ]
    assert list(metrics.columns) == list(
        __import__("evaluate_gbdt_v9")._DIAGNOSTIC_FILE_SCHEMAS[
            "gbdt_v9_standalone_metrics.csv"
        ]
    )
    assert list(migration.columns) == list(
        __import__("evaluate_gbdt_v9")._DIAGNOSTIC_FILE_SCHEMAS[
            "gbdt_v9_ficr_migration.csv"
        ]
    )
    assert metrics[identity_columns].drop_duplicates().to_dict("records") == [
        {
            "candidate_id": "C2",
            "candidate_run_id": "v9_lgb_kma_compact",
            "control_candidate_id": "C0",
            "control_run_id": "v9_lgb_native_replay",
        }
    ]
    assert migration[identity_columns].drop_duplicates().to_dict("records") == [
        {
            "candidate_id": "C2",
            "candidate_run_id": "v9_lgb_kma_compact",
            "control_candidate_id": "C0",
            "control_run_id": "v9_lgb_native_replay",
        }
    ]
    assert set(migration["stage"]) == {"F2", "F3", "POOLED"}
    for name, path in {
        "gbdt_v9_standalone_metrics.csv": canonical_metrics_path,
        "gbdt_v9_ficr_migration.csv": canonical_migration_path,
    }.items():
        evidence = canonical["files"][name]
        assert evidence["sha256"] == file_sha256(path)
        assert evidence["size_bytes"] == path.stat().st_size
        assert evidence["row_count"] == len(pd.read_csv(path))
        assert evidence["columns"] == list(pd.read_csv(path).columns)

    extra = directory / "undeclared.csv"
    extra.write_text("x\n1\n")
    with pytest.raises(ValueError, match="undeclared"):
        load_standalone_diagnostics(directory)
    extra.unlink()
    with (directory / "gbdt_v9_block_importance.csv").open("a") as handle:
        handle.write("tamper\n")
    with pytest.raises(ValueError, match="content identity"):
        load_standalone_diagnostics(directory)


def test_diagnostics_reject_unselected_or_f3_only_before_artifact_io(
    tmp_path: Path,
) -> None:
    f2, f3, access = _forward_chain("C2")
    unselected = _signed_fake_candidate(
        tmp_path / "artifacts", "C5", "v9_lgb_full_interaction", 8_390.0
    )
    control = _signed_fake_candidate(
        tmp_path / "artifacts", "C0", "v9_lgb_native_replay", 8_000.0
    )
    with patch("evaluate_gbdt_v9._load_strict_candidate_rows") as reader:
        with pytest.raises(PermissionError, match="selected|lineage"):
            write_standalone_diagnostics(
                unselected,
                control,
                _diagnostic_c2_bundle(),
                tmp_path / "reports-a",
                f2_selection=f2,
                f3_selection=f3,
                stage_access=access,
                surface_decision={},
                root=ROOT,
            )
        reader.assert_not_called()

    f3_only = _signed_fake_candidate(
        tmp_path / "other", "C2", "v9_lgb_kma_compact", 8_390.0, ("F3",)
    )
    with patch("evaluate_gbdt_v9._load_strict_candidate_rows") as reader:
        with pytest.raises(ValueError, match=r"F2\+F3"):
            write_standalone_diagnostics(
                f3_only,
                control,
                _diagnostic_c2_bundle(),
                tmp_path / "reports-b",
                f2_selection=f2,
                f3_selection=f3,
                stage_access=access,
                surface_decision={},
                root=ROOT,
            )
        reader.assert_not_called()


def test_diagnostics_reject_nonfinite_importance(tmp_path: Path) -> None:
    candidate = _signed_fake_candidate(
        tmp_path / "artifacts", "C2", "v9_lgb_kma_compact", 8_390.0
    )
    control = _signed_fake_candidate(
        tmp_path / "artifacts", "C0", "v9_lgb_native_replay", 8_000.0
    )
    bundle = _diagnostic_c2_bundle()
    f2, f3, access = _forward_chain("C2")

    def bad_importance(path: Path) -> pd.DataFrame:
        columns = bundle.feature_columns[path.parents[1].name]
        return pd.DataFrame(
            {"feature": columns, "gain": [np.inf] * len(columns), "split": 1}
        )

    with patch(
        "evaluate_gbdt_v9._build_forward_evidence_from_artifacts",
        return_value=_forward_evidence("C2"),
    ), patch(
        "evaluate_gbdt_v9._load_strict_candidate_rows",
        side_effect=[
            __import__("evaluate_gbdt_v9")._load_signed_candidate_rows(candidate),
            __import__("evaluate_gbdt_v9")._load_signed_candidate_rows(control),
        ],
    ):
        with pytest.raises(ValueError, match="finite"):
            write_standalone_diagnostics(
                candidate,
                control,
                bundle,
                tmp_path / "reports",
                f2_selection=f2,
                f3_selection=f3,
                stage_access=access,
                surface_decision={
                    "selected_candidate_id": "C0",
                    "selected_run_id": "v9_lgb_native_replay",
                },
                root=ROOT,
                importance_loader=bad_importance,
            )


def test_forward_selection_writer_loader_roundtrip_and_tamper(tmp_path: Path) -> None:
    f2, f3, access = _forward_chain("C2")
    path = tmp_path / "gbdt_v9_forward_selection.json"

    with patch(
        "evaluate_gbdt_v9._build_forward_evidence_from_artifacts",
        return_value=_forward_evidence("C2"),
    ):
        payload = write_forward_selection(
            f2,
            f3,
            access,
            CONTRACT,
            CATALOG,
            path,
            root=ROOT,
            artifact_root=tmp_path / "artifacts",
            surface_decision={"config_sha256": "a" * 64},
        )
        loaded_f2, loaded_f3, loaded_access, loaded_payload = load_forward_selection(
            path,
            root=ROOT,
            artifact_root=tmp_path / "artifacts",
            surface_decision={"config_sha256": "a" * 64},
        )

    assert (loaded_f2, loaded_f3, loaded_access) == (f2, f3, access)
    assert loaded_payload == payload
    tampered = json.loads(path.read_text())
    tampered["f3_selection"]["selected_candidate_id"] = "C5"
    path.write_text(json.dumps(tampered))
    with pytest.raises(ValueError, match="integrity"):
        load_forward_selection(
            path,
            root=ROOT,
            artifact_root=tmp_path / "artifacts",
            surface_decision={"config_sha256": "a" * 64},
        )


def test_forward_writer_recomputes_and_rejects_forged_c5_ranking(
    tmp_path: Path,
) -> None:
    forged_f2, forged_f3, forged_access = _forward_chain("C5")
    path = tmp_path / "gbdt_v9_forward_selection.json"
    with patch(
        "evaluate_gbdt_v9._build_forward_evidence_from_artifacts",
        return_value=_forward_evidence("C2"),
        create=True,
    ):
        with pytest.raises(ValueError, match="recomputed|evidence"):
            write_forward_selection(
                forged_f2,
                forged_f3,
                forged_access,
                CONTRACT,
                CATALOG,
                path,
                root=ROOT,
                artifact_root=tmp_path / "artifacts",
                surface_decision={"config_sha256": "a" * 64},
            )
    assert not path.exists()


def test_forward_loader_recomputes_and_rejects_rehashed_forged_c5_ranking(
    tmp_path: Path,
) -> None:
    f2, f3, access = _forward_chain("C2")
    path = tmp_path / "gbdt_v9_forward_selection.json"
    with patch(
        "evaluate_gbdt_v9._build_forward_evidence_from_artifacts",
        return_value=_forward_evidence("C2"),
    ):
        write_forward_selection(
            f2,
            f3,
            access,
            CONTRACT,
            CATALOG,
            path,
            root=ROOT,
            artifact_root=tmp_path / "artifacts",
            surface_decision={"config_sha256": "a" * 64},
        )
    forged_f2, forged_f3, forged_access = _forward_chain("C5")
    evaluator = __import__("evaluate_gbdt_v9")
    payload = json.loads(path.read_text())
    payload["f2_selection"] = evaluator._selection_payload(forged_f2)
    payload["f3_selection"] = evaluator._selection_payload(forged_f3)
    payload["stage_access"] = {
        "catalog_run_ids": list(forged_access.catalog_run_ids),
        "f1_selected_run_id": forged_access.f1_selected_run_id,
        "pooled_f1_f2_selected_run_id": forged_access.pooled_f1_f2_selected_run_id,
    }
    payload["config_sha256"] = canonical_sha256(payload)
    path.write_text(json.dumps(payload))

    with patch(
        "evaluate_gbdt_v9._build_forward_evidence_from_artifacts",
        return_value=_forward_evidence("C2"),
    ):
        with pytest.raises(ValueError, match="recomputed|evidence"):
            load_forward_selection(
                path,
                root=ROOT,
                artifact_root=tmp_path / "artifacts",
                surface_decision={"config_sha256": "a" * 64},
            )


def test_diagnostics_recomputes_and_rejects_forged_c5_before_row_io(
    tmp_path: Path,
) -> None:
    forged_f2, forged_f3, forged_access = _forward_chain("C5")
    candidate = _signed_fake_candidate(
        tmp_path / "artifacts", "C5", "v9_lgb_full_interaction", 8_390.0
    )
    control = _signed_fake_candidate(
        tmp_path / "artifacts", "C0", "v9_lgb_native_replay", 8_000.0
    )
    with patch(
        "evaluate_gbdt_v9._build_forward_evidence_from_artifacts",
        return_value=_forward_evidence("C2"),
    ), patch("evaluate_gbdt_v9._load_strict_candidate_rows") as reader:
        with pytest.raises(ValueError, match="recomputed|evidence"):
            write_standalone_diagnostics(
                candidate,
                control,
                _diagnostic_c2_bundle(),
                tmp_path / "reports",
                f2_selection=forged_f2,
                f3_selection=forged_f3,
                stage_access=forged_access,
                surface_decision={
                    "selected_candidate_id": "C0",
                    "selected_run_id": "v9_lgb_native_replay",
                },
                root=ROOT,
            )
        reader.assert_not_called()


def test_forward_selection_loader_rejects_rehashed_incomplete_evidence(
    tmp_path: Path,
) -> None:
    f2, f3, access = _forward_chain("C2")
    path = tmp_path / "gbdt_v9_forward_selection.json"
    with patch(
        "evaluate_gbdt_v9._build_forward_evidence_from_artifacts",
        return_value=_forward_evidence("C2"),
    ):
        write_forward_selection(
            f2,
            f3,
            access,
            CONTRACT,
            CATALOG,
            path,
            root=ROOT,
            artifact_root=tmp_path / "artifacts",
            surface_decision={"config_sha256": "a" * 64},
        )

    tampered = json.loads(path.read_text())
    tampered["f2_selection"]["evidence_hashes"] = []
    tampered["f3_selection"]["evidence_hashes"] = [
        [
            "prior_f2_selection",
            canonical_sha256(tampered["f2_selection"]),
        ]
    ]
    tampered["config_sha256"] = canonical_sha256(tampered)
    path.write_text(json.dumps(tampered))

    with patch(
        "evaluate_gbdt_v9._build_forward_evidence_from_artifacts",
        return_value=_forward_evidence("C2"),
    ):
        with pytest.raises(ValueError, match="evidence"):
            load_forward_selection(
                path,
                root=ROOT,
                artifact_root=tmp_path / "artifacts",
                surface_decision={"config_sha256": "a" * 64},
            )


def test_diagnostics_loader_rejects_rehashed_arbitrary_one_file_manifest(
    tmp_path: Path,
) -> None:
    directory = tmp_path / "diagnostics"
    directory.mkdir()
    only = directory / "only.csv"
    pd.DataFrame({"value": [1.0]}).to_csv(only, index=False)
    manifest = {
        "version": "arbitrary_rehashed_manifest",
        "files": {
            "only.csv": {
                "sha256": file_sha256(only),
                "size_bytes": only.stat().st_size,
                "row_count": 1,
                "columns": ["value"],
            }
        },
    }
    manifest["config_sha256"] = canonical_sha256(manifest)
    (directory / "manifest.json").write_text(json.dumps(manifest))

    with pytest.raises(ValueError, match="manifest|contract|version"):
        load_standalone_diagnostics(directory)


def test_diagnostics_reject_rehashed_partial_signature_under_strict_reader(
    tmp_path: Path,
) -> None:
    candidate = _signed_fake_candidate(
        tmp_path / "artifacts", "C2", "v9_lgb_kma_compact", 8_390.0
    )
    control = _signed_fake_candidate(
        tmp_path / "artifacts", "C0", "v9_lgb_native_replay", 8_000.0
    )
    f2, f3, access = _forward_chain("C2")

    with patch(
        "evaluate_gbdt_v9._build_forward_evidence_from_artifacts",
        return_value=_forward_evidence("C2"),
    ):
        with pytest.raises(ValueError, match="frozen contract|signature|evidence"):
            write_standalone_diagnostics(
                candidate,
                control,
                _diagnostic_c2_bundle(),
                tmp_path / "reports",
                f2_selection=f2,
                f3_selection=f3,
                stage_access=access,
                surface_decision={
                    "selected_candidate_id": "C0",
                    "selected_run_id": "v9_lgb_native_replay",
                },
                root=ROOT,
                importance_loader=lambda _path: pd.DataFrame(),
            )


def test_cli_exposes_forward_and_diagnostics_actions_fail_closed(
    tmp_path: Path,
) -> None:
    import evaluate_gbdt_v9 as evaluator

    with pytest.raises(SystemExit):
        evaluator.main(["--stage", "diagnostics", "--root", str(ROOT)])

    forward = tmp_path / "forward.json"
    surface = tmp_path / "surface.json"
    with patch.object(
        evaluator, "_run_forward_cli", return_value={"status": "PASS"}, create=True
    ) as action:
        assert (
            evaluator.main(
                [
                    "--stage",
                    "forward-selection",
                    "--root",
                    str(ROOT),
                    "--surface-control-from",
                    str(surface),
                    "--report-dir",
                    str(tmp_path),
                ]
            )
            == 0
        )
        action.assert_called_once()

    with patch.object(
        evaluator, "_run_diagnostics_cli", return_value={"status": "PASS"}, create=True
    ) as action:
        assert (
            evaluator.main(
                [
                    "--stage",
                    "diagnostics",
                    "--root",
                    str(ROOT),
                    "--forward-selection",
                    str(forward),
                    "--surface-control-from",
                    str(surface),
                    "--report-dir",
                    str(tmp_path),
                ]
            )
            == 0
        )
        action.assert_called_once()


def test_diagnostics_cli_prepares_native_bundle_with_frozen_c0_schema(
    tmp_path: Path,
) -> None:
    import evaluate_gbdt_v9 as evaluator

    gate = evaluator._load_training_gate(ROOT)
    f2, f3, access = _forward_chain("C5")
    native = object()
    prepared_native = object()
    v9_bundle = object()
    candidate_artifact = object()
    control_artifact = object()
    external_frames = {"source": pd.DataFrame()}
    surface = {
        "selected_candidate_id": "C0",
        "selected_run_id": "v9_lgb_native_replay",
    }
    expected_native_schema = {
        target: materialize_v9_candidate_target_schema(
            gate.final_schema, "C0", target
        )
        for target in TARGETS
    }

    with (
        patch.object(
            evaluator,
            "load_forward_selection",
            return_value=(f2, f3, access, {}),
        ),
        patch.object(evaluator, "_decision_payload", return_value=surface),
        patch.object(
            evaluator,
            "_candidate_artifact_from_layout",
            side_effect=(candidate_artifact, control_artifact),
        ),
        patch.object(evaluator, "_load_training_gate", return_value=gate),
        patch.object(evaluator, "build_feature_bundle", return_value=native),
        patch.object(
            evaluator,
            "_prepare_native_v9_bundle",
            return_value=prepared_native,
            create=True,
        ) as prepare_native,
        patch.object(
            evaluator,
            "_load_external_source_frames",
            return_value=external_frames,
        ),
        patch.object(evaluator, "build_v9_bundle", return_value=v9_bundle) as build,
        patch.object(
            evaluator,
            "write_standalone_diagnostics",
            return_value={"status": "PASS"},
        ) as write,
    ):
        result = evaluator._run_diagnostics_cli(
            tmp_path / "forward.json",
            tmp_path / "surface.json",
            root=ROOT,
            artifact_root=tmp_path / "artifacts",
            report_dir=tmp_path / "reports",
        )

    assert result == {"status": "PASS"}
    prepare_native.assert_called_once_with(native, expected_native_schema)
    build.assert_called_once_with(
        prepared_native,
        gate.catalog.by_id("C5"),
        external_frames,
        gate.source_manifest,
    )
    write.assert_called_once()


def _surface_rows(*, improved: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    anchor_rows: list[dict[str, object]] = []
    control_rows: list[dict[str, object]] = []
    for target in TARGETS:
        fold_id = "G3-F1" if target == "kpx_group_3" else "G12-F1"
        for offset, anchor_prediction in enumerate((9_000.0, 11_000.0)):
            timestamp = pd.Timestamp("2023-07-01") + pd.Timedelta(hours=offset)
            common = {
                "target": target,
                "fold_id": fold_id,
                "forecast_kst_dtm": timestamp,
                "actual": 10_000.0,
                "capacity": 21_000.0 if target == "kpx_group_3" else 21_600.0,
            }
            anchor_rows.append({**common, "prediction": anchor_prediction})
            control_prediction = 10_000.0 if improved else anchor_prediction
            control_rows.append({**common, "prediction": control_prediction})
    return pd.DataFrame(anchor_rows), pd.DataFrame(control_rows)


def _replay_rows() -> pd.DataFrame:
    rows = []
    for offset, prediction in enumerate((4_000.0, 6_000.0, 8_000.0, 10_000.0)):
        rows.append(
            {
                "target": "kpx_group_1",
                "fold_id": "G12-F1",
                "forecast_kst_dtm": pd.Timestamp("2023-01-01")
                + pd.Timedelta(hours=offset),
                "actual": 8_000.0,
                "prediction": prediction,
                "capacity": 21_600.0,
            }
        )
    return pd.DataFrame(rows)


def _frozen_candidate(run_id: str) -> dict[str, object]:
    return {
        "run_id": run_id,
        "family": "lightgbm",
        "objective": "regression_l1",
        "feature_family": "spatial_full_hardened",
        "max_estimators": 1400,
        "learning_rate": 0.035,
        "policy": {"kind": "mixed", "alpha": 2.25, "beta": 0.25},
        "reference_run_id": None,
        "regularization_profile": "default",
        "clip_policy": "capacity",
    }


def _replay_config(*, anchor: bool) -> dict[str, object]:
    return {
        "fold_schema_version": "rolling_3fold_v3_frozen",
        "fold_schema_fingerprint": fold_schema_fingerprint(),
        "feature_schema_hashes": {
            "kpx_group_1": "1" * 64,
            "kpx_group_2": "2" * 64,
            "kpx_group_3": "3" * 64,
        },
        "candidate": _frozen_candidate(
            "lgb_spatial_l1_mixed_a225_b025_v3"
            if anchor
            else "v9_lgb_native_replay"
        ),
        "random_state" if anchor else "seed": 42,
    }


def test_replay_parity_labels_exact_and_compatibility_passes_separately() -> None:
    anchor = _replay_rows()
    replay = anchor.copy()
    replay["prediction"] += np.array([1.0, -1.0, 1.0, -1.0])

    result = replay_parity(
        anchor,
        replay,
        _replay_config(anchor=True),
        _replay_config(anchor=False),
    )

    assert result["status"] == "PASS"
    assert result["compatibility_status"] == "PASS"
    assert result["classification"] == "COMPATIBILITY_REPLAY"
    assert result["exact_deterministic_status"] == "NOT_EXACT"
    assert result["closure_state"] is None
    assert result["metrics"]["correlation"] >= 0.999
    assert result["metrics"]["mean_absolute_delta_capacity"] <= 0.001
    assert all(result["gates"].values())


def test_replay_parity_reports_exact_deterministic_replay() -> None:
    anchor = _replay_rows()
    config = {
        **_replay_config(anchor=True),
        "exact_replay_thresholds": {"prediction_atol_kwh": 1e-9},
    }
    replay_config = {
        **_replay_config(anchor=False),
        "exact_replay_thresholds": {"prediction_atol_kwh": 1e-9},
    }

    result = replay_parity(anchor, anchor.copy(), config, replay_config)

    assert result["status"] == "PASS"
    assert result["classification"] == "EXACT_DETERMINISTIC_REPLAY"
    assert result["exact_deterministic_status"] == "PASS"
    assert result["exact_thresholds"] == {"prediction_atol_kwh": 1e-9}


@pytest.mark.parametrize("failure", ["key", "actual", "feature_hash", "prediction"])
def test_replay_failure_closes_native_replay(failure: str) -> None:
    anchor = _replay_rows()
    replay = anchor.copy()
    anchor_config = _replay_config(anchor=True)
    replay_config = _replay_config(anchor=False)
    if failure == "key":
        replay.loc[0, "forecast_kst_dtm"] += pd.Timedelta(hours=1)
    elif failure == "actual":
        replay.loc[0, "actual"] += 1.0
    elif failure == "feature_hash":
        replay_config["feature_schema_hashes"] = {"kpx_group_1": "changed"}
    else:
        replay.loc[0, "prediction"] += 500.0

    result = replay_parity(
        anchor,
        replay,
        anchor_config,
        replay_config,
    )

    assert result["status"] == "FAIL"
    assert result["compatibility_status"] == "FAIL"
    assert result["closure_state"] == "CLOSED_NATIVE_REPLAY_FAILED"


@pytest.mark.parametrize(
    "mutator",
    [
        lambda anchor, replay: anchor.pop("candidate"),
        lambda anchor, replay: replay.update(fold_schema_fingerprint="wrong"),
        lambda anchor, replay: replay.update(
            feature_schema_hashes={"kpx_group_1": "1" * 64}
        ),
        lambda anchor, replay: replay["candidate"].update(
            run_id="v9_lgb_official_only_control"
        ),
        lambda anchor, replay: replay.update(seed="7"),
    ],
)
def test_replay_parity_rejects_absent_or_malformed_config_evidence(mutator) -> None:
    anchor = _replay_config(anchor=True)
    replay = _replay_config(anchor=False)
    mutator(anchor, replay)

    result = replay_parity(_replay_rows(), _replay_rows(), anchor, replay)

    assert result["status"] == "FAIL"
    assert "config" in result["failure_reason"] or "identity" in result[
        "failure_reason"
    ]


def test_surface_selection_recomputes_pooled_rows_and_selects_c1_only_if_all_gates_pass() -> None:
    c0, c1 = _surface_rows(improved=True)

    decision = select_training_surface(c0, c1, CONTRACT)

    assert decision["status"] == "SELECT_C1_TRAINING_SURFACE"
    assert decision["selected_candidate_id"] == "C1"
    assert decision["selected_run_id"] == "v9_lgb_official_only_control"
    assert decision["metrics"]["C0"] == summarize_official_metrics(c0)
    assert decision["metrics"]["C1"] == summarize_official_metrics(c1)
    assert all(decision["gates"].values())
    assert decision["config_sha256"] == canonical_sha256(decision)


def test_surface_volume_ratio_uses_only_exact_shared_official_rows() -> None:
    c0, c1 = _surface_rows(improved=True)
    nonofficial = c0.iloc[[0]].copy()
    nonofficial["forecast_kst_dtm"] = pd.Timestamp("2023-08-01")
    nonofficial["actual"] = 0.0
    nonofficial["prediction"] = 0.0
    c0 = pd.concat([c0, nonofficial], ignore_index=True)
    c1_nonofficial = nonofficial.copy()
    c1_nonofficial["prediction"] = c1_nonofficial["capacity"]
    c1 = pd.concat([c1, c1_nonofficial], ignore_index=True)

    decision = select_training_surface(c0, c1, CONTRACT)

    assert decision["status"] == "SELECT_C1_TRAINING_SURFACE"
    assert decision["prediction_volume_ratio"] == pytest.approx(1.0)


def test_surface_selection_rejects_empty_official_cohort() -> None:
    c0, c1 = _surface_rows(improved=True)
    c0["actual"] = 0.0
    c1["actual"] = 0.0

    with pytest.raises(ValueError, match="official"):
        select_training_surface(c0, c1, CONTRACT)


def test_surface_selection_retains_c0_when_any_guard_fails() -> None:
    c0, c1 = _surface_rows(improved=True)
    c1.loc[c1["target"].eq("kpx_group_3"), "prediction"] = 21_000.0

    decision = select_training_surface(c0, c1, CONTRACT)

    assert decision["status"] == "RETAIN_C0_TRAINING_SURFACE"
    assert decision["selected_candidate_id"] == "C0"
    assert decision["selected_run_id"] == "v9_lgb_native_replay"
    assert decision["gates"]["worst_target"] is False


def test_surface_selection_requires_exact_canonical_key_and_actual_parity() -> None:
    c0, c1 = _surface_rows(improved=True)
    c1.loc[0, "actual"] += 1.0

    with pytest.raises(ValueError, match="actual parity"):
        select_training_surface(c0, c1, CONTRACT)


def test_surface_selection_rejects_non_f1_or_duplicate_rows() -> None:
    c0, c1 = _surface_rows(improved=True)
    c1.loc[0, "fold_id"] = "G12-F2"
    with pytest.raises(ValueError, match="F1"):
        select_training_surface(c0, c1, CONTRACT)

    duplicate = pd.concat([c0, c0.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate"):
        select_training_surface(duplicate, c1, CONTRACT)


def test_surface_selection_rejects_predictions_outside_capacity_clip() -> None:
    c0, c1 = _surface_rows(improved=True)
    c1.loc[0, "prediction"] = 30_000.0

    with pytest.raises(ValueError, match="clip|capacity"):
        select_training_surface(c0, c1, CONTRACT)


def test_selected_surface_control_rejects_unsigned_or_closed_decisions(
    tmp_path: Path,
) -> None:
    c0, c1 = _surface_rows(improved=True)
    decision = select_training_surface(c0, c1, CONTRACT)
    decision["config_sha256"] = "tampered"
    with pytest.raises(ValueError, match="hash"):
        train_selected_surface_control(decision, ["F2"], ROOT, tmp_path)

    closed = {
        "version": "gbdt_v9_surface_decision_v1",
        "status": "CLOSED_NATIVE_REPLAY_FAILED",
        "config_sha256": "",
    }
    closed["config_sha256"] = canonical_sha256(closed)
    with pytest.raises(PermissionError, match="replay"):
        train_selected_surface_control(closed, ["F2"], ROOT, tmp_path)


def _authorized_surface_decision() -> dict[str, object]:
    c0, c1 = _surface_rows(improved=True)
    decision = select_training_surface(c0, c1, CONTRACT)
    decision["replay"] = replay_parity(
        _replay_rows(),
        _replay_rows(),
        _replay_config(anchor=True),
        _replay_config(anchor=False),
    )
    decision["config_sha256"] = canonical_sha256(decision)
    return decision


def test_surface_authorization_rejects_synthetic_decision_without_f1_artifact_refs(
    tmp_path: Path,
) -> None:
    decision = _authorized_surface_decision()

    with patch("evaluate_gbdt_v9.train_v9_candidate") as trainer:
        with pytest.raises((ValueError, PermissionError), match="artifact|evidence"):
            train_selected_surface_control(decision, ["F2"], ROOT, tmp_path)
        trainer.assert_not_called()


@pytest.mark.parametrize(
    "mutator",
    [
        lambda decision: decision.update(
            status="RETAIN_C0_TRAINING_SURFACE",
            selected_candidate_id="C1",
            selected_run_id="v9_lgb_official_only_control",
        ),
        lambda decision: decision.update(contract_sha256="0" * 64),
        lambda decision: decision.update(selection_partition="F2"),
        lambda decision: decision["surface_gate"].update(total_min=999.0),
        lambda decision: decision["deltas"].update(official_total=-1.0),
        lambda decision: decision["replay"].update(status="FAIL"),
    ],
)
def test_surface_authorization_rejects_semantically_conflicting_decisions(
    tmp_path: Path, mutator
) -> None:
    decision = _authorized_surface_decision()
    mutator(decision)
    decision["config_sha256"] = canonical_sha256(decision)

    with patch("evaluate_gbdt_v9.train_v9_candidate") as trainer:
        with pytest.raises((ValueError, PermissionError), match="surface|replay|contract"):
            train_selected_surface_control(decision, ["F2"], ROOT, tmp_path)
        trainer.assert_not_called()


def test_surface_decision_writer_refuses_overwrite(tmp_path: Path) -> None:
    import evaluate_gbdt_v9 as evaluator

    path = tmp_path / "gbdt_v9_surface_decision.json"
    path.write_text("existing\n", encoding="utf-8")
    with pytest.raises(FileExistsError, match="exists"):
        evaluator._atomic_json(_authorized_surface_decision(), path)
