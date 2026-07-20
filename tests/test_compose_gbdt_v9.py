from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import MappingProxyType, SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import compose_gbdt_v9 as composer
from compose_gbdt_v9 import (
    evaluate_portfolio_gate,
    load_frozen_portfolio_components,
    replace_lgb_slot_oof,
    replace_lgb_slot_test,
    write_portfolio_evidence,
)
from gbdt_v9 import canonical_sha256, load_v9_contract, load_v9_portfolio_contract
from train_gbdt_backbone_v3 import file_sha256
from validation_gbdt_v3 import CAPACITY_KWH, TARGET_COLS


ROOT = Path(__file__).resolve().parents[1]
CONTRACT = load_v9_contract(ROOT / "configs/gbdt_v9_contract.json")
PORTFOLIO_CONTRACT = load_v9_portfolio_contract(
    ROOT / "configs/gbdt_v9_portfolio_contract.json"
)
CAT_RUN_ID = "cat_group3_target_composed_v3"
XGB_RUN_ID = "xgb_group3_target_composed_v3"
LEGACY_MANIFEST_PATH = ROOT / "configs/gbdt_v9_legacy_portfolio_manifest.json"


@pytest.fixture(scope="module")
def frozen_components():
    return load_frozen_portfolio_components(PORTFOLIO_CONTRACT)


@pytest.fixture(scope="module")
def canonical_portfolio_rows(frozen_components):
    incumbent = frozen_components.oof_by_run[
        PORTFOLIO_CONTRACT.incumbent_lgb_run_id
    ]
    anchor = replace_lgb_slot_oof(
        frozen_components, incumbent, PORTFOLIO_CONTRACT
    )
    candidate = anchor.copy(deep=True)
    candidate["prediction"] = np.clip(
        anchor["prediction"].to_numpy(dtype=float)
        + 0.005
        * (
            anchor["actual"].to_numpy(dtype=float)
            - anchor["prediction"].to_numpy(dtype=float)
        ),
        0.0,
        anchor["capacity"].to_numpy(dtype=float),
    )
    return anchor, candidate


def test_load_frozen_components_requires_exact_oof_submission_and_actual_parity(
    frozen_components,
) -> None:
    anchor_oof = frozen_components.anchor_oof
    anchor_test = frozen_components.anchor_test

    assert set(frozen_components.oof_by_run) == set(PORTFOLIO_CONTRACT.components)
    assert set(frozen_components.test_by_run) == set(PORTFOLIO_CONTRACT.components)
    for run_id in PORTFOLIO_CONTRACT.components:
        component_oof = frozen_components.oof_by_run[run_id]
        component_test = frozen_components.test_by_run[run_id]
        assert component_oof.loc[:, frozen_components.oof_keys].equals(
            anchor_oof.loc[:, frozen_components.oof_keys]
        )
        np.testing.assert_array_equal(component_oof["actual"], anchor_oof["actual"])
        assert component_test.loc[:, frozen_components.test_keys].equals(
            anchor_test.loc[:, frozen_components.test_keys]
        )

    assert dict(frozen_components.lgb_slot_weights) == {
        "kpx_group_1": 0.2,
        "kpx_group_2": 0.5,
        "kpx_group_3": 0.05,
    }
    assert frozen_components.renormalization_allowed is False


def test_legacy_manifest_is_exact_self_hashed_and_binds_every_frozen_file() -> None:
    manifest = composer.load_legacy_portfolio_manifest(
        LEGACY_MANIFEST_PATH, PORTFOLIO_CONTRACT
    )

    assert manifest.config_sha256 == canonical_sha256(
        json.loads(LEGACY_MANIFEST_PATH.read_text(encoding="utf-8"))
    )
    assert set(manifest.artifacts) == {
        "anchor_oof",
        "anchor_test",
        *{
            f"{run_id}_{kind}"
            for run_id in PORTFOLIO_CONTRACT.components
            for kind in ("oof", "test")
        },
    }
    for artifact in manifest.artifacts.values():
        path = ROOT / artifact.logical_path
        assert artifact.sha256 == file_sha256(path)
        assert path.resolve() in {
            (ROOT / artifact.resolved_repo_path).absolute(),
            (ROOT.parents[1] / artifact.resolved_repo_path).absolute(),
        }


def test_legacy_manifest_rejects_rehashed_path_or_identity_substitution(
    tmp_path: Path,
) -> None:
    payload = json.loads(LEGACY_MANIFEST_PATH.read_text(encoding="utf-8"))
    payload["artifacts"]["anchor_oof"] = dict(
        payload["artifacts"][f"{CAT_RUN_ID}_oof"]
    )
    payload["config_sha256"] = canonical_sha256(payload)
    forged = tmp_path / "forged_manifest.json"
    forged.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="frozen|identity|manifest"):
        composer.load_legacy_portfolio_manifest(forged, PORTFOLIO_CONTRACT)

    arbitrary_contract = replace(
        PORTFOLIO_CONTRACT,
        anchor_oof_path=str(tmp_path / "arbitrary.csv"),
    )
    with pytest.raises(ValueError, match="path|contract|manifest"):
        load_frozen_portfolio_components(arbitrary_contract)


def test_fixed_oof_replacement_uses_only_exact_target_lgb_slot_delta(
    frozen_components,
) -> None:
    incumbent = frozen_components.oof_by_run[
        PORTFOLIO_CONTRACT.incumbent_lgb_run_id
    ]
    candidate = incumbent.copy(deep=True)
    candidate["prediction"] = candidate["prediction"].to_numpy(dtype=float) * 0.99
    cat_before = frozen_components.oof_by_run[CAT_RUN_ID]["prediction"].to_numpy(
        copy=True
    )
    xgb_before = frozen_components.oof_by_run[XGB_RUN_ID]["prediction"].to_numpy(
        copy=True
    )

    composed = replace_lgb_slot_oof(
        frozen_components, candidate, PORTFOLIO_CONTRACT
    )

    weights = composed["target"].map(PORTFOLIO_CONTRACT.lgb_slot_weights).to_numpy()
    expected = (
        frozen_components.anchor_oof["prediction"].to_numpy(dtype=float)
        + weights
        * (
            candidate["prediction"].to_numpy(dtype=float)
            - incumbent["prediction"].to_numpy(dtype=float)
        )
    )
    np.testing.assert_array_equal(composed["prediction"], expected)
    np.testing.assert_array_equal(composed[f"{CAT_RUN_ID}_prediction"], cat_before)
    np.testing.assert_array_equal(composed[f"{XGB_RUN_ID}_prediction"], xgb_before)
    np.testing.assert_array_equal(
        frozen_components.oof_by_run[CAT_RUN_ID]["prediction"], cat_before
    )
    np.testing.assert_array_equal(
        frozen_components.oof_by_run[XGB_RUN_ID]["prediction"], xgb_before
    )
    assert composed.groupby("target")["lgb_slot_weight"].first().to_dict() == dict(
        PORTFOLIO_CONTRACT.lgb_slot_weights
    )


def test_fixed_test_replacement_preserves_keys_uses_exact_weights_and_never_writes(
    frozen_components,
) -> None:
    incumbent = frozen_components.test_by_run[
        PORTFOLIO_CONTRACT.incumbent_lgb_run_id
    ]
    candidate = incumbent.copy(deep=True)
    for target in TARGET_COLS:
        candidate[target] = candidate[target].to_numpy(dtype=float) * 0.99

    composed = replace_lgb_slot_test(
        frozen_components, candidate, PORTFOLIO_CONTRACT
    )

    assert composed.loc[:, frozen_components.test_keys].equals(
        frozen_components.anchor_test.loc[:, frozen_components.test_keys]
    )
    assert list(composed.columns) == [*frozen_components.test_keys, *TARGET_COLS]
    for target in TARGET_COLS:
        expected = frozen_components.anchor_test[target].to_numpy(dtype=float) + float(
            PORTFOLIO_CONTRACT.lgb_slot_weights[target]
        ) * (
            candidate[target].to_numpy(dtype=float)
            - incumbent[target].to_numpy(dtype=float)
        )
        np.testing.assert_array_equal(composed[target], expected)


def test_fixed_replacement_rejects_key_actual_weight_or_clip_drift(
    frozen_components,
) -> None:
    incumbent_oof = frozen_components.oof_by_run[
        PORTFOLIO_CONTRACT.incumbent_lgb_run_id
    ]
    key_drift = incumbent_oof.copy(deep=True)
    key_drift.loc[0, "forecast_kst_dtm"] += pd.Timedelta(hours=1)
    with pytest.raises(ValueError, match="keys"):
        replace_lgb_slot_oof(frozen_components, key_drift, PORTFOLIO_CONTRACT)

    actual_drift = incumbent_oof.copy(deep=True)
    actual_drift.loc[0, "actual"] += 1.0
    with pytest.raises(ValueError, match="actual"):
        replace_lgb_slot_oof(frozen_components, actual_drift, PORTFOLIO_CONTRACT)

    unclipped = incumbent_oof.copy(deep=True)
    unclipped.loc[unclipped["target"].eq("kpx_group_1"), "prediction"] = 21_601.0
    with pytest.raises(ValueError, match="capacity|clip"):
        replace_lgb_slot_oof(frozen_components, unclipped, PORTFOLIO_CONTRACT)

    renormalized = replace(PORTFOLIO_CONTRACT, renormalization_allowed=True)
    with pytest.raises(ValueError, match="renormalization"):
        replace_lgb_slot_oof(frozen_components, incumbent_oof, renormalized)

    incumbent_test = frozen_components.test_by_run[
        PORTFOLIO_CONTRACT.incumbent_lgb_run_id
    ]
    test_key_drift = incumbent_test.copy(deep=True)
    test_key_drift.loc[0, "forecast_id"] = "wrong"
    with pytest.raises(ValueError, match="keys"):
        replace_lgb_slot_test(
            frozen_components, test_key_drift, PORTFOLIO_CONTRACT
        )


def test_fixed_replacement_rejects_mutated_cat_or_xgb_component_arrays(
    frozen_components,
) -> None:
    incumbent_oof = frozen_components.oof_by_run[
        PORTFOLIO_CONTRACT.incumbent_lgb_run_id
    ]
    tampered_oof = dict(frozen_components.oof_by_run)
    tampered_oof[CAT_RUN_ID] = tampered_oof[CAT_RUN_ID].copy(deep=True)
    tampered_oof[CAT_RUN_ID].loc[0, "prediction"] += 1.0
    tampered_oof_components = replace(
        frozen_components, oof_by_run=tampered_oof
    )
    with pytest.raises(ValueError, match="identity"):
        replace_lgb_slot_oof(
            tampered_oof_components, incumbent_oof, PORTFOLIO_CONTRACT
        )

    incumbent_test = frozen_components.test_by_run[
        PORTFOLIO_CONTRACT.incumbent_lgb_run_id
    ]
    tampered_test = dict(frozen_components.test_by_run)
    tampered_test[XGB_RUN_ID] = tampered_test[XGB_RUN_ID].copy(deep=True)
    tampered_test[XGB_RUN_ID].loc[0, "kpx_group_1"] += 1.0
    tampered_test_components = replace(
        frozen_components, test_by_run=tampered_test
    )
    with pytest.raises(ValueError, match="identity"):
        replace_lgb_slot_test(
            tampered_test_components, incumbent_test, PORTFOLIO_CONTRACT
        )


def test_component_identity_rejects_weight_compensating_cat_xgb_drift(
    frozen_components,
) -> None:
    incumbent = frozen_components.oof_by_run[
        PORTFOLIO_CONTRACT.incumbent_lgb_run_id
    ]
    tampered = dict(frozen_components.oof_by_run)
    tampered[CAT_RUN_ID] = tampered[CAT_RUN_ID].copy(deep=True)
    tampered[XGB_RUN_ID] = tampered[XGB_RUN_ID].copy(deep=True)
    g1 = tampered[CAT_RUN_ID]["target"].eq("kpx_group_1")
    tampered[CAT_RUN_ID].loc[g1, "prediction"] += 1.0
    # G1 weights are Cat 0.7 and XGB 0.1, so this preserves the weighted sum.
    tampered[XGB_RUN_ID].loc[g1, "prediction"] -= 7.0
    compensated = replace(frozen_components, oof_by_run=tampered)

    with pytest.raises(ValueError, match="identity|fingerprint|manifest"):
        replace_lgb_slot_oof(compensated, incumbent, PORTFOLIO_CONTRACT)


def _move_toward_actual(
    anchor: pd.DataFrame,
    factor: float,
    mask: pd.Series | None = None,
) -> pd.DataFrame:
    candidate = anchor.copy(deep=True)
    selected = pd.Series(True, index=candidate.index) if mask is None else mask
    candidate.loc[selected, "prediction"] = (
        anchor.loc[selected, "prediction"].to_numpy(dtype=float)
        + factor
        * (
            anchor.loc[selected, "actual"].to_numpy(dtype=float)
            - anchor.loc[selected, "prediction"].to_numpy(dtype=float)
        )
    )
    candidate["prediction"] = np.clip(
        candidate["prediction"], 0.0, candidate["capacity"]
    )
    return candidate


def test_portfolio_gate_uses_f2_f3_primary_and_all_six_history_cohorts(
    canonical_portfolio_rows,
) -> None:
    anchor, candidate = canonical_portfolio_rows
    decision = evaluate_portfolio_gate(anchor, candidate, CONTRACT)

    assert decision["status"] == "PROMOTE_V9_LGB_SLOT"
    assert all(decision["gates"].values())
    assert decision["selection_partitions"] == ("F2", "F3")
    assert decision["metric_combination"] == "POOLED_CANONICAL_ROWS"
    assert decision["portfolio_gate"] == dict(CONTRACT.portfolio_gate)
    assert set(decision["hard_cohort_deltas"]) == set(composer.FROZEN_HARD_COHORTS)
    assert "g3_2023_11" in decision["hard_cohort_deltas"]
    assert decision["fold_deltas"]["F2"]["official_score_delta"] >= 0.0
    assert decision["fold_deltas"]["F3"]["official_score_delta"] >= 0.0
    assert decision["pooled_delta"]["official_score_delta"] >= 0.0003
    assert decision["pooled_delta"]["official_ficr_delta"] >= 0.0
    assert min(decision["target_deltas"].values()) >= -0.0005
    assert min(decision["hard_cohort_deltas"].values()) >= -0.0010
    assert decision["pooled_delta"]["prediction_volume_abs_shift"] <= 0.05

    nonhard_f1 = candidate["fold_id"].str.endswith("-F1") & ~(
        candidate["target"].eq("kpx_group_3")
        & candidate["forecast_kst_dtm"].dt.strftime("%Y-%m").eq("2023-11")
    )
    descriptive_drift = candidate.copy(deep=True)
    descriptive_drift.loc[nonhard_f1, "prediction"] = 0.0
    drifted = evaluate_portfolio_gate(anchor, descriptive_drift, CONTRACT)
    assert drifted["fold_deltas"] == decision["fold_deltas"]
    assert drifted["pooled_delta"] == decision["pooled_delta"]
    assert drifted["hard_cohort_deltas"] == decision["hard_cohort_deltas"]
    assert (
        drifted["full_history_descriptive_delta"]
        != decision["full_history_descriptive_delta"]
    )


def test_portfolio_gate_requires_exact_complete_frozen_keys_and_calendars(
    canonical_portfolio_rows,
) -> None:
    anchor, candidate = canonical_portfolio_rows
    missing_anchor = anchor.drop(index=anchor.index[0]).reset_index(drop=True)
    missing_candidate = candidate.drop(index=candidate.index[0]).reset_index(drop=True)
    with pytest.raises(ValueError, match="canonical|population|keys"):
        evaluate_portfolio_gate(missing_anchor, missing_candidate, CONTRACT)

    shifted_anchor = anchor.copy(deep=True)
    shifted_candidate = candidate.copy(deep=True)
    shifted_anchor.loc[0, "forecast_kst_dtm"] += pd.Timedelta(hours=1)
    shifted_candidate.loc[0, "forecast_kst_dtm"] += pd.Timedelta(hours=1)
    with pytest.raises(ValueError, match="canonical|calendar|keys"):
        evaluate_portfolio_gate(shifted_anchor, shifted_candidate, CONTRACT)

    wrong_fold_anchor = anchor.copy(deep=True)
    wrong_fold_candidate = candidate.copy(deep=True)
    wrong_fold_anchor.loc[0, "fold_id"] = "G12-F2"
    wrong_fold_candidate.loc[0, "fold_id"] = "G12-F2"
    with pytest.raises(ValueError, match="canonical|calendar|keys|fold"):
        evaluate_portfolio_gate(wrong_fold_anchor, wrong_fold_candidate, CONTRACT)


@pytest.mark.parametrize(
    "failed_gate",
    [
        "f2_total",
        "f3_total",
        "pooled_total",
        "pooled_ficr",
        "worst_target",
        "worst_hard_cohort",
        "volume",
    ],
)
def test_standalone_winner_closes_when_any_portfolio_guard_misses(
    failed_gate: str, canonical_portfolio_rows
) -> None:
    anchor, passing = canonical_portfolio_rows
    candidate = passing.copy(deep=True)
    away = _move_toward_actual(anchor, -0.005)
    if failed_gate == "f2_total":
        mask = candidate["fold_id"].str.endswith("-F2")
        candidate.loc[mask, "prediction"] = away.loc[mask, "prediction"]
    elif failed_gate in {"f3_total", "pooled_ficr"}:
        mask = candidate["fold_id"].str.endswith("-F3")
        candidate.loc[mask, "prediction"] = away.loc[mask, "prediction"]
    elif failed_gate == "pooled_total":
        candidate = _move_toward_actual(anchor, 0.0001)
    elif failed_gate == "worst_target":
        mask = candidate["target"].eq("kpx_group_3")
        candidate.loc[mask, "prediction"] = away.loc[mask, "prediction"]
    elif failed_gate == "worst_hard_cohort":
        month = candidate["forecast_kst_dtm"].dt.strftime("%Y-%m")
        mask = candidate["target"].eq("kpx_group_1") & month.eq("2023-12")
        hard_away = _move_toward_actual(anchor, -0.02)
        candidate.loc[mask, "prediction"] = hard_away.loc[mask, "prediction"]
    else:
        mask = candidate["fold_id"].str.endswith(("-F2", "-F3"))
        candidate.loc[mask, "prediction"] = (
            candidate.loc[mask, "capacity"].to_numpy(dtype=float) * 0.95
        )

    decision = evaluate_portfolio_gate(anchor, candidate, CONTRACT)

    assert decision["status"] == "CLOSED_NO_ENSEMBLE_GAIN"
    assert decision["gates"][failed_gate] is False


def test_portfolio_gate_rejects_actual_or_unclipped_rows(
    canonical_portfolio_rows,
) -> None:
    anchor, candidate = canonical_portfolio_rows
    actual_drift = candidate.copy(deep=True)
    actual_drift.loc[0, "actual"] += 1.0
    with pytest.raises(ValueError, match="actual"):
        evaluate_portfolio_gate(anchor, actual_drift, CONTRACT)

    unclipped = candidate.copy(deep=True)
    unclipped.loc[0, "prediction"] = unclipped.loc[0, "capacity"] + 1.0
    with pytest.raises(ValueError, match="clip|capacity"):
        evaluate_portfolio_gate(anchor, unclipped, CONTRACT)


def test_writer_recomputes_decision_and_enforces_canonical_destinations(
    tmp_path: Path, canonical_portfolio_rows
) -> None:
    anchor, candidate = canonical_portfolio_rows
    decision = evaluate_portfolio_gate(anchor, candidate, CONTRACT)
    decision.update(
        {
            "selected_candidate_id": "C2",
            "selected_candidate_run_id": "v9_lgb_kma_compact",
            "selected_parent_id": "C2",
            "selected_parent_run_id": "v9_lgb_kma_compact",
            "candidate_policy": "DIRECT_SELECTED_PARENT",
            "candidate_lineage_sha256": canonical_sha256(
                {
                    "candidate_id": "C2",
                    "candidate_run_id": "v9_lgb_kma_compact",
                    "policy": "DIRECT_SELECTED_PARENT",
                }
            ),
        }
    )
    row_path = (
        tmp_path
        / "reports/artifacts/gbdt_v9_portfolio/portfolio_rows.parquet"
    )
    report_dir = tmp_path / "reports/analysis_runs"
    summary_path = report_dir / "gbdt_v9_portfolio_metrics.csv"

    summary = write_portfolio_evidence(
        candidate,
        decision,
        row_path,
        summary_path,
        root=tmp_path,
        report_dir=report_dir,
    )

    pd.testing.assert_frame_equal(pd.read_parquet(row_path), candidate)
    pd.testing.assert_frame_equal(pd.read_csv(summary_path), summary)
    assert set(summary["scope"]) == {"FOLD", "POOLED", "TARGET", "HARD_COHORT"}
    assert summary["candidate_rows_sha256"].nunique() == 1
    assert summary["candidate_rows_sha256"].iat[0] == decision[
        "candidate_rows_sha256"
    ]
    assert tuple(summary.columns) == composer.PORTFOLIO_SUMMARY_COLUMNS
    manifest_path = report_dir / "gbdt_v9_portfolio_summary.json"
    assert manifest_path.is_file()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["version"] == "gbdt_v9_portfolio_summary_v1"
    assert manifest["config_sha256"] == canonical_sha256(manifest)
    assert manifest["status"] == decision["status"]
    assert manifest["selected_candidate_id"] == "C2"
    assert manifest["selected_candidate_run_id"] == "v9_lgb_kma_compact"
    assert manifest["candidate_lineage_sha256"] == decision[
        "candidate_lineage_sha256"
    ]
    assert manifest["summary"]["sha256"] == file_sha256(summary_path)
    assert manifest["summary"]["columns"] == list(
        composer.PORTFOLIO_SUMMARY_COLUMNS
    )
    assert manifest["rows"]["sha256"] == file_sha256(row_path)

    changed_rows = candidate.copy(deep=True)
    changed_rows.loc[0, "prediction"] += 1.0
    with pytest.raises(ValueError, match="decision|content|signature"):
        write_portfolio_evidence(
            changed_rows,
            decision,
            row_path,
            summary_path,
            root=tmp_path,
            report_dir=report_dir,
        )

    changed_decision = dict(decision)
    changed_decision["pooled_delta"] = dict(decision["pooled_delta"])
    changed_decision["pooled_delta"]["official_score_delta"] += 1.0
    with pytest.raises(ValueError, match="decision|metric|signature"):
        write_portfolio_evidence(
            candidate,
            changed_decision,
            row_path,
            summary_path,
            root=tmp_path,
            report_dir=report_dir,
        )

    with pytest.raises(ValueError, match="canonical|destination|parquet|summary"):
        write_portfolio_evidence(
            candidate,
            decision,
            summary_path,
            row_path,
            root=tmp_path,
            report_dir=report_dir,
        )

    alternate_report_dir = tmp_path / "reports/alternate_analysis"
    with pytest.raises(ValueError, match="canonical|analysis_runs|report"):
        write_portfolio_evidence(
            candidate,
            decision,
            row_path,
            alternate_report_dir / "gbdt_v9_portfolio_metrics.csv",
            root=tmp_path,
            report_dir=alternate_report_dir,
        )


def test_writer_rejects_symlinked_destination_components(
    tmp_path: Path, canonical_portfolio_rows
) -> None:
    anchor, candidate = canonical_portfolio_rows
    decision = evaluate_portfolio_gate(anchor, candidate, CONTRACT)
    outside = tmp_path / "outside"
    outside.mkdir()
    (tmp_path / "reports").symlink_to(outside, target_is_directory=True)
    row_path = (
        tmp_path
        / "reports/artifacts/gbdt_v9_portfolio/portfolio_rows.parquet"
    )
    report_dir = tmp_path / "reports/analysis_runs"

    with pytest.raises(ValueError, match="symbolic|symlink|destination"):
        write_portfolio_evidence(
            candidate,
            decision,
            row_path,
            report_dir / "gbdt_v9_portfolio_metrics.csv",
            root=tmp_path,
            report_dir=report_dir,
        )


def test_signed_history_uses_the_canonical_target_then_fold_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    folds = composer.rolling_fold_definitions()
    labels = pd.DataFrame(
        {
            "forecast_kst_dtm": sorted({fold.valid_start for fold in folds}),
            **{target: 1.0 for target in TARGET_COLS},
        }
    )
    monkeypatch.setattr(composer, "_current_training_labels", lambda _root: labels)
    monkeypatch.setattr(
        composer,
        "fold_masks",
        lambda current, fold: (
            pd.Series(False, index=current.index),
            current["forecast_kst_dtm"].eq(fold.valid_start),
        ),
    )

    def signed_artifact(
        _artifact_root,
        _candidate_id,
        target,
        _stage,
        *,
        root,
        expected_keys,
        surface_decision,
    ):
        del root, surface_decision
        return expected_keys.assign(
            actual=1.0,
            prediction=1.0,
            capacity=float(CAPACITY_KWH[target]),
        )

    monkeypatch.setattr(composer, "load_v9_fold_artifact", signed_artifact)
    history = composer._load_signed_history(
        Path("artifacts"),
        "C2",
        root=ROOT,
        surface_decision={},
    )

    assert list(
        history.loc[:, ["target", "fold_id"]]
        .drop_duplicates()
        .itertuples(index=False, name=None)
    ) == [
        (target, f"{'G3' if target == 'kpx_group_3' else 'G12'}-{stage}")
        for target in TARGET_COLS
        for stage in ("F1", "F2", "F3")
    ]


def test_standalone_failure_closes_before_portfolio_evaluation_and_is_persistable(
    tmp_path: Path,
    canonical_portfolio_rows,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    anchor, passing_portfolio = canonical_portfolio_rows
    control_lgb = anchor.loc[
        :, ["target", "fold_id", "forecast_kst_dtm", "actual", "capacity"]
    ].copy()
    control_lgb["prediction"] = anchor["candidate_lgb_prediction"].to_numpy(
        dtype=float
    )
    failing_lgb = control_lgb.copy(deep=True)
    failing_lgb["prediction"] = np.clip(
        control_lgb["prediction"].to_numpy(dtype=float)
        - 0.005
        * (
            control_lgb["actual"].to_numpy(dtype=float)
            - control_lgb["prediction"].to_numpy(dtype=float)
        ),
        0.0,
        control_lgb["capacity"].to_numpy(dtype=float),
    )

    def portfolio_must_not_run(*_args, **_kwargs):
        raise AssertionError("portfolio gate ran after standalone failure")

    rows = passing_portfolio.copy(deep=True)
    rows["candidate_lgb_prediction"] = failing_lgb["prediction"].to_numpy()
    rows["selected_control_lgb_prediction"] = control_lgb[
        "prediction"
    ].to_numpy()
    rows["selected_control_portfolio_prediction"] = anchor[
        "prediction"
    ].to_numpy()
    identity = {
        "selected_candidate_id": "C4",
        "selected_candidate_run_id": "v9_lgb_full_source",
        "selected_parent_id": "C4",
        "selected_parent_run_id": "v9_lgb_full_source",
        "candidate_policy": "FROZEN_SELECTED_PARENT_F1_F2_F3",
        "candidate_lineage_sha256": "a" * 64,
    }
    for field, value in identity.items():
        rows[field] = value
    monkeypatch.setattr(composer, "evaluate_portfolio_gate", portfolio_must_not_run)
    decision = composer.evaluate_composition_gate(
        anchor,
        rows,
        failing_lgb,
        control_lgb,
        CONTRACT,
    )
    decision.update(identity)

    assert decision["status"] == "CLOSED_NO_ENSEMBLE_GAIN"
    assert decision["closure_reason"] == "STANDALONE_GATE_FAILED"
    assert decision["portfolio_evaluated"] is False
    assert decision["standalone_gate"]["status"] == "FAIL"

    report_dir = tmp_path / "reports/analysis_runs"
    summary = write_portfolio_evidence(
        rows,
        decision,
        tmp_path / composer.LOCAL_PORTFOLIO_ROWS_RELATIVE,
        report_dir / composer.PORTFOLIO_SUMMARY_NAME,
        root=tmp_path,
        report_dir=report_dir,
    )
    assert set(summary["closure_reason"]) == {"STANDALONE_GATE_FAILED"}
    assert set(summary["portfolio_evaluated"]) == {False}


def _write_c6_policy_evidence(
    output_root: Path,
    *,
    authorization_sha256: str,
    parent_id: str,
    primary_signature_sha256: str,
    parent_f3: pd.DataFrame,
    primary_f3: pd.DataFrame,
    persisted_ablated_f3: pd.DataFrame,
    descriptive_ablated_f3: pd.DataFrame | None = None,
) -> tuple[dict[str, object], dict[str, object], dict[str, object]]:
    import train_gbdt_v9 as trainer

    parent_rows = parent_f3.assign(candidate_id=parent_id)
    parent_rows.attrs["canonical_parent_keys"] = parent_rows.loc[
        :, ["target", "fold_id", "forecast_kst_dtm"]
    ].copy(deep=True)
    parent_rows.attrs["signed_artifact_signatures"] = ["b" * 64] * 3
    descriptive = (
        persisted_ablated_f3
        if descriptive_ablated_f3 is None
        else descriptive_ablated_f3
    )
    recomputed = trainer.classify_mos_availability_ablation_evidence(
        parent_rows,
        primary_f3,
        descriptive,
        CONTRACT,
    )
    ablation: dict[str, object] = {
        **recomputed,
        "authorization_sha256": authorization_sha256,
        "removed_columns": ["quality_flag"],
        "removed_columns_by_target": {
            target: ["quality_flag"] for target in TARGET_COLS
        },
        "primary_signature_sha256": primary_signature_sha256,
    }
    artifact_dir = output_root / "gbdt_v9_c6_availability_ablated"
    model_dir = artifact_dir / "model"
    model_dir.mkdir(parents=True)
    prediction_path = artifact_dir / "prediction.parquet"
    persisted_ablated_f3.to_parquet(prediction_path, index=False)
    model_hashes: dict[str, str] = {}
    for target in TARGET_COLS:
        model_path = model_dir / f"{target}.txt"
        model_path.write_text(f"signed {target} ablation model\n", encoding="utf-8")
        model_hashes[target] = file_sha256(model_path)
    catalog = json.loads(
        (ROOT / "configs/gbdt_v9_candidate_catalog.json").read_text(
            encoding="utf-8"
        )
    )
    final_schema = json.loads(
        (ROOT / "configs/gbdt_v9_final_feature_schema.json").read_text(
            encoding="utf-8"
        )
    )
    signature: dict[str, object] = {
        "version": "gbdt_v9_c6_ablation_variant_v1",
        "variant": "availability_ablated",
        "authorization_sha256": authorization_sha256,
        "selected_parent_id": parent_id,
        "actual_c6_identity_sha256": primary_signature_sha256,
        "contract_sha256": CONTRACT.config_sha256,
        "catalog_sha256": catalog["config_sha256"],
        "final_candidate_schema_sha256": final_schema["config_sha256"],
        "removed_columns": {
            target: ["quality_flag"] for target in TARGET_COLS
        },
        "selected_columns": {target: ["feature"] for target in TARGET_COLS},
        "prediction_sha256": file_sha256(prediction_path),
        "model_sha256": model_hashes,
    }
    signature["config_sha256"] = canonical_sha256(signature)
    (artifact_dir / "signature.json").write_text(
        json.dumps(signature), encoding="utf-8"
    )
    ablation["ablated_signature_sha256"] = signature["config_sha256"]
    ablation["config_sha256"] = canonical_sha256(ablation)
    pipeline: dict[str, object] = {
        "version": "gbdt_v9_c6_pipeline_v1",
        "candidate_id": "C6",
        "run_id": "v9_lgb_full_mos",
        "fold_artifacts": 3,
        "authorization_sha256": authorization_sha256,
        "selected_parent_id": parent_id,
        "fit_ledger": "reports/artifacts/gbdt_v9_c6_mos_state/ledger.json",
        "availability_ablation_sha256": ablation["config_sha256"],
    }
    pipeline["config_sha256"] = canonical_sha256(pipeline)
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "gbdt_v9_c6_availability_ablation.json").write_text(
        json.dumps(ablation), encoding="utf-8"
    )
    (output_root / "gbdt_v9_c6_pipeline.json").write_text(
        json.dumps(pipeline), encoding="utf-8"
    )
    return pipeline, ablation, signature


@pytest.mark.parametrize("promotion_eligible", [True, False])
def test_c6_policy_uses_actual_f3_only_when_authorized_and_ablation_eligible(
    tmp_path: Path,
    frozen_components,
    monkeypatch: pytest.MonkeyPatch,
    promotion_eligible: bool,
) -> None:
    parent_id = "C4"
    parent_run_id = "v9_lgb_full_source"
    parent = frozen_components.oof_by_run[
        PORTFOLIO_CONTRACT.incumbent_lgb_run_id
    ].copy(deep=True)
    c6_f3 = parent.loc[parent["fold_id"].str.endswith("-F3")].copy(deep=True)
    c6_f3["prediction"] = np.clip(
        c6_f3["prediction"]
        + 0.01 * (c6_f3["actual"] - c6_f3["prediction"]),
        0.0,
        c6_f3["capacity"],
    )
    c6_f3["candidate_id"] = "C6"
    identity = {
        "version": "gbdt_v9_actual_c6_f3_identity_v1",
        "authorization_sha256": "a" * 64,
        "selected_parent_id": parent_id,
        "candidate_id": "C6",
        "run_id": "v9_lgb_full_mos",
        "artifacts": {target: {"artifact_signature": target} for target in TARGET_COLS},
    }
    identity["config_sha256"] = canonical_sha256(identity)
    artifact_root = tmp_path / "reports/artifacts"
    (artifact_root / "gbdt_v9_v9_lgb_full_mos").mkdir(parents=True)
    output_root = artifact_root / "gbdt_v9_c6_mos"
    ablated_f3 = c6_f3.copy(deep=True)
    if not promotion_eligible:
        ablated_f3["prediction"] = 0.0
    pipeline, ablation, signature = _write_c6_policy_evidence(
        output_root,
        authorization_sha256="a" * 64,
        parent_id=parent_id,
        primary_signature_sha256=identity["config_sha256"],
        parent_f3=parent.loc[parent["fold_id"].str.endswith("-F3")],
        primary_f3=c6_f3,
        persisted_ablated_f3=ablated_f3,
    )
    authorization = SimpleNamespace(
        authorization_sha256="a" * 64,
        selected_parent_id=parent_id,
    )
    signed_parent = parent.loc[
        parent["fold_id"].str.endswith("-F3")
    ].assign(candidate_id=parent_id)
    signed_parent.attrs["canonical_parent_keys"] = signed_parent.loc[
        :, ["target", "fold_id", "forecast_kst_dtm"]
    ].copy(deep=True)
    signed_parent.attrs["signed_artifact_signatures"] = ["b" * 64] * 3
    import train_gbdt_v9 as trainer

    monkeypatch.setattr(
        trainer,
        "_load_signed_parent_f3",
        lambda _authorization: signed_parent,
    )
    monkeypatch.setattr(
        composer,
        "authorize_c6",
        lambda *_args, **_kwargs: authorization,
        raising=False,
    )
    monkeypatch.setattr(
        composer,
        "_load_strict_actual_c6_f3",
        lambda *_args, **_kwargs: (c6_f3, identity),
        raising=False,
    )

    resolved = composer.resolve_c6_candidate_history(
        parent,
        selected_parent_id=parent_id,
        selected_parent_run_id=parent_run_id,
        selection_path=ROOT / "configs/gbdt_v9_contract.json",
        surface_decision_path=ROOT / "configs/gbdt_v9_contract.json",
        root=ROOT,
        artifact_root=artifact_root,
    )

    expected_id = "C6" if promotion_eligible else parent_id
    assert resolved.candidate_id == expected_id
    assert resolved.parent_candidate_id == parent_id
    assert resolved.evidence["c6_pipeline_sha256"] == pipeline["config_sha256"]
    assert resolved.evidence["availability_ablation_sha256"] == ablation[
        "config_sha256"
    ]
    assert resolved.evidence["actual_c6_f3_identity_sha256"] == identity[
        "config_sha256"
    ]
    assert resolved.evidence["ablated_signature_sha256"] == signature[
        "config_sha256"
    ]
    f3 = resolved.rows["fold_id"].str.endswith("-F3")
    expected_f3 = c6_f3 if promotion_eligible else parent.loc[f3]
    np.testing.assert_array_equal(
        resolved.rows.loc[f3, "prediction"], expected_f3["prediction"]
    )
    np.testing.assert_array_equal(
        resolved.rows.loc[~f3, "prediction"], parent.loc[~f3, "prediction"]
    )


@pytest.mark.parametrize(
    "tamper", ["missing", "stale_model", "rehashed_metrics", "stale_parent"]
)
def test_c6_policy_rejects_unverified_persisted_ablation_artifacts(
    tmp_path: Path,
    frozen_components,
    monkeypatch: pytest.MonkeyPatch,
    tamper: str,
) -> None:
    parent = frozen_components.oof_by_run[
        PORTFOLIO_CONTRACT.incumbent_lgb_run_id
    ].copy(deep=True)
    parent_f3 = parent.loc[parent["fold_id"].str.endswith("-F3")].copy()
    primary = parent_f3.copy(deep=True)
    primary["prediction"] = np.clip(
        primary["prediction"]
        + 0.01 * (primary["actual"] - primary["prediction"]),
        0.0,
        primary["capacity"],
    )
    primary["candidate_id"] = "C6"
    identity = {
        "version": "gbdt_v9_actual_c6_f3_identity_v1",
        "authorization_sha256": "a" * 64,
        "selected_parent_id": "C4",
        "candidate_id": "C6",
        "run_id": "v9_lgb_full_mos",
        "artifacts": {target: {"artifact_signature": target} for target in TARGET_COLS},
    }
    identity["config_sha256"] = canonical_sha256(identity)
    persisted = primary.copy(deep=True)
    descriptive = None
    if tamper == "rehashed_metrics":
        persisted["prediction"] = 0.0
        descriptive = primary
    artifact_root = tmp_path / "reports/artifacts"
    (artifact_root / "gbdt_v9_v9_lgb_full_mos").mkdir(parents=True)
    output_root = artifact_root / "gbdt_v9_c6_mos"
    _write_c6_policy_evidence(
        output_root,
        authorization_sha256="a" * 64,
        parent_id="C4",
        primary_signature_sha256=identity["config_sha256"],
        parent_f3=parent_f3,
        primary_f3=primary,
        persisted_ablated_f3=persisted,
        descriptive_ablated_f3=descriptive,
    )
    ablated_dir = output_root / "gbdt_v9_c6_availability_ablated"
    if tamper == "missing":
        (ablated_dir / "signature.json").unlink()
    elif tamper == "stale_model":
        (ablated_dir / "model/kpx_group_1.txt").write_text(
            "stale model bytes\n", encoding="utf-8"
        )
    authorization = SimpleNamespace(
        authorization_sha256="a" * 64,
        selected_parent_id="C4",
    )
    signed_parent = parent_f3.assign(candidate_id="C4")
    if tamper == "stale_parent":
        signed_parent.loc[
            signed_parent.index[0], "forecast_kst_dtm"
        ] += pd.Timedelta(hours=1)
    signed_parent.attrs["canonical_parent_keys"] = signed_parent.loc[
        :, ["target", "fold_id", "forecast_kst_dtm"]
    ].copy(deep=True)
    signed_parent.attrs["signed_artifact_signatures"] = ["b" * 64] * 3
    import train_gbdt_v9 as trainer

    monkeypatch.setattr(
        trainer,
        "_load_signed_parent_f3",
        lambda _authorization: signed_parent,
    )
    monkeypatch.setattr(
        composer,
        "authorize_c6",
        lambda *_args, **_kwargs: authorization,
    )
    monkeypatch.setattr(
        composer,
        "_load_strict_actual_c6_f3",
        lambda *_args, **_kwargs: (primary, identity),
    )

    with pytest.raises(ValueError, match="ablation|signature|model|metric|evidence"):
        composer.resolve_c6_candidate_history(
            parent,
            selected_parent_id="C4",
            selected_parent_run_id="v9_lgb_full_source",
            selection_path=ROOT / "configs/gbdt_v9_contract.json",
            surface_decision_path=ROOT / "configs/gbdt_v9_contract.json",
            root=ROOT,
            artifact_root=artifact_root,
        )


def test_c6_policy_fails_closed_on_partial_or_key_drifted_actual_evidence(
    tmp_path: Path,
    frozen_components,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    parent = frozen_components.oof_by_run[
        PORTFOLIO_CONTRACT.incumbent_lgb_run_id
    ].copy(deep=True)
    artifact_root = tmp_path / "reports/artifacts"
    (artifact_root / "gbdt_v9_v9_lgb_full_mos").mkdir(parents=True)
    with pytest.raises(ValueError, match="C6|evidence|partial|pipeline"):
        composer.resolve_c6_candidate_history(
            parent,
            selected_parent_id="C4",
            selected_parent_run_id="v9_lgb_full_source",
            selection_path=ROOT / "configs/gbdt_v9_contract.json",
            surface_decision_path=ROOT / "configs/gbdt_v9_contract.json",
            root=ROOT,
            artifact_root=artifact_root,
        )

    identity = {
        "config_sha256": "c" * 64,
    }
    output_root = artifact_root / "gbdt_v9_c6_mos"
    primary = parent.loc[parent["fold_id"].str.endswith("-F3")].copy()
    primary["candidate_id"] = "C6"
    _write_c6_policy_evidence(
        output_root,
        authorization_sha256="a" * 64,
        parent_id="C4",
        primary_signature_sha256="c" * 64,
        parent_f3=parent.loc[parent["fold_id"].str.endswith("-F3")],
        primary_f3=primary,
        persisted_ablated_f3=primary,
    )
    drifted = parent.loc[parent["fold_id"].str.endswith("-F3")].copy()
    drifted.loc[drifted.index[0], "forecast_kst_dtm"] += pd.Timedelta(hours=1)
    drifted["candidate_id"] = "C6"
    monkeypatch.setattr(
        composer,
        "authorize_c6",
        lambda *_args, **_kwargs: SimpleNamespace(
            authorization_sha256="a" * 64, selected_parent_id="C4"
        ),
        raising=False,
    )
    monkeypatch.setattr(
        composer,
        "_load_strict_actual_c6_f3",
        lambda *_args, **_kwargs: (drifted, identity),
        raising=False,
    )
    with pytest.raises(ValueError, match="C6|keys|actual|matched"):
        composer.resolve_c6_candidate_history(
            parent,
            selected_parent_id="C4",
            selected_parent_run_id="v9_lgb_full_source",
            selection_path=ROOT / "configs/gbdt_v9_contract.json",
            surface_decision_path=ROOT / "configs/gbdt_v9_contract.json",
            root=ROOT,
            artifact_root=artifact_root,
        )


def test_strict_c6_loader_prepares_native_bundle_with_signed_c0_schema(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import features_gbdt_v2 as native_features
    import features_gbdt_v9 as v9_features
    import train_gbdt_v9 as trainer

    parent_candidate = object()
    source_manifest = object()
    final_schema = object()
    gate = SimpleNamespace(
        catalog=SimpleNamespace(by_id=lambda _candidate_id: parent_candidate),
        source_manifest=source_manifest,
        final_schema=final_schema,
    )
    authorization = SimpleNamespace(selected_parent_id="C5")
    raw_native = object()
    prepared_native = object()
    source_frames = {"source": pd.DataFrame()}
    expected_schema = {
        target: [{"feature": f"{target}_signed_native"}]
        for target in TARGET_COLS
    }
    stop = RuntimeError("stop after parent bundle assembly")

    monkeypatch.setattr(trainer, "_load_training_gate", lambda _root: gate)
    monkeypatch.setattr(
        trainer, "_load_external_source_frames", lambda _root: source_frames
    )
    monkeypatch.setattr(
        native_features, "build_feature_bundle", lambda _path: raw_native
    )
    monkeypatch.setattr(
        v9_features,
        "materialize_v9_candidate_target_schema",
        lambda schema, candidate_id, target: expected_schema[target],
    )
    prepare_calls: list[tuple[object, object]] = []

    def prepare(candidate: object, schema: object) -> object:
        prepare_calls.append((candidate, schema))
        return prepared_native

    monkeypatch.setattr(trainer, "_prepare_native_v9_bundle", prepare)
    build_calls: list[tuple[object, object, object, object]] = []

    def stop_after_build(
        candidate: object,
        parent: object,
        sources: object,
        manifest: object,
    ) -> object:
        build_calls.append((candidate, parent, sources, manifest))
        raise stop

    monkeypatch.setattr(v9_features, "build_v9_bundle", stop_after_build)

    with pytest.raises(RuntimeError, match="stop after parent bundle assembly"):
        composer._load_strict_actual_c6_f3(
            authorization,
            root=tmp_path,
            artifact_root=tmp_path / "artifacts",
            c6_output_root=tmp_path / "c6",
        )

    assert prepare_calls == [(raw_native, expected_schema)]
    assert build_calls == [
        (prepared_native, parent_candidate, source_frames, source_manifest)
    ]


def test_compose_cli_integration_uses_resolved_c6_history_and_standalone_gate(
    tmp_path: Path,
    frozen_components,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    incumbent = frozen_components.oof_by_run[
        PORTFOLIO_CONTRACT.incumbent_lgb_run_id
    ]
    parent = incumbent.copy(deep=True)
    parent["prediction"] = np.clip(
        incumbent["prediction"]
        + 0.005 * (incumbent["actual"] - incumbent["prediction"]),
        0.0,
        incumbent["capacity"],
    )
    c6_history = parent.copy(deep=True)
    f3 = c6_history["fold_id"].str.endswith("-F3")
    c6_history.loc[f3, "prediction"] = np.clip(
        c6_history.loc[f3, "prediction"]
        + 0.005
        * (
            c6_history.loc[f3, "actual"]
            - c6_history.loc[f3, "prediction"]
        ),
        0.0,
        c6_history.loc[f3, "capacity"],
    )
    selection = SimpleNamespace(
        selected_candidate_id="C4", selected_run_id="v9_lgb_full_source"
    )
    lineage_evidence = MappingProxyType(
        {
            "c6_branch_state": "PROMOTION_ELIGIBLE",
            "actual_c6_f3_identity_sha256": "c" * 64,
        }
    )
    policy = composer.CandidateHistoryPolicy(
        rows=c6_history,
        candidate_id="C6",
        candidate_run_id="v9_lgb_full_mos",
        parent_candidate_id="C4",
        parent_run_id="v9_lgb_full_source",
        policy="C6_F3_WITH_MATCHED_PARENT_F1_F2",
        evidence=lineage_evidence,
        config_sha256=canonical_sha256(lineage_evidence),
    )
    monkeypatch.setattr(
        composer,
        "load_forward_selection",
        lambda *_args, **_kwargs: (
            selection,
            selection,
            SimpleNamespace(),
            {"config_sha256": "s" * 64},
        ),
    )
    monkeypatch.setattr(
        composer,
        "_decision_payload",
        lambda *_args, **_kwargs: {
            "selected_candidate_id": "C0",
            "selected_run_id": "v9_lgb_native_replay",
        },
    )
    monkeypatch.setattr(
        composer,
        "_load_signed_history",
        lambda _root, candidate_id, **_kwargs: (
            parent if candidate_id == "C4" else incumbent
        ),
    )
    monkeypatch.setattr(
        composer,
        "resolve_c6_candidate_history",
        lambda *_args, **_kwargs: policy,
    )
    monkeypatch.setattr(
        composer,
        "load_frozen_portfolio_components",
        lambda _contract: frozen_components,
    )
    written: dict[str, object] = {}

    def capture_write(rows, decision, row_path, summary_path, **kwargs):
        written.update(
            rows=rows,
            decision=decision,
            row_path=row_path,
            summary_path=summary_path,
            kwargs=kwargs,
        )
        return pd.DataFrame()

    monkeypatch.setattr(composer, "write_portfolio_evidence", capture_write)
    decision = composer.compose_signed_portfolio(
        ROOT / "configs/gbdt_v9_contract.json",
        ROOT / "reports/analysis_runs",
        root=ROOT,
        artifact_root=tmp_path / "artifacts",
    )

    assert decision["selected_candidate_id"] == "C6"
    assert decision["selected_parent_id"] == "C4"
    assert decision["standalone_gate"]["status"] == "PASS"
    written_rows = written["rows"]
    assert isinstance(written_rows, pd.DataFrame)
    assert set(written_rows.loc[f3, "prediction_source_candidate_id"]) == {"C6"}
    assert set(written_rows.loc[~f3, "prediction_source_candidate_id"]) == {"C4"}
    assert written["summary_path"] == (
        ROOT / "reports/analysis_runs/gbdt_v9_portfolio_metrics.csv"
    )


def test_exact_task10_cli_fails_nonzero_for_missing_or_invalid_selection(
    tmp_path: Path,
) -> None:
    report_dir = tmp_path / "reports/analysis_runs"
    missing = tmp_path / "missing_selection.json"
    command = [
        sys.executable,
        str(ROOT / "compose_gbdt_v9.py"),
        "--selection",
        str(missing),
        "--report-dir",
        str(report_dir),
        "--root",
        str(tmp_path),
    ]
    missing_run = subprocess.run(
        command, cwd=ROOT, text=True, capture_output=True, check=False
    )
    assert missing_run.returncode != 0
    assert not report_dir.exists()

    invalid = tmp_path / "invalid_selection.json"
    invalid.write_text("{}", encoding="utf-8")
    invalid_run = subprocess.run(
        [*command[:3], str(invalid), *command[4:]],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    assert invalid_run.returncode != 0
    assert not report_dir.exists()
