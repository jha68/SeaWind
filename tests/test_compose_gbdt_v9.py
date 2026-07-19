from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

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
