from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from compose_gbdt_v9 import (
    evaluate_portfolio_gate,
    load_frozen_portfolio_components,
    replace_lgb_slot_oof,
    replace_lgb_slot_test,
    write_portfolio_evidence,
)
from gbdt_v9 import load_v9_contract, load_v9_portfolio_contract
from validation_gbdt_v3 import CAPACITY_KWH, TARGET_COLS


ROOT = Path(__file__).resolve().parents[1]
CONTRACT = load_v9_contract(ROOT / "configs/gbdt_v9_contract.json")
PORTFOLIO_CONTRACT = load_v9_portfolio_contract(
    ROOT / "configs/gbdt_v9_portfolio_contract.json"
)
CAT_RUN_ID = "cat_group3_target_composed_v3"
XGB_RUN_ID = "xgb_group3_target_composed_v3"


@pytest.fixture(scope="module")
def frozen_components():
    return load_frozen_portfolio_components(PORTFOLIO_CONTRACT)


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
    with pytest.raises(ValueError, match="reconcile"):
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
    with pytest.raises(ValueError, match="reconcile"):
        replace_lgb_slot_test(
            tampered_test_components, incumbent_test, PORTFOLIO_CONTRACT
        )


def _portfolio_rows(*, candidate_step: float = 100.0) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, object]] = []
    stage_dates = {
        "kpx_group_1": {
            "F1": ("2023-03-15",),
            "F2": ("2023-12-15", "2023-11-15"),
            "F3": ("2024-01-15", "2024-02-15"),
        },
        "kpx_group_2": {
            "F1": ("2023-03-16",),
            "F2": ("2023-12-16", "2023-11-16"),
            "F3": ("2024-01-16", "2024-02-16"),
        },
        "kpx_group_3": {
            "F1": ("2023-11-17",),
            "F2": ("2024-01-17", "2024-02-17"),
            "F3": ("2024-07-17", "2024-08-17"),
        },
    }
    for target in TARGET_COLS:
        fold_prefix = "G3" if target == "kpx_group_3" else "G12"
        for stage, timestamps in stage_dates[target].items():
            for timestamp in timestamps:
                rows.append(
                    {
                        "target": target,
                        "fold_id": f"{fold_prefix}-{stage}",
                        "forecast_kst_dtm": pd.Timestamp(timestamp),
                        "actual": 10_000.0,
                        "capacity": float(CAPACITY_KWH[target]),
                        "prediction": 9_000.0,
                    }
                )
    anchor = pd.DataFrame(rows)
    candidate = anchor.copy(deep=True)
    selection = candidate["fold_id"].str.endswith(("-F2", "-F3"))
    candidate.loc[selection, "prediction"] += candidate_step
    # F1 is deliberately much worse: full-history OOF is descriptive only.
    candidate.loc[~selection, "prediction"] = 0.0
    return anchor, candidate


def test_portfolio_gate_uses_only_exact_matched_f2_f3_for_selection() -> None:
    anchor, candidate = _portfolio_rows()

    decision = evaluate_portfolio_gate(anchor, candidate, CONTRACT)

    assert decision["status"] == "PROMOTE_V9_LGB_SLOT"
    assert all(decision["gates"].values())
    assert decision["selection_partitions"] == ("F2", "F3")
    assert decision["metric_combination"] == "POOLED_CANONICAL_ROWS"
    assert decision["portfolio_gate"] == dict(CONTRACT.portfolio_gate)
    assert decision["fold_deltas"]["F2"]["official_score_delta"] >= 0.0
    assert decision["fold_deltas"]["F3"]["official_score_delta"] >= 0.0
    assert decision["pooled_delta"]["official_score_delta"] >= 0.0003
    assert decision["pooled_delta"]["official_ficr_delta"] >= 0.0
    assert min(decision["target_deltas"].values()) >= -0.0005
    assert min(decision["hard_cohort_deltas"].values()) >= -0.0010
    assert decision["pooled_delta"]["prediction_volume_abs_shift"] <= 0.05
    assert decision["full_history_descriptive_delta"]["official_score_delta"] < 0.0


def _shift_predictions(
    frame: pd.DataFrame, mask: pd.Series, delta: float
) -> None:
    frame.loc[mask, "prediction"] = (
        frame.loc[mask, "prediction"].to_numpy(dtype=float) + delta
    )


@pytest.mark.parametrize(
    ("mutator", "failed_gate"),
    [
        (
            lambda frame: _shift_predictions(
                frame, frame["fold_id"].str.endswith("-F2"), -200.0
            ),
            "f2_total",
        ),
        (
            lambda frame: _shift_predictions(
                frame, frame["fold_id"].str.endswith("-F3"), -200.0
            ),
            "f3_total",
        ),
        (
            lambda frame: _shift_predictions(
                frame,
                frame["fold_id"].str.endswith(("-F2", "-F3")),
                -95.0,
            ),
            "pooled_total",
        ),
        (
            lambda frame: _shift_predictions(
                frame,
                frame["target"].eq("kpx_group_3")
                & frame["fold_id"].str.endswith(("-F2", "-F3")),
                -200.0,
            ),
            "worst_target",
        ),
        (
            lambda frame: _shift_predictions(
                frame,
                frame["target"].eq("kpx_group_1")
                & frame["fold_id"].eq("G12-F2")
                & frame["forecast_kst_dtm"].eq(pd.Timestamp("2023-12-15")),
                -160.0,
            ),
            "worst_hard_cohort",
        ),
        (
            lambda frame: _shift_predictions(
                frame,
                frame["fold_id"].str.endswith(("-F2", "-F3")),
                400.0,
            ),
            "volume",
        ),
    ],
)
def test_standalone_winner_closes_when_any_portfolio_guard_misses(
    mutator, failed_gate: str
) -> None:
    anchor, candidate = _portfolio_rows()
    mutator(candidate)

    decision = evaluate_portfolio_gate(anchor, candidate, CONTRACT)

    assert decision["status"] == "CLOSED_NO_ENSEMBLE_GAIN"
    assert decision["gates"][failed_gate] is False


def test_portfolio_gate_rejects_noncanonical_key_actual_or_unclipped_rows() -> None:
    anchor, candidate = _portfolio_rows()
    candidate.loc[0, "actual"] += 1.0
    with pytest.raises(ValueError, match="actual"):
        evaluate_portfolio_gate(anchor, candidate, CONTRACT)

    anchor, candidate = _portfolio_rows()
    candidate.loc[0, "forecast_kst_dtm"] += pd.Timedelta(hours=1)
    with pytest.raises(ValueError, match="keys"):
        evaluate_portfolio_gate(anchor, candidate, CONTRACT)

    anchor, candidate = _portfolio_rows()
    candidate.loc[0, "prediction"] = candidate.loc[0, "capacity"] + 1.0
    with pytest.raises(ValueError, match="clip|capacity"):
        evaluate_portfolio_gate(anchor, candidate, CONTRACT)


def test_writer_persists_local_rows_and_tracked_summary_only(tmp_path: Path) -> None:
    anchor, candidate = _portfolio_rows()
    decision = evaluate_portfolio_gate(anchor, candidate, CONTRACT)
    row_path = tmp_path / "local" / "portfolio_rows.parquet"
    summary_path = tmp_path / "tracked" / "gbdt_v9_portfolio_metrics.csv"

    summary = write_portfolio_evidence(candidate, decision, row_path, summary_path)

    pd.testing.assert_frame_equal(pd.read_parquet(row_path), candidate)
    pd.testing.assert_frame_equal(pd.read_csv(summary_path), summary)
    assert set(summary["scope"]) == {"FOLD", "POOLED", "TARGET", "HARD_COHORT"}
    assert not list(tmp_path.rglob("*submit*"))

    with pytest.raises(ValueError, match="submission"):
        write_portfolio_evidence(
            candidate,
            decision,
            tmp_path / "candidate_submission.parquet",
            summary_path,
        )
