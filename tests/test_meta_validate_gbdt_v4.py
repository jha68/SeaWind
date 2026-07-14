from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from meta_validate_gbdt_v4 import CandidateArtifact, run_meta_validation


def artifact(candidate_id: str, errors: tuple[float, float, float], *, family: str = "catboost") -> CandidateArtifact:
    rows: list[dict[str, object]] = []
    for slot, error in zip(("F1", "F2", "F3"), errors, strict=True):
        for hour in range(4):
            rows.append(
                {
                    "target": "kpx_group_1",
                    "fold_id": f"G12-{slot}",
                    "forecast_kst_dtm": pd.Timestamp("2024-01-01") + pd.Timedelta(days=int(slot[-1]), hours=hour),
                    "actual": 10_000.0,
                    "prediction": 10_000.0 + error,
                }
            )
    return CandidateArtifact(candidate_id=candidate_id, predictions=pd.DataFrame(rows), metadata={"family": family})


@pytest.mark.parametrize("decision_type", ["alpha_selection", "target_source_selection"])
def test_meta_validation_excludes_heldout_slot_from_selection(decision_type: str) -> None:
    anchor = artifact("anchor", (1_000.0, 1_000.0, 1_000.0))
    risky = artifact("risky", (100.0, 100.0, 3_000.0))

    result = run_meta_validation(decision_type, [anchor, risky], anchor)
    trace = result.selection_trace.set_index("heldout_slot")

    assert trace.loc["F3", "selected_candidate"] == "risky"
    assert trace.loc["F3", "selection_slots"] == "F1,F2"
    assert trace.loc["F3", "heldout_rows_in_selection"] == 0
    assert result.heldout_metrics["heldout_slot"].tolist() == ["F1", "F2", "F3"]
    assert "meta_target_balanced_robust_delta" in result.summary
    assert "worst_target_meta_robust_delta" in result.summary


def test_heldout_prediction_change_cannot_change_that_split_selection() -> None:
    anchor = artifact("anchor", (1_000.0, 1_000.0, 1_000.0))
    candidate = artifact("candidate", (100.0, 100.0, 100.0))
    poisoned = replace(
        candidate,
        predictions=candidate.predictions.assign(
            prediction=lambda frame: np.where(
                frame["fold_id"].eq("G12-F3"),
                frame["actual"] + 20_000.0,
                frame["prediction"],
            )
        ),
    )

    clean = run_meta_validation("alpha_selection", [anchor, candidate], anchor)
    changed = run_meta_validation("alpha_selection", [anchor, poisoned], anchor)
    clean_f3 = clean.selection_trace.set_index("heldout_slot").loc["F3"]
    changed_f3 = changed.selection_trace.set_index("heldout_slot").loc["F3"]

    assert clean_f3["selected_candidate"] == changed_f3["selected_candidate"]
    assert clean_f3["selection_key_sha256"] == changed_f3["selection_key_sha256"]


def test_tied_candidate_selection_uses_candidate_id() -> None:
    anchor = artifact("z-anchor", (1_000.0, 1_000.0, 1_000.0))
    tied = artifact("a-tied", (1_000.0, 1_000.0, 1_000.0))

    result = run_meta_validation("target_source_selection", [anchor, tied], anchor)

    assert set(result.selection_trace["selected_candidate"]) == {"a-tied"}


def test_ensemble_meta_weights_are_nonnegative_sum_to_one_and_respect_family_cap() -> None:
    anchor = artifact("cat", (500.0, 1_500.0, 500.0), family="catboost")
    xgb = artifact("xgb", (1_500.0, 500.0, 1_500.0), family="xgboost")

    result = run_meta_validation(
        "ensemble_weight_selection",
        [anchor, xgb],
        anchor,
        ensemble_step=0.25,
        family_caps={"catboost": 0.75, "xgboost": 0.75},
    )

    for weights in result.selection_trace["selected_weights"]:
        assert sum(weights.values()) == pytest.approx(1.0)
        assert min(weights.values()) >= 0.0
        assert weights["cat"] <= 0.75
        assert weights["xgb"] <= 0.75


def test_meta_validation_rejects_misaligned_candidate_keys() -> None:
    anchor = artifact("anchor", (1_000.0, 1_000.0, 1_000.0))
    bad = artifact("bad", (900.0, 900.0, 900.0))
    bad = replace(bad, predictions=bad.predictions.iloc[:-1].copy())

    with pytest.raises(ValueError, match="OOF keys do not align"):
        run_meta_validation("alpha_selection", [anchor, bad], anchor)
