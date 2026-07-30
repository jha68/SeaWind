from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path

import pandas as pd
import pytest

from evaluate_portfolio_residual_f1 import require_f1_batch_sealed
from seawind_portfolio.residual_contract import load_residual_adapter_config
from seawind_portfolio.residual_discovery import ResidualF1SurvivorSelection
from seawind_portfolio.residual_evaluation import evaluate_residual_f1


CONFIG = load_residual_adapter_config(
    Path("configs/portfolio_t2_g1_residual_v1.json")
)


def _tables() -> tuple[
    dict[str, pd.DataFrame],
    pd.DataFrame,
    pd.DataFrame,
    dict[str, pd.DataFrame],
]:
    timestamps = pd.date_range(
        "2023-01-01 01:00",
        periods=4,
        freq="h",
        tz="Asia/Seoul",
    )
    keys = {
        "protocol_id": ["nested"] * 8,
        "target": ["kpx_group_1"] * 4 + ["kpx_group_2"] * 4,
        "fold_id": ["G12-F1"] * 8,
        "forecast_kst_dtm": list(timestamps) * 2,
    }
    anchor = [50.0] * 8
    correction = [1.0] * 4 + [0.0] * 4
    prediction = pd.DataFrame(
        {
            **keys,
            "anchor_prediction": anchor,
            "raw_correction": correction,
            "bounded_correction": correction,
            "effective_correction": correction,
            "preclip_prediction": [
                left + right for left, right in zip(anchor, correction)
            ],
            "final_prediction": [
                left + right for left, right in zip(anchor, correction)
            ],
            "clipping_delta": [0.0] * 8,
        }
    )
    context = pd.DataFrame({**keys, "capacity": [100.0] * 8})
    labels = pd.DataFrame(
        {
            **keys,
            "actual": [51.0] * 4 + [50.0] * 4,
            "is_official": [True] * 8,
        }
    )
    diagnostics = pd.DataFrame(
        {
            "variant": ["R1_LINEAR_RIDGE"],
            "target": ["kpx_group_1"],
            "fold_id": ["G12-F1"],
            "operational_day_id": ["2023-01-01"],
            "stage_id": ["F1_DISCOVERY"],
            "mean_absolute_correction_cf": [0.01],
        }
    )
    return (
        {"R1_LINEAR_RIDGE": prediction},
        context,
        labels,
        {"R1_LINEAR_RIDGE": diagnostics},
    )


def test_f1_evaluation_keeps_nonprimary_targets_exact_identity() -> None:
    predictions, context, labels, diagnostics = _tables()

    report, _, _ = evaluate_residual_f1(
        predictions,
        context,
        labels,
        diagnostics,
        type(
            "Calibration",
            (),
            {
                "numeric_score_tolerance": 1e-12,
                "material_regression_limit": 0.0014,
                "minimum_material_gain": 0.0007,
                "non_degradation_tolerance": 0.00005,
            },
        )(),
        replace(CONFIG, variants=("R1_LINEAR_RIDGE",)),
    )

    variant = report["variants"]["R1_LINEAR_RIDGE"]
    assert variant["identity_audit"]["kpx_group_2"]["max_abs_delta"] == 0.0
    assert variant["target_discovery"]["total_delta"] > 0.0
    assert variant["target_discovery"]["ficr_delta"] >= 0.0
    assert report["selection"] == {
        "status": "SURVIVOR_FROZEN",
        "variant": "R1_LINEAR_RIDGE",
        "reason": "BEST_ELIGIBLE_F1_POLICY",
        "eligible_variants": ["R1_LINEAR_RIDGE"],
    }


def test_g2_shadow_metric_cannot_replace_primary_selection() -> None:
    selection = ResidualF1SurvivorSelection(
        status="SURVIVOR_FROZEN",
        variant="R1_LINEAR_RIDGE",
        reason="BEST_ELIGIBLE_F1_POLICY",
        eligible_variants=("R1_LINEAR_RIDGE",),
    )

    assert selection.variant == "R1_LINEAR_RIDGE"
    assert "shadow" not in selection.__dict__


def test_f1_evaluator_requires_whole_batch_seal(tmp_path: Path) -> None:
    path = tmp_path / "batch.json"
    path.write_text(
        json.dumps(
            {
                "stage_id": "F1",
                "batch_status": "COLLECTING",
                "produced_artifact_ids": ["R1"],
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(RuntimeError, match="batch"):
        require_f1_batch_sealed(path)
