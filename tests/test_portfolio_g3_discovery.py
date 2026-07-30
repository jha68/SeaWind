from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from evaluate_portfolio_g3_f1 import released_batch_record
from seawind_portfolio.g3_contract import load_g3_adapter_config
from seawind_portfolio.g3_discovery import (
    F1VariantEvidence,
    build_authorized_g3_adapter_labels,
    run_g3_f1_walk_forward,
    select_f1_survivor,
)


CONFIG = load_g3_adapter_config(
    "configs/portfolio_t1_g3_adapter_v3.json"
)


def g3_rows(count: int = 504) -> tuple[pd.DataFrame, pd.DataFrame]:
    timestamp = pd.date_range(
        "2023-07-01 01:00",
        periods=count,
        freq="h",
        tz="Asia/Seoul",
    )
    index = np.arange(count, dtype=float)
    parent = pd.DataFrame(
        {
            "target": "kpx_group_3",
            "fold_id": "G3-F1",
            "forecast_kst_dtm": timestamp,
            "parent_cf": 0.2 + index * 0.00001,
            "actual_cf": 0.21 + index * 0.00001,
        }
    )
    encoded = pd.DataFrame(
        {
            "target": "kpx_group_3",
            "forecast_kst_dtm": timestamp,
            "source_eligible": True,
            "source_head_cf": 0.22 + index * 0.00001,
        }
    )
    for column in range(64):
        encoded[f"embedding_{column:02d}"] = index * (column + 1) / count
    return parent, encoded


def test_walk_forward_keeps_insufficient_days_as_exact_identity() -> None:
    parent, encoded = g3_rows()

    predictions, diagnostics = run_g3_f1_walk_forward(
        parent,
        encoded,
        CONFIG,
        variants=("B1",),
        capacity=21_000.0,
    )

    result = predictions["B1"]
    early = result.iloc[:500]
    assert np.array_equal(
        early["preclip_prediction"],
        early["anchor_prediction"],
    )
    assert set(early["fallback_reason"]) == {"INSUFFICIENT_ADAPTER_SUPPORT"}
    assert diagnostics["B1"]["fold_included"].all()
    assert diagnostics["B1"]["source_row_count"].max() < len(parent)


def test_walk_forward_rejects_encoded_key_mismatch_or_nonfinite_state() -> None:
    parent, encoded = g3_rows()
    with pytest.raises(ValueError, match="key"):
        run_g3_f1_walk_forward(
            parent,
            encoded.iloc[:-1],
            CONFIG,
            variants=("B1",),
            capacity=21_000.0,
        )
    encoded.loc[0, "embedding_00"] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        run_g3_f1_walk_forward(
            parent,
            encoded,
            CONFIG,
            variants=("B3",),
            capacity=21_000.0,
        )


def test_f1_survivor_uses_material_gate_and_frozen_tie_break() -> None:
    calibration = SimpleNamespace(minimum_material_gain=0.0007)
    evidence = (
        F1VariantEvidence("B1", "F1", 0.0010, 0.0010, 0.02, True),
        F1VariantEvidence("B2", "F1", 0.0012, 0.0014, 0.01, True),
        F1VariantEvidence("B3", "F1", 0.0013, 0.0013, 0.01, True),
    )

    selected = select_f1_survivor(evidence, calibration)

    assert selected.status == "CONSTRUCTION_CANDIDATE"
    assert selected.variant == "B2"

    rejected = select_f1_survivor(
        (
            F1VariantEvidence("B1", "F1", 0.0001, 0.0002, 0.0, True),
        ),
        calibration,
    )
    assert rejected.status == "NOT_ELIGIBLE"
    assert rejected.variant is None


def test_selector_rejects_non_f1_or_duplicate_variant_evidence() -> None:
    calibration = SimpleNamespace(minimum_material_gain=0.0007)
    with pytest.raises(ValueError, match="F1"):
        select_f1_survivor(
            (
                F1VariantEvidence(
                    "B1", "F2", 0.001, 0.001, 0.0, True
                ),
            ),
            calibration,
        )
    duplicate = F1VariantEvidence("B1", "F1", 0.001, 0.001, 0.0, True)
    with pytest.raises(ValueError, match="duplicate"):
        select_f1_survivor((duplicate, duplicate), calibration)


def test_authorized_adapter_labels_are_g3_f1_only_and_capacity_joined() -> None:
    key = {
        "protocol_id": ["nested", "nested"],
        "target": ["kpx_group_3", "kpx_group_1"],
        "fold_id": ["G3-F1", "G12-F1"],
        "forecast_kst_dtm": pd.date_range(
            "2023-07-01 01:00",
            periods=2,
            freq="h",
            tz="Asia/Seoul",
        ),
    }
    labels = pd.DataFrame(
        {
            **key,
            "actual": [2_100.0, 2_160.0],
            "is_official": [True, True],
        }
    )
    context = pd.DataFrame({**key, "capacity": [21_000.0, 21_600.0]})

    authorized = build_authorized_g3_adapter_labels(labels, context)

    assert len(authorized) == 1
    assert authorized.loc[0, "target"] == "kpx_group_3"
    assert authorized.loc[0, "actual_cf"] == pytest.approx(0.1)
    assert "is_official" not in authorized


def test_released_batch_record_preserves_sealed_artifacts() -> None:
    sealed = {
        "evaluation_batch_id": "batch",
        "batch_status": "BATCH_SEALED",
        "produced_artifact_ids": ["a", "b"],
        "metrics_released_at": None,
    }

    released = released_batch_record(sealed, released_at="2026-01-01T00:00:00Z")

    assert released["batch_status"] == "METRICS_RELEASED"
    assert released["produced_artifact_ids"] == ["a", "b"]
    assert released["metrics_released_at"] == "2026-01-01T00:00:00Z"
