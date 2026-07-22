from pathlib import Path

import numpy as np
import pandas as pd

from build_tabm_g1_submission import (
    BLEND_WEIGHT,
    CORRECTION_CAP_FRACTION,
    bounded_g1_prediction,
    build_submission,
)
from features_gbdt_v2 import CAPACITY_KWH, TARGET_COLS


def test_bounded_g1_prediction_freezes_clipping_order() -> None:
    capacity = float(CAPACITY_KWH["kpx_group_1"])
    anchor = np.array([100.0, 10_000.0, 21_500.0])
    tabm = np.array([-500.0, 20_000.0, 30_000.0])
    result = bounded_g1_prediction(anchor, tabm, capacity=capacity)
    tabm_clipped = np.clip(tabm, 0.0, capacity)
    expected = np.clip(
        anchor
        + BLEND_WEIGHT
        * np.clip(
            tabm_clipped - anchor,
            -CORRECTION_CAP_FRACTION * capacity,
            CORRECTION_CAP_FRACTION * capacity,
        ),
        0.0,
        capacity,
    )
    np.testing.assert_allclose(result, expected)


def test_build_submission_changes_only_g1(tmp_path: Path) -> None:
    keys = pd.DataFrame(
        {
            "forecast_id": ["forecast_0001", "forecast_0002"],
            "forecast_kst_dtm": ["2025-01-01 01:00:00", "2025-01-01 02:00:00"],
        }
    )
    sample = keys.copy()
    anchor = keys.copy()
    anchor_values = {
        "kpx_group_1": [1000.1234567890123, 19057.591246076357],
        "kpx_group_2": [2000.1234567890123, 19057.591246076357],
        "kpx_group_3": [3000.1234567890123, 18315.963001919597],
    }
    for target in TARGET_COLS:
        sample[target] = 0.0
        anchor[target] = anchor_values[target]
    tabm = keys.copy()
    tabm["target"] = "kpx_group_1"
    tabm["prediction_raw"] = [3000.0, 4000.0]
    tabm["prediction"] = [3000.0, 4000.0]
    sample_path = tmp_path / "sample.csv"
    anchor_path = tmp_path / "anchor.csv"
    tabm_path = tmp_path / "tabm.csv"
    output_path = tmp_path / "submission.csv"
    manifest_path = tmp_path / "manifest.json"
    sample.to_csv(sample_path, index=False)
    anchor.to_csv(anchor_path, index=False)
    tabm.to_csv(tabm_path, index=False)

    manifest = build_submission(
        sample_path=sample_path,
        anchor_path=anchor_path,
        tabm_path=tabm_path,
        output_path=output_path,
        manifest_path=manifest_path,
    )
    result = pd.read_csv(output_path)
    persisted_anchor = pd.read_csv(anchor_path)
    assert np.array_equal(result["kpx_group_2"], persisted_anchor["kpx_group_2"])
    assert np.array_equal(result["kpx_group_3"], persisted_anchor["kpx_group_3"])
    assert not np.array_equal(result["kpx_group_1"], persisted_anchor["kpx_group_1"])
    assert manifest["status"] == "SUBMISSION_READY_SCORE_PENDING"
    assert manifest["row_count"] == 2
