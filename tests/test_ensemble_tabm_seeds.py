from __future__ import annotations

import pandas as pd
import pytest

from ensemble_tabm_seeds import average_seed_oof, load_seed_oof


def seed_frame(predictions: list[float]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "target": "kpx_group_1",
            "fold_id": "G12-F1",
            "forecast_kst_dtm": pd.date_range(
                "2023-01-01", periods=len(predictions), freq="h"
            ),
            "actual": [1000.0] * len(predictions),
            "prediction": predictions,
        }
    )


def test_average_seed_oof_uses_clipped_prediction_mean() -> None:
    result = average_seed_oof(
        [seed_frame([0.0, 100.0]), seed_frame([20.0, 200.0])],
        target="kpx_group_1",
    )

    assert result["prediction"].tolist() == [10.0, 150.0]
    assert result["prediction_raw"].tolist() == [10.0, 150.0]
    assert result["seed_count"].tolist() == [2, 2]


def test_average_seed_oof_rejects_key_mismatch() -> None:
    first = seed_frame([1.0])
    second = seed_frame([2.0])
    second.loc[0, "fold_id"] = "G12-F2"

    with pytest.raises(ValueError, match="key mismatch"):
        average_seed_oof([first, second], target="kpx_group_1")


def test_load_seed_oof_rejects_unclipped_prediction(tmp_path) -> None:
    path = tmp_path / "oof.csv"
    seed_frame([21601.0]).to_csv(path, index=False)

    with pytest.raises(ValueError, match="not capacity-clipped"):
        load_seed_oof(path, target="kpx_group_1")
