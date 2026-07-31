from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from seawind_portfolio.tabm_base_contract import load_tabm_base_config
from seawind_portfolio.tabm_base_training import (
    TabMStageRequest,
    train_tabm_stage,
)

CONFIG = load_tabm_base_config(
    Path("configs/portfolio_t3_local_tabm_standalone_v1.json")
)


def _tiny_request(*, production: bool = False) -> TabMStageRequest:
    cutoff = pd.Timestamp("2023-01-11 01:00", tz="Asia/Seoul")
    history_timestamps = pd.date_range(
        "2023-01-01 01:00",
        periods=240,
        freq="h",
        tz="Asia/Seoul",
    )
    prediction_timestamps = pd.date_range(
        cutoff,
        periods=12,
        freq="h",
    )
    all_timestamps = history_timestamps.append(prediction_timestamps)
    phase = np.arange(len(all_timestamps), dtype=float)
    feature_context = pd.DataFrame(
        {
            "forecast_kst_dtm": all_timestamps,
            "wind": 7.0 + np.sin(phase / 8.0),
            "direction": np.cos(phase / 11.0),
        }
    )
    feature_context.loc[5, "direction"] = np.nan
    actual_cf = 0.35 + 0.08 * np.sin(
        np.arange(len(history_timestamps), dtype=float) / 8.0
    )
    authorized_labels = pd.DataFrame(
        {
            "target": "kpx_group_1",
            "forecast_kst_dtm": history_timestamps,
            "actual_cf": actual_cf,
            "is_official": True,
        }
    )
    prediction_context = pd.DataFrame(
        {
            "forecast_kst_dtm": prediction_timestamps,
            "capacity": 21600.0,
        }
    )
    config = replace(
        CONFIG,
        raw_value_features=2,
        expected_value_features=2,
        frozen_excluded_features=(),
        missing_indicator_features=("direction",),
        k=2,
        n_blocks=1,
        d_block=16,
        dropout=0.0,
        device="cuda" if production else "cpu",
        gpu_id=1,
        torch_num_threads=1,
        mixed_precision=False,
        batch_size=64,
        eval_batch_size=128,
        max_epochs=3,
        min_epochs=1,
        patience=2,
        inner_valid_days=2,
    )
    return TabMStageRequest(
        config=config,
        stage_id="F1",
        protocol_id="NESTED",
        fold_id="G12-F1",
        cutoff=cutoff,
        feature_context=feature_context,
        authorized_labels=authorized_labels,
        prediction_context=prediction_context,
        feature_schema_hash="tiny-feature-schema",
        label_access_manifest_hash="tiny-label-access",
        production=production,
    )


def test_stage_prediction_is_label_free_and_capacity_clipped() -> None:
    result = train_tabm_stage(_tiny_request())

    assert not {
        "actual",
        "actual_cf",
        "is_official",
        "residual",
        "abs_error",
        "error_rate",
    }.intersection(result.prediction.columns)
    assert result.prediction["final_prediction"].between(
        0.0, 21600.0
    ).all()
    assert np.array_equal(
        result.prediction["preclip_prediction"].to_numpy(),
        result.prediction["model_raw_prediction"].to_numpy(),
    )
    assert result.selected_effective_epochs >= 1
    assert result.manifest["logical_device"] == "cpu"


def test_same_execution_contract_replays_exactly() -> None:
    first = train_tabm_stage(_tiny_request())
    second = train_tabm_stage(_tiny_request())

    pd.testing.assert_frame_equal(first.prediction, second.prediction)
    assert first.selected_effective_epochs == second.selected_effective_epochs
    assert first.manifest["prediction_content_hash"] == second.manifest[
        "prediction_content_hash"
    ]


def test_production_stage_refuses_non_cuda_runtime(monkeypatch) -> None:
    request = _tiny_request(production=True)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")

    with pytest.raises(RuntimeError, match="physical GPU 1"):
        train_tabm_stage(request)


def test_stage_cli_bootstraps_src_layout_in_isolated_python() -> None:
    completed = subprocess.run(
        [
            sys.executable,
            "-I",
            "run_portfolio_tabm_base_stage.py",
            "--help",
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
    assert "Cycle 5 TabM stage" in completed.stdout
