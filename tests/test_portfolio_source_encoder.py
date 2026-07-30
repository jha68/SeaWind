from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from train_portfolio_source_encoder import _complete_day_counts
from seawind_portfolio.g3_contract import load_g3_adapter_config
from seawind_portfolio.source_encoder import (
    SourceTrainingRequest,
    SourceEncoder,
    SourcePreprocessor,
    build_authorized_source_labels,
    encode_rows,
    group_balanced_smooth_l1,
    load_source_checkpoint,
    save_source_checkpoint,
    train_source_seed,
)


CONFIG = load_g3_adapter_config(
    "configs/portfolio_t1_g3_adapter_v3.json"
)


def source_rows() -> pd.DataFrame:
    rows = pd.DataFrame(
        np.ones((4, 65), dtype=float),
        columns=[
            *CONFIG.calendar_features,
            *CONFIG.weather_features,
            *CONFIG.static_features,
            *CONFIG.missing_indicator_features,
        ],
    )
    rows.loc[0, CONFIG.weather_features[1]] = np.nan
    rows["target"] = [
        "kpx_group_1",
        "kpx_group_1",
        "kpx_group_2",
        "kpx_group_2",
    ]
    return rows


def test_preprocessor_keeps_partial_missing_rows_and_builds_65_finite_inputs() -> None:
    rows = source_rows()
    preprocessor = SourcePreprocessor.fit(rows, CONFIG)

    transformed = preprocessor.transform(rows)

    assert transformed.model_input.shape == (4, 65)
    assert np.isfinite(transformed.model_input).all()
    assert transformed.eligible.tolist() == [True, True, True, True]
    assert transformed.model_input[0, 6 + 1] == pytest.approx(0.0)


def test_preprocessor_excludes_only_rows_with_all_weather_values_missing() -> None:
    rows = source_rows()
    rows.loc[0, CONFIG.weather_features] = np.nan
    preprocessor = SourcePreprocessor.fit(rows.iloc[1:], CONFIG)

    transformed = preprocessor.transform(rows)

    assert transformed.eligible.tolist() == [False, True, True, True]


def test_encoder_has_64_embedding_and_sigmoid_source_head() -> None:
    torch.manual_seed(42)
    model = SourceEncoder()
    embedding, prediction = model(torch.zeros((3, 65)))

    assert embedding.shape == (3, 64)
    assert prediction.shape == (3,)
    assert torch.all((prediction >= 0.0) & (prediction <= 1.0))


def test_group_balanced_loss_matches_frozen_weight_formula() -> None:
    prediction = torch.tensor([0.2, 0.4, 0.8])
    actual = torch.tensor([0.3, 0.5, 0.7])
    group = ("kpx_group_1", "kpx_group_1", "kpx_group_2")

    loss, weights = group_balanced_smooth_l1(
        prediction,
        actual,
        group,
        beta=0.02,
    )
    expected_weights = torch.tensor([3 / 4, 3 / 4, 3 / 2])
    point = torch.nn.functional.smooth_l1_loss(
        prediction,
        actual,
        beta=0.02,
        reduction="none",
    )

    assert torch.allclose(weights, expected_weights)
    assert loss == pytest.approx(
        float((point * expected_weights).sum() / expected_weights.sum())
    )


def training_rows() -> pd.DataFrame:
    rows = pd.concat([source_rows()] * 4, ignore_index=True)
    rows["forecast_kst_dtm"] = pd.date_range(
        "2023-01-01 01:00",
        periods=len(rows),
        freq="h",
        tz="Asia/Seoul",
    )
    rows["actual_cf"] = np.linspace(0.1, 0.8, len(rows))
    return rows


def request(
    rows: pd.DataFrame,
    *,
    seed: int = 42,
    epochs: int = 2,
) -> SourceTrainingRequest:
    return SourceTrainingRequest(
        rows=rows,
        config=CONFIG,
        validation_start=pd.Timestamp("2023-07-01", tz="Asia/Seoul"),
        source_cutoff=pd.Timestamp("2023-06-30 23:59", tz="Asia/Seoul"),
        semantic_schema_hash="semantic-schema",
        label_access_manifest_hash="signed-manifest",
        environment_hash="test-environment",
        seed=seed,
        epochs=epochs,
        batch_size=8,
        device="cpu",
    )


def test_training_rejects_g3_or_non_strictly_prior_label_rows() -> None:
    rows = training_rows()
    rows.loc[0, "target"] = "kpx_group_3"
    with pytest.raises(ValueError, match="G1/G2"):
        train_source_seed(request(rows))

    rows = training_rows()
    rows.loc[0, "forecast_kst_dtm"] = pd.Timestamp(
        "2023-07-01", tz="Asia/Seoul"
    )
    with pytest.raises(ValueError, match="strictly-prior"):
        train_source_seed(request(rows))


def test_training_rejects_missing_or_unsigned_label_contract() -> None:
    rows = training_rows()
    rows.loc[0, "actual_cf"] = np.nan
    with pytest.raises(ValueError, match="actual_cf"):
        train_source_seed(request(rows))

    unsigned = request(training_rows())
    unsigned = SourceTrainingRequest(
        **{
            **unsigned.__dict__,
            "label_access_manifest_hash": "",
        }
    )
    with pytest.raises(ValueError, match="label-access"):
        train_source_seed(unsigned)


def test_source_training_is_deterministic_per_seed_and_encodes_finite_rows() -> None:
    first = train_source_seed(request(training_rows()))
    replay = train_source_seed(request(training_rows()))
    other = train_source_seed(request(training_rows(), seed=17))

    assert first.checkpoint_id == replay.checkpoint_id
    assert first.checkpoint_id != other.checkpoint_id
    assert first.seed == 42
    assert first.epoch_count == 2
    assert first.training_end < pd.Timestamp("2023-07-01", tz="Asia/Seoul")

    encoded = encode_rows(first, source_rows())
    assert encoded.embedding.shape == (4, 64)
    assert encoded.source_head_cf.shape == (4,)
    assert np.isfinite(encoded.embedding).all()
    assert np.all((encoded.source_head_cf >= 0.0) & (encoded.source_head_cf <= 1.0))


def test_authorized_source_labels_are_g1_g2_only_and_strictly_prior() -> None:
    timestamp = pd.date_range(
        "2023-06-30 22:00", periods=4, freq="h", tz="Asia/Seoul"
    )
    semantic = pd.DataFrame(
        {
            "split": ["train"] * 12,
            "forecast_kst_dtm": np.repeat(timestamp, 3),
            "target": ["kpx_group_1", "kpx_group_2", "kpx_group_3"] * 4,
        }
    )
    labels = pd.DataFrame(
        {
            "kst_dtm": timestamp.tz_localize(None).astype(str),
            "kpx_group_1": [100.0, 200.0, 300.0, 400.0],
            "kpx_group_2": [50.0, 100.0, 150.0, 200.0],
            "kpx_group_3": [25.0, 50.0, 75.0, 100.0],
        }
    )

    authorized = build_authorized_source_labels(
        semantic,
        labels,
        validation_start=pd.Timestamp("2023-07-01", tz="Asia/Seoul"),
        capacity_by_target={
            "kpx_group_1": 1000.0,
            "kpx_group_2": 500.0,
            "kpx_group_3": 250.0,
        },
    )

    assert set(authorized["target"]) == {"kpx_group_1", "kpx_group_2"}
    assert authorized["forecast_kst_dtm"].max() < pd.Timestamp(
        "2023-07-01", tz="Asia/Seoul"
    )
    assert set(authorized["actual_cf"]) == {0.1, 0.2}
    assert len(authorized) == 4


def test_source_checkpoint_round_trip_preserves_prediction(
    tmp_path,
) -> None:
    checkpoint = train_source_seed(request(training_rows()))
    path = tmp_path / "source_checkpoint.pt"

    save_source_checkpoint(checkpoint, path)
    replay = load_source_checkpoint(path)

    expected = encode_rows(checkpoint, source_rows())
    actual = encode_rows(replay, source_rows())
    assert replay.checkpoint_id == checkpoint.checkpoint_id
    assert np.array_equal(actual.embedding, expected.embedding)
    assert np.array_equal(actual.source_head_cf, expected.source_head_cf)


def test_complete_source_day_count_supports_pandas_index_contract() -> None:
    timestamps = pd.date_range(
        "2023-01-01 01:00",
        periods=24,
        freq="h",
        tz="Asia/Seoul",
    )
    rows = pd.DataFrame(
        {
            "forecast_kst_dtm": list(timestamps) * 2,
            "target": ["kpx_group_1"] * 24 + ["kpx_group_2"] * 24,
        }
    )

    assert _complete_day_counts(rows) == {
        "kpx_group_1": 1,
        "kpx_group_2": 1,
    }
