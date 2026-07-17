from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import source_quality_gbdt_v7 as source_quality
from source_quality_gbdt_v7 import (
    BLOCKED_RAW_MASK_UNAVAILABLE,
    RAW_NAN_MASK_ATTR,
    RAW_ROW_IDENTITY_ATTR,
    classify_source_state,
    consecutive_unusable_hours,
    contract_config_sha256,
    load_forecast_only_inputs,
    operational_cutoff,
    raw_source_availability,
    target_local_grid_map,
)
from validation_gbdt_v3 import TARGET_COLS, canonical_sha256


GFS_REQUIRED_SETS = [
    ["heightAboveGround_10_10u", "heightAboveGround_10_10v"],
    ["heightAboveGround_100_100u", "heightAboveGround_100_100v"],
]


@pytest.fixture
def contract() -> dict[str, object]:
    return {
        "strict_cutoff": True,
        "target_local_grid_count": 4,
        "availability_thresholds": {
            "usable_min_fraction": 0.75,
            "degraded_min_fraction": 0.25,
        },
        "required_vector_sets": {"GFS": GFS_REQUIRED_SETS},
    }


def _attach_raw_mask(frame: pd.DataFrame) -> pd.DataFrame:
    return source_quality._capture_raw_provenance(frame)


def _weather(*, second_set_complete_grids: int = 4, available_at: str = "2025-01-01 13:00:00") -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "forecast_kst_dtm": ["2025-01-02 01:00:00"] * 4,
            "data_available_kst_dtm": [available_at] * 4,
            "grid_id": ["g0", "g1", "g2", "g3"],
            "latitude": [33.0, 33.1, 33.2, 33.3],
            "longitude": [126.0, 126.1, 126.2, 126.3],
            "heightAboveGround_10_10u": [1.0] * 4,
            "heightAboveGround_10_10v": [2.0] * 4,
            "heightAboveGround_100_100u": [3.0] * 4,
            "heightAboveGround_100_100v": [4.0] * second_set_complete_grids
            + [np.nan] * (4 - second_set_complete_grids),
        }
    )
    return _attach_raw_mask(frame)


def _grid_map() -> pd.DataFrame:
    base = pd.DataFrame(
        {
            "grid_id": ["g0", "g1", "g2", "g3"],
            "latitude": [33.0, 33.1, 33.2, 33.3],
            "longitude": [126.0, 126.1, 126.2, 126.3],
            "source": ["GFS"] * 4,
            "distance_km": [0.0, 1.0, 2.0, 3.0],
            "rank": [1, 2, 3, 4],
        }
    )
    return pd.concat(
        [base.assign(target=target) for target in TARGET_COLS],
        ignore_index=True,
    )


def _weather_with_grid_count(grid_count: int) -> pd.DataFrame:
    weather = _weather()
    if grid_count <= 4:
        return _attach_raw_mask(weather.iloc[:grid_count].reset_index(drop=True))

    extra = weather.iloc[[-1]].assign(
        grid_id="g4",
        latitude=33.4,
        longitude=126.4,
    )
    return _attach_raw_mask(pd.concat([weather, extra], ignore_index=True))


def _grid_map_with_grid_count(grid_count: int) -> pd.DataFrame:
    grid_map = _grid_map()
    if grid_count <= 4:
        return grid_map.loc[grid_map["rank"].le(grid_count)].reset_index(drop=True)

    extra = grid_map.loc[grid_map["rank"].eq(4)].assign(
        grid_id="g4",
        latitude=33.4,
        longitude=126.4,
        distance_km=4.0,
        rank=5,
    )
    return pd.concat([grid_map, extra], ignore_index=True)


def _many_timestamp_weather(timestamp_count: int = 200, grid_count: int = 9) -> pd.DataFrame:
    forecast_times = pd.date_range("2025-01-02 01:00:00", periods=timestamp_count, freq="h")
    repeated_forecasts = forecast_times.repeat(grid_count)
    cutoffs = operational_cutoff(pd.Series(repeated_forecasts))
    row_count = timestamp_count * grid_count
    frame = pd.DataFrame(
        {
            "forecast_kst_dtm": repeated_forecasts,
            "data_available_kst_dtm": cutoffs - pd.Timedelta(hours=1),
            "grid_id": np.tile([f"g{position}" for position in range(grid_count)], timestamp_count),
            "latitude": np.tile(np.linspace(33.0, 33.8, grid_count), timestamp_count),
            "longitude": np.tile(np.linspace(126.0, 126.8, grid_count), timestamp_count),
            "heightAboveGround_10_10u": np.ones(row_count),
            "heightAboveGround_10_10v": np.full(row_count, 2.0),
            "heightAboveGround_100_100u": np.full(row_count, 3.0),
            "heightAboveGround_100_100v": np.full(row_count, 4.0),
        }
    )
    return _attach_raw_mask(frame)


def test_seed_config_matches_frozen_raw_availability_contract():
    seed_path = Path("configs/gbdt_v7_source_quality_contract_seed.json")
    seed = json.loads(seed_path.read_text(encoding="utf-8"))

    assert seed["version"] == "gbdt_v7_source_quality_contract_seed_v1"
    assert seed["operational_cutoff"] == "D-1 14:00 Asia/Seoul"
    assert seed["strict_cutoff"] is True
    assert seed["target_local_grid_count"] == 4
    assert seed["availability_thresholds"] == {
        "usable_min_fraction": 0.75,
        "degraded_min_fraction": 0.25,
    }
    assert seed["required_vector_sets"]["GFS"] == GFS_REQUIRED_SETS
    assert seed["open_meteo_forbidden"] is True
    assert "config_sha256" not in seed


def test_contract_hash_excludes_its_own_hash_field():
    payload = {"version": "v1", "strict_cutoff": True}

    assert contract_config_sha256({**payload, "config_sha256": "stale"}) == canonical_sha256(payload)


def test_phase0a_loader_reads_only_forecasts_and_info_but_not_targets(monkeypatch, tmp_path):
    data_dir = tmp_path / "open"
    (data_dir / "train").mkdir(parents=True)
    (data_dir / "test").mkdir()
    weather = pd.DataFrame(
        {
            "forecast_kst_dtm": ["2025-01-02 02:00:00", "2025-01-02 01:00:00"],
            "data_available_kst_dtm": ["2025-01-01 12:00:00"] * 2,
            "row_marker": [2, 1],
            "raw_value": [1.0, np.nan],
        }
    )
    for relative in (
        "train/gfs_train.csv",
        "train/ldaps_train.csv",
        "test/gfs_test.csv",
        "test/ldaps_test.csv",
    ):
        weather.to_csv(data_dir / relative, index=False)
    (data_dir / "train" / "train_labels.csv").write_text("actual\n1\n", encoding="utf-8")
    (data_dir / "sample_submission.csv").write_text("prediction\n0\n", encoding="utf-8")
    (data_dir / "info.xlsx").touch()

    allowed_csv = {"gfs_train.csv", "ldaps_train.csv", "gfs_test.csv", "ldaps_test.csv"}
    read_names: list[str] = []
    original = pd.read_csv

    def guarded_read_csv(path, *args, **kwargs):
        name = Path(path).name
        assert name in allowed_csv
        read_names.append(name)
        return original(path, *args, **kwargs)

    info_paths: list[Path] = []

    def fake_load_turbine_info(path):
        info_paths.append(Path(path))
        return pd.DataFrame({"target": ["kpx_group_1"]})

    monkeypatch.setattr(pd, "read_csv", guarded_read_csv)
    monkeypatch.setattr(source_quality, "load_turbine_info", fake_load_turbine_info)

    inputs = load_forecast_only_inputs(data_dir)

    assert set(inputs.train) == {"GFS", "LDAPS"}
    assert set(inputs.test) == {"GFS", "LDAPS"}
    assert sorted(read_names) == sorted(allowed_csv)
    assert info_paths == [data_dir / "info.xlsx"]
    assert inputs.train["GFS"]["row_marker"].tolist() == [2, 1]
    raw_mask = inputs.train["GFS"].attrs[RAW_NAN_MASK_ATTR]
    assert raw_mask["raw_value"] == (False, True)
    assert inputs.train["GFS"].copy().attrs[RAW_NAN_MASK_ATTR] is raw_mask
    row_identity = inputs.train["GFS"].attrs[RAW_ROW_IDENTITY_ATTR]
    assert row_identity.identity_columns == (
        "forecast_kst_dtm",
        "data_available_kst_dtm",
    )
    assert len(row_identity.sha256) == 64
    assert str(inputs.train["GFS"]["forecast_kst_dtm"].dt.tz) == "Asia/Seoul"
    assert str(inputs.train["GFS"]["data_available_kst_dtm"].dt.tz) == "Asia/Seoul"


@pytest.mark.parametrize(
    ("fractions", "expected"),
    [
        ([1.0, 0.75], "usable"),
        ([1.0, 0.50], "degraded"),
        ([1.0, 0.00], "unusable"),
    ],
)
def test_source_state_uses_worst_required_vector_set(fractions, expected):
    assert classify_source_state(fractions, cutoff_ok=True) == expected


def test_source_state_is_unusable_when_cutoff_fails():
    assert classify_source_state([1.0, 1.0], cutoff_ok=False) == "unusable"


@pytest.mark.parametrize("invalid_fraction", [-0.01, 1.01])
def test_source_state_fails_closed_for_out_of_range_fraction(invalid_fraction):
    assert classify_source_state([1.0, invalid_fraction], cutoff_ok=True) == "unusable"


@pytest.mark.parametrize(
    ("complete_grids", "expected_fraction", "expected_state"),
    [
        (3, 0.75, "usable"),
        (2, 0.50, "degraded"),
        (0, 0.00, "unusable"),
    ],
)
def test_raw_availability_counts_complete_grids_for_each_required_vector_set(
    contract, complete_grids, expected_fraction, expected_state
):
    result = raw_source_availability(_weather(second_set_complete_grids=complete_grids), "GFS", _grid_map(), contract)

    assert len(result) == len(TARGET_COLS)
    assert result.iloc[0]["required_set_fractions"] == (1.0, expected_fraction)
    assert result.iloc[0]["minimum_required_set_fraction"] == expected_fraction
    assert result.iloc[0]["source_state"] == expected_state


def test_one_missing_required_vector_component_makes_the_grid_incomplete(contract):
    weather = _weather(second_set_complete_grids=4)
    weather.loc[0, "heightAboveGround_100_100v"] = np.nan
    weather = _attach_raw_mask(weather)

    result = raw_source_availability(weather, "GFS", _grid_map(), contract)

    assert result.iloc[0]["required_set_complete_grid_counts"] == (4, 3)
    assert result.iloc[0]["required_set_fractions"] == (1.0, 0.75)


def test_data_available_equal_to_operational_cutoff_fails_strict_cutoff(contract):
    weather = _weather(available_at="2025-01-01 14:00:00")

    result = raw_source_availability(weather, "GFS", _grid_map(), contract)

    assert result.iloc[0]["operational_cutoff_kst_dtm"] == pd.Timestamp(
        "2025-01-01 14:00:00", tz="Asia/Seoul"
    )
    assert bool(result.iloc[0]["cutoff_ok"]) is False
    assert result.iloc[0]["source_state"] == "unusable"


def test_operational_cutoff_uses_0100_to_next_day_0000_operating_day():
    forecast = pd.Series(
        [
            "2025-01-02 01:00:00",
            "2025-01-03 00:00:00",
            "2025-01-03 01:00:00",
        ]
    )

    result = operational_cutoff(forecast)

    assert result.tolist() == [
        pd.Timestamp("2025-01-01 14:00:00", tz="Asia/Seoul"),
        pd.Timestamp("2025-01-01 14:00:00", tz="Asia/Seoul"),
        pd.Timestamp("2025-01-02 14:00:00", tz="Asia/Seoul"),
    ]


def test_consecutive_unusable_hours_continues_across_calendar_dates():
    states = pd.Series(
        ["usable", "unusable", "unusable", "unusable", "usable", "unusable"],
        index=pd.DatetimeIndex(
            [
                "2025-01-01 22:00:00",
                "2025-01-01 23:00:00",
                "2025-01-02 00:00:00",
                "2025-01-02 01:00:00",
                "2025-01-02 02:00:00",
                "2025-01-02 03:00:00",
            ],
            tz="Asia/Seoul",
        ),
    )

    assert consecutive_unusable_hours(states).tolist() == [0, 1, 2, 3, 0, 1]


def test_consecutive_unusable_hours_resets_when_hour_is_not_consecutive():
    states = pd.Series(
        ["unusable", "unusable"],
        index=pd.DatetimeIndex(["2025-01-01 23:00:00", "2025-01-02 01:00:00"], tz="Asia/Seoul"),
    )

    assert consecutive_unusable_hours(states).tolist() == [1, 1]


def test_missing_raw_mask_provenance_blocks_fallback_state(contract):
    weather = _weather().fillna(0.0)
    weather.attrs.clear()

    result = raw_source_availability(weather, "GFS", _grid_map(), contract)

    assert result.iloc[0]["raw_mask_state"] == BLOCKED_RAW_MASK_UNAVAILABLE
    assert result.iloc[0]["source_state"] == BLOCKED_RAW_MASK_UNAVAILABLE


def test_imputation_cannot_upgrade_raw_source_state(contract):
    raw = _weather(second_set_complete_grids=2)
    imputed = raw.fillna(999.0)

    before = raw_source_availability(raw, "GFS", _grid_map(), contract)
    after = raw_source_availability(imputed, "GFS", _grid_map(), contract)

    assert before.iloc[0]["source_state"] == "degraded"
    assert after.iloc[0]["source_state"] == "degraded"
    assert after.iloc[0]["required_set_fractions"] == (1.0, 0.5)


def test_reordered_rows_block_positional_raw_mask_misalignment(contract):
    weather = _weather().iloc[::-1]

    result = raw_source_availability(weather, "GFS", _grid_map(), contract)

    assert result.iloc[0]["raw_mask_state"] == BLOCKED_RAW_MASK_UNAVAILABLE
    assert "row identity" in result.iloc[0]["raw_mask_unavailable_reason"]


@pytest.mark.parametrize(
    "mutate",
    [
        lambda weather: weather.iloc[::-1].reset_index(drop=True),
        lambda weather: weather.reindex([2, 0, 3, 1]).reset_index(drop=True),
    ],
    ids=["reverse_then_reset", "reindex_then_reset"],
)
def test_row_identity_fingerprint_rejects_reordering_after_index_reset(contract, mutate):
    weather = mutate(_weather(second_set_complete_grids=3))

    result = raw_source_availability(weather, "GFS", _grid_map(), contract)

    assert set(result["raw_mask_state"]) == {BLOCKED_RAW_MASK_UNAVAILABLE}
    assert result["raw_mask_unavailable_reason"].str.contains("row identity").all()


def test_row_identity_fingerprint_rejects_row_subset(contract):
    weather = _weather().iloc[:-1].reset_index(drop=True)

    result = raw_source_availability(weather, "GFS", _grid_map(), contract)

    assert set(result["raw_mask_state"]) == {BLOCKED_RAW_MASK_UNAVAILABLE}


def test_row_identity_fingerprint_rejects_duplicate_row_replacement(contract):
    raw = _weather()
    weather = pd.concat([raw.iloc[:3], raw.iloc[[1]]], ignore_index=True)

    result = raw_source_availability(weather, "GFS", _grid_map(), contract)

    assert set(result["raw_mask_state"]) == {BLOCKED_RAW_MASK_UNAVAILABLE}
    assert result["raw_mask_unavailable_reason"].str.contains("row identity").all()


@pytest.mark.parametrize(
    ("column", "replacement"),
    [
        ("forecast_kst_dtm", "2025-01-03 01:00:00"),
        ("data_available_kst_dtm", "2024-12-31 13:00:00"),
        ("grid_id", "changed-grid"),
        ("latitude", 35.0),
    ],
)
def test_row_identity_fingerprint_rejects_raw_key_mutation(contract, column, replacement):
    weather = _weather()
    weather.loc[0, column] = replacement

    result = raw_source_availability(weather, "GFS", _grid_map(), contract)

    assert set(result["raw_mask_state"]) == {BLOCKED_RAW_MASK_UNAVAILABLE}
    assert result["raw_mask_unavailable_reason"].str.contains("row identity").all()


def test_row_identity_fingerprint_does_not_depend_on_mutable_required_values(contract):
    weather = _weather(second_set_complete_grids=3)
    weather.loc[0, "heightAboveGround_10_10u"] = 999.0

    result = raw_source_availability(weather, "GFS", _grid_map(), contract)

    assert set(result["raw_mask_state"]) == {source_quality.RAW_MASK_AVAILABLE}
    assert set(result["required_set_fractions"]) == {(1.0, 0.75)}


def test_missing_required_raw_column_blocks_instead_of_using_post_feature_proxy(contract):
    weather = _weather().drop(columns=["heightAboveGround_100_100v"])

    result = raw_source_availability(weather, "GFS", _grid_map(), contract)

    assert result.iloc[0]["raw_mask_state"] == BLOCKED_RAW_MASK_UNAVAILABLE
    assert "heightAboveGround_100_100v" in result.iloc[0]["raw_mask_unavailable_reason"]


def test_duplicate_target_grid_rank_rows_block_without_fraction_above_one(contract):
    grid_map = pd.concat([_grid_map(), _grid_map().iloc[[0]]], ignore_index=True)

    result = raw_source_availability(_weather(), "GFS", grid_map, contract)

    assert set(result["raw_mask_state"]) == {BLOCKED_RAW_MASK_UNAVAILABLE}
    assert result["minimum_required_set_fraction"].isna().all()
    assert result["raw_mask_unavailable_reason"].str.contains("duplicate").all()


def test_omitted_expected_target_blocks_entire_grid_map(contract):
    grid_map = _grid_map().loc[lambda frame: frame["target"].ne("kpx_group_3")]

    result = raw_source_availability(_weather(), "GFS", grid_map, contract)

    assert set(result["target"]) == set(TARGET_COLS)
    assert set(result["raw_mask_state"]) == {BLOCKED_RAW_MASK_UNAVAILABLE}
    assert result["raw_mask_unavailable_reason"].str.contains("target set").all()


def test_duplicate_rank_blocks_grid_map_even_with_four_unique_grids(contract):
    grid_map = _grid_map()
    grid_map.loc[
        grid_map["target"].eq("kpx_group_1") & grid_map["grid_id"].eq("g1"),
        "rank",
    ] = 1

    result = raw_source_availability(_weather(), "GFS", grid_map, contract)

    assert set(result["raw_mask_state"]) == {BLOCKED_RAW_MASK_UNAVAILABLE}
    assert result["raw_mask_unavailable_reason"].str.contains("rank").all()


@pytest.mark.parametrize(
    ("mutated_count", "matching_grid_count"),
    [
        (0, 4),
        (3, 3),
        (5, 5),
        (True, 1),
        ("4", 4),
    ],
    ids=["zero", "three", "five", "bool", "string_four"],
)
def test_raw_availability_requires_frozen_integer_four_grid_contract(
    contract, mutated_count, matching_grid_count
):
    contract["target_local_grid_count"] = mutated_count
    result = raw_source_availability(
        _weather_with_grid_count(matching_grid_count),
        "GFS",
        _grid_map_with_grid_count(matching_grid_count),
        contract,
    )

    assert set(result["raw_mask_state"]) == {BLOCKED_RAW_MASK_UNAVAILABLE}
    assert set(result["source_state"]) == {BLOCKED_RAW_MASK_UNAVAILABLE}
    assert set(result["state"]) == {BLOCKED_RAW_MASK_UNAVAILABLE}
    assert set(result["raw_mask_unavailable_reason"]) == {
        "target_local_grid_count must be the integer 4"
    }
    assert result["required_set_complete_grid_counts"].map(lambda value: value == tuple()).all()
    assert result["required_set_fractions"].map(lambda value: value == tuple()).all()
    assert result["minimum_required_set_fraction"].isna().all()
    assert result["usable_grid_fraction"].isna().all()


def test_raw_availability_vectorizes_large_target_timestamp_grid_work(monkeypatch, contract):
    weather = _many_timestamp_weather(timestamp_count=200, grid_count=9)
    original_operational_cutoff = source_quality.operational_cutoff
    cutoff_calls = 0

    def counted_operational_cutoff(values):
        nonlocal cutoff_calls
        cutoff_calls += 1
        if cutoff_calls > 3:
            pytest.fail("operational cutoff calculation must not run per target/timestamp")
        return original_operational_cutoff(values)

    monkeypatch.setattr(source_quality, "operational_cutoff", counted_operational_cutoff)

    started = time.perf_counter()
    result = raw_source_availability(weather, "GFS", _grid_map(), contract)
    elapsed = time.perf_counter() - started

    assert len(result) == len(TARGET_COLS) * 200
    assert cutoff_calls <= 2
    assert elapsed < 10.0
    assert set(result["raw_mask_state"]) == {source_quality.RAW_MASK_AVAILABLE}


def test_target_local_grid_map_selects_nearest_four_grids_per_target():
    weather = pd.DataFrame(
        {
            "grid_id": ["g0", "g1", "g2", "g3", "far"],
            "latitude": [33.0, 33.01, 33.02, 33.03, 36.0],
            "longitude": [126.0, 126.0, 126.0, 126.0, 129.0],
        }
    )
    turbine_info = pd.DataFrame(
        {
            "target": ["kpx_group_1", "kpx_group_2", "kpx_group_3"],
            "turbine_latitude": [33.0, 33.0, 33.0],
            "turbine_longitude": [126.0, 126.0, 126.0],
        }
    )

    result = target_local_grid_map(weather, "GFS", turbine_info, top_n=4)

    assert result.groupby("target").size().to_dict() == {
        "kpx_group_1": 4,
        "kpx_group_2": 4,
        "kpx_group_3": 4,
    }
    assert "far" not in set(result["grid_id"])
    assert set(result["source"]) == {"GFS"}
