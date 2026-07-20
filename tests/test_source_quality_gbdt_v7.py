from __future__ import annotations

import hashlib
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


def test_wrapped_direction_and_low_wind_gate_use_only_10m_vector():
    assert source_quality.wrapped_angle_difference_deg(350.0, 10.0) == pytest.approx(20.0)

    low = source_quality.physical_gap_components(
        u_gfs=1.0,
        v_gfs=0.0,
        u_ldaps=0.0,
        v_ldaps=1.0,
        sd_gfs=0.2,
        sd_ldaps=0.3,
    )
    assert low["direction_on"] is False
    assert low["direction_term"] == 0.0
    assert low["uv_gap"] == pytest.approx(np.sqrt(2.0))
    assert low["speed_gap"] == pytest.approx(0.0)
    assert low["dispersion_gap"] == pytest.approx(0.1)

    angle_gfs = np.deg2rad(350.0)
    angle_ldaps = np.deg2rad(10.0)
    high = source_quality.physical_gap_components(
        u_gfs=5.0 * np.cos(angle_gfs),
        v_gfs=5.0 * np.sin(angle_gfs),
        u_ldaps=5.0 * np.cos(angle_ldaps),
        v_ldaps=5.0 * np.sin(angle_ldaps),
        sd_gfs=0.2,
        sd_ldaps=0.3,
    )
    assert high["direction_on"] is True
    assert high["direction_gap_deg"] == pytest.approx(20.0)
    assert high["direction_term"] == pytest.approx(20.0 / 180.0)


def test_target_local_u10_v10_aggregates_common_10m_vector_and_spatial_dispersion():
    weather = pd.DataFrame(
        {
            "forecast_kst_dtm": ["2025-01-02 01:00:00"] * 4,
            "grid_id": ["g0", "g1", "g2", "g3"],
            "heightAboveGround_10_10u": [0.0, 3.0, 0.0, 3.0],
            "heightAboveGround_10_10v": [0.0, 4.0, 4.0, 0.0],
            "heightAboveGround_100_100u": [999.0] * 4,
            "heightAboveGround_100_100v": [-999.0] * 4,
            "predicted_cf": [0.1, 0.2, 0.3, 0.4],
        }
    )

    result = source_quality.target_local_u10_v10(weather, "GFS", _grid_map())

    assert len(result) == len(TARGET_COLS)
    assert set(result["source"]) == {"GFS"}
    assert result.iloc[0]["u10"] == pytest.approx(1.5)
    assert result.iloc[0]["v10"] == pytest.approx(2.0)
    assert result.iloc[0]["ws10"] == pytest.approx(2.5)
    assert result.iloc[0]["spatial_sd_ws10"] == pytest.approx(np.std([0.0, 5.0, 4.0, 3.0]))
    assert "predicted_cf" not in result.columns
    assert not any("100" in column for column in result.columns)


def _manual_stage_contract(*, high_gap_q90: float = 3.0) -> dict[str, object]:
    return {
        "evaluation_fold": "F2",
        "fit_folds": ["F1"],
        "targets": {
            "kpx_group_1": {
                "scale_uv": 1.0,
                "scale_speed": 0.5,
                "scale_dispersion": 0.5,
                "high_gap_q90": high_gap_q90,
            }
        },
    }


def test_physical_gap_score_clips_scaled_terms_and_renormalizes_missing_fixed_weights():
    rows = pd.DataFrame(
        {
            "target": ["kpx_group_1", "kpx_group_1"],
            "uv_gap": [100.0, 5.0],
            "speed_gap": [100.0, 1.0],
            "direction_term": [np.nan, 0.5],
            "dispersion_gap": [np.nan, np.nan],
            "minimum_wind_speed": [5.0, 5.0],
            "gap_available": [True, True],
        }
    )

    scored = source_quality.score_physical_gap(rows, _manual_stage_contract())

    assert scored.iloc[0]["scaled_uv"] == pytest.approx(5.0)
    assert scored.iloc[0]["scaled_speed"] == pytest.approx(5.0)
    assert scored.iloc[0]["physical_gap_score"] == pytest.approx(5.0)
    assert scored.iloc[0]["active_weight_sum"] == pytest.approx(0.70)
    expected = (0.50 * 5.0 + 0.20 * 2.0 + 0.15 * 0.5) / 0.85
    assert scored.iloc[1]["physical_gap_score"] == pytest.approx(expected)
    assert scored.iloc[1]["active_weight_sum"] == pytest.approx(0.85)


def test_physical_gap_is_unavailable_when_uv_and_speed_are_both_missing():
    components = source_quality.physical_gap_components(
        u_gfs=np.nan,
        v_gfs=np.nan,
        u_ldaps=3.0,
        v_ldaps=4.0,
        sd_gfs=0.2,
        sd_ldaps=0.3,
    )
    rows = pd.DataFrame([{"target": "kpx_group_1", **components}])

    scored = source_quality.score_physical_gap(rows, _manual_stage_contract())

    assert components["gap_available"] is False
    assert np.isnan(scored.iloc[0]["physical_gap_score"])
    assert bool(scored.iloc[0]["high_gap_trigger"]) is False


def _gap_history_rows() -> pd.DataFrame:
    records: list[dict[str, object]] = []
    for fold, multiplier in (("F1", 1.0), ("F2", 2.0), ("F3", 4.0)):
        for target in TARGET_COLS:
            for value in (0.0, 2.0, 4.0, 6.0):
                records.append(
                    {
                        "target": target,
                        "fold": fold,
                        "uv_gap": multiplier * value,
                        "speed_gap": multiplier * value / 2.0,
                        "direction_term": 0.25,
                        "dispersion_gap": multiplier * value / 4.0,
                        "minimum_wind_speed": 5.0,
                        "gap_available": True,
                        "arbitration_eligible": True,
                    }
                )
    return pd.DataFrame(records)


def test_stage_history_scalers_and_q90_never_see_evaluation_fold():
    rows = _gap_history_rows()
    poisoned = rows.copy()
    poisoned.loc[poisoned["fold"].eq("F2"), ["uv_gap", "speed_gap", "dispersion_gap"]] = 1e9

    f2 = source_quality.fit_stage_gap_contract(
        rows, history_folds=("F1",), evaluation_fold="F2"
    )
    poisoned_f2 = source_quality.fit_stage_gap_contract(
        poisoned, history_folds=("F1",), evaluation_fold="F2"
    )
    f3 = source_quality.fit_stage_gap_contract(
        rows, history_folds=("F1", "F2"), evaluation_fold="F3"
    )
    test_contract = source_quality.fit_stage_gap_contract(
        rows, history_folds=("F1", "F2", "F3"), evaluation_fold="test"
    )

    assert f2 == poisoned_f2
    assert f2["fit_folds"] == ["F1"]
    assert f3["fit_folds"] == ["F1", "F2"]
    assert test_contract["fit_folds"] == ["F1", "F2", "F3"]
    assert f2["targets"]["kpx_group_1"]["scale_uv"] == pytest.approx(4.5)
    assert f2["targets"]["kpx_group_1"]["scale_speed"] == pytest.approx(2.25)
    assert f2["targets"]["kpx_group_1"]["scale_dispersion"] == pytest.approx(1.125)
    assert f3["targets"]["kpx_group_1"]["scale_uv"] > f2["targets"]["kpx_group_1"]["scale_uv"]
    assert np.isfinite(f2["targets"]["kpx_group_1"]["high_gap_q90"])


def test_stage_scalers_exclude_rows_whose_physical_gap_is_unavailable():
    rows = _gap_history_rows()
    baseline = source_quality.fit_stage_gap_contract(
        rows, history_folds=("F1",), evaluation_fold="F2"
    )
    unavailable = pd.DataFrame(
        [
            {
                "target": "kpx_group_1",
                "fold": "F1",
                "uv_gap": np.nan,
                "speed_gap": np.nan,
                "direction_term": np.nan,
                "dispersion_gap": 1e9,
                "minimum_wind_speed": np.nan,
                "gap_available": False,
            }
        ]
    )

    poisoned = source_quality.fit_stage_gap_contract(
        pd.concat([rows, unavailable], ignore_index=True),
        history_folds=("F1",),
        evaluation_fold="F2",
    )

    assert poisoned == baseline


def test_stage_scalers_exclude_rows_outside_arbitration_eligible_population():
    rows = _gap_history_rows()
    baseline = source_quality.fit_stage_gap_contract(
        rows, history_folds=("F1",), evaluation_fold="F2"
    )
    poisoned = pd.concat(
        [
            rows,
            pd.DataFrame(
                [
                    {
                        "target": "kpx_group_1",
                        "fold": "F1",
                        "uv_gap": 1000.0,
                        "speed_gap": 1000.0,
                        "direction_term": 1.0,
                        "dispersion_gap": 1000.0,
                        "minimum_wind_speed": 10.0,
                        "gap_available": True,
                        "arbitration_eligible": False,
                    }
                ]
            ),
        ],
        ignore_index=True,
    )

    fitted = source_quality.fit_stage_gap_contract(
        poisoned, history_folds=("F1",), evaluation_fold="F2"
    )

    assert fitted == baseline


def test_stage_gap_contract_requires_every_history_fold_for_every_target():
    incomplete = _gap_history_rows().loc[
        lambda frame: ~(
            frame["target"].eq("kpx_group_3") & frame["fold"].eq("F1")
        )
    ]

    with pytest.raises(ValueError, match="kpx_group_3.*F1|F1.*kpx_group_3"):
        source_quality.fit_stage_gap_contract(
            incomplete, history_folds=("F1",), evaluation_fold="F2"
        )


def test_arbitration_eligibility_requires_both_sources_usable_and_cutoff_safe():
    timestamps = pd.date_range("2024-01-01", periods=3, freq="h")
    gap_rows = pd.DataFrame(
        {
            "split": ["train"] * 3,
            "target": ["kpx_group_1"] * 3,
            "forecast_kst_dtm": timestamps,
        }
    )
    availability = pd.DataFrame(
        {
            "split": ["train"] * 6,
            "target": ["kpx_group_1"] * 6,
            "forecast_kst_dtm": timestamps.repeat(2),
            "source": ["GFS", "LDAPS"] * 3,
            "source_state": [
                "usable",
                "usable",
                "usable",
                "degraded",
                "usable",
                "usable",
            ],
            "cutoff_ok": [True, True, True, True, False, True],
        }
    )

    attached = source_quality._attach_arbitration_eligibility(
        gap_rows, availability
    )

    assert attached["arbitration_eligible"].tolist() == [True, False, False]


def test_arbitration_eligibility_rejects_duplicate_source_state_rows():
    gap_rows = pd.DataFrame(
        {
            "split": ["train"],
            "target": ["kpx_group_1"],
            "forecast_kst_dtm": ["2024-01-01 00:00:00"],
        }
    )
    availability = pd.DataFrame(
        {
            "split": ["train", "train", "train"],
            "target": ["kpx_group_1"] * 3,
            "forecast_kst_dtm": ["2024-01-01 00:00:00"] * 3,
            "source": ["GFS", "GFS", "LDAPS"],
            "source_state": ["usable"] * 3,
            "cutoff_ok": [True] * 3,
        }
    )

    with pytest.raises(ValueError, match="duplicate arbitration"):
        source_quality._attach_arbitration_eligibility(gap_rows, availability)


@pytest.mark.parametrize(
    ("history_folds", "evaluation_fold"),
    [
        (("F1", "F2"), "F2"),
        (("F1",), "F3"),
        (("F1", "F3"), "test"),
    ],
)
def test_stage_gap_contract_rejects_non_forward_fit_fold_roles(history_folds, evaluation_fold):
    with pytest.raises(ValueError, match="history_folds"):
        source_quality.fit_stage_gap_contract(
            _gap_history_rows(),
            history_folds=history_folds,
            evaluation_fold=evaluation_fold,
        )


def test_high_gap_trigger_requires_q90_and_material_floor_conjunction():
    rows = pd.DataFrame(
        {
            "target": ["kpx_group_1"] * 3,
            "uv_gap": [2.9, 3.0, 4.0],
            "speed_gap": [1.9, 0.0, 0.0],
            "direction_gap_deg": [59.0, 0.0, 0.0],
            "direction_term": [59.0 / 180.0, 0.0, 0.0],
            "dispersion_gap": [0.0, 0.0, 0.0],
            "minimum_wind_speed": [5.0, 5.0, 5.0],
            "gap_available": [True, True, True],
        }
    )

    scored = source_quality.score_physical_gap(
        rows, _manual_stage_contract(high_gap_q90=1.6)
    )

    assert source_quality.material_physical_gap(rows).tolist() == [False, True, True]
    assert scored["physical_gap_score"].iloc[0] > 1.6
    assert scored["physical_gap_score"].iloc[1] < 1.6
    assert scored["physical_gap_score"].iloc[2] > 1.6
    assert scored["high_gap_trigger"].tolist() == [False, False, True]


def test_predicted_cf_calendar_and_lead_fields_cannot_change_physical_score():
    base = pd.DataFrame(
        {
            "target": ["kpx_group_1"],
            "uv_gap": [4.0],
            "speed_gap": [1.0],
            "direction_gap_deg": [20.0],
            "direction_term": [20.0 / 180.0],
            "dispersion_gap": [0.25],
            "minimum_wind_speed": [5.0],
            "gap_available": [True],
        }
    )
    poison_a = base.assign(predicted_cf=0.0, month=1, hour=1, lead_time=1)
    poison_b = base.assign(predicted_cf=999.0, month=12, hour=23, lead_time=999)

    score_a = source_quality.score_physical_gap(poison_a, _manual_stage_contract())
    score_b = source_quality.score_physical_gap(poison_b, _manual_stage_contract())

    assert score_a.iloc[0]["physical_gap_score"] == score_b.iloc[0]["physical_gap_score"]


def _v6_source_audit() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "source_id": [
                "gefs",
                "kma_safe",
                "ecmwf_det",
                "ecmwf_enfo",
                "station_d2",
                "station_mos",
                "terrain_direction",
                "open_meteo_history",
            ],
            "source_family": [
                "GEFS",
                "KMA",
                "ECMWF",
                "ECMWF",
                "station",
                "station",
                "terrain",
                "Open-Meteo",
            ],
            "strict_cutoff_pass": [True, True, True, True, True, False, True, True],
            "integrity_pass": [True, True, True, False, True, True, True, True],
            "local_state": [
                "ELIGIBLE_FOR_LOCAL_EXPERIMENT",
                "ELIGIBLE_FOR_LOCAL_EXPERIMENT",
                "ELIGIBLE_FOR_LOCAL_EXPERIMENT",
                "BLOCKED_PROVENANCE",
                "ELIGIBLE_FOR_LOCAL_EXPERIMENT",
                "BLOCKED_MOS_CAUSALITY",
                "ELIGIBLE_FOR_LOCAL_EXPERIMENT",
                "ELIGIBLE_FOR_LOCAL_EXPERIMENT",
            ],
        }
    )


def _seed_contract() -> dict[str, object]:
    return json.loads(
        Path("configs/gbdt_v7_source_quality_contract_seed.json").read_text(
            encoding="utf-8"
        )
    )


def test_independence_family_deduplicates_ecmwf_products_to_one_robust_vote():
    rows = pd.DataFrame(
        {
            "source_id": ["ecmwf_det", "ecmwf_enfo", "ecmwf_thermo"],
            "u10": [2.0, 4.0, 100.0],
            "v10": [1.0, 3.0, 5.0],
        }
    )

    votes = source_quality.build_family_votes(rows, source_quality.SOURCE_FAMILIES)

    assert len(votes) == 1
    assert votes.iloc[0]["independence_family"] == "ECMWF_FAMILY"
    assert votes.iloc[0]["u10"] == pytest.approx(4.0)
    assert votes.iloc[0]["v10"] == pytest.approx(3.0)
    assert votes.iloc[0]["family_product_count"] == 3
    assert votes.iloc[0]["consensus_state"] == "INDEPENDENT_CONSENSUS_UNAVAILABLE"
    assert votes.attrs["consensus_state"] == "INDEPENDENT_CONSENSUS_UNAVAILABLE"


def test_family_vote_deduplicates_identical_product_rows_before_family_median():
    base = pd.DataFrame(
        {
            "target": ["kpx_group_1", "kpx_group_1"],
            "forecast_kst_dtm": ["2025-01-02 01:00:00"] * 2,
            "source_id": ["ecmwf_det", "ecmwf_enfo"],
            "u10": [0.0, 10.0],
            "v10": [0.0, 10.0],
        }
    )
    duplicated = pd.concat([base, base.iloc[[0]]], ignore_index=True)

    expected = source_quality.build_family_votes(base, source_quality.SOURCE_FAMILIES)
    actual = source_quality.build_family_votes(
        duplicated, source_quality.SOURCE_FAMILIES
    )

    pd.testing.assert_frame_equal(actual, expected)


def test_family_vote_rejects_conflicting_duplicate_product_rows():
    rows = pd.DataFrame(
        {
            "target": ["kpx_group_1"] * 3,
            "forecast_kst_dtm": ["2025-01-02 01:00:00"] * 3,
            "source_id": ["ecmwf_det", "ecmwf_det", "ecmwf_enfo"],
            "u10": [0.0, 4.0, 10.0],
            "v10": [0.0, 4.0, 10.0],
        }
    )

    with pytest.raises(ValueError, match="conflicting duplicate.*ecmwf_det"):
        source_quality.build_family_votes(rows, source_quality.SOURCE_FAMILIES)


def test_gefs_and_kma_family_are_excluded_from_primary_arbitration_vote():
    rows = pd.DataFrame(
        {
            "source_id": ["gefs", "kma_safe", "ecmwf_det", "ecmwf_enfo"],
            "u10": [1.0, 2.0, 3.0, 5.0],
            "v10": [1.0, 2.0, 4.0, 6.0],
        }
    )

    votes = source_quality.build_family_votes(rows, source_quality.SOURCE_FAMILIES)

    assert set(votes["independence_family"]) == {"ECMWF_FAMILY"}
    assert set(votes["source_ids"].iloc[0].split("|")) == {"ecmwf_det", "ecmwf_enfo"}


def test_two_nonprimary_independent_families_make_consensus_ready():
    rows = pd.DataFrame(
        {
            "target": ["kpx_group_1"] * 3,
            "forecast_kst_dtm": ["2025-01-02 01:00:00"] * 3,
            "source_id": ["ecmwf_det", "ecmwf_enfo", "icon"],
            "u10": [2.0, 4.0, 8.0],
            "v10": [1.0, 3.0, 7.0],
        }
    )
    families = {
        **source_quality.SOURCE_FAMILIES,
        "DWD_ICON_FAMILY": ["icon"],
    }

    votes = source_quality.build_family_votes(rows, families)

    assert len(votes) == 2
    assert set(votes["consensus_state"]) == {"READY"}
    assert votes.attrs["consensus_state"] == "READY"


def test_source_selection_uses_v6_cutoff_and_coverage_without_forbidden_sources():
    selected = source_quality.select_external_sources(_v6_source_audit(), _seed_contract())

    assert list(selected.columns) == [
        "target",
        "source_id",
        "provider",
        "independence_family",
        "canonical_height",
        "eligible_for_fallback",
        "eligible_for_consensus",
        "exclusion_reason",
        "cutoff_state",
        "coverage_state",
    ]
    assert set(selected["target"]) == set(TARGET_COLS)
    assert not selected["source_id"].str.contains("open.?meteo", case=False, regex=True).any()

    one_target = selected.loc[selected["target"].eq("kpx_group_1")].set_index("source_id")
    assert bool(one_target.loc["gefs", "eligible_for_fallback"]) is True
    assert bool(one_target.loc["gefs", "eligible_for_consensus"]) is False
    assert bool(one_target.loc["kma_safe", "eligible_for_fallback"]) is True
    assert bool(one_target.loc["kma_safe", "eligible_for_consensus"]) is False
    assert one_target.loc["gefs", "exclusion_reason"] == "PRIMARY_VOTE_FAMILY_EXCLUDED"
    assert bool(one_target.loc["ecmwf_det", "eligible_for_consensus"]) is True
    assert one_target.loc["ecmwf_det", "provider"] == "ECMWF"
    assert bool(one_target.loc["ecmwf_enfo", "eligible_for_fallback"]) is False
    for forbidden in ("station_d2", "station_mos", "terrain_direction"):
        assert bool(one_target.loc[forbidden, "eligible_for_fallback"]) is False
        assert bool(one_target.loc[forbidden, "eligible_for_consensus"]) is False
        assert one_target.loc[forbidden, "exclusion_reason"] == "NOT_FORECAST_SOURCE_V7"


def test_source_selection_rejects_target_metric_columns():
    audit = _v6_source_audit().assign(actual_total_score=0.9)

    with pytest.raises(ValueError, match="teacher-blind"):
        source_quality.select_external_sources(audit, _seed_contract())


def test_source_selection_fails_closed_for_missing_cutoff_or_coverage_evidence():
    audit = _v6_source_audit().loc[lambda frame: frame["source_id"].eq("ecmwf_det")].copy()
    audit["strict_cutoff_pass"] = [pd.NA]
    audit["integrity_pass"] = [pd.NA]

    selected = source_quality.select_external_sources(audit, _seed_contract())

    assert not selected["eligible_for_fallback"].any()
    assert not selected["eligible_for_consensus"].any()
    assert set(selected["cutoff_state"]) == {"BLOCKED"}
    assert set(selected["coverage_state"]) == {"BLOCKED"}


def _phase0a_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    availability = pd.DataFrame(
        {
            "target": ["kpx_group_1", "kpx_group_1"],
            "source": ["GFS", "LDAPS"],
            "forecast_kst_dtm": ["2025-01-02 01:00:00"] * 2,
            "source_state": ["usable", "degraded"],
        }
    )
    gap_rows = _gap_history_rows()
    source_selection = source_quality.select_external_sources(
        _v6_source_audit(), _seed_contract()
    )
    return availability, gap_rows, source_selection


def test_phase0a_contract_is_deterministic_self_hashed_and_freezes_stage_contracts():
    availability, gap_rows, source_selection = _phase0a_inputs()

    first = source_quality.build_phase0a_contract(
        _seed_contract(), availability, gap_rows, source_selection
    )
    second = source_quality.build_phase0a_contract(
        _seed_contract(), availability.copy(), gap_rows.copy(), source_selection.copy()
    )

    assert first == second
    assert first["config_sha256"] == contract_config_sha256(first)
    assert first["physical_gap"]["stage_contracts"]["F2"]["fit_folds"] == ["F1"]
    assert first["physical_gap"]["stage_contracts"]["F3"]["fit_folds"] == ["F1", "F2"]
    assert first["physical_gap"]["stage_contracts"]["test"]["fit_folds"] == [
        "F1",
        "F2",
        "F3",
    ]
    assert first["external_consensus"]["kpx_group_1"] == {
        "independent_family_vote_count": 1,
        "state": "INDEPENDENT_CONSENSUS_UNAVAILABLE",
    }
    assert len(first["source_selection_sha256"]) == 64
    assert len(first["availability_sha256"]) == 64
    assert len(first["physical_gap_audit_sha256"]) == 64
    json.dumps(first, allow_nan=False)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda seed: seed["physical_gap"]["weights"].update({"uv": 0.49}),
        lambda seed: seed["physical_gap"]["scale_floor"].update({"uv_mps": 0.9}),
        lambda seed: seed["independence_families"].update(
            {"ECMWF_FAMILY": ["ecmwf_det", "ecmwf_enfo"]}
        ),
        lambda seed: seed["consensus"].update({"minimum_independent_family_votes": 1}),
    ],
)
def test_phase0a_builder_rejects_drift_from_frozen_task2_contract(mutate):
    availability, gap_rows, source_selection = _phase0a_inputs()
    seed = _seed_contract()
    mutate(seed)

    with pytest.raises(ValueError, match="frozen Task 2"):
        source_quality.build_phase0a_contract(
            seed, availability, gap_rows, source_selection
        )


def test_phase0a_writers_are_strict_atomic_and_hash_the_exact_csv_bytes(tmp_path):
    availability, gap_rows, source_selection = _phase0a_inputs()
    contract_payload = source_quality.build_phase0a_contract(
        _seed_contract(), availability, gap_rows, source_selection
    )

    paths = source_quality.write_phase0a_artifacts(
        tmp_path,
        contract_payload,
        availability,
        gap_rows,
        source_selection,
    )
    first_bytes = {name: path.read_bytes() for name, path in paths.items()}
    rewritten = source_quality.write_phase0a_artifacts(
        tmp_path,
        contract_payload,
        availability.copy(),
        gap_rows.copy(),
        source_selection.copy(),
    )

    assert paths == rewritten
    assert {name: path.read_bytes() for name, path in paths.items()} == first_bytes
    assert paths["contract"] == tmp_path / "configs/gbdt_v7_source_quality_contract.json"
    assert paths["source_selection"] == (
        tmp_path / "reports/analysis_runs/gbdt_v7_external_source_selection.csv"
    )
    assert hashlib.sha256(paths["source_selection"].read_bytes()).hexdigest() == contract_payload[
        "source_selection_sha256"
    ]
    assert hashlib.sha256(paths["availability"].read_bytes()).hexdigest() == contract_payload[
        "availability_sha256"
    ]
    assert hashlib.sha256(paths["physical_gap_audit"].read_bytes()).hexdigest() == contract_payload[
        "physical_gap_audit_sha256"
    ]
    parsed = json.loads(
        paths["contract"].read_text(encoding="utf-8"),
        parse_constant=lambda value: pytest.fail(f"non-finite JSON constant {value}"),
    )
    assert parsed == contract_payload
    assert not list(tmp_path.rglob("*.tmp"))


@pytest.mark.parametrize("preexisting", [False, True])
def test_phase0a_artifact_bundle_rolls_back_every_path_on_publish_failure(
    monkeypatch, tmp_path, preexisting
):
    availability, gap_rows, source_selection = _phase0a_inputs()
    contract_payload = source_quality.build_phase0a_contract(
        _seed_contract(), availability, gap_rows, source_selection
    )
    paths = {
        "contract": tmp_path / "configs/gbdt_v7_source_quality_contract.json",
        "source_selection": tmp_path
        / "reports/analysis_runs/gbdt_v7_external_source_selection.csv",
        "availability": tmp_path
        / "reports/analysis_runs/gbdt_v7_source_availability.csv",
        "physical_gap_audit": tmp_path
        / "reports/analysis_runs/gbdt_v7_physical_gap_audit.csv",
    }
    if preexisting:
        for name, path in paths.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(f"old-{name}".encode())
    before = {name: path.read_bytes() if path.exists() else None for name, path in paths.items()}
    real_replace = source_quality.os.replace
    replace_calls = 0

    def injected_replace(source, destination):
        nonlocal replace_calls
        replace_calls += 1
        if replace_calls == 2:
            raise OSError("injected Phase0A bundle publish failure")
        return real_replace(source, destination)

    monkeypatch.setattr(source_quality.os, "replace", injected_replace)

    with pytest.raises(OSError, match="injected Phase0A bundle publish failure"):
        source_quality.write_phase0a_artifacts(
            tmp_path,
            contract_payload,
            availability,
            gap_rows,
            source_selection,
        )

    assert {
        name: path.read_bytes() if path.exists() else None for name, path in paths.items()
    } == before
    assert not list(tmp_path.rglob("*.tmp"))
    assert not list(tmp_path.rglob("*.bak"))


@pytest.mark.parametrize(
    "forbidden_column",
    ["actual", "train_label", "residual", "prediction", "official_metric", "ficr_score"],
)
def test_phase0a_availability_artifact_rejects_teacher_columns(
    tmp_path, forbidden_column
):
    availability, gap_rows, source_selection = _phase0a_inputs()
    poisoned = availability.assign(**{forbidden_column: 1.0})

    with pytest.raises(ValueError, match="teacher-blind|forbidden"):
        source_quality.build_phase0a_contract(
            _seed_contract(), poisoned, gap_rows, source_selection
        )


def test_phase0a_writer_validates_every_payload_before_creating_outputs(tmp_path):
    availability, gap_rows, source_selection = _phase0a_inputs()
    contract_payload = source_quality.build_phase0a_contract(
        _seed_contract(), availability, gap_rows, source_selection
    )
    invalid = {**contract_payload, "nonfinite": np.nan}
    invalid["config_sha256"] = contract_config_sha256(invalid)

    with pytest.raises(ValueError, match="strict JSON"):
        source_quality.write_phase0a_artifacts(
            tmp_path,
            invalid,
            availability,
            gap_rows,
            source_selection,
        )

    assert not (tmp_path / "configs/gbdt_v7_source_quality_contract.json").exists()
    assert not (tmp_path / "reports/analysis_runs").exists()


def test_phase0a_v6_audit_loader_rejects_teacher_columns_before_selection(tmp_path):
    path = tmp_path / "gbdt_v6_external_source_audit.csv"
    _v6_source_audit().assign(residual_metric=0.1).to_csv(path, index=False)

    with pytest.raises(ValueError, match="teacher-blind"):
        source_quality._load_v6_source_audit_teacher_blind(path)


def test_phase0a_cli_dispatches_teacher_blind_builder_without_canonical_side_effects(
    monkeypatch, tmp_path, capsys
):
    seed_path = tmp_path / "seed.json"
    audit_path = tmp_path / "audit.csv"
    data_dir = tmp_path / "open"
    seed_path.write_text("{}", encoding="utf-8")
    audit_path.write_text("source_id\n", encoding="utf-8")
    data_dir.mkdir()
    expected = {
        "contract": tmp_path / "configs/gbdt_v7_source_quality_contract.json",
    }
    calls: list[dict[str, Path]] = []

    def fake_run_phase0a(*, root, seed_path, data_dir, v6_source_audit_path):
        calls.append(
            {
                "root": root,
                "seed_path": seed_path,
                "data_dir": data_dir,
                "v6_source_audit_path": v6_source_audit_path,
            }
        )
        return expected

    monkeypatch.setattr(source_quality, "run_phase0a", fake_run_phase0a)

    exit_code = source_quality.main(
        [
            "phase0a",
            "--root",
            str(tmp_path),
            "--seed",
            str(seed_path),
            "--data-dir",
            str(data_dir),
            "--v6-source-audit",
            str(audit_path),
        ]
    )

    assert exit_code == 0
    assert calls == [
        {
            "root": tmp_path.resolve(),
            "seed_path": seed_path.resolve(),
            "data_dir": data_dir.resolve(),
            "v6_source_audit_path": audit_path.resolve(),
        }
    ]
    printed = json.loads(capsys.readouterr().out)
    assert printed["phase"] == "phase0a"
    assert printed["outputs"]["contract"] == str(expected["contract"])
