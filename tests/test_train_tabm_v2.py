from __future__ import annotations

import json

import pandas as pd
import pytest

from train_tabm_v2 import (
    TabMV2Config,
    aggregate_epoch_selection,
    artifact_request_payload_v2,
    expanding_prequential_windows,
)


def test_s1_configs_freeze_all_non_selector_axes() -> None:
    for fold in ("g1f1", "g1f2", "g1f3"):
        config = TabMV2Config.from_path(f"configs/tabm_v2_s1_{fold}.json")
        assert config.epoch_selection_policy == "prequential_robust"
        assert config.window_count == 3
        assert config.window_valid_days == 60
        assert config.alpha == pytest.approx(2.25)
        assert config.seed == 42
        assert config.feature_family == "spatial_full"
        assert config.blend_weight == pytest.approx(0.30)
        assert config.primary_correction_cap_fraction == pytest.approx(0.08)
        assert config.shadow_correction_cap_fraction == pytest.approx(0.06)


def test_s0_alpha_discovery_configs_change_only_alpha() -> None:
    expected = {"a000": 0.0, "a075": 0.75, "a150": 1.5}
    for suffix, alpha in expected.items():
        config = TabMV2Config.from_path(f"configs/tabm_v2_s0_alpha_g1f1_{suffix}.json")
        assert config.epoch_selection_policy == "single_window_official"
        assert config.window_count == 1
        assert config.target == "kpx_group_1"
        assert config.fold_id == "G12-F1"
        assert config.alpha == pytest.approx(alpha)
        assert config.seed == 42
        assert config.primary_correction_cap_fraction == pytest.approx(0.08)


def test_s0_alpha_a150_confirmation_configs_change_only_fold() -> None:
    baseline = TabMV2Config.from_path("configs/tabm_v2_s0_alpha_g1f1_a150.json")
    for suffix, fold_id in (("g1f2", "G12-F2"), ("g1f3", "G12-F3")):
        config = TabMV2Config.from_path(f"configs/tabm_v2_s0_alpha_{suffix}_a150.json")
        assert config.fold_id == fold_id
        assert config.target == baseline.target
        assert config.feature_family == baseline.feature_family
        assert config.alpha == baseline.alpha
        assert config.seed == baseline.seed
        assert config.epoch_selection_policy == baseline.epoch_selection_policy
        assert config.window_count == baseline.window_count
        assert config.blend_weight == baseline.blend_weight
        assert (
            config.primary_correction_cap_fraction
            == baseline.primary_correction_cap_fraction
        )
        assert (
            config.shadow_correction_cap_fraction
            == baseline.shadow_correction_cap_fraction
        )


def test_compact_configs_freeze_domain_schema_and_empty_allowlist() -> None:
    for suffix, fold_id in (
        ("g1f1", "G12-F1"),
        ("g1f2", "G12-F2"),
        ("g1f3", "G12-F3"),
    ):
        config = TabMV2Config.from_path(f"configs/tabm_v2_compact_{suffix}.json")
        assert config.fold_id == fold_id
        assert config.feature_family == "neural_compact_v1"
        assert config.alpha == pytest.approx(2.25)
        assert config.epoch_selection_policy == "single_window_official"
        assert config.missing_indicator_policy == "fixed_allowlist"
        assert config.missing_indicator_features == ()
        assert "earliest outer-train discovery window" in (
            config.missing_indicator_allowlist_source
        )


def test_seed_ensemble_configs_change_only_seed_and_fold() -> None:
    for seed in (43, 44):
        for suffix, fold_id in (
            ("f1", "G12-F1"),
            ("f2", "G12-F2"),
            ("f3", "G12-F3"),
        ):
            config = TabMV2Config.from_path(
                f"configs/tabm_v2_seed{seed}_g1{suffix}.json"
            )
            assert config.fold_id == fold_id
            assert config.feature_family == "spatial_full"
            assert config.alpha == pytest.approx(2.25)
            assert config.seed == seed
            assert config.epoch_selection_policy == "single_window_official"
            assert config.missing_indicator_policy == "fixed_all_features"
            assert config.blend_weight == pytest.approx(0.30)
            assert config.primary_correction_cap_fraction == pytest.approx(0.08)


def test_s1_config_rejects_posthoc_portfolio_change(tmp_path) -> None:
    payload = json.loads(open("configs/tabm_v2_s1_g1f1.json", encoding="utf-8").read())
    payload["portfolio"]["primary_correction_cap_fraction"] = 0.07
    path = tmp_path / "config.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="primary cap=0.08"):
        TabMV2Config.from_path(path)


def test_expanding_windows_are_independent_and_forward_only() -> None:
    timestamps = pd.Series(pd.date_range("2022-01-01", "2022-12-31 23:00:00", freq="h"))
    outer_train = pd.Series(True, index=timestamps.index)

    windows = expanding_prequential_windows(
        timestamps,
        outer_train,
        outer_train_end=pd.Timestamp("2023-01-01"),
        window_count=3,
        valid_days=60,
    )

    assert [window.window_id for window in windows] == ["W1", "W2", "W3"]
    assert windows[0].valid_start == pd.Timestamp("2022-07-05")
    assert windows[0].valid_end == pd.Timestamp("2022-09-03")
    assert windows[2].valid_start == pd.Timestamp("2022-11-02")
    assert windows[2].valid_end == pd.Timestamp("2023-01-01")
    for window in windows:
        assert not (window.fit_mask & window.valid_mask).any()
        assert (
            timestamps.loc[window.fit_mask].max()
            < timestamps.loc[window.valid_mask].min()
        )


def _selection_history() -> pd.DataFrame:
    rows = []
    for window_id, score1, score2 in (
        ("W1", 0.6000, 0.5995),
        ("W2", 0.6000, 0.5995),
        ("W3", 0.6000, 0.5995),
    ):
        rows.extend(
            [
                {
                    "window_id": window_id,
                    "epoch": 1,
                    "valid_official_score": score1,
                    "valid_one_minus_nmae": 0.84,
                    "valid_mean_bias_kwh": 1000.0,
                    "valid_prediction_volume_kwh": 11000.0,
                    "valid_actual_volume_kwh": 10000.0,
                },
                {
                    "window_id": window_id,
                    "epoch": 2,
                    "valid_official_score": score2,
                    "valid_one_minus_nmae": 0.86,
                    "valid_mean_bias_kwh": 50.0,
                    "valid_prediction_volume_kwh": 10020.0,
                    "valid_actual_volume_kwh": 10000.0,
                },
            ]
        )
    return pd.DataFrame(rows)


def test_prequential_selector_applies_tolerance_then_tie_break() -> None:
    aggregate, selected = aggregate_epoch_selection(
        _selection_history(),
        policy="prequential_robust",
        capacity=21600.0,
        robust_std_penalty=0.3,
        primary_tolerance=0.001,
    )

    assert selected == 2
    assert aggregate["within_primary_tolerance"].all()
    assert aggregate.loc[aggregate["selected"], "epoch"].item() == 2


def test_single_window_selector_reproduces_official_argmax() -> None:
    history = _selection_history().loc[lambda frame: frame["window_id"].eq("W1")]

    _, selected = aggregate_epoch_selection(
        history,
        policy="single_window_official",
        capacity=21600.0,
        robust_std_penalty=0.3,
        primary_tolerance=0.001,
    )

    assert selected == 1


def test_v2_artifact_manifest_includes_selector_evidence() -> None:
    entries = {
        item["path"]: item for item in artifact_request_payload_v2()["artifacts"]
    }

    assert entries["outputs/epoch_selection.csv"]["pull_default"] is True
    assert entries["outputs/prequential_windows.csv"]["pull_default"] is True
    assert entries["outputs/feature_blocks.csv"]["pull_default"] is True
    assert entries["outputs/oof_predictions.csv"]["pull_default"] is False
    assert entries["outputs/model.pt"]["pull_default"] is False
