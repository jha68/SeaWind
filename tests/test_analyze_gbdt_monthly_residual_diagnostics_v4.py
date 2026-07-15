from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from analyze_gbdt_monthly_residual_diagnostics_v4 import (
    OOF_KEYS,
    aggregate_run,
    audit_oof,
    build_base_context,
    build_diagnostics,
    build_peak_consensus,
    build_weather_flags,
    classify_family,
    cluster_near_duplicates,
    decompose_generation_mix,
    join_optional_context,
    mark_top_error_days,
    normalize_oof,
    pairwise_residual_correlations,
    publish_diagnostics,
)


def fixture_oof() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "target": ["kpx_group_1"] * 4,
            "fold_id": ["G12-F1"] * 4,
            "forecast_kst_dtm": pd.to_datetime(
                [
                    "2023-01-01 00:00:00",
                    "2023-01-01 01:00:00",
                    "2023-01-02 00:00:00",
                    "2023-01-02 01:00:00",
                ]
            ),
            "actual": [1000.0, 5000.0, 10000.0, 18000.0],
            "prediction": [1100.0, 4900.0, 10200.0, 17800.0],
        }
    )


def normalized_fixture_oof() -> pd.DataFrame:
    frame = fixture_oof().copy()
    frame["residual"] = frame["prediction"] - frame["actual"]
    frame["abs_error"] = frame["residual"].abs()
    return frame.sort_values(["target", "fold_id", "forecast_kst_dtm"]).reset_index(drop=True)


def diagnostic_fixture() -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "target": ["kpx_group_1"] * 8,
            "fold_id": ["G12-F1"] * 8,
            "forecast_kst_dtm": pd.to_datetime(
                [
                    "2023-11-01 00:00:00",
                    "2023-11-01 01:00:00",
                    "2023-11-02 00:00:00",
                    "2023-11-02 01:00:00",
                    "2023-12-01 00:00:00",
                    "2023-12-01 01:00:00",
                    "2023-12-02 00:00:00",
                    "2023-12-02 01:00:00",
                ]
            ),
            "actual": [1000.0, 5000.0, 10000.0, 18000.0, 1000.0, 5000.0, 10000.0, 18000.0],
            "residual": [50.0, -50.0, 100.0, -100.0, 100.0, -200.0, 300.0, -600.0],
            "stopped_proxy": [0, 0, 0, 0, 1, 0, 0, 0],
            "high_scada_wind": [False, False, False, False, True, False, True, True],
            "high_nwp_disagreement": [False, False, False, False, False, True, True, False],
        }
    )
    frame["prediction"] = frame["actual"] + frame["residual"]
    frame["abs_error"] = frame["residual"].abs()
    return build_base_context(frame).merge(
        frame[
            [
                *OOF_KEYS,
                "prediction",
                "residual",
                "abs_error",
                "stopped_proxy",
                "high_scada_wind",
                "high_nwp_disagreement",
            ]
        ],
        on=OOF_KEYS,
        how="left",
        validate="one_to_one",
    )


def generation_mix_fixture() -> pd.DataFrame:
    rows = []
    for year_month, values in {
        "2023-11": [("<10%", 50, 100.0), (">=70%", 50, 300.0)],
        "2023-12": [("<10%", 75, 200.0), (">=70%", 25, 400.0)],
    }.items():
        for generation_bin, count, mae in values:
            rows.append(
                {
                    "run_id": "fixture",
                    "family": "ensemble",
                    "target": "kpx_group_1",
                    "fold_id": "G12-F1",
                    "year_month": year_month,
                    "generation_bin": generation_bin,
                    "rows": count,
                    "abs_error_sum": count * mae,
                    "mae": mae,
                }
            )
    return pd.DataFrame(rows)


def consensus_fixture() -> pd.DataFrame:
    rows = []
    for run_id in ["a", "b", "c"]:
        rows.extend(
            [
                {
                    "run_id": run_id,
                    "target": "kpx_group_1",
                    "year": 2023,
                    "year_month": "2023-11",
                    "mae": 100.0,
                },
                {
                    "run_id": run_id,
                    "target": "kpx_group_1",
                    "year": 2023,
                    "year_month": "2023-12",
                    "mae": 200.0,
                },
            ]
        )
    return pd.DataFrame(rows)


def fixture_project(root: Path, *, compatible_runs: int, invalid_actual_runs: int) -> Path:
    canonical = fixture_oof()
    artifact_dir = root / "reports/artifacts/gbdt_weighted_ensemble_v3"
    run_dir = root / "reports/runs"
    artifact_dir.mkdir(parents=True)
    run_dir.mkdir(parents=True)
    canonical_path = artifact_dir / "oof_predictions.csv"
    canonical.to_csv(canonical_path, index=False)
    run_specs: list[tuple[str, pd.DataFrame, Path]] = []
    for index in range(compatible_runs):
        run_id = "gbdt_weighted_ensemble_v3" if index == 0 else f"lgb_fixture_{index}"
        path = canonical_path if index == 0 else root / f"open/{run_id}_models/oof_predictions.csv"
        if index:
            path.parent.mkdir(parents=True, exist_ok=True)
            canonical.assign(prediction=canonical["prediction"] + index).to_csv(path, index=False)
        run_specs.append((run_id, canonical, path))
    for index in range(invalid_actual_runs):
        run_id = f"xgb_invalid_{index}"
        path = root / f"open/{run_id}_models/oof_predictions.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        changed = canonical.copy()
        changed.loc[0, "actual"] += 1.0
        changed.to_csv(path, index=False)
        run_specs.append((run_id, changed, path))
    for run_id, _, path in run_specs:
        payload = {
            "run_id": run_id,
            "run_type": "prediction",
            "validation_predictions_path": path.relative_to(root).as_posix(),
            "validation_deviation": {"available": True},
        }
        (run_dir / f"{run_id}.json").write_text(json.dumps(payload), encoding="utf-8")
    return root


def test_classify_family_is_deterministic() -> None:
    assert classify_family("cat_spatial_mae_genw_a225_v3") == "catboost"
    assert classify_family("lgb_spatial_l1_mixed_a225_b025_v3") == "lightgbm"
    assert classify_family("xgb_spatial_abs_genw_a225_v3") == "xgboost"
    assert classify_family("gbdt_weighted_ensemble_v3") == "ensemble"


def test_normalize_oof_recomputes_residual_and_rejects_duplicate_keys(tmp_path: Path) -> None:
    frame = fixture_oof()
    path = tmp_path / "oof.csv"
    frame.to_csv(path, index=False)
    normalized = normalize_oof(path)
    assert normalized["residual"].tolist() == [100.0, -100.0, 200.0, -200.0]
    duplicated = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)
    duplicated.to_csv(path, index=False)
    with pytest.raises(ValueError, match="duplicate OOF keys"):
        normalize_oof(path)


def test_audit_oof_rejects_key_and_actual_mismatch() -> None:
    canonical = normalized_fixture_oof()
    with pytest.raises(ValueError, match="OOF keys"):
        audit_oof(canonical.iloc[:-1], canonical)
    changed = canonical.copy()
    changed.loc[0, "actual"] += 1e-6
    with pytest.raises(ValueError, match="actual values"):
        audit_oof(changed, canonical)


def test_base_context_assigns_calendar_official_and_generation_bins() -> None:
    context = build_base_context(normalized_fixture_oof())
    assert context["year_month"].tolist()[:2] == ["2023-01", "2023-01"]
    assert set(context["generation_bin"].astype(str)) == {"<10%", "10-30%", "30-50%", ">=70%"}
    assert context["is_official_eval"].equals(context["capacity_factor"].ge(0.10))


def test_partial_optional_context_is_disabled_not_imputed() -> None:
    canonical = build_base_context(normalized_fixture_oof())
    stopped = canonical[OOF_KEYS + ["actual"]].iloc[:-1].rename(columns={"actual": "actual_label"})
    joined, audit = join_optional_context(canonical, stopped=stopped, weather=None)
    assert audit["stopped"]["available"] is False
    assert audit["stopped"]["unmatched_rows"] == 1
    assert joined["stopped_proxy"].isna().all()


def test_optional_context_allows_unique_extra_source_rows() -> None:
    canonical = build_base_context(normalized_fixture_oof())
    stopped = canonical[OOF_KEYS].copy()
    stopped["predicted_label"] = 0
    extra = stopped.iloc[[-1]].copy()
    extra["forecast_kst_dtm"] += pd.Timedelta(days=1)
    stopped = pd.concat([stopped, extra], ignore_index=True)
    joined, audit = join_optional_context(canonical, stopped=stopped, weather=None)
    assert audit["stopped"]["available"] is True
    assert audit["stopped"]["extra_source_rows"] == 1
    assert joined["stopped_proxy"].eq(0).all()


def test_event_precedence_is_stopped_then_top5_then_normal() -> None:
    frame = diagnostic_fixture()
    marked = mark_top_error_days(frame, top_n=1)
    assert marked.loc[marked["stopped_proxy"].eq(1), "event_bucket"].eq("stopped_proxy").all()
    assert marked.loc[
        marked["is_top_error_day"] & marked["stopped_proxy"].ne(1),
        "event_bucket",
    ].eq("top5_error_day_nonstopped").all()
    assert set(marked["event_bucket"]) == {
        "stopped_proxy",
        "top5_error_day_nonstopped",
        "normal",
    }


def test_year_month_metrics_include_event_sensitivity() -> None:
    tables = aggregate_run("fixture", "ensemble", diagnostic_fixture())
    row = tables.year_month.query("year_month == '2023-12'").iloc[0]
    assert row["mae"] == pytest.approx(300.0)
    assert row["mae_excluding_top5_days"] < row["mae"]
    assert row["top5_day_error_contribution"] > 0
    assert tables.top_days["is_top_error_day"].all()


def test_generation_mix_decomposition_reconciles_exactly() -> None:
    generation = generation_mix_fixture()
    result = decompose_generation_mix(generation)
    assert np.allclose(
        result["observed_mae_delta"],
        result["composition_effect"] + result["within_bin_effect"],
        rtol=0,
        atol=1e-9,
    )
    assert result["reconciliation_error"].abs().max() <= 1e-9


def test_peak_consensus_counts_runs_not_rows() -> None:
    consensus = build_peak_consensus(consensus_fixture())
    row = consensus.query(
        "target == 'kpx_group_1' and scope == 'year' and scope_value == '2023'"
    ).iloc[0]
    assert row["peak_year_month"] == "2023-12"
    assert row["run_count"] == 3
    assert row["share"] == pytest.approx(1.0)


def test_near_duplicate_cluster_uses_frozen_threshold() -> None:
    pairwise = pd.DataFrame(
        [
            {
                "target": "kpx_group_1",
                "run_a": "a",
                "run_b": "b",
                "residual_correlation": 0.999,
            },
            {
                "target": "kpx_group_1",
                "run_a": "b",
                "run_b": "c",
                "residual_correlation": 0.994,
            },
        ]
    )
    clusters = cluster_near_duplicates(pairwise, threshold=0.995)
    cluster_by_run = clusters.set_index("run_id")["cluster_id"].to_dict()
    assert cluster_by_run["a"] == cluster_by_run["b"]
    assert cluster_by_run["c"] != cluster_by_run["b"]


def test_pairwise_residual_correlations_are_separated_by_target() -> None:
    residuals = pd.DataFrame(
        {
            "a": [1.0, 2.0, 1.0, 2.0],
            "b": [2.0, 4.0, 2.0, 1.0],
        }
    )
    targets = pd.Series(["kpx_group_1", "kpx_group_1", "kpx_group_2", "kpx_group_2"])
    pairwise = pairwise_residual_correlations(residuals, targets)
    assert pairwise.query("target == 'kpx_group_1'")["residual_correlation"].iloc[0] == pytest.approx(1.0)
    assert pairwise.query("target == 'kpx_group_2'")["residual_correlation"].iloc[0] == pytest.approx(-1.0)


def test_build_diagnostics_includes_valid_runs_and_records_invalid_runs(tmp_path: Path) -> None:
    project = fixture_project(tmp_path, compatible_runs=2, invalid_actual_runs=1)
    result = build_diagnostics(project, include_weather=False)
    assert result.data_quality["discovered_run_count"] == 3
    assert result.data_quality["compatible_run_count"] == 2
    assert result.data_quality["excluded_run_count"] == 1
    assert result.data_quality["pooled_source_rows"] == 8
    assert result.excluded_runs[0]["reason"] == "actual values do not match canonical actual values"


def test_publish_diagnostics_writes_bounded_strict_artifacts(tmp_path: Path) -> None:
    project = fixture_project(tmp_path, compatible_runs=2, invalid_actual_runs=0)
    result = build_diagnostics(project, include_weather=False)
    run = publish_diagnostics(result, project)
    assert run["run_id"] == "gbdt_monthly_residual_diagnostics_v4"
    assert run["data_quality"]["status"] == "PASS"
    assert len(run["anchor_year_month"]) <= 66
    assert run["verified_findings"]["yearly_peak_consensus"]
    assert run["verified_findings"]["calendar_peak_consensus"]
    assert len(run["core_peak_detail"]) <= 24
    assert "core_year_month" not in run
    assert run["report_markdown_ko"].startswith("# GBDT 월별 잔차 진단 V4")
    assert "pooled_residual" not in run
    json.loads(
        (
            tmp_path
            / "reports/analysis_runs/gbdt_monthly_residual_diagnostics_v4.json"
        ).read_text(),
        parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)),
    )
    assert (
        tmp_path
        / "reports/analysis_runs/gbdt_monthly_residual_diagnostics_v4_year_month.csv"
    ).exists()
    assert (
        tmp_path / "reports/gbdt_monthly_residual_diagnostics_v4_report_ko.md"
    ).exists()


def test_weather_flags_use_target_relative_ninetieth_percentiles() -> None:
    context = build_base_context(normalized_fixture_oof())
    nwp = context[OOF_KEYS].copy()
    nwp["gfs_local_wind"] = [1.0, 2.0, 3.0, 10.0]
    nwp["ldaps_local_wind"] = [1.0, 2.0, 0.0, 1.0]
    scada = context[OOF_KEYS].copy()
    scada["scada_wind_speed"] = [1.0, 2.0, 3.0, 10.0]
    weather = build_weather_flags(context, nwp=nwp, scada=scada)
    assert weather["high_scada_wind"].sum() == 1
    assert weather["high_nwp_disagreement"].sum() == 1
    assert weather.attrs["thresholds"]["kpx_group_1"]["scada_wind_p90"] == pytest.approx(7.9)
