from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from analyze_gbdt_public_alignment_v5 import (
    analyze_registry,
    build_dual_benchmark_registry,
    build_lineage_id,
    cluster_prediction_deltas,
    effective_independent_count,
    leave_one_lineage_out_sign,
    lineage_bootstrap_spearman,
)


ROOT = Path(__file__).resolve().parents[1]


def test_lineage_id_requires_every_frozen_field() -> None:
    record = {
        "root_ancestor_submission_sha256": "a" * 64,
        "base_model_family": "ensemble",
        "target_scope": "kpx_group_2",
        "mechanism_family": "family_removal",
        "feature_lineage": "spatial_v3",
        "training_data_lineage": "rolling_v3",
    }
    lineage = build_lineage_id(record)
    assert lineage is not None and lineage.startswith("lin_")
    assert build_lineage_id({**record, "feature_lineage": None}) is None


def test_absolute_delta_correlation_forms_effective_clusters() -> None:
    x = np.linspace(-1.0, 1.0, 50)
    frame = pd.DataFrame(
        {
            "row_id": np.arange(50),
            "lin_a": x,
            "lin_b": -2.0 * x + 1e-5,
            "lin_c": np.sin(np.arange(50)),
        }
    )
    clustered = cluster_prediction_deltas(frame, threshold=0.995)
    mapping = clustered.set_index("lineage_id")["delta_cluster_id"]
    assert mapping["lin_a"] == mapping["lin_b"]
    assert mapping["lin_a"] != mapping["lin_c"]
    assert effective_independent_count(clustered) == 2


def test_lineage_bootstrap_and_leave_one_out_expose_stability() -> None:
    frame = pd.DataFrame(
        {
            "lineage_id": [f"l{i}" for i in range(9)],
            "local_metric": np.arange(9, dtype=float),
            "public_score": np.arange(9, dtype=float) + 0.01,
        }
    )
    summary = lineage_bootstrap_spearman(frame, n_bootstrap=100, random_state=7)
    assert summary["spearman"] == pytest.approx(1.0)
    assert summary["rank_direction_consistency"] == pytest.approx(1.0)
    assert summary["ci_low"] <= summary["spearman"] <= summary["ci_high"]
    loo = leave_one_lineage_out_sign(frame)
    assert len(loo) == 9
    assert loo["same_sign_as_full"].all()


def test_real_registry_reconciles_revision3_evidence_and_is_conservative() -> None:
    result = analyze_registry(
        registry_path=ROOT / "reports/submissions/gbdt_v4_submission_registry.csv",
        workspace=ROOT,
        anchor_run_id="gbdt_weighted_ensemble_v3",
        n_bootstrap=50,
    )
    assert result["summary"]["raw_scored_count"] == 11
    assert result["summary"]["traceable_lineage_count"] == 3
    assert result["summary"]["effective_independent_count"] == 3
    assert result["summary"]["public_usage"] == "warning_only"
    assert result["summary"]["fitted_public_selection_allowed"] is False
    assert result["summary"]["max_revision3_abs_delta_correlation"] <= 0.142

    checked = result["evidence_checks"]
    assert len(checked) == 3
    assert all(row["status"] == "PASS" for row in checked)
    assert all(row["formula_error"] <= 5e-11 for row in checked)
    assert all(row["submission_sha_matches"] for row in checked)

    lineages = result["lineages"]
    assert int((lineages["traceability_status"] == "untraceable").sum()) == 8
    assert set(lineages.loc[lineages["traceability_status"] == "traceable", "delta_cluster_id"].dropna()) == {
        "delta_cluster_001",
        "delta_cluster_002",
        "delta_cluster_003",
    }


def test_dual_benchmark_is_metadata_only_without_team_best_file() -> None:
    registry = build_dual_benchmark_registry(ROOT)
    internal = registry["internal_causal_anchor"]
    team = registry["team_leaderboard_benchmark"]
    assert internal["status"] == "reproducible"
    assert internal["submission_sha256"] == hashlib.sha256(
        (ROOT / "open/gbdt_weighted_ensemble_v3_submit.csv").read_bytes()
    ).hexdigest()
    assert team["public_total_score"] == pytest.approx(0.6337835672)
    assert team["status"] == "metadata_only"
    assert team["diversity_analysis_allowed"] is False


def test_cli_artifacts_exist_and_preserve_public_guard() -> None:
    alignment = ROOT / "reports/analysis_runs/gbdt_v5_public_alignment.csv"
    lineages = ROOT / "reports/analysis_runs/gbdt_v5_public_lineages.csv"
    benchmark = ROOT / "reports/benchmarks/gbdt_v5_dual_benchmark.json"
    assert alignment.exists() and lineages.exists() and benchmark.exists()
    summary = pd.read_csv(alignment)
    payload = json.loads(benchmark.read_text(encoding="utf-8"))
    assert summary.loc[0, "public_usage"] == "warning_only"
    assert not bool(summary.loc[0, "fitted_public_selection_allowed"])
    assert payload["team_leaderboard_benchmark"]["status"] == "metadata_only"
