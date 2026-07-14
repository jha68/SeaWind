from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from train_gbdt_candidates_v4 import (
    aggregate_v4_target_metrics,
    load_candidate_catalog,
    phase3_wave_one_ids,
    select_catalog_candidates,
)


CATALOG = Path("configs/gbdt_v4_candidate_catalog.json")


def test_catalog_has_unique_candidate_ids_and_required_fields() -> None:
    catalog = load_candidate_catalog(CATALOG)

    assert catalog.version == "v4.0"
    assert len(catalog.candidates) == len({candidate.candidate_id for candidate in catalog.candidates})
    assert all(candidate.target_scope in {"all", "kpx_group_1", "kpx_group_2", "kpx_group_3"} for candidate in catalog.candidates)


def test_catalog_rejects_candidate_outside_frozen_catalog() -> None:
    catalog = load_candidate_catalog(CATALOG)

    with pytest.raises(ValueError, match="outside frozen catalog"):
        select_catalog_candidates(catalog, ["invented_after_results"])


def test_phase3_wave_one_is_bounded_to_eight_predeclared_candidates() -> None:
    catalog = load_candidate_catalog(CATALOG)

    selected = phase3_wave_one_ids(catalog)

    assert selected == (
        "xgb_g3_a250_v4",
        "xgb_g3_a300_v4",
        "cat_spatial_mae_mixed_a225_b025_v4",
        "cat_g3_mixed_a275_b025_v4",
        "lgb_spatial_l1_mixed_a225_b010_v4",
        "lgb_spatial_huber_a020_genw_a225_v4",
        "cat_spatial_rmse_genw_a225_v4",
        "xgb_spatial_pseudohuber_genw_a225_v4",
    )


def test_phase3_wave_does_not_open_cat_g3_alpha_after_unstable_meta_selection() -> None:
    selected = phase3_wave_one_ids(load_candidate_catalog(CATALOG))

    assert "cat_g3_a250_v4" not in selected
    assert "cat_g3_a300_v4" not in selected


def test_target_scoped_metric_aggregation_does_not_require_other_targets() -> None:
    fold_metrics = pd.DataFrame(
        [
            {
                "target": "kpx_group_3",
                "fold_id": fold_id,
                "train_rows": 10,
                "valid_rows": 2,
                "official_score": score,
            }
            for fold_id, score in (("G3-F1", 0.5), ("G3-F2", 0.6), ("G3-F3", 0.7))
        ]
    )
    oof = pd.DataFrame(
        {
            "target": ["kpx_group_3", "kpx_group_3"],
            "actual": [10_000.0, 12_000.0],
            "prediction": [9_500.0, 11_500.0],
        }
    )

    metrics = aggregate_v4_target_metrics(fold_metrics, oof, {"kpx_group_3": 80})

    assert metrics["target"].tolist() == ["kpx_group_3"]
    assert metrics.loc[0, "fold_score_robust"] == pytest.approx(0.6 - 0.3 * (2 / 300) ** 0.5)
