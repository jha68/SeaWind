from __future__ import annotations

import pandas as pd
import pytest

from selection_gbdt_v4 import aggregate_candidate_metrics, robust_score, select_candidate


def test_robust_score_uses_population_standard_deviation() -> None:
    assert robust_score([0.5, 0.6, 0.7]) == pytest.approx(0.6 - 0.3 * (2 / 300) ** 0.5)


def test_target_balanced_robust_does_not_penalize_cross_target_difficulty() -> None:
    rows: list[dict[str, object]] = []
    for fold_id in ("F1", "F2", "F3"):
        rows.extend(
            [
                {"candidate": "target-specialist", "target": "g1", "fold_id": fold_id, "official_score": 0.9},
                {"candidate": "target-specialist", "target": "g2", "fold_id": fold_id, "official_score": 0.1},
                {"candidate": "target-specialist", "target": "g3", "fold_id": fold_id, "official_score": 0.1},
                {"candidate": "uniform", "target": "g1", "fold_id": fold_id, "official_score": 0.35},
                {"candidate": "uniform", "target": "g2", "fold_id": fold_id, "official_score": 0.35},
                {"candidate": "uniform", "target": "g3", "fold_id": fold_id, "official_score": 0.35},
            ]
        )

    summary = aggregate_candidate_metrics(pd.DataFrame(rows)).set_index("candidate")

    assert summary.loc["target-specialist", "target_balanced_robust"] > summary.loc["uniform", "target_balanced_robust"]
    assert summary.loc["target-specialist", "pooled_robust"] < summary.loc["uniform", "pooled_robust"]


def test_candidate_tie_break_is_deterministic_by_candidate_id() -> None:
    metrics = pd.DataFrame(
        [
            {"candidate": candidate, "target": "g1", "fold_id": fold_id, "official_score": 0.6}
            for candidate in ("z-candidate", "a-candidate")
            for fold_id in ("F1", "F2")
        ]
    )

    assert select_candidate(metrics) == "a-candidate"


def test_candidate_metrics_require_unique_candidate_target_fold_rows() -> None:
    duplicate = pd.DataFrame(
        [
            {"candidate": "a", "target": "g1", "fold_id": "F1", "official_score": 0.6},
            {"candidate": "a", "target": "g1", "fold_id": "F1", "official_score": 0.7},
        ]
    )

    with pytest.raises(ValueError, match="duplicate candidate/target/fold"):
        aggregate_candidate_metrics(duplicate)
